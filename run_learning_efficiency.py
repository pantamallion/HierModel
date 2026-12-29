"""Learning efficiency sweep: how many consolidation intervals until the song
is learned, as a function of the number of syllables and the dimensionality.

Per animal and consolidation interval: take the median syllable vector at each
position over the episodes in that interval, stack the positions, and compute
the RMSE to the stacked target divided by the RMS of the stacked target
("relative RMSE"). The song counts as learned at the first interval where the
relative RMSE is below the threshold for that interval and the next
`PERSIST - 1` intervals.

Each agent of each animal trains one interval at a time and stops as soon as
that run of PERSIST intervals has appeared (so the result equals what an
unbroken run would give), or at MAX_INTERVALS. Animals that never get there
are given the cap (MAX_INTERVALS + 1). Each heatmap cell is the median across
animals; the text under it says how many animals learned.

Run from the HierModel folder:
    uv run python run_learning_efficiency.py [threshold]
    uv run python run_learning_efficiency.py replot <results folder> [threshold]
`replot` redraws from the saved curves; it only works for a threshold at or
above the one the sweep was run with (runs stopped early have no curve past
their stopping point).
"""

import json
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

from hiermodel.experiment_utils import init_models, make_output_dir, run_model, with_defaults
from run_natural import params as base_params

N_SYLLABLES = (1, 3, 7)
N_DIMENSIONS = (4, 32, 64)
N_ANIMALS = int(os.environ.get("LE_N_ANIMALS", 100))
WINDOW = 1000 # episodes per measurement window (independent of the consolidation interval)
MAX_INTERVALS = int(os.environ.get("LE_MAX_INTERVALS", 50))  # windows: 50 x 1000 = 50,000 episodes at most
THRESHOLD = 0.2
PERSIST = 3  # the window and the next 2 (3,000 episodes) must all be below the threshold
MIN_STATE_SHARE = 0.05  # syllable metric ignores states that sing < 5% of a window's syllables
STOP_PERSIST = 15 # windows below threshold before a run stops (line plots end there)
NAMES = ("Hierarchical", "Hybrid", "Flat")
PLOT_ORDER = ("Flat", "Hybrid", "Hierarchical")  # left to right in the heatmaps
COLORS = {"Flat": "#e07b39", "Hybrid": "#8c8c8c", "Hierarchical": "#7b4fa3"}  # orange, gray, purple


def chunk_relative_rmse(songs, target):
    """Relative RMSE of the median stacked sequence of one interval's songs."""
    arr = np.asarray(songs, dtype=float)  # (episodes, positions, dims)
    target = np.asarray(target, dtype=float)
    med = np.median(arr, axis=0)
    return float(np.sqrt(np.mean((med - target) ** 2)) / np.sqrt(np.mean(target ** 2)))


def chunk_state_errors(songs, states, target, n_states):
    """Per state and target, one interval's normalized error, plus each state's share.

    Each state's renditions (wherever and whenever in the song it was sung)
    are summarized by their median vector. Returns
      errors (n_states, n_targets): RMSE of that median to the target divided by
        the target's own RMS (inf for a state that never sang in this window),
      shares (n_states,): the fraction of all syllables sung in this window that
        came from each state.
    """
    arr = np.asarray(songs, dtype=float)  # (episodes, positions, dims)
    st = np.array([s[1:] for s in states])  # (episodes, positions), state of each syllable
    target = np.asarray(target, dtype=float)
    errors = np.full((n_states, len(target)), np.inf)
    shares = np.zeros(n_states)
    for s in np.unique(st):
        median = np.median(arr[st == s], axis=0)
        errors[s] = np.sqrt(np.mean((median[None] - target) ** 2, axis=1))
        shares[s] = np.mean(st == s)
    return errors / np.sqrt(np.mean(target ** 2, axis=1))[None], shares


def terminal_syllable_curve(errors, shares, min_share=None):
    """Order- and position-free syllable error per window and target.

    errors (windows, states, targets) and shares (windows, states) come from
    chunk_state_errors. Only states that are still in use in the terminal (last)
    window, with at least `min_share` of its syllables, may be matched to a
    target, in every window; dropped states are excluded from the analysis. Each
    target takes the best-matching of those states. Returns (windows, targets).
    Both agents are scored this way (the flat agent has no state -> target
    assignment in its reward, so the hierarchical agent's is not used).
    """
    min_share = MIN_STATE_SHARE if min_share is None else min_share
    errors, shares = np.asarray(errors), np.asarray(shares)
    kept = shares[-1] >= min_share
    if not kept.any():  # cannot happen with sensible shares; keep everything if it does
        kept = shares[-1] > 0
    return errors[:, kept, :].min(axis=1)


def terminal_precision_curve(errors, shares, min_share=None):
    """Precision of the syllables actually sung, per window (1-D).

    Same terminal-window state filter as terminal_syllable_curve. Each kept
    state is scored by its error to its closest target; the window's value is
    the average of those over the kept states, weighted by how often each state
    was sung in that window. Low means every syllable the bird sings is an
    accurate copy of some target, even if some targets are never sung (that is
    what terminal_syllable_curve, the target coverage, measures).
    """
    min_share = MIN_STATE_SHARE if min_share is None else min_share
    errors, shares = np.asarray(errors), np.asarray(shares)
    kept = shares[-1] >= min_share
    if not kept.any():
        kept = shares[-1] > 0
    best = errors[:, kept, :].min(axis=2)  # (windows, kept states)
    weight = shares[:, kept]
    total = weight.sum(axis=1)
    safe = np.where(weight > 0, best, 0.0)  # unseen states carry inf and zero weight
    return np.where(total > 0, (safe * weight).sum(axis=1) / np.where(total > 0, total, 1.0), 1.0)


def precision_curves(folder):
    """Per name and cell, a list of per-animal precision curves from the saved
    per-state errors and shares of a finished sweep."""
    errors = load_curves(folder, "state_errors.npz")
    shares = load_curves(folder, "state_shares.npz")
    return {name: {cell: [terminal_precision_curve(e, sh)
                          for e, sh in zip(by_cell[cell], shares[name][cell])]
                   for cell in by_cell}
            for name, by_cell in errors.items()}


def all_syllables_stable(syllable_curve, threshold, persist=None):
    """True once every target's last `persist` windows are all below the threshold."""
    persist = PERSIST if persist is None else persist
    recent = np.asarray(syllable_curve)[-persist:]
    return len(recent) >= persist and bool((recent < threshold).all())


def intervals_to_learn(curve, threshold, max_intervals=None, persist=None):
    """1-based first window that starts a run of `persist` windows below
    the threshold, or max_intervals + 1 (the cap) if there is none."""
    max_intervals = MAX_INTERVALS if max_intervals is None else max_intervals
    persist = PERSIST if persist is None else persist
    below = np.asarray(curve) < threshold
    for k in range(len(below) - persist + 1):
        if below[k : k + persist].all():
            return k + 1
    return max_intervals + 1


def run_one(task):
    (n_syll, n_dim), animal, threshold, overrides = task
    overrides = dict(overrides)
    ratchet_c = overrides.pop("ratchet_c", None)
    if ratchet_c is not None:
        # Hierarchical ratchet slowed with the number of syllables: its strength
        # reaches ~1 (full lock-in) after ratchet_c x n_syllables consolidations.
        # Same ratchet for both agents.
        scale = (1.0 / base_params["sequence_bias"]) ** (1.0 / (ratchet_c * n_syll))
        overrides["sequence_bias_scale_hier"] = scale
        overrides["sequence_bias_scale_hybr"] = scale
        overrides["sequence_bias_scale_flat"] = scale
    params = with_defaults(dict(
        base_params,
        n_syllables=n_syll,
        n_dimensions=n_dim,
        seed=base_params["seed"] + animal,
        **overrides,
    ))
    interval = params["consolidation_interval"]
    inits = init_models(params)
    target = inits["target"]
    out = {}
    for name, model in (("Hierarchical", inits["hiermodel"]), ("Hybrid", inits["hybridmodel"]),
                        ("Flat", inits["flatmodel"])):
        curve = []
        state_errors = []
        state_shares = []
        for k in range(MAX_INTERVALS):
            res = run_model(
                model, n_episodes=WINDOW, consolidation_interval=interval,
                start_episode=k * WINDOW,
                syntax_delay_episodes=params["syntax_delay_episodes"],
            )
            curve.append(chunk_relative_rmse(res["songs"], target))
            errors, shares = chunk_state_errors(res["songs"], res["states"], target, model.n_states)
            state_errors.append(errors)
            state_shares.append(shares)
            # Stop once the song is learned and every syllable has been learned too,
            # staying below threshold for STOP_PERSIST windows (longer than the
            # PERSIST the heatmaps use, so the line plots show the settled level).
            # The states in use are judged from the latest window, as the terminal one.
            if (
                len(curve) >= STOP_PERSIST
                and all(v < threshold for v in curve[-STOP_PERSIST:])
                and all_syllables_stable(
                    terminal_syllable_curve(state_errors, state_shares), threshold,
                    persist=STOP_PERSIST)
            ):
                break
        state_errors, state_shares = np.array(state_errors), np.array(state_shares)
        out[name] = (np.array(curve), terminal_syllable_curve(state_errors, state_shares),
                     state_errors, state_shares)
    return task, out


def run_one_logged(task):
    """run_one with a start and end line in the log (worker side), so a slow or
    stuck job is identifiable: it has a start line and no end line."""
    (n_syll, n_dim), animal = task[0], task[1]
    label = f"{n_syll} syll, {n_dim}D, animal {animal}"
    start = time.time()
    print(f"  start  pid {os.getpid()}: {label}", flush=True)
    result = run_one(task)
    print(f"  done   pid {os.getpid()}: {label} ({time.time() - start:.0f} s)", flush=True)
    return result


def sequence_times(curves, threshold):
    """Per name and cell, the intervals until the whole song was learned, per animal."""
    return {
        name: {cell: np.array([intervals_to_learn(c, threshold) for c in per_animal])
               for cell, per_animal in by_cell.items()}
        for name, by_cell in curves.items()
    }


def syllable_times(syllable_curves, threshold):
    """Per name and cell, per animal: the median over syllables of the intervals
    until that syllable was learned (order and position ignored)."""
    out = {}
    for name, by_cell in syllable_curves.items():
        out[name] = {}
        for cell, per_animal in by_cell.items():
            out[name][cell] = np.array([
                np.median([intervals_to_learn(curve[:, t], threshold) for t in range(curve.shape[1])])
                for curve in per_animal
            ])
    return out


def plot_heatmaps(times, interval, save_path, title="Learning efficiency", log=True):
    """times[name][(n_syll, n_dim)] -> per-animal intervals until learned
    (MAX_INTERVALS + 1 = never). log=False uses a linear color scale that runs
    from 0 to the slowest cell that learned."""
    cap = MAX_INTERVALS + 1
    medians = [np.median(v) for by_cell in times.values() for v in by_cell.values()]
    slowest = max([m for m in medians if m < cap], default=1) * interval
    names = [name for name in PLOT_ORDER if times.get(name)]
    fig, axes = plt.subplots(1, len(names), figsize=(6.5 * len(names) - 0.5, 5.5), sharey=True, squeeze=False)
    axes = axes[0]
    cmap = plt.get_cmap("Blues").copy()  # single hue: light = fast, dark = slow
    cmap.set_bad("black")  # cells where the median animal never learned
    for ax, name in zip(axes, names):  # flat on the left
        grid = np.full((len(N_DIMENSIONS), len(N_SYLLABLES)), np.nan)
        learned = np.zeros_like(grid, dtype=int)
        for i, d in enumerate(N_DIMENSIONS):
            for j, s in enumerate(N_SYLLABLES):
                per_animal = times[name][(s, d)]
                grid[i, j] = np.median(per_animal)
                learned[i, j] = int((per_animal < cap).sum())
        # Episodes until learned = end of the first interval of the run below threshold.
        image = ax.imshow(np.ma.masked_where(grid >= cap, grid * interval), origin="lower",
                          cmap=cmap, aspect="auto",
                          norm=(matplotlib.colors.LogNorm(vmin=interval, vmax=cap * interval) if log
                                else matplotlib.colors.Normalize(vmin=0, vmax=slowest)))
        # (here "interval" is the measurement window in episodes)
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                never = grid[i, j] >= cap
                label = "never" if never else f"{grid[i, j] * interval / 1000:g}k"
                if learned[i, j] < N_ANIMALS:  # only flag cells where not every animal learned
                    label += f"\n({learned[i, j]}/{N_ANIMALS})"
                ax.text(j, i, label, ha="center", va="center", fontsize=10,
                        color="white" if (never or grid[i, j] * interval > (20000 if log else 0.5 * slowest))
                        else "black")
        ax.set_xticks(range(len(N_SYLLABLES)), N_SYLLABLES)
        ax.set_yticks(range(len(N_DIMENSIONS)), N_DIMENSIONS)
        ax.set_xlabel("Number of syllables")
        ax.set_title(name)
    axes[0].set_ylabel("Syllable dimensionality")
    cbar = fig.colorbar(image, ax=axes, shrink=0.9)
    cbar.set_label("Episodes until learned")
    if log:
        cbar.set_ticks([t for t in (500, 1000, 2500, 5000, 10000, 20000, 40000, 80000) if t >= interval])
        cbar.ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    cbar.ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:g}k"))
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.savefig(save_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def load_curves(folder, filename="curves.npz"):
    """Per name and cell, the list of per-animal curves (None if the file is missing)."""
    path = Path(folder) / filename
    if not path.exists():
        return None
    data = np.load(path)
    curves = {name: {} for name in NAMES}
    for key in data.files:
        name, s, d, _ = key.split("|")
        curves[name].setdefault((int(s), int(d)), []).append(data[key])
    return curves


def median_curve(per_animal):
    """Median and 25th/75th percentiles over animals at each window.

    Animals stop once everything is learned. An animal that has stopped keeps its
    last value (it stopped while below threshold), so every window covers all the
    animals. The curve ends where fewer than half of the animals were still running."""
    longest = max(len(c) for c in per_animal)
    stack = np.empty((len(per_animal), longest))
    still_running = np.zeros(longest)
    for i, c in enumerate(per_animal):
        stack[i, :len(c)] = c
        stack[i, len(c):] = c[-1]
        still_running[:len(c)] += 1
    keep = still_running >= len(per_animal) / 2
    median, low, high = np.percentile(stack, [50, 25, 75], axis=0)
    return median[keep], low[keep], high[keep]


def target_scales(cells, n_animals):
    """Per (n_syll, n_dim, animal): the RMS of the whole target and of each target
    syllable, i.e. what the relative errors were divided by. Rebuilt from the seeds,
    so raw RMSE can be recovered from saved relative curves without rerunning."""
    scales = {}
    for (s, d) in cells:
        for a in range(n_animals):
            params = with_defaults(dict(base_params, n_syllables=s, n_dimensions=d,
                                        seed=base_params["seed"] + a))
            target = np.asarray(init_models(params)["target"], dtype=float)
            scales[(s, d, a)] = (np.sqrt(np.mean(target ** 2)), np.sqrt(np.mean(target ** 2, axis=1)))
    return scales


def plot_error_curves(curves, interval, save_path, threshold, title, per_syllable=False, scales=None):
    """One panel per number of syllables (columns) and dimensionality (rows),
    with one line per model class (Flat orange, Hybrid gray, Hierarchical purple):
    median over animals of the median error per window, with the 25th to 75th
    percentile over animals shaded. With `scales` (from target_scales) the saved
    relative errors are converted back to raw RMSE."""
    names = [name for name in PLOT_ORDER if curves.get(name)]
    fig, axes = plt.subplots(len(N_DIMENSIONS), len(N_SYLLABLES),
                             figsize=(3 * len(N_SYLLABLES), 2.4 * len(N_DIMENSIONS) + 0.8),
                             sharex=True, sharey=True, squeeze=False)
    tops = []
    for row, d in enumerate(N_DIMENSIONS):
        for col, s in enumerate(N_SYLLABLES):
            ax = axes[row, col]
            for name in names:
                per_animal = curves[name][(s, d)]
                if scales is not None:  # back to raw RMSE (each animal's own target size)
                    per_animal = [c * (scales[(s, d, a)][1] if per_syllable else scales[(s, d, a)][0])
                                  for a, c in enumerate(per_animal)]
                if per_syllable:  # median over syllables first (order ignored)
                    per_animal = [np.median(c, axis=1) for c in per_animal]
                line, low, high = median_curve(per_animal)
                x = (np.arange(len(line)) + 1) * interval / 1000
                ax.fill_between(x, low, high, color=COLORS[name], alpha=0.18, linewidth=0)
                ax.plot(x, line, color=COLORS[name], lw=1.4,
                        label=name if row == 0 and col == 0 else None)
                tops.append(high.max())
            if row == 0:
                ax.set_title(f"{s} syllable" + ("s" if s > 1 else ""))
            if row == len(N_DIMENSIONS) - 1:
                ax.set_xlabel("Episodes (k)")
            if col == 0:
                ax.set_ylabel(f"{d}D\n{'RMSE' if scales is not None else 'Normalized RMSE'}")
    # y scale capped (a rare spike or a diverging high-dimension band may run off the
    # top): 2.5 relative, or the same cut in raw units (2.5 x the average target RMS)
    unit = 1.0 if scales is None else float(np.mean([v[0] for v in scales.values()]))
    axes[0, 0].set_ylim(0, min(max(tops) * 1.08, 2.5 * unit))
    # Points sit at the END of their window (first point = interval), so the axis
    # starts at 0 and the first point is visibly offset from it.
    axes[0, 0].set_xlim(0, MAX_INTERVALS * interval / 1000)
    axes[0, 0].legend(fontsize=7, loc="upper right")
    n_runs = len(curves[names[0]][(N_SYLLABLES[0], N_DIMENSIONS[0])])
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.995, va="top")
    fig.text(0.5, 0.955, f"Line = median, shading = 25th to 75th percentile, n = {n_runs} runs per condition",
             ha="center", va="top", fontsize=9, color="dimgray")
    fig.savefig(save_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def draw_all(folder, curves, syllable_curves, threshold, interval):
    """Save the whole-song heatmap and, if available, the syllable heatmap, on a
    linear color scale. File names include the threshold and the sustain
    (number of windows in a row), so different settings never overwrite each other."""
    tag = f"thr{threshold:g}_sustain{PERSIST}"
    path = folder / f"learning_efficiency_{tag}.png"
    plot_heatmaps(sequence_times(curves, threshold), interval, path,
                  title="Learning efficiency: whole song", log=False)
    print("saved", path)
    path = folder / f"error_curves_song_{tag}.png"
    plot_error_curves(curves, interval, path, threshold, "Whole-song error over learning")
    print("saved", path)
    if syllable_curves is not None:
        path = folder / f"syllable_learning_{tag}.png"
        plot_heatmaps(syllable_times(syllable_curves, threshold), interval, path,
                      title="Learning efficiency: syllable coverage (median target, any order)", log=False)
        print("saved", path)
        path = folder / f"error_curves_syllable_{tag}.png"
        plot_error_curves(syllable_curves, interval, path, threshold,
                          "Syllable coverage error: best-matching sung syllable per target (median over targets)",
                          per_syllable=True)
        print("saved", path)
        if (folder / "state_errors.npz").exists() and (folder / "state_shares.npz").exists():
            path = folder / f"error_curves_precision_{tag}.png"
            plot_error_curves(precision_curves(folder), interval, path, threshold,
                              "Syllable precision error: closest target per sung syllable (usage-weighted)")
            print("saved", path)


if __name__ == "__main__":
    interval = WINDOW  # episodes per measurement window

    if len(sys.argv) > 1 and sys.argv[1] == "replot":
        folder = Path(sys.argv[2])
        threshold = float(sys.argv[3]) if len(sys.argv) > 3 else THRESHOLD
        with open(folder / "settings.json") as handle:
            saved = json.load(handle)
        original = saved["threshold"]
        # Use the grid, window and persistence the folder was run with (older
        # folders used one consolidation interval, 2,500 episodes, as the window).
        N_SYLLABLES = tuple(saved["n_syllables"])
        N_DIMENSIONS = tuple(saved["n_dimensions"])
        interval = saved.get("window", saved["consolidation_interval"])
        MAX_INTERVALS = saved["max_intervals"]
        PERSIST = saved["persist"]
        if len(sys.argv) > 4:  # optional shorter persistence (windows), e.g. replot <folder> 0.2 8
            if int(sys.argv[4]) > saved["persist"]:
                sys.exit(f"Sweep was run with persistence {saved['persist']}; a longer one needs a rerun.")
            PERSIST = int(sys.argv[4])
        if threshold < original:
            sys.exit(f"Sweep was run with threshold {original}; a lower threshold ({threshold}) needs a rerun.")
        draw_all(folder, load_curves(folder), load_curves(folder, "syllable_curves.npz"),
                 threshold, interval)
        sys.exit(0)

    threshold = float(sys.argv[1]) if len(sys.argv) > 1 else THRESHOLD
    # Optional second argument "fix": syntax learning delayed to 7,500 episodes
    # and syntax noise 1.0 -> 0.3 (found to help the hierarchical agent with
    # many syllables). The flat agent's syntax loop is inert, so it is unaffected.
    # Optional "best": the fix plus a hierarchical ratchet slowed with the number
    # of syllables (ratchet_c = 2; gave 5/5 at 7 syllables in a pilot).
    mode = sys.argv[2] if len(sys.argv) > 2 else ""
    if "test" in sys.argv:  # 1 animal per cell, full dims and syllables
        N_ANIMALS = int(os.environ.get("LE_N_ANIMALS", 1))
    if "quick" in sys.argv:  # quick test: 1 and 3 syllables, 4 and 16 dims, 5 animals
        N_SYLLABLES, N_DIMENSIONS, N_ANIMALS = (1, 3), (4, 16), 5
    use_fix = mode in ("fix", "best")
    overrides = dict(
        syntax_delay_episodes=7500, epsilon_syntax=1.0, epsilon_syntax_end=0.3,
    ) if use_fix else dict()
    if mode == "best":
        overrides["ratchet_c"] = 2.0
    cells = [(s, d) for d in N_DIMENSIONS for s in N_SYLLABLES]
    tasks = [(cell, a, threshold, overrides) for cell in cells for a in range(N_ANIMALS)]
    curves = {name: {cell: [] for cell in cells} for name in NAMES}
    syllable_curves = {name: {cell: [] for cell in cells} for name in NAMES}
    state_errors = {name: {cell: [] for cell in cells} for name in NAMES}
    state_shares = {name: {cell: [] for cell in cells} for name in NAMES}
    with ProcessPoolExecutor() as pool:
        futures = [pool.submit(run_one_logged, task) for task in tasks]
        began = time.time()
        pending = set(futures)
        while pending:
            finished, pending = wait(pending, timeout=60, return_when=FIRST_COMPLETED)
            print(f"progress: {len(futures) - len(pending)}/{len(futures)} jobs done, "
                  f"{(time.time() - began) / 60:.1f} min elapsed", flush=True)
        for (cell, _, _, _), out in (future.result() for future in futures):  # in task order
            for name in NAMES:
                curves[name][cell].append(out[name][0])
                syllable_curves[name][cell].append(out[name][1])
                state_errors[name][cell].append(out[name][2])
                state_shares[name][cell].append(out[name][3])

    out_dir = make_output_dir({"best": "learning_efficiency", "fix": "learning_efficiency_syntax_fix"}
                              .get(mode, "learning_efficiency"))
    np.savez(out_dir / "curves.npz", **{
        f"{name}|{s}|{d}|{a}": curve
        for name in NAMES for (s, d) in cells for a, curve in enumerate(curves[name][(s, d)])
    })
    np.savez(out_dir / "syllable_curves.npz", **{
        f"{name}|{s}|{d}|{a}": curve
        for name in NAMES for (s, d) in cells for a, curve in enumerate(syllable_curves[name][(s, d)])
    })
    # Raw per-state errors and usage shares (windows, states[, targets]) so the
    # terminal-state rule can be redone without rerunning.
    np.savez(out_dir / "state_errors.npz", **{
        f"{name}|{s}|{d}|{a}": e
        for name in NAMES for (s, d) in cells for a, e in enumerate(state_errors[name][(s, d)])
    })
    np.savez(out_dir / "state_shares.npz", **{
        f"{name}|{s}|{d}|{a}": e
        for name in NAMES for (s, d) in cells for a, e in enumerate(state_shares[name][(s, d)])
    })
    with open(out_dir / "settings.json", "w") as handle:
        json.dump({
            "min_state_share": MIN_STATE_SHARE,
            "n_syllables": N_SYLLABLES, "n_dimensions": N_DIMENSIONS, "n_animals": N_ANIMALS,
            "max_intervals": MAX_INTERVALS, "threshold": threshold, "persist": PERSIST,
            "stop_persist": STOP_PERSIST, "window": WINDOW, "consolidation_interval": base_params["consolidation_interval"],
            "overrides": overrides,
        }, handle, indent=2)
    draw_all(out_dir, curves, syllable_curves, threshold, interval)
    print("Output folder:", out_dir)
