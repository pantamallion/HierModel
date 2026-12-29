"""Scaled-pair, 2-syllable song: how much of the singing is state 2 over learning.

Many animals (seeds) per agent and per direction scale; zero start jitter, target
norm 8, 30,000 episodes (dimensions from SCALEDPAIR_DIMS, default 16). For each
1,000-episode window, the proportion of all syllables sung that came from state
2 (the second state; with 2 syllables, 0.5 means both states are sung equally).
One line per direction scale (black at scale 1, teal above 1, red below 1): every
run as a faint trace and the mean in bold. Each animal draws its own random first
target; the second target is that one scaled about the shared start point.

Two plots are written: all runs, and only the runs that stabilized (the
proportion varies by less than STABLE_RANGE over the last STABLE_WINDOWS windows).

Run from the HierModel folder:
  uv run python run_scaled_pair_norm.py [n_animals] [scale ...]
  uv run python run_scaled_pair_norm.py replot <folder>      (redraw from saved data)
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from hiermodel.experiment_utils import init_models, make_output_dir, run_model, with_defaults
from run_natural import params as base_params

SCALES = (4.0, 6.0, 8.0, 10.0, 12.0)  # norm of the second target (the first has TARGET_NORM)
N_ANIMALS = 5
PAIR = (0, 1)
N_EPISODES = 30000
WINDOW = 1000
TARGET_NORM = 8.0
ORTHOGONAL_SHIFT = 2.0  # extra shift of target 2, any direction perpendicular to the ray from the start
N_DIMENSIONS = int(os.environ.get("SCALEDPAIR_DIMS", 16))  # e.g. set SCALEDPAIR_DIMS=32
N_SYLLABLES = 2
JITTER = 0.0
STATE = 2  # which state's proportion is plotted
NAMES = ("Hierarchical",)  # add "Flat" back for the full comparison (its states stay at chance)
STABLE_WINDOWS = 5   # a run is stable if, over its last this-many windows ...
STABLE_RANGE = 0.05  # ... the proportion varies (max minus min) by less than this


def run_one(task):
    name, scale, animal = task
    params = with_defaults(dict(
        base_params, n_syllables=N_SYLLABLES, initial_jitter=JITTER, n_dimensions=N_DIMENSIONS,
        seed=base_params["seed"] + animal,
        target_mode="scaled_pair", second_target_norm=scale, orthogonal_shift=ORTHOGONAL_SHIFT,
        close_pair=PAIR, target_norm=TARGET_NORM))
    inits = init_models(params)
    model = inits["hiermodel" if name == "Hierarchical" else "flatmodel"]
    res = run_model(model, n_episodes=N_EPISODES,
                    consolidation_interval=params["consolidation_interval"],
                    syntax_delay_episodes=params["syntax_delay_episodes"])
    st = np.array([row[1:] for row in res["states"]])  # (episodes, positions), state of each syllable
    share = [np.mean(st[slice(begin, begin + WINDOW)] == STATE)
             for begin in range(0, N_EPISODES, WINDOW)]
    return task, np.array(share)


def is_stable(run):
    tail = np.asarray(run)[-STABLE_WINDOWS:]
    return bool(tail.max() - tail.min() < STABLE_RANGE)


def draw(shares, scales, path, stable_only):
    """shares[(name, scale)] -> (runs, windows). Saves one figure to path."""
    above = LinearSegmentedColormap.from_list("above", ["black", "#3aa89c"])
    below = LinearSegmentedColormap.from_list("below", ["black", "#c9525e"])

    def scale_color(norm):  # black = same norm as target 1, teal above it, its complement (red) below
        if norm >= TARGET_NORM:
            return above((norm - TARGET_NORM) / max(max(scales) - TARGET_NORM, 1e-9))
        return below((TARGET_NORM - norm) / max(TARGET_NORM - min(scales), 1e-9))

    n_animals = len(shares[(NAMES[0], scales[0])])
    fig, axes = plt.subplots(len(NAMES), 1, figsize=(3.6, 3.4 * len(NAMES) + 1.9),
                             sharex=True, sharey=True, squeeze=False)
    axes = axes[:, 0]
    x = (np.arange(N_EPISODES // WINDOW) + 1) * WINDOW / 1000
    kept_note = []
    for ax, name in zip(axes, NAMES):
        ax.axhline(0.5, color="gray", ls="--", lw=1.5, alpha=0.5, zorder=0)  # chance
        for scale in scales:
            values = np.array(shares[(name, scale)])
            if stable_only:
                keep = np.array([is_stable(run) for run in values])
                kept_note.append(f"{scale:g} = {keep.sum()}/{len(values)}")
                values = values[keep]
            if len(values) == 0:
                continue
            color = scale_color(scale)
            for run in values:  # every run, thin and transparent
                ax.plot(x, run, color=color, lw=0.8, alpha=0.12 if n_animals >= 50 else 0.35)
            ax.plot(x, values.mean(axis=0), color=color, lw=2.4, label=f"{scale:g}")  # bold mean
        ax.set_ylabel(f"{name}\nProportion of state {STATE}")
        ax.set_ylim(0, 1)
        ax.set_box_aspect(1)  # the plotted axes themselves are square
    axes[0].legend(fontsize=8, loc="upper right")
    axes[0].set_xlim(0, N_EPISODES / 1000)
    axes[-1].set_xlabel("Episodes (k)")
    lines = [
        f"Two-syllable scaled pair, {N_DIMENSIONS} dimensions, target norm {TARGET_NORM:g}, no start jitter",
        f"{WINDOW}-episode windows. Dashed line = chance (0.5).",
        f"Thin lines = individual runs, bold = mean, n = {n_animals} runs per condition.",
        f"Color = norm of target 2 (target 1 has norm {TARGET_NORM:g}); then shifted {ORTHOGONAL_SHIFT:g} at right angles.",
    ]
    if stable_only:
        lines.append(f"Only runs stable over the last {STABLE_WINDOWS} windows are shown "
                     f"(range < {STABLE_RANGE:g}).")
        lines.append("Kept per scale: " + ", ".join(kept_note))
    top = 0.82 if not stable_only else 0.78
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.suptitle(f"Proportion of state {STATE}\nsung over learning", fontsize=12,
                 fontweight="bold", y=0.995, va="top")
    fig.text(0.5, top + 0.10, "\n".join(lines), ha="center", va="top", fontsize=7, color="dimgray")
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


def draw_both(shares, scales, out_dir):
    draw(shares, scales, out_dir / "state2_proportion.png", stable_only=False)
    draw(shares, scales, out_dir / "state2_proportion_stable.png", stable_only=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "replot":
        folder = Path(args[1])
        data = np.load(folder / "state2_shares.npz")
        shares, found = {}, []
        for key in data.files:
            name, scale = key.split("|")
            shares[(name, float(scale))] = data[key]
            found.append(float(scale))
        draw_both(shares, tuple(sorted(set(found))), folder)
        sys.exit(0)

    n_animals = int(args[0]) if args else N_ANIMALS
    scales = tuple(float(arg) for arg in args[1:]) or SCALES
    tasks = [(name, scale, animal) for name in NAMES for scale in scales for animal in range(n_animals)]
    shares = {(name, scale): [] for name in NAMES for scale in scales}
    with ProcessPoolExecutor() as pool:
        for (name, scale, _), share in pool.map(run_one, tasks, chunksize=4):
            shares[(name, scale)].append(share)

    out_dir = make_output_dir(f"scaledpair_norm_shift_state2_{N_DIMENSIONS}d")
    np.savez(out_dir / "state2_shares.npz", **dict(
        (f"{name}|{scale:g}", np.array(values)) for (name, scale), values in shares.items()))
    draw_both(dict((pair, np.array(values)) for pair, values in shares.items()), scales, out_dir)
