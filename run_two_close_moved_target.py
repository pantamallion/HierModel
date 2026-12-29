"""Two-close-targets paradigm with a MOVED TARGET, Flat, Hybrid and Hierarchical agents.

Three targets of equal norm (radius 10): two are exactly 3 apart (the close pair,
positions drawn per animal) and the third is much further from both. One of the
two close targets (drawn per animal) is moved by the same amount that pushing its
state's start by the given factor would displace it: the target moves by
(1 - factor) * start, so factor 1 leaves it alone, factors above 1 move it away
from the start and factors below 1 toward it. Every state's start is left alone.
Each line is a factor; y is the share of all syllables sung in each 1,000-episode
window that came from the state keyed to the moved target (the state index from
the hierarchical agent's target assignment, used for both agents so they compare
like for like; for the Flat agent, whose states are not tied to targets, this is just
that state index). With 3 states, equal use gives chance = 1/3. Every run as a faint
trace, the mean in bold; Flat, Hybrid and Hierarchical top to bottom. Other settings are
the run_natural / run_natural_two_close ones (32 dimensions, start jitter 0.01).

Run from the HierModel folder:
  uv run python run_two_close_moved_target.py [n_animals] [factor ...]
  uv run python run_two_close_moved_target.py replot <folder> [crop_k]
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

from hiermodel.experiment_utils import (
    choose_two_close_setup, init_models, make_output_dir, run_model, with_defaults)
from run_natural_two_close import two_close_params

PUSHES = (0.5, 1.0, 1.5)
NAMES = ("Flat", "Hybrid", "Hierarchical")
MODEL_KEYS = {"Hierarchical": "hiermodel", "Hybrid": "hybridmodel", "Flat": "flatmodel"}
N_ANIMALS = 100
N_EPISODES = 30000
MODE = os.environ.get("TWOCLOSE_MODE", "target")  # "target" moves the target, "start" pushes the state start instead
BY_START = MODE == "start"
WINDOW = 1000
STABLE_WINDOWS = 5
STABLE_RANGE = 0.05


def run_one(task):
    name, push, animal = task
    params = dict(two_close_params, seed=two_close_params["seed"] + animal,
                  initial_far_factor=push if BY_START else None,
                  moved_target_factor=None if BY_START else push)
    pair, far = choose_two_close_setup(params, params["n_syllables"], rng_seed=params["seed"] + 5)
    params["close_pair"] = pair
    params["initial_far_target"] = far
    params = with_defaults(params)
    inits = init_models(params)
    far_state = int(np.flatnonzero(inits["hiermodel"].state_target_idx == far)[0])
    model = inits[MODEL_KEYS[name]]
    res = run_model(model, n_episodes=N_EPISODES,
                    consolidation_interval=params["consolidation_interval"],
                    syntax_delay_episodes=params["syntax_delay_episodes"])
    st = np.array([row[1:] for row in res["states"]])  # (episodes, positions), state of each syllable
    share = [np.mean(st[slice(begin, begin + WINDOW)] == far_state)
             for begin in range(0, N_EPISODES, WINDOW)]
    return task, np.array(share)


def is_stable(run, chance=1.0 / 3.0):
    """Stable near chance: over the last STABLE_WINDOWS windows every value is
    within STABLE_RANGE of chance (1/3), not merely steady somewhere."""
    tail = np.asarray(run)[-STABLE_WINDOWS:]
    return bool(np.all(np.abs(tail - chance) < STABLE_RANGE))


def draw(shares, pushes, path, stable_only, n_syllables=3, x_max_k=None):
    """shares[(name, push)] -> (runs, windows)."""
    above = LinearSegmentedColormap.from_list("above", ["black", "#3aa89c"])
    below = LinearSegmentedColormap.from_list("below", ["black", "#c9525e"])

    def color_for(push):  # black = 1 (not moved), teal above 1, its complement (red) below 1
        if push >= 1.0:
            return above((push - 1.0) / max(max(pushes) - 1.0, 1e-9))
        return below((1.0 - push) / max(1.0 - min(pushes), 1e-9))

    n_animals = len(shares[(NAMES[0], pushes[0])])
    fig, axes = plt.subplots(len(NAMES), 1, figsize=(3.8, 3.6 * len(NAMES) + 1.8),
                             sharex=True, sharey=True)
    x = (np.arange(N_EPISODES // WINDOW) + 1) * WINDOW / 1000
    kept_note = []
    for ax, name in zip(axes, NAMES):
        ax.axhline(1.0 / n_syllables, color="gray", ls="--", lw=1.5, alpha=0.5, zorder=0)  # chance
        for push in pushes:
            values = np.array(shares[(name, push)])
            if stable_only:
                keep = np.array([is_stable(run) for run in values])
                kept_note.append(f"{name} {push:g} = {keep.sum()}/{len(values)}")
                values = values[keep]
            if len(values) == 0:
                continue
            color = color_for(push)
            for run in values:
                ax.plot(x, run, color=color, lw=0.8, alpha=0.12 if n_animals >= 50 else 0.35)
            ax.plot(x, values.mean(axis=0), color=color, lw=2.4, label=f"{push:g}")
        what = "far-start" if BY_START else "moved-target"
        ax.set_ylabel(f"{name}\nProportion of the {what} state")
        ax.set_ylim(0, 1)
        ax.set_box_aspect(1)
    axes[0].set_xlim(0, x_max_k or N_EPISODES / 1000)
    axes[0].legend(fontsize=8, loc="upper right")
    axes[-1].set_xlabel("Episodes (k)")
    lines = [
        "Two-close-targets paradigm, 32 dimensions, 3 syllables, start jitter 0.01",
        f"{WINDOW}-episode windows. Dashed line = chance (1/3).",
        f"Thin lines = individual runs, bold = mean, n = {n_animals} runs per condition.",
        ("Color = factor on the state's start (1 = unchanged; above 1 pushed further out, below 1 pulled in)."
         if BY_START else
         "Color = how far the target is moved (1 = not moved; above 1 away from the start, below 1 toward it)."),
    ]
    if stable_only:
        lines.append(f"Only runs within {STABLE_RANGE:g} of chance (1/3) over the last {STABLE_WINDOWS} windows are shown.")
        lines.append("Kept: " + ", ".join(kept_note[:3]))
        lines.append("      " + ", ".join(kept_note[3:]))
    top = 0.88 if not stable_only else 0.85
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.suptitle("Proportion of the state\nthat starts far" if BY_START
                 else "Proportion of the state\nwhose target is moved", fontsize=12,
                 fontweight="bold", y=0.998, va="top")
    fig.text(0.5, top + 0.075, "\n".join(lines), ha="center", va="top", fontsize=7, color="dimgray")
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


def draw_both(shares, pushes, out_dir, x_max_k=None):
    tag = f"_{x_max_k:g}k" if x_max_k else ""
    draw(shares, pushes, out_dir / f"moved_target_proportion{tag}.png", stable_only=False, x_max_k=x_max_k)
    draw(shares, pushes, out_dir / f"moved_target_proportion_stable{tag}.png", stable_only=True, x_max_k=x_max_k)


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "replot":
        folder = Path(args[1])
        data = np.load(folder / "moved_target_shares.npz")
        shares = {}
        for key in data.files:
            name, push = key.split("|")
            shares[(name, float(push))] = data[key]
        crop = float(args[2]) if len(args) > 2 else None  # optional x-axis crop, in thousands of episodes
        draw_both(shares, tuple(sorted(set(push for _, push in shares))), folder, x_max_k=crop)
        sys.exit(0)

    n_animals = int(args[0]) if args else N_ANIMALS
    pushes = tuple(float(arg) for arg in args[1:]) or PUSHES
    tasks = [(name, push, animal) for name in NAMES for push in pushes for animal in range(n_animals)]
    shares = dict(((name, push), []) for name in NAMES for push in pushes)
    with ProcessPoolExecutor() as pool:
        for (name, push, _), share in pool.map(run_one, tasks, chunksize=4):
            shares[(name, push)].append(share)
    shares = dict((pair, np.array(values)) for pair, values in shares.items())

    out_dir = make_output_dir("two_close_far_start" if BY_START else "two_close_moved_target")
    np.savez(out_dir / "moved_target_shares.npz", **dict(
        (f"{name}|{push:g}", values) for (name, push), values in shares.items()))
    draw_both(shares, pushes, out_dir)
