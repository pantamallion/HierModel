"""Original two-close-targets paradigm, hierarchical agent, with the proportion
of syllables sung by the state that starts far.

Three targets of equal norm (radius 10): two are exactly 3 apart (the close
pair, positions drawn per animal) and the third is much further from both. One
state, the one keyed to one of the two close targets (drawn per animal), starts
further out than the others: its initial output is multiplied by the push factor
(initial_far_factor). Each line is a push factor (1 = no push); y is the share of
all syllables sung in each 1,000-episode window that came from that far-start
state. With 3 states, equal use gives chance = 1/3. Every run as a faint trace,
the mean in bold. Other settings are the run_natural / run_natural_two_close ones
(32 dimensions, start jitter 0.01).

Run from the HierModel folder:
  uv run python run_two_close_far.py [n_animals] [push_factor ...]
  uv run python run_two_close_far.py replot <folder>
"""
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

PUSHES = (1.0, 1.25, 1.5, 2.0)
N_ANIMALS = 25
N_EPISODES = 30000
WINDOW = 1000
STABLE_WINDOWS = 5
STABLE_RANGE = 0.05


def run_one(task):
    push, animal = task
    params = dict(two_close_params, seed=two_close_params["seed"] + animal,
                  initial_far_factor=push)
    pair, far = choose_two_close_setup(params, params["n_syllables"], rng_seed=params["seed"] + 5)
    params["close_pair"] = pair
    params["initial_far_target"] = far
    params = with_defaults(params)
    inits = init_models(params)
    model = inits["hiermodel"]
    far_state = int(np.flatnonzero(model.state_target_idx == far)[0])
    res = run_model(model, n_episodes=N_EPISODES,
                    consolidation_interval=params["consolidation_interval"],
                    syntax_delay_episodes=params["syntax_delay_episodes"])
    st = np.array([row[1:] for row in res["states"]])  # (episodes, positions), state of each syllable
    share = [np.mean(st[slice(begin, begin + WINDOW)] == far_state)
             for begin in range(0, N_EPISODES, WINDOW)]
    return task, np.array(share)


def is_stable(run):
    tail = np.asarray(run)[-STABLE_WINDOWS:]
    return bool(tail.max() - tail.min() < STABLE_RANGE)


def draw(shares, pushes, path, stable_only, n_syllables=3):
    above = LinearSegmentedColormap.from_list("above", ["black", "#3aa89c"])

    def color_for(push):  # black = no push, teal = the largest push
        return above((push - 1.0) / max(max(pushes) - 1.0, 1e-9))

    n_animals = len(shares[pushes[0]])
    fig, ax = plt.subplots(figsize=(3.6, 5.5))
    x = (np.arange(N_EPISODES // WINDOW) + 1) * WINDOW / 1000
    ax.axhline(1.0 / n_syllables, color="gray", ls="--", lw=1.5, alpha=0.5, zorder=0)  # chance
    kept_note = []
    for push in pushes:
        values = np.array(shares[push])
        if stable_only:
            keep = np.array([is_stable(run) for run in values])
            kept_note.append(f"{push:g} = {keep.sum()}/{len(values)}")
            values = values[keep]
        if len(values) == 0:
            continue
        color = color_for(push)
        for run in values:
            ax.plot(x, run, color=color, lw=0.8, alpha=0.12 if n_animals >= 50 else 0.35)
        ax.plot(x, values.mean(axis=0), color=color, lw=2.4, label=f"{push:g}")
    ax.set_ylabel("Hierarchical\nProportion of the far-start state")
    ax.set_xlabel("Episodes (k)")
    ax.set_ylim(0, 1)
    ax.set_xlim(0, N_EPISODES / 1000)
    ax.set_box_aspect(1)
    ax.legend(fontsize=8, loc="upper right")
    lines = [
        "Two-close-targets paradigm, 32 dimensions, 3 syllables, start jitter 0.01",
        f"{WINDOW}-episode windows. Dashed line = chance (1/3).",
        f"Thin lines = individual runs, bold = mean, n = {n_animals} runs per condition.",
        "Color = how far the state is pushed back at the start (1 = not pushed).",
    ]
    if stable_only:
        lines.append(f"Only runs stable over the last {STABLE_WINDOWS} windows are shown "
                     f"(range < {STABLE_RANGE:g}).")
        lines.append("Kept per push: " + ", ".join(kept_note))
    top = 0.80 if not stable_only else 0.76
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.suptitle("Proportion of the state\nthat starts far", fontsize=12,
                 fontweight="bold", y=0.995, va="top")
    fig.text(0.5, top + 0.10, "\n".join(lines), ha="center", va="top", fontsize=7, color="dimgray")
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


def draw_both(shares, pushes, out_dir):
    draw(shares, pushes, out_dir / "far_state_proportion.png", stable_only=False)
    draw(shares, pushes, out_dir / "far_state_proportion_stable.png", stable_only=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "replot":
        folder = Path(args[1])
        data = np.load(folder / "far_state_shares.npz")
        shares = dict((float(name), data[name]) for name in data.files)
        draw_both(shares, tuple(sorted(shares)), folder)
        sys.exit(0)

    n_animals = int(args[0]) if args else N_ANIMALS
    pushes = tuple(float(arg) for arg in args[1:]) or PUSHES
    tasks = [(push, animal) for push in pushes for animal in range(n_animals)]
    shares = dict((push, []) for push in pushes)
    with ProcessPoolExecutor() as pool:
        for (push, _), share in pool.map(run_one, tasks, chunksize=4):
            shares[push].append(share)
    shares = dict((push, np.array(values)) for push, values in shares.items())

    out_dir = make_output_dir("two_close_far_state")
    np.savez(out_dir / "far_state_shares.npz", **dict(
        (f"{push:g}", values) for push, values in shares.items()))
    draw_both(shares, pushes, out_dir)
