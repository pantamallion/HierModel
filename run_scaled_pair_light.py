"""Light scaled-pair test: one hierarchical animal, 50,000 episodes, at several
direction scales. The animal, its seed and which two targets form the scaled
pair are the same in every run, so only the scale changes. Each trajectory plot
names the odd target (the one not in the pair) and the scale in its title.

Run from the HierModel folder:  uv run python run_scaled_pair_light.py [scale ...]
"""
import sys
from concurrent.futures import ProcessPoolExecutor

from hiermodel.experiment_utils import init_models, make_output_dir, run_model, with_defaults
from hiermodel.plotting import plot_state_proportions, plot_trajectory
from run_natural import params as base_params

SCALES = (0.75, 1.0, 1.25)
PAIR = (0, 1)  # (reference, scaled), 0-based: the whole 2-syllable song
N_EPISODES = 50000
TARGET_NORM = 8.0  # base_params has 10; the random targets are rescaled to this norm
N_DIMENSIONS = 16
N_SYLLABLES = 2
JITTER = 0.0  # both states start at exactly the same point


def run_one(task):
    scale, out_dir = task
    params = with_defaults(dict(
        base_params, n_syllables=N_SYLLABLES, initial_jitter=JITTER, n_dimensions=N_DIMENSIONS, target_mode="scaled_pair",
        direction_scale=scale, close_pair=PAIR, target_norm=TARGET_NORM))
    inits = init_models(params)
    res = run_model(inits["hiermodel"], n_episodes=N_EPISODES,
                    consolidation_interval=params["consolidation_interval"],
                    syntax_delay_episodes=params["syntax_delay_episodes"])
    title = f"Hierarchical, scaled pair, direction scale {scale:g}"
    subtitle = (f"Positions {PAIR[0] + 1} and {PAIR[1] + 1} point the same direction from the start; "
                f"position {PAIR[1] + 1} is position {PAIR[0] + 1} scaled by {scale:g}x. "
                f"Two-syllable song, no start jitter. Target norm {TARGET_NORM:g}, {N_DIMENSIONS} dimensions.")
    plot_trajectory(res["songs"], res["states"], inits["target"], experiment_name=title,
                    subtitle=subtitle,
                    save_path=str(out_dir / f"hier_scaledpair_scale{scale:g}.png"), show=False)
    out = plot_state_proportions(res["states"], params["consolidation_interval"],
                                 experiment_name=title, show=False)
    out["fig"].text(0.5, 0.935, subtitle, ha="center", va="top", fontsize=9, color="dimgray")
    out["fig"].savefig(out_dir / f"hier_scaledpair_scale{scale:g}_proportions.png",
                       dpi=200, bbox_inches="tight")
    return scale


if __name__ == "__main__":
    scales = tuple(float(a) for a in sys.argv[1:]) or SCALES
    out_dir = make_output_dir(f"scaledpair_2syl_nojitter_{N_DIMENSIONS}d")
    with ProcessPoolExecutor() as pool:
        print(list(pool.map(run_one, [(s, out_dir) for s in scales])))
    print("Output folder:", out_dir)
