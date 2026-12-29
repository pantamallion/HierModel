"""Natural-learning experiment, scaled-pair version of the close-targets test.

Every state starts from the same point (plus the very slight jitter). Two of
the targets lie in the same direction from that start, one a tunable factor
(direction_scale) further along it than the other; the remaining targets are
random. Same params as run_natural.py otherwise.

Run from the HierModel folder:  uv run python run_natural_scaled_pair.py [n_runs] [direction_scale]
"""

import sys

from hiermodel.experiments import run_natural_learning
from run_natural import params

scaled_pair_params = {
    **params,
    "n_syllables": 3,
    "target_mode": "scaled_pair",
    "direction_scale": 1.3,   # the second target is 1.3x as far from the start as the first, same direction
    "close_pair": "random",   # (reference, scaled) positions, drawn per animal (or e.g. (0, 2), 0-based)
    "experiment_tag": "scaled pair",
    "experiment_folder_tag": "scaledpair",
}

if __name__ == "__main__":
    n_runs = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    if len(sys.argv) > 2:
        scaled_pair_params["direction_scale"] = float(sys.argv[2])
    results = run_natural_learning(scaled_pair_params, n_runs=n_runs, include_transitions=True)
    print("Output folder:", results["out_dir"])
