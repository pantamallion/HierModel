"""Natural-learning experiment where all 3 targets have the same magnitude
(norm 10), two of them (the targets for positions 1 and 3) are exactly 3
apart, and the target for position 2 is much further from both (orthogonal,
so 10 * sqrt(2), about 14.1, away). The state keyed to the position-3 target also starts slightly
further out. Same params as run_natural.py otherwise.

Run from the HierModel folder:  uv run python run_natural_two_close.py [n_runs]
"""

import sys

from hiermodel.experiments import run_natural_learning
from run_natural import params

two_close_params = {
    **params,
    "target_mode": "two_close",
    "target_radius": 10.0,         # every target has norm 10
    "target_pair_distance": 3.0,   # distance between the two close targets
    "close_pair": "random",        # which two positions have the close targets, drawn per animal (or e.g. (0, 2), 0-based)
    "initial_far_factor": 1.25,     # one state starts 25% further out ...
    "initial_far_target": "random",  # ... the state keyed to one of the two close targets, drawn per animal (or a 0-based index)
    "experiment_tag": "two close targets",  # shown in plot titles (the animal's choices are added to each title)
    "experiment_folder_tag": "2close",                           # short, used in the folder name
}

if __name__ == "__main__":
    n_runs = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    results = run_natural_learning(two_close_params, n_runs=n_runs, include_transitions=True)
    print("Output folder:", results["out_dir"])
