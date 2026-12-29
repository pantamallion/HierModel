"""Lesion experiments using the same params as run_natural.py.

Run from the HierModel folder:
    uv run python run_lesion.py acoustic [n_runs]
    uv run python run_lesion.py syntax [n_runs]

The lesion happens after params["pre_lesion_episodes"] episodes.
"""

import sys

from hiermodel.experiments import run_lesion_experiment
from run_natural import params

if __name__ == "__main__":
    target = sys.argv[1]
    n_runs = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    run_params = dict(params)
    if len(sys.argv) > 3:  # optional: override when the lesion happens
        run_params["pre_lesion_episodes"] = int(sys.argv[3])
    results = run_lesion_experiment(run_params, lesion_target=target, n_runs=n_runs)
    print("Output folder:", results["out_dir"])
