"""Full run: natural learning, natural learning with two close targets,
2Tutor (target switch), acoustic lesion and syntax lesion (both at
params["pre_lesion_episodes"]). All use the params in run_natural.py.

Run from the HierModel folder:
    uv run python run_all.py [n_runs] [which ...]
where `which` is any of: natural 2close 2tutor lesions (default: all). The
groups are independent, so they can be run in separate processes in parallel.
"""

import os
import subprocess
import sys
from datetime import datetime

from hiermodel.experiments import run_lesion_experiment, run_natural_learning
from hiermodel.tutor_experiment import run_two_tutor_experiment
from run_natural import params
from run_natural_two_close import two_close_params
from run_two_tutor import two_tutor_params

if __name__ == "__main__":
    n_runs = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    tokens = sys.argv[2:] or ["natural", "2close", "2tutor", "lesions"]
    # "2tutor" uses the decay in the params (0); "2tutor:<decay>" runs a
    # variant with that sequence-reward decay, in its own _decay<x> folder.
    selected = set(tokens)

    # Parent process: pick one group folder (results/<timestamp>_full_run) and
    # run two worker processes in parallel that write into it.
    if "HIER_RUN_GROUP" not in os.environ:
        group = datetime.now().astimezone().strftime("%y%m%d%H%M") + "_full_run"
        env = {**os.environ, "HIER_RUN_GROUP": group}
        tutor_jobs = [[t] for t in sorted(selected) if t.startswith("2tutor")]
        jobs = [sorted(t for t in selected if not t.startswith("2tutor"))] + tutor_jobs
        procs = [
            subprocess.Popen([sys.executable, __file__, str(n_runs), *job], env=env)
            for job in jobs if job
        ]
        codes = [p.wait() for p in procs]
        print(f"\nAll experiments in: results/{group}")
        sys.exit(max(codes))

    folders = {}
    if "natural" in selected:
        folders["natural"] = run_natural_learning(
            params, n_runs=n_runs, include_transitions=True)["out_dir"]
    if "2close" in selected:
        folders["natural, two close targets"] = run_natural_learning(
            two_close_params, n_runs=n_runs, include_transitions=True)["out_dir"]
    for token in sorted(t for t in selected if t.startswith("2tutor")):
        if token == "2tutor-reseed":
            variant_params = {
                **two_tutor_params,
                "tutor_hybrid_reseed": True,
                "tutor_folder_suffix": "_hybrid_reseed",
            }
            label = "2Tutor (hybrid reseeds the new order at the switch)"
        elif ":" in token:
            decay = token.split(":", 1)[1]
            variant_params = {
                **two_tutor_params,
                "syntax_reward_decay": float(decay),
                "tutor_folder_suffix": f"_decay{decay}",
            }
            label = f"2Tutor (sequence reward decay {decay})"
        else:
            variant_params, label = two_tutor_params, "2Tutor"
        folders[label] = run_two_tutor_experiment(
            variant_params, n_runs=n_runs, include_transitions=True)["out_dir"]
    if "lesions" in selected:
        for target in ("acoustic", "syntax"):
            folders[f"lesion {target}"] = run_lesion_experiment(
                params, lesion_target=target, n_runs=n_runs, include_transitions=True)["out_dir"]

    print("\n=== Output folders ===")
    for name, folder in folders.items():
        print(f"{name}: {folder}")
