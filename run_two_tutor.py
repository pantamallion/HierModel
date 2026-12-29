"""2Tutor experiment: normal learning, then the target changes (any two
positions swap and one of the swapped syllables changes slightly, e.g. A B C
becomes A C# B) and training continues. Which positions swap and which syllable
shifts is chosen per animal (and is the same for its hierarchical and flat
agents). Same params as run_natural.py otherwise.

Run from the HierModel folder:  uv run python run_two_tutor.py [n_runs]
"""

import sys

from hiermodel.tutor_experiment import run_two_tutor_experiment
from run_natural import params

two_tutor_params = {
    **params,
    # Same clip schedule as everywhere else (1 up to 5, one step per 3
    # consolidations for both agents). At the switch the hierarchical agent's
    # clip drops back to 1 (logits pulled in right away); the schedule then
    # carries on. None = no reset.
    "tutor_switch_clip_hier": 1.0,
    "tutor_switch_clip_hold_hier": 10,  # stays at 1 for 10 consolidations (25,000 episodes), then +1 every 3 up to 5
    "tutor_switch_clip_hybr": None,
    "tutor_switch_clip_flat": None,
    "tutor_swap_positions": "random",   # any two positions swap (chosen per animal, same for both agents)
    "tutor_shift_position": "random",   # any one of the two swapped syllables shifts (e.g. C becomes C#)
    "tutor_shift_distance": 6.0,        # size of that change (about 40% of typical target spacing of about 14)
    "tutor_phase1_episodes_hier": 15000,  # switch point for the hierarchical agent (can differ from flat)
    "tutor_phase1_episodes_hybr": 30000,  # switch point for the hybrid agent
    "tutor_phase1_episodes_flat": 40000,  # switch point for the flat agent (waits for its acoustics to settle)
    "tutor_phase2_episodes_hier": 50000,    # episodes after the hierarchical agent's switch
    "tutor_phase2_episodes_hybr": 50000,    # episodes after the hybrid agent's switch
    "tutor_phase2_episodes_flat": 50000,    # episodes after the flat agent's switch
    # Pre-switch RPE analysis skips the same initial episodes as everywhere else
    # (first 5k for hierarchical and hybrid, 10k for flat); post-switch skips nothing.
    "tutor_phase1_exclude_first_n_episodes": 5000,
    "tutor_phase1_exclude_first_n_episodes_hier": 5000,
    "tutor_phase1_exclude_first_n_episodes_hybr": 5000,
    "tutor_phase1_exclude_first_n_episodes_flat": 10000,
    "tutor_phase2_exclude_first_n_episodes": 0,  # keep the re-learning in the phase-2 analysis
}

if __name__ == "__main__":
    n_runs = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    results = run_two_tutor_experiment(two_tutor_params, n_runs=n_runs, include_transitions=True)
    print("Output folder:", results["out_dir"])
