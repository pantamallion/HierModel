"""Natural-learning experiment with the params of the latest saved run
(results/2608251512_natural_learning), with target_std converted to a true
standard deviation (old saved value 25 was effectively a variance -> sd 5).

Run from the HierModel folder:  uv run python run_natural.py
"""

import sys

from hiermodel.experiments import run_natural_learning
from hiermodel.motorpathway import chain_init

params = {
    "n_syllables": 3,
    "seed": 525600,
    "n_dimensions": 32,
    "n_episodes": 30000,
    "n_episodes_hybr": 30000,  # hybrid agent trains for 30k, like the hierarchical (natural, 2close and lesion runs)
    "n_episodes_flat": 40000,  # flat agent (positional targets, no seeded chain) needs longer

    "lr_actor_acoustic": 0.05,
    "lr_critic_acoustic": 0.3,
    # Exploration noise schedule: starts at epsilon_*, and at each consolidation
    # drops by epsilon_*_step until it reaches epsilon_*_end, then stays there.
    "epsilon_acoustic": 0.8,
    "epsilon_acoustic_end": 0.2,
    "epsilon_acoustic_step": 0.1,

    "lr_actor_syntax": 0.01,
    "lr_critic_syntax": 0.2,
    "epsilon_syntax": 0.6,
    "epsilon_syntax_end": 0.2,
    "epsilon_syntax_step": 0.01,

    "consolidation_gain": 1.0,  # each consolidation adds gain x policy onto the base (1.0 = full policy; 0.5 tried)

    "consolidation_interval": 2500,
    "tanh_rpe": True,
    "reward_type": "keyed",
    "syntax_reward_decay": 0.0,  # per-position decay of earlier errors in the sequence reward (0 = only the latest syllable counts; 0.5 and 0 were tried)
    "syntax_delay_episodes": 0,  # syntax learning starts from episode 1

    "target_mean": 5,
    "target_std": 5.0,  # true standard deviation (old saved value 25 = variance)
    "target_norm": 10.0,        # each target is rescaled to norm 10 ...
    "target_norm_noise": 0.05,  # ... times (1 + 5% gaussian noise), so norms are about 9 to 11

    "sequence_bias": 0.0005,
    "sequence_bias_scale_hier": 5,  # matched to flat (was 1.01); hier results are insensitive to this
    "sequence_bias_scale_hybr": 5,
    "sequence_bias_scale_flat": 5,
    "ratchet_growth": "geometric",  # or "log": strength initial / (1 + k) at consolidation k
    "sequence_bias_log": 1.0,       # initial strength used when ratchet_growth is "log"
    "logit_clip": 1.0,              # transition logits are clipped to +/- this at the start (tried 1, 1.5, 3, 3.5, 4 and 5)
    "logit_clip_step": 1.0,         # clip schedule: after every `logit_clip_every` consolidations the clip may grow by this ...
    "logit_clip_every": 6,          # ... (6 consolidations = 15,000 episodes) ...
    "logit_clip_max": 1.0,          # ... up to this maximum (1.0 = no schedule: the clip stays at its start value)
    # Per-agent overrides of the schedule (they win over the three settings above):
    "logit_clip_step_hier": 1.0,    # hierarchical: matches the flat schedule here (2Tutor overrides it)
    "logit_clip_every_hier": 3,
    "logit_clip_max_hier": 5.0,
    "logit_clip_every_hybr": 3,     # hybrid: same as flat
    "logit_clip_max_hybr": 5.0,
    "logit_clip_every_flat": 3,     # flat: 1, 2, 3, 4, 5 -- one step per 3 consolidations (7,500 episodes)
    "logit_clip_max_flat": 5.0,

    "init_fn": chain_init,
    "mean_subtract": True,
    "input_scale": 1.0,
    "motor_noise": 0.0,

    "exclude_first_n_episodes": 5000,  # pooled RPE analyses skip the first 5k episodes (hierarchical and hybrid) ...
    "exclude_first_n_episodes_hier": 5000,
    "exclude_first_n_episodes_hybr": 5000,
    "exclude_first_n_episodes_flat": 10000,  # ... flat: the first 10k
    "exclude_last_n_episodes": 0,      # ... and nothing from the end
    "exclude_last_n_episodes_hier": 0,
    "exclude_last_n_episodes_hybr": 0,
    "exclude_last_n_episodes_flat": 0,
    "prevent_self_transition": True,
    "prevent_loops": True,       # ratchet follows one chain from the start state
    "initial_jitter": 0.01,      # very slight per-state jitter on the shared initial output
    "pre_lesion_episodes": 5000,
    "pre_lesion_episodes_acoustic": 2500,  # acoustic lesion at 2.5k (right at the first consolidation)
    "pre_lesion_episodes_syntax": 2000,    # syntax lesion at 2k (before the first consolidation, so nothing is baked in)
}

if __name__ == "__main__":
    n_runs = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    results = run_natural_learning(params, n_runs=n_runs, include_transitions=True)
    print("Output folder:", results["out_dir"])
