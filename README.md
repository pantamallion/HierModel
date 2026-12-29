# HierModel

Simulation of birdsong learning by reinforcement. An agent learns to sing a tutor's song, a fixed sequence of syllables. We compare three agents that differ in how they represent the song, to see what a separately learned syntax (syllable order) adds.

## Model

- **Episode:** one song. The agent sings `n_syllables` syllables in order.
- **Syllable:** a vector of `n_dimensions` numbers (an acoustic feature vector).
- **State:** an internal unit that produces one kind of syllable. States 1..n are the syllable states; state 0 is the start. Each song is a walk through states, starting at 0.
- **Target:** the tutor's syllable vector for each position in the song. The song is learned when the syllables sung match the targets in the right order.
- **Transition logits:** a matrix of scores for moving from one state to the next. A softmax over a row gives the transition probabilities. Column 0 (return to start) is not used.

### Learning

- **Actor-critic:** each loop has an actor, which holds the current policy and adds exploration noise, and a critic, which predicts the reward. The reward prediction error (RPE) is the reward minus the prediction. The actor moves its policy toward the noisy action in proportion to the RPE.
- **Acoustic loop:** shapes the syllable each state produces. The reward is the negative RMSE between the sung syllable and its target.
- **Syntax loop:** shapes the transition logits. The reward depends on how well the recent syllables match the target order.
- **Consolidation:** every `consolidation_interval` episodes, the current policies are added onto the stored syllables and transition logits. Policies are not reset, so the stored values accumulate. The noise level also steps down if a schedule is set.
- **Ratchet:** part of each consolidation. In every row of the transition logits, the largest entry goes up by `sequence_bias` and all others go down by the same amount. `sequence_bias` is then multiplied by `sequence_bias_scale`. This makes the sequence more deterministic over time. A state's self-transition is never the one raised (`prevent_self_transition`).
- **Logit clip:** after each consolidation the logits are clipped to ±`logit_clip`. The limit starts at `logit_clip` and grows by `logit_clip_step` every `logit_clip_every` consolidations, up to `logit_clip_max`.

## Agents

| Agent | Acoustic reward | Sequence |
|---|---|---|
| **Flat** | Positional. The syllable sung at position *i* is compared with target *i*, whatever state produced it. | Syntax loop off. Starts from a weak random chain of transitions, which only the ratchet shapes. |
| **Hybrid** | Keyed. Each state is assigned one target and is rewarded for matching it. | Syntax loop off. The correct chain (start → state for target 1 → state for target 2 → ...) is written into the logits at the start with a small bias. With probability 1% (`CHAIN_ERROR_RATE`) a wrong order is seeded instead. The ratchet then locks it in. |
| **Hierarchical** | Keyed, as Hybrid. | Syntax loop on, starting after `syntax_delay_episodes`. |

Per-agent parameters use the suffixes `_hier`, `_hybr` and `_flat`.

## Experiments

All scripts run from the repository root. Shared parameters are in `run_natural.py`; the other scripts extend them.

| Script | What it does |
|---|---|
| `run_natural.py` | Learning with no perturbation. |
| `run_natural_two_close.py` | As above, but two of the three targets are close together (distance 3, targets have norm 10) and the third is far away. |
| `run_lesion.py {acoustic,syntax}` | Disables one loop partway through training (`pre_lesion_episodes`). |
| `run_two_tutor.py` | Second tutor. After normal learning the target song changes: two positions swap and one of the swapped syllables moves by `tutor_shift_distance` (A B C becomes A C# B). Training continues. |
| `run_two_close_moved_target.py` | Two-close targets, with the far target scaled by given factors. Reports the share of syllables sung by the state that started far from its target. `TWOCLOSE_MODE=start` applies the change from the start of training. |
| `run_learning_efficiency.py` | Sweep over number of syllables and dimensions, with many animals per cell. Reports episodes until the song is learned. |
| `run_all.py [n_runs] [natural 2close 2tutor 2tutor-reseed lesions]` | Runs the selected experiments into one folder. |

`run_two_close_far.py` and `run_scaled_pair_*.py` are older exploratory variants.

At the target switch in the second-tutor experiment:

- Flat: the new targets replace the old ones by position.
- Hybrid and Hierarchical: each state keeps its target, which is re-pointed to the closest vector in the new song. Hierarchical then relearns the order through its syntax loop.
- `2tutor-reseed` (Hybrid only): in addition, the transition logits are reset to their starting state and the chain for the new order is written in.

```bash
uv sync
uv run python run_all.py 5               # 5 animals per experiment
uv run python run_two_tutor.py 5
LE_N_ANIMALS=100 uv run python run_learning_efficiency.py 0.2 best
```

Without uv: `pip install -e .` (Python 3.11+, numpy, scipy, matplotlib).

Environment variables:

| Variable | Effect |
|---|---|
| `HIER_RUN_GROUP` | Write all outputs into `results/<value>/`. |
| `CHAIN_ERROR_RATE` | Probability of seeding a wrong order in Hybrid (default 0.01). |
| `LE_N_ANIMALS` | Animals per cell in the learning-efficiency sweep (default 100). |
| `LE_MAX_INTERVALS` | Maximum windows per run in the sweep (default 50). |

## Learning-efficiency measure

Training is cut into windows of 1,000 episodes. In each window, take the median sung syllable at each position, stack the positions into one vector, and compute its RMSE to the stacked target divided by the RMS of the target. The song is learned at the first window where this error is below 0.2 and stays below for the next two windows. A run stops after 15 windows below 0.2, or at 50 windows (50,000 episodes). Runs that never get there are assigned 51 windows.

A second measure counts syllables. Each state that produces at least 5% of the syllables in the final window is assigned the target it matches best, and the error is computed per target. This does not use the targets assigned to states.

## Results

`results/2612111924_full_run/` contains one run of every experiment with three agents each:

- `*_natural_learning`, `*_natural_learning_2close`
- `*_lesion_acoustic_at2500`, `*_lesion_syntax_at2000`
- `*_2tutor`, `*_2tutor_hybrid_reseed`
- `*_two_close_far_start`
- `*_learning_efficiency` (100 animals per cell)

Each folder has `{agent}_params.json` with the exact parameters, and plots per agent:

- `*_trajectory.png`: syllable values over training, one panel per song position, colored by state.
- `*_transitions.png`, `*_proportions.png`: transition probabilities and how often each state is sung, over training.
- `*_rpe_effects_pooled_*.png`: RPE of correct versus incorrect syllables and sequences, pooled over animals, aligned by time or by state.

`*_2tutor` folders also have `targets.json`, the targets before and after the switch for each animal.

## Parameters

| Parameter | Meaning |
|---|---|
| `n_syllables`, `n_dimensions` | Song length and syllable vector size. |
| `n_episodes`, `n_episodes_hybr`, `n_episodes_flat` | Training length, per agent. |
| `lr_actor_*`, `lr_critic_*` | Learning rates, for the `acoustic` and `syntax` loops. |
| `epsilon_*`, `epsilon_*_end`, `epsilon_*_step` | Exploration noise standard deviation, and the end value and step of its decay at each consolidation. |
| `consolidation_interval`, `consolidation_gain` | Episodes between consolidations; fraction of the policy added. |
| `sequence_bias`, `sequence_bias_scale_*` | Ratchet step and its per-consolidation multiplier. |
| `logit_clip`, `logit_clip_step`, `logit_clip_every`, `logit_clip_max` | Logit clip schedule (see Learning). |
| `syntax_reward_decay` | Syntax reward weight on a syllable `k` positions back is `decay**k`. |
| `syntax_delay_episodes` | Syntax loop does not update before this episode. |
| `target_mean`, `target_std`, `target_norm` | How targets are drawn (std is a standard deviation) and rescaled. |
| `exclude_first_n_episodes`, `exclude_last_n_episodes` | Episodes dropped from the RPE analysis. |
| `tutor_*` | Second-tutor settings: swapped positions, shifted syllable and distance, episodes before and after the switch, `tutor_hybrid_reseed`. |

## Notes

- A fixed `sequence_bias` is spread over more competing transitions as `n_syllables` grows, so the ratchet is stronger with more syllables.
- Targets that are close together, or close to the shared starting output, make states hard to tell apart, and a state can drop out of the song.
