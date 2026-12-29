# HierModel

A reinforcement-learning simulation of birdsong learning. A simulated bird learns to sing a sequence of syllables that matches a tutor's song. Three agent types are compared to test whether a separate, learned syntax pathway (which syllable follows which) speeds up and stabilizes learning compared with acoustic-only learning.

## Agents

All agents share one acoustic actor-critic loop that moves each state's output toward its target vector. They differ in how targets are assigned and whether syntax is learned.

| Agent | Targets / reward | Sequence (syntax) |
|---|---|---|
| **Flat** | Positional: the syllable sung at position *i* is compared with target *i*, whatever the state. | Not learned. Starts from a weak random chain; only the consolidation ratchet shapes it. |
| **Hybrid** | Keyed: each state is assigned one target and aims at it. | Not learned. The correct feedforward chain is seeded from the start (rarely, 1% by default, a wrong order is seeded instead). The ratchet only locks it in. |
| **Hierarchical** | Keyed, as Hybrid. | Learned by a separate syntax actor-critic, rewarded on how well the recent syllables match the target order. |

**Consolidation.** Every `consolidation_interval` episodes the current acoustic and syntax policies are added onto the base song and transition logits (policies are not reset). A ratchet then strengthens each state's currently strongest transition, and logits are clipped to a limit that grows on a schedule. Syntax learning starts only after `syntax_delay_episodes`.

**Target switch (2Tutor).** The tutor's song changes mid-training: two positions swap and one swapped syllable shifts slightly (A B C → A C# B).
- Flat: the new targets replace the old ones by position.
- Hybrid and Hierarchical: each state keeps its target but re-points to the closest vector in the new sequence. The Hierarchical agent's syntax then relearns the new order.
- Hybrid variant (`tutor_hybrid_reseed`): at the switch the sequence is also reset to its initial condition and the new order is seeded.

## Layout

| Path | Contents |
|---|---|
| `src/hiermodel/agents.py` | `BaseAgent`, `FlatAgent`, `HybridAgent`, `HierarchicalAgent`; rewards, `sing()` (one episode), `consolidate()`, `change_targets()` |
| `src/hiermodel/learning.py` | Linear `Actor` and `Critic` with additive-noise exploration and RPE updates |
| `src/hiermodel/motorpathway.py` | `SequenceGenerator` (state transitions, ratchet) and `MotorOutput` (state → acoustic vector); transition initializers |
| `src/hiermodel/experiment_utils.py` | Target construction, `init_models`, training loop, per-run analysis |
| `src/hiermodel/experiments.py` | `run_natural_learning`, `run_lesion_experiment` |
| `src/hiermodel/tutor_experiment.py` | `run_two_tutor_experiment` |
| `src/hiermodel/rpeanalysis.py` | Reward-prediction-error analysis (target assignment, quality scoring, quality-matched correct vs incorrect songs) |
| `src/hiermodel/plotting.py` | Trajectory, pooled-RPE, transition and state-proportion plots |
| `run_*.py` | Experiment entry points (below) |

## Experiments

Run from the repository root. Parameters live in the scripts (`run_natural.py` holds the shared set; the others extend it).

| Script | Experiment |
|---|---|
| `run_natural.py` | Natural learning, no perturbation |
| `run_natural_two_close.py` | Natural learning where two of three targets are close together |
| `run_lesion.py` | Acoustic or syntax pathway lesioned mid-training |
| `run_two_tutor.py` | 2Tutor target switch |
| `run_two_close_moved_target.py` | Two-close targets with the far target moved by a set factor; reports the share of syllables sung by the state that started far. `TWOCLOSE_MODE=start` moves the target at the start of training |
| `run_learning_efficiency.py` | Sweep over number of syllables × dimensionality, many animals per cell: episodes until the song is learned |
| `run_all.py [n_runs] [natural 2close 2tutor 2tutor-reseed lesions]` | Runs the selected experiments into one results group |

Other `run_*` scripts (`run_two_close_far.py`, `run_scaled_pair_*.py`) are exploratory variants.

```bash
uv sync
uv run python run_all.py 5                 # everything, 5 animals each
uv run python run_two_tutor.py 5
LE_N_ANIMALS=100 uv run python run_learning_efficiency.py 0.2 best
```

Without uv: `pip install -e .` (numpy, scipy, matplotlib; Python ≥ 3.11).

Environment variables: `HIER_RUN_GROUP` (write all outputs to `results/<group>/`), `CHAIN_ERROR_RATE` (Hybrid wrong-order seeding probability, default 0.01), `LE_N_ANIMALS` (animals per sweep cell, default 100), `LE_MAX_INTERVALS` (sweep length cap in consolidation intervals, default 50).

## Learning-efficiency metric

For each animal, after every window of 1,000 episodes, the median rendition at each position is compared with its target using a normalized RMSE. The song counts as learned once this stays below 0.2 for three consecutive windows. Training stops once 15 consecutive windows are below the threshold, or at the cap (animals that never get there are assigned the cap). A separate syllable metric labels each state from its end-of-training behaviour and reports target coverage and precision; it does not use the state-to-target keys.

## Results

`results/2612111924_full_run/` holds the reference run (three agents each, same parameters across experiments):

- `*_natural_learning`, `*_natural_learning_2close`, `*_lesion_acoustic_at2500`, `*_lesion_syntax_at2000`
- `*_2tutor` (target switch) and `*_2tutor_hybrid_reseed` (Hybrid reseeds the new order at the switch)
- `*_two_close_far_start`: far-state share for several moved-target factors
- `*_learning_efficiency`: 100 animals per cell; heatmaps and error curves (rows: dimension, columns: syllables; orange Flat, gray Hybrid, purple Hierarchical)

Each folder contains `{agent}_params.json` (exact parameters), per-animal trajectory / transition / proportion plots, and pooled RPE-effect plots (`time` and `state` alignment). 2Tutor folders also contain `targets.json` (the swap chosen per animal).

## Key parameters

| Parameter | Meaning |
|---|---|
| `n_syllables`, `n_dimensions` | Number of syllable states (1..n; state 0 is the start) and acoustic dimensionality |
| `n_episodes[_hybr/_flat]` | Training length, optionally per agent (suffixes `hier`, `hybr`, `flat` apply to most per-agent keys) |
| `lr_actor_*`, `lr_critic_*` | Learning rates for the acoustic / syntax loops |
| `epsilon_*` (`_end`, `_step`) | Standard deviation of exploration noise (not a probability), with an optional per-consolidation decay schedule |
| `consolidation_interval`, `consolidation_gain` | Episodes between consolidations; weight of the policy added to the base |
| `sequence_bias`, `sequence_bias_scale_*` | Ratchet strength and growth rate |
| `logit_clip`, `_step`, `_every`, `_max` | Transition-logit clip and its growth schedule |
| `syntax_reward_decay`, `syntax_delay_episodes` | Syntax reward weighting on earlier syllables; episode before which syntax does not update |
| `target_mean`, `target_std`, `target_norm` | Distribution the targets are drawn from (`target_std` is a true standard deviation) and their rescaled norm |
| `exclude_first_n_episodes`, `exclude_last_n_episodes` | Episodes trimmed before RPE pooling (per-agent versions available) |
| `pre_lesion_episodes` | Lesion time for the lesion experiments |
| `tutor_*` | 2Tutor settings: swap positions, shifted syllable and distance, episodes before / after the switch, per-agent switch clips, `tutor_hybrid_reseed` |

## Notes

- Consolidation accumulates by design: policies are added to the base and never reset, which produces the step-like changes at consolidation events.
- The actor update uses exploration noise only: `policy[state] += lr * rpe * (action - policy[state])`.
- Column 0 of `transition_logits` is the start state and is excluded from the ratchet.
- The ratchet's fixed `sequence_bias` is spread over more competing transitions as `n_syllables` grows, so winner-take-all dynamics sharpen with more syllables.
- Target spacing strongly affects stability: targets too close to each other or to the shared initial output make the syntax judgments sensitive to noise, and a state may drop out.
