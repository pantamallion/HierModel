# HierModel

A reinforcement-learning simulation of birdsong learning, comparing a **hierarchical** agent (separate, learned acoustic and syntax pathways) against a **flat** agent (acoustic learning only, syntax fixed/inert). The model is used to study how differential learning rates across syllables, consolidation dynamics, and reward structure shape the emergence and stability of song sequences — including transient phases where only a subset of syllables are produced before the full repertoire stabilizes.

## Overview

Each simulated "animal" learns to produce a sequence of syllables (states) that approximate a target acoustic sequence. Learning happens on two coupled timescales:

- **Acoustic learning**: an actor-critic loop that shapes the motor output for each syllable state toward its assigned target vector.
- **Syntax learning**: a separate actor-critic loop that shapes the *transition* probabilities between states (which syllable follows which).

Periodically, a **consolidation** step folds the learned acoustic and syntax policies into a slowly-decaying base representation, making the song progressively more stable and deterministic — analogous to overnight consolidation in real birdsong learning, including a small ratchet effect that reinforces each state's currently-favored transitions.

The `FlatAgent` variant keeps the same acoustic learning loop but holds syntax fixed and inert, serving as a control for isolating acoustic-only effects.

## Module layout

| Module | Contents |
|---|---|
| `agents.py` | `BaseAgent`, `HierarchicalAgent`, `FlatAgent` — the core learning agents, reward functions, `sing()` (one episode) and `consolidate()` |
| `learning.py` | `Actor` and `Critic` — generic linear actor-critic building blocks with additive-noise exploration and RPE-based updates |
| `motorpathway.py` | `SequenceGenerator` (state transitions, transition-logit biasing) and `MotorOutput` (state → acoustic vector); transition-logit initializers (`zeros_init`, `random_init`, `chain_init`) |
| `experiment_utils.py` | Target/initial sequence construction, model setup (`init_models`), the training loop (`run_model`), result concatenation across phases, and per-run analysis/plotting helpers |
| `experiments.py` | Top-level experiment runners: `run_natural_learning` (no perturbation) and `run_lesion_experiment` (lesion acoustic or syntax pathway partway through training) |
| `rpeanalysis.py` | Reward-prediction-error (RPE) analysis pipeline: target assignment, acoustic quality scoring, sequence correctness, quality-matched correct/incorrect subsampling |
| `plotting.py` | All plotting: trajectory plots, pooled RPE-effect panels, transition-matrix heatmaps, state-proportion heatmaps |
| `utils.py` | Shared math helpers (`softmax`, `rmse`) |

## Installation

```bash
git clone <repo-url>
cd HierModel
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -e .
```

Requires `numpy`, `scipy`, and `matplotlib`. If the package isn't set up with a `pyproject.toml`/`setup.py` yet, install dependencies directly instead:

```bash
pip install numpy scipy matplotlib
```

and make sure `src/` (or wherever `hiermodel/` lives) is on your `PYTHONPATH`.

## Quick start

```python
from hiermodel.motorpathway import chain_init
from hiermodel.experiments import run_natural_learning

params = {
    "n_syllables": 3,
    "seed": 525600,
    "n_dimensions": 80,
    "n_episodes": 100000,

    "lr_actor_acoustic": 0.1,
    "lr_critic_acoustic": 0.2,
    "epsilon_acoustic": 0.4,

    "lr_actor_syntax": 0.01,
    "lr_critic_syntax": 0.2,
    "epsilon_syntax": 0.5,

    "consolidation_interval": 5000,
    "tanh_rpe": True,
    "reward_type": "keyed",

    "target_mean": 8,
    "target_std": 24,

    "sequence_bias": 0.001,
    "sequence_bias_scale_hier": 1.5,
    "sequence_bias_scale_flat": 5,

    "init_fn": chain_init,
    "mean_subtract": True,
    "input_scale": 1.0,
    "motor_noise": 0.0,

    "exclude_first_n_episodes": 10000,
    "exclude_last_n_episodes": 0,
    "prevent_self_transition": True,
    "pre_lesion_episodes": 10000,
}

results = run_natural_learning(params, n_runs=5, include_transitions=True)
print("Output folder:", results["out_dir"])
```

This trains 5 independent "animals" for both the Hierarchical and Flat agent, saving trajectory plots, transition/proportion heatmaps, and pooled RPE-effect panels into a timestamped folder under `results/`.

To instead simulate a mid-training lesion of one pathway:

```python
from hiermodel.experiments import run_lesion_experiment

results = run_lesion_experiment(params, lesion_target="syntax", n_runs=5)
# lesion_target: "acoustic" or "syntax"
```

## Key parameters

| Parameter | Meaning |
|---|---|
| `n_syllables` | Number of distinct syllable states (states are numbered 1..n_syllables; state 0 is the fixed start state) |
| `n_dimensions` | Dimensionality of the acoustic feature vectors |
| `lr_actor_*` / `lr_critic_*` | Learning rates for the acoustic/syntax actor and critic |
| `epsilon_acoustic` / `epsilon_syntax` | **Standard deviation** of exploration noise added in `Actor.act()` (not a probability) — keep these in a range comparable to the policy/logit scale (e.g. 0.4–0.5), not order-of-magnitude larger |
| `consolidation_interval` | Episodes between consolidation events, where learned policies are folded into the base song/transition system |
| `target_mean` / `target_std` | Distribution the acoustic targets are drawn from; wider `target_std` spreads out how far each syllable's target is from its shared initial value, which staggers acoustic convergence time across syllables |
| `sequence_bias` / `sequence_bias_scale_hier` / `sequence_bias_scale_flat` | Strength and growth rate of the transition-logit ratchet applied at each consolidation (see `SequenceGenerator.bias_strongest_transitions`) |
| `prevent_self_transition` | If True, a state's self-transition is still allowed to occur but can never be the transition that's actively reinforced by the ratchet |
| `exclude_first_n_episodes` / `exclude_last_n_episodes` | Episodes trimmed from the front/back of each run before RPE pooling/statistics — applied in `analyze_run` before any averaging, and echoed as a subtitle on the pooled RPE plot |
| `pre_lesion_episodes` | For `run_lesion_experiment`: how many episodes run before the targeted pathway is lesioned |

## Output

Each experiment run creates `results/<timestamp>_<experiment>/` containing:

- `hierarchical_params.json` / `flat_params.json` — the exact params used
- `{model}_run{i}_trajectory.png` — acoustic feature trajectories per syllable position, per animal
- `{model}_run{i}_transitions.png` / `_proportions.png` — transition-matrix and state-occurrence heatmaps over training (if `include_transitions=True`)
- `{model}_rpe_effects_pooled_{alignment}.png` — 5-panel pooled RPE-effect summary across all animals, for both `"time"` and `"state"` alignment conventions

## Development notes / gotchas

- **`epsilon_acoustic`/`epsilon_syntax` are noise standard deviations**, not probabilities — a value like `5` will swamp the policy signal with noise rather than "explore 5x more often."
- **Consolidation (`consolidate()`) uses a decayed running accumulation** (`transition_logits *= 0.5; += policy`, similarly for acoustic base output) rather than a hard overwrite, so a single early, noisy preference can't permanently saturate the system — but sustained, consistent preferences still compound and entrench over multiple consolidation events.
- **`bias_strongest_transitions`'s row-only ratchet doesn't scale flat across `n_syllables`**: the same fixed `sequence_bias` penalty gets spread across more "losing" alternatives as `n_syllables` grows, so winner-take-all dynamics get sharper with more syllables even with identical bias parameters. Consider scaling `sequence_bias` down (e.g. by `n_states - 2`) when changing `n_syllables`.
- **Target spacing (`target_std`) strongly affects stability**: targets too close to each other (and to the shared initial output) reduce the acoustic differentiation between syllables, making the syntax layer's judgments more sensitive to transient noise rather than real quality differences — this is often the difference between a stable multi-state run and one where a state permanently drops out.
- **Column 0 of `transition_logits` is the null/start state** and is excluded from `SequenceGenerator`'s bias logic entirely — no real state can be transitioned into it, so this isn't a gap in protection for a real syllable.

## Practicing dev tooling on this repo

Since this codebase already exists as plain files, a natural place to practice standard dev-tool workflows is right here, incrementally, rather than as a separate side project:

- **Version control**: if this isn't already a git repo, run `git init`, commit the current state, and start using feature branches for each experiment/parameter-tuning change (e.g. `git checkout -b fix/sequence-bias-scaling`) instead of editing in place. This also gives you a clean way to `git diff` between param/behavior changes when debugging effects like the ones explored in this project's development.
- **Packaging**: add a minimal `pyproject.toml` so `pip install -e .` works and `hiermodel` is importable from anywhere, instead of relying on being in the right working directory.
- **Testing**: `learning.py` and `utils.py` are the easiest starting points for unit tests (e.g. `softmax` sums to 1, `Actor.update` moves the policy in the expected direction for a known RPE sign) — a good place to practice `pytest` before tackling harder-to-test stochastic training loops.
- **Linting/formatting**: `ruff` or `black` + `flake8` are low-effort to add via a `pre-commit` config, and would catch things like the unused `min_transitions`/`normalize="all"` branches in `plotting.py` before they cause confusion later.
- **Notebooks vs. scripts**: since experiments are currently run via constructing a `params` dict and calling `run_natural_learning`/`run_lesion_experiment` directly, a `scripts/` or `experiments/` folder with one file per named experiment configuration (rather than re-pasting params in a notebook each time) would make old runs easier to reproduce and diff.
