"""Helper functions shared across experiment scripts: building target/
initial sequences, constructing matched agents, running training, and
saving results (plots + params) into a timestamped output folder.
"""

import json
from datetime import datetime
from pathlib import Path

import numpy as np

from hiermodel.agents import FlatAgent, HierarchicalAgent
from hiermodel.plotting import plot_rpe, plot_trajectory, plot_transitions, rpe_stats
from hiermodel.rpeanalysis import analyze

# ============================================================
# Target / initial sequence generation
# ============================================================

def make_target(n_syllables, n_dimensions, target_mean, target_std, rng_seed):
    """Make target syllable vectors from a normal distribution."""
    rng = np.random.default_rng(rng_seed)
    target_sequence = rng.normal(
        loc=target_mean,
        scale=np.sqrt(target_std),
        size=(n_syllables, n_dimensions),
    )
    return np.abs(target_sequence)


def make_initial(n_syllables, n_dimensions, input_scale, rng_seed):
    """Make an initial motor output: one random vector, repeated for every syllable."""
    rng = np.random.default_rng(rng_seed)
    initial_seed = rng.normal(size=n_dimensions)
    initial_sequence = np.tile(initial_seed, (n_syllables, 1)) * input_scale
    return -np.abs(initial_sequence)


def make_new_target(target, target_std, rng_seed=None):
    """Perturb one random target row by a fixed offset, then swap it with
    another random row (so the offset row ends up at the swapped-to index).
    """
    new_target = target.copy()
    rng = np.random.default_rng(rng_seed)
    i, j = rng.choice(len(new_target), size=2, replace=False)

    new_target[i] = new_target[i] + np.ones_like(new_target[j]) * target_std 
    new_target[i], new_target[j] = new_target[j], new_target[i]

    return new_target


# ============================================================
# Model construction
# ============================================================

def init_models(params):
    """Create the target sequence, initial motor output, and matched
    HierarchicalAgent + FlatAgent for an experiment.

    Returns a dict with keys: "initial", "target", "hiermodel", "flatmodel".
    """
    initial = make_initial(
        n_syllables=params["n_syllables"],
        n_dimensions=params["n_dimensions"],
        input_scale=params["input_scale"],
        rng_seed=params["seed"] + 1,
    )

    target = make_target(
        n_syllables=params["n_syllables"],
        n_dimensions=params["n_dimensions"],
        target_mean=params["target_mean"],
        target_std=params["target_std"],
        rng_seed=params["seed"],
    )

    hier = HierarchicalAgent(
        n_syllables=params["n_syllables"],
        n_dimensions=params["n_dimensions"],
        initial_output=initial,
        target_sequence=target,
        reward_type=params["reward_type"],
        epsilon_acoustic=params["epsilon_acoustic"],
        lr_actor_acoustic=params["lr_actor_acoustic"],
        lr_critic_acoustic=params["lr_critic_acoustic"],
        epsilon_syntax=params["epsilon_syntax"],
        lr_actor_syntax=params["lr_actor_syntax"],
        lr_critic_syntax=params["lr_critic_syntax"],
        sequence_bias=params["sequence_bias"],
        sequence_bias_scale=params["sequence_bias_scale_hier"],
        init_fn=params["init_fn"],
        motor_noise=params["motor_noise"],
        tanh_rpe=params["tanh_rpe"],
        prevent_self_transition=params["prevent_self_transition"],
        rng=np.random.default_rng(params["seed"]),
    )

    flat = FlatAgent(
        n_syllables=params["n_syllables"],
        n_dimensions=params["n_dimensions"],
        initial_output=initial,
        target_sequence=target,
        reward_type=params["reward_type"],
        epsilon_acoustic=params["epsilon_acoustic"],
        lr_actor_acoustic=params["lr_actor_acoustic"],
        lr_critic_acoustic=params["lr_critic_acoustic"],
        sequence_bias=params["sequence_bias"],
        sequence_bias_scale=params["sequence_bias_scale_flat"],
        init_fn=params["init_fn"],
        motor_noise=params["motor_noise"],
        tanh_rpe=params["tanh_rpe"],
        prevent_self_transition=params["prevent_self_transition"],
        rng=np.random.default_rng(params["seed"]),
    )

    return {
        "initial": initial,
        "target": target,
        "hiermodel": hier,
        "flatmodel": flat,
    }


# ============================================================
# Training loop
# ============================================================

def run_model(model, n_episodes, consolidation_interval, checkpoint_episodes=None):
    """Run a model for n_episodes, consolidating on a fixed interval.

    checkpoint_episodes : list of int, optional
        Episode counts (1-indexed, matching `consolidation_interval`'s
        counting convention) at which to snapshot key model state --
        useful for verifying training dynamics mid-run (e.g. confirming
        transition_logits saturation progresses as expected) without
        needing to split the run into separate chunks (which, done
        naively, risks silently dropping earlier episodes' results if
        each chunk's output isn't accumulated).

    Returns a dict with keys: "songs", "states", "rpe_syntax",
    "rpe_acoustic" (each a list, one entry per episode), plus
    "checkpoints": a dict mapping each requested episode count to a
    snapshot dict with keys "transition_logits", "actor_acoustic_policy",
    "actor_syntax_policy" (each a .copy() of the array at that point in
    training).
    """
    songs_all = []
    states_all = []
    syntax_rpes_all = []
    acoustic_rpes_all = []
    checkpoints = {}

    checkpoint_set = set(checkpoint_episodes) if checkpoint_episodes else set()
    
    start_syntaxLearning = consolidation_interval * 1 ### REMOVE

    for episode in range(n_episodes):
        consolidate = (episode + 1) % consolidation_interval == 0
        
        bSyntax = episode>start_syntaxLearning ### REMOVE
        song, states, syntax_rpes, acoustic_rpes = model.sing(consolidate=consolidate, update_syntax=bSyntax)

        songs_all.append(song)
        states_all.append(states)
        syntax_rpes_all.append(syntax_rpes)
        acoustic_rpes_all.append(acoustic_rpes)

        if (episode + 1) in checkpoint_set:
            checkpoints[episode + 1] = {
                "transition_logits": model.sequence_generator.transition_logits.copy(),
                "actor_acoustic_policy": model.actor_acoustic.policy.copy(),
                "actor_syntax_policy": model.actor_syntax.policy.copy(),
            }

    return {
        "songs": songs_all,
        "states": states_all,
        "rpe_syntax": syntax_rpes_all,
        "rpe_acoustic": acoustic_rpes_all,
        "checkpoints": checkpoints,
    }


# ============================================================
# Output folder and params saving
# ============================================================

def make_output_dir(base_name):
    """Create a timestamped output folder so repeat runs never overwrite
    each other. Returns the created Path.
    """
    timestamp = datetime.now().astimezone().strftime("%y%m%d%H%M")
    out_dir = Path("results") / f"{timestamp}_{base_name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def to_json_safe(params):
    """Return a copy of params with any non-JSON-serializable values
    (e.g. functions like init_fn) converted to a readable string, so the
    whole dict can be saved as JSON for the experiment record.
    """
    safe = {}
    for key, value in params.items():
        if callable(value):
            safe[key] = f"<function {value.__name__}>"
        elif isinstance(value, np.generic):
            safe[key] = value.item()
        else:
            safe[key] = value
    return safe


def save_params(params, out_dir, filename="params.json"):
    """Save params as a human-readable JSON file in out_dir."""
    safe_params = to_json_safe(params)
    with open(out_dir / filename, "w") as f:
        json.dump(safe_params, f, indent=2)


# ============================================================
# Concatenating multi-phase results
# ============================================================

def concat_results(results_list):
    """Concatenate results from sequential run_model calls into one
    continuous results dict (e.g. pre-perturbation + post-perturbation
    phases of the same model).

    Since each results dict's "songs"/"states"/"rpe_syntax"/"rpe_acoustic"
    are plain lists (one entry per episode), concatenation is just list
    concatenation, preserving chronological order.

    "checkpoints" from each phase are merged too, but note: checkpoint
    episode numbers are *relative to that phase's own run_model call*,
    not the combined timeline -- if phase 1 runs 1000 episodes and phase
    2 requests checkpoint_episodes=[500], that 500 refers to phase 2's
    500th episode (i.e. global episode 1500), not global episode 500.
    Keep this in mind when interpreting merged checkpoints, or pass
    already-globally-numbered checkpoint_episodes per phase to avoid
    ambiguity.
    """
    if len(results_list) == 1:
        return results_list[0]

    combined = {"songs": [], "states": [], "rpe_syntax": [], "rpe_acoustic": [], "checkpoints": {}}

    for results in results_list:
        for key in ("songs", "states", "rpe_syntax", "rpe_acoustic"):
            combined[key].extend(results[key])
        combined["checkpoints"].update(results["checkpoints"])

    return combined


# ============================================================
# Analyze + plot an already-complete results dict
# ============================================================

def analyze_plot(
    results, name, target, params, out_dir,
    include_trajectory=True, include_rpe=True, include_transitions=False,
):
    """Analyze and plot an already-complete results dict (from
    `run_model`, or `concat_results` across multiple phases). Does not
    run any training itself -- run the model(s) first, perturb /
    concatenate as needed, then call this once on the final results.

    Returns `results` unchanged, for convenience chaining.
    """
    print(f"Analyzing {name} model results")

    if include_trajectory:
        plot_trajectory(
            results["songs"],
            results["states"],
            target,
            experiment_name=f"{params.get('experiment_name', 'Experiment')}: {name}",
            save_path=str(out_dir / f"{name.lower()}_trajectory.png"),
            show=False,
        )
        print(f"[{name}] saved trajectory plot")

    if include_rpe:
        songs_arr = np.stack(results["songs"])
        states_arr = np.stack(results["states"])
        acoustic_rpes_arr = np.stack(results["rpe_acoustic"])
        syntax_rpes_arr = np.stack(results["rpe_syntax"])

        for alignment in ("time", "state"):
            analysis = analyze(
                songs_arr,
                states_arr,
                target,
                acoustic_rpes_arr,
                syntax_rpes_arr,
                alignment=alignment,
                mean_subtract_bulk=params["mean_subtract"],
                consolidation_interval=params["consolidation_interval"],
            )
            print(f"[{name}] ({alignment}) collisions:", analysis["collisions"])

            plot_rpe(
                state=states_arr[:, 1:],
                relative_quality=analysis["relative_quality"],
                is_correct=analysis["is_correct"],
                undetermined=analysis["undetermined"],
                bulk_rpe=analysis["bulk_rpe"],
                keep_correct=analysis["keep_correct"],
                keep_incorrect=analysis["keep_incorrect"],
                match_pvals=analysis["match_pvals"],
                experiment_name=f"{params.get('experiment_name', 'Experiment')}: {name}",
                alignment=alignment,
                mean_subtracted=params["mean_subtract"],
                exclude_first_n_episodes=params.get("exclude_first_n_episodes", 0),
                save_path=str(out_dir / f"{name.lower()}_rpe_effects_{alignment}.png"),
                show=False,
            )
            print(f"[{name}] saved rpe_effects_{alignment} plot")

    if include_transitions:
        states_arr = np.stack(results["states"])
        plot_transitions(
            states_arr,
            consolidation_interval=params["consolidation_interval"],
            experiment_name=f"{params.get('experiment_name', 'Experiment')}: {name}",
            save_path=str(out_dir / f"{name.lower()}_transition_matrices.png"),
            show=False,
        )
        print(f"[{name}] saved transition_matrices plot")

    return results


def analyze_run(results, target, alignment, mean_subtract, consolidation_interval,
                 exclude_first_n_episodes=0, exclude_last_n_episodes=0):
    songs_arr = np.stack(results["songs"])
    states_arr = np.stack(results["states"])
    acoustic_rpes_arr = np.stack(results["rpe_acoustic"])
    syntax_rpes_arr = np.stack(results["rpe_syntax"])

    n_episodes = songs_arr.shape[0]  # confirm this is really the episode axis

    
    start = exclude_first_n_episodes
    end = n_episodes - exclude_last_n_episodes

    songs_arr = songs_arr[start:end]
    states_arr = states_arr[start:end]
    acoustic_rpes_arr = acoustic_rpes_arr[start:end]
    syntax_rpes_arr = syntax_rpes_arr[start:end]


    analysis = analyze(
        songs_arr, states_arr, target, acoustic_rpes_arr, syntax_rpes_arr,
        alignment=alignment,
        mean_subtract_bulk=mean_subtract,
        consolidation_interval=consolidation_interval,
    )

    stats = rpe_stats(
        state=states_arr[:, 1:],
        relative_quality=analysis["relative_quality"],
        is_correct=analysis["is_correct"],
        undetermined=analysis["undetermined"],
        bulk_rpe=analysis["bulk_rpe"],
        keep_correct=analysis["keep_correct"],
        keep_incorrect=analysis["keep_incorrect"],
    )

    return stats, analysis["match_pvals"], analysis["collisions"]