"""Helper functions shared across experiment scripts: building target/
initial sequences, constructing matched agents, running training, and
saving results (plots + params) into a timestamped output folder.
"""

import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np

from hiermodel.agents import FlatAgent, HierarchicalAgent, HybridAgent
from hiermodel.plotting import plot_rpe, plot_trajectory, plot_transitions, rpe_stats
from hiermodel.rpeanalysis import analyze

# ============================================================
# Target / initial sequence generation
# ============================================================

def make_target(
    n_syllables, n_dimensions, target_mean, target_std, rng_seed,
    norm=None, norm_noise=0.0,
):
    """Make target syllable vectors from a normal distribution with the
    given mean and standard deviation (absolute value is taken).

    norm : optional. If given, each target keeps its random direction but is
        rescaled to a Euclidean norm of norm * (1 + norm_noise * z), where z is
        a standard normal draw per target. For example norm=10 and
        norm_noise=0.05 gives norms that are loosely between 9 and 11.
    """
    rng = np.random.default_rng(rng_seed)
    target_sequence = rng.normal(
        loc=target_mean,
        scale=target_std,
        size=(n_syllables, n_dimensions),
    )
    target_sequence = np.abs(target_sequence)
    if norm:
        factors = norm * (1 + norm_noise * rng.normal(size=n_syllables))
        current = np.linalg.norm(target_sequence, axis=1)
        target_sequence = target_sequence * (factors / current)[:, None]
    return target_sequence


def make_target_two_close(
    n_syllables, n_dimensions, radius, pair_distance, rng_seed,
    close_pair=(0, 1), norm_jitter=0.0,
):
    """Make 3 target vectors that all have norm `radius` (distance from the
    origin), where two of them are exactly `pair_distance` apart and the
    third is much further from both.

    The close pair lives on the first half of the dimensions. The first is
    a random half-normal vector scaled to norm `radius`; the second is the
    first rotated by the angle that puts it exactly `pair_distance` away
    (still norm `radius`). The third is a random half-normal vector on the
    other half of the dimensions, so it is orthogonal to both and sits
    radius * sqrt(2) from each of them. `norm_jitter` (fraction, default 0)
    optionally perturbs each norm.

    close_pair : indices (into the target sequence) of the two close targets.
    """
    if n_syllables != 3:
        raise ValueError("make_target_two_close needs n_syllables == 3")
    if pair_distance >= 2 * radius:
        raise ValueError("pair_distance must be smaller than 2 * radius")

    rng = np.random.default_rng(rng_seed)
    half = n_dimensions // 2

    close_a = np.zeros(n_dimensions)
    close_a[:half] = np.abs(rng.normal(size=half))
    close_a = close_a / np.linalg.norm(close_a) * radius

    # A direction orthogonal to close_a, within the same dimensions.
    ortho = np.zeros(n_dimensions)
    ortho[:half] = rng.normal(size=half)
    unit_a = close_a / radius
    ortho = ortho - np.dot(ortho, unit_a) * unit_a
    ortho = ortho / np.linalg.norm(ortho)

    angle = 2 * np.arcsin(pair_distance / (2 * radius))
    close_b = np.cos(angle) * close_a + np.sin(angle) * radius * ortho

    far = np.zeros(n_dimensions)
    far[half:] = np.abs(rng.normal(size=n_dimensions - half))
    far = far / np.linalg.norm(far) * radius
    if np.linalg.norm(far - close_a) < 3 * pair_distance:
        raise ValueError("the far target is not clearly further than the close pair")

    vectors = [close_a, close_b, far]
    for index, vec in enumerate(vectors):
        jitter = 1 + norm_jitter * rng.uniform(-1, 1)
        vectors[index] = vec * jitter

    target = np.zeros((3, n_dimensions))
    far_index = ({0, 1, 2} - set(close_pair)).pop()
    target[close_pair[0]] = vectors[0]
    target[close_pair[1]] = vectors[1]
    target[far_index] = vectors[2]
    return target


def make_target_scaled_pair(
    n_syllables, n_dimensions, target_mean, target_std, rng_seed, start, direction_scale=None,
    pair=(0, 1), norm=None, norm_noise=0.0, second_norm=None, orthogonal_shift=0.0,
):
    """Random targets, except that one target lies in the same direction from
    the start point as another one, just a different distance along it.

    All targets are drawn as in make_target. Then target pair[1] is replaced by
        start + direction_scale * (target[pair[0]] - start),
    so (target[pair[1]] - start) points exactly the same way as
    (target[pair[0]] - start) and is direction_scale times as long. Values near
    1 put the two targets very close together; the others stay wherever the
    random draw put them.

    start : the point every state starts from (the shared initial output).
    pair : (reference, scaled) target indices.
    """
    target = make_target(n_syllables, n_dimensions, target_mean, target_std, rng_seed,
                         norm=norm, norm_noise=norm_noise)
    reference, scaled = pair
    start = np.asarray(start, dtype=float)
    if second_norm is not None:
        # Same direction from the start, but at the distance where the vector
        # itself has Euclidean norm second_norm: solve |start + d * unit| = second_norm for d > 0.
        unit = target[reference] - start
        unit = unit / np.linalg.norm(unit)
        along = float(start @ unit)
        discriminant = along ** 2 - float(start @ start) + second_norm ** 2
        distance = -along + np.sqrt(discriminant)
        if discriminant < 0 or distance <= 0:
            raise ValueError("no point on that ray from the start has the requested norm")
        target[scaled] = start + distance * unit
    else:
        target[scaled] = start + direction_scale * (target[reference] - start)
    if orthogonal_shift:
        # Then move it by orthogonal_shift (Euclidean length) in a random direction
        # perpendicular to the ray from the start, whatever the scale or norm was.
        # (After this the second target is no longer exactly on the ray, and its
        # norm is a little different from the nominal value.)
        ray = target[reference] - start
        ray = ray / np.linalg.norm(ray)
        shift = np.random.default_rng(rng_seed + 7).normal(size=n_dimensions)
        shift = shift - (shift @ ray) * ray
        target[scaled] = target[scaled] + orthogonal_shift * shift / np.linalg.norm(shift)
    return target


def choose_two_close_setup(params, n_positions, rng_seed):
    """For the two-close-targets experiment, resolve per animal which two
    target positions are the close pair and which of those two has the
    state that starts further out. If params["close_pair"] /
    params["initial_far_target"] are fixed values they are used as given;
    "random" draws them reproducibly from rng_seed. Returns
    (close_pair, far_target), 0-based, close_pair sorted."""
    rng = np.random.default_rng(rng_seed)

    pair = params.get("close_pair", (0, 1))
    if isinstance(pair, str) and pair == "random":
        pair = tuple(sorted(int(p) for p in rng.choice(n_positions, size=2, replace=False)))
    else:
        pair = tuple(pair)

    far = params.get("initial_far_target", pair[0])
    if isinstance(far, str) and far == "random":
        far = int(rng.choice(pair))
    return pair, int(far)


def make_tutor_target(target, swap_positions, shift_position, shift_distance, rng_seed):
    """Build the second tutor's target sequence from the first.

    Two positions swap and one of the two swapped syllables changes slightly.
    Example: A B C becomes A C# B (swap positions 2 and 3, and the syllable
    that was C moves to C#). Only that one syllable's vector changes; the
    others are untouched.

    swap_positions : the two 0-based positions that swap, e.g. (1, 2).
    shift_position : 0-based ORIGINAL position of the syllable that changes
        (must be one of the swapped positions).
    shift_distance : Euclidean size of the change, in a random direction.
    """
    first, second = swap_positions
    if shift_position not in (first, second):
        raise ValueError("shift_position must be one of the swapped positions")

    rng = np.random.default_rng(rng_seed)
    new_target = np.array(target, dtype=float, copy=True)

    direction = rng.normal(size=new_target.shape[1])
    direction = direction / np.linalg.norm(direction)
    new_target[shift_position] = new_target[shift_position] + direction * shift_distance

    new_target[[first, second]] = new_target[[second, first]]
    return new_target


def make_initial(n_syllables, n_dimensions, input_scale, rng_seed, jitter=0.0):
    """Make an initial motor output: one random vector, repeated for every
    syllable, plus an optional very slight independent jitter (standard
    deviation `jitter`) per syllable so the states are not exactly identical."""
    rng = np.random.default_rng(rng_seed)
    initial_seed = rng.normal(size=n_dimensions)
    initial_sequence = np.tile(initial_seed, (n_syllables, 1)) * input_scale
    initial = -np.abs(initial_sequence)
    if jitter:
        initial = initial + rng.normal(size=initial.shape) * jitter
    return initial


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
    HierarchicalAgent + HybridAgent + FlatAgent for an experiment.

    Returns a dict with keys: "initial", "target", "hiermodel", "hybridmodel",
    "flatmodel".
    """
    initial = make_initial(
        n_syllables=params["n_syllables"],
        n_dimensions=params["n_dimensions"],
        input_scale=params["input_scale"],
        rng_seed=params["seed"] + 1,
        jitter=params.get("initial_jitter", 0.0),
    )

    if params.get("target_mode", "random") == "two_close":
        target = make_target_two_close(
            n_syllables=params["n_syllables"],
            n_dimensions=params["n_dimensions"],
            radius=params["target_radius"],
            pair_distance=params["target_pair_distance"],
            close_pair=tuple(params.get("close_pair", (0, 1))),
            rng_seed=params["seed"],
        )
    elif params.get("target_mode") == "scaled_pair":
        pair = params.get("close_pair", (0, 1))
        if isinstance(pair, str) and pair == "random":  # drawn per animal, reproducibly
            pair = tuple(int(p) for p in np.random.default_rng(params["seed"] + 5).choice(
                params["n_syllables"], size=2, replace=False))
        target = make_target_scaled_pair(
            n_syllables=params["n_syllables"],
            n_dimensions=params["n_dimensions"],
            target_mean=params["target_mean"],
            target_std=params["target_std"],
            rng_seed=params["seed"],
            start=initial.mean(axis=0),
            direction_scale=params.get("direction_scale"),
            second_norm=params.get("second_target_norm"),
            orthogonal_shift=params.get("orthogonal_shift", 0.0),
            pair=tuple(pair),
            norm=params.get("target_norm"),
            norm_noise=params.get("target_norm_noise", 0.0),
        )
    else:
        target = make_target(
            n_syllables=params["n_syllables"],
            n_dimensions=params["n_dimensions"],
            target_mean=params["target_mean"],
            target_std=params["target_std"],
            rng_seed=params["seed"],
            norm=params.get("target_norm"),
            norm_noise=params.get("target_norm_noise", 0.0),
        )

    # Two-close-targets alternative to pushing a state's start further out: move that
    # state's TARGET by the same amount instead, leaving every state's start alone.
    # Pushing the start by factor f displaces it by (f - 1) * start; the matching change
    # in where the target sits relative to that start is the opposite displacement, so
    # the target moves by (1 - f) * start (start is negative, so the target moves up).
    moved_factor = params.get("moved_target_factor")
    if moved_factor and params.get("target_mode") == "two_close":
        moved = params.get("initial_far_target", params.get("close_pair", (0, 1))[0])
        target = np.array(target, dtype=float, copy=True)
        target[moved] = target[moved] + (1.0 - moved_factor) * initial.mean(axis=0)

    growth = params.get("ratchet_growth", "geometric")
    starting_bias = params["sequence_bias_log"] if growth == "log" else params["sequence_bias"]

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
        sequence_bias=starting_bias,
        ratchet_growth=growth,
        sequence_bias_scale=params["sequence_bias_scale_hier"],
        syntax_reward_decay=params.get("syntax_reward_decay", 0.8),
        epsilon_acoustic_end=params.get("epsilon_acoustic_end"),
        epsilon_acoustic_step=params.get("epsilon_acoustic_step", 0.0),
        epsilon_syntax_end=params.get("epsilon_syntax_end"),
        epsilon_syntax_step=params.get("epsilon_syntax_step", 0.0),
        consolidation_gain=params.get("consolidation_gain", 1.0),
        init_fn=params["init_fn"],
        motor_noise=params["motor_noise"],
        tanh_rpe=params["tanh_rpe"],
        prevent_self_transition=params["prevent_self_transition"],
        prevent_loops=params.get("prevent_loops", False),
        logit_clip=params.get("logit_clip_hier", params.get("logit_clip", 5.0)),
        logit_clip_step=params.get("logit_clip_step_hier", params.get("logit_clip_step", 0.0)),
        logit_clip_every=params.get("logit_clip_every_hier", params.get("logit_clip_every", 1)),
        logit_clip_max=params.get("logit_clip_max_hier", params.get("logit_clip_max")),
        rng=np.random.default_rng([params["seed"], 2]),
    )

    hybrid = HybridAgent(
        n_syllables=params["n_syllables"],
        n_dimensions=params["n_dimensions"],
        initial_output=initial,
        target_sequence=target,
        reward_type=params["reward_type"],
        epsilon_acoustic=params["epsilon_acoustic"],
        lr_actor_acoustic=params["lr_actor_acoustic"],
        lr_critic_acoustic=params["lr_critic_acoustic"],
        sequence_bias=starting_bias,
        ratchet_growth=growth,
        sequence_bias_scale=params.get("sequence_bias_scale_hybr", params["sequence_bias_scale_flat"]),
        epsilon_acoustic_end=params.get("epsilon_acoustic_end"),
        epsilon_acoustic_step=params.get("epsilon_acoustic_step", 0.0),
        # The flat agent's syntax loop is inert (output forced to zero) but is
        # given the same rates and noise schedule as the hierarchical one,
        # for consistency.
        epsilon_syntax=params["epsilon_syntax"],
        lr_actor_syntax=params["lr_actor_syntax"],
        lr_critic_syntax=params["lr_critic_syntax"],
        epsilon_syntax_end=params.get("epsilon_syntax_end"),
        epsilon_syntax_step=params.get("epsilon_syntax_step", 0.0),
        consolidation_gain=params.get("consolidation_gain", 1.0),
        init_fn=params["init_fn"],
        motor_noise=params["motor_noise"],
        tanh_rpe=params["tanh_rpe"],
        prevent_self_transition=params["prevent_self_transition"],
        prevent_loops=params.get("prevent_loops", False),
        logit_clip=params.get("logit_clip_hybr", params.get("logit_clip_flat", params.get("logit_clip", 5.0))),
        logit_clip_step=params.get("logit_clip_step_hybr", params.get("logit_clip_step_flat", params.get("logit_clip_step", 0.0))),
        logit_clip_every=params.get("logit_clip_every_hybr", params.get("logit_clip_every_flat", params.get("logit_clip_every", 1))),
        logit_clip_max=params.get("logit_clip_max_hybr", params.get("logit_clip_max_flat", params.get("logit_clip_max"))),
        rng=np.random.default_rng([params["seed"], 2]),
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
        sequence_bias=starting_bias,
        ratchet_growth=growth,
        sequence_bias_scale=params["sequence_bias_scale_flat"],
        epsilon_acoustic_end=params.get("epsilon_acoustic_end"),
        epsilon_acoustic_step=params.get("epsilon_acoustic_step", 0.0),
        # The flat agent's syntax loop is inert (output forced to zero) but is
        # given the same rates and noise schedule as the hierarchical one,
        # for consistency.
        epsilon_syntax=params["epsilon_syntax"],
        lr_actor_syntax=params["lr_actor_syntax"],
        lr_critic_syntax=params["lr_critic_syntax"],
        epsilon_syntax_end=params.get("epsilon_syntax_end"),
        epsilon_syntax_step=params.get("epsilon_syntax_step", 0.0),
        consolidation_gain=params.get("consolidation_gain", 1.0),
        init_fn=params["init_fn"],
        motor_noise=params["motor_noise"],
        tanh_rpe=params["tanh_rpe"],
        prevent_self_transition=params["prevent_self_transition"],
        prevent_loops=params.get("prevent_loops", False),
        logit_clip=params.get("logit_clip_flat", params.get("logit_clip", 5.0)),
        logit_clip_step=params.get("logit_clip_step_flat", params.get("logit_clip_step", 0.0)),
        logit_clip_every=params.get("logit_clip_every_flat", params.get("logit_clip_every", 1)),
        logit_clip_max=params.get("logit_clip_max_flat", params.get("logit_clip_max")),
        rng=np.random.default_rng([params["seed"], 2]),
    )

    # Two-close-targets option: one state that is keyed to a close target
    # starts slightly further out (further from all the targets). The same
    # state index is changed in both agents so they stay matched.
    far_factor = params.get("initial_far_factor")
    if far_factor and params.get("target_mode") == "two_close":
        close_target = params.get("initial_far_target", params.get("close_pair", (0, 1))[0])
        far_state = int(np.flatnonzero(hier.state_target_idx == close_target)[0])
        for agent in (hier, hybrid, flat):
            agent.motor_output.base_output[far_state] *= far_factor
        initial = initial.copy()
        initial[far_state - 1] *= far_factor

    return {
        "initial": initial,
        "target": target,
        "hiermodel": hier,
        "hybridmodel": hybrid,
        "flatmodel": flat,
    }


# ============================================================
# Training loop
# ============================================================

def run_model(
    model, n_episodes, consolidation_interval, checkpoint_episodes=None,
    start_episode=0, syntax_delay_episodes=None,
):
    """Run a model for n_episodes, consolidating on a fixed interval.

    checkpoint_episodes : list of int, optional
        Episode counts (1-indexed, matching `consolidation_interval`'s
        counting convention) at which to snapshot key model state --
        useful for verifying training dynamics mid-run (e.g. confirming
        transition_logits saturation progresses as expected) without
        needing to split the run into separate chunks (which, done
        naively, risks silently dropping earlier episodes' results if
        each chunk's output isn't accumulated).

    start_episode : int
        Global index of this call's first episode. Multi-phase runs (e.g.
        the lesion experiment) pass the number of episodes already run, so
        the consolidation schedule and the syntax-learning delay are
        counted on the global timeline and do not restart each phase.

    syntax_delay_episodes : int, optional
        Syntax learning is off for the first syntax_delay_episodes episodes
        of the global timeline (0 = learning from the very first episode).
        Defaults to `consolidation_interval`. RPEs are still computed and
        recorded while syntax learning is off.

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
    
    if syntax_delay_episodes is None:
        syntax_delay_episodes = consolidation_interval

    for episode in range(n_episodes):
        global_episode = start_episode + episode
        consolidate = (global_episode + 1) % consolidation_interval == 0
        
        update_syntax = global_episode >= syntax_delay_episodes
        song, states, syntax_rpes, acoustic_rpes = model.sing(consolidate=consolidate, update_syntax=update_syntax)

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

def with_defaults(params):
    """Return a copy of params with the documented defaults filled in, so
    they are recorded in the saved params JSON and used consistently.

    syntax_reward_decay : per-position decay of earlier errors in the
        hierarchical syntax reward (default 0.8).
    syntax_delay_episodes : syntax learning is off for this many episodes at
        the start of the global timeline (default: consolidation_interval).
    """
    out = dict(params)
    out.setdefault("syntax_reward_decay", 0.8)
    out.setdefault("syntax_delay_episodes", out["consolidation_interval"])
    out.setdefault("prevent_loops", False)
    out.setdefault("initial_jitter", 0.0)
    out.setdefault("logit_clip", 5.0)
    out.setdefault("logit_clip_hier", out["logit_clip"])
    out.setdefault("logit_clip_flat", out["logit_clip"])
    out.setdefault("logit_clip_step", 0.0)
    out.setdefault("logit_clip_every", 1)
    out.setdefault("logit_clip_max", None)
    out.setdefault("logit_clip_step_hier", out["logit_clip_step"])
    out.setdefault("logit_clip_step_flat", out["logit_clip_step"])
    out.setdefault("logit_clip_every_hier", out["logit_clip_every"])
    out.setdefault("logit_clip_every_flat", out["logit_clip_every"])
    out.setdefault("logit_clip_max_hier", out["logit_clip_max"])
    out.setdefault("logit_clip_max_flat", out["logit_clip_max"])
    out.setdefault("ratchet_growth", "geometric")
    out.setdefault("sequence_bias_log", 1.0)
    out.setdefault("epsilon_acoustic_end", None)
    out.setdefault("epsilon_acoustic_step", 0.0)
    out.setdefault("epsilon_syntax_end", None)
    out.setdefault("epsilon_syntax_step", 0.0)
    out.setdefault("consolidation_gain", 1.0)
    return out


def make_output_dir(base_name):
    """Create a timestamped output folder so repeat runs never overwrite
    each other. Returns the created Path.
    """
    timestamp = datetime.now().astimezone().strftime("%y%m%d%H%M")
    # run_all.py sets HIER_RUN_GROUP so all experiments of one run share a folder.
    group = os.environ.get("HIER_RUN_GROUP")
    parent = Path("results") / group if group else Path("results")
    out_dir = parent / f"{timestamp}_{base_name}"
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
        episode_offset=start,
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