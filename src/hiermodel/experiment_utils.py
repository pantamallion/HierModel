"""Small helper functions shared across experiment scripts."""

import numpy as np


def make_target_sequence(n_syllables, n_dimensions, target_mean, target_std, rng_seed):
    """Make target syllable vectors from a normal distribution."""
    rng = np.random.default_rng(rng_seed)
    target_sequence = rng.normal(
        loc=target_mean,
        scale=np.sqrt(target_std),
        size=(n_syllables, n_dimensions))
    
    return np.abs(target_sequence)


def make_initial_sequence(n_syllables, n_dimensions, input_scale, rng_seed):
    """Make an initial motor output: one random vector, repeated for every syllable."""
    rng = np.random.default_rng(rng_seed)
    initial_seed = rng.normal(size=n_dimensions)
    initial_sequence = np.tile(initial_seed, (n_syllables, 1)) * input_scale
    
    return -np.abs(initial_sequence)


def run_model(model, n_episodes, consolidation_interval):
    """Run a model for n_episodes, consolidating on a fixed interval."""
    songs_all = []
    states_all = []
    syntax_rpes_all = []
    acoustic_rpes_all = []

    for episode in range(n_episodes):
        consolidate = (episode + 1) % consolidation_interval == 0
        song, states, syntax_rpes, acoustic_rpes = model.sing(consolidate=consolidate)

        songs_all.append(song)
        states_all.append(states)
        syntax_rpes_all.append(syntax_rpes)
        acoustic_rpes_all.append(acoustic_rpes)

    return {
        "songs": songs_all,
        "states": states_all,
        "rpe_syntax": syntax_rpes_all,
        "rpe_acoustic": acoustic_rpes_all,
    }