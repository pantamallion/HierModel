"""Basic output pathway: syllable sequencing and acoustic motor output."""

import numpy as np
from hiermodel.utils import softmax


# ==== Transition matrix initializers ====

def zeros_init(n_states, n_syllables, rng):
    """Initialize all transitions at zero (default)."""
    return np.zeros((n_states, n_syllables + 1))


def random_init(n_states, n_syllables, rng, low=-0.001, high=0.001):
    """Initialize transitions with small random noise."""
    return rng.uniform(low, high, size=(n_states, n_syllables + 1))


def chain_init(n_states, n_syllables, rng, bias=0.01):
    """Initialize with a weak bias toward one random syllable chain."""
    logits = np.zeros((n_states, n_syllables + 1))
    order = np.concatenate(([0], rng.permutation(np.arange(1, n_syllables + 1))))
    logits[order[:-1], order[1:]] = bias
    return logits


# ==== Sequencing and motor output ====

class SequenceGenerator:
    """Generates syllable states from learned transition probabilities."""

    def __init__(self, n_syllables, sequence_bias, sequence_bias_scale, init_fn, rng=None, **init_kwargs):
        self.n_syllables = n_syllables
        self.n_states = n_syllables + 1
        self.sequence_bias = sequence_bias
        self.sequence_bias_scale = sequence_bias_scale
        self.rng = np.random.default_rng() if rng is None else rng

        self.transition_logits = init_fn(self.n_states, self.n_syllables, self.rng, **init_kwargs)

        # Null/start column stays exactly 0 (unused for real transitions).
        self.transition_logits[:, 0] = np.nan

        self.reset()

    def reset(self):
        """Reset the generator to the start state."""
        self.state = 0

    def step(self, syntax_action):
        """Choose the next syllable state."""
        # Column 0 is the unused start marker, so real states begin at column 1.
        logits = self.transition_logits[self.state,1:] + syntax_action
        probs = softmax(logits)

        self.state = self.rng.choice(np.arange(1, self.n_states), p=probs)
        return self.state

    def bias_strongest_transitions(self, prevent_self_transition):
        """Favor each row's strongest non-self transition, then favor each
        column's (target state's) strongest incoming source — ignoring
        column 0 (target state 1, which every state can reach) — to stop
        any single state from becoming a universal attractor."""
        logits = self.transition_logits[:, 1:]  # col c -> target state c+1

        # --- Row-wise pass: each source state picks its best non-self target ---
        row_choice = logits.copy()
        if prevent_self_transition:
            rows = np.arange(1, self.n_states)
            self_transition_cols = rows - 1
            row_choice[rows, self_transition_cols] = -np.inf

        max_per_row = np.max(row_choice, axis=1, keepdims=True)
        is_tied_best_row = row_choice == max_per_row
        best_next_state = np.array([
            self.rng.choice(np.flatnonzero(row)) for row in is_tied_best_row
        ])

        row_bias = np.full_like(logits, -self.sequence_bias)
        row_bias[np.arange(self.n_states), best_next_state] = self.sequence_bias
        logits += row_bias

        # # --- Column-wise pass: each target state (except state 1) picks its
        # # best incoming source, ignoring column 0 (target state 1) ---
        # col_logits = logits[:, 1:]  # col k -> target state k+2
        # col_choice = col_logits.copy()

        # if prevent_self_transition:
        #     cols = np.arange(col_logits.shape[1])
        #     self_transition_rows = cols + 2  # source == target state == k+2
        #     col_choice[self_transition_rows, cols] = -np.inf

        # max_per_col = np.max(col_choice, axis=0, keepdims=True)
        # is_tied_best_col = col_choice == max_per_col
        # best_prev_state = np.array([
        #     self.rng.choice(np.flatnonzero(is_tied_best_col[:, c]))
        #     for c in range(col_logits.shape[1])
        # ])

        # col_bias = np.full_like(col_logits, -self.sequence_bias)
        # col_bias[best_prev_state, np.arange(col_logits.shape[1])] = self.sequence_bias
        # logits[:, 1:] += col_bias

        self.sequence_bias *= self.sequence_bias_scale


class MotorOutput:
    """Converts a syllable state into an acoustic output vector."""

    def __init__(self, n_syllables, n_dimensions, initial_output, motor_noise=0, rng=None):
        self.n_syllables = n_syllables
        self.n_dimensions = n_dimensions
        self.n_states = n_syllables + 1
        self.motor_noise = motor_noise
        self.rng = np.random.default_rng() if rng is None else rng

        # Row 0 is an unused placeholder so state number matches row index.
        dummy_row = np.full((1, n_dimensions), np.nan)
        self.base_output = np.vstack([dummy_row, initial_output])

    def generate(self, state, acoustic_action):
        """Add motor noise/action to the base output for this state."""
        noise = self.rng.normal(size=self.n_dimensions) * self.motor_noise
        return self.base_output[state] + acoustic_action + noise