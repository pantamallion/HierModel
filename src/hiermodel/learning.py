"""Actor and critic classes for reinforcement learning."""

import numpy as np


class Actor:
    """Actor with additive noise exploration and a linear policy update."""

    def __init__(
        self, n_states, action_dimensions, epsilon, learning_rate, rng=None,
        epsilon_end=None, epsilon_step=0.0,
    ):
        """epsilon is the exploration noise scale at the start. If
        epsilon_end is given, `decay_epsilon()` (called at each consolidation)
        lowers epsilon by epsilon_step until it reaches epsilon_end, then it
        stays there. With epsilon_end=None the noise is constant."""
        self.n_states = n_states
        self.action_dimensions = action_dimensions
        self.epsilon = epsilon
        self.epsilon_end = epsilon_end
        self.epsilon_step = epsilon_step
        self.learning_rate = learning_rate
        self.rng = np.random.default_rng() if rng is None else rng

        self.policy = np.zeros((n_states, action_dimensions))
        self.lesioned = False

    def act(self, state):
        """Return the current policy action plus exploration noise, or zero if lesioned."""
        if self.lesioned:
            return np.zeros(self.action_dimensions)

        noise = self.rng.normal(size=self.action_dimensions) * self.epsilon
        return self.policy[state] + noise

    def update(self, state, action, rpe):
        """Update the policy using reward prediction error and the
        exploration noise: delta = lr * rpe * (action - policy), where
        `action` is the value returned by `act()` (policy + noise)."""
        if self.lesioned:
            return

        noise = action - self.policy[state]
        self.policy[state] += self.learning_rate * rpe * noise
    
    def decay_epsilon(self):
        """Step the noise scale down toward epsilon_end (never below it, and
        never raised if it already is at or below epsilon_end)."""
        if self.epsilon_end is not None and self.epsilon > self.epsilon_end:
            self.epsilon = max(self.epsilon - self.epsilon_step, self.epsilon_end)

    def lesion(self):
        self.lesioned = True
        self.policy = np.zeros_like(self.policy)


class Critic:
    """Critic with a simple linear value update."""

    def __init__(self, n_states, learning_rate, tanh_rpe):
        self.n_states = n_states
        self.learning_rate = learning_rate
        self.tanh_rpe = tanh_rpe

        self.value = np.zeros(n_states)

    def rpe(self, state, reward):
        """Return reward prediction error."""
        rpe = reward - self.value[state]
        if self.tanh_rpe:
            rpe = np.tanh(rpe)
        return rpe

    def update(self, state, rpe):
        """Update the state value using reward prediction error."""
        self.value[state] += self.learning_rate * rpe