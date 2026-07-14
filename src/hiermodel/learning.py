"""Actor and critic classes for reinforcement learning."""

import numpy as np


class Actor:
    """Actor with additive noise exploration and a linear policy update."""

    def __init__(self, n_states, action_dimensions, epsilon, learning_rate, rng=None):
        self.n_states = n_states
        self.action_dimensions = action_dimensions
        self.epsilon = epsilon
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
        """Update the policy using reward prediction error."""
        if self.lesioned:
            return

        self.policy[state] += self.learning_rate * rpe * action
    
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