"""Base agent: shared acoustic and sequencing components."""

import numpy as np

from hiermodel.motorpathway import SequenceGenerator, MotorOutput, zeros_init, chain_init, random_init
from hiermodel.learning import Actor, Critic
from hiermodel.utils import rmse


class BaseAgent:
    """Shared acoustic and syntax-sequencing setup for all agent variants."""

    def __init__(
        self,
        n_syllables,
        n_dimensions,
        lr_actor_acoustic,
        lr_critic_acoustic,
        epsilon_acoustic,
        sequence_bias,
        initial_output,
        target_sequence,
        init_fn=random_init,
        motor_noise=0,
        rng=None,
        **init_kwargs,
    ):
        self.n_syllables = n_syllables
        self.n_dimensions = n_dimensions
        self.n_states = n_syllables + 1
        self.rng = np.random.default_rng() if rng is None else rng

        self.sequence_generator = SequenceGenerator(
            n_syllables,
            sequence_bias,
            init_fn,
            rng=self.rng,
            **init_kwargs,
        )

        self.motor_output = MotorOutput(
            n_syllables,
            n_dimensions,
            initial_output,
            motor_noise=motor_noise,
            rng=self.rng,
        )

        self.actor_acoustic = Actor(
            self.n_states,
            n_dimensions,
            epsilon_acoustic,
            lr_actor_acoustic,
            rng=self.rng,
        )

        self.critic_acoustic = Critic(
            self.n_states,
            lr_critic_acoustic,
        )

        self.encode_targets(target_sequence, new=True)

    def encode_targets(self, target_sequence, new=True):
        """Assign each syllable state a target to aim for.

        If `new`, targets are assigned to states randomly (used at the
        start, before any targets exist). Otherwise, each old target vector
        is matched to its closest vector in the new `target_sequence`
        (which must be the same shape as the current one), and every state
        keeps its existing assignment but now points at that closest new
        match.
        """
        target_sequence = np.asarray(target_sequence)

        if new:
            self.target_idx = self.rng.permutation(len(target_sequence))
        else:
            # Match each old target vector to its closest new target vector.
            pairwise_rmse = np.sqrt(
                np.mean((self.target_sequence[:, None, :] - target_sequence[None, :, :]) ** 2, axis=2)
            )
            remap = np.argmin(pairwise_rmse, axis=1)  # old target index -> closest new target index
            self.target_idx = remap[self.target_idx]

        self.target_sequence = target_sequence

        # state 1, 2, 3, ... each gets assigned to one target index.
        self.state_target_keys = {
            state: self.target_idx[state - 1]
            for state in range(1, self.n_states)
        }

        # Array version: index by state number directly. State 0 is
        # unused, so keep it as -1.
        self.state_target_idx = np.full(self.n_states, -1, dtype=int)
        for state, idx in self.state_target_keys.items():
            self.state_target_idx[state] = idx