"""Base agent: shared acoustic and sequencing components."""

from abc import ABC, abstractmethod

import numpy as np

from hiermodel.learning import Actor, Critic
from hiermodel.motorpathway import MotorOutput, SequenceGenerator
from hiermodel.utils import rmse

# ============================================================
# Shared base: acoustic + syntax setup, targets, sing/consolidate
# ============================================================

class BaseAgent(ABC):
    """Shared acoustic and syntax-sequencing setup for all agent variants."""

    def __init__(
        self,
        n_syllables,
        n_dimensions,
        initial_output,
        target_sequence,
        reward_type,
        epsilon_acoustic,
        lr_actor_acoustic,
        lr_critic_acoustic,
        epsilon_syntax,
        lr_actor_syntax,
        lr_critic_syntax,
        sequence_bias,
        sequence_bias_scale,
        init_fn,
        motor_noise,
        tanh_rpe,
        prevent_self_transition,
        rng=None,
        **init_kwargs,
    ):
        self.n_syllables = n_syllables
        self.n_dimensions = n_dimensions
        self.n_states = n_syllables + 1
        self.rng = np.random.default_rng() if rng is None else rng

        self.reward_type = reward_type
        self.tanh_rpe = tanh_rpe
        self.prevent_self_transition = prevent_self_transition

        self.sequence_generator = SequenceGenerator(
            n_syllables,
            sequence_bias,
            sequence_bias_scale,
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
            self.tanh_rpe,
        )

        # Flat agents still hold these, but with epsilon/lr set to 0
        # so they act as dead weight and never influence behavior.
        self.actor_syntax = Actor(
            self.n_states,
            self.n_states - 1,
            epsilon_syntax,
            lr_actor_syntax,
            rng=self.rng,
        )

        self.critic_syntax = Critic(
            self.n_states,
            lr_critic_syntax,
            self.tanh_rpe,
        )

        self.encode_targets(target_sequence, new=True)

    # -------------------- target encoding --------------------

    def encode_targets(self, target_sequence, new):
        """Dispatch target encoding based on reward_type."""
        if self.reward_type == "keyed":
            self.encode_keyed(target_sequence, new)
        elif self.reward_type == "all2all":
            self.encode_all2all(target_sequence)

    def encode_keyed(self, target_sequence, new):
        """Assign each syllable state a target to aim for.

        If `new`, targets are assigned to states randomly (used at the
        start, before any targets exist). Otherwise, each old target
        vector is matched to its closest vector in the new
        `target_sequence` (which must be the same shape as the current
        one), and every state keeps its existing assignment but now
        points at that closest new match.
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

    def encode_all2all(self, target_sequence):
        """Build dyads: each consecutive pair of target vectors."""
        self.target_sequence = np.asarray(target_sequence)
        self.dyads = [self.target_sequence[i:i + 2] for i in range(len(self.target_sequence) - 1)]

    # -------------------- reward (subclass-specific) --------------------

    @abstractmethod
    def reward_acoustic(self, syllable, state, position):
        """Return the acoustic reward for this syllable/state."""

    @abstractmethod
    def reward_syntax(self, song):
        """Return the syntax reward given the song generated so far."""

    # -------------------- consolidation --------------------

    def consolidate(self):
        """Move learned policies into the base song system, and make
        transitions more deterministic by favoring each row's strongest
        transition.
        """
        # print('----')
        # print(self.motor_output.base_output + self.actor_acoustic.policy)
        self.motor_output.base_output *= 1
        self.motor_output.base_output += self.actor_acoustic.policy
        self.sequence_generator.transition_logits[:, 1:] *= 1
        self.sequence_generator.transition_logits[:, 1:] += self.actor_syntax.policy

        self.sequence_generator.bias_strongest_transitions(self.prevent_self_transition)
        self.sequence_generator.transition_logits = np.clip(self.sequence_generator.transition_logits, -5, 5)
        
        # self.actor_acoustic.policy = np.zeros_like(self.actor_acoustic.policy)
        # self.actor_syntax.policy = np.zeros_like(self.actor_syntax.policy)
        
        # print(self.motor_output.base_output + self.actor_acoustic.policy)

    # -------------------- singing one episode --------------------

    def sing(self, consolidate, update_acoustic=True, update_syntax=True):
        """Generate one song and optionally update the model."""
        song = []
        states = [0]
        acoustic_rpes = []
        syntax_rpes = []

        self.sequence_generator.reset()
        state = self.sequence_generator.state

        for i in range(self.n_syllables):
            previous_state = state

            syntax_action = self.actor_syntax.act(previous_state)
            state = self.sequence_generator.step(syntax_action)
            states.append(state)

            acoustic_action = self.actor_acoustic.act(state)
            syllable = self.motor_output.generate(state, acoustic_action)
            song.append(syllable)

            acoustic_reward = self.reward_acoustic(syllable, state, i)
            syntax_reward = self.reward_syntax(song)

            acoustic_rpe = self.critic_acoustic.rpe(state, acoustic_reward)
            syntax_rpe = self.critic_syntax.rpe(previous_state, syntax_reward)

            if update_syntax:
                self.actor_syntax.update(previous_state, syntax_action, syntax_rpe)
                self.critic_syntax.update(previous_state, syntax_rpe)

            if update_acoustic:
                self.actor_acoustic.update(state, acoustic_action, acoustic_rpe)
                self.critic_acoustic.update(state, acoustic_rpe)

            acoustic_rpes.append(acoustic_rpe)
            syntax_rpes.append(syntax_rpe)

        if consolidate:
            self.consolidate()

        return (
            np.asarray(song),
            np.asarray(states),
            np.asarray(syntax_rpes),
            np.asarray(acoustic_rpes),
        )


# ============================================================
# FlatAgent: acoustic learning only, syntax loop stays inert
# ============================================================

class FlatAgent(BaseAgent):
    """Acoustic-only agent: syntax components exist but are inert."""

    def __init__(
        self,
        n_syllables,
        n_dimensions,
        initial_output,
        target_sequence,
        reward_type,
        epsilon_acoustic,
        lr_actor_acoustic,
        lr_critic_acoustic,
        sequence_bias,
        sequence_bias_scale,
        init_fn,
        motor_noise,
        tanh_rpe,
        epsilon_syntax=0,
        lr_actor_syntax=0,
        lr_critic_syntax=0,
        rng=None,
        **init_kwargs,
    ):
        super().__init__(
            n_syllables=n_syllables,
            n_dimensions=n_dimensions,
            initial_output=initial_output,
            target_sequence=target_sequence,
            reward_type=reward_type,
            epsilon_acoustic=epsilon_acoustic,
            lr_actor_acoustic=lr_actor_acoustic,
            lr_critic_acoustic=lr_critic_acoustic,
            epsilon_syntax=epsilon_syntax,
            lr_actor_syntax=lr_actor_syntax,
            lr_critic_syntax=lr_critic_syntax,
            sequence_bias=sequence_bias,
            sequence_bias_scale=sequence_bias_scale,
            init_fn=init_fn,
            motor_noise=motor_noise,
            tanh_rpe=tanh_rpe,
            rng=rng,
            **init_kwargs,
        )

        # Forces syntax loop to be fully inert.
        self.actor_syntax.policy = np.zeros_like(self.actor_syntax.policy)
        self.critic_syntax.value = np.zeros_like(self.critic_syntax.value)

    def reward_acoustic(self, syllable, state, position):
        """Return the acoustic reward for this syllable/state."""
        return -rmse(syllable, self.target_sequence[position])

    def reward_syntax(self, song):
        return np.nan

    def sing(self, consolidate, update_acoustic=True, update_syntax=False):
        """Generate one song; the syntax loop never updates, by design."""
        return super().sing(
            consolidate=consolidate,
            update_acoustic=update_acoustic,
            update_syntax=False,
        )


# ============================================================
# HierarchicalAgent: learned, adaptive syntax policy
# ============================================================

class HierarchicalAgent(BaseAgent):
    """Agent with a learned, adaptive syntax policy on top of acoustic learning."""

    def __init__(
        self,
        n_syllables,
        n_dimensions,
        initial_output,
        target_sequence,
        reward_type,
        epsilon_acoustic,
        lr_actor_acoustic,
        lr_critic_acoustic,
        epsilon_syntax,
        lr_actor_syntax,
        lr_critic_syntax,
        sequence_bias,
        sequence_bias_scale,
        init_fn,
        motor_noise,
        tanh_rpe,
        rng=None,
        **init_kwargs,
    ):
        super().__init__(
            n_syllables=n_syllables,
            n_dimensions=n_dimensions,
            initial_output=initial_output,
            target_sequence=target_sequence,
            reward_type=reward_type,
            epsilon_acoustic=epsilon_acoustic,
            lr_actor_acoustic=lr_actor_acoustic,
            lr_critic_acoustic=lr_critic_acoustic,
            epsilon_syntax=epsilon_syntax,
            lr_actor_syntax=lr_actor_syntax,
            lr_critic_syntax=lr_critic_syntax,
            sequence_bias=sequence_bias,
            sequence_bias_scale=sequence_bias_scale,
            init_fn=init_fn,
            motor_noise=motor_noise,
            tanh_rpe=tanh_rpe,
            rng=rng,
            **init_kwargs,
        )

    def reward_acoustic(self, syllable, state, position):
        """Return the acoustic reward for this syllable/state."""
        if self.reward_type == "keyed":
            return -rmse(syllable, self.target_sequence[self.state_target_idx[state]])
        elif self.reward_type == "all2all":
            return -min(rmse(syllable, t) for t in self.target_sequence)

    def reward_syntax(self, song):
        """Return the syntax reward given the song generated so far."""
        if self.reward_type == "keyed":
            n = len(song)
            decay = 0.8
            errors = np.sqrt(np.mean((song - self.target_sequence[:n]) ** 2, axis=1))
            weights = decay ** np.arange(n - 1, -1, -1)
            return -np.sum(weights * errors)

        elif self.reward_type == "all2all":
            if len(song) == 1:
                return -rmse(song[-1], self.target_sequence[0])

            output_pair = np.stack(song[-2:])
            return -min(rmse(output_pair, dyad) for dyad in self.dyads)