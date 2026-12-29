"""Base agent: shared acoustic and sequencing components."""

import os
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
        prevent_loops=False,
        logit_clip=5.0,
        ratchet_growth="geometric",
        epsilon_acoustic_end=None,
        epsilon_acoustic_step=0.0,
        epsilon_syntax_end=None,
        epsilon_syntax_step=0.0,
        consolidation_gain=1.0,
        logit_clip_step=0.0,
        logit_clip_every=1,
        logit_clip_max=None,
        rng=None,
        **init_kwargs,
    ):
        self.consolidation_gain = consolidation_gain
        # Clip schedule: logit_clip is the starting limit; after every
        # `logit_clip_every` consolidations it is allowed to grow by
        # `logit_clip_step`, up to `logit_clip_max` (None = no schedule).
        self.logit_clip_step = logit_clip_step
        self.logit_clip_every = logit_clip_every
        self.logit_clip_max = logit_clip_max
        self.n_consolidations = 0
        self.n_syllables = n_syllables
        self.n_dimensions = n_dimensions
        self.n_states = n_syllables + 1
        self.rng = np.random.default_rng() if rng is None else rng

        self.reward_type = reward_type
        self.tanh_rpe = tanh_rpe
        self.prevent_self_transition = prevent_self_transition
        self.prevent_loops = prevent_loops
        self.logit_clip = logit_clip

        self.sequence_generator = SequenceGenerator(
            n_syllables,
            sequence_bias,
            sequence_bias_scale,
            init_fn,
            ratchet_growth=ratchet_growth,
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
            epsilon_end=epsilon_acoustic_end,
            epsilon_step=epsilon_acoustic_step,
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
            epsilon_end=epsilon_syntax_end,
            epsilon_step=epsilon_syntax_step,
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
            if len(set(remap.tolist())) != len(remap):
                raise ValueError(
                    "the new targets are too different from the old ones to match "
                    "each old target to a distinct new target"
                )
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

    def change_targets(self, new_target_sequence):
        """Switch to a new target sequence mid-training (e.g. a second tutor).

        Hierarchical agent: every state keeps its syllable target but now
        points at the closest vector in the new sequence (so a syllable whose
        target changed slightly follows it), and the sequence reward uses the
        new order. Flat agent: its only target, the positional one, is simply
        replaced.
        """
        self.encode_targets(new_target_sequence, new=False)

    def reset_logit_clip(self, value, hold=0):
        """Set the transition-logit clip to `value` and apply it right now
        (saturated logits are pulled back to +/- value). The clip stays there
        for `hold` consolidations, then the schedule carries on (grows by its
        step every `logit_clip_every` consolidations, up to its max)."""
        self.logit_clip = value
        self._clip_anchor = self.n_consolidations + hold
        self.sequence_generator.transition_logits = np.clip(
            self.sequence_generator.transition_logits, -value, value,
        )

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

        Intentional design (mimics overnight performance changes): the
        policies are added onto the base output / transition logits and are
        NOT reset or decayed afterwards, so the base accumulates policy
        snapshots and the policy keeps contributing on top of it. Each
        consolidation adds `consolidation_gain` times the policy (1.0 = the
        full policy).

        The actors' exploration noise is also stepped down here, if a noise
        schedule (epsilon_*_end / epsilon_*_step) is set.
        """
        gain = self.consolidation_gain
        self.motor_output.base_output += gain * self.actor_acoustic.policy
        self.sequence_generator.transition_logits[:, 1:] += gain * self.actor_syntax.policy

        self.sequence_generator.bias_strongest_transitions(
            self.prevent_self_transition, self.prevent_loops,
        )
        self.sequence_generator.transition_logits = np.clip(
            self.sequence_generator.transition_logits, -self.logit_clip, self.logit_clip,
        )
        
        self.actor_acoustic.decay_epsilon()
        self.actor_syntax.decay_epsilon()

        # Raise the clip on schedule (takes effect from the next consolidation).
        self.n_consolidations += 1
        if (
            self.logit_clip_max is not None
            and self.n_consolidations > getattr(self, "_clip_anchor", 0)
            and (self.n_consolidations - getattr(self, "_clip_anchor", 0)) % self.logit_clip_every == 0
        ):
            self.logit_clip = min(self.logit_clip + self.logit_clip_step, self.logit_clip_max)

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
    """Acoustic-only agent with a fixed positional target sequence.

    No state is attached to a target. Whatever syllable is produced at song
    position i is compared with target i, regardless of which state produced it
    (position 1 -> target 1, position 2 -> target 2, ...). The transitions start
    as the generator's weak random chain, and the ratchet locks in whichever
    order happens to win. The syntax components exist but are inert.
    """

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

        # Forces syntax loop to be fully inert: its output is exactly zero
        # (so none of its exploration noise reaches the transitions) and it
        # never updates, whatever rates/noise it was constructed with.
        self.actor_syntax.lesion()
        self.critic_syntax.value = np.zeros_like(self.critic_syntax.value)

    def reward_acoustic(self, syllable, state, position):
        """Return the acoustic reward: the syllable sung at this position is
        compared with the target at the same position, whatever the state."""
        return -rmse(syllable, self.target_sequence[position])

    def change_targets(self, new_target_sequence):
        """Target switch: the new targets replace the old ones by position."""
        self.target_sequence = np.asarray(new_target_sequence)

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
# HybridAgent: Flat's acoustic-only learning, but with a target per state
# and the correct chain seeded from the start
# ============================================================

class HybridAgent(FlatAgent):
    """Acoustic-only agent whose states are each keyed to a target (like the
    hierarchical agent's), with the correct feedforward chain seeded into the
    sequence generator from the start. There is no sequence error to learn: the
    ratchet can only lock that chain in (apart from a rare wrongly seeded one)."""

    def __init__(
        self,
        *args,
        chain_bias=0.01,
        chain_error_rate=float(os.environ.get("CHAIN_ERROR_RATE", 0.01)),  # env override for sweeps
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        # The correct feedforward chain is built in from the start: start state ->
        # the state keyed to target 1 -> the state keyed to target 2 -> ... The
        # bias is as weak as chain_init's, so early songs still look stochastic,
        # but it is the only positive entry, so the ratchet (which raises each
        # row's strongest transition) can only ever lock this chain in.
        # With probability chain_error_rate (rare) the seeded chain is instead a wrong
        # order, so an occasional animal locks in a wrong sequence. (The ratchet picks
        # each row's strongest transition and nothing else perturbs the logits, so a
        # weaker bias alone could never produce a wrong order; this makes it explicit.)
        self.chain_bias = chain_bias
        self.chain_error_rate = chain_error_rate
        self._initial_logit_clip = self.logit_clip
        self.seed_chain()

    def seed_chain(self):
        """Wipe the transition logits (except the start column) and seed the
        chain in the order of the targets the states are currently keyed to
        (with probability chain_error_rate, a wrong order instead)."""
        if self.reward_type == "keyed":
            order = [0] + [int(np.flatnonzero(self.state_target_idx == target)[0])
                           for target in range(self.n_syllables)]
            # (With one syllable there is no wrong order to pick; the draw is still taken
            # so the random stream is unchanged, but nothing happens.)
            if self.rng.random() < self.chain_error_rate and self.n_syllables > 1:
                wrong = order
                while wrong == order:
                    wrong = [0] + [int(s) for s in self.rng.permutation(np.arange(1, self.n_syllables + 1))]
                order = wrong
            logits = self.sequence_generator.transition_logits
            logits[:, 1:] = 0.0  # drop any learned / random chain
            logits[order[:-1], order[1:]] = self.chain_bias

    def reseed_chain(self):
        """Back to the initial condition for the sequence: clip schedule back
        to its start, old transitions wiped, and the chain for the CURRENT
        target order seeded (used at a tutor switch, after change_targets)."""
        self.reset_logit_clip(self._initial_logit_clip)
        self.seed_chain()

    def change_targets(self, new_target_sequence):
        """Target switch: re-key exactly like the hierarchical agent. Each state
        keeps its target but now points at the closest vector in the new
        sequence (not a positional replacement, which is Flat's behavior)."""
        BaseAgent.change_targets(self, new_target_sequence)

    def reward_acoustic(self, syllable, state, position):
        """Return the acoustic reward: each state aims at the target it is keyed to."""
        if self.reward_type == "keyed":
            return -rmse(syllable, self.target_sequence[self.state_target_idx[state]])
        return -rmse(syllable, self.target_sequence[position])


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
        syntax_reward_decay=0.8,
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
        self.syntax_reward_decay = syntax_reward_decay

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
            decay = self.syntax_reward_decay
            errors = np.sqrt(np.mean((song - self.target_sequence[:n]) ** 2, axis=1))
            weights = decay ** np.arange(n - 1, -1, -1)
            return -np.sum(weights * errors)

        elif self.reward_type == "all2all":
            if len(song) == 1:
                return -rmse(song[-1], self.target_sequence[0])

            output_pair = np.stack(song[-2:])
            return -min(rmse(output_pair, dyad) for dyad in self.dyads)