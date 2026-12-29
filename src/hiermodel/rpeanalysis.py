"""RPE analysis: quantify songs and align RPEs with quality and correctness.

Conventions used throughout this module:
    states: (n_episodes, n_syllables + 1) int array. states[:, 0] is
        always 0 (the song's start state).
    songs:  (n_episodes, n_syllables, output_dim) array. songs[:, m] is
        the output vector produced for states[:, m + 1].
    acoustic_rpes: (n_episodes, n_syllables) array. acoustic_rpes[:, m]
        is the RPE for the acoustic outcome at states[:, m + 1]
        (destination-indexed).
    syntax_rpes: (n_episodes, n_syllables) array, or None/all-NaN for a
        model variant with no syntax RPE (e.g. FlatAgent). syntax_rpes[:, m]
        is the RPE for the syntax decision made *at* states[:, m]
        (source-indexed, determining the transition out of states[:, m]).

Everything returned by `analyze` is shaped (n_episodes, n_syllables) and
aligned to states[:, 1:] -- i.e. index m always corresponds to
states[:, m + 1], a nonzero state. State 0 never appears in any of these
arrays: it has no acoustic output and is never a "current" state, only
ever a possible predecessor.

If you have multiple separate calls to `sing()`, concatenate their
outputs along axis 0 (episode axis) *before* passing them in here, so row
order = chronological episode order. That ordering is relied on by the
rolling relative-quality computation.
"""

import warnings

import numpy as np
from scipy.stats import ks_2samp

from hiermodel.utils import rmse

# ============================================================
# Step 1: assign each state to a target (acoustic + sequence)
# ============================================================

def assign_targets(songs, states, target, n_recent=100):
    """Map each state to its closest acoustic target, using each state's
    median output over its most recent `n_recent` renditions.

    Returns
    -------
    state_to_target : dict[int, int]
        state -> index into `target` of its closest acoustic target vector.
    target_to_state : dict[int, int]
        target index -> state assigned to it. Only populated for targets
        with a single, unambiguous assigned state (see `collisions`).
    state_medians : dict[int, np.ndarray]
        state -> median of its most recent `n_recent` output vectors.
    collisions : dict[int, list[int]]
        target index -> list of states assigned to it, for any target
        claimed by more than one state. Empty dict if none.
    """
    use_states = states[:, 1:]
    unique_states = np.unique(use_states)
    unique_states = unique_states[unique_states != 0]

    state_to_target = {}
    state_medians = {}

    for state in unique_states:
        state_songs = songs[use_states == state]
        if len(state_songs) == 0:
            continue

        median_song = np.median(state_songs[-n_recent:], axis=0)
        state_medians[state] = median_song
        target_rmses = [rmse(median_song, t) for t in target]
        state_to_target[state] = int(np.argmin(target_rmses))

    claimants = {}
    for state, target_idx in state_to_target.items():
        claimants.setdefault(target_idx, []).append(state)

    collisions = {t: s for t, s in claimants.items() if len(s) > 1}
    target_to_state = {t: s[0] for t, s in claimants.items() if len(s) == 1}

    if collisions:
        warnings.warn(
            f"Multiple states were assigned to the same target index, so the "
            f"sequence target for those targets is ambiguous: {collisions}. "
            f"These target indices are left out of `target_to_state`."
        )

    return state_to_target, target_to_state, state_medians, collisions


# ============================================================
# Step 2: acoustic quality (absolute + relative) per rendition
# ============================================================

def quality_scores(songs, states, state_to_target, target, window=10):
    """Absolute and relative acoustic quality for every rendition.

    Absolute quality = -||output - assigned target vector||  (higher = better)
    Relative quality  = absolute quality minus the mean absolute quality of
    the preceding `window` renditions *of that same state*, in chronological
    order. The first `window` renditions of each state get NaN.

    Returns
    -------
    absolute_quality : np.ndarray, same shape as states[:, 1:]
    relative_quality : np.ndarray, same shape as states[:, 1:]
    """
    use_states = states[:, 1:]
    absolute_quality = np.full(use_states.shape, np.nan, dtype=float)
    relative_quality = np.full(use_states.shape, np.nan, dtype=float)

    unique_states = np.unique(use_states)
    unique_states = unique_states[unique_states != 0]

    for state in unique_states:
        if state not in state_to_target:
            continue

        mask = use_states == state
        target_vec = target[state_to_target[state]]

        state_songs = songs[mask]
        abs_q = -np.linalg.norm(state_songs - target_vec, axis=-1)
        absolute_quality[mask] = abs_q

        # Rolling mean of the preceding `window` values, vectorized via a
        # cumulative sum: sum(abs_q[i-window:i]) = cumsum[i] - cumsum[i-window].
        n = len(abs_q)
        rel_q = np.full(n, np.nan)

        if n > window:
            cumsum = np.concatenate(([0.0], np.cumsum(abs_q)))
            preceding_window_sum = cumsum[window:n] - cumsum[0:n - window]
            rel_q[window:] = abs_q[window:] - preceding_window_sum / window

        relative_quality[mask] = rel_q

    return absolute_quality, relative_quality


# ============================================================
# Step 3: sequence correctness (bigram check) per transition
# ============================================================

def _lookup(mapping, keys, missing=-1):
    """Vectorized version of `mapping.get(key, missing)` over an int array.

    Plain dict lookups don't broadcast over numpy arrays, so this applies
    `.get(..., missing)` elementwise. `missing` must be a sentinel that can
    never be a real dict key or value (here: -1, since state/target
    indices are always >= 0).
    """
    return np.vectorize(lambda k: mapping.get(k, missing))(keys)


def rate_correctness(states, state_to_target, target_to_state):
    """For each non-initial state in each song, check whether its actual
    predecessor matches the predecessor implied by the target sequence.

    This is destination-indexed: is_correct[:, m] asks "was the transition
    INTO states[:, m + 1] -- i.e. FROM states[:, m] -- the correct one?"
    This matches "time" alignment as-is; use `align_correctness` to shift
    it for "state" alignment.

    Returns
    -------
    is_correct : np.ndarray of bool, same shape as states[:, 1:]
    undetermined : np.ndarray of bool, same shape as states[:, 1:]
        True where correctness could not be determined (no target
        assignment, or a target-collision for the expected predecessor).
        `is_correct` is always False wherever `undetermined` is True.
    """
    current_states = states[:, 1:]
    previous_states = states[:, :-1]
    MISSING = -1

    current_target = _lookup(state_to_target, current_states, MISSING)
    expected_previous_state = np.where(
        current_target == 0,
        0,
        _lookup(target_to_state, current_target - 1, MISSING),
    )

    undetermined = (current_target == MISSING) | (
        (current_target > 0) & (expected_previous_state == MISSING)
    )
    is_correct = ~undetermined & (previous_states == expected_previous_state)

    return is_correct, undetermined


def align_correctness(is_correct, undetermined, alignment):
    """Shift correctness to match the RPE alignment convention.

    "time": no change -- is_correct[:, m] already asks about the
        transition FROM states[:, m], which is what pairs with
        syntax_rpes[:, m] (the decision made at states[:, m]) under
        "time" alignment.
    "state": bulk_rpe pairs each state's acoustic outcome with the syntax
        decision made *at* that same state (determining the transition
        TO the next one). So the relevant correctness here is about the
        transition TO the following state: shift left by one. The final
        state has no further transition, so it's marked undetermined.
    """
    if alignment == "time":
        return is_correct, undetermined

    if alignment == "state":
        correct_aligned = np.zeros_like(is_correct)
        undetermined_aligned = np.ones_like(undetermined)
        correct_aligned[:, :-1] = is_correct[:, 1:]
        undetermined_aligned[:, :-1] = undetermined[:, 1:]
        return correct_aligned, undetermined_aligned

    raise ValueError(f"Unknown alignment {alignment!r}, expected 'time' or 'state'")


# ============================================================
# Step 4: combine acoustic + syntax RPEs into one bulk signal
# ============================================================

def make_bulk_rpe(acoustic_rpes, syntax_rpes, alignment):
    """Combine acoustic and syntax RPEs into a single bulk RPE per
    nonzero state (aligned to states[:, 1:]).

    Parameters
    ----------
    acoustic_rpes : (n_episodes, n_syllables) array
    syntax_rpes : (n_episodes, n_syllables) array, or None
        None (or all-NaN, e.g. a FlatAgent) is treated as all zeros, so
        it contributes nothing to the bulk signal under either alignment.
    alignment : {"time", "state"}
        "time" -- pair each acoustic RPE with the syntax RPE of the
            transition that produced it: bulk[:, m] = acoustic[:, m] +
            syntax[:, m]. Direct elementwise sum, no shifting, no NaNs.
        "state" -- pair each state's own acoustic and syntax RPE:
            bulk[:, m] = acoustic[:, m] + syntax[:, m + 1]. The last
            column has no syntax_rpes[:, m + 1] to pair with, so it is
            NaN there and should be excluded downstream.

    Returns
    -------
    bulk_rpe : (n_episodes, n_syllables) array
    """
    acoustic_rpes = np.asarray(acoustic_rpes, dtype=float)

    if syntax_rpes is None or np.all(np.isnan(syntax_rpes)):
        syntax_rpes = np.zeros_like(acoustic_rpes)
    else:
        syntax_rpes = np.asarray(syntax_rpes, dtype=float)

    if alignment == "time":
        return acoustic_rpes + syntax_rpes

    if alignment == "state":
        bulk_rpe = np.full_like(acoustic_rpes, np.nan)
        bulk_rpe[:, :-1] = acoustic_rpes[:, :-1] + syntax_rpes[:, 1:]
        return bulk_rpe

    raise ValueError(f"Unknown alignment {alignment!r}, expected 'time' or 'state'")


def mean_subtract(bulk_rpe, states):
    """Subtract each state's own mean bulk RPE from its entries.

    For each nonzero state, computes the mean of that state's non-NaN
    bulk_rpe entries and subtracts it from every entry of that state (NaN
    entries stay NaN). Useful for comparing shape/relative effects across
    states that may otherwise sit at very different baseline RPE levels.
    """
    bulk_rpe = np.asarray(bulk_rpe, dtype=float)
    use_states = states[:, 1:]
    result = bulk_rpe.copy()

    for s in np.unique(use_states):
        mask = use_states == s
        state_vals = bulk_rpe[mask]
        finite_vals = state_vals[np.isfinite(state_vals)]
        state_mean = finite_vals.mean() if len(finite_vals) else np.nan
        result[mask] = bulk_rpe[mask] - state_mean

    return result


# ============================================================
# Step 5: quality-matched subsampling of correct vs incorrect renditions
# ============================================================
#
# Correctness and quality likely trend together over training (both
# improve with practice), so a raw correct-vs-incorrect bulk_rpe comparison
# would be confounded by quality. This subsamples each state's correct and
# incorrect renditions so their relative_quality distributions are matched
# (same quantile-binned counts), so any remaining bulk_rpe difference is
# less likely to just be a quality difference in disguise. Matching is
# done separately per consolidation interval, so the correct/incorrect
# balance holds within each interval, not just in the pooled total.

def _match_quantile(quality_a, quality_b, n_bins, rng):
    """Core matching routine for one (state, interval) pair: given the
    relative_quality values of two groups (e.g. correct vs incorrect
    renditions), subsample both so their distributions line up.

    Quantile bin edges are computed on the *pooled* values so both groups
    are judged against the same scale, then within each bin only
    min(count_a, count_b) items are kept from each side (chosen at
    random), so the bin-by-bin counts -- and hence the overall
    distribution shape -- match between the two groups.

    Returns
    -------
    keep_a, keep_b : int arrays
        Indices (into quality_a / quality_b respectively) of kept items.
    """
    pooled = np.concatenate([quality_a, quality_b])
    bin_edges = np.unique(np.quantile(pooled, np.linspace(0, 1, n_bins + 1)))

    keep_a, keep_b = [], []

    for i in range(len(bin_edges) - 1):
        low, high = bin_edges[i], bin_edges[i + 1]
        is_last_bin = i == len(bin_edges) - 2  # include the upper edge only in the last bin

        if is_last_bin:
            in_bin_a = np.flatnonzero((quality_a >= low) & (quality_a <= high))
            in_bin_b = np.flatnonzero((quality_b >= low) & (quality_b <= high))
        else:
            in_bin_a = np.flatnonzero((quality_a >= low) & (quality_a < high))
            in_bin_b = np.flatnonzero((quality_b >= low) & (quality_b < high))

        n_keep = min(len(in_bin_a), len(in_bin_b))
        if n_keep > 0:
            keep_a.append(rng.choice(in_bin_a, size=n_keep, replace=False))
            keep_b.append(rng.choice(in_bin_b, size=n_keep, replace=False))

    if not keep_a:
        return np.array([], dtype=int), np.array([], dtype=int)

    return np.concatenate(keep_a), np.concatenate(keep_b)


def match_by_quality(
    states, is_correct, undetermined, relative_quality, consolidation_interval,
    n_bins=10, seed=0, episode_offset=0,
):
    """For each nonzero state, subsample correct and incorrect renditions
    so their relative_quality distributions are matched -- and so that,
    within each consolidation interval, the same number of correct and
    incorrect renditions are kept (matching happens per (state, interval)
    pair, not just per state overall). Any state that fails to balance is
    dropped entirely (see below).

    Parameters
    ----------
    states : (n_episodes, n_syllables + 1) int array
    is_correct, undetermined : from rate_correctness (already passed
        through align_correctness for the alignment in use).
    relative_quality : from quality_scores. NaN entries (a state's first
        `window` renditions) are excluded automatically.
    consolidation_interval : int
        Episodes are grouped into consolidation-interval-sized chunks
        (episode // consolidation_interval) before matching.
    n_bins : number of quantile bins to match the two distributions on,
        computed per (state, interval) pair.
    seed : for reproducible subsampling.

    Returns
    -------
    keep_correct, keep_incorrect : bool arrays, same shape as states[:, 1:]
        True where that rendition was kept after matching. A position is
        True in at most one of these two.
    match_pvals : dict[int, float]
        Per-state KS-test p-value comparing the *kept* correct vs
        incorrect relative_quality distributions, pooled across all of
        that state's intervals -- a diagnostic that the match worked. A
        *high* p-value means the match succeeded (statistically
        indistinguishable). NaN where too few kept renditions existed on
        one side to run the test. States with p < 0.05 (or NaN) have all
        their renditions dropped from keep_correct/keep_incorrect, since
        the match failed for them -- comparisons downstream should not
        include a state whose groups still differ in quality.
    """
    rng = np.random.default_rng(seed)
    use_states = states[:, 1:]
    n_episodes, _ = use_states.shape

    valid = ~undetermined & np.isfinite(relative_quality)
    is_correct_valid = valid & is_correct
    is_incorrect_valid = valid & ~is_correct

    # Which consolidation interval each rendition's episode falls into,
    # broadcast to the same shape as everything else.
    # episode_offset = number of episodes trimmed from the front before
    # analysis, so intervals line up with the real consolidation boundaries.
    episode_idx = np.arange(n_episodes)[:, None] + episode_offset
    interval_id = np.broadcast_to(episode_idx // consolidation_interval, use_states.shape)

    shape = use_states.shape
    state_flat = use_states.ravel()
    interval_flat = interval_id.ravel()
    quality_flat = relative_quality.ravel()
    correct_flat = is_correct_valid.ravel()
    incorrect_flat = is_incorrect_valid.ravel()

    keep_correct_flat = np.zeros(state_flat.shape, dtype=bool)
    keep_incorrect_flat = np.zeros(state_flat.shape, dtype=bool)
    match_pvals = {}

    for s in np.unique(state_flat[valid.ravel()]):
        state_mask = state_flat == s
        kept_correct_all = []
        kept_incorrect_all = []

        for interval in np.unique(interval_flat[state_mask]):
            interval_mask = state_mask & (interval_flat == interval)

            correct_positions = np.flatnonzero(interval_mask & correct_flat)
            incorrect_positions = np.flatnonzero(interval_mask & incorrect_flat)

            if len(correct_positions) == 0 or len(incorrect_positions) == 0:
                continue  # nothing to match for this state/interval

            keep_idx_correct, keep_idx_incorrect = _match_quantile(
                quality_flat[correct_positions],
                quality_flat[incorrect_positions],
                n_bins=n_bins,
                rng=rng,
            )

            kept_correct_all.append(correct_positions[keep_idx_correct])
            kept_incorrect_all.append(incorrect_positions[keep_idx_incorrect])

        if not kept_correct_all:
            continue  # no interval had both correct and incorrect for this state

        kept_correct_positions = np.concatenate(kept_correct_all)
        kept_incorrect_positions = np.concatenate(kept_incorrect_all)

        keep_correct_flat[kept_correct_positions] = True
        keep_incorrect_flat[kept_incorrect_positions] = True

        if len(kept_correct_positions) > 1 and len(kept_incorrect_positions) > 1:
            match_pvals[s] = ks_2samp(
                quality_flat[kept_correct_positions],
                quality_flat[kept_incorrect_positions],
            ).pvalue
        else:
            match_pvals[s] = np.nan

    failed_states = [s for s, p in match_pvals.items() if not (p >= 0.05)]
    if failed_states:
        warnings.warn(
            f"Quality matching did not achieve a statistically indistinguishable "
            f"correct-vs-incorrect distribution for states {failed_states} "
            f"(KS p < 0.05 or undefined) -- dropping all instances of these "
            f"states from keep_correct/keep_incorrect. match_pvals: "
            f"{ {s: match_pvals[s] for s in failed_states} }"
        )

        for s in failed_states:
            keep_correct_flat[state_flat == s] = False
            keep_incorrect_flat[state_flat == s] = False

    return (
        keep_correct_flat.reshape(shape),
        keep_incorrect_flat.reshape(shape),
        match_pvals,
    )


# ============================================================
# Full pipeline
# ============================================================

def analyze(
    songs, states, target, acoustic_rpes, syntax_rpes,
    alignment, mean_subtract_bulk, consolidation_interval,
    window=10, n_recent=100, n_bins=10, seed=0, episode_offset=0,
):
    """Full pipeline: songs, bulk RPE, relative quality, sequence
    correctness, and a quality-matched correct/incorrect balancing mask,
    all aligned to the same convention.

    mean_subtract_bulk : bool
        Whether to mean-subtract bulk_rpe per state (see `mean_subtract`).

    Returns
    -------
    dict with keys: songs, bulk_rpe, relative_quality, is_correct,
    undetermined, collisions, keep_correct, keep_incorrect, match_pvals.
    """
    state_to_target, target_to_state, _, collisions = assign_targets(
        songs, states, target, n_recent=n_recent
    )
    _, relative_quality = quality_scores(
        songs, states, state_to_target, target, window=window
    )
    is_correct, undetermined = rate_correctness(
        states, state_to_target, target_to_state
    )
    is_correct, undetermined = align_correctness(is_correct, undetermined, alignment)

    keep_correct, keep_incorrect, match_pvals = match_by_quality(
        states, is_correct, undetermined, relative_quality, consolidation_interval,
        n_bins=n_bins, seed=seed, episode_offset=episode_offset,
    )

    bulk_rpe = make_bulk_rpe(acoustic_rpes, syntax_rpes, alignment)
    if mean_subtract_bulk:
        bulk_rpe = mean_subtract(bulk_rpe, states)

    return {
        "songs": songs,
        "bulk_rpe": bulk_rpe,
        "relative_quality": relative_quality,
        "is_correct": is_correct,
        "undetermined": undetermined,
        "collisions": collisions,
        "keep_correct": keep_correct,
        "keep_incorrect": keep_incorrect,
        "match_pvals": match_pvals,
    }
    