"""Plotting utilities for song trajectories and RPE effects over training."""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import ttest_rel

# Okabe-Ito colorblind-friendly palette (used as a Nature journal standard).
COLORS = [
    "#0072B2",  # blue
    "#E69F00",  # orange
    "#009E73",  # green
    "#CC79A7",  # pink
    "#F0E442",  # yellow
    "#56B4E9",  # sky blue
    "#D55E00",  # vermillion
    "#000000",  # black
]


# ============================================================
# Trajectory plot
# ============================================================

def plot_trajectory(
    songs,
    states,
    target,
    target_after=None,
    target_change_episode=None,
    experiment_name="Experiment",
    save_path=None,
    show=True,
):
    """Plot acoustic feature trajectories across training episodes.

    `songs` and `states` are lists, one entry per episode, so episodes
    may have different lengths (e.g. variable-length songs). Positions
    beyond an episode's own length simply have no point plotted there.

    Positions beyond the target sequence's length (target.shape[0]) have
    no specific target to highlight, so all target lines at that position
    are drawn in gray rather than one being bolded.
    """
    n_episodes = len(songs)
    n_positions = max(len(song) for song in songs)
    episodes = np.arange(n_episodes)

    fig, axes = plt.subplots(1, n_positions, figsize=(4 * n_positions, 5.5), sharey=True)
    axes = np.atleast_1d(axes)

    fig.suptitle(experiment_name, fontsize=14, fontweight="bold")

    all_feature_values = np.concatenate([song[:, 0] for song in songs])
    all_target_values = target[:, 0]
    if target_after is not None:
        all_target_values = np.concatenate([all_target_values, target_after[:, 0]])

    xmin = min(all_feature_values.min(), all_target_values.min())
    xmax = max(all_feature_values.max(), all_target_values.max())

    def draw_target_lines(ax, target_set, position, ymin, ymax):
        """Draw target lines over a specific episode range.

        The line at `position` is bolded only if a target actually exists
        for that position; otherwise every line is drawn gray.
        """
        for target_idx in range(target_set.shape[0]):
            is_current = target_idx == position
            ax.vlines(
                target_set[target_idx, 0],
                ymin=ymin,
                ymax=ymax,
                linestyle="--",
                color="black" if is_current else "0.6",
                alpha=1.0 if is_current else 0.4,
                linewidth=2.5 if is_current else 1.5,
            )

    for position, ax in enumerate(axes):
        xs, ys, point_colors = [], [], []

        for episode in range(n_episodes):
            song = songs[episode]
            if position >= len(song):
                continue

            state = states[episode][position + 1] - 1
            xs.append(song[position, 0])
            ys.append(episode)
            point_colors.append(COLORS[state % len(COLORS)])

        ax.scatter(xs, ys, marker=".", s=10, color=point_colors, alpha=0.3)

        if target_after is None or target_change_episode is None:
            draw_target_lines(ax, target, position, ymin=0, ymax=n_episodes - 1)
        else:
            switch_y = target_change_episode - 0.5
            draw_target_lines(ax, target, position, ymin=0, ymax=switch_y)
            draw_target_lines(ax, target_after, position, ymin=switch_y, ymax=n_episodes - 1)
            ax.axhline(switch_y, color="black", linestyle="--", linewidth=1.5)

        ax.set_title(f"Position {position + 1}")
        ax.set_xlabel("Feature 1 value")
        ax.set_xlim(xmin - 0.1, xmax + 0.1)
        ax.set_ylim(0, n_episodes - 1)
        ax.margins(y=0)

        if position > 0:
            ax.tick_params(labelleft=False)

    axes[0].set_ylabel("Episode")

    fig.subplots_adjust(left=0.06, right=0.85, bottom=0.12, top=0.86, wspace=0.06)

    unique_states = sorted({
        states[episode][position + 1] - 1
        for episode in range(n_episodes)
        for position in range(len(songs[episode]))
    })

    legend_handles = [
        Line2D(
            [0], [0],
            marker="_",
            color="none",
            markerfacecolor=COLORS[state % len(COLORS)],
            markeredgecolor=COLORS[state % len(COLORS)],
            markersize=10,
            label=f"State {state + 1}",
        )
        for state in unique_states
    ]

    fig.legend(
        handles=legend_handles,
        loc="center left",
        bbox_to_anchor=(0.87, 0.5),
        frameon=False,
    )

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)


# ============================================================
# RPE effects plot
# ============================================================
#
# Produces a 5-panel superplot comparing mean bulk RPE across
# quality-split and correctness-split groups, for every nonzero state.
#
# All input arrays (state, relative_quality, is_correct, undetermined,
# bulk_rpe, keep_correct, keep_incorrect) are expected to be shaped
# (n_episodes, n_syllables) and aligned to states[:, 1:] -- the same
# convention used throughout this analysis. `state` here is that aligned
# array (e.g. states[:, 1:] itself), NOT the raw
# (n_episodes, n_syllables + 1) states array.
#
# keep_correct, keep_incorrect, and match_pvals should come directly from
# `analyze()`'s output -- not recomputed here, since this function only
# has the already-aligned `state` array.

def _paired_ttest(a, b):
    """Two-tailed paired t-test across per-state means, dropping any state
    where either side is NaN."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    valid = np.isfinite(a) & np.isfinite(b)
    if valid.sum() < 2:
        return np.nan, np.nan
    return ttest_rel(a[valid], b[valid])


def _mean_or_nan(x):
    """Mean of a 1D array, or NaN if it's empty."""
    return np.mean(x) if len(x) else np.nan


def _state_group_means(state_flat, value_flat, mask_left, mask_right, states):
    """For each state, mean of value_flat under mask_left vs mask_right.

    A state is only kept if it has at least one valid entry under *both*
    masks -- otherwise there's nothing to pair it against, so it's left
    out entirely (not plotted as a single dot).
    """
    kept_states, left_means, right_means = [], [], []

    for s in states:
        state_mask = state_flat == s
        left_vals = value_flat[state_mask & mask_left]
        right_vals = value_flat[state_mask & mask_right]

        if len(left_vals) == 0 or len(right_vals) == 0:
            continue

        kept_states.append(s)
        left_means.append(_mean_or_nan(left_vals))
        right_means.append(_mean_or_nan(right_vals))

    return np.array(kept_states), np.array(left_means), np.array(right_means)


def _quality_split_means(state_flat, quality_flat, bulk_flat, extra_mask, quality_pct, states):
    """For each state, split renditions into 'further' (bottom quality_pct%
    of relative_quality) and 'closer' (top quality_pct%), restricted to
    `extra_mask`, and return mean bulk_rpe for each half per state.
    """
    valid_base = np.isfinite(quality_flat) & np.isfinite(bulk_flat) & extra_mask

    kept_states, further_means, closer_means = [], [], []

    for s in states:
        mask = (state_flat == s) & valid_base
        qs = quality_flat[mask]
        bs = bulk_flat[mask]

        if len(qs) == 0:
            continue

        low_cut, high_cut = np.percentile(qs, [quality_pct, 100 - quality_pct])
        further_vals = bs[qs <= low_cut]
        closer_vals = bs[qs >= high_cut]

        if len(further_vals) == 0 or len(closer_vals) == 0:
            continue

        kept_states.append(s)
        further_means.append(_mean_or_nan(further_vals))
        closer_means.append(_mean_or_nan(closer_vals))

    return np.array(kept_states), np.array(further_means), np.array(closer_means)


def _plot_panel(ax, states, left_means, right_means, left_label, right_label, title_lines):
    """Draw one paired-dot panel: red dots (left) connected by a gray line
    to blue dots (right), each labeled with its state number."""
    x_left, x_right = -0.18, 0.18
    bad_color, good_color = "#D62728", "#1F77B4"

    for l, r in zip(left_means, right_means):
        if np.isfinite(l) and np.isfinite(r):
            ax.plot([x_left, x_right], [l, r], color="0.7", alpha=0.8, zorder=1)

    ax.scatter(np.full_like(left_means, x_left, dtype=float), left_means, color=bad_color, zorder=3)
    ax.scatter(np.full_like(right_means, x_right, dtype=float), right_means, color=good_color, zorder=3)

    rng = np.random.default_rng(0)
    jitter_scale = 0.03
    label_offset = 0.06
    jitters = rng.uniform(-jitter_scale, jitter_scale, size=len(states))

    for i, s in enumerate(states):
        if np.isfinite(left_means[i]):
            ax.text(x_left - label_offset + jitters[i], left_means[i], str(s),
                     fontsize=8, ha="right", va="center")
        if np.isfinite(right_means[i]):
            ax.text(x_right + label_offset + jitters[i], right_means[i], str(s),
                     fontsize=8, ha="left", va="center")

    ax.axhline(0, color="k", linestyle="--", linewidth=1)
    ax.set_xlim(-0.45, 0.45)
    ax.set_xticks([x_left, x_right])
    ax.set_xticklabels([left_label, right_label])
    ax.set_title("\n".join(title_lines), fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)


def plot_rpe_effects(
    state,
    relative_quality,
    is_correct,
    undetermined,
    bulk_rpe,
    keep_correct,
    keep_incorrect,
    match_pvals,
    experiment_name,
    alignment,
    mean_subtracted=False,
    exclude_first_n_episodes=0,
    exclude_last_n_episodes=0,
    quality_pct=10,
    save_path=None,
    show=True,
):
    """Produce the 5-panel bulk-RPE comparison superplot.

    Parameters
    ----------
    state, relative_quality, is_correct, undetermined, bulk_rpe,
    keep_correct, keep_incorrect : (n_episodes, n_syllables) arrays
        aligned to states[:, 1:], as produced by `analyze()`.
    match_pvals : dict[int, float]
        Per-state KS-test p-value from `analyze()`'s balancing step. Note:
        if you exclude episodes here (below), these p-values still
        reflect the *original, unsliced* balance -- they are not
        recomputed for the excluded range. For a fully consistent
        picture, exclude episodes before calling `analyze()` instead.
    experiment_name : str
        Used as the figure's suptitle.
    alignment : str
        Just for display -- printed under the title as a reminder of
        which bulk_rpe alignment was used. Purely cosmetic; changing this
        does not change any computation.
    mean_subtracted : bool
        Just for display -- states whether `bulk_rpe` was passed in
        already mean-subtracted (see `mean_subtract_bulk_rpe`). Purely
        cosmetic; changing this does not change any computation.
    exclude_first_n_episodes, exclude_last_n_episodes : int
        Number of *episodes* (rows) to drop from the start/end before
        analysis. A count, not a proportion.
    quality_pct : number
        Percentile for the further/closer quality split in panels 1-3
        (default 10 -> bottom 10% vs top 10%).
    save_path : str, optional
        If given, saves the figure here (creating parent directories as
        needed).
    show : bool
        Whether to display the figure interactively.

    Returns
    -------
    fig, axes, stats
    """
    end = -exclude_last_n_episodes if exclude_last_n_episodes else None
    sl = slice(exclude_first_n_episodes, end)
    state = state[sl]
    relative_quality = relative_quality[sl]
    is_correct = is_correct[sl]
    undetermined = undetermined[sl]
    bulk_rpe = bulk_rpe[sl]
    keep_correct = keep_correct[sl]
    keep_incorrect = keep_incorrect[sl]

    state_flat = state.ravel()
    quality_flat = relative_quality.ravel()
    correct_flat = is_correct.ravel()
    determined_flat = ~undetermined.ravel()
    bulk_flat = bulk_rpe.ravel()
    finite_bulk_flat = np.isfinite(bulk_flat)

    all_states = np.unique(state_flat)

    mask_all = finite_bulk_flat
    mask_correct = finite_bulk_flat & determined_flat & correct_flat
    mask_incorrect = finite_bulk_flat & determined_flat & ~correct_flat

    s1_states, s1_further, s1_closer = _quality_split_means(
        state_flat, quality_flat, bulk_flat, mask_all, quality_pct, all_states,
    )
    _, s1_p = _paired_ttest(s1_further, s1_closer)

    s2_states, s2_further, s2_closer = _quality_split_means(
        state_flat, quality_flat, bulk_flat, mask_correct, quality_pct, all_states,
    )
    _, s2_p = _paired_ttest(s2_further, s2_closer)

    s3_states, s3_further, s3_closer = _quality_split_means(
        state_flat, quality_flat, bulk_flat, mask_incorrect, quality_pct, all_states,
    )
    _, s3_p = _paired_ttest(s3_further, s3_closer)

    s4_states, s4_incorrect, s4_correct = _state_group_means(
        state_flat, bulk_flat, mask_incorrect, mask_correct, all_states,
    )
    _, s4_p = _paired_ttest(s4_incorrect, s4_correct)

    balanced_mask_correct = keep_correct.ravel() & finite_bulk_flat
    balanced_mask_incorrect = keep_incorrect.ravel() & finite_bulk_flat

    s5_states, s5_incorrect, s5_correct = _state_group_means(
        state_flat, bulk_flat, balanced_mask_incorrect, balanced_mask_correct, all_states,
    )
    _, s5_p = _paired_ttest(s5_incorrect, s5_correct)

    balance_pvals = np.array(list(match_pvals.values()), dtype=float)
    balance_pval_mean = np.nanmean(balance_pvals) if balance_pvals.size else np.nan
    balance_pval_std = np.nanstd(balance_pvals) if balance_pvals.size else np.nan

    fig, axes = plt.subplots(1, 5, figsize=(18, 4.5), sharey=False)
    fig.suptitle(experiment_name, fontsize=14, fontweight="bold", y=0.99)
    fig.text(0.5, 0.92, f"excluding first {exclude_first_n_episodes} and last {exclude_last_n_episodes} episodes",
              ha="center", va="center", fontsize=10)
    fig.text(0.5, 0.885, f"alignment: {alignment}, mean subtracted: {mean_subtracted}",
              ha="center", va="center", fontsize=9, style="italic")

    _plot_panel(axes[0], s1_states, s1_further, s1_closer, "Further", "Closer",
                ["Acoustic Effect", f"p = {s1_p:.3g}"])
    _plot_panel(axes[1], s2_states, s2_further, s2_closer, "Further", "Closer",
                ["Acoustic Effect,", "Correct Sequence", f"p = {s2_p:.3g}"])
    _plot_panel(axes[2], s3_states, s3_further, s3_closer, "Further", "Closer",
                ["Acoustic Effect,", "Incorrect Sequence", f"p = {s3_p:.3g}"])
    _plot_panel(axes[3], s4_states, s4_incorrect, s4_correct, "Incorrect", "Correct",
                ["Syntax Effect (all)", f"p = {s4_p:.3g}"])
    _plot_panel(axes[4], s5_states, s5_incorrect, s5_correct, "Incorrect", "Correct",
                ["Syntax Effect (balanced)", f"p = {s5_p:.3g}",
                 f"balance KS p = {balance_pval_mean:.3g} \u00b1 {balance_pval_std:.3g}"])

    axes[0].set_ylabel("Mean Bulk RPE")

    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.15, top=0.68, wspace=0.35)

    stats = {
        "acoustic_all": {"states": s1_states, "further": s1_further, "closer": s1_closer, "pval": s1_p},
        "acoustic_correct": {"states": s2_states, "further": s2_further, "closer": s2_closer, "pval": s2_p},
        "acoustic_incorrect": {"states": s3_states, "further": s3_further, "closer": s3_closer, "pval": s3_p},
        "syntax_all": {"states": s4_states, "incorrect": s4_incorrect, "correct": s4_correct, "pval": s4_p},
        "syntax_balanced": {
            "states": s5_states, "incorrect": s5_incorrect, "correct": s5_correct, "pval": s5_p,
            "balance_pvals": match_pvals,
            "balance_pval_mean": balance_pval_mean,
            "balance_pval_std": balance_pval_std,
        },
    }

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig, axes, stats

# ============================================================
# Transition matrices
# ============================================================

def make_state_transition_matrix_for_episodes(
    states_chunk,
    n_states,
    normalize="row",
    min_transitions=15,
):
    """Make state-to-state transition matrix including start state 0."""
    previous_states = states_chunk[:, :-1].ravel()
    current_states = states_chunk[:, 1:].ravel()

    counts = np.zeros((n_states, n_states))
    for prev_state, curr_state in zip(previous_states, current_states):
        counts[int(prev_state), int(curr_state)] += 1

    if normalize == "row":
        row_sums = counts.sum(axis=1, keepdims=True)
        matrix = np.divide(
            counts, row_sums, out=np.zeros_like(counts), where=row_sums != 0,
        )
        # Hide rows with too few transitions to trust.
        low_count_rows = row_sums[:, 0] < min_transitions
        matrix[low_count_rows] = np.nan

    elif normalize == "all":
        matrix = counts / counts.sum()

    else:
        matrix = counts

    return matrix, counts


def plot_state_transition_matrices_by_interval(
    states,
    consolidation_interval,
    experiment_name="Experiment",
    normalize="row",
    vmax=1,
    save_path=None,
    show=True,
):
    """Plot state-transition heatmaps for each consolidation interval."""
    n_episodes = states.shape[0]
    n_states = int(states.max()) + 1

    interval_starts = np.arange(0, n_episodes, consolidation_interval)
    n_intervals = len(interval_starts)

    n_cols = int(np.ceil(np.sqrt(n_intervals)))
    n_rows = int(np.ceil(n_intervals / n_cols))

    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(3.0 * n_cols, 3.0 * n_rows), squeeze=False,
    )
    fig.suptitle(experiment_name, fontsize=14, fontweight="bold", y=0.98)

    matrices = []
    counts_by_interval = []

    for plot_idx, start in enumerate(interval_starts):
        stop = min(start + consolidation_interval, n_episodes)

        matrix, counts = make_state_transition_matrix_for_episodes(
            states[start:stop], n_states=n_states, normalize=normalize,
        )
        matrices.append(matrix)
        counts_by_interval.append(counts)

        ax = axes.ravel()[plot_idx]
        ax.imshow(matrix, cmap="gray_r", vmin=0, vmax=vmax, aspect="equal")

        ax.set_title(f"Episodes {start + 1}-{stop}")
        ax.set_xlabel("Current state")
        ax.set_ylabel("Previous state")
        ax.set_xticks(np.arange(n_states))
        ax.set_yticks(np.arange(n_states))
        ax.set_xticklabels(np.arange(n_states))
        ax.set_yticklabels(np.arange(n_states))

        for row in range(n_states):
            for col in range(n_states):
                value = matrix[row, col]
                if np.isnan(value):
                    continue
                ax.text(col, row, f"{value:.2f}", ha="center", va="center", fontsize=8)

    for ax in axes.ravel()[n_intervals:]:
        ax.axis("off")

    fig.subplots_adjust(
        left=0.06, right=0.95, bottom=0.06, top=0.88, wspace=0.35, hspace=0.45,
    )

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return {
        "fig": fig,
        "axes": axes,
        "matrices": np.asarray(matrices),
        "counts": np.asarray(counts_by_interval),
    }