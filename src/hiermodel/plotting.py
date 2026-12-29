"""Plotting utilities for song trajectories, RPE effects, and transition
matrices over training.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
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

# Lowercase Greek letters used to label syllable states in plot legends, so
# they are not confused with the numbered song positions (Position 1, 2, 3).
# Deliberately not in alphabetical order, so no ordering is implied.
# Falls back to "State N" beyond the list.
STATE_LETTERS = ["σ", "λ", "ψ", "ξ", "φ", "μ", "ω", "τ"]


def state_name(state_index):
    """Legend name for a 0-based syllable state index (state 1 -> "State σ")."""
    if 0 <= state_index < len(STATE_LETTERS):
        return f"State {STATE_LETTERS[state_index]}"
    return f"State {state_index + 1}"


def state_letter(state_value):
    """Short label for a state VALUE as stored in the `states` arrays:
    0 is the start state ("start"), 1.. are the syllable states (σ, λ, ...)."""
    state_value = int(state_value)
    if state_value == 0:
        return "start"
    return state_name(state_value - 1).replace("State ", "")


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
    subtitle=None,
):
    """Plot acoustic feature trajectories across training episodes.

    `subtitle` : optional plain (not bold) line under the title.

    `songs` and `states` are lists, one entry per episode, so episodes
    may have different lengths (e.g. variable-length songs). Positions
    beyond an episode's own length simply have no point plotted there.

    Positions beyond the target sequence's length (target.shape[0]) have
    no specific target to highlight, so all target lines at that position
    are drawn in gray rather than one being bolded.
    """
    n_episodes = len(songs)
    n_positions = max(len(song) for song in songs)

    # With a switch (2Tutor) the vertical axis is episodes from the switch
    # (0 = switch point), starting 5,000 episodes before it.
    has_switch = target_after is not None and target_change_episode is not None
    y_offset = target_change_episode if has_switch else 0
    first_episode = max(0, target_change_episode - 5000) if has_switch else 0

    fig, axes = plt.subplots(1, n_positions, figsize=(4 * n_positions, 5.5), sharey=True)
    axes = np.atleast_1d(axes)

    if subtitle:
        fig.subplots_adjust(top=0.84)
        fig.suptitle(experiment_name, fontsize=14, fontweight="bold", y=0.995)
        fig.text(0.5, 0.945, subtitle, ha="center", va="top", fontsize=10, color="dimgray")
    else:
        fig.suptitle(experiment_name, fontsize=14, fontweight="bold")

    # Horizontal axis: PC1 of the target space (targets before, and after if
    # there is a switch, so a changed syllable is represented in the space).
    reference_targets = np.asarray(target, dtype=float)
    if target_after is not None:
        reference_targets = np.vstack([reference_targets, np.asarray(target_after, dtype=float)])
        # Each distinct vector once: swapped and unchanged targets are exact
        # copies of the originals, so only the shifted syllable adds a row.
        reference_targets = np.unique(reference_targets, axis=0)
    pc_center = reference_targets.mean(axis=0)
    _, _, vt = np.linalg.svd(reference_targets - pc_center, full_matrices=False)
    pc1 = vt[0]

    def project(vectors):
        return (np.asarray(vectors, dtype=float) - pc_center) @ pc1

    songs = [np.asarray(song) for song in songs]
    songs_pc1 = [project(song) for song in songs]
    target_pc1 = project(target)
    target_after_pc1 = None if target_after is None else project(target_after)

    all_feature_values = np.concatenate(songs_pc1)
    all_target_values = target_pc1
    if target_after_pc1 is not None:
        all_target_values = np.concatenate([all_target_values, target_after_pc1])

    xmin = min(all_feature_values.min(), all_target_values.min())
    xmax = max(all_feature_values.max(), all_target_values.max())

    def draw_target_lines(ax, target_set, position, ymin, ymax):
        """Draw target lines (already projected onto PC1) over a specific
        episode range.

        The line at `position` is bolded only if a target actually exists
        for that position; otherwise every line is drawn gray.
        """
        for target_idx in range(target_set.shape[0]):
            is_current = target_idx == position
            ax.vlines(
                target_set[target_idx],
                ymin=ymin,
                ymax=ymax,
                linestyle="--",
                color="black" if is_current else "0.6",
                alpha=1.0 if is_current else 0.4,
                linewidth=2.5 if is_current else 1.5,
            )

    for position, ax in enumerate(axes):
        xs, ys, point_colors = [], [], []

        for episode in range(first_episode, n_episodes):
            song = songs[episode]
            if position >= len(song):
                continue

            state = states[episode][position + 1] - 1
            xs.append(songs_pc1[episode][position])
            ys.append(episode - y_offset)
            point_colors.append(COLORS[state % len(COLORS)])

        ax.scatter(xs, ys, marker=".", s=5, color=point_colors, alpha=0.1)

        y_top = n_episodes - 1 - y_offset
        if not has_switch:
            draw_target_lines(ax, target_pc1, position, ymin=0, ymax=y_top)
        else:
            switch_y = -0.5
            draw_target_lines(ax, target_pc1, position, ymin=first_episode - y_offset, ymax=switch_y)
            draw_target_lines(ax, target_after_pc1, position, ymin=switch_y, ymax=y_top)
            ax.axhline(switch_y, color="black", linestyle="--", linewidth=1.5)

        ax.set_title(f"Position {position + 1}")
        ax.set_xlabel("PC1 of target space")
        ax.set_xlim(xmin - 0.1, xmax + 0.1)
        ax.set_ylim(first_episode - y_offset, y_top)
        ax.margins(y=0)

        if position > 0:
            ax.tick_params(labelleft=False)

    axes[0].set_ylabel("Episodes from switch" if has_switch else "Episode")
    # Label every 10,000 episodes (a value just past the last episode is drawn
    # at the top edge); with a switch, also the start of the window (e.g. -5000).
    bottom = first_episode - y_offset
    multiples = range(0, y_top + 2, 10000)
    ticks = [min(v, y_top) for v in multiples]
    labels = [str(v) for v in multiples]
    if has_switch:
        ticks, labels = [bottom] + ticks, [str(bottom)] + labels
    axes[0].set_yticks(ticks)
    axes[0].set_yticklabels(labels)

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
            label=state_name(state),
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
# Shared helpers for the RPE-effects panels
# ============================================================
#
# All input arrays (state, relative_quality, is_correct, undetermined,
# bulk_rpe, keep_correct, keep_incorrect) are expected to be shaped
# (n_episodes, n_syllables) and aligned to states[:, 1:] -- the same
# convention used throughout rpeanalysis.py. `state` here is that
# aligned array (e.g. states[:, 1:] itself), NOT the raw
# (n_episodes, n_syllables + 1) states array.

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


def rpe_stats(state, relative_quality, is_correct, undetermined, bulk_rpe,
              keep_correct, keep_incorrect, quality_pct=10):
    """Compute the 5 RPE-effect analyses' per-state (further/closer or
    incorrect/correct) mean bulk_rpe values for one run, without
    plotting. Each value is a (states, left_means, right_means) tuple.

    Returns a dict with keys: acoustic_all, acoustic_correct,
    acoustic_incorrect, syntax_all, syntax_balanced.
    """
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
    balanced_correct = keep_correct.ravel() & finite_bulk_flat
    balanced_incorrect = keep_incorrect.ravel() & finite_bulk_flat

    return {
        "acoustic_all": _quality_split_means(state_flat, quality_flat, bulk_flat, mask_all, quality_pct, all_states),
        "acoustic_correct": _quality_split_means(state_flat, quality_flat, bulk_flat, mask_correct, quality_pct, all_states),
        "acoustic_incorrect": _quality_split_means(state_flat, quality_flat, bulk_flat, mask_incorrect, quality_pct, all_states),
        "syntax_all": _state_group_means(state_flat, bulk_flat, mask_incorrect, mask_correct, all_states),
        "syntax_balanced": _state_group_means(state_flat, bulk_flat, balanced_incorrect, balanced_correct, all_states),
    }


_PANEL_NAMES = ["acoustic_all", "acoustic_correct", "acoustic_incorrect", "syntax_all", "syntax_balanced"]
_PANEL_TITLES = {
    "acoustic_all": (["Acoustic Effect"], "Further", "Closer"),
    "acoustic_correct": (["Acoustic Effect,", "Correct Sequence"], "Further", "Closer"),
    "acoustic_incorrect": (["Acoustic Effect,", "Incorrect Sequence"], "Further", "Closer"),
    "syntax_all": (["Syntax Effect (all)"], "Incorrect", "Correct"),
    "syntax_balanced": (["Syntax Effect (balanced)"], "Incorrect", "Correct"),
}


def _plot_panel(ax, labels, left_means, right_means, left_label, right_label, title_lines):
    """Draw one paired-dot panel: red dots (left) connected by a gray line
    to blue dots (right), each labeled."""
    x_left, x_right = -0.25, 0.25
    bad_color, good_color = "#D62728", "#1F77B4"

    for l, r in zip(left_means, right_means):
        if np.isfinite(l) and np.isfinite(r):
            ax.plot([x_left, x_right], [l, r], color="0.7", alpha=0.8, zorder=1)

    ax.scatter(np.full_like(left_means, x_left, dtype=float), left_means, color=bad_color, zorder=3)
    ax.scatter(np.full_like(right_means, x_right, dtype=float), right_means, color=good_color, zorder=3)

    rng = np.random.default_rng(0)
    jitter_scale = 0.06
    label_offset = 0.1
    jitters = rng.uniform(-jitter_scale, jitter_scale, size=len(labels))

    for i, label in enumerate(labels):
        if np.isfinite(left_means[i]):
            ax.text(x_left - label_offset + jitters[i], left_means[i], str(label),
                     fontsize=8, ha="right", va="center")
        if np.isfinite(right_means[i]):
            ax.text(x_right + label_offset + jitters[i], right_means[i], str(label),
                     fontsize=8, ha="left", va="center")

    ax.axhline(0, color="k", linestyle="--", linewidth=1)
    ax.set_xlim(-0.6, 0.6)
    ax.set_xticks([x_left, x_right])
    ax.set_xticklabels([left_label, right_label])
    ax.set_title("\n".join(title_lines), fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)


# ============================================================
# RPE effects plot (single run)
# ============================================================

def plot_rpe(
    state, relative_quality, is_correct, undetermined, bulk_rpe,
    keep_correct, keep_incorrect, match_pvals,
    experiment_name, alignment, mean_subtracted=False,
    exclude_first_n_episodes=0, exclude_last_n_episodes=0,
    quality_pct=10, save_path=None, show=True,
):
    """Produce the 5-panel bulk-RPE comparison superplot for one run.

    match_pvals : dict[int, float]
        Per-state KS-test p-value from `analyze()`'s balancing step. Note:
        if you exclude episodes here, these p-values still reflect the
        *original, unsliced* balance -- they are not recomputed for the
        excluded range. For a fully consistent picture, exclude episodes
        before calling `analyze()` instead.
    alignment, mean_subtracted : just for display in the title, purely
        cosmetic -- changing them does not change any computation.
    exclude_first_n_episodes, exclude_last_n_episodes : int
        Number of *episodes* (rows) to drop from the start/end. A count,
        not a proportion.
    quality_pct : percentile for the further/closer quality split in
        panels 1-3 (default 10 -> bottom 10% vs top 10%).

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

    stats = rpe_stats(state, relative_quality, is_correct, undetermined,
                       bulk_rpe, keep_correct, keep_incorrect, quality_pct)

    p_values = {}
    for name in _PANEL_NAMES:
        _, p = _paired_ttest(stats[name][1], stats[name][2])
        p_values[name] = p

    balance_pvals = np.array(list(match_pvals.values()), dtype=float)
    balance_pval_mean = np.nanmean(balance_pvals) if balance_pvals.size else np.nan
    balance_pval_std = np.nanstd(balance_pvals) if balance_pvals.size else np.nan

    fig, axes = plt.subplots(1, 5, figsize=(18, 4.5), sharey=False)
    fig.suptitle(experiment_name, fontsize=14, fontweight="bold", y=0.99)
    fig.text(0.5, 0.92, f"excluding first {exclude_first_n_episodes} and last {exclude_last_n_episodes} episodes",
              ha="center", va="center", fontsize=10)
    fig.text(0.5, 0.885, f"alignment: {alignment}, mean subtracted: {mean_subtracted}",
              ha="center", va="center", fontsize=9, style="italic")

    for i, name in enumerate(_PANEL_NAMES):
        states_i, left, right = stats[name]
        extra_lines, left_label, right_label = _PANEL_TITLES[name]
        title_lines = extra_lines + [f"p = {p_values[name]:.3g}"]
        if name == "syntax_balanced":
            title_lines.append(f"balance KS p = {balance_pval_mean:.3g} \u00b1 {balance_pval_std:.3g}")
        _plot_panel(axes[i], [state_letter(s) for s in states_i], left, right,
                    left_label, right_label, title_lines)

    axes[0].set_ylabel("Mean Bulk RPE")
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.15, top=0.68, wspace=0.35)

    stats_out = {
        name: {"states": s, "left": l, "right": r, "pval": p_values[name]}
        for name, (s, l, r) in stats.items()
    }
    stats_out["syntax_balanced"]["balance_pvals"] = match_pvals
    stats_out["syntax_balanced"]["balance_pval_mean"] = balance_pval_mean
    stats_out["syntax_balanced"]["balance_pval_std"] = balance_pval_std

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig, axes, stats_out


# ============================================================
# RPE effects plot (pooled across multiple runs)
# ============================================================

def plot_pooled_rpe(
    indexed_run_stats, match_pvals_list, experiment_name, alignment,
     exclude_first_n_episodes, exclude_last_n_episodes, mean_subtracted=False,
    save_path=None, show=True,
):
    """Pool per-run RPE-effect stats (from `rpe_stats`, one dict per run)
    and plot the 5-panel superplot on the pooled data.

    indexed_run_stats : list of (run_idx, stats_dict)
        stats_dict as returned by `rpe_stats`. Each state from each run
        is labeled "{run_idx}-{state}" so identical state numbers from
        different runs/animals are distinguishable as separate points,
        not conflated.
    match_pvals_list : list of dict[int, float]
        One match_pvals dict per run, pooled for the balance-diagnostic
        summary shown on panel 5.
    exclude_first_n_episodes, exclude_last_n_episodes : int
        Episode-exclusion window applied before pooling, shown here for
        reference only -- the actual exclusion must already have happened
        upstream (e.g. in analyze_run) before stats were computed.
    """
    pooled = {name: {"labels": [], "left": [], "right": []} for name in _PANEL_NAMES}

    for run_idx, run_stats in indexed_run_stats:
        for name in _PANEL_NAMES:
            states, left, right = run_stats[name]
            labels = [f"{run_idx}-{state_letter(s)}" for s in states]
            pooled[name]["labels"].extend(labels)
            pooled[name]["left"].append(left)
            pooled[name]["right"].append(right)

    for name in _PANEL_NAMES:
        pooled[name]["labels"] = np.array(pooled[name]["labels"], dtype=object)
        pooled[name]["left"] = np.concatenate(pooled[name]["left"]) if pooled[name]["left"] else np.array([])
        pooled[name]["right"] = np.concatenate(pooled[name]["right"]) if pooled[name]["right"] else np.array([])

    p_values = {}
    for name in _PANEL_NAMES:
        _, p = _paired_ttest(pooled[name]["left"], pooled[name]["right"])
        p_values[name] = p

    all_balance_pvals = np.array(
        [p for match_pvals in match_pvals_list for p in match_pvals.values()], dtype=float,
    )
    balance_pval_mean = np.nanmean(all_balance_pvals) if all_balance_pvals.size else np.nan
    balance_pval_std = np.nanstd(all_balance_pvals) if all_balance_pvals.size else np.nan

    fig, axes = plt.subplots(1, 5, figsize=(20, 4.5), sharey=False)
    fig.suptitle(experiment_name, fontsize=14, fontweight="bold", y=0.99)
    fig.text(0.5, 0.92, f"pooled across {len(indexed_run_stats)} runs",
              ha="center", va="center", fontsize=10)
    fig.text(0.5, 0.885, f"alignment: {alignment}, mean subtracted: {mean_subtracted}",
              ha="center", va="center", fontsize=9, style="italic")
    fig.text(0.5, 0.85,
              f"excluded first {exclude_first_n_episodes} / last {exclude_last_n_episodes} episodes",
              ha="center", va="center", fontsize=9, style="italic")

    for i, name in enumerate(_PANEL_NAMES):
        extra_lines, left_label, right_label = _PANEL_TITLES[name]
        title_lines = extra_lines + [f"p = {p_values[name]:.3g}"]
        if name == "syntax_balanced":
            title_lines.append(f"balance KS p = {balance_pval_mean:.3g} \u00b1 {balance_pval_std:.3g}")
        _plot_panel(axes[i], pooled[name]["labels"], pooled[name]["left"], pooled[name]["right"],
                    left_label, right_label, title_lines)

    axes[0].set_ylabel("Mean Bulk RPE")
    fig.subplots_adjust(left=0.05, right=0.98, bottom=0.15, top=0.65, wspace=0.45)

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig, axes, {"p_values": p_values, "balance_pval_mean": balance_pval_mean, "balance_pval_std": balance_pval_std}

# ============================================================
# Transition matrices
# ============================================================

def make_transition_matrix(states_chunk, n_states, normalize="row", min_transitions=15):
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


def plot_transitions(
    states, consolidation_interval, experiment_name="Experiment",
    normalize="row", vmax=1, save_path=None, show=True,
):
    
    states = np.array(states)
    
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

        matrix, counts = make_transition_matrix(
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
        ax.set_xticklabels([state_letter(s) for s in range(n_states)])
        ax.set_yticklabels([state_letter(s) for s in range(n_states)])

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

def plot_state_target_rmse(
    songs, states, target, consolidation_interval,
    target_after=None, target_change_episode=None, shifted_original_position=None,
    experiment_name="Experiment", vmax=1.0, save_path=None, show=True,
):
    """Heatmaps of the pairwise RMSE between each state's mean produced
    vector and each target, one panel per consolidation interval (same
    windowing as plot_transitions).

    Rows are the states (named as in the trajectory legend), columns are the
    targets (numbered by sequence position). A dark cell means the state's
    mean output is close to that target. A state that did not occur in an
    interval has a blank row.

    If target_after and target_change_episode are given (2Tutor), every panel
    is compared with all the distinct targets from before and after the
    switch: the original targets, labeled by their ORIGINAL position (1, 2,
    3), plus the shifted syllable's new vector, labeled "p'" where p is that
    syllable's original position (shifted_original_position, 0-based).
    Panels from after the switch say so in their titles.

    vmax : upper end of the color scale (default 1.0): any RMSE at or above
        it is drawn white (display only; the numbers printed in the cells are
        the true values). Pass None to use the largest RMSE shown instead.
        All panels share one scale.
    """
    songs = np.asarray(songs)
    states = np.asarray(states)
    n_episodes = states.shape[0]
    n_states = target.shape[0]

    # Columns: the original targets (by original position), plus, for 2Tutor,
    # the shifted syllable's new vector (labeled p').
    reference = np.asarray(target, dtype=float)
    column_labels = [str(i + 1) for i in range(n_states)]
    if target_after is not None and shifted_original_position is not None:
        new_rows = [
            row for row in np.asarray(target_after, dtype=float)
            if not any(np.array_equal(row, old) for old in reference)
        ]
        if len(new_rows) == 1:
            reference = np.vstack([reference, new_rows[0]])
            column_labels.append(f"{shifted_original_position + 1}'")
    n_targets = reference.shape[0]

    interval_starts = np.arange(0, n_episodes, consolidation_interval)
    n_intervals = len(interval_starts)

    matrices = []
    uses_new_target = []
    for start in interval_starts:
        stop = min(start + consolidation_interval, n_episodes)
        after_change = (
            target_after is not None
            and target_change_episode is not None
            and start >= target_change_episode
        )
        uses_new_target.append(after_change)

        window_songs = songs[start:stop]
        window_states = states[start:stop, 1:]
        matrix = np.full((n_states, n_targets), np.nan)
        for state in range(1, n_states + 1):
            mask = window_states == state
            if not mask.any():
                continue
            mean_vector = window_songs[mask].mean(axis=0)
            matrix[state - 1] = np.sqrt(np.mean((reference - mean_vector) ** 2, axis=1))
        matrices.append(matrix)

    if vmax is None:
        vmax = float(np.nanmax(np.concatenate([m.ravel() for m in matrices])))

    n_cols = int(np.ceil(np.sqrt(n_intervals)))
    n_rows = int(np.ceil(n_intervals / n_cols))

    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(3.0 * n_cols, 3.0 * n_rows), squeeze=False,
    )
    fig.suptitle(experiment_name + ": RMSE of each state's mean output to each target",
                 fontsize=14, fontweight="bold", y=0.98)

    for plot_idx, start in enumerate(interval_starts):
        stop = min(start + consolidation_interval, n_episodes)
        matrix = matrices[plot_idx]

        ax = axes.ravel()[plot_idx]
        ax.imshow(matrix, cmap="gray", vmin=0, vmax=vmax, aspect="equal")

        suffix = ", after switch" if uses_new_target[plot_idx] else ""
        ax.set_title(f"Episodes {start + 1}-{stop}{suffix}", fontsize=9)
        ax.set_xlabel("Target (original position)" if target_after is not None else "Target (position)")
        ax.set_ylabel("State")
        ax.set_xticks(np.arange(n_targets))
        ax.set_xticklabels(column_labels)
        ax.set_yticks(np.arange(n_states))
        ax.set_yticklabels([state_name(i).replace("State ", "") for i in range(n_states)])

        for row in range(n_states):
            for col in range(n_targets):
                value = matrix[row, col]
                if np.isnan(value):
                    continue
                ax.text(col, row, f"{value:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if value < 0.5 * vmax else "black")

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
    }


def plot_state_proportions(
    states, consolidation_interval, experiment_name="Experiment",
    vmax=1, save_path=None, show=True,
):
    states = np.array(states)

    """Plot the proportion of each non-zero state's occurrence for each
    consolidation interval as a heatmap, using the same windowing as
    plot_transitions."""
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

    nonzero_states = np.arange(1, n_states)
    proportions_by_interval = []

    for plot_idx, start in enumerate(interval_starts):
        stop = min(start + consolidation_interval, n_episodes)

        window = states[start:stop]
        window_nonzero = window[window != 0]

        if window_nonzero.size > 0:
            counts = np.array([(window_nonzero == s).sum() for s in nonzero_states])
            proportions = counts / window_nonzero.size
        else:
            proportions = np.full(nonzero_states.shape, np.nan)

        proportions_by_interval.append(proportions)

        ax = axes.ravel()[plot_idx]
        ax.imshow(
            proportions[None, :], cmap="gray_r", vmin=0, vmax=vmax, aspect="equal",
        )

        ax.set_title(f"Episodes {start + 1}-{stop}")
        ax.set_xlabel("State")
        ax.set_xticks(np.arange(n_states - 1))
        ax.set_xticklabels([state_letter(s) for s in nonzero_states])
        ax.set_yticks([])

        for col, value in enumerate(proportions):
            if np.isnan(value):
                continue
            ax.text(col, 0, f"{value:.2f}", ha="center", va="center", fontsize=8)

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
        "proportions": np.asarray(proportions_by_interval),
    }