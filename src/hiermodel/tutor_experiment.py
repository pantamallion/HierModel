"""The 2Tutor experiment: a bird first learns the target sequence normally
(as in natural learning); then the target changes, as if a second tutor
sang a different song, and training continues.

The change: two positions swap and one of the two swapped syllables changes
slightly, e.g. A B C becomes A C# B. Both agents are updated to match:
  - Flat and Hybrid agents: the target sequence is replaced by position.
  - Hierarchical agent: the sequence target becomes A C# B, and the syllable
    that was keyed to C is now keyed to C# (the other syllable targets are
    unchanged).
"""

import json

import numpy as np

from hiermodel.experiment_utils import (
    analyze_run,
    concat_results,
    init_models,
    make_output_dir,
    make_tutor_target,
    run_model,
    save_params,
    with_defaults,
)
from hiermodel.plotting import (
    plot_pooled_rpe,
    plot_state_proportions,
    plot_state_target_rmse,
    plot_trajectory,
    plot_transitions,
)

NAMES = ("Hierarchical", "Hybrid", "Flat")
MODEL_KEYS = {"Hierarchical": "hiermodel", "Hybrid": "hybridmodel", "Flat": "flatmodel"}
ALIGNMENTS = ("time", "state")
PHASES = ("phase1", "phase2")


def with_tutor_defaults(params):
    """with_defaults plus the 2Tutor settings, so they are saved with the run.

    tutor_swap_positions : the two 0-based positions that swap, e.g. (1, 2),
        or "random" (default) to pick any two positions per animal.
    tutor_shift_position : the 0-based ORIGINAL position of the swapped
        syllable that changes slightly, or "random" (default) to pick one of
        the two swapped positions per animal. Choices are made per animal and
        shared by the hierarchical and flat agents of that animal.
    tutor_shift_distance : Euclidean size of that change (default 1.0, about
        10% of the typical distance between targets of norm 10).
    tutor_phase1_episodes : episodes of normal learning before the switch
        (default n_episodes).
    tutor_phase1_episodes_hier / tutor_phase1_episodes_flat : optional
        per-agent switch points that override tutor_phase1_episodes (e.g. the
        hierarchical agent can switch earlier than the flat one, which needs
        longer to settle its acoustics).
    tutor_phase2_episodes : episodes after the switch (default n_episodes).
    tutor_phase2_episodes_hier / tutor_phase2_episodes_flat : optional
        per-agent versions that override tutor_phase2_episodes.
    tutor_phase2_exclude_first_n_episodes : episodes trimmed from the start
        of phase 2 in the pooled RPE analysis (default 0, so the re-learning
        right after the switch is included).
    tutor_phase1_exclude_first_n_episodes : episodes trimmed from the start
        of phase 1 in the pooled RPE analysis (default
        exclude_first_n_episodes; must be shorter than the shortest phase 1).
    """
    out = with_defaults(params)
    out.setdefault("tutor_swap_positions", "random")
    out.setdefault("tutor_shift_position", "random")
    out.setdefault("tutor_shift_distance", 1.0)
    out.setdefault("tutor_phase1_episodes", out["n_episodes"])
    out.setdefault("tutor_phase1_episodes_hier", out["tutor_phase1_episodes"])
    out.setdefault("tutor_phase1_episodes_hybr", out["tutor_phase1_episodes"])
    out.setdefault("tutor_phase1_episodes_flat", out["tutor_phase1_episodes"])
    out.setdefault("tutor_phase2_episodes", out["n_episodes"])
    out.setdefault("tutor_phase2_episodes_hier", out["tutor_phase2_episodes"])
    out.setdefault("tutor_phase2_episodes_hybr", out["tutor_phase2_episodes"])
    out.setdefault("tutor_phase2_episodes_flat", out["tutor_phase2_episodes"])
    out.setdefault("tutor_hybrid_reseed", False)  # True: hybrid agent reseeds its chain for the new order at the switch
    out.setdefault("tutor_phase2_exclude_first_n_episodes", 0)
    out.setdefault("tutor_phase1_exclude_first_n_episodes", out["exclude_first_n_episodes"])
    return out


def choose_tutor_change(params, n_positions, rng_seed):
    """Pick, for one animal, which two positions swap and which of the two
    swapped syllables changes slightly. Uses the fixed values from params if
    they are given, otherwise draws them at random (reproducibly, from
    rng_seed). Returns (swap_positions, shift_position), 0-based."""
    rng = np.random.default_rng(rng_seed)

    swap = params["tutor_swap_positions"]
    if isinstance(swap, str) and swap == "random":
        swap = tuple(sorted(int(p) for p in rng.choice(n_positions, size=2, replace=False)))
    else:
        swap = tuple(swap)

    shift = params["tutor_shift_position"]
    if isinstance(shift, str) and shift == "random":
        shift = int(rng.choice(swap))
    return swap, int(shift)


def _empty_by_model():
    """Nested containers indexed by model name, alignment and phase."""
    return {
        name: {
            alignment: {phase: [] for phase in PHASES}
            for alignment in ALIGNMENTS
        }
        for name in NAMES
    }


def run_two_tutor_experiment(params, n_runs, include_transitions=False):
    """Run n_runs independent animals per model type through the 2Tutor
    protocol: params["n_episodes"] of normal learning, then the target
    changes and training continues for params["tutor_phase2_episodes"].

    Saves params, the before/after targets per animal (targets.json), one
    trajectory plot per animal (target lines change at the switch), optional
    transition/proportion heatmaps, and pooled RPE plots for each phase
    (phase 1 against the original targets, phase 2 against the new ones).

    Returns a dict with keys: "out_dir", "hier_runs", "hybrid_runs", "flat_runs".
    """
    params = with_tutor_defaults(params)
    phase1_by_name = {
        "Hierarchical": params["tutor_phase1_episodes_hier"],
        "Hybrid": params["tutor_phase1_episodes_hybr"],
        "Flat": params["tutor_phase1_episodes_flat"],
    }
    phase2_by_name = {
        "Hierarchical": params["tutor_phase2_episodes_hier"],
        "Hybrid": params["tutor_phase2_episodes_hybr"],
        "Flat": params["tutor_phase2_episodes_flat"],
    }
    interval = params["consolidation_interval"]
    delay = params["syntax_delay_episodes"]
    exclude_first_by_name = {
        name: {
            "phase1": params.get(
                f"tutor_phase1_exclude_first_n_episodes_{name.lower()[:4]}",
                params["tutor_phase1_exclude_first_n_episodes"],
            ),
            "phase2": params["tutor_phase2_exclude_first_n_episodes"],
        }
        for name in NAMES
    }

    out_dir = make_output_dir("2tutor" + params.get("tutor_folder_suffix", ""))
    hier_params = {**params, "experiment_name": "2Tutor: Hierarchical"}
    hybrid_params = {**params, "experiment_name": "2Tutor: Hybrid"}
    flat_params = {**params, "experiment_name": "2Tutor: Flat"}
    params_by_name = {"Hierarchical": hier_params, "Hybrid": hybrid_params, "Flat": flat_params}
    for name, model_params in params_by_name.items():
        save_params(model_params, out_dir, filename=f"{name.lower()}_params.json")

    all_results = {name: [] for name in NAMES}
    stats = _empty_by_model()
    pvals = _empty_by_model()
    target_log = {}

    for run_idx in range(n_runs):
        animal_params = {**params, "seed": params["seed"] + run_idx}
        inits = init_models(animal_params)
        target = inits["target"]
        swap_positions, shift_position = choose_tutor_change(
            params, params["n_syllables"], rng_seed=animal_params["seed"] + 4,
        )
        new_target = make_tutor_target(
            target,
            swap_positions=swap_positions,
            shift_position=shift_position,
            shift_distance=params["tutor_shift_distance"],
            rng_seed=animal_params["seed"] + 3,
        )
        change_text = (
            f"swap positions {swap_positions[0] + 1} and {swap_positions[1] + 1}, "
            f"shifted syllable: original position {shift_position + 1}"
        )
        print(f"animal {run_idx}: {change_text}")
        target_log[run_idx] = {
            "before": target.tolist(),
            "after": new_target.tolist(),
            "swap_positions": list(swap_positions),
            "shift_position": shift_position,
        }

        for name in NAMES:
            model = inits[MODEL_KEYS[name]]
            model_params = params_by_name[name]
            phase1_episodes = phase1_by_name[name]
            phase2_episodes = phase2_by_name[name]

            phase1 = run_model(
                model, n_episodes=phase1_episodes, consolidation_interval=interval,
                syntax_delay_episodes=delay,
            )
            model.change_targets(new_target)
            switch_clip = params.get(f"tutor_switch_clip_{name.lower()[:4]}")
            if switch_clip is not None:
                model.reset_logit_clip(
                    switch_clip,
                    hold=params.get(f"tutor_switch_clip_hold_{name.lower()[:4]}", 0),
                )
            if name == "Hybrid" and params.get("tutor_hybrid_reseed", False):
                # Variant: at the switch the hybrid agent's sequence is reset to
                # its initial condition and the NEW order is seeded (as if the
                # built-in chain were rewritten for the new tutor).
                model.reseed_chain()
            phase2 = run_model(
                model, n_episodes=phase2_episodes, consolidation_interval=interval,
                start_episode=phase1_episodes, syntax_delay_episodes=delay,
            )
            results = concat_results([phase1, phase2])
            all_results[name].append(results)

            title = f"{model_params['experiment_name']}, animal {run_idx} ({change_text})"
            plot_trajectory(
                results["songs"], results["states"], target,
                target_after=new_target, target_change_episode=phase1_episodes,
                experiment_name=title,
                save_path=str(out_dir / f"{name.lower()}_run{run_idx:02d}_1_trajectory.png"),
                show=False,
            )
            if include_transitions:
                plot_state_target_rmse(
                    results["songs"], results["states"], target, interval,
                    target_after=new_target, target_change_episode=phase1_episodes,
                    shifted_original_position=shift_position,
                    experiment_name=title,
                    save_path=str(out_dir / f"{name.lower()}_run{run_idx:02d}_2_state_target_rmse.png"),
                    show=False,
                )
                plot_transitions(
                    results["states"], interval, experiment_name=title,
                    save_path=str(out_dir / f"{name.lower()}_run{run_idx:02d}_3_transitions.png"),
                    show=False,
                )
                plot_state_proportions(
                    results["states"], interval, experiment_name=title,
                    save_path=str(out_dir / f"{name.lower()}_run{run_idx:02d}_4_proportions.png"),
                    show=False,
                )

            for alignment in ALIGNMENTS:
                for phase_name, phase_results, phase_target in (
                    ("phase1", phase1, target), ("phase2", phase2, new_target),
                ):
                    run_stats, match_pvals, collisions = analyze_run(
                        phase_results, phase_target, alignment,
                        params["mean_subtract"], interval,
                        exclude_first_n_episodes=exclude_first_by_name[name][phase_name],
                        exclude_last_n_episodes=params.get(f"exclude_last_n_episodes_{name.lower()[0:4]}", params["exclude_last_n_episodes"]),
                    )
                    if collisions:
                        print(f"[{name}] run {run_idx} {phase_name} ({alignment}) collisions:", collisions)
                    stats[name][alignment][phase_name].append((run_idx, run_stats))
                    pvals[name][alignment][phase_name].append(match_pvals)

    for name in NAMES:
        model_params = params_by_name[name]
        for alignment in ALIGNMENTS:
            for phase_name in PHASES:
                plot_pooled_rpe(
                    stats[name][alignment][phase_name],
                    pvals[name][alignment][phase_name],
                    experiment_name=f"{model_params['experiment_name']} ({phase_name})",
                    alignment=alignment,
                    exclude_first_n_episodes=exclude_first_by_name[name][phase_name],
                    exclude_last_n_episodes=params.get(f"exclude_last_n_episodes_{name.lower()[0:4]}", params["exclude_last_n_episodes"]),
                    mean_subtracted=params["mean_subtract"],
                    save_path=str(out_dir / f"{name.lower()}_rpe_effects_pooled_{alignment}_{phase_name}.png"),
                    show=False,
                )
                print(f"[{name}] saved pooled rpe_effects_{alignment} plot ({phase_name})")

    with open(out_dir / "targets.json", "w") as handle:
        json.dump(target_log, handle, indent=2)

    print(f"\nDone. All plots and params saved under {out_dir}")

    return {
        "out_dir": out_dir,
        "hier_runs": all_results["Hierarchical"],
        "hybrid_runs": all_results["Hybrid"],
        "flat_runs": all_results["Flat"],
    }
