"""Full experiment runners: initialize, train, analyze, and save results
for the HierarchicalAgent, HybridAgent and FlatAgent under a given set of params.
"""

import json

import numpy as np

from hiermodel.experiment_utils import (
    analyze_run,
    choose_two_close_setup,
    concat_results,
    init_models,
    make_output_dir,
    run_model,
    save_params,
    with_defaults,
)
NAMES = ("Hierarchical", "Hybrid", "Flat")
MODEL_KEYS = {"Hierarchical": "hiermodel", "Hybrid": "hybridmodel", "Flat": "flatmodel"}

from hiermodel.plotting import (
    plot_pooled_rpe,
    plot_state_proportions,
    plot_state_target_rmse,
    plot_trajectory,
    plot_transitions,
    state_name,
)

# ============================================================
# Natural learning: no perturbation
# ============================================================

def run_natural_learning(params, n_runs, include_transitions=False):
    """Run n_runs independent 'animals' per model type (Hierarchical and
    Flat) with no perturbation, for params["n_episodes"] each.

    Saves one params.json per model type, one trajectory plot per animal
    (indexed), and one pooled 5-panel RPE-effects plot per model type per
    alignment, all into a single timestamped output folder under results/.

    Returns a dict with keys: "out_dir", "hier_runs", "hybrid_runs", "flat_runs".
    """
    params = with_defaults(params)
    tag = params.get("experiment_tag")
    label = f"Natural Learning ({tag})" if tag else "Natural Learning"
    folder_tag = params.get("experiment_folder_tag", tag)  # short tag for the folder name
    out_dir = make_output_dir(f"natural_learning_{folder_tag}" if folder_tag else "natural_learning")

    hier_params = {**params, "experiment_name": f"{label}: Hierarchical"}
    hybrid_params = {**params, "experiment_name": f"{label}: Hybrid"}
    flat_params = {**params, "experiment_name": f"{label}: Flat"}
    params_by_name = {"Hierarchical": hier_params, "Hybrid": hybrid_params, "Flat": flat_params}
    for name, model_params in params_by_name.items():
        save_params(model_params, out_dir, filename=f"{name.lower()}_params.json")

    all_results = {name: [] for name in NAMES}
    stats_by_name_alignment = {
        name: {alignment: [] for alignment in ("time", "state")}
        for name in NAMES
    }
    match_pvals_by_name_alignment = {
        name: {alignment: [] for alignment in ("time", "state")}
        for name in NAMES
    }

    two_close_log = {}
    for run_idx in range(n_runs):
        animal_params = {**params, "seed": params["seed"] + run_idx}
        note = ""
        if params.get("target_mode") == "two_close":
            pair, far = choose_two_close_setup(
                params, params["n_syllables"], rng_seed=animal_params["seed"] + 5,
            )
            animal_params["close_pair"] = pair
            animal_params["initial_far_target"] = far
        inits = init_models(animal_params)
        target = inits["target"]
        if params.get("target_mode") == "two_close":
            # The farther initial output belongs to a STATE: the one keyed to
            # target `far` (the same state index in both agents).
            far_state = int(np.flatnonzero(inits["hiermodel"].state_target_idx == far)[0])
            far_state_name = state_name(far_state - 1)
            note = f" [close targets: pos {pair[0] + 1}&{pair[1] + 1}, far start: {far_state_name}]"
            two_close_log[run_idx] = {
                "close_pair": list(pair),
                "initial_far_target": far,
                "initial_far_state": far_state_name,
            }
            with open(out_dir / "two_close_choices.json", "w") as handle:
                json.dump(two_close_log, handle, indent=2)

        for name in NAMES:
            model = inits[MODEL_KEYS[name]]
            model_params = params_by_name[name]

            results = run_model(
                model, n_episodes=params.get(
                    f"n_episodes_{name.lower()[:4]}", params["n_episodes"]),
                consolidation_interval=params["consolidation_interval"],
                syntax_delay_episodes=params["syntax_delay_episodes"],
            )
            all_results[name].append(results)

            plot_trajectory(
                results["songs"], results["states"], target,
                experiment_name=f"{model_params['experiment_name']}, animal {run_idx}{note}",
                save_path=str(out_dir / f"{name.lower()}_run{run_idx:02d}_1_trajectory.png"),
                show=False,
            )
            
            if include_transitions:
                plot_state_target_rmse(
                    results["songs"], results["states"], target,
                    params["consolidation_interval"],
                    experiment_name=f"{model_params['experiment_name']}, animal {run_idx}{note}",
                    save_path=str(out_dir / f"{name.lower()}_run{run_idx:02d}_2_state_target_rmse.png"),
                    show=False,
                )
                plot_transitions(results["states"], 
                                 params["consolidation_interval"], 
                                 experiment_name=f"{model_params['experiment_name']}, animal {run_idx}{note}",
                                 save_path=str(out_dir / f"{name.lower()}_run{run_idx:02d}_3_transitions.png"),
                                 show=False)
                
                plot_state_proportions(results["states"], 
                                 params["consolidation_interval"], 
                                 experiment_name=f"{model_params['experiment_name']}, animal {run_idx}{note}",
                                 save_path=str(out_dir / f"{name.lower()}_run{run_idx:02d}_4_proportions.png"),
                                 show=False)

            for alignment in ("time", "state"):
                stats, match_pvals, collisions = analyze_run(
                    results, target, alignment, params["mean_subtract"], params["consolidation_interval"], 
                    exclude_first_n_episodes=params.get(
                        f"exclude_first_n_episodes_{name.lower()[:4]}", params["exclude_first_n_episodes"]),
                    exclude_last_n_episodes=params.get(f"exclude_last_n_episodes_{name.lower()[0:4]}", params["exclude_last_n_episodes"]))
                if collisions:
                    print(f"[{name}] run {run_idx} ({alignment}) collisions:", collisions)
                stats_by_name_alignment[name][alignment].append((run_idx, stats))
                match_pvals_by_name_alignment[name][alignment].append(match_pvals)

    for name in NAMES:
        model_params = params_by_name[name]
        for alignment in ("time", "state"):
            plot_pooled_rpe(
                stats_by_name_alignment[name][alignment],
                match_pvals_by_name_alignment[name][alignment],
                experiment_name=model_params["experiment_name"],
                alignment=alignment,
                exclude_first_n_episodes=params.get(
                        f"exclude_first_n_episodes_{name.lower()[:4]}", params["exclude_first_n_episodes"]),
                exclude_last_n_episodes=params.get(f"exclude_last_n_episodes_{name.lower()[0:4]}", params["exclude_last_n_episodes"]),
                mean_subtracted=params["mean_subtract"],
                save_path=str(out_dir / f"{name.lower()}_rpe_effects_pooled_{alignment}.png"),
                show=False,
            )
            print(f"[{name}] saved pooled rpe_effects_{alignment} plot")

    print(f"\nDone. All plots and params saved under {out_dir}")

    return {
        "out_dir": out_dir,
        "hier_runs": all_results["Hierarchical"],
        "hybrid_runs": all_results["Hybrid"],
        "flat_runs": all_results["Flat"],
    }


# ============================================================
# Lesion experiment: n_runs independent animals, pooled RPE analysis
# ============================================================

def run_lesion_experiment(params, lesion_target, n_runs, include_transitions=False):
    """Run n_runs independent 'animals' per model type (Hierarchical and
    Flat). Each animal has its own target/initial output and agent
    training randomness, runs normally for params["pre_lesion_episodes"],
    then has the given component lesioned and continues for the
    remainder up to params["n_episodes"].

    Saves one params.json per model type, one trajectory plot per animal
    (indexed), and one pooled 5-panel RPE-effects plot per model type
    per alignment, all into a single timestamped output folder.

    Parameters
    ----------
    lesion_target : {"acoustic", "syntax"}
    n_runs : int
        Number of independent animals per model type.

    Returns a dict with keys: "out_dir", "hier_runs", "hybrid_runs", "flat_runs".
    """
    if lesion_target not in ("acoustic", "syntax"):
        raise ValueError(f"lesion_target must be 'acoustic' or 'syntax', got {lesion_target!r}")

    # Optional per-target lesion time (pre_lesion_episodes_acoustic / _syntax).
    pre_lesion_episodes = params.get(
        f"pre_lesion_episodes_{lesion_target}", params["pre_lesion_episodes"],
    )
    # Total episodes per agent (n_episodes_hier / n_episodes_flat override n_episodes).
    post_lesion_by_name = {}
    for agent_name in NAMES:
        total = params.get(f"n_episodes_{agent_name.lower()[:4]}", params["n_episodes"])
        post_lesion_by_name[agent_name] = total - pre_lesion_episodes
        if post_lesion_by_name[agent_name] < 0:
            raise ValueError(
                f"pre_lesion_episodes ({pre_lesion_episodes}) exceeds n_episodes ({total})"
            )

    params = with_defaults(params)
    out_dir = make_output_dir(f"lesion_{lesion_target}_at{pre_lesion_episodes}")

    hier_params = {**params, "experiment_name": f"Lesion, {lesion_target.title()}: Hierarchical"}
    hybrid_params = {**params, "experiment_name": f"Lesion, {lesion_target.title()}: Hybrid"}
    flat_params = {**params, "experiment_name": f"Lesion, {lesion_target.title()}: Flat"}
    params_by_name = {"Hierarchical": hier_params, "Hybrid": hybrid_params, "Flat": flat_params}
    for name, model_params in params_by_name.items():
        save_params(model_params, out_dir, filename=f"{name.lower()}_params.json")

    all_results = {name: [] for name in NAMES}
    stats_by_name_alignment = {
        name: {alignment: [] for alignment in ("time", "state")}
        for name in NAMES
    }
    match_pvals_by_name_alignment = {
        name: {alignment: [] for alignment in ("time", "state")}
        for name in NAMES
    }

    for run_idx in range(n_runs):
        # A distinct seed per animal drives its own target, initial
        # output, and agent training randomness.
        animal_params = {**params, "seed": params["seed"] + run_idx}
        note = ""
        inits = init_models(animal_params)
        target = inits["target"]

        for name in NAMES:
            model = inits[MODEL_KEYS[name]]
            model_params = params_by_name[name]

            phase1 = run_model(
                model, n_episodes=pre_lesion_episodes,
                consolidation_interval=params["consolidation_interval"],
                syntax_delay_episodes=params["syntax_delay_episodes"],
            )
            actor = model.actor_acoustic if lesion_target == "acoustic" else model.actor_syntax
            actor.lesion()
            phase2 = run_model(
                model, n_episodes=post_lesion_by_name[name],
                consolidation_interval=params["consolidation_interval"],
                start_episode=pre_lesion_episodes,
                syntax_delay_episodes=params["syntax_delay_episodes"],
            )
            results = concat_results([phase1, phase2])
            all_results[name].append(results)

            plot_trajectory(
                results["songs"], results["states"], target,
                experiment_name=f"{model_params['experiment_name']}, animal {run_idx}",
                save_path=str(out_dir / f"{name.lower()}_run{run_idx:02d}_1_trajectory.png"),
                show=False,
            )
            
            if include_transitions:
                plot_state_target_rmse(
                    results["songs"], results["states"], target,
                    params["consolidation_interval"],
                    experiment_name=f"{model_params['experiment_name']}, animal {run_idx}{note}",
                    save_path=str(out_dir / f"{name.lower()}_run{run_idx:02d}_2_state_target_rmse.png"),
                    show=False,
                )
                plot_transitions(results["states"], 
                                 params["consolidation_interval"], 
                                 experiment_name=f"{model_params['experiment_name']}, animal {run_idx}{note}",
                                 save_path=str(out_dir / f"{name.lower()}_run{run_idx:02d}_3_transitions.png"),
                                 show=False)
                
                plot_state_proportions(results["states"], 
                                 params["consolidation_interval"], 
                                 experiment_name=f"{model_params['experiment_name']}, animal {run_idx}{note}",
                                 save_path=str(out_dir / f"{name.lower()}_run{run_idx:02d}_4_proportions.png"),
                                 show=False)

            for alignment in ("time", "state"):
                stats, match_pvals, collisions = analyze_run(
                    results, target, alignment, params["mean_subtract"], params["consolidation_interval"], 
                    exclude_first_n_episodes=params.get(
                        f"exclude_first_n_episodes_{name.lower()[:4]}", params["exclude_first_n_episodes"]),
                    exclude_last_n_episodes=params.get(f"exclude_last_n_episodes_{name.lower()[0:4]}", params["exclude_last_n_episodes"]))
                if collisions:
                    print(f"[{name}] run {run_idx} ({alignment}) collisions:", collisions)
                stats_by_name_alignment[name][alignment].append((run_idx, stats))
                match_pvals_by_name_alignment[name][alignment].append(match_pvals)

    for name in NAMES:
        model_params = params_by_name[name]
        for alignment in ("time", "state"):
            plot_pooled_rpe(
                stats_by_name_alignment[name][alignment],
                match_pvals_by_name_alignment[name][alignment],
                experiment_name=model_params["experiment_name"],
                alignment=alignment,
                exclude_first_n_episodes=params.get(
                        f"exclude_first_n_episodes_{name.lower()[:4]}", params["exclude_first_n_episodes"]),
                exclude_last_n_episodes=params.get(f"exclude_last_n_episodes_{name.lower()[0:4]}", params["exclude_last_n_episodes"]),
                mean_subtracted=params["mean_subtract"],
                save_path=str(out_dir / f"{name.lower()}_rpe_effects_pooled_{alignment}.png"),
                show=False,
            )
            print(f"[{name}] saved pooled rpe_effects_{alignment} plot")

    print(f"\nDone. All plots and params saved under {out_dir}")

    return {
        "out_dir": out_dir,
        "hier_runs": all_results["Hierarchical"],
        "hybrid_runs": all_results["Hybrid"],
        "flat_runs": all_results["Flat"],
    }