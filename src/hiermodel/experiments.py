"""Full experiment runners: initialize, train, analyze, and save results
for both HierarchicalAgent and FlatAgent under a given set of params.
"""

from hiermodel.experiment_utils import (
    analyze_run,
    concat_results,
    init_models,
    make_output_dir,
    run_model,
    save_params,
)
from hiermodel.plotting import (
    plot_pooled_rpe,
    plot_state_proportions,
    plot_trajectory,
    plot_transitions,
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

    Returns a dict with keys: "out_dir", "hier_runs", "flat_runs".
    """
    out_dir = make_output_dir("natural_learning")

    hier_params = {**params, "experiment_name": "Natural Learning: Hierarchical"}
    flat_params = {**params, "experiment_name": "Natural Learning: Flat"}
    save_params(hier_params, out_dir, filename="hierarchical_params.json")
    save_params(flat_params, out_dir, filename="flat_params.json")

    all_results = {"Hierarchical": [], "Flat": []}
    stats_by_name_alignment = {
        name: {alignment: [] for alignment in ("time", "state")}
        for name in ("Hierarchical", "Flat")
    }
    match_pvals_by_name_alignment = {
        name: {alignment: [] for alignment in ("time", "state")}
        for name in ("Hierarchical", "Flat")
    }

    for run_idx in range(n_runs):
        animal_params = {**params, "seed": params["seed"] + run_idx}
        inits = init_models(animal_params)
        target = inits["target"]

        for name in ("Hierarchical", "Flat"):
            model = inits["hiermodel"] if name == "Hierarchical" else inits["flatmodel"]
            model_params = hier_params if name == "Hierarchical" else flat_params

            results = run_model(
                model, n_episodes=params["n_episodes"],
                consolidation_interval=params["consolidation_interval"],
            )
            all_results[name].append(results)

            plot_trajectory(
                results["songs"], results["states"], target,
                experiment_name=f"{model_params['experiment_name']}, animal {run_idx}",
                save_path=str(out_dir / f"{name.lower()}_run{run_idx}_trajectory.png"),
                show=False,
            )
            
            if include_transitions:
                plot_transitions(results["states"], 
                                 params["consolidation_interval"]//3, 
                                 experiment_name=f"{model_params['experiment_name']}, animal {run_idx}",
                                 save_path=str(out_dir / f"{name.lower()}_run{run_idx}_transitions.png"),
                                 show=False)
                
                plot_state_proportions(results["states"], 
                                 params["consolidation_interval"]//3, 
                                 experiment_name=f"{model_params['experiment_name']}, animal {run_idx}",
                                 save_path=str(out_dir / f"{name.lower()}_run{run_idx}_proportions.png"),
                                 show=False)

            for alignment in ("time", "state"):
                stats, match_pvals, collisions = analyze_run(
                    results, target, alignment, params["mean_subtract"], params["consolidation_interval"], 
                    exclude_first_n_episodes=params["exclude_first_n_episodes"],
                    exclude_last_n_episodes=params["exclude_last_n_episodes"])
                if collisions:
                    print(f"[{name}] run {run_idx} ({alignment}) collisions:", collisions)
                stats_by_name_alignment[name][alignment].append((run_idx, stats))
                match_pvals_by_name_alignment[name][alignment].append(match_pvals)

    for name in ("Hierarchical", "Flat"):
        model_params = hier_params if name == "Hierarchical" else flat_params
        for alignment in ("time", "state"):
            plot_pooled_rpe(
                stats_by_name_alignment[name][alignment],
                match_pvals_by_name_alignment[name][alignment],
                experiment_name=model_params["experiment_name"],
                alignment=alignment,
                exclude_first_n_episodes=params["exclude_first_n_episodes"],
                exclude_last_n_episodes=params["exclude_last_n_episodes"],
                mean_subtracted=params["mean_subtract"],
                save_path=str(out_dir / f"{name.lower()}_rpe_effects_pooled_{alignment}.png"),
                show=False,
            )
            print(f"[{name}] saved pooled rpe_effects_{alignment} plot")

    print(f"\nDone. All plots and params saved under {out_dir}")

    return {
        "out_dir": out_dir,
        "hier_runs": all_results["Hierarchical"],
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

    Returns a dict with keys: "out_dir", "hier_runs", "flat_runs".
    """
    if lesion_target not in ("acoustic", "syntax"):
        raise ValueError(f"lesion_target must be 'acoustic' or 'syntax', got {lesion_target!r}")

    pre_lesion_episodes = params["pre_lesion_episodes"]
    post_lesion_episodes = params["n_episodes"] - pre_lesion_episodes
    if post_lesion_episodes < 0:
        raise ValueError(
            f"pre_lesion_episodes ({pre_lesion_episodes}) exceeds n_episodes ({params['n_episodes']})"
        )

    out_dir = make_output_dir(f"lesion_{lesion_target}")

    hier_params = {**params, "experiment_name": f"Lesion, {lesion_target.title()}: Hierarchical"}
    flat_params = {**params, "experiment_name": f"Lesion, {lesion_target.title()}: Flat"}
    save_params(hier_params, out_dir, filename="hierarchical_params.json")
    save_params(flat_params, out_dir, filename="flat_params.json")

    all_results = {"Hierarchical": [], "Flat": []}
    stats_by_name_alignment = {
        name: {alignment: [] for alignment in ("time", "state")}
        for name in ("Hierarchical", "Flat")
    }
    match_pvals_by_name_alignment = {
        name: {alignment: [] for alignment in ("time", "state")}
        for name in ("Hierarchical", "Flat")
    }

    for run_idx in range(n_runs):
        # A distinct seed per animal drives its own target, initial
        # output, and agent training randomness.
        animal_params = {**params, "seed": params["seed"] + run_idx}
        inits = init_models(animal_params)
        target = inits["target"]

        for name in ("Hierarchical", "Flat"):
            model = inits["hiermodel"] if name == "Hierarchical" else inits["flatmodel"]
            model_params = hier_params if name == "Hierarchical" else flat_params

            phase1 = run_model(
                model, n_episodes=pre_lesion_episodes,
                consolidation_interval=params["consolidation_interval"],
            )
            actor = model.actor_acoustic if lesion_target == "acoustic" else model.actor_syntax
            actor.lesion()
            phase2 = run_model(
                model, n_episodes=post_lesion_episodes,
                consolidation_interval=params["consolidation_interval"],
            )
            results = concat_results([phase1, phase2])
            all_results[name].append(results)

            plot_trajectory(
                results["songs"], results["states"], target,
                experiment_name=f"{model_params['experiment_name']}, animal {run_idx}",
                save_path=str(out_dir / f"{name.lower()}_run{run_idx}_trajectory.png"),
                show=False,
            )
            
            if include_transitions:
                plot_transitions(results["states"], 
                                 params["consolidation_interval"]//3, 
                                 experiment_name=f"{model_params['experiment_name']}, animal {run_idx}",
                                 save_path=str(out_dir / f"{name.lower()}_run{run_idx}_transitions.png"),
                                 show=False)
                
                plot_state_proportions(results["states"], 
                                 params["consolidation_interval"]//3, 
                                 experiment_name=f"{model_params['experiment_name']}, animal {run_idx}",
                                 save_path=str(out_dir / f"{name.lower()}_run{run_idx}_proportions.png"),
                                 show=False)

            for alignment in ("time", "state"):
                stats, match_pvals, collisions = analyze_run(
                    results, target, alignment, params["mean_subtract"], params["consolidation_interval"], 
                    exclude_first_n_episodes=params["exclude_first_n_episodes"],
                    exclude_last_n_episodes=params["exclude_last_n_episodes"])
                if collisions:
                    print(f"[{name}] run {run_idx} ({alignment}) collisions:", collisions)
                stats_by_name_alignment[name][alignment].append((run_idx, stats))
                match_pvals_by_name_alignment[name][alignment].append(match_pvals)

    for name in ("Hierarchical", "Flat"):
        model_params = hier_params if name == "Hierarchical" else flat_params
        for alignment in ("time", "state"):
            plot_pooled_rpe(
                stats_by_name_alignment[name][alignment],
                match_pvals_by_name_alignment[name][alignment],
                experiment_name=model_params["experiment_name"],
                alignment=alignment,
                exclude_first_n_episodes=params["exclude_first_n_episodes"],
                exclude_last_n_episodes=params["exclude_last_n_episodes"],
                mean_subtracted=params["mean_subtract"],
                save_path=str(out_dir / f"{name.lower()}_rpe_effects_pooled_{alignment}.png"),
                show=False,
            )
            print(f"[{name}] saved pooled rpe_effects_{alignment} plot")

    print(f"\nDone. All plots and params saved under {out_dir}")

    return {
        "out_dir": out_dir,
        "hier_runs": all_results["Hierarchical"],
        "flat_runs": all_results["Flat"],
    }