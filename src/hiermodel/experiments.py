"""Full experiment runners: initialize, train, analyze, and save results
for both HierarchicalAgent and FlatAgent under a given set of params.
"""

from hiermodel.experiment_utils import (
    initialize_models,
    run_model,
    concatenate_results,
    analyze_and_plot,
    make_output_dir,
    save_params,
)


def run_natural_learning(params):
    """Run matched Hierarchical and Flat agents for params["n_episodes"]
    with no perturbation, saving all plots and the params that generated
    them into a timestamped output folder under results/.

    Returns a dict with keys: "out_dir", "hier_results", "flat_results".
    """
    out_dir = make_output_dir("natural_learning")
    save_params(params, out_dir)
    
    # Override experiment_name so plot titles reflect this experiment,
    # regardless of whatever the caller's params dict already had set.
    params = {**params, "experiment_name": f"Natural Learning"}

    inits = initialize_models(params)
    target = inits["target"]
    hier = inits["hiermodel"]
    flat = inits["flatmodel"]

    hier_results = run_model(
        hier,
        n_episodes=params["n_episodes"],
        consolidation_interval=params["consolidation_interval"],
    )
    flat_results = run_model(
        flat,
        n_episodes=params["n_episodes"],
        consolidation_interval=params["consolidation_interval"],
    )

    analyze_and_plot(hier_results, "Hierarchical", target, params, out_dir, include_transitions=True)
    analyze_and_plot(flat_results, "Flat", target, params, out_dir, include_transitions=True)

    print(f"\nDone. All plots and params.json saved under {out_dir}")

    return {
        "out_dir": out_dir,
        "hier_results": hier_results,
        "flat_results": flat_results,
    }

def run_lesion_experiment(params, lesion_target):
    """Run matched Hierarchical and Flat agents normally for
    params["pre_lesion_episodes"], then lesion the given component
    (forcing zero output and halting learning for that actor) and
    continue for the remaining episodes up to params["n_episodes"]
    total.

    Parameters
    ----------
    lesion_target : {"acoustic", "syntax"}
        Which actor to lesion partway through the run.

    Returns a dict with keys: "out_dir", "hier_results", "flat_results".
    """
    if lesion_target not in ("acoustic", "syntax"):
        raise ValueError(f"lesion_target must be 'acoustic' or 'syntax', got {lesion_target!r}")

    pre_lesion_episodes = params["pre_lesion_episodes"]
    post_lesion_episodes = params["n_episodes"] - pre_lesion_episodes

    if post_lesion_episodes < 0:
        raise ValueError(
            f"pre_lesion_episodes ({pre_lesion_episodes}) exceeds "
            f"n_episodes ({params['n_episodes']})"
        )

    # Override experiment_name so plot titles reflect this experiment,
    # regardless of whatever the caller's params dict already had set.
    params = {**params, "experiment_name": f"Lesion, {lesion_target.title()}"}

    out_dir = make_output_dir(f"lesion_{lesion_target}")
    save_params(params, out_dir)

    inits = initialize_models(params)
    target = inits["target"]

    results_by_name = {}

    for name, model in [("Hierarchical", inits["hiermodel"]), ("Flat", inits["flatmodel"])]:
        phase1 = run_model(
            model,
            n_episodes=pre_lesion_episodes,
            consolidation_interval=params["consolidation_interval"],
        )

        actor = model.actor_acoustic if lesion_target == "acoustic" else model.actor_syntax
        actor.lesion()

        phase2 = run_model(
            model,
            n_episodes=post_lesion_episodes,
            consolidation_interval=params["consolidation_interval"],
        )

        full_results = concatenate_results([phase1, phase2])
        analyze_and_plot(full_results, name, target, params, out_dir)
        results_by_name[name] = full_results

    print(f"\nDone. All plots and params.json saved under {out_dir}")

    return {
        "out_dir": out_dir,
        "hier_results": results_by_name["Hierarchical"],
        "flat_results": results_by_name["Flat"],
    }