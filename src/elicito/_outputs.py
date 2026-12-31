"""
Create xr.DataTree for eliobj.results
"""

from collections.abc import Iterable
from typing import Any, Optional

import numpy as np
import xarray as xr

from elicito.types import ExpertDict, Parameter, Target, Trainer

MAIN_DIMS = ["replication", "epoch"]
"""main dimensions for history result objects"""


def create_hist_corrds(history: list[Any]) -> dict[str, Iterable[int]]:
    """Create coordinates for dim: replication, epoch

    Parameters
    ----------
    history :
        results of fitted eliobj per epoch

    Returns
    -------
    :
        mapping for coords property of xr.Dataset
    """
    return dict(
        replication=range(len(history)),
        epoch=range(len(history[0]["loss"])),
    )


def combine_reps(obj: Any, group: str) -> Any:
    """
    Stack replication dimension

    Helper function to handle the raw nested dictionary output

    Parameters
    ----------
    obj :
        fitted eliobj

    group :
        corresponds to key for selecting result in
        eliobj

    Returns
    -------
    Any
        stacked tensor with shape (replication, ...)
    """
    stacked: Any = np.stack([obj[i][group] for i in range(len(obj))])
    return stacked


def to_dataarray(
    obj: Any,
    group: str,
    dims: list[str],
    name: str,
    attrs: Optional[dict[str, str]] = None,
) -> xr.DataArray:
    """
    Create xr.DataArray for eliobj result

    Parameters
    ----------
    obj :
        fitted eliobj

    group :
        corresponds to key for selecting result in
        eliobj

    dims :
        dimensions of array (e.g., [replication, epoch])

    name :
        name that should appear in the dataset

    attrs :
        optional attributes for the dataarray provided
        as a dictionary

    Returns
    -------
    :
        xr.DataArray from eliobj result dictionary
    """
    obj_reps = combine_reps(obj, group)
    stacked = np.stack(obj_reps)
    return xr.DataArray(data=stacked, dims=dims, name=name, attrs=attrs)


def to_dataset(
    obj: Any, group: str, dims: list[str], names_subgroups: str | list[str]
) -> xr.Dataset:
    """
    Create a xr.Dataset from eliobj results

    Parameters
    ----------
    obj :
        fitted eliobj

    group :
        key corresponding to section in eliobj dictionary

    dims :
        dimensions of array (e.g., [replication, epoch])

    names_subgroups :
        name of single data variables in xr.Dataset

    Returns
    -------
    :
        xr.Dataset including subgroups as data variables
    """
    ds = xr.Dataset()
    obj_reps = combine_reps(obj, group)
    for i, name in enumerate(names_subgroups):
        ds[name] = xr.DataArray(data=np.stack(obj_reps)[..., i], dims=dims, name=name)
    return ds


def create_initialization_group(results: list[Any]) -> xr.Dataset:
    """
    Create result group for initialization runs

    Parameters
    ----------
    results :
        results of fitted eliobj for the final epoch

    Returns
    -------
    :
        xr.Dataset including information about initial
        hyperparameter values and corresponding loss per
        iteration.
    """
    init_loss = combine_reps(results, "init_loss_list")

    # the keys of init_matrix set the column order of the data below;
    # take the labels from the same source so they cannot diverge
    hyp_names = list(results[0]["init_matrix"].keys())

    da_init_hyp = xr.DataArray(
        data=np.stack(
            [
                np.stack([results[i]["init_matrix"][k] for i in range(len(results))])
                for k in results[0]["init_matrix"].keys()
            ],
            -1,
        ),
        dims=["replication", "iteration", "hyperparameter"],
        coords=dict(
            replication=range(len(results)),
            iteration=range(len(results[0]["init_loss_list"])),
            hyperparameter=hyp_names,
        ),
        name="hyperparameter",
        attrs=dict(description="Initial hyperparameter values per iteration."),
    )

    da_init_loss = xr.DataArray(
        data=init_loss[..., 0],
        dims=["replication", "iteration"],
        coords=dict(
            replication=range(len(results)),
            iteration=range(len(results[0]["init_loss_list"])),
        ),
        name="loss",
        attrs=dict(
            description=(
                "Total loss value corresponding to sampled "
                "hyperparameter vector per iteration."
            )
        ),
    )

    init = xr.Dataset()
    init["loss"] = da_init_loss
    init["hyperparameters"] = da_init_hyp
    init = init.assign_attrs(
        dict(
            description=(
                "Initial hyperparameter vectors and their corresponding "
                "losses for each iteration during initialization. "
                "After evaluating all iterations, the hyperparameter vector "
                "yielding the minimum loss is selected as initial values."
            )
        )
    )
    return init


def create_hyperparameter_group(history: list[Any]) -> xr.Dataset:
    """Create xr.Dataset from hyperparameter results in eliobj

    Parameters
    ----------
    history :
        results of fitted eliobj per epoch stored in a list of
        dictionaries

    Returns
    -------
    :
        xr.Dataset with variables corresponding to
        hyperparameter values and their gradients per epoch
    """
    # transform to set and then list to remove duplicate
    # names due to pot. sharing of hyperparameters
    hyp_names = history[0]["hyperparameter"].keys()

    obj_hyp = np.stack(
        [
            np.stack([history[i]["hyperparameter"][k][1:] for i in range(len(history))])
            for k in history[0]["hyperparameter"]
        ],
        -1,
    )

    ds_hyp = xr.Dataset(
        {
            k: xr.DataArray(data=obj_hyp[..., i], dims=MAIN_DIMS)
            for i, k in enumerate(hyp_names)
        }
    )

    # a derivative-free fitter, such as CMA-ES, records no gradient
    has_gradients = any(rep.get("hyperparameter_gradient") for rep in history)
    if has_gradients:
        ds_hyp_grad = to_dataset(
            obj=history,
            group="hyperparameter_gradient",
            dims=MAIN_DIMS,
            names_subgroups=[f"grad_{k}" for k in hyp_names],
        )
        hyp_group = ds_hyp.merge(ds_hyp_grad)
    else:
        hyp_group = ds_hyp

    hyp_group = hyp_group.assign_coords(create_hist_corrds(history))
    hyp_group = hyp_group.assign_attrs(
        {
            "description": (
                "Update of model hyperparameters and their gradients "
                "across epochs and per replication."
            )
        }
    )
    return hyp_group


def create_marginal_group(
    history: list[Any], parameters: list[Parameter]
) -> xr.Dataset:
    """
    Create xr.Dataset from marginal prior updates

    Summaries information about mean and standard deviation
    for each marginal prior distribution based on prior
    samples across epochs.

    Parameters
    ----------
    history :
        results of fitted eliobj per epoch stored in a list of
        dictionaries

    parameters :
        parameter information from eliobj

    Returns
    -------
    :
        xr.Dataset including information about mean and sd
        of the marginal priors across epochs
    """
    param_names = [parameters[i]["name"] for i in range(len(parameters))]

    marginal_group = xr.Dataset()
    for m in ["means", "stds"]:
        marginal_group[m[:-1]] = xr.DataArray(
            data=np.stack(
                [history[i]["hyperparameter"][m] for i in range(len(history))]
            ),
            dims=["replication", "epoch", "parameter"],
            coords=dict(
                replication=range(len(history)),
                epoch=range(len(history[0]["loss"])),
                parameter=param_names,
            ),
            name=m[:-1],
        )

    marginal_group = marginal_group.assign_attrs(
        {
            "description": (
                "Updates of mean and standard deviation of the marginal "
                "prior distribution for each model parameter across epochs. "
                "Computations are based on samples from the prior distributions."
            )
        }
    )
    return marginal_group


def create_loss_group(history: list[Any], targets: list[Target]) -> xr.Dataset:
    """
    Create xr.Dataset for loss section

    loss-xr.Dataset incl. total loss value as well
    single loss components per epoch

    Parameters
    ----------
    history :
        results of fitted eliobj per epoch stored in a list of
        dictionaries

    targets :
        target information from eliobj

    Returns
    -------
    :
        xr.Dataset including information about total loss
        and loss components per epoch
    """
    ds_loss = xr.Dataset()
    ds_loss["total_loss"] = to_dataarray(
        obj=history,
        group="loss",
        dims=MAIN_DIMS,
        name="loss",
    )

    ds_loss["penalty"] = to_dataarray(
        obj=history,
        group="penalty",
        dims=MAIN_DIMS,
        name="penalty",
    )

    ds_loss_comp = to_dataset(
        obj=history,
        group="loss_component",
        dims=MAIN_DIMS,
        # the losses are in the order of the targets. A dict that a compiled
        # function returns has sorted keys, so its order cannot name them.
        names_subgroups=[tar["name"] for tar in targets],
    )
    loss_group = ds_loss.merge(ds_loss_comp)

    loss_group = loss_group.assign_coords(create_hist_corrds(history))
    loss_group = loss_group.assign_attrs(
        {
            "description": (
                "Update of total loss and single loss components"
                " across epochs and for each replication."
            )
        }
    )
    return loss_group


def create_result_group(
    results: list[Any],
    group: str,
    description: str,
    dim_name: Optional[str] = None,
    base_dims: Optional[list[str]] = None,
) -> xr.Dataset:
    """
    Build an xarray.Dataset from eliobj results for a given group.

    Parameters
    ----------
    results :
        results of fitted eliobj for the final epoch

    group :
        Name of the group to extract (e.g. "model_samples").

    description :
        Description to attach to each DataArray.

    dim_name :
        prefix used to name dimensions additional to base dimensions.

    base_dims :
        Dimension names for the first axes (default: ["replication","batch","draw"]).

    Returns
    -------
    :
        Dataset containing one DataArray per variable in the group.
    """
    if base_dims is None:
        base_dims = ["replication", "batch", "draw"]

    ds_group = xr.Dataset(attrs=dict(description=description))

    n_replications = len(results)
    for num, (k, _) in enumerate(results[0][group].items()):
        # stack over replications
        var = np.stack([results[i][group][k] for i in range(n_replications)])
        shape = var.shape

        # separate base dims and extra dims
        n_extra = len(shape) - len(base_dims)
        extra_dims = [
            f"{dim_name}{num}_dim{j}" for j in range(n_extra)
        ]  # unique per variable
        dims = base_dims + extra_dims

        # coords for base dims
        coords = {dim: np.arange(shape[i]) for i, dim in enumerate(base_dims)}

        # coords for extra dims
        for j, dim in enumerate(extra_dims):
            coords[dim] = np.arange(shape[len(base_dims) + j])

        da = xr.DataArray(data=var, dims=dims, coords=coords, name=k)

        ds_group[k] = da

    return ds_group


def create_prior_ds(results: list[Any], parameters: list[Parameter]) -> xr.Dataset:
    """Create prior group for Inference data

    Parameters
    ----------
    results :
        results of fitted eliobj for the final epoch

    parameters :
        parameter information from eliobj

    Returns
    -------
    :
        dataset containing prior samples per model parameter
    """
    ds_prior = xr.Dataset(
        attrs={
            "description": (
                "Samples drawn from the model parameter's "
                "prior distribution in the last epoch."
            )
        }
    )
    param_names = [parameters[k]["name"] for k in range(len(parameters))]
    ds_prior.attrs["model_parameters"] = param_names
    for j, k in enumerate(param_names):
        prior = np.stack(
            [results[i]["prior_samples"][:, :, j] for i in range(len(results))]
        )

        da_prior = xr.DataArray(
            data=prior,
            dims=["replication", "batch", "draw"],
            coords=dict(
                replication=np.arange(prior.shape[0]),
                batch=np.arange(prior.shape[1]),
                draw=np.arange(prior.shape[2]),
            ),
            name=k,
        )

        ds_prior[k] = da_prior

    return ds_prior


def create_oracle_ds(results: list[Any], parameters: list[Parameter]) -> xr.Dataset:
    """Create oracle group for Inference data

    Parameters
    ----------
    results :
        results of fitted eliobj for the final epocheliobj :
        eliobj containing results section with training information
        about ground truth containt prior_samples and elicited_summaries
        used for learning

    parameters :
        parameter information from eliobj

    Returns
    -------
    :
        xr.Dataset containing oracle information
    """
    ds_oracle = xr.Dataset(
        attrs={
            "description": (
                "The concept of an 'oracle' refers to a situation in"
                " which a true prior distribution has been specified "
                "via el.expert.simulator (representing the ground truth). "
                "In this case, the method is run once in forward mode by "
                "sampling from the true prior, simulating from the generative"
                " model, and computing a set of 'true' elicited summaries."
                " These 'true' elicited summaries are then incorporated as "
                "expert information in the model. This procedure is useful for"
                " assessing the self-consistency of the algorithm and the "
                "informativeness of the elicited summaries wrt model hyperparameters."
            )
        }
    )
    priors_oracle = np.stack(
        [results[i]["expert_prior_samples"] for i in range(len(results))],
        0,
    )

    da_priors_oracle = xr.DataArray(
        data=priors_oracle,
        dims=["replication", "batch", "draw", "parameter"],
        coords=dict(
            replication=np.arange(priors_oracle.shape[0]),
            batch=np.arange(priors_oracle.shape[1]),
            draw=np.arange(priors_oracle.shape[2]),
            parameter=[parameters[k]["name"] for k in range(len(parameters))],
        ),
        name="prior samples",
        attrs=dict(description="Prior samples from ground truth (oracle)"),
    )

    ds_oracle["prior"] = da_priors_oracle

    ds_elicit = create_result_group(
        results,
        group="expert_elicited_statistics",
        description="Expert-elicited summaries",
        dim_name="summary",
        base_dims=["replication", "batch"],
    )

    return xr.merge([ds_oracle, ds_elicit])


def create_expert_ds(results: list[Any]) -> xr.Dataset:
    """
    Create expert group

    Only used if the expert answers are given to ``fit()``.

    Parameters
    ----------
    results :
        results of fitted eliobj for the final epoch

    Returns
    -------
    :
        xr.Dataset including information about the
        expert-elicited summaries
    """
    ds_elicit = create_result_group(
        results,
        group="expert_elicited_statistics",
        description=(
            "Expert-elicited summaries used to train " "the optimization algorithm."
        ),
        dim_name="summary",
        base_dims=["replication", "batch"],
    )

    return ds_elicit


def create_simulation_groups(
    results: list[Any], parameters: list[Parameter]
) -> dict[str, xr.DataTree]:
    """
    Create the groups that hold the simulated quantities

    The four groups are a function of the learned trainable variables, the
    generative model and the parameter definitions. `create_datatree` uses
    them for the last epoch of a fitted eliobj, `Elicit.sample` for a new
    forward pass.

    Parameters
    ----------
    results :
        one result dictionary per replication

    parameters :
        parameter information from eliobj

    Returns
    -------
    :
        mapping from group name to the corresponding subtree
    """
    prior_ds = create_prior_ds(results, parameters)
    model_ds = create_result_group(
        results,
        group="model_samples",
        dim_name="model",
        description=(
            "Simulated quantities returned from the user-specified"
            " generative model in the last epoch."
        ),
    )
    target_ds = create_result_group(
        results,
        group="target_quantities",
        dim_name="target",
        description=(
            "Simulated target quantities as specified in eliobj.targets."
            " Simulated target quantities refer either directly to returned "
            "values from the user-specified generative model or are computed"
            " from them via a custom target-function."
        ),
    )
    elicit_ds = create_result_group(
        results,
        group="elicited_statistics",
        dim_name="summary",
        description=(
            "Simulated elicited summaries. This data structure should match "
            "the expert-elicited summaries. The quantities are computed by "
            "applying a summary function (cf. elicitation technique) to the "
            "target quantities. A commonly used summary function is the "
            "computation of quantiles."
        ),
        base_dims=["replication", "batch"],
    )
    return {
        "prior": xr.DataTree(prior_ds),
        "model": xr.DataTree(model_ds),
        "target_quantity": xr.DataTree(target_ds),
        "elicited_summary": xr.DataTree(elicit_ds),
    }


def create_sample_tree(results: list[Any], parameters: list[Parameter]) -> xr.DataTree:
    """
    Create the result tree of a new forward pass

    Parameters
    ----------
    results :
        one simulation dictionary per replication

    parameters :
        parameter information from eliobj

    Returns
    -------
    :
        xr.DataTree with the prior, model, target and elicited summaries
    """
    res = xr.DataTree(name="samples")
    for name, group in create_simulation_groups(results, parameters).items():
        res = res.assign({name: group})
    return res


def create_datatree(  # noqa: PLR0913
    history: list[Any],
    results: list[Any],
    trainer: Trainer,
    parameters: list[Parameter],
    targets: list[Target],
    expert: ExpertDict,
) -> xr.DataTree:
    """
    Create data tree as final results object

    Parameters
    ----------
    history :
        results of fitted eliobj per epoch stored in a list of
        dictionaries

    results :
        results of fitted eliobj for the final epoch

    trainer :
        eliobj trainer dictionary

    parameters :
        parameter information from eliobj

    targets :
        target information from eliobj

    expert :
        eliobj expert dictionary

    Returns
    -------
    :
        xr.DataTree with final results
    """
    # Create the base DataTree
    res = xr.DataTree(name="results")

    # Create datasets for history_stats group
    coords = create_hist_corrds(history)

    # loss information across epochs
    loss_ds = create_loss_group(history, targets)

    # time per epoch
    time_ds = to_dataarray(
        history,
        "time",
        MAIN_DIMS,
        "time_epoch",
        {
            "description": (
                "Elapsed time (i.e., wall time) per epoch in seconds. Gradient"
                " descent runs several epochs in one compiled call; each of"
                " them gets the average time of that call."
            ),
            "unit": "seconds",
        },
    ).to_dataset()

    # seed per replication
    seed_ds = to_dataarray(
        results,
        "seed",
        ["replication"],
        "seed_replication",
        {"description": "The seed used for each replication."},
    ).to_dataset()

    time_seed_ds = time_ds.merge(seed_ds)

    # hyperparameter or mean and sd for each marginal prior
    # dependening on the used method
    history_dict = dict()
    history_dict["loss"] = xr.DataTree(loss_ds.assign_coords(coords))
    if trainer["method"] == "deep_prior":
        marginal_ds = create_marginal_group(history, parameters)
        history_dict["prior_marginal"] = xr.DataTree(marginal_ds)
    else:
        hyp_ds = create_hyperparameter_group(history)
        history_dict["hyperparameter"] = xr.DataTree(hyp_ds.assign_coords(coords))

    # combine history information in a tree
    history_stats = xr.DataTree(
        time_seed_ds.assign_coords(coords), children=history_dict
    )

    weights_ds = create_result_group(
        results,
        group="learned_weights",
        dim_name="weight",
        description=(
            "Learned values of the trainable variables in the last epoch."
            " For method='parametric_prior' these are the unconstrained"
            " hyperparameter values, keyed by hyperparameter name; for"
            " method='deep_prior' the weights and biases of the normalizing"
            " flow, where weight_i is the i-th float array of the flow."
        ),
        base_dims=["replication"],
    )

    # create final results object
    res = res.assign({"history_stats": history_stats})
    res = res.assign({"learned_weights": xr.DataTree(weights_ds)})

    try:
        expert["ground_truth"]
    except KeyError:
        expert_ds = create_expert_ds(results)
        res = res.assign({"expert": xr.DataTree(expert_ds)})
    else:
        oracle_ds = create_oracle_ds(results, parameters)
        res = res.assign({"oracle": xr.DataTree(oracle_ds)})

    if (trainer["method"] == "parametric_prior") and (
        results[0]["init_loss_list"] is not None
    ):
        init_ds = create_initialization_group(results)
        res = res.assign({"initialization": xr.DataTree(init_ds)})

    return res
