"""
Specification of target quantities and elicited statistics
"""

import inspect
from typing import Any

import jax
import jax.numpy as jnp

from elicito.types import Target


def pearson_correlation(prior_samples: jax.Array) -> jax.Array:
    """
    Compute pearson correlation coefficient

    pearson correlation coefficient between model parameters

    Parameters
    ----------
    prior_samples
        Samples from prior distributions

    Returns
    -------
    correlation :
        Pearson correlation coefficient
    """
    centered = prior_samples - jnp.mean(prior_samples, axis=1, keepdims=True)
    cov = jnp.einsum("bsi,bsj->bij", centered, centered)
    sd = jnp.sqrt(jnp.diagonal(cov, axis1=1, axis2=2))
    cor = cov / (sd[:, :, None] * sd[:, None, :])
    # the upper triangle by position, row by row: (0, 1), (0, 2), (1, 2), ...
    rows, cols = jnp.triu_indices(prior_samples.shape[-1], k=1)
    return cor[:, rows, cols]


def median_unbiased_quantiles(samples: jax.Array, probs: jax.Array) -> jax.Array:
    """
    Compute median-unbiased quantiles over the last axis

    The quantiles of Hyndman and Fan (1996), type 8. They have the least bias
    for a small number of samples.

    Parameters
    ----------
    samples
        Samples on the last axis.

    probs
        Probabilities of the quantiles, between 0 and 1.

    Returns
    -------
    quantiles :
        Quantiles on the last axis, one for each probability.
    """
    n = samples.shape[-1]
    ordered = jnp.sort(samples, axis=-1)
    # position in the ordered samples, counted from 1
    position = jnp.clip(n * probs + (probs + 1.0) / 3.0, 1.0, n)
    lower = jnp.floor(position).astype(jnp.int32)
    weight = position - lower
    upper = jnp.minimum(lower + 1, n)
    low = jnp.take(ordered, lower - 1, axis=-1)
    high = jnp.take(ordered, upper - 1, axis=-1)
    return low + weight * (high - low)


# TODO: Update Custom Target Function
def use_custom_functions(
    simulations: dict[str, Any], custom_func: Any, per_draw: bool = False
) -> Any:
    """
    Prepare user-defined functions

    Parameters
    ----------
    simulations
        Simulations from generative model

    custom_func
        User-defined function

    per_draw
        Whether the function is written for one draw. Then it runs over the
        first two axes, the batches and the draws, with `jax.vmap`.

    Returns
    -------
    custom_function :
        Custom function with keyword arguments
    """
    # the signature, not __code__, so that a wrapper can rename the arguments
    vars_from_func = inspect.signature(custom_func).parameters
    res = {f"{var}": simulations[var] for var in vars_from_func if var in simulations}
    if per_draw:
        return jax.vmap(jax.vmap(lambda args: custom_func(**args)))(res)
    return custom_func(**res)


def computation_elicited_statistics(
    target_quantities: dict[str, jax.Array],  # shape=[B, num_samples, num_obs]
    targets: list[Target],
) -> dict[str, jax.Array]:  # shape=[B, num_stats]
    """
    Compute the elicited statistics

    elicited statistics from the target quantities by applying a
    prespecified elicitation technique.

    Parameters
    ----------
    target_quantities
        Simulated target quantities.

    targets
        List of target quantities

    Returns
    -------
    elicits_res :
        simulated elicited statistics.

    """
    # initialize dict for storing results
    elicits_res = dict()
    # loop over elicitation techniques
    for i in range(len(targets)):
        # use custom method if specified otherwise use built-in methods
        if targets[i]["query"]["name"] == "custom":
            elicited_statistic = use_custom_functions(
                target_quantities, targets[i]["query"]["value"]
            )
            elicits_res[targets[i]["name"]] = elicited_statistic

        if targets[i]["query"]["name"] == "identity":
            elicits_res[targets[i]["name"]] = target_quantities[targets[i]["name"]]

        if targets[i]["query"]["name"] == "pearson_correlation":
            # compute correlation between model parameters (used for
            # learning correlation structure of joint prior)
            elicited_statistic = pearson_correlation(
                target_quantities[targets[i]["name"]]
            )
            # save correlation in result dictionary
            elicits_res[targets[i]["name"]] = elicited_statistic

        if targets[i]["query"]["name"] == "quantiles":
            # the query stores percent
            probs = jnp.asarray(targets[i]["query"]["value"]) / 100.0

            # reshape target quantity
            target_tensor = target_quantities[targets[i]["name"]]
            tensor_rank = len(target_tensor.shape)

            if (
                (tensor_rank == 3)  # noqa: PLR2004
                and (target_tensor.shape[1] is not None)
                and (target_tensor.shape[2] is not None)
            ):
                quan_reshaped = target_tensor.reshape(
                    target_tensor.shape[0],
                    target_tensor.shape[1] * target_tensor.shape[2],
                )
            elif tensor_rank == 2:  # noqa: PLR2004
                quan_reshaped = target_tensor
            else:
                msg = (
                    "Rank of tensor of target quantity must be <=3, "
                    f"but got {tensor_rank}. "
                    f"For target quantity {targets[i]['name']}"
                )
                raise ValueError(msg)

            # compute quantiles, on the last axis
            elicited_statistic = median_unbiased_quantiles(quan_reshaped, probs)
            elicits_res[targets[i]["name"]] = elicited_statistic

    # return results
    return elicits_res


def computation_target_quantities(
    model_simulations: dict[str, jax.Array],
    prior_samples: jax.Array,  # shape=[B,rep,num_param]
    targets: list[Target],
) -> dict[str, jax.Array]:
    """
    Compute target quantities from model simulations.

    Parameters
    ----------
    model_simulations
        Simulations from generative model.

    prior_samples
        Samples from prior distributions of model parameters. Currently only
        needed if correlations between model parameters is used as elicitation
        technique.

    targets
        List of target quantities

    Returns
    -------
    targets_res :
        computed target quantities.
    """
    # initialize dict for storing results
    targets_res = dict()
    # loop over target quantities
    for i in range(len(targets)):
        tar = targets[i]
        # use correlation between model parameters
        if tar["query"]["name"] == "pearson_correlation":
            # a panel gives each expert its own prior samples as an output
            target_quantity = (model_simulations or {}).get(
                tar["output"], prior_samples
            )
        # use custom target method
        elif callable(tar["output"]):
            target_quantity = use_custom_functions(
                model_simulations, tar["output"], per_draw=tar.get("per_draw", True)
            )
        # target quantity equal to output of GenerativeModel
        else:
            target_quantity = model_simulations[tar["output"]]
        # select= keeps one part, as an index from Elicit
        if tar.get("select") is not None:
            target_quantity = target_quantity[tar["select"]]

        # save target quantities
        targets_res[tar["name"]] = target_quantity

    return targets_res
