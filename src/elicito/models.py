"""
Generative model, and the forward pass from prior samples to elicited statistics
"""

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from elicito.parameters.priors import Priors
from elicito.targets import (
    computation_elicited_statistics,
    computation_target_quantities,
)
from elicito.types import Parameter, Target


def _widths(parameters: list[Parameter]) -> list[int]:
    """Count the columns of each parameter in the prior samples"""
    widths = []
    for param in parameters:
        # a multivariate prior has an array, cov or cov2tril hyperparameter
        sizes = [
            hyp["dim"]
            for hyp in (param["hyperparams"] or {}).values()
            if hyp["vtype"].vtype != "real"
        ]
        sizes += [np.shape(v)[-1] for v in param["fixed"].values() if np.ndim(v) > 0]
        widths.append(max(sizes, default=1))
    return widths


def simulate_from_generator(
    prior_samples: jax.Array,
    seed: int,
    model: Callable[..., Any],
    parameters: list[Parameter],
) -> Any:
    """
    Simulate data from the specified generative model.

    The model is written for one draw. It runs for every draw with
    `jax.vmap`, with the parameters as keyword arguments and its own key.

    Parameters
    ----------
    prior_samples
        Samples from the prior, shape ``(B, num_samples, num_params)``.

    seed
        Seed of the current workflow run.

    model
        Generative model for one draw.

    parameters
        Model parameters, in the order of the columns of ``prior_samples``.

    Returns
    -------
    model_simulations :
        Model outputs, each with the leading axes ``(B, num_samples)``.
    """
    names = [param["name"] for param in parameters]
    edges = np.cumsum([0, *_widths(parameters)])
    batches, draws = prior_samples.shape[:2]
    # one key per draw; the fold keeps them apart from the prior's keys
    key = jax.random.fold_in(jax.random.key(seed), 4)
    keys = jax.random.split(key, batches * draws).reshape(batches, draws)

    def one_draw(sample: jax.Array, draw_key: jax.Array) -> Any:
        args = {
            name: sample[lo] if hi - lo == 1 else sample[lo:hi]
            for name, lo, hi in zip(names, edges[:-1], edges[1:])
        }
        return model(**args, key=draw_key)

    return jax.vmap(jax.vmap(one_draw))(prior_samples, keys)


def all_finite(quantities: dict[str, Any]) -> bool:
    """
    Report whether every target quantity is finite

    A quantile query hides an overflow: the 95% quantile of a sample with a
    few infinite draws is still finite. Check the target quantities to see
    the overflow.

    Parameters
    ----------
    quantities
        Target quantities of one forward simulation.

    Returns
    -------
    finite :
        ``True`` if no target quantity holds an infinite or NAN value.

    """
    return all(
        bool(jnp.all(jnp.isfinite(jnp.asarray(value, dtype=jnp.float32))))
        for value in quantities.values()
    )


def nonfinite_fraction(quantities: dict[str, Any]) -> float:
    """
    Compute the share of target quantities that are not finite

    A search needs to know how bad a failure is, not only that it failed.

    Parameters
    ----------
    quantities
        Target quantities of one forward simulation.

    Returns
    -------
    fraction :
        Share of infinite or NAN values, over all target quantities.

    """
    bad = 0.0
    total = 0.0
    for value in quantities.values():
        array = jnp.asarray(value, dtype=jnp.float32)
        bad += float(jnp.sum(~jnp.isfinite(array)))
        total += float(array.size)
    if total == 0.0:
        return 0.0
    return bad / total


def one_forward_simulation(
    prior_model: Priors, model: Callable[..., Any], targets: list[Target], seed: int
) -> tuple[dict[Any, Any], jax.Array, dict[Any, Any], dict[Any, Any]]:
    """
    Run one forward simulation from prior samples to elicited statistics.

    The simulation is done by
    [`simulate_and_elicit`][elicito.models.simulate_and_elicit].

    Parameters
    ----------
    prior_model
        Initialized prior distributions which can be used for sampling.

    model
        Specification of generative model

    targets
        List of target quantities

    seed
        Random seed.

    Returns
    -------
    elicited_statistics :
        Dictionary containing the elicited statistics that can be used to
        compute the loss components

    prior_samples :
        Samples from prior distributions

    model_simulations :
        Samples from the generative model (likelihood) given the prior samples
        for the model parameters

    target_quantities :
        Target quantities as a function of the model simulations.

    """
    return simulate_and_elicit(prior_model, model, targets, seed)


def simulate_and_elicit(
    prior_model: Priors, model: Callable[..., Any], targets: list[Target], seed: int
) -> tuple[dict[Any, Any], jax.Array, dict[Any, Any], dict[Any, Any]]:
    """
    Run one forward simulation

    Every draw comes from keys made from ``seed``, so the same seed gives
    the same simulation, also inside `jax.jit`.

    Parameters
    ----------
    prior_model
        Initialized prior distributions which can be used for sampling.

    model
        Specification of generative model

    targets
        List of target quantities

    seed
        Random seed.

    Returns
    -------
    elicited_statistics :
        Dictionary containing the elicited statistics that can be used to
        compute the loss components

    prior_samples :
        Samples from prior distributions

    model_simulations :
        Samples from the generative model (likelihood) given the prior samples
        for the model parameters

    target_quantities :
        Target quantities as a function of the model simulations.

    """
    # generate samples from initialized prior
    prior_samples = prior_model()
    # simulate prior predictive distribution based on prior samples
    # and generative model
    model_simulations = simulate_from_generator(
        prior_samples, seed, model, prior_model.parameters
    )
    # compute the target quantities
    target_quantities = computation_target_quantities(
        model_simulations, prior_samples, targets
    )
    # compute the elicited statistics by applying a specific elicitation
    # method on the target quantities
    elicited_statistics = computation_elicited_statistics(target_quantities, targets)
    return (elicited_statistics, prior_samples, model_simulations, target_quantities)
