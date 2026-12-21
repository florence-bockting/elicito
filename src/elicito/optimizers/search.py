"""
Objective and search box shared by the derivative-free searches
"""

from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from elicito import models
from elicito.losses import spread_penalty, total_loss
from elicito.parameters import methods
from elicito.parameters._base import hyperparameter_values
from elicito.parameters.priors import Priors
from elicito.types import ExpertDict, Parameter, Target, Trainer

# The search uses a quarter of the training draws. A noisier objective is
# acceptable, because the result is only a start value.
SEARCH_FRACTION = 4
MIN_SEARCH_SAMPLES = 100

# Value reported for a set of hyperparameters that cannot be used. Nelder-Mead
# needs a finite number, and a usable point always scores far below this one.
PENALTY = 1e12


def hyper_names(parameters: list[Parameter]) -> list[str]:
    """
    List the hyperparameter names in the order the initializer uses

    Parameters
    ----------
    parameters
        List including dictionary with all information about the
        (hyper-)parameters.

    Returns
    -------
    names :
        Hyperparameter names, in the order of ``parameters``. A shared
        hyperparameter appears once.

    """
    names: list[str] = []
    for param in parameters:
        hyperparams = param["hyperparams"]
        if hyperparams is None:
            continue
        for hyp in hyperparams:
            names.append(hyperparams[hyp]["name"])
    # a shared hyperparameter is one value, so it gets one name
    return list(dict.fromkeys(names))


def variable_names(variables: Any) -> list[str]:
    """
    Read the hyperparameter name of each trainable value

    The prior model keeps its trainable values in a dict, keyed by
    hyperparameter name, in the order of `hyper_names`.

    Parameters
    ----------
    variables
        Trainable values of the prior model.

    Returns
    -------
    names :
        One hyperparameter name per value.

    """
    return list(variables)


def box_vector(box: dict[str, Any], names: list[str], key: str) -> list[float]:
    """Read one value per hyperparameter out of one entry of the box."""
    entry = box[key]
    if np.isscalar(entry):
        return [float(entry)] * len(names)  # type: ignore [arg-type]
    order = box["hyper"] if box["hyper"] is not None else names
    lookup = dict(zip(order, entry))
    return [float(lookup[name]) for name in names]


def start_vector(box: dict[str, Any], names: list[str]) -> list[float]:
    """Read one start value per hyperparameter out of the box."""
    return box_vector(box, names, "mean")


def score(  # noqa: PLR0913
    hyperparams: dict[str, Any],
    expert_elicited_statistics: dict[str, Any],
    parameters: list[Parameter],
    trainer: Trainer,
    model: Callable[..., Any],
    targets: list[Target],
    expert: ExpertDict,
    seed: int,
) -> float:
    """
    Compute the loss of one set of hyperparameter values

    The values are used as they are, without any training. A non-finite loss
    is reported as the largest float, so that a search can steer away from it.

    Parameters
    ----------
    hyperparams
        One value per hyperparameter, on the unconstrained scale.

    expert_elicited_statistics
        Elicited statistics of the expert.

    parameters
        List including dictionary with all information about the
        (hyper-)parameters.

    trainer
        Specification of trainer settings. Its ``num_samples`` decides how
        many prior draws the loss uses.

    model
        Generative model.

    targets
        Elicitation techniques and target quantities.

    expert
        Expert specification.

    seed
        Seed used for the forward simulation.

    Returns
    -------
    loss :
        Total loss against the expert-elicited statistics.

    """
    prior_model = Priors(
        ground_truth=False,
        init_matrix_slice={
            name: jnp.asarray(float(value), dtype=jnp.float32)
            for name, value in hyperparams.items()
        },
        trainer=trainer,
        parameters=parameters,
        network=None,
        expert=expert,
        seed=seed,
    )
    (value, _) = evaluate(
        prior_model=prior_model,
        expert_elicited_statistics=expert_elicited_statistics,
        model=model,
        targets=targets,
        seed=seed,
    )
    return value


def evaluate(  # noqa: PLR0913
    prior_model: Any,
    expert_elicited_statistics: dict[str, Any],
    model: Callable[..., Any],
    targets: list[Target],
    seed: int,
    run: Any = None,
    values: Any = None,
) -> tuple[float, dict[str, Any]]:
    """
    Simulate once from a prior model, and score the result

    The prior model is used as it is. The caller decides where its
    hyperparameter values come from: a fresh model built by ``score``, or the
    variables of a model under training.

    Parameters
    ----------
    prior_model
        Initialized prior model, ready to sample from.

    expert_elicited_statistics
        Elicited statistics of the expert.

    model
        Generative model.

    targets
        Elicitation techniques and target quantities.

    seed
        Seed used for the forward simulation.

    run
        Compiled simulation, built by
        [`compile_evaluate`][elicito.optimizers.search.compile_evaluate]. The eager
        path is used if it is not given.

    values
        Trainable values for ``run``. The default is the values of
        ``prior_model``.

    Returns
    -------
    value :
        Total loss against the expert-elicited statistics. A set of values
        that cannot be used is reported as a large finite number, so that a
        derivative-free search can steer away from it.

    output :
        Quantities of this simulation, in the keys that ``sgd_training`` uses
        for its results.

    """
    if run is None:
        (elicited, prior_sim, model_sim, target_quantities) = (
            models.one_forward_simulation(
                prior_model=prior_model, model=model, targets=targets, seed=seed
            )
        )
        (loss, indiv_losses, loss_components_expert, loss_components_training) = (
            total_loss(
                elicit_training=elicited,
                elicit_expert=expert_elicited_statistics,
                targets=targets,
            )
        )
    else:
        (
            elicited,
            prior_sim,
            model_sim,
            target_quantities,
            loss,
            indiv_losses,
            loss_components_expert,
            loss_components_training,
        ) = run(prior_model.init_priors if values is None else values)
    # `loss` has shape (1,). NumPy 2.5 rejects `float()` on an array
    # that is not 0-dimensional, so reduce the shape first.
    value = float(jnp.squeeze(loss))
    # A quantile query hides an overflow, so the loss alone is not enough.
    # One flat failure value would give the search nothing to follow, so
    # grade the penalty by the share of draws that overflow. The search can
    # then walk out of the bad region.
    bad = models.nonfinite_fraction(target_quantities)
    if bad > 0.0:
        value = PENALTY * (1.0 + bad)
    # A derivative-free search cannot use a non-finite value. Steer it away.
    elif not np.isfinite(value):
        value = PENALTY * 2.0

    output = {
        "target_quantities": target_quantities,
        "elicited_statistics": elicited,
        "prior_samples": prior_sim,
        "model_samples": model_sim,
        "loss_tensor_expert": loss_components_expert,
        "loss_tensor_model": loss_components_training,
        "loss": loss,
        "loss_component": indiv_losses,
    }
    return value, output


def compile_evaluate(
    prior_model: Any,
    model: Callable[..., Any],
    targets: list[Target],
    expert_elicited_statistics: dict[str, Any],
    seed: int,
) -> Any:
    """
    Compile the forward simulation and the loss once, and re-use them

    Eager execution dispatches every operation from Python. The arrays of one
    simulation are small, so this dispatch, and not the arithmetic, decides the
    runtime. A compiled function pays the dispatch once.

    The compiled function takes the trainable values of ``prior_model``, so
    each call can score other values. ``model`` and ``targets`` are read at
    trace time. A change to either needs a new compiled function.

    Parameters
    ----------
    prior_model
        Initialized prior model, ready to sample from.

    model
        Generative model.

    targets
        Elicitation techniques and target quantities.

    expert_elicited_statistics
        Elicited statistics of the expert.

    seed
        Seed used for the forward simulation.

    Returns
    -------
    run :
        Callable of the trainable values. It returns the four results of
        [`simulate_and_elicit`][elicito.models.simulate_and_elicit], followed by
        the four results of [`total_loss`][elicito.losses.total_loss].

    """
    static = eqx.partition(prior_model.init_priors, eqx.is_inexact_array)[1]

    @eqx.filter_jit
    def run(values: Any) -> Any:
        current = eqx.tree_at(
            lambda p: p.init_priors, prior_model, eqx.combine(values, static)
        )
        (elicited, prior_sim, model_sim, target_quantities) = (
            models.simulate_and_elicit(current, model, targets, seed)
        )
        (loss, indiv_losses, loss_components_expert, loss_components_training) = (
            total_loss(
                elicit_training=elicited,
                elicit_expert=expert_elicited_statistics,
                targets=targets,
            )
        )
        return (
            elicited,
            prior_sim,
            model_sim,
            target_quantities,
            loss,
            indiv_losses,
            loss_components_expert,
            loss_components_training,
        )

    return run


def compile_batch_evaluate(  # noqa: PLR0913
    prior_model: Any,
    model: Callable[..., Any],
    targets: list[Target],
    expert_elicited_statistics: dict[str, Any],
    seed: int,
    hyper_penalty: Callable[[dict[str, Any]], Any] | None = None,
    parameters: list[Parameter] | None = None,
) -> Any:
    """
    Compile the scores of many candidates, for one call per batch

    Each call of a compiled function has a fixed cost. A search that scores
    one candidate per call pays it for every candidate. This function runs
    the candidates of a batch with `jax.vmap` in one call, and returns only
    the small values that a score needs.

    Parameters
    ----------
    prior_model
        Initialized prior model, ready to sample from.

    model
        Generative model.

    targets
        Elicitation techniques and target quantities.

    expert_elicited_statistics
        Elicited statistics of the expert.

    seed
        Seed used for the forward simulation. Every candidate uses it.

    hyper_penalty
        Term of the user on the hyperparameter values, or ``None``.

    parameters
        Model parameters. Needed with ``hyper_penalty``.

    Returns
    -------
    batch :
        Callable of stacked trainable values, one row per candidate. It
        returns, one entry per candidate, the loss, the loss components, the
        share of non-finite target quantities, the spread penalty and the
        term of the user (zero without ``hyper_penalty``).

    """
    static = eqx.partition(prior_model.init_priors, eqx.is_inexact_array)[1]

    def one(values: Any) -> Any:
        current = eqx.tree_at(
            lambda p: p.init_priors, prior_model, eqx.combine(values, static)
        )
        (elicited, prior_sim, _, target_quantities) = models.simulate_and_elicit(
            current, model, targets, seed
        )
        (loss, indiv_losses, _, _) = total_loss(
            elicit_training=elicited,
            elicit_expert=expert_elicited_statistics,
            targets=targets,
        )
        # the share of non-finite values, as `models.nonfinite_fraction`
        flat = [
            jnp.ravel(jnp.asarray(value, dtype=jnp.float32))
            for value in target_quantities.values()
        ]
        bad = jnp.mean(~jnp.isfinite(jnp.concatenate(flat))) if flat else 0.0
        user = jnp.zeros(())
        if hyper_penalty is not None:
            user = hyper_penalty(hyperparameter_values(values, parameters or []))
        return (jnp.squeeze(loss), indiv_losses, bad, spread_penalty(prior_sim), user)

    return eqx.filter_jit(jax.vmap(one))


def score_candidates(
    batch: Any, candidates: list[dict[str, Any]], size: int, kappa: float = 0.0
) -> list[dict[str, Any]]:
    """
    Score candidates with a compiled batch, in chunks of one size

    The last chunk is filled up with copies of its first candidate, so every
    call has the same shape and the batch compiles once. The copies are not
    scored. The rules of a score are those of
    [`evaluate`][elicito.optimizers.search.evaluate]: a failed point gets a
    graded `PENALTY`, a usable point adds the penalties.

    Parameters
    ----------
    batch
        Compiled batch from
        [`compile_batch_evaluate`][elicito.optimizers.search.compile_batch_evaluate].

    candidates
        Trainable values of each candidate, by name.

    size
        Number of candidates in one call.

    kappa
        Weight of the spread penalty.

    Returns
    -------
    points :
        One dictionary per candidate, with the score (``value``), the loss
        components and the spread penalty.

    """
    names = list(candidates[0])
    points = []
    for start in range(0, len(candidates), size):
        chunk = candidates[start : start + size]
        filled = chunk + [chunk[0]] * (size - len(chunk))
        stacked = {
            name: jnp.asarray([float(c[name]) for c in filled], dtype=jnp.float32)
            for name in names
        }
        loss, components, bad, spread, user = batch(stacked)
        loss, bad, spread_np, user = (
            np.asarray(a, dtype=np.float64) for a in (loss, bad, spread, user)
        )
        for i in range(len(chunk)):
            value = float(loss[i])
            if bad[i] > 0.0:
                value = PENALTY * (1.0 + float(bad[i]))
            elif not np.isfinite(value):
                value = PENALTY * 2.0
            # a failed point keeps its order against the usable points
            if value < PENALTY:
                if kappa:
                    value += kappa * float(spread_np[i])
                value += float(user[i])
            points.append(
                {
                    "value": value,
                    "loss_component": [c[i] for c in components],
                    "penalty": spread[i],
                }
            )
    return points


def compile_score(  # noqa: PLR0913
    expert_elicited_statistics: dict[str, Any],
    parameters: list[Parameter],
    trainer: Trainer,
    model: Callable[..., Any],
    targets: list[Target],
    expert: ExpertDict,
    seed: int,
) -> Any:
    """
    Build one prior model, and trace its simulation once

    [`score`][elicito.optimizers.search.score] builds a prior model for every set of
    values. That costs 10 ms per evaluation, and it gives the compiler a new
    object each time, which forces a new trace. The scorer built here keeps one
    prior model, and writes the values into its variables.

    Parameters
    ----------
    expert_elicited_statistics
        Elicited statistics of the expert.

    parameters
        List including dictionary with all information about the
        (hyper-)parameters.

    trainer
        Specification of trainer settings. Its ``num_samples`` decides how
        many prior draws the loss uses.

    model
        Generative model.

    targets
        Elicitation techniques and target quantities.

    expert
        Expert specification.

    seed
        Seed used for the forward simulation.

    Returns
    -------
    scorer :
        Callable that takes one value per hyperparameter name, and returns the
        loss of that point.

    """
    prior_model, var_names = _search_prior(parameters, trainer, expert, seed)
    run = compile_evaluate(
        prior_model, model, targets, expert_elicited_statistics, seed
    )

    def scorer(hyperparams: dict[str, Any]) -> float:
        values = {
            name: jnp.asarray(float(hyperparams[name]), dtype=jnp.float32)
            for name in var_names
        }
        (value, _) = evaluate(
            prior_model=prior_model,
            expert_elicited_statistics=expert_elicited_statistics,
            model=model,
            targets=targets,
            seed=seed,
            run=run,
            values=values,
        )
        return value

    return scorer


def compile_batch_score(  # noqa: PLR0913
    expert_elicited_statistics: dict[str, Any],
    parameters: list[Parameter],
    trainer: Trainer,
    model: Callable[..., Any],
    targets: list[Target],
    expert: ExpertDict,
    seed: int,
) -> Any:
    """
    Build one prior model, and score many points in one call

    The batched form of [`compile_score`][elicito.optimizers.search.compile_score].
    A search that proposes several points at once, such as CMA-ES, scores
    them in one call of
    [`compile_batch_evaluate`][elicito.optimizers.search.compile_batch_evaluate].
    The scores are those of `compile_score`.

    Parameters
    ----------
    expert_elicited_statistics
        Elicited statistics of the expert.

    parameters
        List including dictionary with all information about the
        (hyper-)parameters.

    trainer
        Specification of trainer settings. Its ``num_samples`` decides how
        many prior draws the loss uses.

    model
        Generative model.

    targets
        Elicitation techniques and target quantities.

    expert
        Expert specification.

    seed
        Seed used for the forward simulation.

    Returns
    -------
    scores :
        Callable that takes a list of points, each with one value per
        hyperparameter name, and returns the loss of each point.

    """
    prior_model, var_names = _search_prior(parameters, trainer, expert, seed)
    batch = compile_batch_evaluate(
        prior_model, model, targets, expert_elicited_statistics, seed
    )

    def scores(candidates: list[dict[str, Any]]) -> list[float]:
        values = [{name: c[name] for name in var_names} for c in candidates]
        return [p["value"] for p in score_candidates(batch, values, len(values))]

    return scores


def _search_prior(
    parameters: list[Parameter], trainer: Trainer, expert: ExpertDict, seed: int
) -> tuple[Priors, list[str]]:
    """Build the prior model of a search, and name its trainable values"""
    names = hyper_names(parameters)
    prior_model = Priors(
        ground_truth=False,
        init_matrix_slice=dict.fromkeys(names, jnp.array(0.0)),
        trainer=trainer,
        parameters=parameters,
        network=None,
        expert=expert,
        seed=seed,
    )
    variables = methods.get_method(trainer["method"]).trainable_variables(prior_model)
    return prior_model, variable_names(variables)
