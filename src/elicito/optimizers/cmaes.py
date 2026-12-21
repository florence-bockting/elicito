"""
Global search for the hyperparameters of a parametric prior, with CMA-ES
"""

import logging
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import cma  # type: ignore [import-untyped]
import jax.numpy as jnp
import numpy as np

from elicito._progress import ProgressTable
from elicito.losses import spread_penalty
from elicito.optimizers import search
from elicito.optimizers.search import (
    MIN_SEARCH_SAMPLES,
    PENALTY,
    SEARCH_FRACTION,
    box_vector,
    hyper_names,
    variable_names,
)
from elicito.parameters import methods
from elicito.parameters._base import hyperparameter_values
from elicito.types import ExpertDict, Parameter, Target, Trainer

if TYPE_CHECKING:
    from elicito.initializers.methods import InitMethod

logger = logging.getLogger(__name__)

# Step size of the first generation, as a share of the box radius. CMA-ES
# adapts the step size afterwards. Half the radius covers the box, and keeps
# most of the first generation inside it.
SIGMA_FRACTION = 2.0

# First step size of `cma_training`, on the unconstrained scale. The fitter
# has no box to read a scale from, so the value is a setting of the optimizer.
DEFAULT_SIGMA0 = 0.5

# Value of `Elicit(optimizer=...)` that selects the CMA-ES fitter
CMAES = "cmaes"

# A run of `cma_training` that gains less than STALL_GAIN (a share of its best
# loss) in STALL_GENERATIONS generations has stalled, and restarts. Measured on
# the PyMC guide (issue #73): 0 of 10 seeds failed, against 2 of 10 without
# restarts.
STALL_GENERATIONS = 10
STALL_GAIN = 0.01


def _stalled(run_best: list[float]) -> bool:
    """Tell if a run gained less than STALL_GAIN in STALL_GENERATIONS generations"""
    if len(run_best) <= STALL_GENERATIONS:
        return False
    old = run_best[-STALL_GENERATIONS - 1]
    return bool(old - run_best[-1] < STALL_GAIN * abs(old))


def _restart_seed(seed: int, restart: int) -> int:
    """Seed of the cma sampler in one restart, distinct from every other run"""
    state = np.random.SeedSequence([int(seed), restart]).generate_state(1)[0]
    # cma reads a seed of 0 as "draw a random seed"
    return int(state) % (2**32 - 1) + 1


def cma_search(  # noqa: PLR0913
    expert_elicited_statistics: dict[str, Any],
    parameters: list[Parameter],
    trainer: Trainer,
    model: Callable[..., Any],
    targets: list[Target],
    expert: ExpertDict,
    distribution: dict[str, Any],
    max_evals: int,
    seed: int,
) -> dict[str, Any]:
    """
    Search a start value with CMA-ES, before any gradient step

    The search reads the whole initialization box, not only its centre. It
    starts at the centre, with a step size of half the radius, and it keeps
    every candidate inside the box. It needs no gradient, so it cannot diverge
    through an exploding gradient.

    Use this method when you cannot place the box around the answer. A wide
    box gives the two local methods, ``warmstart`` and the box samplers, the
    first basin they meet, which is not the best one. Measured on the human
    growth model, from a box of radius 5 around zero, the warm start ended at
    a loss of 482.9 and CMA-ES at 27.7, in about the same number of
    evaluations.

    Parameters
    ----------
    expert_elicited_statistics
        Elicited statistics of the expert.

    parameters
        List including dictionary with all information about the
        (hyper-)parameters.

    trainer
        Specification of trainer settings.

    model
        Generative model.

    targets
        Elicitation techniques and target quantities.

    expert
        Expert specification.

    distribution
        Initialization box. Its centre is the start point of the search, and
        its radius sets both the step size and the bounds.

    max_evals
        Budget, in objective evaluations. The search stops at the end of the
        generation that reaches the budget, so it can use a few more.

    seed
        Seed used for the forward simulation.

    Returns
    -------
    hyperparams :
        One value per hyperparameter, on the unconstrained scale.

    """
    names = hyper_names(parameters)
    search_trainer = dict(trainer)
    search_trainer["num_samples"] = max(
        MIN_SEARCH_SAMPLES,
        trainer["num_samples"] // SEARCH_FRACTION,
    )

    centre = np.asarray(box_vector(distribution, names, "mean"), dtype=np.float64)
    radius = np.asarray(box_vector(distribution, names, "radius"), dtype=np.float64)

    options = {
        "CMA_stds": radius,
        "bounds": [centre - radius, centre + radius],
        "maxfevals": max_evals,
        # cma reads a seed of 0 as "draw a random seed"
        "seed": int(seed) + 1,
        "verbose": -9,
        "verb_log": 0,
    }

    # A failed point is scored as a large finite number, so the last generation
    # can be worse than a point seen before. Keep the best usable point.
    best: dict[str, Any] = {"value": PENALTY, "values": None}

    # the candidates of a generation are scored in one call
    scores = search.compile_batch_score(
        expert_elicited_statistics=expert_elicited_statistics,
        parameters=parameters,
        trainer=search_trainer,  # type: ignore [arg-type]
        model=model,
        targets=targets,
        expert=expert,
        seed=seed,
    )

    strategy = cma.CMAEvolutionStrategy(centre, 1.0 / SIGMA_FRACTION, options)
    used = 0
    while used < max_evals and not strategy.stop():
        candidates = strategy.ask()
        losses = [
            float(value) for value in scores([dict(zip(names, c)) for c in candidates])
        ]
        for candidate, value in zip(candidates, losses):
            if value < best["value"]:
                best["value"] = value
                best["values"] = np.array(candidate, dtype=np.float64)
        used += len(candidates)
        strategy.tell(candidates, losses)

    if best["values"] is None:
        logger.warning(
            "CMA-ES: every evaluated point failed. The centre of the "
            "initialization box is used as the start value. Re-centre the "
            "box, or reduce its radius."
        )
        values = centre
    else:
        logger.info(f"CMA-ES: loss {best['value']:.4f} after {used} evaluations.")
        values = best["values"]

    return {name: float(value) for name, value in zip(names, values)}


def box_step_size(
    init_method: "InitMethod",
    initializer: Any,
    parameters: list[Parameter],
) -> Any:
    """
    Read the first step size of the training out of the initialization box

    The box states the scale of every hyperparameter. A coordinate with a
    wide radius needs a wide first step. The box is only a scale and a start
    point here: it does not bound the search.

    Parameters
    ----------
    init_method
        Initialization method that ``initializer`` selects.

    initializer
        Specification of the initialization method.

    parameters
        List including dictionary with all information about the
        (hyper-)parameters.

    Returns
    -------
    sigma0 :
        Step size per hyperparameter name, or ``DEFAULT_SIGMA0`` if the
        initialization method does not hand its box to the training.

    """
    if not init_method.skips_search(dict(optimizer=CMAES)):
        return DEFAULT_SIGMA0

    names = hyper_names(parameters)
    radius = box_vector(dict(initializer["distribution"]), names, "radius")
    return {name: value / SIGMA_FRACTION for name, value in zip(names, radius)}


def _step_size(
    sigma0: Any, names: list[str], default: Any = DEFAULT_SIGMA0
) -> tuple[float, list[float] | None]:
    """
    Split the ``sigma0`` setting into a scalar and a per-coordinate vector

    CMA-ES uses one step size for every coordinate. A different step size per
    hyperparameter is handled by ``CMA_stds``, which rescales each coordinate.
    The step size of coordinate i is then ``sigma0 * CMA_stds[i]``, so a
    per-hyperparameter setting keeps the scalar at 1.0.

    Parameters
    ----------
    sigma0
        One step size for every coordinate, or a step size per hyperparameter
        name. A name that is not given gets its step size from ``default``.

    names
        Hyperparameter name of each trainable variable.

    default
        Step size of a hyperparameter that ``sigma0`` does not name. One
        number, or one number per hyperparameter name.

    Raises
    ------
    ValueError
        A key of ``sigma0`` is not a hyperparameter of the model.

    Returns
    -------
    sigma0 :
        First step size, as one number.

    stds :
        One multiplier per coordinate, or None if ``sigma0`` is a number.

    """
    if not isinstance(sigma0, dict):
        return float(sigma0), None

    unknown = sorted(set(sigma0) - set(names))
    if unknown:
        msg = (
            f"optimizer(sigma0=...) has the unknown hyperparameter(s) "
            f"{unknown}. The hyperparameters of this model are "
            f"{sorted(set(names))}."
        )
        raise ValueError(msg)

    if not isinstance(default, dict):
        default = dict.fromkeys(names, default)
    stds = [
        float(sigma0.get(name, default.get(name, DEFAULT_SIGMA0))) for name in names
    ]
    return 1.0, stds


def cma_training(  # noqa: PLR0912, PLR0913, PLR0915
    expert_elicited_statistics: dict[str, Any],
    prior_model_init: Any,
    trainer: Trainer,
    optimizer: dict[str, Any],
    model: Callable[..., Any],
    targets: list[Target],
    parameters: list[Parameter],
    seed: int,
    progress: int,
    default_sigma0: Any = DEFAULT_SIGMA0,
) -> tuple[dict[Any, Any], dict[Any, Any]]:
    """
    Fit the hyperparameters of a parametric prior with CMA-ES

    The search replaces the gradient descent of
    [`sgd_training`][elicito.optimizers.sgd.sgd_training]. It needs no gradient,
    so it cannot diverge through an exploding gradient, and it can leave a
    local basin that a gradient step cannot leave. It costs more forward
    simulations for the same number of history points, because one generation
    needs one simulation per candidate.

    The search starts at the values that the initialization produced. It is
    not bounded. Every candidate is scored on the same seed, so two candidates
    differ only in their hyperparameters.

    A run that stops, or that gains less than 1 % of its best loss in 10
    generations, starts again at the same start value, with twice the
    population (IPOP-CMA-ES). The runs share the budget. A larger population
    sees more of the loss surface, so a later run can leave a basin or a flat
    region that an earlier run stayed in.

    The two return values have the same structure as those of
    ``sgd_training``, with one generation of the first run in the place of
    one epoch. A generation of a restart, with a larger population, adds one
    point for each population of the first run. Each history point is the
    best point found so far. All replications then have the same number of
    history points. The gradient history is empty.

    Parameters
    ----------
    expert_elicited_statistics
        Elicited statistics of the expert.

    prior_model_init
        Initialized prior model. Its trainable values hold the start value.

    trainer
        Settings for the optimization phase. ``epochs`` is read as the budget
        in forward simulations.

    optimizer
        Settings of the search. ``sigma0`` is the first step size, on the
        unconstrained scale. ``popsize`` is the number of candidates in one
        generation of the first run; the CMA-ES rule is used if it is not
        given. ``restarts=False`` gives one run, without restarts.

    model
        Generative model.

    targets
        List of target quantities.

    parameters
        List of model parameters.

    seed
        Internally used seed for reproducible results.

    progress
        Whether the progress of the training is printed.

    default_sigma0
        First step size, used if ``optimizer`` does not give ``sigma0``. See
        [`box_step_size`][elicito.optimizers.cmaes.box_step_size].

    Returns
    -------
    res_ep :
        Results saved for each generation (history).

    output_res :
        Results of the best point found (results).

    """
    prior_model = prior_model_init
    method = methods.get_method(trainer["method"])
    res_dict = method.new_history(prior_model, parameters)
    names = variable_names(method.trainable_variables(prior_model))
    start = [float(prior_model.init_priors[name]) for name in names]
    budget = int(trainer["epochs"])

    options: dict[str, Any] = {
        "maxfevals": budget,
        # cma reads a seed of 0 as "draw a random seed"
        "seed": int(seed) + 1,
        "verbose": -9,
        "verb_log": 0,
    }
    if optimizer.get("popsize") is not None:
        options["popsize"] = int(optimizer["popsize"])

    # the box sets the step size of a hyperparameter that `sigma0` does not
    # name, so a partial `sigma0` overrides the box one coordinate at a time
    sigma0, stds = _step_size(
        optimizer.get("sigma0", default_sigma0),
        names,
        default_sigma0,
    )
    if stds is not None:
        options["CMA_stds"] = stds

    def as_values(vector: Any) -> dict[str, Any]:
        """One trainable value per hyperparameter, out of a CMA-ES vector"""
        return {
            name: jnp.asarray(float(value), dtype=jnp.float32)
            for name, value in zip(names, vector)
        }

    kappa = trainer.get("kappa", 0.0)
    hyper_penalty = trainer.get("penalty")

    # compiled once: the batch scores the candidates of a generation, the
    # single run gives the full outputs of the returned point
    batch = search.compile_batch_evaluate(
        prior_model,
        model,
        targets,
        expert_elicited_statistics,
        seed,
        hyper_penalty=hyper_penalty,
        parameters=parameters,
    )
    run = search.compile_evaluate(
        prior_model, model, targets, expert_elicited_statistics, seed
    )

    def objective(vector: Any) -> tuple[float, dict[str, Any]]:
        values = as_values(vector)
        value, output = search.evaluate(
            prior_model=prior_model,
            expert_elicited_statistics=expert_elicited_statistics,
            model=model,
            targets=targets,
            seed=seed,
            run=run,
            values=values,
        )
        # the penalty enters the score of the search, not the recorded loss.
        # A failed point already carries the PENALTY sentinel, and must keep
        # its order against the usable points.
        if value < PENALTY:
            if kappa:
                value += kappa * float(spread_penalty(output["prior_samples"]))
            if hyper_penalty is not None:
                hyper = hyperparameter_values(values, parameters)
                value += float(hyper_penalty(hyper))
        return value, output

    total_losses = []
    component_losses = []
    penalties = []
    time_per_epoch = []

    # A failed point is scored as a large finite number, so a later point can
    # be worse than a point seen before. Keep the best usable point.
    best: dict[str, Any] = {"value": PENALTY, "values": None}

    bar = ProgressTable(
        "Training",
        total=budget,
        disable=progress == 0,
        loss=float("nan"),
    )

    def record(point: dict[str, Any], seconds: float) -> None:
        """Add one history point. Its loss and its values describe one point."""
        # the parametric method records the values only; CMA-ES never
        # trains a deep prior, so no prior samples are needed here
        method.record_epoch(res_dict, None, as_values(point["values"]), parameters)
        # the history keeps the score of the search, not the raw loss. A
        # point whose forward simulation overflows carries a small raw loss,
        # and would else read as progress.
        total_losses.append(jnp.asarray(point["value"], dtype=jnp.float32))
        component_losses.append(point["loss_component"])
        penalties.append(point["penalty"])
        time_per_epoch.append(seconds)

    restarts = bool(optimizer.get("restarts", True))
    strategy = cma.CMAEvolutionStrategy(start, sigma0, options)
    # evaluations per history point: the population of the first run
    step = strategy.popsize
    used = 0
    restart = 0
    # best score of the current run after each of its generations
    run_best: list[float] = []
    while used < budget:
        # without restarts, a stalled run goes on, as one run always did
        if strategy.stop() or (restarts and _stalled(run_best)):
            # IPOP: start again with twice the population. A restart whose
            # first generation does not fit into the budget is not started.
            popsize = 2 * strategy.popsize
            if not restarts or budget - used < popsize:
                break
            restart += 1
            options = {
                **options,
                "popsize": popsize,
                "maxfevals": budget - used,
                "seed": _restart_seed(seed, restart),
            }
            strategy = cma.CMAEvolutionStrategy(start, sigma0, options)
            run_best = []
        # the first run may end one generation past the budget, as it always
        # did. A restart has larger generations, so it ends inside the budget.
        if restart and budget - used < strategy.popsize:
            break
        generation_time_start = time.time()

        candidates = strategy.ask()
        # chunks of the first population: a restart keeps the compiled shape
        points = search.score_candidates(
            batch, [dict(zip(names, c)) for c in candidates], step, kappa
        )
        losses = []
        leader: dict[str, Any] = {"value": None, "values": None}
        for candidate, point in zip(candidates, points):
            value = point["value"]
            losses.append(value)
            if leader["value"] is None or value < leader["value"]:
                leader = {**point, "values": candidate}
            if value < best["value"]:
                best = {**point, "values": np.array(candidate, dtype=np.float64)}
        used += len(candidates)
        strategy.tell(candidates, losses)

        run_best.append(
            min(run_best[-1], leader["value"]) if run_best else leader["value"]
        )

        # the history point is the best point so far. A restart starts worse
        # than the best point, and the final loss reads the last history
        # point. One point for each `step` evaluations: a generation of a
        # restart then adds several points, and every replication has the
        # same number of points, whatever its restarts.
        point = best if best["values"] is not None else leader
        seconds = time.time() - generation_time_start
        while len(total_losses) < used // step:
            record(point, seconds)
            seconds = 0.0

        bar.update(
            advance=len(candidates),
            loss=float(point["value"]),
        )

    # a run that ends before the budget keeps its best point to the end
    while len(total_losses) < -(-budget // step):
        record(point, 0.0)

    bar.close()

    if best["values"] is None:
        logger.warning(
            "CMA-ES: every evaluated point failed. The start value is kept."
            " Re-check the initialization, or the generative model."
        )
        final = start
    else:
        logger.info(f"CMA-ES: loss {best['value']:.4f} after {used} evaluations.")
        final = list(best["values"])

    # the results must describe the point that the run returns
    (_, output) = objective(final)

    res_ep = {
        "loss": total_losses,
        "loss_component": component_losses,
        "penalty": penalties,
        "time": time_per_epoch,
        "hyperparameter": res_dict,
    }
    output_res = {
        key: output[key] for key in output if key not in ("loss", "loss_component")
    }

    method.finalize(res_ep, output_res, [], as_values(final))

    return res_ep, output_res
