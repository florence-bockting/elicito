"""
Training of the prior with a gradient-based optimizer
"""

import logging
import time
from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from elicito._progress import ProgressTable
from elicito.losses import spread_penalty, total_loss
from elicito.models import simulate_and_elicit
from elicito.parameters._base import hyperparameter_values, store_record
from elicito.parameters.methods import get_method
from elicito.parameters.priors import Priors
from elicito.types import Parameter, Target, Trainer

logger = logging.getLogger(__name__)

MAX_SKIPPED_STEPS = 5
"""Number of non-finite steps in a row after which training stops."""

CHUNK_EPOCHS = 25
"""Number of epochs in one compiled call. The progress bar moves once per chunk."""


def _with_scale(optimizer: Any) -> Any:
    """
    Chain a scale after the optimizer of the user

    A skipped step halves the scale, which halves every later update. This
    works for any optax optimizer, also with a learning-rate schedule.

    Parameters
    ----------
    optimizer
        Optax optimizer of the user.

    Returns
    -------
    chained :
        The optimizer, followed by a scale that starts at 1.
    """
    return optax.chain(optimizer, optax.inject_hyperparams(optax.scale)(step_size=1.0))


def _halve_learning_rate(opt_state: Any) -> Any:
    """
    Halve the scale of the chained optimizer

    Used after a non-finite step. A smaller step often keeps the next update
    inside the finite region.

    Parameters
    ----------
    opt_state
        State of the optimizer from `_with_scale`.

    Returns
    -------
    state :
        The same state, with the scale halved.
    """
    inner, scale = opt_state
    hyperparams = dict(scale.hyperparams)
    hyperparams["step_size"] = hyperparams["step_size"] * 0.5
    return inner, scale._replace(hyperparams=hyperparams)


def _apply_or_skip(
    step_ok: Any, new_values: Any, values: Any, new_state: Any, state: Any
) -> tuple[Any, Any]:
    """
    Keep an update only if its step was finite

    The selection runs inside the compiled step, so the training needs no
    value from the host to decide. A failed step keeps the values and the
    state, and halves the scale with `_halve_learning_rate`.

    Parameters
    ----------
    step_ok
        ``True`` if the loss and every gradient of the step are finite.

    new_values
        Trainable values after the update.

    values
        Trainable values before the update.

    new_state
        State of the optimizer after the update.

    state
        State of the optimizer before the update.

    Returns
    -------
    values, state :
        The values and the state after the update, or, for a failed step,
        the values and the state before it, with the scale halved.
    """

    def select(new: Any, old: Any) -> Any:
        return jax.tree_util.tree_map(lambda a, b: jnp.where(step_ok, a, b), new, old)

    return select(new_values, values), select(new_state, _halve_learning_rate(state))


def sgd_training(  # noqa: PLR0913, PLR0915
    expert_elicited_statistics: dict[str, Any],
    prior_model_init: Priors,
    trainer: Trainer,
    optimizer: dict[str, Any],
    model: Callable[..., Any],
    targets: list[Target],
    parameters: list[Parameter],
    seed: int,
    progress: int,
) -> tuple[dict[Any, Any], dict[Any, Any]]:
    """
    Run the optimization algorithms for E epochs.

    Parameters
    ----------
    expert_elicited_statistics
        expert data or simulated data representing a prespecified ground truth.

    prior_model_init
        Initialisation and sampling from prior distributions.

    trainer
        Settings for optimization phase

    optimizer
        Settings for SGD-optimizer

    model
        Generative model

    targets
        List of target quantities

    parameters
        List of model parameters

    seed
        Internally used seed for reproducible results

    progress
        Whether progress of training is printed

    Returns
    -------
    res_ep :
        results saved for each epoch (history)

    output_res :
        results saved for the last epoch (results)

    Notes
    -----
    The training stops after `MAX_SKIPPED_STEPS` steps in a row with a
    non-finite loss or gradient. It does not raise an error.

    """
    prior_model = prior_model_init
    kappa = trainer.get("kappa", 0.0)
    hyper_penalty = trainer.get("penalty")
    method = get_method(trainer["method"])
    res_dict = method.new_history(prior_model, parameters)

    sgd_optimizer = _with_scale(optimizer["optimizer"])
    # the float arrays train; the rest (a flow's permutations) stays fixed
    params, static = eqx.partition(prior_model.init_priors, eqx.is_inexact_array)
    opt_state = sgd_optimizer.init(params)

    def with_values(values: Any) -> Any:
        """Return the prior model with these trainable values"""
        return eqx.tree_at(
            lambda p: p.init_priors, prior_model, eqx.combine(values, static)
        )

    def loss_fn(values: Any) -> tuple[Any, tuple[Any, ...]]:
        # every epoch uses the same seed, so only the values change the loss
        (train_elicits, prior_sim, model_sim, target_quants) = simulate_and_elicit(
            prior_model=with_values(values), model=model, targets=targets, seed=seed
        )
        (loss, indiv_losses, loss_components_expert, loss_components_training) = (
            total_loss(
                elicit_training=train_elicits,
                elicit_expert=expert_elicited_statistics,
                targets=targets,
            )
        )
        # keep a non-identified prior away from a point mass
        penalty = spread_penalty(prior_sim)
        loss = jnp.squeeze(loss) + kappa * penalty
        # a term of the user, for example the hierarchy of a prior
        if hyper_penalty is not None:
            loss = loss + hyper_penalty(hyperparameter_values(values, parameters))
        aux = (
            penalty,
            indiv_losses,
            train_elicits,
            prior_sim,
            model_sim,
            target_quants,
            loss_components_expert,
            loss_components_training,
        )
        return loss, aux

    def epoch(carry: tuple[Any, ...], _: Any) -> tuple[tuple[Any, ...], Any]:
        values, state, n_skipped, stopped = carry
        (loss, aux), gradients = jax.value_and_grad(loss_fn, has_aux=True)(values)
        step_ok = jnp.isfinite(loss)
        for gradient in jax.tree_util.tree_leaves(gradients):
            step_ok = step_ok & jnp.all(jnp.isfinite(gradient))
        updates, new_state = sgd_optimizer.update(gradients, state, values)
        new_values, new_state = _apply_or_skip(
            step_ok, optax.apply_updates(values, updates), values, new_state, state
        )
        # a stopped run changes nothing more; its later epochs are cut from
        # the history
        new_values, new_state = jax.tree_util.tree_map(
            lambda old, new: jnp.where(stopped, old, new),
            (values, state),
            (new_values, new_state),
        )
        # failed steps in a row; a finite step resets the count
        n_skipped = jnp.where(step_ok, 0, n_skipped + 1)
        stopped = stopped | (n_skipped >= MAX_SKIPPED_STEPS)
        (penalty, indiv_losses, _, prior_sim, *_) = aux
        out = {
            "loss": loss,
            "penalty": penalty,
            "loss_component": indiv_losses,
            "step_ok": step_ok,
            "stopped": stopped,
            "record": method.epoch_record(
                prior_sim,
                method.trainable_variables(with_values(new_values)),
                parameters,
            ),
        }
        if method.keeps_gradients:
            out["gradients"] = gradients
        return (new_values, new_state, n_skipped, stopped), out

    # Several epochs run in one compiled call. A call allocates its temporary
    # buffers once, so the epochs of a chunk reuse them, and the host reads
    # the results once per chunk. The carry is donated: the next chunk
    # writes into its buffers.
    @eqx.filter_jit(donate="all")
    def train_chunk(carry: tuple[Any, ...], length: int) -> Any:
        return jax.lax.scan(epoch, carry, None, length=length)

    total_losses: list[Any] = []
    penalties: list[Any] = []
    component_losses: list[Any] = []
    gradients_ep: list[Any] = []
    time_per_epoch: list[float] = []

    bar = ProgressTable(
        "Training",
        total=trainer["epochs"],
        disable=progress == 0,
        loss=float("nan"),
        skipped=0,
    )

    # A single non-finite step must not end the run. The update is skipped and
    # the learning rate is halved, which often lets the run recover. Training
    # stops only after MAX_SKIPPED_STEPS steps in a row have failed. The step
    # decides and counts this itself. The copy keeps the arrays of
    # `prior_model` out of the donated carry.
    carry = jax.tree_util.tree_map(
        jnp.copy,
        (params, opt_state, jnp.zeros((), jnp.int32), jnp.zeros((), jnp.bool_)),
    )
    n_skipped_total = 0
    stopped = False

    while len(total_losses) < trainer["epochs"] and not stopped:
        chunk_time_start = time.time()
        length = min(CHUNK_EPOCHS, trainer["epochs"] - len(total_losses))
        carry, out = train_chunk(carry, length)
        out = jax.device_get(out)
        seconds = (time.time() - chunk_time_start) / length

        # the run cannot recover; keep the epochs up to the one that stopped it
        stops = np.flatnonzero(out["stopped"])
        stopped = stops.size > 0
        kept = int(stops[0]) + 1 if stopped else length

        for i in range(kept):
            total_losses.append(out["loss"][i])
            penalties.append(out["penalty"][i])
            component_losses.append([c[i] for c in out["loss_component"]])
            time_per_epoch.append(seconds)
            store_record(res_dict, {k: v[i] for k, v in out["record"].items()})
            if method.keeps_gradients:
                gradients_ep.append({k: g[i] for k, g in out["gradients"].items()})
        n_skipped_total += int(np.sum(~out["step_ok"][:kept]))

        bar.update(advance=kept, loss=float(total_losses[-1]), skipped=n_skipped_total)

    if stopped:
        msg = (
            f"Loss is not finite for {MAX_SKIPPED_STEPS} steps in a row."
            " Training stops."
        )
        # a warm-up run inside the initialization sets progress=0. It must
        # not print for each candidate.
        if progress == 1:
            print(msg)
        else:
            logger.info(msg)

    bar.close()

    if n_skipped_total > 0:
        logger.info(
            f"{n_skipped_total} of {len(total_losses)} steps were skipped"
            " because the loss or a gradient was not finite. The learning rate"
            " was halved for each of them."
        )

    res_ep = {
        "loss": total_losses,
        "penalty": penalties,
        "loss_component": component_losses,
        "time": time_per_epoch,
        "hyperparameter": res_dict,
    }

    # the results describe the values that the training returns
    params = carry[0]
    (
        _,
        (
            _,
            _,
            train_elicits,
            prior_sim,
            model_sim,
            target_quants,
            loss_components_expert,
            loss_components_training,
        ),
    ) = eqx.filter_jit(loss_fn)(params)
    output_res = {
        "target_quantities": target_quants,
        "elicited_statistics": train_elicits,
        "prior_samples": prior_sim,
        "model_samples": model_sim,
        "loss_tensor_expert": loss_components_expert,
        "loss_tensor_model": loss_components_training,
    }

    method.finalize(
        res_ep,
        output_res,
        gradients_ep,
        method.trainable_variables(with_values(params)),
    )

    return res_ep, output_res
