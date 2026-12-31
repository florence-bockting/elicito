"""
Turn the flat settings of Elicit into the internal settings
"""

import sys
import warnings
from collections.abc import Callable
from numbers import Integral
from typing import Any

import optax

from elicito.exceptions import ExperimentalWarning
from elicito.optimizers.cmaes import CMAES
from elicito.specs import _name_priors
from elicito.types import Parameter, Target, Trainer

AUTO = "auto"
ADAM = "adam"
ADAM_LEARNING_RATE = 0.1
COMPLETE = "complete"


def model(
    model: Any, parameters: dict[str, Parameter] | None
) -> tuple[Callable[..., Any], list[Parameter]]:
    """
    Translate a PyMC model, and read its priors if parameters is None

    The dict of priors becomes the list of named parameters that the
    internals use, in the order of the dict.
    """
    # a user with a PyMC model has imported pymc
    pm = sys.modules.get("pymc")
    if pm is not None and isinstance(model, pm.Model):
        from elicito.adapter import pymc as adapter_pymc

        # the caller is Elicit(), so level 3 is the line of the user
        warnings.warn(ExperimentalWarning("The PyMC adapter"), stacklevel=3)
        if parameters is None:
            return adapter_pymc._model(model)(), _name_priors(
                adapter_pymc._parameters(model)
            )
        return adapter_pymc._model(model)(), _name_priors(parameters)
    if parameters is None:
        msg = (
            "A callable model needs parameters, a dict such as "
            "{'beta0': el.prior(dist.Normal, loc='mu0', scale='sigma0')}."
        )
        raise ValueError(msg)
    return model, _name_priors(parameters)


def select(target: Target, model: Any) -> Any:
    """Turn select= into an index of the target quantity"""
    sel, name, output = target.get("select"), target["name"], target["output"]
    # a tuple comes from an earlier __init__, such as in update() or load()
    if sel is None or isinstance(sel, tuple):
        return sel
    if isinstance(sel, Integral):
        return (Ellipsis, int(sel))
    dims = getattr(model, "dims", {})
    if not isinstance(output, str) or output not in dims:
        msg = f"Target '{name}': a dict select= needs a PyMC output with dims."
        raise ValueError(msg)
    unknown = sorted(set(sel) - {dim for dim, _ in dims[output]})
    if unknown:
        msg = f"Target '{name}': the output '{output}' has no dims {unknown}."
        raise ValueError(msg)
    index: list[Any] = [slice(None), slice(None)]
    for dim, coords in dims[output]:
        if dim not in sel:
            index.append(slice(None))
            continue
        labels = [] if coords is None else list(coords)
        if sel[dim] not in labels:
            msg = (
                f"Target '{name}': {sel[dim]!r} is not a label of '{dim}': "
                f"{labels}."
            )
            raise ValueError(msg)
        index.append(labels.index(sel[dim]))
    return tuple(index)


def targets(targets: list[Target], model: Any) -> list[Target]:
    """Copy the targets with select= as an index"""
    return [Target(**{**t, "select": select(t, model)}) for t in targets]


def method(network: Any) -> str:
    """Infer the method: a network means a deep prior"""
    return "parametric_prior" if network is None else "deep_prior"


def seeds(seeds: Any) -> tuple[int, ...]:
    """Check the seeds: a non-empty sequence of integers"""
    if (
        isinstance(seeds, Integral)
        or len(seeds) == 0
        or not all(isinstance(s, Integral) for s in seeds)
    ):
        msg = (
            "seeds must be a non-empty tuple of integers, for example "
            f"seeds=(0, 1). Got {seeds=}."
        )
        raise ValueError(msg)
    return tuple(int(s) for s in seeds)


def optimizer(
    optimizer: Any, cmaes: dict[str, Any] | None, network: Any
) -> dict[str, Any]:
    """Build the optimizer dictionary: the class and its settings"""
    if isinstance(optimizer, str) and optimizer == AUTO:
        optimizer = ADAM if network is not None else CMAES
    if cmaes is not None and optimizer != CMAES:
        warnings.warn(
            f"cmaes={cmaes} is ignored, because the optimizer is not '{CMAES}'.",
            UserWarning,
            stacklevel=4,
        )
    if isinstance(optimizer, optax.GradientTransformation):
        return dict(optimizer=optimizer)
    if optimizer == CMAES:
        return dict(optimizer=CMAES, **(cmaes or {}))
    if optimizer == ADAM:
        return dict(optimizer=optax.adam(ADAM_LEARNING_RATE))
    msg = (
        f"optimizer must be '{AUTO}', '{CMAES}', '{ADAM}' or an optax "
        f"optimizer, such as optax.adam(0.01). Got {optimizer=}."
    )
    raise ValueError(msg)


def pool(pool: Any, network: Any, parameters: list[Parameter] | None) -> Any:
    """Check the pooling of a panel of experts"""
    if pool is None:
        return None
    if network is not None:
        msg = "pool= needs a parametric prior. Remove network= or pool=."
        raise ValueError(msg)
    if isinstance(pool, str):
        if pool == COMPLETE:
            return pool
        msg = f"pool must be None, '{COMPLETE}' or el.partial(...). Got {pool=}."
        raise ValueError(msg)
    names = {
        hyp["name"] for par in parameters or [] for hyp in par["hyperparams"].values()
    }
    unknown = [name for name in pool["over"] if name not in names]
    if not pool["over"] or unknown:
        msg = (
            "el.partial(over=...) must name hyperparameters of the prior. "
            f"Unknown: {unknown}. Known: {sorted(names)}."
        )
        raise ValueError(msg)
    tau = pool["tau"]
    if isinstance(tau, dict) and set(tau) != set(pool["over"]):
        msg = f"tau must have one value for each name in over. Got {tau=}."
        raise ValueError(msg)
    values = tau.values() if isinstance(tau, dict) else [tau]
    if tau is not None and not all(v > 0 for v in values):
        msg = f"tau must be positive. Got {tau=}."
        raise ValueError(msg)
    return pool


def trainer(  # noqa: PLR0913
    network: Any,
    seeds: tuple[int, ...],
    epochs: int,
    B: int,
    num_samples: int,
    kappa: float,
    verbose: bool,
) -> Trainer:
    """Check the training settings and build the trainer dictionary"""
    if epochs <= 0:
        msg = f"The number of epochs has to be greater 0. Got {epochs=}."
        raise ValueError(msg)
    if kappa < 0:
        msg = f"The weight kappa cannot be negative. Got {kappa=}."
        raise ValueError(msg)
    return dict(
        method=method(network),
        seed=seeds[0],
        B=int(B),
        num_samples=int(num_samples),
        epochs=int(epochs),
        progress=int(verbose),
        kappa=float(kappa),
    )
