"""
Adapter for PyMC models

The adapter is experimental: it is not yet validated in simulation studies,
and its API can change.

Give a PyMC model to [`Elicit`][elicito.Elicit] as its `model`. `Elicit`
then calls [`parameters`][elicito.adapter.pymc.parameters] to read the
priors and [`model`][elicito.adapter.pymc.model] to translate the model.
After the fit, call
[`set_hyperparameters`][elicito.adapter.pymc.set_hyperparameters] to write
the learned values into the PyMC model.

The adapter needs Python 3.12 or later and the extra `elicito[pymc]`.
"""

import warnings
from collections import Counter
from typing import Any, Literal

import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
from numpyro.distributions import constraints

from elicito.adapter._pytensor import _op_key, translate
from elicito.exceptions import ExperimentalWarning, MissingOptionalDependencyError
from elicito.fit import Fit
from elicito.specs import hyper, prior
from elicito.types import Parameter

# PyTensor random variable -> NumPyro family, and one entry per input of the
# random variable: the NumPyro argument name, a value the input must equal, or
# (NumPyro argument name, op): the input is that op of the pm.Data node
FAMILIES: dict[str, tuple[Any, tuple[str | float | tuple[str, str], ...]]] = {
    "NormalRV": (dist.Normal, ("loc", "scale")),
    "HalfNormalRV": (dist.HalfNormal, (0.0, "scale")),
    "UniformRV": (dist.Uniform, ("low", "high")),
    "BetaRV": (dist.Beta, ("concentration1", "concentration0")),
    # pm.Gamma(alpha, beta) gives GammaRV the scale 1 / beta
    "GammaRV": (dist.Gamma, ("concentration", ("rate", "Reciprocal"))),
}


def _unwrap(inp: Any, *ops: str) -> Any:
    """
    Remove the axes that PyMC adds to each input of a prior with a shape

    Also remove each op in ops, for example the Reciprocal of a Gamma rate.
    """
    while inp.owner is not None and _op_key(inp.owner.op) in ("DimShuffle", *ops):
        inp = inp.owner.inputs[0]
    return inp


def _size(rv: Any) -> int:
    """Return the number of scalars in a prior; its shape must be fixed"""
    if None in rv.type.shape:
        msg = f"The prior '{rv.name}' needs a fixed shape."
        raise ValueError(msg)
    return int(np.prod(rv.type.shape))


def _is_prior(rv: Any) -> bool:
    """Tell if a free random variable is a prior: a `pm.Data` node is an input"""
    from pytensor.compile.sharedvalue import SharedVariable

    params = rv.owner.op.dist_params(rv.owner)
    return any(isinstance(_unwrap(inp, "Reciprocal"), SharedVariable) for inp in params)


def _specs(rv: Any) -> tuple[Any, dict[str, str]]:
    """
    Check the inputs of a prior

    Return the NumPyro family, and for each NumPyro argument the name of its
    `pm.Data` node.
    """
    from pytensor.compile.sharedvalue import SharedVariable
    from pytensor.graph.basic import Constant

    node = rv.owner
    op_name = type(node.op).__name__
    if op_name not in FAMILIES:
        msg = f"The adapter does not support {op_name}, the prior of '{rv.name}'."
        raise NotImplementedError(msg)

    family, entries = FAMILIES[op_name]
    specs = {}
    for entry, raw in zip(entries, node.op.dist_params(node), strict=True):
        key: str | float
        if isinstance(entry, tuple):
            key, inp = entry[0], _unwrap(raw, entry[1])
        else:
            key, inp = entry, _unwrap(raw)
        is_data = isinstance(inp, SharedVariable) and bool(inp.name)
        if isinstance(key, str) and is_data and inp.type.ndim == 0:
            specs[key] = inp.name
        elif isinstance(key, float) and isinstance(inp, Constant):
            if np.any(inp.data != key):
                msg = f"The prior of '{rv.name}' needs {key}, not {inp.data}."
                raise ValueError(msg)
        else:
            msg = (
                f"An input of the prior of '{rv.name}' must be a scalar "
                "pm.Data node."
            )
            raise TypeError(msg)
    return family, specs


def parameters(model: Any) -> dict[str, Parameter]:
    """
    Read the priors of a PyMC model

    A free random variable with a `pm.Data` input is a prior. Every input
    of a prior must be a named scalar `pm.Data` node, or the fixed value of
    its family. The name of the node becomes the name of the hyperparameter.
    A prior with k elements becomes k parameters, `name[0]` to
    `name[k-1]`, that share the hyperparameters. The generative model
    samples every other free random variable.

    The hyperparameters take the constraints of the NumPyro family. The
    bounds of a Uniform depend on each other, so they have no constraint.

    Parameters
    ----------
    model
        PyMC model

    Returns
    -------
    :
        one `el.prior` spec per parameter, by name, in the order of
        `model.free_RVs`

    Raises
    ------
    MissingOptionalDependencyError
        pymc is not installed

    NotImplementedError
        the adapter does not support the family of a prior

    ValueError
        a constant input of a prior is not the fixed value of the family,
        or the shape of a prior is not fixed

    TypeError
        an input of a prior is not a scalar `pm.Data` node, and it is not
        a constant
    """
    warnings.warn(ExperimentalWarning("The PyMC adapter"), stacklevel=2)
    return _parameters(model)


def _parameters(model: Any) -> dict[str, Parameter]:
    """Read the priors without the warning, for `Elicit`, which warns itself"""
    try:
        import pytensor  # noqa: F401
    except ImportError as exc:
        raise MissingOptionalDependencyError(
            "adapter.pymc", requirement="pymc"
        ) from exc

    priors = [rv for rv in model.free_RVs if _is_prior(rv)]
    checked = [_specs(rv) for rv in priors]
    # a pm.Data node that feeds two priors, or a prior with k > 1 elements,
    # is one shared hyperparameter
    uses: Counter[str] = Counter()
    for rv, (_, specs) in zip(priors, checked, strict=True):
        for hp_name in specs.values():
            uses[hp_name] += _size(rv)

    params = {}
    for rv, (family, specs) in zip(priors, checked, strict=True):
        # Any: the keys are family arguments, not the bounds of el.prior
        hyperparams: dict[str, Any] = {}
        for arg, hp_name in specs.items():
            shared = uses[hp_name] > 1
            if isinstance(family.arg_constraints.get(arg), type(constraints.dependent)):
                hyperparams[arg] = hyper(
                    hp_name, lower=float("-inf"), upper=float("inf"), shared=shared
                )
            else:
                hyperparams[arg] = hyper(hp_name, shared=shared)
        for name in _names(rv):
            params[name] = prior(family, **hyperparams)
    return params


def _names(rv: Any) -> list[str]:
    """Names of the parameters of a prior: one for each of its scalars"""
    if rv.type.ndim == 0:
        return [rv.name]
    return [f"{rv.name}[{i}]" for i in range(_size(rv))]


def model(model: Any) -> type:
    """
    Translate a PyMC model into a generative model for `Elicit`

    The generative model computes one draw. It takes the priors that
    `parameters` reads, by name, and a JAX random key. It samples every
    other free random variable itself.

    Parameters
    ----------
    model
        PyMC model

    Returns
    -------
    :
        generative model class; it returns every observed random variable
        and every `pm.Deterministic` of one draw, by name, as float32

    Raises
    ------
    MissingOptionalDependencyError
        pymc is not installed

    NotImplementedError
        the adapter does not support an op of the model
    """
    warnings.warn(ExperimentalWarning("The PyMC adapter"), stacklevel=2)
    return _model(model)


def _model(model: Any) -> type:
    """Translate the model without the warning, for `Elicit`, which warns itself"""
    try:
        import pytensor  # noqa: F401
    except ImportError as exc:
        raise MissingOptionalDependencyError(
            "adapter.pymc", requirement="pymc"
        ) from exc

    names = [v.name for v in model.observed_RVs + model.deterministics]
    # the coord labels on each axis after (B, S), for select=
    output_dims = {
        name: [
            (dim, model.coords.get(dim))
            for dim in model.named_vars_to_dims.get(name, ())
        ]
        for name in names
    }
    # the caller gives the value of each prior; every other RV draws itself
    priors = [rv for rv in model.free_RVs if _is_prior(rv)]
    run = translate([model[name] for name in names], priors)
    parts = [(_names(rv), rv.type.shape) for rv in priors]

    class PyMCModel:
        """Generative model translated from a PyMC model"""

        dims: dict[str, list[tuple[str, Any]]] = output_dims

        def __call__(self, *, key: Any, **params: Any) -> dict[str, Any]:
            # a prior with k elements arrives as k scalars
            args = [
                jnp.reshape(
                    jnp.stack([jnp.asarray(params[n], jnp.float32) for n in scalars]),
                    shape,
                )
                for scalars, shape in parts
            ]
            # a count, such as a Binomial draw, becomes a float for the targets
            outputs = [jnp.asarray(out, jnp.float32) for out in run(args, key)]
            return dict(zip(names, outputs, strict=True))

    return PyMCModel


def set_hyperparameters(
    model: Any, eliobj: Any, replication: int | Literal["best"] = "best"
) -> None:
    """
    Write the learned hyperparameters into the PyMC model

    Each learned value replaces the value of the `pm.Data` node with the
    same name. The PyMC model then fits with the elicited priors.

    Parameters
    ----------
    model
        PyMC model that `parameters` read

    eliobj
        the [`Fit`][elicito.fit.Fit] that ``Elicit.fit()`` returns, or the
        fitted Elicit object

    replication
        index of the replication. The default ``"best"`` is the replication
        with the lowest loss.

    Raises
    ------
    AttributeError
        the Elicit object has not been fitted yet

    MissingOptionalDependencyError
        pymc is not installed
    """
    try:
        import pymc as pm
    except ImportError as exc:
        raise MissingOptionalDependencyError(
            "adapter.pymc", requirement="pymc"
        ) from exc

    if replication == "best" and not isinstance(eliobj, Fit):
        # Elicit.hyperparameters() takes an index only, and an unfitted
        # eliobj has no best replication: let it raise its own error
        replication = Fit(eliobj).best() if hasattr(eliobj, "results") else 0
    pm.set_data(eliobj.hyperparameters(replication), model=model)
