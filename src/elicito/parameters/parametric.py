"""
Independent parametric priors
"""

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from elicito.parameters._base import _constraints, store_record
from elicito.types import (
    Initializer,
    NFDict,
    Parameter,
    PriorMethods,
    VariableType,
)


class ParametricPrior:
    """Independent parametric priors."""

    name = PriorMethods.parametric_prior.value
    # the history keeps the gradient of each hyperparameter
    keeps_gradients = True

    def __init__(self) -> None:
        # cache filled by `new_history`; the map is constant during training
        self._constraints: dict[str, Any] | None = None

    def build(
        self,
        parameters: list[Parameter],
        network: NFDict | None,
        init_matrix_slice: dict[str, Any] | None,
        seed: int,
    ) -> Any:
        """Create the trainable prior object."""
        # one unconstrained value per hyperparameter name; a shared
        # hyperparameter appears in several priors, but only once here
        init_priors: dict[str, jax.Array] = {}
        for param in parameters:
            for hyp in (param["hyperparams"] or {}).values():
                if hyp["name"] not in init_priors:
                    value = init_matrix_slice[hyp["name"]]  # type: ignore [index]
                    init_priors[hyp["name"]] = jnp.asarray(value, dtype=jnp.float32)
        return init_priors

    def sample(  # noqa: D102, PLR0913
        self,
        initialized_priors: Any,
        parameters: list[Parameter],
        network: NFDict | None,
        B: int,
        num_samples: int,
        seed: int,
    ) -> Any:
        # One key per parameter. One key for every parameter would correlate
        # the draws, so the key is split.
        key = jax.random.fold_in(jax.random.key(seed), 0)
        keys = jax.random.split(key, len(parameters))
        priors = []
        for param, param_key in zip(parameters, keys):
            args = {
                arg: hyp["constraint"](initialized_priors[hyp["name"]])
                for arg, hyp in (param["hyperparams"] or {}).items()
            }
            # a number in el.prior is a fixed value
            args.update(param.get("fixed") or {})
            draws = param["family"](**args).sample(param_key, (B, num_samples))
            # a univariate parameter gets a last axis of length 1
            priors.append(draws[..., None] if draws.ndim == 2 else draws)  # noqa: PLR2004
        # shape (B, S, num_parameters)
        return jnp.concatenate(priors, axis=-1)

    def trainable_variables(self, prior_model: Any) -> Any:
        """Return the values the optimizer updates, by hyperparameter name."""
        return prior_model.init_priors

    def new_history(
        self, prior_model: Any, parameters: list[Parameter]
    ) -> dict[str, Any]:
        """Create the per-epoch record, seeded with the initial values."""
        constraints = _constraints(parameters)
        self._constraints = constraints
        history: dict[str, Any] = {name: [] for name in prior_model.init_priors}
        store_record(
            history,
            {
                name: constraints[name](value)
                for name, value in prior_model.init_priors.items()
            },
        )
        return history

    def epoch_record(
        self, prior_sim: Any, trainable_vars: Any, parameters: list[Parameter]
    ) -> dict[str, Any]:
        """Return this epoch's values as arrays; works inside a compiled step."""
        constraints = self._constraints
        if constraints is None:
            constraints = _constraints(parameters)
        return {
            name: constraints[name](value) for name, value in trainable_vars.items()
        }

    def record_epoch(
        self,
        history: dict[str, Any],
        prior_sim: Any,
        trainable_vars: Any,
        parameters: list[Parameter],
    ) -> None:
        """Append this epoch's values to the record."""
        store_record(history, self.epoch_record(prior_sim, trainable_vars, parameters))

    def finalize(
        self,
        res_ep: dict[str, Any],
        output_res: dict[str, Any],
        gradients_ep: Any,
        trainable_vars: Any,
    ) -> None:
        """Add the method-specific entries to the results."""
        # one list per epoch, in the order of the hyperparameter history. The
        # compiled training sorts the trainable values, so their order differs.
        names = list(res_ep["hyperparameter"])
        res_ep["hyperparameter_gradient"] = [
            [np.asarray(gradients[name]) for name in names]
            for gradients in gradients_ep
        ]
        # keyed by hyperparameter name, so a rebuild cannot mix up the order
        output_res["learned_weights"] = {
            name: np.array(value) for name, value in trainable_vars.items()
        }

    def check(
        self,
        parameters: list[Parameter],
        network: NFDict | None,
        initializer: Initializer | None,
    ) -> None:
        """Raise if the sections are not valid for this method."""
        if initializer is None:
            msg = (
                "A gradient optimizer needs an initializer for parametric "
                "priors. Give an initializer, or use optimizer='auto'."
            )
            raise ValueError(msg)

        # check that hyperparameter names are not redundant
        hyp_names = []
        hyp_shared = []
        for i in range(len(parameters)):
            if parameters[i]["hyperparams"] is None:
                msg = (
                    f"The prior of '{parameters[i]['name']}' needs a family, "
                    "such as el.prior(dist.Normal, loc='mu0', scale='sigma0'). "
                    "Without a network, every prior is parametric."
                )
                raise ValueError(msg)

            hyp_names.append(
                [
                    parameters[i]["hyperparams"][key]["name"]
                    for key in parameters[i]["hyperparams"].keys()
                ]
            )
            hyp_shared.append(
                [
                    parameters[i]["hyperparams"][key]["shared"]
                    for key in parameters[i]["hyperparams"].keys()
                ]
            )
        _check_scalar(parameters)

        # flatten nested list
        hyp_names_flat = sum(hyp_names, [])  # noqa: RUF017
        hyp_shared_flat = sum(hyp_shared, [])  # noqa: RUF017

        hyperparams = initializer["hyperparams"]
        # exact values win over a method string, as resolve_init_method does
        if hyperparams is not None:
            _check_exact_values(hyperparams, hyp_names_flat)

        seen = []
        duplicate = []
        share = []
        for n, s in zip(hyp_names_flat, hyp_shared_flat):
            if n not in seen:
                seen.append(n)
            elif s:
                share.append(n)
            else:
                duplicate.append(n)

        if len(duplicate) != 0:
            msg = (
                "The following hyperparameter have the same "
                f"name but are not shared: {duplicate}. \n"
                "Have you forgot to set shared=True?"
            )
            raise ValueError(msg)

        _check_one_constraint(parameters)


def _check_exact_values(hyperparams: dict[str, Any], names: list[str]) -> None:
    """Raise unless there is one number for each hyperparameter"""
    for k in hyperparams:
        if k not in names:
            msg = (
                f"Hyperparameter name '{k}' doesn't "
                "match any name specified in the parameters "
                "section. Have you misspelled the name?"
            )
            raise ValueError(msg)
    missing = sorted(set(names) - set(hyperparams))
    if missing:
        msg = (
            f"There is no initial value for the hyperparameters {missing}. "
            "Exact values need one value for each hyperparameter."
        )
        raise ValueError(msg)
    arrays = sorted(k for k, v in hyperparams.items() if np.ndim(v) != 0)
    if arrays:
        msg = (
            f"The initial values of the hyperparameters {arrays} are "
            "arrays. An exact value is one number."
        )
        raise ValueError(msg)


def _is_matrix(constraint: Any) -> bool:
    """Tell whether a NumPyro constraint is one on a matrix"""
    try:
        event_dim = getattr(constraint, "event_dim", 0)
    except NotImplementedError:
        # NumPyro does not know it for the value of a Delta
        return False
    return isinstance(event_dim, int) and event_dim > 1


def _check_scalar(parameters: list[Parameter]) -> None:
    """Raise if a hyperparameter is a vector or a matrix"""
    unsupported: list[str] = []
    for param in parameters:
        support = getattr(param["family"], "arg_constraints", {})
        for arg, hyp in param["hyperparams"].items():
            # a scalar can stand for a vector, such as one `loc` for each
            # dimension, but not for a matrix
            is_matrix = _is_matrix(support.get(arg))
            if hyp["vtype"].vtype != VariableType.real or is_matrix:
                unsupported.append(hyp["name"])
    if unsupported:
        msg = (
            f"The hyperparameters {unsupported} are vectors or matrices. "
            "elicito learns scalar hyperparameters only. Give the argument of "
            "the family a fixed value instead."
        )
        raise ValueError(msg)


def _check_one_constraint(parameters: list[Parameter]) -> None:
    """Raise if a shared hyperparameter has two constraints"""
    # one learned value has one transform, whichever prior reads it. The name
    # of a transform omits its bounds, so compare the NumPyro transforms.
    first: dict[str, Any] = {}
    conflict: list[str] = []
    for param in parameters:
        for hyp in param["hyperparams"].values():
            name = hyp["name"]
            first.setdefault(name, hyp["constraint"])
            if first[name] != hyp["constraint"] and name not in conflict:
                conflict.append(name)
    if conflict:
        msg = (
            f"The shared hyperparameters {conflict} have different "
            "constraints in different priors. Give each one the same "
            "bounds everywhere, with el.hyper(name, lower=..., upper=...)."
        )
        raise ValueError(msg)
