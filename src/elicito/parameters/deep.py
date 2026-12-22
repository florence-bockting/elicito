"""
Joint priors learned with a normalizing flow
"""

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from elicito.parameters._base import store_record
from elicito.parameters.flow import Flow
from elicito.types import (
    Initializer,
    NFDict,
    Parameter,
    PriorMethods,
)


class DeepPrior:
    """Joint non-parametric prior via a normalizing flow."""

    name = PriorMethods.deep_prior.value
    # `finalize` never reads the gradients of the flow, so the training does
    # not keep them
    keeps_gradients = False

    def build(
        self,
        parameters: list[Parameter],
        network: NFDict | None,
        init_matrix_slice: dict[str, Any] | None,
        seed: int,
    ) -> Any:
        """Create the trainable prior object."""
        if network is None:
            msg = "A deep prior needs a network."
            raise ValueError(msg)
        # the fold keeps this key apart from the keys of the draws
        key = jax.random.fold_in(jax.random.key(seed), 2)
        return Flow(len(parameters), key, **network)

    def sample(  # noqa: D102, PLR0913
        self,
        initialized_priors: Any,
        parameters: list[Parameter],
        network: NFDict | None,
        B: int,
        num_samples: int,
        seed: int,
    ) -> Any:
        # draws of the standard normal base; the same seed in every epoch
        key = jax.random.fold_in(jax.random.key(seed), 3)
        u = jax.random.normal(key, (B, num_samples, len(parameters)))
        unconstr_priors = initialized_priors(u)
        # apply the parameter constraints, one column at a time
        return jnp.stack(
            [
                param["constraint"](unconstr_priors[..., j])
                for j, param in enumerate(parameters)
            ],
            axis=-1,
        )

    def trainable_variables(self, prior_model: Any) -> Any:
        """Return the float arrays of the flow; the permutations stay fixed."""
        return eqx.filter(prior_model.init_priors, eqx.is_inexact_array)

    def new_history(
        self, prior_model: Any, parameters: list[Parameter]
    ) -> dict[str, Any]:
        """Create the per-epoch record, seeded with the initial values."""
        return {"means": [], "stds": []}

    def epoch_record(
        self, prior_sim: Any, trainable_vars: Any, parameters: list[Parameter]
    ) -> dict[str, Any]:
        """Return this epoch's values as arrays; works inside a compiled step."""
        return {
            "means": jnp.mean(prior_sim, (0, 1)),
            "stds": jnp.mean(jnp.std(prior_sim, 1), 0),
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
        leaves = jax.tree_util.tree_leaves(trainable_vars)
        output_res["num_NN_weights"] = [leaf.shape for leaf in leaves]
        output_res["learned_weights"] = {
            f"weight_{i}": np.array(leaf) for i, leaf in enumerate(leaves)
        }

    def check(
        self,
        parameters: list[Parameter],
        network: NFDict | None,
        initializer: Initializer | None,
    ) -> None:
        """Raise if the sections are not valid for this method."""
        if network is None:
            msg = "A deep prior needs a network."
            raise ValueError(msg)
        # a coupling layer transforms one half of the values given the other;
        # with one value, the flow is affine and the prior stays Gaussian
        if len(parameters) < 2:  # noqa: PLR2004
            msg = (
                "A deep prior needs at least two parameters. For one "
                "parameter, use a parametric prior with el.prior(family, ...)."
            )
            raise ValueError(msg)
        if initializer is not None:
            msg = (
                "A network learns a deep prior, which uses no initializer. "
                "Set initializer=None."
            )
            raise ValueError(msg)
