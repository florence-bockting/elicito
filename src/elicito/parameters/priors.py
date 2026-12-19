"""
Trainable prior model, and sampling from it
"""

from typing import Any, Callable, Optional, Union

import equinox as eqx
import jax
import jax.numpy as jnp

from elicito.parameters.methods import get_method
from elicito.types import ExpertDict, NFDict, Parameter, Trainer


# initalize generator model
class Priors(eqx.Module):
    """
    Initialize the hyperparameters (i.e., trainable variables)

    Parameters
    ----------
    ground_truth
        True if expert data are simulated from a given ground truth (oracle)

    init_matrix_slice
        Samples drawn from the initialization distribution to initialize
        the hyperparameter of the parametric prior distributions
        Only required for `method = "parametric_prior"` otherwise None.
    trainer
        Specification of training settings

    parameters
        List of model parameters

    network
        Specification of neural network
        Only required for ``deep_prior`` method.
        For ``parametric_prior`` use ``None``.

    expert
        Provide input data from expert or simulate data from oracle with
        either the ``data`` or ``simulator`` method

    seed
        Seed used for learning.
    """

    ground_truth: bool
    trainer: Trainer
    parameters: list[Parameter]
    network: Optional[NFDict]
    expert: ExpertDict
    init_priors: Any

    def __init__(  # noqa: PLR0913
        self,
        ground_truth: bool,
        init_matrix_slice: Optional[dict[str, jax.Array]],
        trainer: Trainer,
        parameters: list[Parameter],
        network: Optional[NFDict],
        expert: ExpertDict,
        seed: int,
    ):
        self.ground_truth = ground_truth
        self.trainer = trainer
        self.parameters = parameters
        self.network = network
        self.expert = expert
        # initialize hyperparameter for learning (if true hyperparameter
        # are given, no initialization is needed)
        if not self.ground_truth:
            self.init_priors = intialize_priors(
                init_matrix_slice,
                self.trainer["method"],
                seed,
                self.parameters,
                self.network,
            )

        else:
            self.init_priors = None

    def __call__(self) -> Any:  # shape=[B,num_samples,num_params]
        """
        Sample from the initialized prior distribution(s).

        Returns
        -------
        prior_samples
            Samples from prior distribution(s).

        """
        prior_samples = sample_from_priors(
            initialized_priors=self.init_priors,
            ground_truth=self.ground_truth,
            num_samples=self.trainer["num_samples"],
            B=self.trainer["B"],
            seed=self.trainer["seed"],
            method=self.trainer["method"],
            parameters=self.parameters,
            network=self.network,
            expert=self.expert,
        )

        return prior_samples


def intialize_priors(
    init_matrix_slice: Optional[dict[str, jax.Array]],
    method: str,
    seed: int,
    parameters: list[Parameter],
    network: Optional[NFDict],
) -> Any:
    """
    Initialize prior distributions.

    Parameters
    ----------
    init_matrix_slice
        Samples drawn from the initialization distribution to initialize
        the hyperparameter of the parametric prior distributions
        Only for method="parametric_prior", otherwise None.

    method
        Parametric_prior or deep_prior method

    seed
        Seed of current workflow run

    parameters
        List of model parameter

    network
        specification of neural network
        Only required for ``deep_prior`` method. For ``parametric_prior``
        use ``None``.

    Returns
    -------
    init_prior :
        returns initialized prior distributions ready for prior sampling.

    """
    return get_method(method).build(parameters, network, init_matrix_slice, seed)


def sample_from_priors(  # noqa: PLR0913
    initialized_priors: Union[None, dict[str, jax.Array], Callable[[Any], Any]],
    ground_truth: bool,
    num_samples: int,
    B: int,
    seed: int,
    method: str,
    parameters: list[Parameter],
    network: Optional[NFDict],
    expert: ExpertDict,
) -> Any:  # shape=[B,num_samples,num_params]
    """
    Sample from initialized prior distributions.

    Parameters
    ----------
    initialized_priors
        Initialized prior distributions ready for prior sampling.

    ground_truth
        True if expert data is simulated from ground truth.

    num_samples
        Number of samples from the prior(s).

    B
        Batch size.

    seed
        Seed used for learning.

    method
        Parametric_prior or deep_prior method

    parameters
        List of model parameters

    network
        Specification of neural network
        Only required for ``deep_prior`` method. For ``parametric_prior``
        use ``None``.

    expert
        Provide input data from expert or simulate data from oracle with
        either the ``data`` or ``simulator`` method

    Returns
    -------
    prior_samples :
        Samples from prior distributions.

    """
    if ground_truth:
        # number of samples for ground truth
        rep_true = expert["num_samples"]
        priors = []

        truth = expert["ground_truth"]
        names = [param["name"] for param in parameters]
        if set(truth) == set(names):
            # keys name the parameters: use the order of the model
            truths = [truth[name] for name in names]
        else:
            # joint priors: the dict order must match the model
            truths = list(truth.values())
        # one key per distribution, see `ParametricPrior.sample`; the fold
        # keeps these draws apart from the draws of the learned prior
        key = jax.random.fold_in(jax.random.key(seed), 1)
        for pr, pr_key in zip(truths, jax.random.split(key, len(truths))):
            prior_sample = pr.sample(pr_key, (1, rep_true))
            # a univariate distribution gets a last axis of length 1
            if prior_sample.ndim < 3:  # noqa: PLR2004
                prior_sample = prior_sample[..., None]
            priors.append(prior_sample)
        return jnp.concatenate(priors, axis=-1)

    return get_method(method).sample(
        initialized_priors, parameters, network, B, num_samples, seed
    )
