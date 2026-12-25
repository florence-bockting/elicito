"""
Helper functions for the setup of the Elicit object
"""

import logging
import math
from typing import Any, Callable, Optional

import jax
import jax.numpy as jnp

# the names with noqa are re-exported, so that el.utils.<name> stays valid
from elicito.models import (
    all_finite,  # noqa: F401
    nonfinite_fraction,  # noqa: F401
    simulate_and_elicit,
)
from elicito.parameters.priors import Priors
from elicito.types import (
    ExpertDict,
    NFDict,
    Parameter,
    Target,
    Trainer,
)

logger = logging.getLogger(__name__)

# Seed of the current run. Elicit sets it before a run, and
# gumbel_softmax_trick reads it.
SEED = 0


def get_expert_data(  # noqa: PLR0913
    trainer: Trainer,
    model: Callable[..., Any],
    targets: list[Target],
    expert: ExpertDict,
    parameters: list[Parameter],
    network: Optional[NFDict],
    seed: int,
) -> tuple[Any, ...]:
    """
    Load the training data

    data can be expert data or data simulations using a pre-defined ground truth.

    Parameters
    ----------
    trainer
        Specification of training settings and meta-information for
        workflow

    model
        Specification of generative model

    targets
        List of target quantities

    expert
        Provide input data from expert or simulate data from oracle with
        either the ``data`` or ``simulator`` method

    parameters
        List of model parameters specified with :func:`elicit.elicit.parameter`.

    network
        Specification of neural network
        Only required for ``deep_prior`` method. For ``parametric_prior``
        use ``None``.

    seed
        Internal seed for reproducible results

    Returns
    -------
    expert_data :
        dictionary containing the training data. Must have same form as the
        model-simulated elicited statistics, keyed by target name.

    expert_prior :
        samples from ground truth. Exists only if expert data are simulated
        from an oracle. Otherwise this output is ``None``

    """
    try:
        expert["data"]
    except KeyError:
        oracle = True
    else:
        oracle = False

    if oracle:
        # sample from true priors
        prior_model = Priors(
            ground_truth=True,
            init_matrix_slice=None,
            trainer=trainer,
            parameters=parameters,
            network=network,
            expert=expert,
            seed=seed,
        )
        # compute elicited statistics and target quantities
        expert_data, expert_prior, *_ = simulate_and_elicit(
            prior_model=prior_model, model=model, targets=targets, seed=seed
        )
        return tuple((expert_data, expert_prior))
    else:
        # load expert data from file
        expert_data = expert["data"]
        return tuple((expert_data, None))


def add_derived(samples: Any, **derived: Callable[[Any], Any]) -> None:
    """
    Add derived parameters to the prior samples

    A derived parameter is a function of the model parameters, computed in the
    generative model and not sampled. It is therefore not in the prior group
    of the samples. This function computes it from the prior samples and
    stores it there. The plotting functions can then select it by name.

    Parameters
    ----------
    samples
        result of :func:`elicito.elicit.Elicit.sample`. The prior group is changed
        in place.

    **derived
        one function per derived parameter, named by the argument. Each
        function gets the prior samples as an ``xarray.Dataset`` and returns
        the derived samples.

    Examples
    --------
    >>> samples = eliobj.sample()  # doctest: +SKIP
    >>> el.utils.add_derived(  # doctest: +SKIP
    ...     samples,
    ...     h1=lambda prior: prior["hts"] + prior["dh"],
    ... )
    >>> el.plots.prior_marginals(  # doctest: +SKIP
    ...     eliobj, params=["h1", "hts"], samples=samples
    ... )

    Raises
    ------
    KeyError
        Can't find 'prior' in the samples.

    ValueError
        A name in ``derived`` is already a model parameter.

    """
    try:
        prior = samples["prior"]
    except KeyError:
        raise KeyError(  # noqa: TRY003
            "No 'prior' group found. Pass the result of 'eliobj.sample()'."
        )

    model_params = prior.attrs["model_parameters"]
    # `to_dataset` copies the samples out of the DataTree node, so the new
    # variables are written back with the setter below
    prior_samples = prior.to_dataset()

    for name, function in derived.items():
        if name in model_params:
            raise ValueError(
                f"'{name}' is a model parameter. A derived parameter needs"
                + " a name of its own."
            )
        if name in prior_samples.data_vars:
            logger.info(f"Replacing the derived parameter '{name}'.")
        prior_samples[name] = function(prior_samples)

    samples["prior"].dataset = prior_samples


def gumbel_softmax_trick(
    likelihood: Any, upper_thres: int, *, key: Any, temp: float = 1.6
) -> Any:
    """
    Sample smooth counts with the Gumbel-softmax trick

    The trick replaces a sample of a discrete likelihood by a continuous
    approximation. A gradient can pass through it, so a gradient optimizer
    can learn the prior.

    The likelihood is a distribution of counts. It can have an upper bound,
    such as the Binomial, or none, such as the Poisson. The approximation uses
    the counts from 0 to ``upper_thres`` only, so it truncates a likelihood
    without an upper bound.

    References
    ----------
    - Maddison, C. J., Mnih, A. & Teh, Y. W. The concrete distribution:
      A continuous relaxation of discrete random variables in International
      Conference on Learning Representations (2017).
      https://doi.org/10.48550/arXiv.1611.00712
    - Jang, E., Gu, S. & Poole, B. Categorical reparameterization with
      gumbel-softmax in International Conference on Learning Representations
      (2017). https://openreview.net/forum?id=rkE3y85ee.
    - Joo, W., Kim, D., Shin, S. & Moon, I.-C. Generalized gumbel-softmax
      gradient estimator for generic discrete random variables. Preprint
      at https://doi.org/10.48550/arXiv.2003.01847 (2020).

    Parameters
    ----------
    likelihood
        Discrete likelihood of the generative model, a NumPyro distribution.
        It can have any batch shape, also none for one draw.

    upper_thres
        Largest count that the approximation uses. No sample exceeds it. For
        a Binomial, this is the number of trials. For a likelihood without an
        upper bound, such as the Poisson, choose a count that the outcome
        rarely exceeds.

    key
        JAX PRNG key for the Gumbel noise.

    temp
        Temperature of the softmax function. Near zero, the samples are close
        to the counts, but the gradients are noisy. A high temperature gives
        smoother samples, which usually spread less than the counts and lie
        closer to the middle of the range.

    Returns
    -------
    ypred :
        Smooth samples, with the batch shape of ``likelihood``.

    """
    counts = jnp.arange(upper_thres + 1, dtype=jnp.float32)
    # log-probability of each count, on a new last axis
    shape = (-1,) + (1,) * len(likelihood.batch_shape)
    log_prob = jnp.moveaxis(likelihood.log_prob(counts.reshape(shape)), 0, -1)
    # a floor keeps the logarithm finite for counts far in the tail
    log_prob = jnp.maximum(log_prob, jnp.log(1.8e-30))
    gumbel = jax.random.gumbel(key, log_prob.shape)
    weights = jax.nn.softmax((log_prob + gumbel) / temp, axis=-1)
    return jnp.sum(weights * counts, axis=-1)


def compute_num_weights(num_NN_weights: list[Any]) -> int:
    """
    Compute the number of weights of a network.

    Parameters
    ----------
    num_NN_weights :
        Shapes of the weight arrays of the network.

    Returns
    -------
    :
        number of weights of the model (incl. biases)
    """
    return sum(
        math.prod(d if d is not None else 1 for d in shape) for shape in num_NN_weights
    )
