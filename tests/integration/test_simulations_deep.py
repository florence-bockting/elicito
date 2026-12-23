"""
tests for the prior simulations of a deep prior
"""

import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest

import elicito as el
from elicito.parameters.flow import Flow
from elicito.specs import _name_priors


@pytest.fixture
def parameters_deep():
    """Three parameters of a deep prior"""
    return _name_priors({f"beta{i}": el.prior() for i in range(3)})


@pytest.fixture
def expert():
    return dict(
        ground_truth=dict(
            beta0=dist.Normal(-0.5, 0.8),
            beta1=dist.Normal(0.0, 0.8),
            beta2=dist.Gamma(2.0, 2.0),
        ),  # mean=1., sd =0.71
        num_samples=100_000,
    )


def test_initialize_priors_2(parameters_deep):
    """A deep prior builds a flow over all parameters"""
    init_prior = el.parameters.priors.intialize_priors(
        init_matrix_slice=None,
        method="deep_prior",
        seed=0,
        parameters=parameters_deep,
        network=el.flow(),
    )
    assert isinstance(init_prior, Flow)


def oracle(parameters, expert, seed):
    return el.parameters.priors.sample_from_priors(
        None, True, 10, 5, seed, "deep_prior", parameters, el.flow(), expert
    )


# check: deep_prior, oracle
def test_prior_samples_3(parameters_deep, expert):
    prior_samples = oracle(parameters_deep, expert, 0)

    # shape (1, num_samples, num_params); the same seed repeats the draws
    assert prior_samples.shape == (1, 100_000, 3)
    np.testing.assert_array_equal(prior_samples, oracle(parameters_deep, expert, 0))
    assert not jnp.array_equal(prior_samples, oracle(parameters_deep, expert, 1))

    # the columns follow the parameters and match the ground truth
    np.testing.assert_allclose(
        jnp.mean(prior_samples, (0, 1)), [-0.5, 0.0, 1.0], atol=0.01
    )
    np.testing.assert_allclose(
        jnp.std(prior_samples, (0, 1)), [0.8, 0.8, 0.71], atol=0.01
    )
