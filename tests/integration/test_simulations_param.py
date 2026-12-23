"""
tests for model and prior simulations
"""

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest

import elicito as el
from elicito.parameters.flow import Flow
from elicito.specs import _name_priors


# %% test intialize_priors
@pytest.fixture
def init_matrix_slice():
    """Initial values on the unconstrained scale, as the prior stores them"""
    return dict(mu0=1.0, sigma0=0.5, mu1=1.0, mu2=2.0, sigma2=1.3)


@pytest.fixture
def parameters():
    """Three priors; sigma0 is shared by beta0 and beta1"""
    shared = el.hyper("sigma0", shared=True)
    return _name_priors(
        {
            "beta0": el.prior(dist.Normal, loc="mu0", scale=shared),
            "beta1": el.prior(dist.Normal, loc="mu1", scale=shared),
            "beta2": el.prior(dist.Gamma, concentration="mu2", rate="sigma2"),
        }
    )


def test_initialize_priors_1(init_matrix_slice, parameters):
    """A shared hyperparameter is one entry; the raw values are the initial ones"""
    init_prior = el.parameters.priors.intialize_priors(
        init_matrix_slice=init_matrix_slice,
        method="parametric_prior",
        seed=0,
        parameters=parameters,
        network=None,
    )
    init_prior_copy = el.parameters.priors.intialize_priors(
        init_matrix_slice=init_matrix_slice,
        method="parametric_prior",
        seed=0,
        parameters=parameters,
        network=None,
    )

    assert list(init_prior) == ["mu0", "sigma0", "mu1", "mu2", "sigma2"]
    for key, value in init_matrix_slice.items():
        assert float(init_prior[key]) == pytest.approx(value)
        np.testing.assert_array_equal(init_prior[key], init_prior_copy[key])


def test_initialize_priors_2(parameters):
    """A deep prior builds a flow over all parameters"""
    init_prior = el.parameters.priors.intialize_priors(
        init_matrix_slice=None,
        method="deep_prior",
        seed=0,
        parameters=parameters,
        network=el.flow(),
    )
    assert isinstance(init_prior, Flow)


# %% test sample_from_priors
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


def sample(initialized_priors, ground_truth, seed, parameters, expert):
    return el.parameters.priors.sample_from_priors(
        initialized_priors,
        ground_truth,
        10,
        5,
        seed,
        "parametric_prior",
        parameters,
        None,
        expert,
    )


# check: parametric_prior, oracle
def test_prior_samples_1(parameters, expert):
    prior_samples = sample(None, True, 0, parameters, expert)

    # shape (1, num_samples, num_params); the same seed repeats the draws
    assert prior_samples.shape == (1, 100_000, 3)
    np.testing.assert_array_equal(
        prior_samples, sample(None, True, 0, parameters, expert)
    )
    assert not jnp.array_equal(prior_samples, sample(None, True, 1, parameters, expert))

    # the columns follow the parameters and match the ground truth
    np.testing.assert_allclose(
        jnp.mean(prior_samples, (0, 1)), [-0.5, 0.0, 1.0], atol=0.01
    )
    np.testing.assert_allclose(
        jnp.std(prior_samples, (0, 1)), [0.8, 0.8, 0.71], atol=0.01
    )


# check: parametric_prior, training
def test_prior_samples_2(init_matrix_slice, parameters, expert):
    initialized_priors = el.parameters.priors.intialize_priors(
        init_matrix_slice=init_matrix_slice,
        method="parametric_prior",
        seed=0,
        parameters=parameters,
        network=None,
    )

    prior_samples = sample(initialized_priors, False, 0, parameters, expert)

    # shape (B, num_samples, num_params); the same seed repeats the draws
    assert prior_samples.shape == (5, 10, 3)
    np.testing.assert_array_equal(
        prior_samples, sample(initialized_priors, False, 0, parameters, expert)
    )
    assert not jnp.array_equal(
        prior_samples, sample(initialized_priors, False, 1, parameters, expert)
    )


# %% test simulate_from_generator
N = 20
B = 5
num_samples = 30


def test_model_samples():
    predictor = jnp.concatenate([jnp.ones(N // 2), jnp.zeros(N // 2)])

    def model(beta0, beta1, *, key):
        epred = beta0 + beta1 * predictor
        return dict(ypred=dist.Normal(epred, 1.0).sample(key), epred=epred)

    parameters = _name_priors(
        {
            "beta0": el.prior(dist.Normal, loc="m0", scale="s0"),
            "beta1": el.prior(dist.Normal, loc="m1", scale="s1"),
        }
    )
    prior_samples = jax.random.normal(jax.random.key(0), (B, num_samples, 2))

    model_sim = el.models.simulate_from_generator(prior_samples, 0, model, parameters)

    assert set(model_sim) == {"ypred", "epred"}
    assert model_sim["ypred"].shape == (B, num_samples, N)
    assert model_sim["epred"].shape == (B, num_samples, N)
