from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest

import elicito as el
from elicito.parameters.methods import get_method
from elicito.specs import _name_priors

dim = 3
COV = [[0.36, 0.12, 0.06], [0.12, 0.29, -0.13], [0.06, -0.13, 0.26]]


@pytest.fixture(scope="module")
def param():
    return _name_priors(
        {
            "multivariate_normal": el.prior(
                dist.MultivariateNormal,
                loc=el.hyper(name="mus", vtype="array", dim=dim),
                scale_tril=el.hyper(name="cov_matrix", vtype="cov2tril", dim=dim),
            )
        }
    )


def test_specification_multivariate_normal(param):
    param = param[0]

    hyp_loc = param["hyperparams"]["loc"]["vtype"](1.0)
    hyp_scale = param["hyperparams"]["scale_tril"]["vtype"](COV)

    assert hyp_loc.shape == (dim,)
    np.testing.assert_allclose(hyp_scale, np.linalg.cholesky(COV), rtol=1e-6)
    assert param["family"] is dist.MultivariateNormal


def test_initialization_multivariate_normal(param):
    init_matrix_slice = dict(
        mus=jnp.array([0.5, 0.3, 0.1]), cov_matrix=jnp.linalg.cholesky(jnp.array(COV))
    )

    init_prior = el.parameters.priors.intialize_priors(
        init_matrix_slice,
        method="parametric_prior",
        seed=1,
        parameters=param,
        network=None,
    )

    np.testing.assert_allclose(init_prior["mus"], init_matrix_slice["mus"])
    np.testing.assert_allclose(
        init_prior["cov_matrix"], init_matrix_slice["cov_matrix"]
    )


def test_sample_multivariate_normal(param):
    S = jnp.array([2.5, 1.3, 0.8])
    M = jnp.array([[1.0, 0.95, -0.99], [0.95, 1.0, -0.95], [-0.99, -0.95, 1.0]])
    cor = [0.95, -0.99, -0.95]
    covariance_matrix = jnp.diag(S) @ M @ jnp.diag(S)
    init_matrix_slice = dict(
        mus=jnp.array([0.5, 0.3, 0.1]),
        cov_matrix=jnp.linalg.cholesky(covariance_matrix),
    )
    init_prior = el.parameters.priors.intialize_priors(
        init_matrix_slice,
        method="parametric_prior",
        seed=1,
        parameters=param,
        network=None,
    )

    samples = el.parameters.priors.sample_from_priors(
        initialized_priors=init_prior,
        ground_truth=False,
        num_samples=10_000,
        B=100,
        seed=1,
        method="parametric_prior",
        parameters=param,
        network=None,
        expert=None,
    )

    assert samples.shape == (100, 10_000, 3)
    np.testing.assert_allclose(
        jnp.mean(samples, (0, 1)), init_matrix_slice["mus"], rtol=1e-2, atol=1e-2
    )
    np.testing.assert_allclose(jnp.mean(jnp.std(samples, 1), 0), S, rtol=1e-2)
    np.testing.assert_allclose(
        jnp.mean(el.targets.pearson_correlation(samples), 0), cor, rtol=1e-2
    )


def test_initialization_covariance_matrix():
    init_matrix = el.initializer(
        method=None,
        distribution=None,
        iterations=None,
        hyperparams=dict(mus=[0.5, 0.3, 0.1], cov_matrix=jnp.eye(3)),
    )

    np.testing.assert_array_equal(init_matrix["hyperparams"]["mus"], [0.5, 0.3, 0.1])
    np.testing.assert_array_equal(init_matrix["hyperparams"]["cov_matrix"], jnp.eye(3))


def test_trainable_variables_multivariate_normal(param):
    init = dict(mus=jnp.array([0.5, 0.3, 0.1]), cov_matrix=jnp.eye(3))
    prior_model = el.parameters.priors.Priors(
        ground_truth=False,
        init_matrix_slice=init,
        trainer=dict(method="parametric_prior"),
        parameters=param,
        network=None,
        expert=None,
        seed=1,
    )

    trainable = get_method("parametric_prior").trainable_variables(prior_model)

    assert trainable.keys() == {"mus", "cov_matrix"}
    np.testing.assert_allclose(trainable["mus"], init["mus"])
    np.testing.assert_allclose(trainable["cov_matrix"], init["cov_matrix"])


def test_new_history_keeps_a_vector_hyperparameter(param):
    mus = jnp.array([0.5, 0.3, 0.1])
    prior_model = SimpleNamespace(init_priors={"mus": mus, "cov_matrix": jnp.eye(dim)})
    history = get_method("parametric_prior").new_history(prior_model, param)
    np.testing.assert_allclose(history["mus"][0], mus)
