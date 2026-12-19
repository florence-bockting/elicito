"""
Unittests for the reparameterization of the NumPyro distributions
"""

import jax
import jax.numpy as jnp
import numpyro.distributions as dist
import pytest

KEY = jax.random.key(0)
N = 20_000

# family, fixed arguments, parameters to differentiate
CONTINUOUS = {
    "Normal": (dist.Normal, {}, {"loc": 1.0, "scale": 2.0}),
    "HalfNormal": (dist.HalfNormal, {}, {"scale": 2.0}),
    "Uniform": (dist.Uniform, {}, {"low": 1.0, "high": 3.0}),
    "Gamma": (dist.Gamma, {}, {"concentration": 2.0, "rate": 1.5}),
    "Weibull": (dist.Weibull, {}, {"scale": 2.0, "concentration": 1.5}),
    "Beta": (dist.Beta, {}, {"concentration1": 2.0, "concentration0": 3.0}),
    "LogNormal": (dist.LogNormal, {}, {"loc": 0.5, "scale": 0.4}),
    "TruncatedNormal": (
        dist.TruncatedNormal,
        {},
        {"loc": 1.0, "scale": 2.0, "low": 0.0, "high": 4.0},
    ),
    "MultivariateNormal": (
        dist.MultivariateNormal,
        {},
        {
            "loc": jnp.array([1.0, 2.0]),
            "scale_tril": jnp.array([[1.0, 0.0], [0.5, 2.0]]),
        },
    ),
    "Exponential": (dist.Exponential, {}, {"rate": 1.5}),
    "Dirichlet": (dist.Dirichlet, {}, {"concentration": jnp.array([2.0, 3.0, 4.0])}),
    "LKJCholesky": (dist.LKJCholesky, {"dimension": 3}, {"concentration": 2.0}),
    "Wishart": (
        dist.Wishart,
        {},
        {"concentration": 4.0, "scale_tril": jnp.array([[1.0, 0.0], [0.5, 2.0]])},
    ),
}

DISCRETE = {
    "Binomial": dist.Binomial(total_count=10, probs=0.3),
    "Poisson": dist.Poisson(rate=2.0),
    "Bernoulli": dist.Bernoulli(probs=0.3),
    "Categorical": dist.Categorical(probs=jnp.array([0.2, 0.3, 0.5])),
    "Multinomial": dist.Multinomial(total_count=5, probs=jnp.array([0.2, 0.8])),
}


def has_moments(name):
    """Whether NumPyro gives the analytic mean and variance of the family."""
    family, fixed, params = CONTINUOUS[name]
    try:
        family(**fixed, **params).mean
        family(**fixed, **params).variance
    except NotImplementedError:
        return False
    return True


WITH_MOMENTS = [name for name in CONTINUOUS if has_moments(name)]
WITHOUT_MOMENTS = [name for name in CONTINUOUS if not has_moments(name)]


def weighted_sum(m):
    """Sum with distinct weights, so that no derivative cancels out."""
    return jnp.sum(m * jnp.linspace(1.0, 2.0, m.size).reshape(m.shape))


def moment_gradients(name, moment):
    """Gradients of a moment: the Monte Carlo estimate and the exact value."""
    family, fixed, params = CONTINUOUS[name]

    def estimate(p):
        x = family(**fixed, **p).sample(KEY, (N,))
        return weighted_sum(x.mean(0) if moment == "mean" else x.var(0))

    def exact(p):
        return weighted_sum(getattr(family(**fixed, **p), moment))

    return jax.grad(estimate)(params), jax.grad(exact)(params)


@pytest.mark.parametrize("name", [name for name in CONTINUOUS if name != "Wishart"])
def test_continuous_family_is_reparameterized(name):
    family, fixed, params = CONTINUOUS[name]
    assert family(**fixed, **params).has_rsample


@pytest.mark.parametrize("moment", ["mean", "variance"])
@pytest.mark.parametrize("name", WITH_MOMENTS)
def test_gradient_of_sample_moment_equals_exact_gradient(name, moment):
    estimated, exact = moment_gradients(name, moment)
    # the tolerance follows the size of the gradients, so a small one is tested too
    atol = 0.02 * max(float(jnp.max(jnp.abs(g))) for g in exact.values())
    for arg in exact:
        assert jnp.allclose(estimated[arg], exact[arg], rtol=0.05, atol=atol), arg


@pytest.mark.parametrize("name", WITHOUT_MOMENTS)
def test_gradient_of_sample_is_finite_and_not_zero(name):
    family, fixed, params = CONTINUOUS[name]

    def mean(p):
        return jnp.sum(family(**fixed, **p).sample(KEY, (N,)).mean(0) ** 2)

    for arg, grad in jax.grad(mean)(params).items():
        assert jnp.all(jnp.isfinite(grad)), arg
        assert jnp.any(grad != 0.0), arg


def test_wishart_reports_no_rsample_although_gradients_flow():
    # NumPyro does not list `concentration` as reparameterized, so the flag is
    # False. The moment test above shows that its gradient is correct.
    family, fixed, params = CONTINUOUS["Wishart"]
    assert not family(**fixed, **params).has_rsample


@pytest.mark.parametrize("name", DISCRETE)
def test_discrete_family_is_not_reparameterized(name):
    assert not DISCRETE[name].has_rsample
