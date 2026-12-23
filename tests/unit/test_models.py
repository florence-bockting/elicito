"""
Unittests for the forward simulation through a model for one draw
"""

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest

import elicito as el
from elicito.models import (
    all_finite,
    nonfinite_fraction,
    simulate_and_elicit,
    simulate_from_generator,
)
from elicito.parameters.priors import Priors
from elicito.specs import _name_priors
from elicito.utils import get_expert_data

X = jnp.array([-1.0, 0.0, 1.0])
PARAMETERS = _name_priors(
    {
        "beta0": el.prior(dist.Normal, loc="mu0", scale="sigma0"),
        "sigma": el.prior(dist.HalfNormal, scale="sigma1"),
    }
)
# two batches of four draws; every draw has beta0 = 5 and sigma = 0.1
DRAWS = jnp.broadcast_to(jnp.array([5.0, 0.1]), (2, 4, 2))


def model(beta0, sigma, *, key):
    epred = beta0 + X
    ypred = dist.Normal(epred, sigma).sample(key)
    return dict(beta0=beta0, sigma=sigma, epred=epred, ypred=ypred)


def simulate(draws=DRAWS, seed=0):
    return simulate_from_generator(draws, seed, model, PARAMETERS)


def test_a_model_for_one_draw_gives_outputs_for_every_draw():
    out = simulate()
    assert out["beta0"].shape == (2, 4)
    assert out["ypred"].shape == (2, 4, 3)


def test_the_parameters_arrive_by_name():
    out = simulate()
    np.testing.assert_allclose(out["beta0"], 5.0)
    np.testing.assert_allclose(out["sigma"], 0.1)


def test_a_multivariate_parameter_arrives_as_a_vector():
    parameters = _name_priors(
        {
            "betas": el.prior(
                dist.MultivariateNormal,
                loc=el.hyper("mus", vtype="array", dim=3),
                scale_tril=el.hyper("tril", vtype="cov2tril", dim=3),
            ),
            "sigma": el.prior(dist.HalfNormal, scale="s"),
        }
    )

    def vector_model(betas, sigma, *, key):
        return dict(betas=betas, sigma=sigma)

    draws = jnp.broadcast_to(jnp.array([1.0, 2.0, 3.0, 0.5]), (2, 4, 4))
    out = simulate_from_generator(draws, 0, vector_model, parameters)

    assert out["betas"].shape == (2, 4, 3)
    np.testing.assert_allclose(out["betas"][0, 0], [1.0, 2.0, 3.0])
    np.testing.assert_allclose(out["sigma"], 0.5)


def test_each_draw_gets_its_own_key():
    ypred = simulate()["ypred"]
    # every draw has the same parameter values
    assert not jnp.array_equal(ypred[0, 0], ypred[0, 1])
    assert not jnp.array_equal(ypred[0, 0], ypred[1, 0])


def test_the_same_seed_gives_the_same_outputs():
    np.testing.assert_array_equal(simulate()["ypred"], simulate()["ypred"])


def test_another_seed_gives_other_outputs():
    assert not jnp.array_equal(simulate(seed=0)["ypred"], simulate(seed=1)["ypred"])


def test_the_compiled_forward_simulation_gives_the_same_outputs():
    compiled = jax.jit(lambda draws: simulate(draws)["ypred"])(DRAWS)
    np.testing.assert_allclose(compiled, simulate()["ypred"], rtol=1e-5, atol=1e-6)


def test_simulate_and_elicit_runs_the_whole_forward_pass():
    prior_model = Priors(
        ground_truth=False,
        init_matrix_slice={"mu0": 5.0, "sigma0": 0.0, "sigma1": 0.0},
        trainer=dict(method="parametric_prior", B=2, num_samples=50, seed=0),
        parameters=PARAMETERS,
        network=None,
        expert=None,
        seed=0,
    )
    targets = [el.quantiles("ypred", probs=(0.25, 0.5, 0.75))]

    elicits, prior_samples, *_ = simulate_and_elicit(prior_model, model, targets, 0)

    assert prior_samples.shape == (2, 50, 2)
    assert elicits["ypred"].shape == (2, 3)


def test_all_finite_reports_an_infinite_value():
    assert all_finite({"y": jnp.array([[1.0, 2.0], [3.0, 4.0]])}) is True
    assert all_finite({"y": jnp.array([[1.0, jnp.inf], [3.0, 4.0]])}) is False


def test_nonfinite_fraction_counts_the_values_that_are_not_finite():
    quantities = {"a": jnp.array([1.0, jnp.inf, 2.0, 3.0])}
    assert nonfinite_fraction(quantities) == pytest.approx(0.25)


@pytest.mark.parametrize("quantities", [{}, {"a": jnp.zeros((4, 0))}])
def test_nonfinite_fraction_of_no_values_is_zero(quantities):
    assert float(nonfinite_fraction(quantities)) == 0.0


def expert_data(seed=0):
    expert = el.expert.simulator(
        {"beta0": dist.Normal(5.0, 1.0), "sigma": dist.HalfNormal(1.0)},
        num_samples=20_000,
    )
    trainer = dict(method="parametric_prior", B=1, num_samples=20_000, seed=seed)
    targets = [el.quantiles("beta0", probs=(0.25, 0.5, 0.75))]
    return get_expert_data(trainer, model, targets, expert, PARAMETERS, None, seed)


def test_expert_data_of_a_ground_truth_has_its_quantiles():
    data, _ = expert_data()
    assert data["beta0"].shape == (1, 3)
    np.testing.assert_allclose(data["beta0"][0], [4.3255, 5.0, 5.6745], atol=0.05)


def test_the_same_seed_gives_the_same_expert_data():
    np.testing.assert_array_equal(expert_data()[0]["beta0"], expert_data()[0]["beta0"])
