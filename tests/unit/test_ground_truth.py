import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest

import elicito as el
from elicito.specs import _name_priors


def simulate(truth):
    """Draw from the ground truth of a simulated expert"""
    parameters = _name_priors({"a": el.prior(), "b": el.prior()})
    return el.parameters.priors.sample_from_priors(
        initialized_priors=None,
        ground_truth=True,
        num_samples=1_000,
        B=1,
        seed=1,
        method="parametric_prior",
        parameters=parameters,
        network=None,
        expert=el.expert.simulator(truth, num_samples=1_000),
    )


@pytest.mark.parametrize("keys", [("a", "b"), ("b", "a")])
def test_ground_truth_keys_name_the_parameters(keys):
    """The keys, not the dict order, decide which prior a parameter gets"""
    truth = {"a": dist.Normal(-10.0, 1.0), "b": dist.Normal(10.0, 1.0)}

    samples = simulate({key: truth[key] for key in keys})

    np.testing.assert_allclose(jnp.mean(samples, (0, 1)), [-10.0, 10.0], atol=0.5)


def test_ground_truth_of_a_joint_prior_follows_the_dict_order():
    """Keys that do not name the parameters keep the order of the dict"""
    truth = {"ab": dist.MultivariateNormal(jnp.array([-10.0, 10.0]), jnp.eye(2))}

    samples = simulate(truth)

    assert samples.shape == (1, 1_000, 2)
    np.testing.assert_allclose(jnp.mean(samples, (0, 1)), [-10.0, 10.0], atol=0.5)
