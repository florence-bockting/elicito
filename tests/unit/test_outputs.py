"""
Unit tests for output hyperparameter names.
"""

from functools import partial

import jax
import numpyro.distributions as dist
import optax
import pytest

import elicito as el


def test_output_hyperparameter_names():
    summary_data = {"y_obs": [-0.012148, 0.049513, 0.100585, 0.153291, 0.634314]}

    def model(mu, tau, *, key, N, se_y):
        theta_key, y_key = jax.random.split(key)
        theta_j = dist.Normal(mu, tau).sample(theta_key, (N,))
        return dict(y_obs=dist.Normal(theta_j, se_y).sample(y_key))

    se_y = dist.HalfNormal(1.0).sample(jax.random.key(0), (50,))
    eliobj = el.Elicit(
        model=partial(model, N=50, se_y=se_y),
        parameters={
            "mu": el.prior(dist.Normal, loc="mu_mu", scale="sigma_mu"),
            "tau": el.prior(dist.HalfNormal, scale="d_tau"),
        },
        targets=[
            el.quantiles(
                "y_obs",
                probs=[0.05, 0.25, 0.5, 0.75, 0.95],
                loss=el.losses.MMD2(kernel="energy"),
            ),
        ],
        optimizer=optax.sgd(0.0),
        seeds=(123,),
        epochs=1,
        initializer=el.initializer(
            hyperparams=dict(mu_mu=1.0, sigma_mu=0.5, d_tau=0.4)
        ),
    )

    eliobj.fit(summary_data)

    hyperparameter = eliobj.results.history_stats.hyperparameter
    # the exact values are on the constrained scale; a step of size 0 keeps them
    expected = dict(mu_mu=1.0, sigma_mu=0.5, d_tau=0.4)
    for var, value in expected.items():
        assert float(hyperparameter[var].values.ravel()[-1]) == pytest.approx(value)
