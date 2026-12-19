"""
test for initialization of hyperparameter values
"""

from functools import partial

import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import optax
import pytest

import elicito as el


def test_integration_initialization():
    pytest.importorskip("scipy")

    # numeric, standardized predictor
    def std_predictor(N, quantiles):
        X = np.arange(N, dtype=np.float32)
        X_std = (X - X.mean()) / X.std()
        return jnp.asarray(np.percentile(X_std, [100 * p for p in quantiles]))

    def toy_model(beta0, beta1, design_matrix, *, key):
        # linear predictor (= mu)
        epred = beta0 + beta1 * design_matrix
        # prior predictive distribution
        ypred = dist.Normal(epred, 1.0).sample(key)
        return dict(y_X0=ypred[0], y_X1=ypred[1])

    ground_truth = {
        "beta0": dist.Normal(0.1, 0.4),
        "beta1": dist.Normal(0.2, 0.2),
    }

    eliobj = el.Elicit(
        model=partial(
            toy_model, design_matrix=std_predictor(N=200, quantiles=[0.25, 0.75])
        ),
        parameters={
            "beta0": el.prior(dist.Normal, loc="mu0", scale="sigma0"),
            "beta1": el.prior(dist.Normal, loc="mu1", scale="sigma1"),
        },
        targets=[
            el.quantiles(
                "y_X0",
                probs=(0.05, 0.25, 0.50, 0.75, 0.95),
                loss=el.losses.MMD2(kernel="energy"),
            ),
            el.quantiles(
                "y_X1",
                probs=(0.05, 0.25, 0.50, 0.75, 0.95),
                loss=el.losses.MMD2(kernel="energy"),
            ),
        ],
        optimizer=optax.chain(optax.clip_by_global_norm(1.0), optax.adam(0.001)),
        seeds=(0,),
        epochs=2,
        initializer=el.initializer(
            method="sobol",
            iterations=1,
            distribution=el.initializers.uniform(
                radius=[0.01] * 4,
                mean=[0.0, 1.0, 2.0, 3.0],
                hyper=["mu0", "mu1", "sigma0", "sigma1"],
            ),
        ),
    )

    # test the representation of the object
    repr_str = str(eliobj)
    assert "Model hyperparameters:" in repr_str
    assert "Model parameters:" in repr_str
    assert "Targets -> Elicited summaries (loss components):" in repr_str
    assert "Optimizer:" in repr_str
    assert "Initializer:" in repr_str

    eliobj.fit(el.expert.simulator(ground_truth=ground_truth, num_samples=10_000))

    # check that initial values drawn from the initialization distribution
    # match with the specification of the initialization distr.
    np.testing.assert_array_almost_equal(
        eliobj.results.initialization.hyperparameters.mean(
            ("replication", "iteration")
        ),
        [0.0, 1.0, 2.0, 3.0],
        decimal=2,
    )

    # check whether prior samples reflect corresponding initial hyperparameter
    draws = eliobj.sample()
    means = draws["prior"].mean().to_dataset().to_array().values
    stds = draws["prior"].std().to_dataset().to_array().values

    np.testing.assert_allclose(means, [0.0, 1.0], atol=0.03)
    # the box gives the unconstrained values 2.0 and 3.0. A scale is bounded
    # below, so the prior uses softplus(2.0) and softplus(3.0).
    # the Monte Carlo error of an sd from 25 600 draws is about 0.5 %
    np.testing.assert_allclose(stds, [2.1269, 3.0486], rtol=0.015)
