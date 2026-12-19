"""
helper functions for tests
"""

from functools import partial

import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import optax
import pytest

import elicito as el

scipy = pytest.importorskip("scipy")


# numeric, standardized predictor
def std_predictor(N, quantiles):
    X = np.arange(N, dtype=np.float32)
    X_std = (X - X.mean()) / X.std()
    return jnp.asarray(np.percentile(X_std, quantiles), dtype=jnp.float32)


def log_R2_func(ypred, epred):
    """
    Compute log R2 of one draw

    Parameters
    ----------
    ypred
        model predictions
    epred
        predictions of linear predictor

    Returns
    -------
    log R2 :
        log R2
    """
    var_epred = jnp.var(epred)
    # variance of difference between ypred and epred
    var_total = var_epred + jnp.var(ypred - epred)
    # variance of linear predictor divided by total variance
    return jnp.log(var_epred) - jnp.log(var_total)


# implemented, generative model for one draw
class ToyModel2:
    def __call__(self, beta0, beta1, sigma, design_matrix, *, key):
        # linear predictor (= mu)
        epred = beta0 + beta1 * design_matrix
        # prior predictive distribution (=height)
        ypred = dist.Normal(epred, sigma).sample(key)

        return dict(
            ypred=ypred,
            epred=epred,
            y_X0=ypred[0],
            y_X1=ypred[1],
            y_X2=ypred[2],
            log_R2=log_R2_func(ypred, epred),
        )


ground_truth = {
    "beta0": dist.Normal(5.0, 1.0),
    "beta1": dist.Normal(2.0, 1.0),
    "sigma": dist.HalfNormal(10.0),
}


eliobj = el.Elicit(
    model=partial(
        ToyModel2(), design_matrix=std_predictor(N=200, quantiles=[25, 50, 75])
    ),
    parameters={
        "beta0": el.prior(dist.Normal, loc="mu0", scale="sigma0"),
        "beta1": el.prior(dist.Normal, loc="mu1", scale="sigma1"),
        "sigma": el.prior(dist.HalfNormal, scale="sigma2"),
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
        el.quantiles(
            "y_X2",
            probs=(0.05, 0.25, 0.50, 0.75, 0.95),
            loss=el.losses.MMD2(kernel="energy"),
        ),
    ],
    optimizer=optax.chain(optax.clip_by_global_norm(1.0), optax.adam(0.1)),
    seeds=(0,),
    epochs=100,
    initializer=el.initializer(
        method="random",
        iterations=2,
        distribution=el.initializers.uniform(radius=1, mean=0),
    ),
)

eliobj.fit(el.expert.simulator(ground_truth=ground_truth, num_samples=10_000))
