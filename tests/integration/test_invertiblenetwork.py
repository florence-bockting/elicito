from functools import partial

import jax.numpy as jnp
import numpyro.distributions as dist
import optax
import pytest

import elicito as el

N_GR = 30


def model(beta0, beta1, beta2, sigma, *, key, design_matrix):  # noqa: PLR0913
    # linear predictor
    mu = design_matrix @ jnp.stack([beta0, beta1, beta2])
    # data-generating model
    y = dist.Normal(mu, sigma).sample(key)
    # observations of each group
    return dict(
        y_gr0=y[:N_GR], y_gr1=y[N_GR : 2 * N_GR], y_gr2=y[2 * N_GR :], mu=mu, y=y
    )


def design_categorical(n_gr):
    """Design matrix of a dummy-coded predictor with three levels"""
    contrast = jnp.array([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 0.0, 1.0]])
    return jnp.repeat(contrast, n_gr, axis=0)


def r2(y, mu):
    return jnp.var(mu) / jnp.var(y)


TARGETS = [
    el.quantiles(
        f"y_gr{i}", probs=(0.25, 0.50, 0.75), loss=el.losses.MMD2(kernel="energy")
    )
    for i in range(3)
] + [
    el.quantiles(
        "r2",
        output=r2,
        probs=(0.25, 0.50, 0.75),
        loss=el.losses.MMD2(kernel="energy"),
    )
]

EXPERT = {
    "y_gr0": [0.64, 1.22, 1.89],
    "y_gr1": [0.72, 1.39, 2.07],
    "y_gr2": [0.76, 1.48, 2.22],
    "r2": [0.07, 0.23, 0.61],
}


def parametric_eliobj():
    priors = {
        f"beta{i}": el.prior(dist.Normal, loc=f"mu{i}", scale=f"sigma{i}")
        for i in range(3)
    }
    priors["sigma"] = el.prior(dist.HalfNormal, scale="sigma3")
    return el.Elicit(
        model=partial(model, design_matrix=design_categorical(N_GR)),
        parameters=priors,
        targets=TARGETS,
        optimizer=optax.adam(0.05),
        seeds=(2025,),
        epochs=6,
        initializer=el.initializer(
            method="random",
            iterations=32,
            distribution=el.initializers.uniform(radius=2.0, mean=0.0),
        ),
    )


def test_parametric_prior():
    pytest.importorskip("scipy")

    eliobj = parametric_eliobj()
    eliobj.fit(EXPERT)

    assert len(eliobj.results) != 0


def test_invertible_network():
    pytest.importorskip("scipy")

    eliobj_deep = parametric_eliobj()
    eliobj_deep.update(
        parameters={
            **{f"beta{i}": el.prior() for i in range(3)},
            "sigma": el.prior(lower=0.0),
        },
        optimizer=optax.adam(0.001),
        initializer=None,
        network=el.flow(),
    )
    eliobj_deep.fit(EXPERT)

    assert len(eliobj_deep.results) != 0
