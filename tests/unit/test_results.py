"""
Unittests for the results of a fit: stored weights, rebuilt priors
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import optax
import pytest

import elicito as el

X = jnp.array([-1.0, 0.0, 1.0])
ANSWERS = {"y": [0.0, 1.0, 2.0]}


def model(beta0, sigma, *, key):
    return dict(y=dist.Normal(beta0 + X, sigma).sample(key))


def build(network=None, seeds=(0,), **settings):
    if network is None:
        parameters = {
            "beta0": el.prior(dist.Normal, loc="mu0", scale="sigma0"),
            "sigma": el.prior(dist.HalfNormal, scale="sigma1"),
        }
        initializer = el.initializer(
            "random",
            distribution=el.initializers.uniform(radius=1.0, mean=0.0),
            iterations=2,
        )
    else:
        parameters = {"beta0": el.prior(), "sigma": el.prior(lower=0.0)}
        initializer = None
    return el.Elicit(
        model=model,
        parameters=parameters,
        targets=[el.quantiles("y", probs=(0.25, 0.5, 0.75))],
        optimizer=optax.adam(0.05),
        network=network,
        initializer=initializer,
        seeds=seeds,
        epochs=3,
        B=4,
        num_samples=50,
        verbose=False,
        **settings,
    )


@pytest.fixture(scope="module")
def parametric():
    eliobj = build()
    eliobj.fit(ANSWERS)
    return eliobj


@pytest.fixture(scope="module")
def deep():
    eliobj = build(network=el.flow(num_layers=2, width=8, depth=1))
    eliobj.fit(ANSWERS)
    return eliobj


def test_learned_weights_of_a_parametric_prior_are_keyed_by_name(parametric):
    weights = parametric.results["learned_weights"].to_dataset()
    assert set(weights.data_vars) == {"mu0", "sigma0", "sigma1"}


def test_learned_weights_of_a_deep_prior_are_numbered(deep):
    weights = deep.results["learned_weights"].to_dataset()
    assert all(name.startswith("weight_") for name in weights.data_vars)


@pytest.mark.parametrize("method", ["parametric", "deep"])
def test_the_rebuilt_prior_holds_the_stored_weights(method, request):
    eliobj = request.getfixturevalue(method)
    seed = int(eliobj.results.history_stats.seed_replication.values[0])
    weights = eliobj.results["learned_weights"].to_dataset().sel(replication=0)

    prior_model = eliobj._learned_prior_model(0, {**eliobj.trainer, "seed": seed}, seed)

    if method == "parametric":
        rebuilt = {name: prior_model.init_priors[name] for name in weights.data_vars}
    else:
        leaves = jax.tree_util.tree_leaves(
            eqx.filter(prior_model.init_priors, eqx.is_inexact_array)
        )
        rebuilt = {f"weight_{j}": leaf for j, leaf in enumerate(leaves)}
    assert rebuilt.keys() == set(weights.data_vars)
    for name, value in rebuilt.items():
        np.testing.assert_array_equal(np.asarray(value), weights[name].values)


def test_the_rebuilt_prior_repeats_for_the_same_seed(parametric):
    seed = int(parametric.results.history_stats.seed_replication.values[0])
    trainer = {**parametric.trainer, "seed": seed}
    first = parametric._learned_prior_model(0, trainer, seed)()
    second = parametric._learned_prior_model(0, trainer, seed)()
    np.testing.assert_array_equal(first, second)


def test_parallel_replications_have_different_prior_samples():
    eliobj = build(seeds=(1, 2))
    eliobj.fit(ANSWERS)
    prior = eliobj.results["history_stats/hyperparameter"].to_dataset()
    # each replication starts from its own initial values
    assert not np.array_equal(
        prior["mu0"].sel(replication=0).values, prior["mu0"].sel(replication=1).values
    )


def test_the_same_seeds_give_the_same_results_again():
    def losses():
        eliobj = build(seeds=(1, 2))
        eliobj.fit(ANSWERS)
        return eliobj.results["history_stats/loss"]["total_loss"].values

    np.testing.assert_array_equal(losses(), losses())


def test_elicit_builds_with_the_default_dry_run():
    eliobj = build(dry_run=True)
    assert eliobj.dry_elicits["y"].shape == (4, 3)


def _num_weights(eliobj):
    leaves = jax.tree_util.tree_leaves(
        eqx.filter(eliobj.dry_prior_model.init_priors, eqx.is_inexact_array)
    )
    return sum(leaf.size for leaf in leaves)


def test_the_summary_of_a_fitted_deep_prior_counts_the_weights_of_the_flow(deep):
    assert f"Model hyperparameters: {_num_weights(deep)}\n" in repr(deep)


def test_the_summary_of_an_unfitted_deep_prior_counts_the_weights_of_the_flow():
    eliobj = build(network=el.flow(num_layers=2, width=8, depth=1))

    assert f"Model hyperparameters: {_num_weights(eliobj)}\n" in repr(eliobj)


def _far_and_near_fit(**kwargs):
    """
    The target "far" misses the expert by 200, and "near" almost matches

    Neither the targets nor the hyperparameters are in alphabetical order,
    which is the order that JAX gives to the keys of a dict.
    """

    def two_outcomes(a, b, *, key):
        return dict(near=a, far=b)

    eliobj = el.Elicit(
        two_outcomes,
        [
            el.quantiles("near", probs=(0.25, 0.5, 0.75), weight=2.0),
            el.quantiles("far", probs=(0.25, 0.5, 0.75), weight=0.5),
        ],
        {
            "a": el.prior(dist.Normal, loc="z_loc", scale="y_scale"),
            "b": el.prior(dist.Normal, loc="d_loc", scale="c_scale"),
        },
        seeds=(1,),
        epochs=2,
        verbose=False,
        **kwargs,
    )
    fit = eliobj.fit({"near": [-1.0, 0.0, 1.0], "far": [199.0, 200.0, 201.0]})
    return fit.results["history_stats"]


ADAM = dict(
    optimizer=optax.adam(1e-3),
    initializer=el.initializer(
        "sobol",
        iterations=1,
        distribution=el.initializers.uniform(radius=1.0, mean=0.0),
    ),
)


@pytest.mark.parametrize("kwargs", [{}, ADAM], ids=["cmaes", "adam"])
def test_each_loss_has_the_name_of_its_target(kwargs):
    loss = _far_and_near_fit(**kwargs)["loss"].to_dataset().isel(epoch=-1)

    assert float(loss["far"].item()) > 100.0
    assert float(loss["near"].item()) < 10.0
    total = 2.0 * loss["near"].item() + 0.5 * loss["far"].item()
    assert loss["total_loss"].item() == pytest.approx(total, rel=1e-5)


def test_each_gradient_has_the_name_of_its_hyperparameter():
    rate = 0.01
    history = _far_and_near_fit(**(ADAM | dict(optimizer=optax.sgd(rate))))
    hyper = history["hyperparameter"].to_dataset().isel(replication=0)

    # a location has no constraint, so one step moves it by -rate * gradient
    for name in ("z_loc", "d_loc"):
        step = hyper[name].diff("epoch").item()
        gradient = hyper[f"grad_{name}"].isel(epoch=1).item()
        assert step == pytest.approx(-rate * gradient, rel=1e-2)
