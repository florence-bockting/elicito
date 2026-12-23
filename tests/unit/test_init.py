"""
Unittest for init.py module
"""

import re
import warnings
from copy import deepcopy
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import optax
import pytest
import xarray as xr
from numpy import testing as npt
from tests.utils import eliobj as base_eliobj

import elicito as el
from elicito import Elicit


def base_priors():
    """The parameters of the shared fit, as the dict that Elicit takes"""
    return {p["name"]: p for p in base_eliobj.parameters}


class TestModel:
    def __call__(self, b0, b1, *, key):
        return dict(b0=b0)


@pytest.fixture
def eliobj():
    return Elicit(
        model=TestModel(),
        parameters={
            f"b{i}": el.prior(dist.Normal, loc=f"mu{i}", scale=f"sigma{i}")
            for i in range(2)
        },
        targets=[el.quantiles("b0", probs=(0.5,), loss=el.losses.L2)],
        optimizer=optax.adam(0.1),
        seeds=(42,),
        epochs=1,
        initializer=el.initializer(
            "random",
            distribution=el.initializers.uniform(radius=1, mean=0),
            iterations=1,
        ),
        network=None,
    )


@pytest.fixture
def network():
    return el.flow()


def hierarchical_model(mu, tau, *, key, N, se_y):
    theta_key, y_key = jax.random.split(key)
    theta_j = dist.Normal(mu, tau).sample(theta_key, (N,))
    return dict(y_obs=dist.Normal(theta_j, se_y).sample(y_key))


SE_Y = dist.HalfNormal(1.0).sample(jax.random.key(0), (50,))
SUMMARY_DATA = {"y_obs": [-0.012148, 0.049513, 0.100585, 0.153291, 0.634314]}


def hierarchical_eliobj(**settings):
    return el.Elicit(
        model=partial(hierarchical_model, N=50, se_y=SE_Y),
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
        **settings,
    )


def test_eliobj_attributes(eliobj):
    # check unfitted obj
    assert "temp_results" in dir(eliobj)
    assert "temp_history" in dir(eliobj)

    # check fitted obj
    assert "results" in dir(base_eliobj)
    assert "temp_results" not in dir(base_eliobj)
    assert "temp_history" not in dir(base_eliobj)


def test_hyperparameters_match_the_last_sgd_epoch():
    # SGD records the values after the update, so the last epoch is the result
    values = base_eliobj.hyperparameters()
    history = base_eliobj.results.history_stats.hyperparameter
    assert set(values) == {"mu0", "sigma0", "mu1", "sigma1", "sigma2"}
    for name, value in values.items():
        last = history[name].sel(replication=0).isel(epoch=-1).values
        np.testing.assert_allclose(value, last, rtol=1e-6)


def test_hyperparameters_before_fit_raises(eliobj):
    with pytest.raises(AttributeError, match="fit"):
        eliobj.hyperparameters()


def test_expert_input(eliobj):
    # the answers are keyed by target name
    names = [tar["name"] for tar in eliobj.targets]
    assert list(el.elicit._expert({"b0": [0.5]})["data"].keys()) == names

    # error; answer without a target
    with pytest.raises(ValueError, match="do not match the targets"):
        eliobj.fit({"unknown": 0.5})

    # error; wrong number of parameters
    msg2 = (
        "Dimensionality of ground truth in "  # type: ignore
        "'expert' is not the same  as number of model "
        "parameters. Got num_params=1, expected "
        "2."
    )
    with pytest.raises(AssertionError, match=msg2):
        eliobj.fit(el.expert.simulator(ground_truth={"b0": dist.Normal(0.0, 1.0)}))


def test_initializer_network(eliobj, network):
    # parametric method
    # correct: initialized is configured
    assert eliobj.initializer is not None
    assert eliobj.network is None

    # error message if initializer is None
    msg1 = "A gradient optimizer needs an initializer for parametric priors"
    with pytest.raises(ValueError, match=msg1):
        eliobj.update(initializer=None, network=None)

    # a network means a deep prior, which uses no initializer
    msg4 = "A network learns a deep prior, which uses no initializer"
    with pytest.raises(ValueError, match=msg4):
        eliobj.update(network=network)

    # correct
    eliobj.update(
        seeds=(123,),
        epochs=1,
        network=network,
        initializer=None,
    )

    assert eliobj.network == network

    # without a network, the gradient optimizer needs an initializer
    with pytest.raises(ValueError, match=msg1):
        eliobj.update(network=None)

    with pytest.raises(ValueError, match=msg4):
        eliobj.update(
            initializer=el.initializer(
                "random",
                distribution=el.initializers.uniform(radius=1, mean=0),
                iterations=1,
            )
        )


def test_shared_hyperparameter(eliobj):
    # raise error if same name for hyperparameter
    # but shared is False (default)
    msg = (
        "The following hyperparameter have the same "
        "name but are not shared: ['mu0', 'sigma0']. \n"
        "Have you forgot to set shared=True?"
    )
    with pytest.raises(ValueError, match=re.escape(msg)):
        eliobj.update(
            parameters={
                f"b{i}": el.prior(dist.Normal, loc="mu0", scale="sigma0")
                for i in range(2)
            }
        )

    # correct; specify shared=True
    loc, scale = el.hyper("mu0", shared=True), el.hyper("sigma0", shared=True)
    eliobj.update(
        parameters={
            f"b{i}": el.prior(dist.Normal, loc=loc, scale=scale) for i in range(2)
        }
    )

    for i in range(2):
        assert eliobj.parameters[i].hyperparams["loc"]["name"] == "mu0"
        assert eliobj.parameters[i].hyperparams["scale"]["name"] == "sigma0"


def test_a_shared_hyperparameter_needs_one_constraint(eliobj):
    shared = el.hyper("s", shared=True)
    with pytest.raises(ValueError, match=r"(?s)\['s'\].*constraints"):
        eliobj.update(
            parameters={
                "b0": el.prior(dist.Normal, loc=shared, scale="sigma0"),
                "b1": el.prior(dist.Normal, loc="mu1", scale=shared),
            }
        )


def test_a_shared_hyperparameter_needs_one_bound(eliobj):
    with pytest.raises(ValueError, match=r"(?s)\['s'\].*constraints"):
        eliobj.update(
            parameters={
                "b0": el.prior(
                    dist.Normal, loc="mu0", scale=el.hyper("s", lower=0.0, shared=True)
                ),
                "b1": el.prior(
                    dist.Normal, loc="mu1", scale=el.hyper("s", lower=1.0, shared=True)
                ),
            }
        )


def test_a_shared_hyperparameter_takes_a_bound_from_the_family(eliobj):
    eliobj.update(
        parameters={
            "b0": el.prior(
                dist.Normal, loc="mu0", scale=el.hyper("s", lower=0.0, shared=True)
            ),
            "b1": el.prior(dist.HalfNormal, scale=el.hyper("s", shared=True)),
        }
    )


def test_initializer_setup(eliobj):
    # correct; hyperparameter names match
    eliobj.update(
        initializer=el.initializer(
            hyperparams=dict(mu0=0.1, sigma0=0.2, mu1=0.1, sigma1=0.2)
        )
    )

    assert eliobj.initializer["hyperparams"]["mu0"] == 0.1
    assert eliobj.initializer["hyperparams"]["sigma1"] == 0.2

    # error; hyperparameter names do not match
    msg = (
        "Hyperparameter name 'mu2' doesn't "
        "match any name specified in the parameters "
        "section. Have you misspelled the name?"
    )
    with pytest.raises(ValueError, match=msg):
        eliobj.update(
            initializer=el.initializer(
                hyperparams=dict(mu2=0.1, sigma2=0.2, mu1=0.1, sigma1=0.2)
            )
        )


def test_hyperparameters(eliobj):
    # error; a parametric prior needs a family and its hyperparameters
    with pytest.raises(ValueError, match="needs a family"):
        eliobj.update(parameters={f"b{i}": el.prior() for i in range(2)})


def test_checks_fit():
    # refitting without overwrite is refused
    with pytest.raises(ValueError, match="already fitted"):
        base_eliobj.fit(base_eliobj.expert, overwrite=False)

    # overwrite=True refits and replaces the results
    base_eliobj.fit(base_eliobj.expert, overwrite=True)

    epochs = base_eliobj.results["history_stats"]["epoch"].shape[0]
    assert base_eliobj.results["history_stats"]["loss"]["total_loss"].values.shape == (
        1,
        epochs,
    )
    assert isinstance(base_eliobj.results, xr.DataTree)


@pytest.mark.parametrize("dry_run", [True, False])
def test_str_method(dry_run):
    eliobj = hierarchical_eliobj(dry_run=dry_run)

    obs_eliobj = eliobj.__str__()

    if dry_run:
        assert "y_obs (128, 200, 50) -> quantiles (128, 5)" in obs_eliobj
    else:
        assert "y_obs -> quantiles" in obs_eliobj

    eliobj.fit(SUMMARY_DATA)

    obs_eliobj2 = eliobj.__str__()

    # a fitted eliobj no longer stores the simulated quantities, so the
    # summary shows the names without the shapes
    assert "y_obs -> quantiles" in obs_eliobj2


def test_eliobj_fit():
    summary_data = SUMMARY_DATA
    eliobj = hierarchical_eliobj()

    # check parallel fit with specific seeds set by the user
    eliobj1 = deepcopy(eliobj)
    expected_seeds = [2021, 2022, 2023, 2024]
    eliobj1.update(seeds=tuple(expected_seeds))
    eliobj1.fit(summary_data)

    assert hasattr(eliobj1, "results")

    npt.assert_array_equal(
        eliobj1.results.history_stats.seed_replication.values, expected_seeds
    )

    with npt.assert_raises(AssertionError):
        assert hasattr(eliobj1, "temp_results")
        assert hasattr(eliobj1, "temp_history")

    # check a fit with the seed of the eliobj
    eliobj2 = deepcopy(eliobj)
    eliobj2.fit(summary_data, overwrite=True)

    assert hasattr(eliobj2, "results")

    with npt.assert_raises(AssertionError):
        assert hasattr(eliobj2, "temp_results")
        assert hasattr(eliobj2, "temp_history")
        npt.assert_array_equal(
            eliobj2.results.history_stats.seed_replication.values, expected_seeds
        )

    # check that placeholder for storing results are accurately
    # reset when updating eliobj
    eliobj2.update(seeds=(125,), epochs=1, verbose=False)

    assert hasattr(eliobj2, "temp_results")
    assert hasattr(eliobj2, "temp_history")

    with npt.assert_raises(AssertionError):
        assert hasattr(eliobj2, "results")


def test_warmup_epochs_changes_candidate_loss():
    """warmup_epochs>0 scores a candidate after training, not at epoch 0"""
    summary_data = {"y_obs": [-1.5, -0.4, 0.1, 0.7, 1.9]}

    def model(mu, log_sigma, *, key, N):
        return dict(y_obs=dist.Normal(mu, jnp.exp(log_sigma)).sample(key, (N,)))

    def build(warmup_epochs):
        return el.Elicit(
            model=partial(model, N=10),
            parameters={
                "mu": el.prior(dist.Normal, loc="mu_loc", scale="mu_scale"),
                "log_sigma": el.prior(dist.Normal, loc="s_loc", scale="s_scale"),
            },
            targets=[
                el.quantiles(
                    "y_obs",
                    probs=[0.05, 0.25, 0.5, 0.75, 0.95],
                    loss=el.losses.MMD2(kernel="energy"),
                ),
            ],
            optimizer=optax.chain(optax.clip_by_global_norm(1.0), optax.adam(0.1)),
            seeds=(7,),
            epochs=1,
            verbose=False,
            initializer=el.initializer(
                method="sobol",
                iterations=2,
                warmup_epochs=warmup_epochs,
                distribution=el.initializers.uniform(radius=1, mean=0),
            ),
        )

    cold = build(0)
    cold.fit(summary_data)
    warm = build(2)
    warm.fit(summary_data)

    cold_loss = cold.results["initialization"]["loss"].values
    warm_loss = warm.results["initialization"]["loss"].values

    # the warm-up scores the same two candidates, but after two epochs
    assert cold_loss.shape == warm_loss.shape
    assert bool(np.isfinite(warm_loss).all())
    assert (cold_loss != warm_loss).any()

    # the warm-up must not change the epochs of the caller's trainer
    assert warm.trainer["epochs"] == 1


def _cmaes_eliobj(
    epochs,
    sigma0=0.5,
    popsize=4,
    network=None,
    penalty=None,
):
    """an eliobj that is fitted with the CMA-ES search instead of a gradient"""
    eliobj = Elicit(
        model=base_eliobj.model,
        parameters=base_priors(),
        targets=base_eliobj.targets,
        optimizer="cmaes",
        cmaes=dict(sigma0=sigma0, popsize=popsize),
        seeds=(0,),
        epochs=epochs,
        verbose=False,
        network=network,
    )
    # the penalty is internal: a panel sets it, not the user
    eliobj.trainer["penalty"] = penalty
    return eliobj


def test_cmaes_fills_a_missing_initializer(eliobj):
    cma = el.optimizers.cmaes.CMAES
    new = Elicit(
        model=base_eliobj.model,
        parameters=base_priors(),
        targets=base_eliobj.targets,
        optimizer=cma,
        seeds=(0,),
        epochs=2,
    )
    assert new.initializer["method"] == "cmaes"

    eliobj.update(optimizer=cma, initializer=None)
    assert eliobj.initializer["method"] == "cmaes"


def test_cmaes_update_replaces_the_stored_initializer(eliobj):
    """an initializer stored before the switch is not a choice of the user"""
    cma = el.optimizers.cmaes.CMAES
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        eliobj.update(optimizer=cma)
        eliobj.update(seeds=(1,), epochs=2)
    assert eliobj.initializer["method"] == "cmaes"


def test_cma_training_runs_no_search_before_it(monkeypatch):
    calls = []
    monkeypatch.setattr(
        el.optimizers.cmaes, "cma_search", lambda **kwargs: calls.append(1) or {}
    )

    eliobj = _cmaes_eliobj(epochs=12, sigma0=None)
    eliobj.optimizer.pop("sigma0")
    eliobj.fit(base_eliobj.expert)

    assert calls == []
    loss = eliobj.results["history_stats/loss"]["total_loss"].values
    assert np.all(np.isfinite(loss))


def test_cmaes_optimizer_rejects_the_deep_prior_method(network):
    with pytest.raises(ValueError, match="cannot learn a deep prior"):
        _cmaes_eliobj(epochs=12, network=network)


def test_cmaes_optimizer_ignores_an_initializer():
    eliobj = _cmaes_eliobj(epochs=12)
    with pytest.warns(UserWarning, match="ignores the initializer"):
        eliobj.update(
            initializer=el.initializer(
                method="sobol",
                iterations=2,
                distribution=el.initializers.uniform(radius=1.0, mean=0.0),
            )
        )
    assert eliobj.initializer["method"] == "cmaes"


@pytest.mark.parametrize("seeds", [0, (), (0.5,)])
def test_seeds_must_be_a_tuple_of_integers(eliobj, seeds):
    with pytest.raises(ValueError, match="seeds must be"):
        eliobj.update(seeds=seeds)


def test_fit_accepts_a_learning_rate_schedule():
    schedule = optax.exponential_decay(0.1, 10, 0.5)
    eliobj = el.Elicit(
        base_eliobj.model,
        base_eliobj.targets,
        base_priors(),
        optimizer=optax.adam(schedule),
        initializer=base_eliobj.initializer,
        epochs=2,
        verbose=False,
    )
    eliobj.fit(base_eliobj.expert)
    loss = eliobj.results["history_stats"]["loss"]["total_loss"].values
    assert np.all(np.isfinite(loss))
