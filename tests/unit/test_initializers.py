"""
Unittests for the initialization of the hyperparameters
"""

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import optax
import pytest

import elicito as el
from elicito import _settings
from elicito.initializers.methods import get_init_method, resolve_init_method
from elicito.initializers.sampling import init_runs, uniform_samples
from elicito.initializers.warmstart import warm_start
from elicito.optimizers import cmaes, search
from elicito.optimizers.sgd import sgd_training
from elicito.parameters._base import hyperparameter_values
from elicito.specs import _name_priors
from elicito.utils import get_expert_data

X = jnp.array([-1.0, 0.0, 1.0])
PARAMETERS = _name_priors(
    {
        "beta0": el.prior(dist.Normal, loc="mu0", scale="sigma0"),
        "sigma": el.prior(dist.HalfNormal, scale="sigma1"),
    }
)
NAMES = ["mu0", "sigma0", "sigma1"]
TARGETS = [el.quantiles("ypred", probs=(0.1, 0.25, 0.5, 0.75, 0.9))]
EXPERT = el.expert.simulator(
    {"beta0": dist.Normal(3.0, 0.5), "sigma": dist.HalfNormal(1.0)},
    num_samples=10_000,
)
BOX = el.initializers.uniform(radius=1.0, mean=0.0)


def model(beta0, sigma, *, key):
    return dict(ypred=dist.Normal(beta0 + X, sigma).sample(key))


def overflow_model(beta0, sigma, *, key):
    """About one draw in a hundred overflows; the quantiles stay finite"""
    draw_key, overflow_key = jax.random.split(key)
    ypred = dist.Normal(beta0 + X, sigma).sample(draw_key)
    overflow = jax.random.uniform(overflow_key) < 0.01
    return dict(ypred=jnp.where(overflow, jnp.inf, ypred))


def trainer(epochs=1):
    return _settings.trainer(
        network=None,
        seeds=(0,),
        epochs=epochs,
        B=16,
        num_samples=100,
        kappa=0.0,
        verbose=False,
    )


def expert_data():
    data, _ = get_expert_data(trainer(), model, TARGETS, EXPERT, PARAMETERS, None, 0)
    return data


def candidates(initializer, generative_model=model):
    return init_runs(
        expert_elicited_statistics=expert_data(),
        initializer=initializer,
        parameters=PARAMETERS,
        trainer=trainer(),
        optimizer=dict(optimizer=optax.adam(0.1)),
        model=generative_model,
        targets=TARGETS,
        network=None,
        expert=EXPERT,
        seed=0,
        progress=0,
    )


def box_initializer(iterations=4, warmup_epochs=0):
    return el.initializer(
        method="sobol",
        iterations=iterations,
        distribution=BOX,
        warmup_epochs=warmup_epochs,
    )


def sample(method, seed=0, n_samples=64):
    return uniform_samples(
        seed=seed,
        hyppar=None,
        n_samples=n_samples,
        method=method,
        mean=2.0,
        radius=0.5,
        parameters=PARAMETERS,
    )


def test_a_sobol_design_fills_the_box_in_every_dimension():
    parameters = _name_priors(
        {
            f"b{i}": el.prior(dist.Normal, loc=f"mu{i}", scale=f"sigma{i}")
            for i in range(3)
        }
    )
    names = search.hyper_names(parameters)

    samples = uniform_samples(
        seed=0,
        hyppar=names,
        n_samples=256,
        method="sobol",
        mean=[0.0] * len(names),
        radius=[1.0] * len(names),
        parameters=parameters,
    )

    drawn = np.stack([np.asarray(samples[name]) for name in names], axis=-1)
    assert drawn.shape == (256, len(names))
    # one sequence per hyperparameter left the columns correlated above 0.97
    correlation = np.corrcoef(drawn.T)
    assert np.abs(correlation[~np.eye(len(names), dtype=bool)]).max() < 0.1


@pytest.mark.parametrize("method", ["sobol", "lhs", "random"])
def test_every_method_stays_inside_the_box(method):
    samples = sample(method)
    assert list(samples) == NAMES
    for values in samples.values():
        assert np.asarray(values).shape == (64,)
        assert np.all((np.asarray(values) >= 1.5) & (np.asarray(values) <= 2.5))


@pytest.mark.parametrize("method", ["sobol", "lhs", "random"])
def test_the_same_seed_gives_the_same_samples(method):
    first, second = sample(method), sample(method)
    for name in NAMES:
        np.testing.assert_array_equal(first[name], second[name])


def test_another_seed_gives_other_random_samples():
    assert not np.array_equal(sample("random", 0)["mu0"], sample("random", 1)["mu0"])


@pytest.mark.parametrize("order", [NAMES, ["sigma1", "mu0", "sigma0"]])
def test_a_box_per_hyperparameter_sets_each_column(order):
    means = [0.0, 1.0, 2.0]
    samples = uniform_samples(
        seed=1,
        hyppar=order,
        n_samples=10,
        method="sobol",
        mean=means,
        radius=[0.001] * 3,
        parameters=PARAMETERS,
    )
    assert list(samples) == order
    for name, mean in zip(order, means):
        assert float(np.mean(samples[name])) == pytest.approx(mean, abs=0.001)


def test_init_runs_give_one_loss_and_one_prior_per_candidate():
    losses, priors, matrix = candidates(box_initializer())

    assert len(losses) == 4
    assert np.all(np.isfinite(np.asarray(losses, dtype=np.float64)))
    for i, prior_model in enumerate(priors):
        for name in NAMES:
            np.testing.assert_allclose(prior_model.init_priors[name], matrix[name][i])


def test_a_candidate_whose_draws_overflow_gets_a_nan_loss(monkeypatch):
    """A quantile query hides an overflow, so the draws decide, not the loss"""
    losses, *_ = candidates(box_initializer(), overflow_model)
    assert np.all(np.isnan(np.asarray(losses, dtype=np.float64)))

    # without the check, the loss of the same candidates is finite
    monkeypatch.setattr(el.models, "all_finite", lambda quantities: True)
    losses, *_ = candidates(box_initializer(), overflow_model)
    assert np.all(np.isfinite(np.asarray(losses, dtype=np.float64)))


def test_a_warmed_candidate_whose_draws_overflow_gets_a_nan_loss():
    initializer = box_initializer(iterations=2, warmup_epochs=2)
    losses, *_ = candidates(initializer, overflow_model)
    assert np.all(np.isnan(np.asarray(losses, dtype=np.float64)))


def test_warmup_epochs_change_the_candidate_loss():
    at_start, *_ = candidates(box_initializer())
    warmed, *_ = candidates(box_initializer(warmup_epochs=5))
    assert float(np.squeeze(warmed[0])) != pytest.approx(float(np.squeeze(at_start[0])))


def test_a_warmed_candidate_keeps_its_trained_values():
    """The returned values are those that the score describes"""
    initializer = box_initializer(iterations=2, warmup_epochs=5)
    _, models, drawn = candidates(initializer)
    _, untrained, _ = candidates(box_initializer(iterations=2))

    for i, prior_model in enumerate(models):
        _, results = sgd_training(
            expert_elicited_statistics=expert_data(),
            prior_model_init=untrained[i],
            trainer=trainer(epochs=5),
            optimizer=dict(optimizer=optax.adam(0.1)),
            model=model,
            targets=TARGETS,
            parameters=PARAMETERS,
            seed=i + 1,
            progress=0,
        )
        for name in NAMES:
            value = float(prior_model.init_priors[name])
            assert value == pytest.approx(float(results["learned_weights"][name]))
            assert value != pytest.approx(float(drawn[name][i]))


def exact_initializer():
    return el.initializer(
        method=None,
        distribution=None,
        iterations=None,
        hyperparams={"mu0": 1.0, "sigma0": 0.3, "sigma1": 0.5},
    )


def test_exact_values_are_on_the_constrained_scale():
    initializer = exact_initializer()
    result = resolve_init_method(initializer).propose(
        expert_elicited_statistics=expert_data(),
        initializer=initializer,
        parameters=PARAMETERS,
        trainer=trainer(),
        optimizer=dict(optimizer=optax.adam(0.1)),
        model=model,
        targets=TARGETS,
        network=None,
        expert=EXPERT,
        seed=0,
        progress=0,
    )

    values = hyperparameter_values(result.prior_model.init_priors, PARAMETERS)
    expected = {"mu0": 1.0, "sigma0": 0.3, "sigma1": 0.5}
    assert {k: float(v) for k, v in values.items()} == pytest.approx(expected)


def build(prior, **exact):
    def one_model(b, *, key):
        return dict(y=b)

    return el.Elicit(
        one_model,
        [el.quantiles("y", probs=(0.5,))],
        {"b": prior},
        optimizer="adam",
        initializer=el.initializer(hyperparams=exact),
        verbose=False,
    )


def test_exact_values_need_every_hyperparameter():
    with pytest.raises(ValueError, match=r"no initial value.*\['s'\]"):
        build(el.prior(dist.Normal, loc="m", scale="s"), m=0.0)


@pytest.mark.parametrize("value", [[0.2], jnp.array([0.2, 0.5])], ids=["list", "array"])
@pytest.mark.parametrize(
    "prior",
    [
        el.prior(dist.Normal, loc="h", scale=1.0),
        el.prior(dist.Delta, v=el.hyper("h", lower=0.0, upper=1.0)),
    ],
    ids=["normal", "point mass"],
)
def test_an_exact_value_is_one_number(prior, value):
    with pytest.raises(ValueError, match=r"\['h'\].*one number"):
        build(prior, h=value)


UNSUPPORTED = {
    "vector": el.prior(
        dist.Dirichlet, concentration=el.hyper("h", vtype="array", dim=3)
    ),
    "covariance as a type": el.prior(
        dist.MultivariateNormal,
        loc=0.0,
        scale_tril=el.hyper("h", vtype="cov2tril", dim=3),
    ),
    "covariance as a name": el.prior(
        dist.MultivariateNormal, loc=jnp.zeros(3), covariance_matrix="h"
    ),
}


@pytest.mark.parametrize("prior", UNSUPPORTED.values(), ids=list(UNSUPPORTED))
def test_elicit_rejects_a_vector_or_matrix_hyperparameter(prior):
    with pytest.raises(ValueError, match=r"\['h'\].*vectors or matrices"):
        build(prior, h=1.0)


def test_elicit_accepts_a_bounded_point_mass():
    """NumPyro raises for the event dimension of the value of a Delta"""
    prior = el.prior(dist.Delta, v=el.hyper("v", lower=0.0, upper=1.0))
    eliobj = build(prior, v=0.5)
    assert [hyp["name"] for hyp in eliobj.parameters[0]["hyperparams"].values()] == [
        "v"
    ]


def test_the_dry_run_slice_of_exact_values_is_on_the_constrained_scale():
    initializer = exact_initializer()
    raw = resolve_init_method(initializer).dry_run_slice(
        initializer, PARAMETERS, trainer()
    )
    values = hyperparameter_values(raw, PARAMETERS)
    assert float(values["sigma0"]) == pytest.approx(0.3)


def run_warm_start(max_evals, data=None, mean=2.0):
    return warm_start(
        expert_elicited_statistics={} if data is None else data,
        parameters=PARAMETERS,
        trainer=trainer(),
        model=model,
        targets=TARGETS,
        expert=EXPERT,
        distribution=el.initializers.uniform(radius=1.0, mean=mean),
        max_evals=max_evals,
        seed=0,
    )


def failing_scorer(calls):
    def build(**kwargs):
        def scorer(hyperparams):
            calls.append(1)
            return search.PENALTY * 1.5

        return scorer

    return build


def test_warm_start_spends_the_budget(monkeypatch):
    """Nelder-Mead converges early, so the search restarts until the budget ends"""
    calls: list = []
    monkeypatch.setattr(search, "compile_score", failing_scorer(calls))
    run_warm_start(max_evals=120)
    assert len(calls) >= 120


def test_warm_start_falls_back_when_every_point_fails(monkeypatch, caplog):
    """A point that failed is never returned as a start value"""
    monkeypatch.setattr(search, "compile_score", failing_scorer([]))
    with caplog.at_level("WARNING"):
        hyperparams = run_warm_start(max_evals=30)
    assert set(hyperparams.values()) == {2.0}
    assert "every evaluated point failed" in caplog.text


def test_warm_start_returns_one_finite_value_per_hyperparameter():
    hyperparams = run_warm_start(max_evals=20, data=expert_data(), mean=0.0)
    assert list(hyperparams) == NAMES
    assert all(np.isfinite(v) for v in hyperparams.values())


def test_cmaes_is_a_registered_initialization_method():
    method = get_init_method("cmaes")
    assert isinstance(method, el.initializers.cmaes.CmaEs)
    assert method.default_iterations == 500


def test_the_cmaes_start_skips_its_search_only_before_a_cmaes_training():
    method = resolve_init_method(el.initializer(method="cmaes", distribution=BOX))
    # the training runs the same search, so one search is enough
    assert method.skips_search(dict(optimizer=cmaes.CMAES))
    # a gradient training is a different search, so the start value is needed
    assert not method.skips_search(dict(optimizer=optax.adam(0.1)))


def test_box_step_size_reads_the_radius_of_the_box():
    box = el.initializers.uniform(radius=4.0, mean=0.0)
    cmaes_init = el.initializer(method="cmaes", distribution=box)

    sigma0 = cmaes.box_step_size(
        resolve_init_method(cmaes_init), cmaes_init, PARAMETERS
    )
    assert sigma0 == {name: 2.0 for name in NAMES}

    # a method that keeps its own search hands no box to the training
    sobol_init = el.initializer(method="sobol", distribution=box)
    other = cmaes.box_step_size(resolve_init_method(sobol_init), sobol_init, PARAMETERS)
    assert other == cmaes.DEFAULT_SIGMA0


def test_warmup_epochs_default_to_zero():
    """A candidate is scored at epoch 0 unless warmup_epochs is set"""
    assert box_initializer()["warmup_epochs"] == 0
    assert box_initializer(warmup_epochs=3)["warmup_epochs"] == 3


def test_initializer_rejects_an_unknown_method_name():
    with pytest.raises(ValueError, match="warmstart"):
        el.initializer(method="nelder", iterations=8, distribution=BOX)


@pytest.mark.parametrize("method", ["cmaes", "warmstart"])
def test_a_search_start_keeps_its_values_on_the_unconstrained_scale(method):
    """The box and the search are unconstrained; no second transform applies"""
    initializer = el.initializer(method=method, iterations=4, distribution=BOX)
    # a CMA-ES training skips the search of a CMA-ES start: it reads the box
    optimizer = dict(optimizer=cmaes.CMAES if method == "cmaes" else optax.adam(0.1))
    result = resolve_init_method(initializer).propose(
        expert_elicited_statistics=expert_data(),
        initializer=initializer,
        parameters=PARAMETERS,
        trainer=trainer(),
        optimizer=optimizer,
        model=model,
        targets=TARGETS,
        network=None,
        expert=EXPERT,
        seed=0,
        progress=0,
    )
    raw = result.prior_model.init_priors
    assert all(np.isfinite(float(value)) for value in raw.values())
    if method == "cmaes":
        # the centre of the box, 0, stays 0 on the unconstrained scale
        assert all(float(value) == 0.0 for value in raw.values())
