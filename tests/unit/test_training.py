"""
Unittests for the training: gradient descent, CMA-ES and the search helpers
"""

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import optax
import pytest

import elicito as el
from elicito import _settings
from elicito.losses import spread_penalty
from elicito.optimizers import cmaes, search, sgd
from elicito.optimizers.sgd import (
    MAX_SKIPPED_STEPS,
    _apply_or_skip,
    _halve_learning_rate,
    _with_scale,
    sgd_training,
)
from elicito.parameters._base import hyperparameter_values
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
DEEP_PARAMETERS = _name_priors({"beta0": el.prior(), "sigma": el.prior(lower=0.0)})
TARGETS = [el.quantiles("ypred", probs=(0.1, 0.25, 0.5, 0.75, 0.9))]
EXPERT = el.expert.simulator(
    {"beta0": dist.Normal(3.0, 0.5), "sigma": dist.HalfNormal(1.0)},
    num_samples=10_000,
)
START = {"mu0": 0.0, "sigma0": 0.0, "sigma1": 0.0}


def model(beta0, sigma, *, key):
    return dict(ypred=dist.Normal(beta0 + X, sigma).sample(key))


def trainer(epochs, network=None, penalty=None):
    settings = _settings.trainer(
        network=network,
        seeds=(0,),
        epochs=epochs,
        B=16,
        num_samples=100,
        kappa=0.0,
        verbose=False,
    )
    settings["penalty"] = penalty
    return settings


def expert_data():
    data, _ = get_expert_data(
        trainer(1), model, TARGETS, EXPERT, PARAMETERS, None, seed=0
    )
    return data


def prior(train, parameters=PARAMETERS, network=None):
    return Priors(
        ground_truth=False,
        init_matrix_slice=None if network else START,
        trainer=train,
        parameters=parameters,
        network=network,
        expert=None,
        seed=0,
    )


def run_sgd(epochs=50, penalty=None, optimizer=None):
    train = trainer(epochs, penalty=penalty)
    return sgd_training(
        expert_data(),
        prior(train),
        train,
        dict(optimizer=optimizer or optax.adam(0.1)),
        model,
        TARGETS,
        PARAMETERS,
        seed=0,
        progress=0,
    )


def run_cmaes(epochs=40, penalty=None, sigma0=0.5, restarts=None):
    train = trainer(epochs, penalty=penalty)
    settings = dict(optimizer=cmaes.CMAES, sigma0=sigma0, popsize=4)
    if restarts is not None:
        settings["restarts"] = restarts
    return cmaes.cma_training(
        expert_data(),
        prior(train),
        train,
        settings,
        model,
        TARGETS,
        PARAMETERS,
        seed=0,
        progress=0,
    )


def losses(history):
    return [float(jnp.squeeze(v)) for v in history["loss"]]


def pull_mu0(hyper):
    """A large term that pulls mu0 to -10, against the fit (true mu0 is 3)"""
    return 100.0 * (hyper["mu0"] + 10.0) ** 2


def first_update(optimizer, state=None):
    """Update of a gradient of 1, from a fresh or a given state"""
    params = jnp.array(0.0)
    state = optimizer.init(params) if state is None else state
    updates, _ = optimizer.update(jnp.array(1.0), state, params)
    return float(updates)


def test_sgd_lowers_the_loss():
    history, _ = run_sgd()
    assert len(history["loss"]) == 50
    assert losses(history)[-1] < losses(history)[0]


def test_sgd_lowers_the_loss_of_a_deep_prior():
    network = el.flow(num_layers=2, width=16, depth=1)
    train = trainer(30, network=network)
    history, _ = sgd_training(
        expert_data(),
        prior(train, DEEP_PARAMETERS, network),
        train,
        dict(optimizer=optax.adam(0.01)),
        model,
        TARGETS,
        DEEP_PARAMETERS,
        seed=0,
        progress=0,
    )
    assert losses(history)[-1] < losses(history)[0]


def test_sgd_skips_every_step_of_a_nan_loss_and_stops():
    history, results = run_sgd(penalty=lambda hyper: jnp.nan)

    assert len(history["loss"]) == MAX_SKIPPED_STEPS
    # no step was applied, so the values are still the start values
    for weight in results["learned_weights"].values():
        np.testing.assert_array_equal(weight, 0.0)


@pytest.mark.parametrize(
    "learning_rate", [0.1, optax.exponential_decay(0.1, 100, 0.5)], ids=str
)
def test_a_halved_scale_halves_the_update(learning_rate):
    optimizer = _with_scale(optax.adam(learning_rate))
    state = optimizer.init(jnp.array(0.0))

    assert first_update(optimizer, state) == pytest.approx(-0.1, rel=1e-5)
    halved = _halve_learning_rate(state)
    assert first_update(optimizer, halved) == pytest.approx(-0.05, rel=1e-5)


def one_step(step_ok):
    """One update of a gradient of 1, kept or skipped inside a compiled call"""
    optimizer = _with_scale(optax.adam(0.1))
    values = jnp.array(0.0)
    state = optimizer.init(values)

    @jax.jit
    def step(ok, values, state):
        updates, new_state = optimizer.update(jnp.array(1.0), state, values)
        new_values = optax.apply_updates(values, updates)
        return _apply_or_skip(ok, new_values, values, new_state, state)

    return optimizer, step(jnp.array(step_ok), values, state)


def test_a_failed_step_keeps_the_values_and_halves_the_scale():
    optimizer, (values, state) = one_step(False)

    assert float(values) == 0.0
    # the old state with the scale halved: a fresh first update of -0.05
    assert first_update(optimizer, state) == pytest.approx(-0.05, rel=1e-5)


def test_a_finite_step_applies_the_update():
    optimizer, (values, state) = one_step(True)

    assert float(values) == pytest.approx(-0.1, rel=1e-5)
    # the scale is not halved: Adam's second update of the same gradient,
    # -0.1 up to float32 and Adam's eps
    assert first_update(optimizer, state) == pytest.approx(-0.1, rel=1e-4)


def test_the_same_seed_gives_the_same_loss_history():
    assert losses(run_sgd(epochs=5)[0]) == losses(run_sgd(epochs=5)[0])


def test_sgd_adds_the_penalty():
    free, _ = run_sgd(epochs=20)
    pulled, _ = run_sgd(epochs=20, penalty=pull_mu0)
    assert pulled["hyperparameter"]["mu0"][-1] < free["hyperparameter"]["mu0"][-1]


def run_deep(epochs):
    network = el.flow(num_layers=2, width=16, depth=1)
    train = trainer(epochs, network=network)
    return sgd_training(
        expert_data(),
        prior(train, DEEP_PARAMETERS, network),
        train,
        dict(optimizer=optax.adam(0.01)),
        model,
        TARGETS,
        DEEP_PARAMETERS,
        seed=0,
        progress=0,
    )


def test_the_history_does_not_depend_on_the_chunk_size(monkeypatch):
    monkeypatch.setattr(sgd, "CHUNK_EPOCHS", 1)
    one, _ = run_sgd(epochs=10)
    monkeypatch.setattr(sgd, "CHUNK_EPOCHS", 4)
    four, _ = run_sgd(epochs=10)

    assert losses(four) == pytest.approx(losses(one), rel=1e-6)
    assert four["hyperparameter"]["mu0"] == pytest.approx(
        one["hyperparameter"]["mu0"], rel=1e-6
    )


def test_a_stop_in_the_middle_of_a_chunk_cuts_the_history(monkeypatch):
    # chunks of 4: the fifth failed step is the first epoch of the second chunk
    monkeypatch.setattr(sgd, "CHUNK_EPOCHS", 4)
    history, results = run_sgd(penalty=lambda hyper: jnp.nan)

    assert len(history["loss"]) == MAX_SKIPPED_STEPS
    assert len(history["hyperparameter"]["mu0"]) == 1 + MAX_SKIPPED_STEPS
    for weight in results["learned_weights"].values():
        np.testing.assert_array_equal(weight, 0.0)


def test_a_last_shorter_chunk_gives_one_point_per_epoch(monkeypatch):
    monkeypatch.setattr(sgd, "CHUNK_EPOCHS", 4)
    history, _ = run_sgd(epochs=10)

    assert len(history["loss"]) == len(history["time"]) == 10
    assert len(history["hyperparameter"]["mu0"]) == 1 + 10
    assert len(history["hyperparameter_gradient"]) == 10


def test_the_deep_history_has_one_entry_per_epoch(monkeypatch):
    monkeypatch.setattr(sgd, "CHUNK_EPOCHS", 4)
    history, _ = run_deep(6)

    assert len(history["loss"]) == 6
    assert len(history["hyperparameter"]["means"]) == 6
    assert history["hyperparameter"]["stds"][0].shape == (2,)


def test_the_results_describe_the_returned_values():
    train = trainer(10)
    _, results = run_sgd(epochs=10)
    learned = Priors(
        ground_truth=False,
        init_matrix_slice=results["learned_weights"],
        trainer=train,
        parameters=PARAMETERS,
        network=None,
        expert=None,
        seed=0,
    )
    _, output = search.evaluate(
        prior_model=learned,
        expert_elicited_statistics=expert_data(),
        model=model,
        targets=TARGETS,
        seed=0,
    )

    for name, value in output["elicited_statistics"].items():
        np.testing.assert_allclose(
            results["elicited_statistics"][name], value, rtol=1e-5
        )


def test_cma_training_lowers_the_loss():
    history, _ = run_cmaes()
    assert losses(history)[-1] < losses(history)[0]


def test_cma_training_records_one_point_per_generation():
    history, _ = run_cmaes(epochs=12)
    # 12 evaluations in generations of 4
    assert len(history["loss"]) == 3
    assert len(history["hyperparameter"]["mu0"]) == 1 + 3


def test_cma_training_spends_the_budget(monkeypatch):
    calls = count_evaluations(monkeypatch)
    run_cmaes(epochs=12)

    # the budget, plus the final evaluation of the best point
    assert len(calls) == 12 + 1


def test_cma_training_accepts_a_step_size_per_hyperparameter():
    history, _ = run_cmaes(epochs=12, sigma0=dict(mu0=0.1, sigma1=1.0))
    assert np.all(np.isfinite(losses(history)))


def test_cma_training_adds_the_penalty():
    free, _ = run_cmaes()
    pulled, _ = run_cmaes(penalty=pull_mu0)
    assert pulled["hyperparameter"]["mu0"][-1] < free["hyperparameter"]["mu0"][-1]


def record_runs(monkeypatch):
    """Stall every run after 2 generations, and record each run's start"""
    monkeypatch.setattr(cmaes, "STALL_GENERATIONS", 2)
    monkeypatch.setattr(cmaes, "STALL_GAIN", 10.0)
    runs = []
    original = cmaes.cma.CMAEvolutionStrategy

    def recorded(x0, sigma0, options):
        strategy = original(x0, sigma0, options)
        runs.append(dict(x0=list(x0), sigma0=sigma0, popsize=strategy.popsize))
        return strategy

    monkeypatch.setattr(cmaes.cma, "CMAEvolutionStrategy", recorded)
    return runs


def count_evaluations(monkeypatch):
    """Count each scored candidate, batched or single, but no padding"""
    calls = []
    original = search.evaluate
    original_batch = search.score_candidates

    def counted(**kwargs):
        calls.append(1)
        return original(**kwargs)

    def counted_batch(batch, candidates, size, kappa=0.0):
        calls.extend([1] * len(candidates))
        return original_batch(batch, candidates, size, kappa)

    monkeypatch.setattr(search, "evaluate", counted)
    monkeypatch.setattr(search, "score_candidates", counted_batch)
    return calls


def test_cma_training_restarts_a_stalled_run_with_twice_the_population(monkeypatch):
    runs = record_runs(monkeypatch)
    run_cmaes(epochs=40)

    # 3 generations of 4 (12), then 3 of 8 (24); 16 does not fit into 4
    assert [run["popsize"] for run in runs] == [4, 8]
    # each restart starts at the start value, with the first step size
    assert runs[1]["x0"] == runs[0]["x0"]
    assert runs[1]["sigma0"] == runs[0]["sigma0"]


def test_cma_training_restarts_share_the_budget(monkeypatch):
    record_runs(monkeypatch)
    calls = count_evaluations(monkeypatch)
    run_cmaes(epochs=40)

    # the runs, plus the final evaluation of the best point
    assert len(calls) == 12 + 24 + 1


def test_cma_training_restart_runs_no_generation_past_the_budget(monkeypatch):
    record_runs(monkeypatch)
    calls = count_evaluations(monkeypatch)
    history, _ = run_cmaes(epochs=30)

    # 3 generations of 4 (12), then 2 of 8 (28); a third of 8 does not fit
    assert len(calls) == 12 + 16 + 1
    # one point for each 4 evaluations of the budget, rounded up
    assert len(history["loss"]) == 8


def test_cma_training_without_restarts_runs_once(monkeypatch):
    runs = record_runs(monkeypatch)
    calls = count_evaluations(monkeypatch)
    run_cmaes(epochs=40, restarts=False)

    assert [run["popsize"] for run in runs] == [4]
    assert len(calls) == 40 + 1


def test_cma_training_records_the_best_point_so_far(monkeypatch):
    record_runs(monkeypatch)
    history, _ = run_cmaes(epochs=40)
    loss = losses(history)

    # a restart starts worse than the best point, but the history does not
    assert all(later <= earlier for earlier, later in zip(loss, loss[1:]))


def test_cma_training_history_length_does_not_depend_on_restarts(monkeypatch):
    once, _ = run_cmaes(epochs=40, restarts=False)
    record_runs(monkeypatch)
    restarted, _ = run_cmaes(epochs=40)

    # replications are stacked, so their histories must have one length:
    # one point for each 4 evaluations of the budget
    assert len(restarted["loss"]) == len(once["loss"]) == 10
    assert len(restarted["hyperparameter"]["mu0"]) == 1 + 10


def test_the_compiled_evaluation_equals_the_plain_one():
    train = trainer(1)
    prior_model = prior(train)
    data = expert_data()
    plain, _ = search.evaluate(
        prior_model=prior_model,
        expert_elicited_statistics=data,
        model=model,
        targets=TARGETS,
        seed=0,
    )
    run = search.compile_evaluate(prior_model, model, TARGETS, data, 0)

    compiled, _ = search.evaluate(
        prior_model=prior_model,
        expert_elicited_statistics=data,
        model=model,
        targets=TARGETS,
        seed=0,
        run=run,
    )

    assert compiled == pytest.approx(plain, rel=1e-4)


CANDIDATES = [
    START,
    {"mu0": 1.0, "sigma0": -0.5, "sigma1": 0.3},
    {"mu0": 3.0, "sigma0": 0.2, "sigma1": -1.0},
]


def batch_setup(penalty=None):
    """Prior model, expert data, and the single and the batched scorer"""
    prior_model = prior(trainer(1))
    data = expert_data()
    run = search.compile_evaluate(prior_model, model, TARGETS, data, 0)
    batch = search.compile_batch_evaluate(
        prior_model,
        model,
        TARGETS,
        data,
        0,
        hyper_penalty=penalty,
        parameters=PARAMETERS,
    )
    return prior_model, data, run, batch


def single_scores(candidates, kappa=0.0, penalty=None):
    """Score each candidate alone, as cma_training did before the batch"""
    prior_model, data, run, _ = batch_setup(penalty)
    scores = []
    for candidate in candidates:
        values = {name: jnp.asarray(v, jnp.float32) for name, v in candidate.items()}
        value, output = search.evaluate(
            prior_model=prior_model,
            expert_elicited_statistics=data,
            model=model,
            targets=TARGETS,
            seed=0,
            run=run,
            values=values,
        )
        if value < search.PENALTY:
            if kappa:
                value += kappa * float(spread_penalty(output["prior_samples"]))
            if penalty is not None:
                value += float(penalty(hyperparameter_values(values, PARAMETERS)))
        scores.append(value)
    return scores


def batch_scores(candidates, size, kappa=0.0, penalty=None):
    *_, batch = batch_setup(penalty)
    points = search.score_candidates(batch, candidates, size, kappa)
    return [point["value"] for point in points]


def test_the_batched_scores_equal_the_single_ones():
    assert batch_scores(CANDIDATES, 3) == pytest.approx(
        single_scores(CANDIDATES), rel=1e-5
    )


def test_the_batch_scores_an_overflow_like_evaluate():
    # a scale of 1e38 overflows float32 in a share of the draws
    overflow = [{"mu0": 0.0, "sigma0": 0.0, "sigma1": 1e38}]
    (single,) = single_scores(overflow)
    (batched,) = batch_scores(overflow, 1)

    assert single > search.PENALTY
    assert batched == pytest.approx(single, rel=1e-3)


def test_the_batch_adds_the_penalties():
    expected = single_scores(CANDIDATES, kappa=0.1, penalty=pull_mu0)
    batched = batch_scores(CANDIDATES, 3, kappa=0.1, penalty=pull_mu0)

    assert batched == pytest.approx(expected, rel=1e-5)


def test_padding_returns_one_score_per_candidate():
    # chunks of 2: the second chunk holds one candidate and one copy
    padded = batch_scores(CANDIDATES, 2)

    assert len(padded) == len(CANDIDATES)
    assert padded == pytest.approx(batch_scores(CANDIDATES, 3), rel=1e-6)


def run_cma_search(max_evals=12):
    return cmaes.cma_search(
        expert_elicited_statistics=expert_data(),
        parameters=PARAMETERS,
        trainer=trainer(1),
        model=model,
        targets=TARGETS,
        expert=EXPERT,
        distribution=el.initializers.uniform(radius=1.0, mean=0.0),
        max_evals=max_evals,
        seed=0,
    )


def score_arguments():
    return dict(
        expert_elicited_statistics=expert_data(),
        parameters=PARAMETERS,
        trainer=trainer(1),
        model=model,
        targets=TARGETS,
        expert=EXPERT,
        seed=0,
    )


def test_cma_search_returns_one_finite_value_per_hyperparameter():
    hyperparams = run_cma_search()
    assert list(hyperparams) == search.hyper_names(PARAMETERS)
    assert all(np.isfinite(v) for v in hyperparams.values())


def test_the_batch_score_equals_the_single_score():
    single = search.compile_score(**score_arguments())
    batch = search.compile_batch_score(**score_arguments())

    assert batch(CANDIDATES) == pytest.approx(
        [single(candidate) for candidate in CANDIDATES], rel=1e-5
    )


def test_cma_search_gives_the_same_start_as_the_single_scorer(monkeypatch):
    batched = run_cma_search(max_evals=24)

    def one_at_a_time(**kwargs):
        single = search.compile_score(**kwargs)
        return lambda candidates: [single(c) for c in candidates]

    monkeypatch.setattr(search, "compile_batch_score", one_at_a_time)
    single = run_cma_search(max_evals=24)

    assert batched == pytest.approx(single, rel=1e-5)


def test_cma_search_falls_back_when_every_point_fails(monkeypatch, caplog):
    """A point that failed is never returned as a start value"""
    monkeypatch.setattr(
        search,
        "compile_batch_score",
        lambda **kwargs: lambda candidates: [search.PENALTY * 1.5] * len(candidates),
    )
    with caplog.at_level("WARNING"):
        hyperparams = cmaes.cma_search(
            expert_elicited_statistics={},
            parameters=PARAMETERS,
            trainer=trainer(1),
            model=model,
            targets=TARGETS,
            expert=EXPERT,
            distribution=el.initializers.uniform(radius=1.0, mean=2.0),
            max_evals=12,
            seed=0,
        )
    assert set(hyperparams.values()) == {2.0}
    assert "every evaluated point failed" in caplog.text


def test_step_size_reads_a_number():
    assert cmaes._step_size(0.3, ["mu0", "sigma0"]) == (0.3, None)


def test_step_size_orders_a_dict_like_the_variables():
    names = ["mu0", "sigma0", "mu1"]
    sigma0, stds = cmaes._step_size(dict(mu1=0.1, mu0=0.2), names)

    # the scalar is 1.0, so `CMA_stds` alone sets the step size
    assert sigma0 == 1.0
    # `sigma0` is not given, so it gets the default
    assert stds == [0.2, cmaes.DEFAULT_SIGMA0, 0.1]


def test_step_size_fills_a_missing_name_from_the_default():
    names = ["mu0", "sigma0", "mu1"]
    box = dict(mu0=3.5, sigma0=3.5, mu1=3.5)

    _, stds = cmaes._step_size(dict(mu1=0.1), names, box)

    # `mu1` is given, the other two keep the value of the box
    assert stds == [3.5, 3.5, 0.1]


def test_step_size_rejects_an_unknown_hyperparameter():
    with pytest.raises(ValueError, match="mu2"):
        cmaes._step_size(dict(mu2=0.1), ["mu0", "sigma0"])


def test_hyper_names_list_a_shared_hyperparameter_once():
    shared = el.hyper("s", shared=True)
    parameters = _name_priors(
        {
            "a": el.prior(dist.Normal, loc="m0", scale=shared),
            "b": el.prior(dist.Normal, loc="m1", scale=shared),
        }
    )
    assert search.hyper_names(parameters) == ["m0", "s", "m1"]


def test_the_trainable_values_follow_the_hyper_names():
    trainable = el.parameters.methods.get_method("parametric_prior")
    values = trainable.trainable_variables(prior(trainer(1)))
    assert search.variable_names(values) == search.hyper_names(PARAMETERS)


def test_start_vector_reads_the_box():
    names = ["mu0", "sigma0"]

    scalar_box = el.initializers.uniform(radius=1.0, mean=2.0)
    assert search.start_vector(scalar_box, names) == [2.0, 2.0]

    listed_box = el.initializers.uniform(
        radius=[1.0, 1.0], mean=[3.0, 4.0], hyper=["sigma0", "mu0"]
    )
    assert search.start_vector(listed_box, names) == [4.0, 3.0]


def test_box_vector_reads_every_entry_of_the_box():
    names = ["mu0", "sigma0"]

    scalar_box = el.initializers.uniform(radius=1.5, mean=2.0)
    assert search.box_vector(scalar_box, names, "radius") == [1.5, 1.5]

    listed_box = el.initializers.uniform(
        radius=[1.0, 2.0], mean=[3.0, 4.0], hyper=["sigma0", "mu0"]
    )
    assert search.box_vector(listed_box, names, "radius") == [2.0, 1.0]
