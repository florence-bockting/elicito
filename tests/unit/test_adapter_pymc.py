import warnings

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import optax
import pytest

import elicito as el
from elicito import exceptions
from elicito._checks import check_model
from elicito.adapter import pymc as adapter_pymc
from elicito.adapter._pytensor import translate
from elicito.fit import Fit

pm = pytest.importorskip("pymc")

KEY = jax.random.key(1)


def _draws(generator, n, priors):
    """n draws of the generative model, each with its own key"""
    keys = jax.random.split(KEY, n)
    return jax.vmap(lambda k: generator(**priors, key=k))(keys)


@pytest.fixture
def toy_model():
    """the linear regression of the tutorial getting-started-param"""
    x = np.array([0.5, 1.0, 1.5])
    with pm.Model() as m:
        mu0, sigma0 = pm.Data("mu0", 0.0), pm.Data("sigma0", 1.0)
        mu1, sigma1 = pm.Data("mu1", 0.0), pm.Data("sigma1", 1.0)
        sigma2 = pm.Data("sigma2", 1.0)
        beta0 = pm.Normal("beta0", mu0, sigma0)
        beta1 = pm.Normal("beta1", mu1, sigma1)
        sigma = pm.HalfNormal("sigma", sigma2)
        epred = pm.Deterministic("epred", beta0 + beta1 * x)
        pm.Normal("ypred", epred, sigma, observed=np.zeros(3))
    return m


def test_parameters_match_the_tutorial(toy_model):
    params = adapter_pymc.parameters(toy_model)
    assert list(params) == ["beta0", "beta1", "sigma"]
    assert [p["family"] for p in params.values()] == [
        dist.Normal,
        dist.Normal,
        dist.HalfNormal,
    ]
    names = [h["name"] for p in params.values() for h in p["hyperparams"].values()]
    assert names == ["mu0", "sigma0", "mu1", "sigma1", "sigma2"]


def test_parameters_take_the_constraints_of_el_prior(toy_model):
    params = adapter_pymc.parameters(toy_model)
    expected = el.prior(dist.Normal, loc="mu0", scale="sigma0")["hyperparams"]
    got = params["beta0"]["hyperparams"]
    assert {k: h["constraint_name"] for k, h in got.items()} == {
        k: h["constraint_name"] for k, h in expected.items()
    }


def test_unsupported_family_raises():
    with pm.Model() as m:
        pm.Laplace("l", mu=pm.Data("mu", 0.0), b=pm.Data("b", 1.0))
    with pytest.raises(NotImplementedError, match="LaplaceRV"):
        adapter_pymc.parameters(m)


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda a, b: pm.Gamma("x", alpha=a, beta=b), id="Gamma"),
        pytest.param(lambda a, b: pm.Beta("x", alpha=a, beta=b), id="Beta"),
        pytest.param(lambda a, b: pm.Uniform("x", lower=a, upper=b), id="Uniform"),
    ],
)
def test_family_matches_pymc(build):
    """the NumPyro family with the pm.Data values has the mean of the PyMC prior"""
    with pm.Model() as m:
        build(pm.Data("a", 2.0), pm.Data("b", 5.0))
    [p] = adapter_pymc.parameters(m).values()
    kwargs = {k: m[h["name"]].get_value() for k, h in p["hyperparams"].items()}
    pm_mean = pm.draw(m["x"], draws=20_000, random_seed=1).mean()
    np.testing.assert_allclose(float(p["family"](**kwargs).mean), pm_mean, rtol=0.02)


def test_constant_hyperparameter_raises():
    with pm.Model() as m:
        pm.Normal("b", mu=0.0, sigma=pm.Data("s", 1.0))
    with pytest.raises(TypeError, match="pm.Data"):
        adapter_pymc.parameters(m)


def test_shared_hyperparameter():
    with pm.Model() as m:
        s = pm.Data("s", 1.0)
        pm.Normal("b0", pm.Data("mu0", 0.0), s)
        pm.Normal("b1", pm.Data("mu1", 0.0), s)
    params = adapter_pymc.parameters(m)
    assert params["b0"]["hyperparams"]["scale"]["shared"]
    assert params["b1"]["hyperparams"]["scale"]["shared"]
    assert not params["b0"]["hyperparams"]["loc"]["shared"]


@pytest.fixture
def hierarchical_model():
    """a prior mu, a latent theta of shape 4, and an observed y"""
    with pm.Model() as m:
        mu = pm.Normal("mu", pm.Data("mu0", 0.0), pm.Data("sigma0", 1.0))
        theta = pm.Normal("theta", mu, 1.0, shape=4)
        pm.Normal("y", theta, 0.5, observed=np.zeros(4))
    return m


def test_latent_rv_is_not_a_parameter(hierarchical_model):
    params = adapter_pymc.parameters(hierarchical_model)
    assert list(params) == ["mu"]


def test_latent_rv_with_a_pm_data_input_raises():
    with pm.Model() as m:
        mu = pm.Normal("mu", pm.Data("mu0", 0.0), pm.Data("sigma0", 1.0))
        pm.Normal("theta", mu, pm.Data("tau", 1.0))
    with pytest.raises(TypeError, match="pm.Data"):
        adapter_pymc.parameters(m)


def test_vector_prior_becomes_scalar_parameters():
    with pm.Model() as m:
        pm.Normal("b", pm.Data("mu", 0.0), pm.Data("s", 1.0), shape=3)
    params = adapter_pymc.parameters(m)
    assert list(params) == ["b[0]", "b[1]", "b[2]"]
    assert all(h["shared"] for p in params.values() for h in p["hyperparams"].values())


def test_vector_prior_with_a_fixed_input():
    with pm.Model() as m:
        pm.HalfNormal("s", pm.Data("sigma", 1.0), shape=2)
    params = adapter_pymc.parameters(m)
    assert [p["family"] for p in params.values()] == [dist.HalfNormal, dist.HalfNormal]


def test_vector_hyperparameter_raises():
    with pm.Model() as m:
        pm.Normal("b", pm.Data("mu", np.zeros(3)), pm.Data("s", 1.0))
    with pytest.raises(TypeError, match="scalar"):
        adapter_pymc.parameters(m)


def test_model_puts_the_columns_back_into_a_vector_prior():
    with pm.Model() as m:
        a = pm.Normal("a", pm.Data("mu_a", 0.0), pm.Data("s_a", 1.0))
        b = pm.Normal("b", pm.Data("mu_b", 0.0), pm.Data("s_b", 1.0), shape=2)
        pm.Deterministic("e", a + b * np.array([1.0, 10.0]))
    out = adapter_pymc.model(m)()(**{"a": 1.0, "b[0]": 2.0, "b[1]": 3.0}, key=KEY)
    np.testing.assert_allclose(out["e"], [3.0, 31.0])


def test_model_samples_a_latent_rv(hierarchical_model):
    out = _draws(adapter_pymc.model(hierarchical_model)(), 100_000, {"mu": 3.0})
    assert out["y"].shape == (100_000, 4)
    assert abs(float(out["y"].mean()) - 3.0) < 0.05
    assert abs(float(out["y"].std()) - np.sqrt(1.25)) < 0.05


def test_model_passes_check_model(toy_model):
    names = list(adapter_pymc.parameters(toy_model))
    check_model(adapter_pymc.model(toy_model)(), names)


def test_model_computes_epred(toy_model):
    out = adapter_pymc.model(toy_model)()(beta0=1.0, beta1=2.0, sigma=1.0, key=KEY)
    assert set(out) == {"ypred", "epred"}
    assert out["epred"].shape == (3,)
    np.testing.assert_allclose(out["epred"], [2.0, 3.0, 4.0])


def test_model_same_key_same_ypred(toy_model):
    gen = adapter_pymc.model(toy_model)()
    priors = dict(beta0=1.0, beta1=2.0, sigma=1.0)
    np.testing.assert_array_equal(
        gen(**priors, key=KEY)["ypred"], gen(**priors, key=KEY)["ypred"]
    )


def test_model_ypred_moments(toy_model):
    priors = dict(beta0=0.0, beta1=0.0, sigma=2.0)
    out = _draws(adapter_pymc.model(toy_model)(), 100_000, priors)
    assert abs(float(out["ypred"].mean())) < 0.05
    assert abs(float(out["ypred"].std()) - 2.0) < 0.05


def test_model_unsupported_op_raises():
    with pm.Model() as m:
        b = pm.Normal("b", pm.Data("mu", 0.0), pm.Data("s", 1.0))
        pm.Deterministic("e", pm.math.cos(b))
    with pytest.raises(NotImplementedError, match="Cos"):
        adapter_pymc.model(m)


def test_model_draws_a_latent_rv_once_per_sample():
    """z has no pm.Data input and no batched input"""
    with pm.Model() as m:
        mu = pm.Normal("mu", pm.Data("m0", 0.0), pm.Data("s0", 1.0))
        z = pm.Normal("z", 0.0, 1.0, shape=2)
        pm.Deterministic("e", mu + z)
    out = _draws(adapter_pymc.model(m)(), 10_000, {"mu": 0.0})
    assert out["e"].shape == (10_000, 2)
    assert abs(float(out["e"].std()) - 1.0) < 0.05


N = 20_000


@pytest.mark.parametrize(
    "make",
    [
        pytest.param(lambda: pm.Normal.dist(1.0, 2.0, size=N), id="Normal"),
        pytest.param(lambda: pm.HalfNormal.dist(2.0, size=N), id="HalfNormal"),
        pytest.param(
            lambda: pm.TruncatedNormal.dist(0.0, 1.0, lower=0.0, upper=1.0, size=N),
            id="TruncatedNormal",
        ),
        pytest.param(lambda: pm.Uniform.dist(1.0, 3.0, size=N), id="Uniform"),
        pytest.param(lambda: pm.Beta.dist(2.0, 5.0, size=N), id="Beta"),
        pytest.param(lambda: pm.Gamma.dist(2.0, 3.0, size=N), id="Gamma"),
        pytest.param(lambda: pm.Exponential.dist(2.0, size=N), id="Exponential"),
        pytest.param(lambda: pm.Bernoulli.dist(0.3, size=N), id="Bernoulli"),
        pytest.param(lambda: pm.Binomial.dist(10, 0.3, size=N), id="Binomial"),
        pytest.param(
            lambda: pm.Categorical.dist([0.2, 0.5, 0.3], size=N), id="Categorical"
        ),
    ],
)
def test_rv_matches_pymc(make):
    """the translated RV has the mean and standard deviation of pm.draw"""
    x = make()
    [value] = translate([x], [])([], KEY)
    jax_draws = np.asarray(value, dtype=float)
    pm_draws = pm.draw(x, random_seed=1).astype(float)
    se = np.sqrt((jax_draws.var() + pm_draws.var()) / N)
    assert abs(jax_draws.mean() - pm_draws.mean()) < 5 * se
    np.testing.assert_allclose(jax_draws.std(), pm_draws.std(), rtol=0.05)


@pytest.mark.parametrize(
    "make",
    [
        pytest.param(
            lambda: pm.Wishart.dist(nu=5, V=np.eye(3) * [1.0, 2.0, 3.0]), id="Wishart"
        ),
        pytest.param(
            lambda: pm.LKJCholeskyCov.dist(
                n=3, eta=4, sd_dist=pm.Exponential.dist(1.0), compute_corr=False
            ),
            id="LKJCholeskyCov",
        ),
    ],
)
def test_model_samples_a_symbolic_rv(make):
    """each element has the mean and standard deviation of pm.draw"""
    with pm.Model() as m:
        pm.Normal("mu", pm.Data("m0", 0.0), pm.Data("s0", 1.0))
        x = m.register_rv(make(), "x")
        pm.Deterministic("e", x)
    out = _draws(adapter_pymc.model(m)(), N, {"mu": 0.0})
    jax_draws = np.asarray(out["e"], dtype=float).reshape(N, -1)
    pm_draws = pm.draw(make(), draws=N, random_seed=1).reshape(N, -1)
    se = np.sqrt((jax_draws.var(0) + pm_draws.var(0)) / N)
    assert np.all(np.abs(jax_draws.mean(0) - pm_draws.mean(0)) < 5 * se + 1e-6)
    np.testing.assert_allclose(jax_draws.std(0), pm_draws.std(0), rtol=0.1, atol=1e-6)


def test_a_symbolic_rv_may_depend_on_a_free_rv():
    with pm.Model() as m:
        nu = pm.Uniform("nu", pm.Data("low", 4.0), pm.Data("high", 6.0))
        w = pm.Wishart("w", nu=nu, V=np.eye(2))
        pm.Deterministic("e", w)
    out = _draws(adapter_pymc.model(m)(), N, {"nu": 5.0})
    # the mean of a Wishart is nu times its scale matrix
    np.testing.assert_allclose(out["e"].mean(0), 5.0 * np.eye(2), atol=0.1)


def test_model_takes_the_size_of_a_pm_data_observation():
    """the size of kobs is a shape op of k"""
    with pm.Model() as m:
        q = pm.Beta("q", pm.Data("a", 2.0), pm.Data("b", 2.0))
        k = pm.Data("k", np.ones((5, 2), dtype=int))
        pm.Multinomial("kobs", p=pm.math.stack([q, 1 - q]), n=2, observed=k)
    out = _draws(adapter_pymc.model(m)(), 7, {"q": 0.5})
    assert out["kobs"].shape == (7, 5, 2)
    np.testing.assert_allclose(out["kobs"].sum(-1), 2.0)


def test_model_returns_counts_as_float():
    with pm.Model() as m:
        p = pm.Beta("p", pm.Data("a", 2.0), pm.Data("b", 2.0))
        pm.Binomial("k", n=10, p=p, observed=np.zeros(3, dtype=int))
    out = _draws(adapter_pymc.model(m)(), 50, {"p": 0.5})
    assert out["k"].dtype == jnp.float32
    assert set(np.unique(out["k"])) <= set(range(11))


def test_set_hyperparameters_writes_the_learned_values(toy_model):
    eliobj = el.Elicit(
        model=toy_model,
        targets=[
            el.quantiles(
                f"y_X{i}",
                output="ypred",
                select=i,
                probs=(0.25, 0.5, 0.75),
                loss=el.losses.MMD2(kernel="energy"),
            )
            for i in range(3)
        ],
        optimizer=optax.adam(0.1),
        seeds=(0,),
        epochs=2,
        verbose=False,
        initializer=el.initializer(
            method="sobol",
            iterations=1,
            distribution=el.initializers.uniform(radius=1.0, mean=0.0),
        ),
    )
    eliobj.fit(
        el.expert.simulator(
            ground_truth={
                "beta0": dist.Normal(5.0, 1.0),
                "beta1": dist.Normal(2.0, 1.0),
                "sigma": dist.HalfNormal(7.0),
            },
            num_samples=1_000,
        )
    )
    assert np.isfinite(eliobj.results["history_stats/loss"]["total_loss"].values).all()
    adapter_pymc.set_hyperparameters(toy_model, eliobj)

    learned = eliobj.hyperparameters()
    for name, value in learned.items():
        np.testing.assert_allclose(toy_model[name].get_value(), value, rtol=1e-6)
    # the PyMC prior now draws with the learned values
    draws = pm.draw(toy_model["beta0"], draws=20_000, random_seed=1)
    assert abs(draws.mean() - learned["mu0"]) < 5 * learned["sigma0"] / np.sqrt(20_000)


def test_elicit_reads_the_priors_of_a_pymc_model(toy_model):
    eliobj = el.Elicit(toy_model, [el.identity("y")], dry_run=False)
    expected = list(adapter_pymc.parameters(toy_model))
    assert [p["name"] for p in eliobj.parameters] == expected
    check_model(eliobj.model, expected)


def test_a_pymc_model_warns_that_it_is_experimental(toy_model):
    with pytest.warns(exceptions.ExperimentalWarning, match="PyMC"):
        el.Elicit(toy_model, [el.identity("y")], dry_run=False)


@pytest.mark.parametrize("function", [adapter_pymc.parameters, adapter_pymc.model])
def test_a_direct_call_warns_that_it_is_experimental(function, toy_model):
    with pytest.warns(exceptions.ExperimentalWarning, match="PyMC") as record:
        function(toy_model)
    # the warning points to the line of the user
    assert record[0].filename == __file__


def test_a_pymc_model_warns_once(toy_model):
    """an update builds a new eliobj, but the user knows the warning already"""
    with pytest.warns(exceptions.ExperimentalWarning) as record:
        eliobj = el.Elicit(toy_model, [el.identity("y")], dry_run=False)
    experimental = [
        w for w in record if issubclass(w.category, exceptions.ExperimentalWarning)
    ]
    assert len(experimental) == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error", exceptions.ExperimentalWarning)
        eliobj.update(epochs=2)


def test_a_callable_model_gives_no_experimental_warning():
    params = {"beta0": el.prior(dist.Normal, loc="mu0", scale="sigma0")}
    with warnings.catch_warnings():
        warnings.simplefilter("error", exceptions.ExperimentalWarning)
        el.Elicit(
            lambda beta0, *, key: dict(y=beta0),
            [el.identity("y")],
            params,
            dry_run=False,
        )


def test_a_given_dict_of_priors_replaces_the_priors(toy_model):
    given = {"beta0": el.prior(dist.Normal, loc="mu0", scale="sigma0")}
    eliobj = el.Elicit(toy_model, [el.identity("y")], given, dry_run=False)
    assert [p["name"] for p in eliobj.parameters] == ["beta0"]


@pytest.fixture
def coords_model():
    """a PyMC model whose output has a dim with coords"""
    x = np.array([0.5, 1.0, 1.5])
    with pm.Model(coords={"x": x}) as m:
        beta0 = pm.Normal("beta0", pm.Data("mu0", 0.0), pm.Data("sigma0", 1.0))
        pm.Deterministic("epred", beta0 * x, dims="x")
    return m


def test_translated_model_carries_the_dims(coords_model):
    generator = adapter_pymc.model(coords_model)()
    ((dim, labels),) = generator.dims["epred"]
    assert dim == "x"
    assert list(labels) == [0.5, 1.0, 1.5]


def test_select_with_coords_picks_one_column(coords_model):
    target = el.identity("e1", output="epred", select={"x": 1.0})
    eliobj = el.Elicit(coords_model, [target], dry_run=False)
    assert eliobj.targets[0]["select"] == (slice(None), slice(None), 1)
    sims = {"epred": jnp.arange(6.0).reshape(1, 2, 3)}
    out = el.targets.computation_target_quantities(sims, None, eliobj.targets)
    np.testing.assert_array_equal(out["e1"], [[1.0, 4.0]])


def test_model_pickles_for_the_parallel_workers(toy_model):
    # PyMC gives each named variable a bound partial (str_repr); the loky
    # pickler of joblib cannot reduce it
    from joblib.externals.loky.backend.reduction import dumps

    dumps(adapter_pymc.model(toy_model)())


def _fit_two_seeds(model):
    eliobj = el.Elicit(
        model=model,
        targets=[el.quantiles("ypred", probs=(0.25, 0.5, 0.75))],
        seeds=(1, 2),
        epochs=2,
        verbose=False,
    )
    return eliobj.fit(
        el.expert.simulator(
            ground_truth={
                "beta0": dist.Normal(5.0, 1.0),
                "beta1": dist.Normal(2.0, 1.0),
                "sigma": dist.HalfNormal(7.0),
            },
            num_samples=1_000,
        )
    )


def test_fit_with_several_seeds(toy_model):
    fit = _fit_two_seeds(toy_model)
    loss = fit.results["history_stats/loss"]["total_loss"].values
    assert np.isfinite(loss).all()


def test_set_hyperparameters_writes_the_best_replication(toy_model, monkeypatch):
    fit = _fit_two_seeds(toy_model)
    # the best replication must not be the first one
    monkeypatch.setattr(Fit, "best", lambda self: 1)
    learned = [fit.hyperparameters(i) for i in range(2)]
    assert learned[0]["mu0"] != pytest.approx(learned[1]["mu0"])

    def written(fitted, **kwargs):
        pm.set_data({name: 0.5 for name in learned[0]}, model=toy_model)
        adapter_pymc.set_hyperparameters(toy_model, fitted, **kwargs)
        return {name: float(toy_model[name].get_value()) for name in learned[0]}

    for fitted in (fit, fit.eliobj):
        assert written(fitted) == pytest.approx(learned[1])
        assert written(fitted, replication="best") == pytest.approx(learned[1])
        assert written(fitted, replication=0) == pytest.approx(learned[0])


def test_set_hyperparameters_of_an_unfitted_eliobj_raises(toy_model):
    eliobj = el.Elicit(toy_model, [el.identity("ypred")], dry_run=False)
    with pytest.raises(AttributeError, match="No results found"):
        adapter_pymc.set_hyperparameters(toy_model, eliobj)
