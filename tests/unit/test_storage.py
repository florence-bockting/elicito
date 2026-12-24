"""
Tests of saving an eliobj to a netCDF file, and loading it into a skeleton

The file holds data only. The user builds the same Elicit from code (the
skeleton); el.load puts the saved results into a copy of it.
"""

import pickle

import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import optax
import pytest
import xarray as xr

import elicito as el
from elicito.fit import Fit

X = jnp.array([-1.0, 0.0, 1.0])
ANSWERS = {"y": [0.0, 1.0, 2.0]}
HDF5_SIGNATURE = b"\x89HDF\r\n\x1a\n"


def model(beta0, sigma, *, key):
    return dict(y=dist.Normal(beta0 + X, sigma).sample(key), x=beta0 + X)


def build(  # noqa: PLR0913
    deep=False, loc="mu0", beta0=None, network=None, lower=0.0, target=None, **settings
):
    if deep:
        parameters = {"beta0": el.prior(), "sigma": el.prior(lower=lower)}
        network = network or el.flow(num_layers=2, width=8, depth=1)
        initializer = None
    else:
        parameters = {
            "beta0": beta0 or el.prior(dist.Normal, loc=loc, scale="sigma0"),
            "sigma": el.prior(dist.HalfNormal, scale="sigma1"),
        }
        initializer = el.initializer(
            "random",
            distribution=el.initializers.uniform(radius=1.0, mean=0.0),
            iterations=2,
        )
    return el.Elicit(
        model=model,
        parameters=parameters,
        targets=[target or el.quantiles("y", probs=(0.25, 0.5, 0.75))],
        optimizer=optax.adam(0.05),
        network=network,
        initializer=initializer,
        **{
            "seeds": (0,),
            "epochs": 3,
            "B": 4,
            "num_samples": 50,
            "verbose": False,
            **settings,
        },
    )


@pytest.fixture(scope="module")
def parametric():
    eliobj = build()
    eliobj.fit(ANSWERS)
    return eliobj


@pytest.fixture(scope="module")
def deep():
    eliobj = build(deep=True)
    eliobj.fit(ANSWERS)
    return eliobj


@pytest.fixture(scope="module")
def oracle():
    eliobj = build()
    eliobj.fit(
        el.expert.simulator(
            ground_truth={
                "beta0": dist.Normal(1.0, 0.5),
                "sigma": dist.HalfNormal(1.0),
            },
            num_samples=50,
        )
    )
    return eliobj


def save_and_load(eliobj, skeleton, tmp_path):
    file = str(tmp_path / "fit.nc")
    eliobj.save(file=file)
    return el.load(file, skeleton)


def assert_same_samples(loaded, original):
    for group in ("prior", "model", "target_quantity", "elicited_summary"):
        before = original.sample()[group].to_dataset()
        after = loaded.sample()[group].to_dataset()
        for name in before.data_vars:
            np.testing.assert_allclose(after[name].values, before[name].values)


# round trips


@pytest.mark.parametrize("method", ["parametric", "deep", "oracle"])
def test_a_loaded_fit_has_the_same_results(method, request, tmp_path):
    eliobj = request.getfixturevalue(method)

    loaded = save_and_load(eliobj, build(deep=method == "deep"), tmp_path)

    assert isinstance(loaded, Fit)
    xr.testing.assert_equal(loaded.eliobj.results, eliobj.results)


@pytest.mark.parametrize("method", ["parametric", "deep", "oracle"])
def test_a_loaded_fit_draws_the_same_samples(method, request, tmp_path):
    eliobj = request.getfixturevalue(method)

    loaded = save_and_load(eliobj, build(deep=method == "deep"), tmp_path)

    assert_same_samples(loaded, Fit(eliobj))


def test_sample_with_a_seed_rebuilds_the_flow_of_the_replication(deep, monkeypatch):
    """The permutations of a flow come from its build seed, not from the weights"""
    build_seeds = []
    original = el.Elicit._prior_model

    def spy(self, trainer, seed):
        build_seeds.append(seed)
        return original(self, trainer, seed)

    monkeypatch.setattr(el.Elicit, "_prior_model", spy)
    deep.sample(seed=7)

    assert build_seeds == [0]


def test_a_loaded_fit_has_the_same_hyperparameters(parametric, tmp_path):
    loaded = save_and_load(parametric, build(), tmp_path)

    assert loaded.hyperparameters() == Fit(parametric).hyperparameters()


def test_a_loaded_fit_has_the_time_of_the_fit(parametric, tmp_path):
    loaded = save_and_load(parametric, build(), tmp_path)

    assert parametric.results.attrs["fit_time"] > 0
    assert loaded.results.attrs["fit_time"] == parametric.results.attrs["fit_time"]


def test_a_loaded_fit_has_the_answers_of_the_expert(parametric, tmp_path):
    loaded = save_and_load(parametric, build(), tmp_path)

    data = loaded.eliobj.expert["data"]
    assert set(data) == set(parametric.expert["data"])
    for name, value in parametric.expert["data"].items():
        np.testing.assert_allclose(data[name], value)


def test_an_unfitted_eliobj_loads_without_results(tmp_path):
    loaded = save_and_load(build(), build(), tmp_path)

    assert isinstance(loaded, el.Elicit)
    assert not hasattr(loaded, "results")


def test_load_leaves_the_skeleton_unchanged(parametric, tmp_path):
    skeleton = build()

    loaded = save_and_load(parametric, skeleton, tmp_path)

    assert loaded.eliobj is not skeleton
    assert not hasattr(skeleton, "results")


# the file


def test_the_file_is_netcdf_and_opens_with_xarray_alone(parametric, tmp_path):
    file = tmp_path / "fit.nc"
    parametric.save(file=str(file))

    assert file.read_bytes()[:8] == HDF5_SIGNATURE
    with xr.open_datatree(file, engine="h5netcdf") as tree:
        assert "learned_weights" in tree.children
        np.testing.assert_allclose(
            tree["history_stats/loss"]["total_loss"].values,
            parametric.results["history_stats/loss"]["total_loss"].values,
        )


@pytest.mark.parametrize("file", ["fit", "fit.nc"])
def test_save_adds_the_suffix_once(parametric, monkeypatch, tmp_path, file):
    monkeypatch.chdir(tmp_path)

    parametric.save(file=file)

    assert (tmp_path / "fit.nc").is_file()
    assert not (tmp_path / "fit.nc.nc").exists()


def test_save_by_name_writes_into_the_results_folder(parametric, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)

    parametric.save(name="fit")

    seed = parametric.trainer["seed"]
    assert (tmp_path / "results" / "parametric_prior" / f"fit_{seed}.nc").is_file()


def test_save_makes_the_missing_folders(parametric, tmp_path):
    file = tmp_path / "sub" / "fit"

    parametric.save(file=str(file))

    assert file.with_suffix(".nc").is_file()


@pytest.mark.parametrize("kwargs", [{}, {"name": "a", "file": "b"}])
def test_save_takes_either_a_name_or_a_file(parametric, tmp_path, kwargs):
    with pytest.raises(AssertionError, match="Either one has to be None"):
        parametric.save(**kwargs)


def test_save_keeps_an_existing_file_without_overwrite(parametric, tmp_path):
    file = str(tmp_path / "fit.nc")
    parametric.save(file=file)

    with pytest.raises(FileExistsError, match="overwrite=True"):
        parametric.save(file=file)
    parametric.save(file=file, overwrite=True)


# checks at load


def test_load_rejects_a_skeleton_with_other_hyperparameters(parametric, tmp_path):
    with pytest.raises(ValueError, match="mu0"):
        save_and_load(parametric, build(loc="m0"), tmp_path)


def test_load_rejects_a_skeleton_with_another_family(parametric, tmp_path):
    """The weight names are the same: the family must be checked"""
    student = el.prior(dist.StudentT, df=3.0, loc="mu0", scale="sigma0")

    with pytest.raises(ValueError, match="beta0"):
        save_and_load(parametric, build(beta0=student), tmp_path)


PRIOR_PAIRS = {
    "family": (
        el.prior(dist.Normal, loc="mu0", scale="sigma0"),
        el.prior(dist.Cauchy, loc="mu0", scale="sigma0"),
    ),
    "fixed value": (
        el.prior(dist.StudentT, df=3.0, loc="mu0", scale="sigma0"),
        el.prior(dist.StudentT, df=4.0, loc="mu0", scale="sigma0"),
    ),
    "hyperparameter bounds": (
        el.prior(dist.Normal, loc="mu0", scale="sigma0"),
        el.prior(dist.Normal, loc="mu0", scale=el.hyper("sigma0", lower=1.0)),
    ),
}


@pytest.mark.parametrize("pair", PRIOR_PAIRS.values(), ids=list(PRIOR_PAIRS))
def test_load_rejects_a_skeleton_with_another_prior(pair, tmp_path):
    saved, other = pair

    with pytest.raises(ValueError, match="beta0"):
        save_and_load(build(beta0=saved), build(beta0=other), tmp_path)


def test_load_rejects_a_skeleton_with_another_flow(deep, tmp_path):
    """Another width keeps the number of weights, but not their shapes"""
    wider = el.flow(num_layers=2, width=16, depth=1)

    with pytest.raises(ValueError, match="width"):
        save_and_load(deep, build(deep=True, network=wider), tmp_path)


def test_load_rejects_a_skeleton_of_the_other_method(parametric, tmp_path):
    with pytest.raises(ValueError, match="deep_prior"):
        save_and_load(parametric, build(deep=True), tmp_path)


def test_load_warns_on_other_settings_and_keeps_the_saved_ones(parametric, tmp_path):
    with pytest.warns(UserWarning, match="epochs"):
        loaded = save_and_load(parametric, build(epochs=5), tmp_path)

    assert loaded.eliobj.settings["epochs"] == 3


PROBS = (0.25, 0.5, 0.75)
OTHER_TARGETS = {
    "name": el.quantiles("x", probs=PROBS),
    "probabilities": el.quantiles("y", probs=(0.05, 0.5, 0.95)),
    "output": el.quantiles("y", output="x", probs=PROBS),
    "callable output": el.quantiles("y", output=lambda y: y, probs=PROBS),
    "select": el.quantiles("y", select=0, probs=PROBS),
    "query": el.identity("y"),
    "weight": el.quantiles("y", probs=PROBS, weight=2.0),
}


@pytest.mark.parametrize("target", OTHER_TARGETS.values(), ids=list(OTHER_TARGETS))
def test_load_rejects_a_skeleton_with_another_target(target, parametric, tmp_path):
    """sample() computes the statistics again, from the targets of the skeleton"""
    with pytest.raises(ValueError, match="The targets"):
        save_and_load(parametric, build(target=target), tmp_path)


def test_a_fit_with_a_callable_output_and_select_loads_again(tmp_path):
    def target():
        return el.quantiles("y", output=lambda y: 2.0 * y, select=1, probs=PROBS)

    eliobj = build(target=target())
    eliobj.fit(ANSWERS)

    loaded = save_and_load(eliobj, build(target=target()), tmp_path)

    assert_same_samples(loaded, eliobj)


def test_load_rejects_a_deep_prior_with_another_bound(deep, tmp_path):
    """Both bounds use a transform of the same name"""
    with pytest.raises(ValueError, match="sigma"):
        save_and_load(deep, build(deep=True, lower=5.0), tmp_path)


def test_load_names_the_format_of_a_file_it_cannot_read(
    parametric, tmp_path, monkeypatch
):
    file = str(tmp_path / "fit.nc")
    with monkeypatch.context() as patch:
        patch.setattr("elicito._storage.STORAGE_FORMAT", 99)
        parametric.save(file=file)

    with pytest.raises(ValueError, match="format 99"):
        el.load(file, build())


def test_load_rejects_a_pickle_of_an_older_version(tmp_path):
    file = tmp_path / "old.pkl"
    with open(file, "wb") as f:
        pickle.dump(dict(model=None, parameters=[]), f)

    with pytest.raises(ValueError, match="netCDF"):
        el.load(str(file), build())
