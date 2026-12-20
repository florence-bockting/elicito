"""
Unittests for utils module
"""

import numpy as np
import pytest
import xarray as xr

import elicito as el


@pytest.fixture
def fitted_eliobj():
    """Fixture providing a fitted elicit object for testing."""
    from tests.utils import eliobj as base_eliobj

    eliobj_copy = el.Elicit(
        model=base_eliobj.model,
        parameters={p["name"]: p for p in base_eliobj.parameters},
        targets=base_eliobj.targets,
        optimizer=base_eliobj.settings["optimizer"],
        seeds=(0,),
        epochs=1,
        verbose=False,
        initializer=el.initializer(
            method="sobol",
            iterations=1,
            distribution=el.initializers.uniform(radius=1.0, mean=0.0),
        ),
    )
    eliobj_copy.fit(base_eliobj.expert)
    return eliobj_copy


def test_add_derived(fitted_eliobj):
    """Test that a derived parameter is added to the prior samples."""
    draws = fitted_eliobj.sample()
    names = list(draws["prior"].data_vars)

    el.utils.add_derived(draws, total=lambda prior: prior[names[0]] + prior[names[1]])

    samples = draws["prior"].to_dataset()
    assert "total" in samples.data_vars
    np.testing.assert_allclose(
        samples["total"].values, (samples[names[0]] + samples[names[1]]).values
    )
    # the derived parameter can be selected in the plots
    assert [*names, "total"] == list(samples.data_vars)


def test_add_derived_rejects_model_parameter(fitted_eliobj):
    """Test that a derived parameter can't overwrite a model parameter."""
    draws = fitted_eliobj.sample()
    name = fitted_eliobj.parameters[0]["name"]

    with pytest.raises(ValueError, match="is a model parameter"):
        el.utils.add_derived(draws, **{name: lambda prior: prior[name]})


def test_add_derived_requires_samples():
    """Test that a tree without a prior group raises a KeyError."""
    tree = xr.DataTree(name="samples")

    with pytest.raises(KeyError, match="No 'prior' group found"):
        el.utils.add_derived(tree, total=lambda prior: prior)
