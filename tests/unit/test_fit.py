"""
Unittest for fit.py module
"""

import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import optax
import pytest

import elicito as el
from elicito.fit import Fit, _duration, _format


def linear_model(b0, b1, *, key):
    ypred = dist.Normal(b0 + b1 * jnp.array([-1.0, 0.0, 1.0]), 1.0).sample(key)
    return dict(y0=ypred[0], y1=ypred[1], y2=ypred[2])


@pytest.fixture(scope="module")
def fit():
    eliobj = el.Elicit(
        model=linear_model,
        parameters={
            f"b{i}": el.prior(dist.Normal, loc=f"mu{i}", scale=f"sigma{i}")
            for i in range(2)
        },
        targets=[
            el.quantiles(
                f"y{i}", probs=(0.25, 0.5, 0.75), loss=el.losses.MMD2(kernel="energy")
            )
            for i in range(3)
        ],
        optimizer=optax.adam(0.1),
        seeds=(1, 2),
        epochs=2,
        verbose=False,
        B=8,
        num_samples=50,
        initializer=el.initializer(
            "random",
            distribution=el.initializers.uniform(radius=1, mean=0),
            iterations=2,
        ),
    )
    return eliobj.fit(
        {
            "y0": [-1.0, 0.0, 1.0],
            "y1": [0.0, 1.0, 2.0],
            "y2": [1.0, 2.0, 3.0],
        }
    )


def test_fit_returns_a_fit(fit):
    assert isinstance(fit, Fit)


def test_best_is_a_valid_index(fit):
    assert fit.best() in (0, 1)


def test_best_hyperparameters_are_those_of_the_best_replication(fit):
    assert fit.hyperparameters() == fit.hyperparameters(fit.best())


def test_default_sample_is_cached(fit):
    assert fit.sample() is fit.sample()


def test_sample_with_a_seed_is_not_cached(fit):
    assert fit.sample(seed=3) is not fit.sample()


def test_summary_has_one_group_per_table(fit):
    summary = fit.summary()

    assert set(summary.children) == {
        "hyperparameters",
        "priors",
        "expert_fit",
        "target_loss",
        "loss",
    }
    assert summary.attrs["reps"] == [fit.best()]


def test_summary_names_the_technique_of_each_target(fit):
    target_loss = fit.summary()["target_loss"]

    assert list(target_loss["technique"].values) == ["quantiles"] * 3
    assert "technique" in repr(fit)


def test_summary_of_all_replications_keeps_each_replication(fit):
    summary = fit.summary(replication="all")

    np.testing.assert_array_equal(summary["priors"]["replication"].values, [0, 1])
    assert "rep_sd" in summary["hyperparameters"]


def test_summary_error_is_elicited_minus_expert(fit):
    table = fit.summary()["expert_fit"].to_dataset()

    np.testing.assert_allclose(table.error, table.elicited - table.expert)


def test_repr_shows_the_summary(fit):
    text = repr(fit)

    assert text.startswith("Method: parametric_prior (2 epochs)")
    assert "Loss by target:" in text


def test_plot_lists_the_bound_plots(fit):
    assert "loss" in dir(fit.plot)


def test_unknown_plot_raises(fit):
    with pytest.raises(AttributeError, match="No plot named 'missing'"):
        fit.plot.missing()


def test_summary_holds_the_time_of_the_fit(fit):
    seconds = fit.summary().attrs["fit_time"]

    # the full fit takes at least as long as the epochs of one replication
    epochs = fit.results["history_stats/time_epoch"].sum("epoch").max()
    assert seconds >= float(epochs)
    assert "\nTime: " in repr(fit)


def test_summary_of_a_fit_without_a_stored_time_leaves_it_out(fit):
    """a file of an earlier version has no time"""
    attrs = fit.results.attrs
    stored = attrs.pop("fit_time")
    try:
        summary = fit.summary()
    finally:
        attrs["fit_time"] = stored

    assert "fit_time" not in summary.attrs
    assert "Time:" not in _format(summary)


@pytest.mark.parametrize(
    "seconds, text",
    [
        (0.04, "0.0 s"),
        (18.26, "18.3 s"),
        (59.97, "1 min 0 s"),
        (125.4, "2 min 5 s"),
        (3599.7, "1 h 0 min"),
        (7384.0, "2 h 3 min"),
    ],
)
def test_duration_uses_a_readable_unit(seconds, text):
    assert _duration(seconds) == text
