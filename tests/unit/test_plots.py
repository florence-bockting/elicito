"""
Tests for plotting functions
"""

from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

import elicito as el

matplotlib = pytest.importorskip("matplotlib")
plt = pytest.importorskip("matplotlib.pyplot")

matplotlib.use("Agg")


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


@pytest.fixture
def unfitted_eliobj():
    """Fixture providing an unfitted elicit object for testing."""
    from tests.utils import eliobj as base_eliobj

    uniform_dist = el.initializers.uniform(radius=1.0, mean=0.0)

    eliobj_copy = el.Elicit(
        model=base_eliobj.model,
        parameters={p["name"]: p for p in base_eliobj.parameters},
        targets=base_eliobj.targets,
        optimizer=base_eliobj.settings["optimizer"],
        seeds=(0,),
        epochs=2,
        initializer=el.initializer(
            method="sobol",
            iterations=2,
            distribution=uniform_dist,
        ),
    )
    return eliobj_copy


@pytest.fixture(autouse=True)
def close_plots():
    """Automatically close all matplotlib figures after each test."""
    yield
    plt.close("all")


class TestPlottingFunctions:
    """Test suite for all plotting functions."""

    def test_initialization_plot(self, fitted_eliobj):
        """Test the initialization plot function."""
        fig, axes = el.plots.initialization(fitted_eliobj)
        assert fig is not None
        assert axes.shape == (5,)
        assert axes[0].get_gridspec().get_geometry()[1] == 4
        plt.close(fig)

    def test_initialization_plot_with_custom_params(self, fitted_eliobj):
        """Test initialization plot with custom parameters."""
        titles = [r"$\mu$", "Param 2", "Param 3", "Param 4", "Param 5"]
        fig, axes = el.plots.initialization(fitted_eliobj, cols=3, titles=titles)
        assert fig is not None
        assert axes.shape == (5,)
        assert axes[0].get_gridspec().get_geometry()[1] == 3
        assert [ax.get_title() for ax in axes] == titles
        plt.close(fig)

    def test_loss_plot(self, fitted_eliobj):
        """Test the loss plot function."""
        fig, axes = el.plots.loss(fitted_eliobj)
        assert fig is not None
        assert axes.shape == (2,)
        plt.close(fig)

    def test_hyperparameter_plot(self, fitted_eliobj):
        """Test the hyperparameter plot function."""
        fig, axes = el.plots.hyperparameter(fitted_eliobj)
        assert fig is not None
        assert axes is not None
        plt.close(fig)

    def test_hyperparameter_plot_with_titles(self, fitted_eliobj):
        """Test hyperparameter plot with custom titles."""
        titles = ["μ₀", "σ₀", "μ₁", "σ₁", "σ₂"]
        fig, axes = el.plots.hyperparameter(fitted_eliobj, titles=titles, cols=5)
        assert fig is not None
        assert axes.shape == (5,)
        assert [ax.get_title() for ax in axes] == titles
        plt.close(fig)

    def test_prior_joint_plot(self, fitted_eliobj):
        """Test the prior joint plot function."""
        titles = ["a", "b", "c"]
        fig, axes = el.plots.prior_joint(fitted_eliobj, titles=titles)
        assert fig is not None
        assert axes.shape == (3, 3)
        assert [ax.get_xlabel() for ax in np.diag(axes)] == titles
        plt.close(fig)

    def test_prior_joint_params(self, fitted_eliobj):
        """Test that 'params' selects a subset of the parameters."""
        names = [param["name"] for param in fitted_eliobj.parameters]
        selected = [names[2], names[0]]
        fig, axes = el.plots.prior_joint(fitted_eliobj, params=selected)
        assert axes.shape == (2, 2)
        assert [ax.get_xlabel() for ax in np.diag(axes)] == selected
        plt.close(fig)

    def test_prior_joint_unknown_param(self, fitted_eliobj):
        """Test that an unknown name in 'params' raises a ValueError."""
        with pytest.raises(ValueError, match="Unknown parameter"):
            el.plots.prior_joint(fitted_eliobj, params=["not_a_parameter"])

    def test_prior_marginals_plot(self, fitted_eliobj):
        """Test the prior marginals plot function."""
        titles = ["$\beta_0$", "$\beta_1$", r"$\sigma$"]
        fig, axes = el.plots.prior_marginals(fitted_eliobj, titles=titles)
        assert fig is not None
        assert axes.shape == (3,)
        assert [ax.get_title() for ax in axes] == titles
        plt.close(fig)

    def test_prior_marginals_params(self, fitted_eliobj):
        """Test that 'params' selects a subset of the parameters."""
        names = [param["name"] for param in fitted_eliobj.parameters]
        selected = [names[2], names[0]]
        fig, axes = el.plots.prior_marginals(fitted_eliobj, params=selected)
        assert axes.shape == (2,)
        assert [ax.get_title() for ax in axes] == selected
        plt.close(fig)

    def test_prior_marginals_unknown_param(self, fitted_eliobj):
        """Test that an unknown name in 'params' raises a ValueError."""
        with pytest.raises(ValueError, match="Unknown parameter"):
            el.plots.prior_marginals(fitted_eliobj, params=["not_a_parameter"])

    def test_elicits_plot(self, fitted_eliobj):
        """Test elicits plot with custom column layout."""
        fig, axes = el.plots.elicits(fitted_eliobj, cols=1)
        assert fig is not None
        assert axes.shape == (3,)
        plt.close(fig)

    def test_priorpredictive_plot(self, fitted_eliobj):
        """Test the prior predictive plot function."""
        target_name = fitted_eliobj.targets[0].name
        fig, axes = el.plots.priorpredictive(fitted_eliobj, target=target_name)
        assert fig is not None
        assert axes.shape == (1,)
        assert axes[0].get_xlabel() == target_name
        plt.close(fig)

    def test_prior_averaging_plot(self, fitted_eliobj):
        """Test the prior averaging plot function."""
        fig, axes = el.plots.prior_averaging(fitted_eliobj)
        assert fig is not None
        assert axes.shape == (2,)
        assert axes[0].get_suptitle() == "Prior averaging (weights)"
        assert axes[1].get_suptitle() == "Prior distributions"
        plt.close(fig)

    def test_prior_averaging_shows_the_full_weight_bars(self, fitted_eliobj):
        """Test that the default x-axis ends after the longest bar."""
        fig, axes = el.plots.prior_averaging(fitted_eliobj)
        ax = axes[0].axes[0]
        longest = max(bar.get_width() for bar in ax.patches)
        assert ax.get_xlim()[0] == 0
        assert ax.get_xlim()[1] >= longest
        plt.close(fig)

    def test_prior_averaging_uses_a_given_weight_limit(self, fitted_eliobj):
        """Test that `xlim_weights` sets the end of the x-axis."""
        fig, axes = el.plots.prior_averaging(fitted_eliobj, xlim_weights=0.5)
        assert axes[0].axes[0].get_xlim() == (0, 0.5)
        plt.close(fig)

    def test_plots_require_fitted_object(self, unfitted_eliobj):
        """Test that loss plotting function requires a fitted object."""
        with pytest.raises((AttributeError, ValueError, TypeError, KeyError)):
            el.plots.loss(unfitted_eliobj)

    def test_plots_with_zero_cols(self, fitted_eliobj):
        """Test plotting functions with invalid column count."""
        with pytest.raises((ValueError, ZeroDivisionError)):
            el.plots.initialization(fitted_eliobj, cols=0)

    def test_priorpredictive_invalid_target(self, fitted_eliobj):
        """Test priorpredictive plot with non-existent target."""
        with pytest.raises((ValueError, KeyError)):
            el.plots.priorpredictive(fitted_eliobj, target="nonexistent_target")


def test_density_of_a_collapsed_parameter():
    """two distinct draws have no density; the panel must not raise"""
    fig, ax = plt.subplots()

    two_values = np.where(np.arange(1000) % 2 == 0, 0.0, 17.5)
    el.plots._plot_density(ax, two_values, "ts", color="black")
    # one vertical line per value, instead of a density
    assert len(ax.lines) == 2

    el.plots._plot_density(ax, np.full(1000, 3.0), "s0", color="black")
    assert len(ax.lines) == 3

    plt.close(fig)


def test_density_leaves_out_non_finite_draws():
    """a single non-finite draw must not remove the density"""
    fig, ax = plt.subplots()

    draws = np.concatenate([np.random.default_rng(0).normal(size=999), [np.inf]])
    el.plots._plot_density(ax, draws, "b", color="black")

    assert len(ax.lines) == 1
    assert bool(np.isfinite(ax.lines[0].get_xdata()).all())
    plt.close(fig)


def test_prior_joint_survives_a_density_that_fails(fitted_eliobj, monkeypatch):
    """a density that raises must cost one panel, not the whole figure"""
    from arviz_stats.base import array_stats

    def failing_kde(ary, **kwargs):
        msg = "cannot convert float infinity to integer"
        raise OverflowError(msg)

    monkeypatch.setattr(array_stats, "kde", failing_kde)

    fig, axes = el.plots.prior_joint(fitted_eliobj)

    # every density is empty, and the scatter panels are still drawn
    assert all(len(axes[i, i].lines) == 0 for i in range(axes.shape[0]))
    assert len(axes[0, 1].lines) == 1
    plt.close(fig)


def test_prior_joint_panels_share_the_axis_of_their_column(fitted_eliobj):
    """the scatter of column j uses the parameter of the density in column j"""
    draws = fitted_eliobj.sample()
    priors = (
        draws["prior"]
        .sel(replication=0)
        .to_dataset()
        .to_array()
        .stack(stacked=("batch", "draw"))
        .values
    )
    fig, axes = el.plots.prior_joint(fitted_eliobj, samples=draws)

    # the column sets x, the row sets y
    scatter = axes[0, 1].lines[0]
    np.testing.assert_allclose(scatter.get_xdata(), priors[1], rtol=1e-6)
    np.testing.assert_allclose(scatter.get_ydata(), priors[0], rtol=1e-6)
    plt.close(fig)


def test_plots_without_an_initialization_group():
    """`initializer(method="cmaes")` draws no candidates, so it writes no group"""
    from tests.utils import eliobj as base

    eliobj = el.Elicit(
        model=base.model,
        parameters={p["name"]: p for p in base.parameters},
        targets=base.targets,
        optimizer="cmaes",
        cmaes=dict(sigma0=0.5, popsize=4),
        seeds=(0,),
        epochs=8,
        verbose=False,
    )
    eliobj.fit(base.expert)
    assert "initialization" not in eliobj.results.children

    # the names come from the model, so the convergence plot still works
    fig, axes = el.plots.hyperparameter(eliobj)
    names = el.optimizers.search.hyper_names(eliobj.parameters)
    assert [ax.get_title() for ax in axes] == names
    plt.close(fig)

    # the ecdf of the initialization distribution has nothing to show
    with pytest.raises(KeyError, match="draws no candidates"):
        el.plots.initialization(eliobj)


def test_hyperparameter_plot_leaves_out_the_gradients(fitted_eliobj):
    """the history holds a gradient per hyperparameter; they are not panels"""
    recorded = list(fitted_eliobj.results.history_stats.hyperparameter.data_vars)
    assert any(name.startswith("grad_") for name in recorded)

    fig, axes = el.plots.hyperparameter(fitted_eliobj)
    assert axes.shape == (
        len(el.optimizers.search.hyper_names(fitted_eliobj.parameters)),
    )
    plt.close(fig)


def test_plots_accept_a_cmaes_fit():
    """the plots read the epoch axis as generations, not as gradient steps"""
    from tests.utils import eliobj as base

    eliobj = el.Elicit(
        model=base.model,
        parameters={p["name"]: p for p in base.parameters},
        targets=base.targets,
        optimizer="cmaes",
        cmaes=dict(sigma0=0.5, popsize=4),
        seeds=(0,),
        epochs=12,
        verbose=False,
    )
    eliobj.fit(base.expert)

    # 12 evaluations of 4 candidates are 3 generations, not 12 epochs
    el.plots.loss(eliobj)
    el.plots.hyperparameter(eliobj)
    el.plots.prior_joint(eliobj)
    plt.close("all")


def test_the_marginals_plot_draws_one_replication_of_a_deep_prior():
    import jax.numpy as jnp
    import numpyro.distributions as dist

    def model(beta0, sigma, *, key):
        return dict(
            y=dist.Normal(beta0 + jnp.array([-1.0, 0.0, 1.0]), sigma).sample(key)
        )

    eliobj = el.Elicit(
        model=model,
        parameters={"beta0": el.prior(), "sigma": el.prior(lower=0.0)},
        targets=[el.quantiles("y", probs=(0.25, 0.5, 0.75))],
        network=el.flow(num_layers=2, width=8, depth=1),
        optimizer="adam",
        seeds=(0,),
        epochs=3,
        B=4,
        num_samples=50,
        verbose=False,
    )
    eliobj.fit({"y": [0.0, 1.0, 2.0]})

    _, subfigs = el.plots.marginals(eliobj, span=2)

    assert len(subfigs) == 2
    titles = [[ax.get_title() for ax in subfig.axes] for subfig in subfigs]
    assert titles == [["mean(beta0)", "mean(sigma)"], ["sd(beta0)", "sd(sigma)"]]


def test_prior_averaging_gives_a_lower_loss_a_larger_weight():
    loss = xr.DataArray([[1.0], [0.0], [3.0]], dims=("replication", "epoch"))
    history = SimpleNamespace(loss=SimpleNamespace(total_loss=loss))
    eliobj = SimpleNamespace(results=SimpleNamespace(history_stats=history))
    # the prior samples of each seed are the index of the seed
    draws = np.arange(3.0)[:, None, None] * np.ones((3, 2, 5))
    prior = xr.Dataset({"theta": (("replication", "batch", "draw"), draws)})

    weights, averaged, *_ = el.plots._model_averaging(
        eliobj,
        weight_factor=1.0,
        success=[0, 1, 2],
        n_sim=2000,
        seed=0,
        samples=xr.DataTree.from_dict({"prior": prior}),
    )

    expected = np.exp([-1.0, 0.0, -3.0])
    np.testing.assert_allclose(weights, expected / expected.sum())
    # the averaged prior takes most samples from the seed with the lowest loss
    seeds, counts = np.unique(averaged[:, 0, 0], return_counts=True)
    assert seeds[counts.argmax()] == 1


def test_prior_averaging_rejects_a_negative_weight_factor(fitted_eliobj):
    with pytest.raises(ValueError, match="weight_factor must be 0 or more"):
        el.plots.prior_averaging(fitted_eliobj, weight_factor=-1.0)


def _with_outlier(eliobj):
    """Draws of a standard normal for each parameter; the last one gets a 1000"""
    samples = eliobj.sample()
    prior = samples["prior"].to_dataset().copy(deep=True)
    rng = np.random.default_rng(0)
    for name in prior.data_vars:
        prior[name].values = rng.normal(size=prior[name].shape)
    last = list(prior.data_vars)[-1]
    prior[last].values.flat[0] = 1000.0
    samples = samples.copy(deep=True)
    samples["prior"] = xr.DataTree(prior)
    return samples


def test_prior_joint_shows_the_central_range_and_keeps_all_draws(fitted_eliobj):
    samples = _with_outlier(fitted_eliobj)

    _, axes = el.plots.prior_joint(fitted_eliobj, samples=samples)

    # the density and the pairs share the range of the outlier parameter
    assert axes[2, 2].get_xlim()[1] < 5.0
    assert axes[0, 2].get_xlim() == axes[2, 2].get_xlim()
    # the row sets the y axis of a pair
    assert axes[0, 1].get_ylim() == pytest.approx(axes[0, 0].get_xlim())
    # the draws are not removed, only outside of the axes
    assert axes[0, 2].lines[0].get_xdata().max() == pytest.approx(1000.0)
    assert axes[2, 2].lines[0].get_xdata().max() > 900.0


def test_prior_marginals_shows_the_central_range(fitted_eliobj):
    samples = _with_outlier(fitted_eliobj)

    _, axes = el.plots.prior_marginals(fitted_eliobj, samples=samples)

    assert axes[2].get_xlim()[1] < 5.0
    assert axes[2].lines[0].get_xdata().max() > 900.0


@pytest.mark.parametrize("plot", ["prior_joint", "prior_marginals"])
def test_the_figure_says_that_draws_are_outside_of_the_axes(fitted_eliobj, plot):
    samples = _with_outlier(fitted_eliobj)
    last = list(samples["prior"].data_vars)[-1]

    fig, _ = getattr(el.plots, plot)(fitted_eliobj, samples=samples)

    note = fig.get_supxlabel()
    assert "central 99%" in note
    # the parameter with the outlier, and its largest draw
    assert last in note
    assert "1000" in note


@pytest.mark.parametrize("plot", ["prior_joint", "prior_marginals"])
def test_central_none_shows_all_draws(fitted_eliobj, plot):
    samples = _with_outlier(fitted_eliobj)

    fig, axes = getattr(el.plots, plot)(fitted_eliobj, samples=samples, central=None)

    assert np.ravel(axes)[-1].get_xlim()[1] > 900.0
    assert fig.get_supxlabel() == ""


@pytest.mark.parametrize("value", [0.0, 2.0])
@pytest.mark.parametrize("plot", ["prior_joint", "prior_marginals"])
def test_a_collapsed_parameter_has_a_central_range(fitted_eliobj, plot, value):
    """the central draws are all equal, but one draw is far outside"""
    samples = _with_outlier(fitted_eliobj)
    last = list(samples["prior"].data_vars)[-1]
    draws = samples["prior"][last].values
    draws[draws < 1000.0] = value

    fig, axes = getattr(el.plots, plot)(fitted_eliobj, samples=samples)

    low, high = np.ravel(axes)[-1].get_xlim()
    assert value - 1.0 < low < value < high < value + 1.0
    assert "1000" in fig.get_supxlabel()


@pytest.mark.parametrize(
    "plot, kwargs",
    [
        ("prior_joint", {}),
        ("prior_marginals", {}),
        ("prior_marginals", {"sharex": True}),
    ],
)
def test_a_parameter_without_finite_draws_keeps_the_figure(fitted_eliobj, plot, kwargs):
    samples = _with_outlier(fitted_eliobj)
    last = list(samples["prior"].data_vars)[-1]
    samples["prior"][last].values[:] = np.inf

    fig, axes = getattr(el.plots, plot)(fitted_eliobj, samples=samples, **kwargs)

    # the other parameters keep their central range
    assert np.ravel(axes)[0].get_xlim()[1] < 5.0
    assert last not in fig.get_supxlabel()


def test_panels_with_a_shared_axis_show_the_range_of_every_panel(fitted_eliobj):
    samples = _with_outlier(fitted_eliobj)
    first = next(iter(samples["prior"].data_vars))
    samples["prior"][first].values += 100.0

    _, axes = el.plots.prior_marginals(fitted_eliobj, samples=samples, sharex=True)

    low, high = axes[0].get_xlim()
    # the first panel is around 100, the others are around 0
    assert low < -2.0 and high > 102.0
    # the draw of 1000 is still outside
    assert high < 200.0


@pytest.mark.parametrize("central", [0.0, 1.5, 99])
def test_an_invalid_central_range_raises(fitted_eliobj, central):
    with pytest.raises(ValueError, match="'central' must be"):
        el.plots.prior_joint(fitted_eliobj, central=central)


@pytest.mark.parametrize(
    "low, high, text",
    [
        (0.000442, 106.2, "0 to 106"),
        (-11.152, 61.63, "-11.2 to 61.6"),
        (0.01234, 0.98765, "0.012 to 0.988"),
        (-0.0004, 1000.0, "0 to 1000"),
        (1.0, 2.34567e8, "1 to 2.35e+08"),
    ],
)
def test_the_range_in_the_note_has_three_digits(low, high, text):
    """the larger end sets the precision of both ends"""
    from elicito.plots import _format_range

    assert _format_range(low, high) == text
