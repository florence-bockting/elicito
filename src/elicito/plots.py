"""
Plots of the initialization, the training and the learned priors
"""

import itertools
import logging
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from elicito.exceptions import MissingOptionalDependencyError
from elicito.optimizers.cmaes import CMAES
from elicito.optimizers.search import hyper_names

if TYPE_CHECKING:
    import matplotlib.axes
    import matplotlib.figure

logger = logging.getLogger(__name__)

# parameters that the note about extreme draws names
MAX_NOTED = 3


def _plot_density(ax: Any, values: Any, name: str, **line_kwargs: Any) -> None:
    """
    Draw the density of one parameter, or one line per value if it collapsed

    A kernel density needs at least three distinct values. Two values make the
    bandwidth infinite, and ``array_stats.kde`` then raises an
    ``OverflowError``. A collapsed prior is a result worth seeing, so the panel
    shows one line per value instead of a density, and the figure is drawn.

    A density can fail for other reasons as well. A draw far outside the range
    of the others, for example, gives a bin width of zero and the same infinite
    bandwidth. The panel is then left empty, with a warning. One parameter must
    not cost the whole figure: the other panels show where the prior went.

    Parameters
    ----------
    ax
        Axes to draw on.

    values
        Draws of one parameter.

    name
        Name of the parameter, used in the warning.

    **line_kwargs
        Passed to the plot, e.g. ``color`` and ``lw``.

    Raises
    ------
    MissingOptionalDependencyError
        ``arviz_stats`` is required for the density.

    """
    try:
        from arviz_stats.base import array_stats  # type: ignore
    except ImportError as exc:
        raise MissingOptionalDependencyError(
            "plotting", requirement="arviz_stats"
        ) from exc

    draws = np.ravel(np.asarray(values))
    finite = draws[np.isfinite(draws)]
    if len(finite) < len(draws):
        logger.warning(
            f"'{name}': {len(draws) - len(finite)} of {len(draws)} draws are"
            " not finite. They are left out of the density."
        )

    distinct = np.unique(finite)
    if len(distinct) < 3:  # noqa: PLR2004
        logger.warning(
            f"'{name}' has {len(distinct)} distinct value(s) in {len(finite)}"
            " finite draws, so it has no density. The prior of this parameter"
            " has collapsed. The panel shows one line per value."
        )
        for value in distinct:
            ax.axvline(float(value), **line_kwargs)
        return

    # float64 keeps the variance of a wide sample finite. In float32 it
    # overflows above 1e19, and the bandwidth is then not a number.
    try:
        grid, pdf, _ = array_stats.kde(finite.astype(np.float64))  # type: ignore
    except (OverflowError, ValueError, ZeroDivisionError, FloatingPointError) as exc:
        logger.warning(
            f"'{name}' has no density: {type(exc).__name__}: {exc}. The panel"
            f" is empty. The {len(distinct)} distinct draws lie between"
            f" {float(distinct[0]):.4g} and {float(distinct[-1]):.4g}, with a"
            f" standard deviation of {float(np.std(finite)):.4g}."
        )
        return

    ax.plot(grid, pdf, **line_kwargs)


def _check_central(central: float | None) -> None:
    """Raise if central is not a share of the draws"""
    if central is not None and not 0.0 < central <= 1.0:
        msg = f"'central' must be larger than 0 and at most 1, or None. Got {central}."
        raise ValueError(msg)


def _axis_limits(
    draws: list[np.ndarray[Any, Any]], central: float
) -> tuple[float, float] | None:
    """
    Limits of an axis that shows the central share of the draws

    Each entry of ``draws`` is one replication; the limits cover all of them.
    A margin on both sides keeps a peak at a bound visible. If the central
    draws are all equal, the margin comes from the size of their value.
    Without a finite draw there are no limits.
    """
    finite = [d[np.isfinite(d)].astype(np.float64) for d in draws]
    tails = [(1.0 - central) / 2.0, (1.0 + central) / 2.0]
    ranges = [np.quantile(d, tails) for d in finite if len(d) > 0]
    if not ranges:
        return None
    low = float(min(r[0] for r in ranges))
    high = float(max(r[1] for r in ranges))
    margin = 0.05 * ((high - low) or abs(low) or 1.0)
    return low - margin, high + margin


def _set_xlimits(axes: Any, limits: dict[str, tuple[float, float] | None]) -> None:
    """
    Set the x axis of one panel per parameter

    Panels that share an axis, with ``sharex=True``, get one range that covers
    the limits of all of them. ``limits`` then holds this range.
    """
    own = dict(zip(axes, limits.values()))
    for ax, name in zip(axes, list(limits)):
        if own[ax] is None:
            continue
        siblings = ax.get_shared_x_axes().get_siblings(ax)
        shared = [limit for s in siblings if (limit := own.get(s)) is not None]
        limits[name] = min(lim[0] for lim in shared), max(lim[1] for lim in shared)
        ax.set_xlim(limits[name])


def _format_range(low: float, high: float) -> str:
    """Write a range with three digits; the larger end sets the precision"""
    largest = max(abs(low), abs(high))
    if not 1e-3 <= largest < 1e5:  # noqa: PLR2004
        return f"{low:.3g} to {high:.3g}"
    decimals = max(0, 2 - int(np.floor(np.log10(largest))))
    # adding zero turns -0.0 into 0.0
    ends = [round(end, decimals) + 0.0 for end in (low, high)]
    return " to ".join(f"{end:.{decimals}f}" for end in ends)


def _note_central(
    fig: Any,
    central: float,
    draws: dict[str, list[np.ndarray[Any, Any]]],
    limits: dict[str, tuple[float, float] | None],
) -> None:
    """
    Write below the figure that some draws are outside of the axes

    The note names each parameter with a draw that is further from the axis
    than the axis is wide.
    """
    far = []
    for name, limit in limits.items():
        if limit is None:
            continue
        values = np.concatenate([d[np.isfinite(d)] for d in draws[name]])
        low, high = float(values.min()), float(values.max())
        width = limit[1] - limit[0]
        if low < limit[0] - width or high > limit[1] + width:
            far.append(f"{name} ({_format_range(low, high)})")
    note = f"The axes show the central {100 * central:.3g}% of the draws."
    if far:
        shown = ", ".join(far[:MAX_NOTED])
        more = f" and {len(far) - MAX_NOTED} more" if len(far) > MAX_NOTED else ""
        note += f"\nExtreme draws outside, full range: {shown}{more}"
    fig.supxlabel(note, fontsize="x-small", color="dimgrey")


def initialization(
    eliobj: Any, cols: int = 4, titles: list[str] | None = None, **kwargs: Any
) -> tuple["matplotlib.figure.Figure", np.ndarray[Any, Any]]:
    """
    Plot the ecdf of the initialization distribution per hyperparameter

    Parameters
    ----------
    eliobj : instance of :func:`elicit.elicit.Elicit`
        fitted ``eliobj`` object.
    cols : int, optional
        number of columns for arranging the subplots in the figure.
        The default is ``4``.
    titles : list of str, optional
        titles for each subplot. If None, the names of the hyperparameters
        will be used. The length of titles should match the number of hyperparameters.
    **kwargs : any, optional
        additional keyword arguments that can be passed to specify
        `plt.subplots() <https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html>`_

    Returns
    -------
    :
        fig, axes

    Examples
    --------
    >>> el.plots.initialization(eliobj, cols=6)  # doctest: +SKIP

    >>> el.plots.initialization(eliobj, cols=4, figsize=(8, 3))  # doctest: +SKIP

    Raises
    ------
    KeyError
        Can't find 'init_matrix' in eliobj.results.

    """
    eliobj_res, *_ = _check_parallel(eliobj)

    # check that all information can be assessed
    if "initialization" not in eliobj_res.children:
        msg = (
            "No 'initialization' found in 'eliobj.results'. The initialization"
            f" method '{eliobj.initializer['method']}' draws no candidates, so"
            " there is no initialization distribution to plot."
        )
        raise KeyError(msg)

    # get number of hyperparameters and their names
    names, n_par, titles = _get_names_titles(
        eliobj_res.initialization.hyperparameter.values.tolist(), titles
    )

    # prepare plot axes
    (cols, rows, k, low, high) = _prep_subplots(eliobj, cols, n_par, bounderies=True)

    kwargs.setdefault("figsize", (cols * 2, rows * 2))
    kwargs.setdefault("constrained_layout", True)
    kwargs.setdefault("sharex", True)

    # plot ecdf of initialization distribution
    # differentiate between subplots that have (1) only one row vs.
    # (2) subplots with multiple rows

    fig, axes = _setup_grid(rows, cols, k, **kwargs)

    for ax, hyp, title, lo, hi in zip(axes, names, titles, low, high):
        [
            ax.ecdf(
                eliobj_res.initialization.hyperparameters.sel(
                    replication=j, hyperparameter=hyp
                ).values,
                color="black",
                lw=2,
                alpha=0.5,
            )
            for j in eliobj_res.initialization.replication.values
        ]
        ax.set_title(f"{title}", fontsize="small")
        ax.axline((lo, 0), (hi, 1), color="grey", linestyle="dashed", lw=1)
        ax.grid(color="lightgrey", linestyle="dotted", linewidth=1)
        ax.spines[["right", "top"]].set_visible(False)
        ax.tick_params(axis="y", labelsize="x-small")
        ax.tick_params(axis="x", labelsize="x-small")

    fig.suptitle("ecdf of initialization distributions", fontsize="medium")

    return fig, axes


def loss(
    eliobj: Any,
    weighted: bool = True,
    **kwargs: Any,
) -> tuple["matplotlib.figure.Figure", np.ndarray[Any, Any]]:
    """
    Plot the total loss and the loss per component.

    Parameters
    ----------
    eliobj : instance of :func:`elicit.elicit.Elicit`
        fitted ``eliobj`` object.
    weighted : bool, optional
        Weight the loss per component.
    **kwargs : any, optional
        additional keyword arguments that can be passed to specify
        `plt.subplots() <https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html>`_

    Returns
    -------
    :
        fig, axes

    Examples
    --------
    >>> el.plots.loss(eliobj, figsize=(8, 3))  # doctest: +SKIP

    """
    eliobj_res, parallel, n_reps = _check_parallel(eliobj)
    # names of loss_components
    names_losses = [
        name
        for name in eliobj_res.history_stats.loss.data_vars
        if name not in ("total_loss", "penalty")
    ]
    # get weights in targets
    if weighted:
        in_title = "weighted "
        weights = [eliobj.targets[i]["weight"] for i in range(len(eliobj.targets))]
    else:
        in_title = ""
        weights = [1.0] * len(eliobj.targets)
    # check chains that yield NaN
    if parallel:
        _, success, _ = _check_NaN(eliobj, n_reps)
    else:
        success = [0]

    kwargs.setdefault("figsize", (6, 2))
    kwargs.setdefault("constrained_layout", True)
    kwargs.setdefault("sharex", True)

    fig, axes = _setup_grid(1, 2, **kwargs)
    # plot total loss
    [
        axes[0].plot(
            eliobj.results.history_stats.loss.total_loss.sel(replication=i).values,
            color="black",
            alpha=0.5,
            lw=2,
        )
        for i in success
    ]
    # plot loss per component. All replications of a component share one
    # colour, and only the first replication gets a legend label.
    for i, name in enumerate(names_losses):
        for j in success:
            # preprocess loss_component results
            indiv_losses = (
                eliobj.results.history_stats.loss.sel(replication=j)
                .to_dataset()[names_losses]
                .to_array()
                .values
            )
            axes[1].plot(
                indiv_losses[i, :] * weights[i],
                color=f"C{i}",
                label=name if j == success[0] else None,
                lw=2,
                alpha=0.5,
            )
    # C0 to C9 repeat after ten components, so a longer legend is ambiguous
    if len(names_losses) <= 10:  # noqa: PLR2004
        axes[1].legend(fontsize="small", handlelength=0.4, frameon=False)
    [
        axes[i].set_title(t, fontsize="small")
        for i, t in enumerate(["total loss", in_title + "individual losses"])
    ]
    for i in range(2):
        axes[i].set_xlabel("epochs", fontsize="small")
        axes[i].grid(color="lightgrey", linestyle="dotted", linewidth=1)
        axes[i].spines[["right", "top"]].set_visible(False)
        axes[i].tick_params(axis="y", labelsize="x-small")
        axes[i].tick_params(axis="x", labelsize="x-small")

    return fig, axes


def hyperparameter(
    eliobj: Any, cols: int = 4, titles: list[str] | None = None, **kwargs: Any
) -> tuple["matplotlib.figure.Figure", np.ndarray[Any, Any]]:
    """
    Plot the convergence of each hyperparameter across epochs.

    Parameters
    ----------
    eliobj : instance of :func:`elicit.elicit.Elicit`
        fitted ``eliobj`` object.
    cols : int, optional
        number of columns for arranging the subplots in the figure.
        The default is ``4``.
    titles : list of str, optional
        titles for each subplot. If None, the names of the hyperparameters
        will be used. The length of titles should match the number of hyperparameters.
    **kwargs : any, optional
        additional keyword arguments that can be passed to specify
        `plt.subplots() <https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html>`_

    Examples
    --------
    >>> el.plots.hyperparameter(eliobj)  # doctest: +SKIP

    Returns
    -------
    :
        fig, axes

    Raises
    ------
    AttributeError
        Can't find 'hyperparameter' in 'eliobj.results.history_stats'

    ValueError
        This plot function does not work for method="deep_prior".
        Please use el.plots.marginals(eliobj) instead.

    """
    if eliobj.trainer["method"] == "deep_prior":
        raise ValueError(  # noqa: TRY003
            "This plot function does not work for method=`deep_prior`."
            "Please use el.plots.marginals(eliobj) instead."
        )

    eliobj_res, parallel, n_reps = _check_parallel(eliobj)

    # check that all information can be assessed
    try:
        history = eliobj_res.history_stats.hyperparameter
    except AttributeError:
        raise AttributeError(
            "No information about 'hyperparameter' found in "
            + "'eliobj.results.history_stats'."
        )

    # The names come from the model, in the order the initializer uses. They
    # cannot come from the initialization group: an initializer that draws no
    # candidates, such as `cmaes`, writes none. A shared hyperparameter is
    # named once, and the gradients in the history are not hyperparameters.
    recorded = list(history.data_vars)
    names, n_par, titles = _get_names_titles(
        list(dict.fromkeys(n for n in hyper_names(eliobj.parameters) if n in recorded)),
        titles,
    )

    # check chains that yield NaN
    if parallel:
        _, success, _ = _check_NaN(eliobj, n_reps)
    else:
        success = [0]
    # prepare subplot axes
    (cols, rows, k) = _prep_subplots(eliobj, cols, n_par, bounderies=False)

    kwargs.setdefault("figsize", (cols * 2, rows * 2))
    kwargs.setdefault("constrained_layout", True)
    kwargs.setdefault("sharex", True)

    fig, axes = _setup_grid(rows, cols, k, **kwargs)
    for ax, hyp, title in zip(axes, names, titles):
        for i in success:
            ax.plot(
                eliobj.results.history_stats.hyperparameter.sel(replication=i)[
                    hyp
                ].values,
                color="black",
                lw=2,
                alpha=0.5,
            )
        ax.set_title(f"{title}", fontsize="small")
        ax.tick_params(axis="y", labelsize="x-small")
        ax.tick_params(axis="x", labelsize="x-small")
        ax.set_xlabel("epochs", fontsize="small")
        ax.grid(color="lightgrey", linestyle="dotted", linewidth=1)
        ax.spines[["right", "top"]].set_visible(False)

    fig.suptitle("Convergence of hyperparameter", fontsize="medium")

    return fig, axes


def _get_samples(eliobj: Any, samples: Any) -> Any:
    """
    Return the samples to plot

    The simulated quantities are not part of `eliobj.results`. Either the
    caller passes the result of `eliobj.sample()`, or the plot runs one
    forward simulation of its own.

    Parameters
    ----------
    eliobj :
        fitted eliobj object.

    samples :
        result of `eliobj.sample()`, or None.

    Returns
    -------
    :
        xr.DataTree with the simulated quantities

    Raises
    ------
    AttributeError
        eliobj has not been fitted yet.
    """
    if samples is not None:
        return samples
    if not hasattr(eliobj, "results"):
        raise AttributeError(  # noqa: TRY003
            "No results found in 'eliobj'. Fit the eliobj first."
        )
    return eliobj.sample()


def _select_params(name_params: list[str], params: list[str] | None) -> list[str]:
    """
    Keep the requested model parameters, in the order of the request

    Parameters
    ----------
    name_params
        names of all model parameters, in the order of the prior samples.

    params
        names of the requested parameters. If None, all parameters are kept.

    Returns
    -------
    :
        names of the parameters to plot.

    Raises
    ------
    ValueError
        A name in 'params' is not a model parameter.

    """
    if params is None:
        return name_params

    unknown = [p for p in params if p not in name_params]
    if unknown:
        raise ValueError(
            f"Unknown parameter(s) {unknown} in 'params'."
            + f" Available parameters are {name_params}."
        )
    return list(params)


def prior_joint(  # noqa: PLR0912, PLR0913
    eliobj: Any,
    idx: int | list[int] | None = None,
    titles: list[str] | None = None,
    params: list[str] | None = None,
    samples: Any = None,
    central: float | None = 0.99,
    **kwargs: dict[Any, Any],
) -> tuple["matplotlib.figure.Figure", list["matplotlib.axes.Axes"]]:
    """
    Plot learned prior distributions

    Plot prior of each model parameter based on prior samples from last epoch.
    If parallelization has been used, select which replication you want to
    investigate by indexing it through the 'idx' argument.

    Parameters
    ----------
    eliobj : instance of :func:`elicit.elicit.Elicit`
        fitted ``eliobj`` object.

    idx : int or list of int, optional
        only required if parallelization is used for fitting the method.
        Indexes the replications and allows to choose for which replication(s) the
        joint prior should be shown.
    titles : list of str, optional
        Labels for the main diagonal. If None, the names of the hyperparameters
        will be used. The length of titles should match the number of hyperparameters.
    params : list of str, optional
        names of the model parameters to plot, in the order of the rows and
        columns. If None, all model parameters are plotted.
    samples : xr.DataTree, optional
        result of :func:`elicito.elicit.Elicit.sample`. If None, the plot runs one
        forward simulation of its own.
    central : float, optional
        share of the draws of each parameter that the axes show, between 0 and
        1. The density uses all draws, and a note below the figure gives the
        range of extreme draws. The default is ``0.99``. ``None`` shows all
        draws.
    **kwargs : any, optional
        additional keyword arguments that can be passed to specify
        `plt.subplots() <https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html>`_

    Returns
    -------
    :
        fig, axes

    Examples
    --------
    >>> el.plots.prior_joint(eliobj, figsize=(4, 4))  # doctest: +SKIP

    Raises
    ------
    ValueError
        Currently only 'positive' can be used as constraint. Found unsupported
        constraint type.

        The value for 'idx' is larger than the number of parallelizations.

        A name in 'params' is not a model parameter.

        'central' is not larger than 0 and at most 1.

    AttributeError
        eliobj has not been fitted yet.

    """
    _check_central(central)
    try:
        import matplotlib as mpl
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise MissingOptionalDependencyError(
            "plotting", requirement="matplotlib"
        ) from exc

    samples = _get_samples(eliobj, samples)

    if idx is None:
        idx = [0]
    if type(idx) is not list:
        idx = [idx]  # type: ignore
    if len(idx) > samples["prior"].sizes["replication"]:
        raise ValueError(
            "The value for 'idx' is larger than the number"
            + " of parallelizations. 'idx' should not exceed"
            + f" {samples['prior'].sizes['replication']} but got {len(idx)}."
        )
    recorded = eliobj.results.history_stats.loss.sizes["epoch"]
    if recorded < _planned_epochs(eliobj, recorded):
        seed = eliobj.results.history_stats.seed_replication.sel(replication=idx).values
        raise ValueError(
            f"Training failed for seed {seed} (index={idx}). Loss is NAN."
            + " No results for plotting available."
        )

    cmap = mpl.colormaps["turbo"]
    # get parameter names
    name_params = _select_params(list(samples["prior"].data_vars), params)
    n_params = len(name_params)
    _, _, titles = _get_names_titles(name_params, titles)

    # `squeeze=False` keeps the two indices of `axs` for a model with one
    # parameter
    fig, axs = plt.subplots(  # type: ignore
        n_params, n_params, constrained_layout=True, squeeze=False, **kwargs
    )
    colors = cmap(np.linspace(0, 1, len(idx)))
    draws: dict[str, list[Any]] = {name: [] for name in name_params}
    for c, k in enumerate(idx):
        # reshape samples by merging batches and number of samples
        priors = (
            samples["prior"]
            .sel(replication=k)
            .to_dataset()[name_params]
            .to_array()
            .stack(stacked=("batch", "draw"))
            .values
        )
        for i in range(n_params):
            draws[name_params[i]].append(priors[i, :])
            _plot_density(
                axs[i, i], priors[i, :], name_params[i], color=colors[c], lw=2
            )

            axs[i, i].set_xlabel(titles[i], size="small")
            [axs[i, i].tick_params(axis=a, labelsize="x-small") for a in ["x", "y"]]
            axs[i, i].grid(color="lightgrey", linestyle="dotted", linewidth=1)
            axs[i, i].spines[["right", "top"]].set_visible(False)

        for i, j in itertools.combinations(range(n_params), 2):
            # the column sets the x axis, so the panel shares it with the
            # density on the diagonal of that column
            axs[i, j].plot(priors[j, :], priors[i, :], ",", color=colors[c], alpha=0.1)
            [axs[i, j].tick_params(axis=a, labelsize=7) for a in ["x", "y"]]
            axs[j, i].set_axis_off()
            axs[i, j].grid(color="lightgrey", linestyle="dotted", linewidth=1)
            axs[i, j].spines[["right", "top"]].set_visible(False)
    if central is not None:
        limits = {name: _axis_limits(draws[name], central) for name in name_params}
        for i, name in enumerate(name_params):
            if limits[name] is not None:
                # the column sets the x axis, the row sets the y axis of a pair
                for row in range(i + 1):
                    axs[row, i].set_xlim(limits[name])
                for col in range(i + 1, n_params):
                    axs[i, col].set_ylim(limits[name])
        _note_central(fig, central, draws, limits)
    fig.suptitle("Learned joint prior", fontsize="medium")

    return fig, axs


def prior_marginals(  # noqa: PLR0913
    eliobj: Any,
    cols: int = 4,
    titles: list[str] | None = None,
    params: list[str] | None = None,
    samples: Any = None,
    central: float | None = 0.99,
    **kwargs: Any,
) -> tuple["matplotlib.figure.Figure", np.ndarray[Any, Any]]:
    """
    Plot the learned prior of each model parameter.

    The plot shows the density of each replication. It leaves out a replication
    that stopped early with a loss of NaN.

    Parameters
    ----------
    eliobj : instance of :func:`elicit.elicit.Elicit`
        fitted ``eliobj`` object.
    cols : int, optional
        number of columns for arranging the subplots in the figure.
        The default is ``4``.
    titles : list of str, optional
        titles for each subplot. If None, the names of the hyperparameters
        will be used. The length of titles should match the number of hyperparameters.
    params : list of str, optional
        names of the model parameters to plot, in the order of the subplots.
        If None, all model parameters are plotted.
    samples : xr.DataTree, optional
        result of :func:`elicito.elicit.Elicit.sample`. If None, the plot runs one
        forward simulation of its own.
    central : float, optional
        share of the draws of each parameter that the axes show, between 0 and
        1. The density uses all draws, and a note below the figure gives the
        range of extreme draws. The default is ``0.99``. ``None`` shows all
        draws.
    **kwargs : any, optional
        additional keyword arguments that can be passed to specify
        `plt.subplots() <https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html>`_

    Returns
    -------
    :
        fig, axes

    Examples
    --------
    >>> el.plots.prior_marginals(eliobj)  # doctest: +SKIP

    Raises
    ------
    AttributeError
        eliobj has not been fitted yet.

    ValueError
        A name in 'params' is not a model parameter.

        'central' is not larger than 0 and at most 1.
    """
    _check_central(central)
    samples = _get_samples(eliobj, samples)
    _, parallel, n_reps = _check_parallel(eliobj)
    # check chains that yield NaN
    if parallel:
        _, success, _ = _check_NaN(eliobj, n_reps)
    else:
        success = [0]
    # get parameter names, and keep only the requested ones
    name_params = _select_params(list(samples["prior"].data_vars), params)
    # get shape of prior samples
    n_par = len(name_params)
    _, _, titles = _get_names_titles(name_params, titles)
    # prepare plot axes
    (cols, rows, _) = _prep_subplots(eliobj, cols, n_par, bounderies=False)

    kwargs.setdefault("figsize", (cols * 2, rows * 2))
    kwargs.setdefault("constrained_layout", True)

    fig, axes = _setup_grid(rows, cols, **kwargs)

    draws: dict[str, list[Any]] = {name: [] for name in name_params}
    limits: dict[str, tuple[float, float] | None] = {}
    for j, (ax, title) in enumerate(zip(axes, titles)):
        for i in success:
            priors = (
                samples["prior"]
                .sel(replication=i)
                .to_dataset()[name_params]
                .stack(combined=("batch", "draw"))
                .to_array()
                .values
            )
            draws[name_params[j]].append(priors[j, :])
            _plot_density(
                ax, priors[j, :], name_params[j], color="black", lw=2, alpha=0.5
            )
        if central is not None:
            limits[name_params[j]] = _axis_limits(draws[name_params[j]], central)

        ax.set_title(f"{title}", fontsize="small")
        ax.tick_params(axis="y", labelsize="x-small")
        ax.tick_params(axis="x", labelsize="x-small")
        ax.set_xlabel("\u03b8", fontsize="small")
        ax.set_ylabel("density", fontsize="small")
        ax.grid(color="lightgrey", linestyle="dotted", linewidth=1)
        ax.spines[["right", "top"]].set_visible(False)

    if central is not None:
        _set_xlimits(axes, limits)
        _note_central(fig, central, draws, limits)
    fig.suptitle("Learned marginal priors", fontsize="medium")

    return fig, axes


def elicits(
    eliobj: Any, cols: int = 4, samples: Any = None, **kwargs: Any
) -> tuple["matplotlib.figure.Figure", np.ndarray[Any, Any]]:
    """
    Plot the expert-elicited vs. model-simulated statistics.

    Parameters
    ----------
    eliobj : instance of :func:`elicit.elicit.Elicit`
        fitted ``eliobj`` object.
    cols : int, optional
        number of columns for arranging the subplots in the figure.
        The default is ``4``.
    samples : xr.DataTree, optional
        result of :func:`elicito.elicit.Elicit.sample`. If None, the plot runs one
        forward simulation of its own.
    **kwargs : any, optional
        additional keyword arguments that can be passed to specify
        `plt.subplots() <https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html>`_

    Examples
    --------
    >>> el.plots.elicits(eliobj, cols=4, figsize=(7, 3))  # doctest: +SKIP

    Returns
    -------
    :
        fig, axes

    Raises
    ------
    AttributeError
        No information about expert 'elicited_summary' found.

    """
    samples = _get_samples(eliobj, samples)
    # check whether parallelization has been used
    _, parallel, n_reps = _check_parallel(eliobj)
    # get number of elicited summaries
    n_elicits = len(samples["elicited_summary"].data_vars)
    # check chains that yield NaN
    if parallel:
        _, success, _ = _check_NaN(eliobj, n_reps)
    else:
        success = [0]
    # prepare plot axes
    (cols, rows, k) = _prep_subplots(eliobj, cols, n_elicits, bounderies=False)

    kwargs.setdefault("figsize", (cols * 2, rows * 2))
    kwargs.setdefault("constrained_layout", True)

    # extract quantities of interest needed for plotting
    name_elicits = list(samples["elicited_summary"].data_vars)
    queries = {tar["name"]: tar["query"]["name"] for tar in eliobj.targets}
    method_name = [queries[name] for name in name_elicits]

    # check that all information can be assessed
    try:
        expert_res = eliobj.results.oracle
    except AttributeError:
        try:
            expert_res = eliobj.results.expert
        except AttributeError:
            raise AttributeError(  # noqa: TRY003
                "No information about expert 'elicited_summary' found."
            )

    # plotting
    fig, axes = _setup_grid(rows, cols, k, **kwargs)

    for ax, elicit, meth in zip(axes, name_elicits, method_name):
        # Configure plotting method and preparation
        if meth == "quantiles":
            labels: list[tuple[str, str] | tuple[None, None] | None] = [None] * n_reps
            prep = (
                ax.axline((0, 0), slope=1, color="darkgrey", linestyle="dashed", lw=1),
            )
            method = _quantiles

        elif meth == "pearson_correlation":
            labels = [("expert", "train")] + [(None, None) for _ in range(n_reps - 1)]
            method = _correlation
            num_cor = samples["elicited_summary"].to_dataset()[elicit].shape[-1]
            prep = (
                ax.set_ylim(-1, 1),
                ax.set_xlim(-0.5, num_cor),
                ax.set_xticks(
                    [i for i in range(num_cor)],
                    [f"cor{i}" for i in range(num_cor)],
                ),  # type: ignore
            )

        # Plot each successful run
        for i in success:
            (
                method(
                    ax,
                    expert_res.sel(replication=i)[elicit].values,
                    samples["elicited_summary"].sel(replication=i)[elicit].values,
                    labels[i],
                )
                + prep
            )

        # Configure labels, legend, title
        if meth == "pearson_correlation":
            ax.legend(fontsize="x-small", markerscale=0.5, frameon=False)
        ax.set_title(elicit, fontsize="small")
        ax.grid(color="lightgrey", linestyle="dotted", linewidth=1)
        ax.spines[["right", "top"]].set_visible(False)
        ax.tick_params(axis="y", labelsize="x-small")
        ax.tick_params(axis="x", labelsize="x-small")
        if meth != "pearson_correlation":
            ax.set_xlabel("expert", fontsize="small")
            ax.set_ylabel("model-sim.", fontsize="small")

    fig.suptitle("Expert vs. model-simulated elicited statistics", fontsize="medium")

    return fig, axes


def marginals(
    eliobj: Any,
    cols: int = 4,
    span: int = 30,
    **kwargs: Any,
) -> tuple["matplotlib.figure.Figure", np.ndarray[Any, Any]]:
    """
    Plot convergence of mean and sd of the prior marginals

    eliobj : instance of :func:`elicit.elicit.Elicit`
        fitted ``eliobj`` object.
    cols : int, optional
        number of columns for arranging the subplots in the figure.
        The default is ``4``.
    span : int, optional
        number of last epochs used to get a final averaged value for mean and
        sd of the prior marginal. The default is ``30``.
    kwargs : any, optional
        additional keyword arguments that can be passed to specify
        `plt.subplots() <https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html>`_

    Returns
    -------
    :
        fig, subfigures

    Examples
    --------
    >>> el.plots.marginals(eliobj)  # doctest: +SKIP

    Raises
    ------
    AttributeError
        No information about 'prior_marginal' found
        in 'eliobj.results.history_stats'.

    ValueError
        This plotting function can't be used for
        method='parametric_prior'.
        Please use el.plots.hyperparameter(eliobj) instead.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise MissingOptionalDependencyError(
            "plotting", requirement="matplotlib"
        ) from exc

    if eliobj.trainer["method"] == "parametric_prior":
        raise ValueError(  # noqa: TRY003
            "This plotting function can't be used for"
            "method='parametric_prior'."
            "Please use el.plots.hyperparameter(eliobj) instead."
        )

    # check whether parallelization has been used
    eliobj_res, parallel, n_reps = _check_parallel(eliobj)
    # check chains that yield NaN
    if parallel:
        _, success, _ = _check_NaN(eliobj, n_reps)
    else:
        success = [0]
    # number of marginals
    n_elicits = eliobj.results.history_stats.prior_marginal.sizes["parameter"]
    # prepare plot axes
    cols, rows, k = _prep_subplots(eliobj, cols, n_elicits, bounderies=False)

    kwargs.setdefault("figsize", (cols * 2, rows * 2))
    kwargs.setdefault("layout", "constrained")

    # check that all information can be assessed
    try:
        eliobj_res.history_stats.prior_marginal
    except AttributeError:
        raise AttributeError(  # noqa: TRY003
            "No information about 'prior_marginal' found"
            " in 'eliobj.results.history_stats'."
        )

    elicits_means = eliobj.results.history_stats.prior_marginal["mean"].values
    elicits_std = eliobj.results.history_stats.prior_marginal["std"].values
    names = [param["name"] for param in eliobj.parameters]

    fig = plt.figure(**kwargs)
    subfigs = cast("np.ndarray[Any, Any]", fig.subfigures(2, 1, wspace=0.07))
    _convergence_plot(
        subfigs[0],
        elicits_means,
        span=span,
        label="mean",
        names=names,
        parallel=parallel,
        rows=rows,
        cols=cols,
        k=k,
        success=success,
    )
    _convergence_plot(
        subfigs[1],
        elicits_std,
        span=span,
        label="sd",
        names=names,
        parallel=parallel,
        rows=rows,
        cols=cols,
        k=k,
        success=success,
    )
    fig.suptitle("Convergence of prior marginals mean and sd", fontsize="medium")

    return fig, subfigs


def priorpredictive(
    eliobj: Any, target: str, replication: int = 0, samples: Any = None, **kwargs: Any
) -> tuple["matplotlib.figure.Figure", np.ndarray[Any, Any]]:
    """
    Plot prior predictive distribution (PPD)

    PPD of samples from the generative model in the last epoch

    Parameters
    ----------
    eliobj : instance of :func:`elicit.elicit.Elicit`
        fitted ``eliobj`` object.
    target : str
        name of the target quantity to be plotted.
    replication : int, optional
        index of the replication to be plotted. The default is ``0``.
    samples : xr.DataTree, optional
        result of :func:`elicito.elicit.Elicit.sample`. If None, the plot runs one
        forward simulation of its own.
    kwargs : any, optional
        additional keyword arguments that can be passed to specify
        `plt.subplots() <https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html>`_


    Examples
    --------
    >>> el.plots.priorpredictive(eliobj)  # doctest: +SKIP

    Raises
    ------
    AttributeError
        eliobj has not been fitted yet.

    ValueError
        Can't find '=target' in list of target quantity names.

    """
    samples = _get_samples(eliobj, samples)

    tar_name = list(samples["target_quantity"].data_vars)
    if target not in tar_name:
        raise ValueError(  # noqa: TRY003
            f"Can't find {target} in list of target quantity names: {tar_name}"
        )

    kwargs.setdefault("figsize", (6, 2))
    kwargs.setdefault("constrained_layout", True)

    target_reshaped = (
        samples["target_quantity"][target]
        .to_dataset()
        .stack(stacked=("batch", "draw"))
        .to_array()
        .values
    )

    fig, axes = _setup_grid(1, 1, **kwargs)
    axes[0].grid(color="lightgrey", linestyle="dotted", linewidth=1)
    for i in range(target_reshaped.shape[0]):
        shade = i / (target_reshaped.shape[0])
        axes[0].hist(
            target_reshaped[i, replication, :],
            bins="auto",
            density=True,
            color=f"{shade}",
            alpha=0.5,
        )
    axes[0].set_title(f"prior predictive distribution of {target}", fontsize="small")
    axes[0].spines[["right", "top"]].set_visible(False)
    axes[0].tick_params(axis="y", labelsize="x-small")
    axes[0].tick_params(axis="x", labelsize="x-small")
    axes[0].set_xlabel(target, fontsize="small")

    return fig, axes


def prior_averaging(  # noqa: PLR0913, PLR0915
    eliobj: Any,
    cols: int = 4,
    titles: list[str] | None = None,
    n_sim: int = 10_000,
    height_ratio: list[int | float] = [1, 1.5],
    weight_factor: float = 1.0,
    seed: int = 123,
    xlim_weights: float | None = None,
    samples: Any = None,
    **kwargs: dict[Any, Any],
) -> tuple["matplotlib.figure.Figure", np.ndarray[Any, Any]]:
    """
    Plot prior averaging

    Parameters
    ----------
    eliobj : instance of :func:`elicit.elicit.Elicit`
        fitted ``eliobj`` object.
    cols : int, optional
        number of columns in plot
    titles : list of str, optional
        titles for each subplot. If None, the names of the hyperparameters
        will be used. The lenght of titles should match the number of hyperparameters.
    n_sim : int, optional
        number of simulations
    height_ratio : list of int or float, optional
        height ratio of prior averaging plot
    weight_factor : float, optional
        how strongly the loss decides the weight of a seed. The seed with the
        lowest loss gets the largest weight. With ``0``, all seeds get the same
        weight. It must be 0 or more. The default is ``1.0``.
    xlim_weights : float, optional
        upper limit of the x-axis of the weights plot. If None, the axis shows
        the full length of every bar.
    samples : xr.DataTree, optional
        result of :func:`elicito.elicit.Elicit.sample`. If None, the plot runs one
        forward simulation of its own.
    kwargs : any, optional
        additional arguments passed to matplotlib

    Raises
    ------
    ValueError
        ``weight_factor`` is negative.
    """
    if weight_factor < 0:
        msg = f"weight_factor must be 0 or more. Got {weight_factor=}."
        raise ValueError(msg)

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise MissingOptionalDependencyError(
            "plotting", requirement="matplotlib"
        ) from exc

    try:
        from arviz_stats.base import array_stats  # type: ignore
    except ImportError as exc:
        raise MissingOptionalDependencyError(
            "plotting", requirement="arviz_stats"
        ) from exc

    samples = _get_samples(eliobj, samples)

    # prepare plotting
    n_par = len(eliobj.parameters)
    name_params = [eliobj.parameters[i]["name"] for i in range(n_par)]
    _, _, titles = _get_names_titles(name_params, titles)

    label_avg = [" "] * (n_par - 1) + ["average"]
    n_reps = eliobj.results.history_stats.sizes["replication"]
    # prepare plot axes
    (cols, rows, k) = _prep_subplots(eliobj, cols, n_par)
    # modify success for non-parallel case
    if n_reps == 1:
        success = [0]
        success_name = [str(eliobj.trainer["seed"])]
    else:
        # remove chains for which training yield NaN
        (_, success, success_name) = _check_NaN(eliobj, n_reps)

    # perform model averaging
    (w_MMD, averaged_priors, B, n_samples) = _model_averaging(
        eliobj, weight_factor, success, n_sim, seed, samples
    )
    # sort the seeds by weight, largest weight first
    order = np.argsort(w_MMD)[::-1]

    # plot average and single priors
    fig = plt.figure(layout="constrained", **kwargs)  # type: ignore
    subfigs = cast(
        "np.ndarray[Any, Any]", fig.subfigures(2, 1, height_ratios=height_ratio)
    )
    subfig0 = subfigs[0].subplots(1, 1)
    subfig1 = subfigs[1].subplots(rows, cols)

    # plot weights of model averaging
    seeds = np.array([str(success_name[i]) for i in order])
    weights = np.array(w_MMD)[order]

    subfig0.barh(seeds, weights, color="darkgrey")
    subfig0.spines[["right", "top"]].set_visible(False)
    subfig0.grid(color="lightgrey", linestyle="dotted", linewidth=1)
    subfig0.set_xlabel("weight", fontsize="small")
    subfig0.set_ylabel("seed", fontsize="small")
    subfig0.tick_params(axis="y", labelsize="x-small")
    subfig0.tick_params(axis="x", labelsize="x-small")
    subfig0.set_xlim(0, xlim_weights)
    subfig0.set_yticks(seeds)
    subfig0.set_yticklabels(seeds)

    # plot individual priors and averaged prior
    axes = subfig1.ravel()

    for j, (ax, title, lab) in enumerate(zip(axes, titles, label_avg)):
        # Plot prior samples for each success
        for i in success:
            prior = (
                samples["prior"]
                .sel(replication=i)
                .to_dataset()
                .stack(stacked=("batch", "draw"))
                .to_array()
                .values
            )
            _plot_density(ax, prior[j, :], title, color="black", lw=2, alpha=0.5)

        # Plot averaged prior (in red)
        grid, pdf, _ = array_stats.kde(
            np.reshape(averaged_priors[:, j, :], (B * n_sim))
        )  # type: ignore

        if j == n_par - 1:  # last subplot gets legend
            ax.plot(grid, pdf, color="red", lw=2, alpha=0.5, label=lab)
            ax.legend(handlelength=0.3, fontsize="small", frameon=False)
        else:
            ax.plot(grid, pdf, color="red", lw=2, alpha=0.5)

        # Formatting
        ax.set_title(f"{title}", fontsize="small")
        ax.tick_params(axis="y", labelsize="x-small")
        ax.tick_params(axis="x", labelsize="x-small")
        ax.set_ylabel("density", fontsize="small")
        ax.grid(color="lightgrey", linestyle="dotted", linewidth=1)
        ax.spines[["right", "top"]].set_visible(False)

    # Turn off unused axes
    for k_idx in range(k):
        axes[-k_idx - 1].set_axis_off()

    subfigs[0].suptitle("Prior averaging (weights)", fontsize="small", ha="left", x=0.0)
    subfigs[1].suptitle("Prior distributions", fontsize="small", ha="left", x=0.0)
    fig.suptitle("Prior averaging", fontsize="medium")

    return fig, subfigs


def _model_averaging(  # noqa: PLR0913
    eliobj: Any,
    weight_factor: float,
    success: Any,
    n_sim: int,
    seed: int,
    samples: Any,
    last_vals: int = 30,
) -> tuple[Any, ...]:
    # compute final loss per run by averaging over last x values
    mean_losses = np.stack(
        [
            eliobj.results.history_stats.loss.total_loss.sel(replication=i)
            .isel(epoch=slice(-last_vals, None))
            .mean()
            .values
            for i in success
        ]
    )
    # retrieve min MMD
    min_loss = min(mean_losses)
    # compute Delta_i MMD
    delta_MMD = mean_losses - min_loss
    # relative likelihood: a larger loss gives a smaller weight
    rel_likeli = np.exp(-float(weight_factor) * delta_MMD)
    # compute Akaike weights
    w_MMD = rel_likeli / np.sum(rel_likeli)

    # model averaging
    # extract prior samples; shape = (num_sims, B*sim_prior, num_param)
    prior_samples = np.stack(
        [
            samples["prior"].sel(replication=i).to_dataset().to_array().values
            for i in success
        ]
    )
    num_success, _, B, n_samples = prior_samples.shape

    # sample component
    rng = np.random.default_rng(seed)
    sampled_component = rng.choice(
        np.arange(num_success), size=n_sim, replace=True, p=w_MMD
    )
    # sample observation index
    sampled_obs = rng.choice(np.arange(n_samples), size=n_sim, replace=True)

    # select prior
    averaged_priors = np.stack(
        [
            prior_samples[rep, :, :, obs]
            for rep, obs in zip(sampled_component, sampled_obs)
        ]
    )

    return tuple((w_MMD, averaged_priors, B, n_samples))


def _check_parallel(eliobj: Any) -> tuple[Any, ...]:
    if eliobj.results.history_stats.loss.sizes["replication"] > 1:
        parallel = True
        num_reps = eliobj.results.history_stats.loss.sizes["replication"]
    else:
        parallel = False
        num_reps = 1

    return tuple((eliobj.results, parallel, num_reps))


def _quantiles(
    axs: Any,
    expert: Any,
    training: Any,
    labels: list[tuple[str]],  # do not remove
) -> tuple[Any]:
    return (
        axs.plot(
            expert[0, :],
            np.mean(training, axis=0),
            "o",
            ms=5,
            color="black",
            alpha=0.5,
        ),
    )


def _correlation(
    axs: Any, expert: Any, training: Any, labels: list[tuple[str]]
) -> tuple[Any, ...]:
    return (
        axs.plot(0, expert[:, 0], "*", color="red", label=labels[0], zorder=2),
        axs.plot(
            0,
            np.mean(training[:, 0]),
            "s",
            color="black",
            label=labels[1],
            alpha=0.5,
            zorder=1,
        ),
        [
            axs.plot(i, expert[:, i], "*", color="red", zorder=2)
            for i in range(1, training.shape[-1])
        ],
        [
            axs.plot(
                i,
                np.mean(training[:, i]),
                "s",
                color="black",
                alpha=0.5,
                zorder=1,
            )
            for i in range(1, training.shape[-1])
        ],
    )


def _prep_subplots(
    eliobj: Any, cols: int, n_quant: Any, bounderies: bool = False
) -> tuple[Any, ...]:
    # make sure that user uses only as many columns as hyperparameter
    # such that session does not crash...
    if cols > n_quant:
        cols = n_quant
        logger.info(f"Reset cols={cols}")
    # compute number of rows for subplots
    rows, remainder = np.divmod(n_quant, cols)

    if bounderies:
        # get lower and upper boundary of initialization distr. (x-axis)
        low = np.subtract(
            eliobj.initializer["distribution"]["mean"],
            eliobj.initializer["distribution"]["radius"],
        )
        high = np.add(
            eliobj.initializer["distribution"]["mean"],
            eliobj.initializer["distribution"]["radius"],
        )
        try:
            len(low)
        except TypeError:
            low = [low] * n_quant
            high = [high] * n_quant
        else:
            pass

    # use remainder to track which plots should be turned-off/hidden
    if remainder != 0:
        rows += 1
        k = cols - remainder
    else:
        k = remainder

    if bounderies:
        return (cols, rows, k, low, high)
    else:
        return (cols, rows, k)


def _convergence_plot(  # noqa: PLR0913
    subfigs: Any,
    elicits: Any,
    span: int,
    label: str,
    names: list[str],
    parallel: bool,
    rows: int,
    cols: int,
    k: int,
    success: list[Any],
) -> Any:
    axes = subfigs.subplots(rows, cols)
    axes = axes.ravel()

    # Iterate over hyperparameters and axes
    for ax, n_hyp in zip(axes, range(elicits.shape[-1])):
        if parallel:
            for i in success:
                # Compute mean of last span values (not used for plotting here)
                avg_hyp = np.mean(elicits[i, -span:, n_hyp])
                # Plot convergence
                ax.plot(elicits[i, :, n_hyp], color="black", lw=2, alpha=0.5)
        else:
            avg_hyp = np.mean(elicits[0, -span:, n_hyp])
            ax.axhline(float(avg_hyp), color="darkgrey", linestyle="dotted")
            ax.plot(elicits[0, :, n_hyp], color="black", lw=2)

        # Formatting
        ax.set_title(f"{label}({names[n_hyp]})", fontsize="small")
        ax.set_xlabel("epochs", fontsize="small")
        ax.tick_params(axis="y", labelsize="x-small")
        ax.tick_params(axis="x", labelsize="x-small")
        ax.grid(color="lightgrey", linestyle="dotted", linewidth=1)
        ax.spines[["right", "top"]].set_visible(False)

    # Turn off extra axes
    for k_idx in range(k):
        axes[-(k_idx + 1)].set_axis_off()
    return axes


def _planned_epochs(eliobj: Any, recorded: int) -> int:
    """
    Count the history points that a finished run must have

    The gradient fitter writes one point per epoch, so a shorter history means
    that the run stopped early. The CMA-ES fitter writes one point per
    generation, and the number of generations is not known before the run.

    Parameters
    ----------
    eliobj
        fitted ``eliobj`` object.

    recorded
        number of history points that this run wrote.

    Returns
    -------
    :
        expected number of history points.

    """
    if eliobj.optimizer["optimizer"] == CMAES:
        return recorded
    return int(eliobj.trainer["epochs"])


def _check_NaN(eliobj: Any, n_reps: int) -> tuple[Any, ...]:
    # check whether some replications stopped with NAN
    ep_run = [
        len(eliobj.results.history_stats.loss.total_loss.sel(replication=i))
        for i in range(n_reps)
    ]
    seed_rep = eliobj.results.history_stats.seed_replication.values

    # a replication of a CMA-ES run that stopped early has fewer points than
    # the other replications
    n_planned = _planned_epochs(eliobj, max(ep_run))

    # extract successful and failed seeds and indices for further plotting
    fail = []
    success = []
    success_name = []
    for i, ep in enumerate(ep_run):
        if ep < n_planned:
            fail.append((i, seed_rep[i]))
        else:
            success.append(i)
            success_name.append(seed_rep[i])
    if len(fail) > 0:
        logger.info(
            f"{len(fail)} of {n_reps} replications yield loss NAN and are"
            + f" excluded from the plot. Failed seeds: {fail} (index, seed)"
        )
    return (fail, success, success_name)


def _setup_grid(
    rows: int, cols: int, k: int = 0, **kwargs: Any
) -> tuple["matplotlib.figure.Figure", np.ndarray[Any, Any]]:
    """
    Create a flattened grid of subplots and handles unused axes.

    Parameters
    ----------
    rows, cols : int
        Grid dimensions.
    k : int
        Number of unused axes to disable at the end.
    kwargs : dict
        Passed to `plt.subplots`.

    Returns
    -------
    fig : matplotlib.figure.Figure
    axes : list[matplotlib.axes.Axes]
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise MissingOptionalDependencyError(
            "plotting", requirement="matplotlib"
        ) from exc

    fig, axs = plt.subplots(rows, cols, **kwargs)
    axes = axs.ravel() if rows * cols > 1 else np.array([axs])

    if k > 0:
        for ax in axes[-k:]:
            ax.set_axis_off()
            fig.delaxes(ax)
        axes = axes[:-k]

    return fig, axes


def _get_names_titles(
    param_names: dict[str, Any] | list[str], titles: list[str] | None = None
) -> tuple[list[str], int, list[str]]:
    """
    Extract hyperparameter names and titles from a dictionary.

    Parameters
    ----------
    lala : dict[str, Any]  | list[str]
        Dictionary or list containing hyperparameter names.
    titles : list[str] | None, optional
        List of titles for the hyperparameters. If None, names will be used as titles.

    Returns
    -------
    tuple[list[str], int, list[str]]
        A tuple containing:
        - List of hyperparameter names.
        - Number of hyperparameters.
        - List of titles for the hyperparameters.
    """
    if isinstance(param_names, list):
        names = param_names
    elif isinstance(param_names, dict):
        names = list(param_names.keys())

    n_par = len(names)
    if titles is None:
        titles = names
    elif len(titles) != n_par:
        raise ValueError(
            "The lenght of titles should match the number of hyperparameters."
            + f" Expected {n_par} titles, but got {len(titles)}."
        )
    return names, n_par, titles
