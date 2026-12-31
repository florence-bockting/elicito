"""
The Elicit object, which fits, samples and saves an elicitation method
"""

import os
import time
import warnings
from collections import defaultdict
from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import joblib
import numpy as np
from joblib.externals.loky.backend.context import (  # type: ignore [import-untyped]
    get_context,
)

from elicito import (
    _checks,
    _outputs,
    _panel,
    _settings,
    _storage,
    initializers,
    models,
    optimizers,
    parameters,
    utils,
)
from elicito._progress import SeedTable, run_in_worker
from elicito.exceptions import ExperimentalWarning
from elicito.fit import Fit, Panel
from elicito.parameters._base import _constraints
from elicito.parameters.priors import Priors
from elicito.types import (
    ExpertDict,
    Initializer,
    NFDict,
    Parameter,
    SamplingMethod,
    Target,
    Trainer,
)


def _expert(experts: dict[str, Any]) -> ExpertDict:
    """Wrap the answers of an expert; pass an oracle through"""
    if _is_oracle(experts):
        return experts  # type: ignore [return-value]
    data: dict[str, Any] = {
        name: jnp.expand_dims(jnp.asarray(value, dtype=jnp.float32), 0)
        for name, value in experts.items()
    }
    return dict(data=data)


# the weak ridge of stage 1, and the smallest spread of stage 2
TAU_STAGE1 = 10.0
TAU_FLOOR = 1e-3


def _is_oracle(experts: dict[str, Any]) -> bool:
    return set(experts) == {"ground_truth", "num_samples"}


def _is_panel(experts: dict[str, Any]) -> bool:
    """Tell a panel from one expert: a panel is a dict of dicts"""
    if _is_oracle(experts):
        return False
    nested = [isinstance(value, dict) for value in experts.values()]
    if any(nested) and not all(nested):
        msg = (
            "The experts mix answers and experts. A dict of lists is one "
            "expert. A dict of dicts is many experts."
        )
        raise ValueError(msg)
    return bool(nested) and all(nested)


def _ridge(
    over: tuple[str, ...], tau: dict[str, float], n_experts: int
) -> Callable[[dict[str, Any]], Any]:
    """Return the hierarchy term for a fixed spread of the offsets"""

    def penalty(hyper: dict[str, Any]) -> Any:
        return sum(
            hyper[_panel.suffix(name, e)] ** 2 / (2.0 * tau[name] ** 2)
            for name in over
            for e in range(n_experts)
        )

    return penalty


def _default_initializer(
    optimizer: dict[str, Any], initializer: Initializer | None
) -> Initializer | None:
    """Use the default box of CMA-ES, and ignore a user initializer for it"""
    if optimizer["optimizer"] != optimizers.cmaes.CMAES:
        return initializer
    if initializer is not None:
        warnings.warn(
            f"optimizer='{optimizers.cmaes.CMAES}' ignores the initializer. "
            "Set the step size with cmaes=dict(sigma0=...).",
            UserWarning,
            stacklevel=3,
        )
    return initializers.initializer(method=SamplingMethod.cmaes)


def _dry_run(  # noqa: PLR0913
    model: Callable[..., Any],
    parameters: list[Parameter],
    targets: list[Target],
    trainer: Trainer,
    initializer: Initializer,
    network: NFDict | None,
) -> tuple[dict[Any, Any], Any, dict[Any, Any], dict[Any, Any], Any]:
    """
    Run generative model in forward mode for a single epoch

    Parameters
    ----------
    model
        Generative model: a callable that takes one draw of the parameters
        and a key.

    parameters
        Named parameters from [`prior`][elicito.specs.prior].

    targets
        User-input from a target constructor such as
        [`quantiles`][elicito.specs.quantiles].

    trainer
        Training settings of [`Elicit`][elicito.elicit.Elicit].

    initializer
        User-input from [`initializer`][elicito.initializers.spec.initializer].

    network
        User-input from one of the methods implemented in the
        [`flow`][elicito.specs.flow].

    Returns
    -------
    :
        (elicited_statistics, prior_samples, model_simulations,
        target_quantities, prior_model)
    """
    init_matrix_slice = (
        None
        if initializer is None
        else initializers.methods.resolve_init_method(initializer).dry_run_slice(
            initializer, parameters, trainer
        )
    )

    prior_model = Priors(
        ground_truth=False,
        init_matrix_slice=init_matrix_slice,
        trainer=trainer,
        parameters=parameters,
        network=network,
        expert=None,  # type: ignore
        seed=trainer["seed"],
    )

    (elicited_statistics, prior_samples, model_simulations, target_quantities) = (
        models.simulate_and_elicit(
            prior_model=prior_model, model=model, targets=targets, seed=trainer["seed"]
        )
    )

    return (
        elicited_statistics,
        prior_samples,
        model_simulations,
        target_quantities,
        prior_model,
    )


class Elicit:
    """
    Configure the elicitation method
    """

    def __init__(  # noqa: PLR0913
        self,
        model: Any,
        targets: list[Target],
        parameters: dict[str, Parameter] | None = None,
        *,
        network: NFDict | None = None,
        initializer: Initializer | None = None,
        optimizer: Any = "auto",
        cmaes: dict[str, Any] | None = None,
        seeds: tuple[int, ...] = (0,),
        epochs: int = 600,
        B: int = 128,
        num_samples: int = 200,
        kappa: float = 0.0,
        verbose: bool = True,
        dry_run: bool = True,
        pool: Any = None,
    ):
        """
        Specify the elicitation method

        Parameters
        ----------
        model
            a PyMC model, or a callable for one draw. It takes the parameters
            as keyword arguments, named after the keys of ``parameters``, and
            the keyword argument ``key``, a JAX PRNG key for the draw. Bind
            other model arguments with `functools.partial`.
            The support for PyMC models is experimental.

        targets
            list of target quantities, specified with a target constructor
            such as [`quantiles`][elicito.specs.quantiles].

        parameters
            dict of priors from [`prior`][elicito.specs.prior], keyed by
            parameter name. Optional for a PyMC model: elicito reads its
            priors. A given dict replaces them.

        network
            normalizing flow from [`flow`][elicito.specs.flow].
            A network means a deep prior: one joint prior of all parameters.
            Without a network, elicito learns one parametric prior for each
            parameter.

        initializer
            specification of initialization settings using
            [`initializer`][elicito.initializers.spec.initializer].
            Used for parametric priors only. CMA-ES ignores it with a warning.

        optimizer
            ``"auto"`` uses CMA-ES for parametric priors and Adam for a deep
            prior. ``"cmaes"`` replaces the gradient descent by a CMA-ES search
            ([`cma_training`][elicito.optimizers.cmaes.cma_training]). It needs
            no gradient, and it can leave a local basin. It is available for
            parametric priors only. ``"adam"`` uses Adam with a learning rate
            of 0.1. For other settings, give an
            [optax](https://optax.readthedocs.io) optimizer, for example
            ``optax.adam(0.01)``. Each run starts with a new optimizer state.

        cmaes
            settings of the CMA-ES search. ``sigma0`` is the first step size
            on the unconstrained scale, one number for every coordinate. Give
            a dictionary ``{hyperparameter name: step size}`` if the
            hyperparameters do not live on the same scale. A name that is not
            given gets the default step size. ``popsize`` is the number of
            candidates in one generation of the first run. A run that
            stalls starts again with twice the population, inside the same
            budget; ``restarts=False`` gives one run. Ignored with a warning
            if the optimizer is not CMA-ES.

        seeds
            seeds of the training. One replication runs for each seed.

        epochs
            number of epochs. With CMA-ES, ``epochs`` is the budget in forward
            simulations, not the number of generations.

        B
            batch size.

        num_samples
            number of samples from the prior(s).

        kappa
            weight of the spread penalty. The penalty keeps a prior away from
            a point mass. Use it when a hyperparameter is not identified by
            the elicited statistics. A value of 0 disables the penalty.

        verbose
            show the training progress.

        dry_run
            run the generative model once in forward mode before the
            training. The print method then shows the shapes of all tensors.

        pool
            pooling of a panel of experts. ``None`` fits each expert alone.
            ``"complete"`` fits one prior for all experts.
            [`partial`][elicito.specs.partial] gives each expert an offset
            from the panel prior. Only a parametric prior can be pooled.

        Returns
        -------
        eliobj :
            specification of all settings to run the elicitation workflow and
            fit the eliobj.

        Raises
        ------
        ValueError
            a callable model and no ``parameters``.

            ``optimizer`` is not ``"auto"``, ``"cmaes"``, ``"adam"`` or an
            optax optimizer.

            ``optimizer="cmaes"`` is given with a ``network``.

            ``pool`` is given with a ``network``, or ``pool`` is not valid.

            with a ``network``, ``initializer`` is not None.

            with a ``network``, ``num_params`` of the network does not match
            the number of parameters.

            without a ``network``, ``initializer`` is None and the optimizer
            is not CMA-ES.

            multiple hyperparameters have the same name but are not shared by
            setting ``shared = True``.

            if ``hyperparams`` is specified in section ``initializer`` and a
            hyperparameter name (key in hyperparams dict) does not match any
            hyperparameter name specified in [`hyper`][elicito.specs.hyper].

        NotImplementedError
            [network] Currently only the standard normal distribution is
            implemented as base distribution. See
            [GitHub issue #35](https://github.com/florence-bockting/prior_elicitation/issues/35).

        """
        generator, params = _settings.model(model, parameters)
        targets = _settings.targets(targets, generator)
        seeds = _settings.seeds(seeds)
        pool = _settings.pool(pool, network, params)
        self.settings: dict[str, Any] = dict(
            network=network,
            initializer=initializer,
            optimizer=optimizer,
            cmaes=cmaes,
            seeds=seeds,
            epochs=epochs,
            B=B,
            num_samples=num_samples,
            kappa=kappa,
            verbose=verbose,
            dry_run=dry_run,
            pool=pool,
        )
        trainer = _settings.trainer(
            network, seeds, epochs, B, num_samples, kappa, verbose
        )
        optimizer = _settings.optimizer(optimizer, cmaes, network)
        initializer = _default_initializer(optimizer, initializer)

        _checks.check_elicit(
            generator,
            params,
            targets,
            trainer,
            optimizer,
            network,
            initializer,
        )

        self.model = generator
        self.parameters = params
        self.targets = targets
        # fit() sets the answers
        self.expert: ExpertDict | None = None
        self.trainer = trainer
        self.optimizer = optimizer
        self.network = network
        self.initializer = initializer

        self.temp_history: list[dict[str, Any]] = []
        self.temp_results: list[dict[str, Any]] = []

        # helper for subsequent checks
        self.dry_run = dry_run
        # overwrite global seed
        utils.SEED = self.trainer["seed"]

        if self.dry_run:
            (
                self.dry_elicits,
                self.dry_priors,
                self.dry_modelsims,
                self.dry_targets,
                self.dry_prior_model,
            ) = _dry_run(
                self.model,
                self.parameters,
                self.targets,
                self.trainer,
                self.initializer,  # type: ignore
                self.network,
            )

    def __str__(self) -> str:  # noqa: PLR0912
        """Return a readable summary of the object."""
        queries = {tar["name"]: tar["query"]["name"] for tar in self.targets}
        names_str = "\n".join(
            f"  - {name} -> {query}" for name, query in queries.items()
        )

        if hasattr(self, "results"):
            targets_str = names_str
        elif len(self.temp_results) != 0:
            res = self.temp_results[0]
            targets_str = "\n".join(
                f"  - {name} {tuple(res['target_quantities'][name].shape)} -> "
                f"{query} {tuple(res['elicited_statistics'][name].shape)}"
                for name, query in queries.items()
            )
        # unfitted eliobj with shape information due to dry run
        elif self.dry_run:
            targets_str = "\n".join(
                f"  - {name} {tuple(self.dry_targets[name].shape)} -> "
                f"{query} {tuple(self.dry_elicits[name].shape)}"
                for name, query in queries.items()
            )
        # unfitted eliobj without shape information
        else:
            targets_str = names_str

        if self.optimizer["optimizer"] == optimizers.cmaes.CMAES:
            sigma0 = self.optimizer.get("sigma0", optimizers.cmaes.DEFAULT_SIGMA0)
            if isinstance(sigma0, dict):
                # a step size per hyperparameter is too long for one line
                sigma0 = f"{len(sigma0)} values"
            opt_str = f"{optimizers.cmaes.CMAES}(sigma0={sigma0})"
        else:
            given = self.settings["optimizer"]
            if isinstance(given, str):
                # "adam", or "auto" with a network
                opt_str = f"{_settings.ADAM}(lr={_settings.ADAM_LEARNING_RATE})"
            else:
                opt_str = "optax optimizer"

        get_num_hyperpar: int | str
        if (self.trainer["method"] == "deep_prior") and (self.dry_run):
            weights = parameters.methods.get_method("deep_prior").trainable_variables(
                self.dry_prior_model
            )
            get_num_hyperpar = utils.compute_num_weights(
                [leaf.shape for leaf in jax.tree_util.tree_leaves(weights)]
            )

        elif self.trainer["method"] == "parametric_prior":
            get_num_hyperpar = sum(
                [
                    len(self.parameters[i]["hyperparams"])
                    for i in range(len(self.parameters))
                ]
            )
        else:
            get_num_hyperpar = "?"
            print("Number of hyperparameter in model can't be computed.")

        summary = (
            f"Model hyperparameters: {get_num_hyperpar}\n"
            f"Model parameters: {len(self.parameters)}\n"
            "Targets -> Elicited summaries (loss components)"
            f"{': ' + str(len(self.dry_elicits)) if self.dry_run else ''}\n"
            f"{targets_str}\n"
            f"Prior samples: {self.trainer['num_samples']}"
            f"{' ' + str(tuple(self.dry_priors.shape)) if self.dry_run else ''}\n"
            f"Batch size: {self.trainer['B']}\n"
            f"Epochs: {self.trainer['epochs']}\n"
            f"Method: {self.trainer['method']}\n"
            f"Seed: {self.trainer['seed']}\n"
            f"Optimizer: {opt_str}\n"
        )
        if self.trainer["method"] == "parametric_prior":
            if self.initializer is not None:
                summary += (
                    f"Initializer: (method: {self.initializer['method']}, "
                    f"iterations: {self.initializer['iterations']})\n"
                )
            else:
                summary += "Initializer: None\n"
        elif self.network is not None:
            net = self.network
            summary += (
                f"Network: flow, {net['num_layers']} layers of width {net['width']}\n"
            )
        else:
            summary += "Network: None\n"

        return summary

    def __repr__(self) -> str:
        """Return a readable representation of the object."""
        return self.__str__()

    def fit(
        self,
        experts: dict[str, Any],
        overwrite: bool = False,
    ) -> Any:
        """
        Fit the eliobj and learn prior distributions.

        Parameters
        ----------
        experts
            answers of the expert, keyed by target name, for example
            ``{"y_pred": [0.1, 0.5, 0.9]}``. To simulate the answers from a
            known prior instead, give the result of
            [`simulator`][elicito.specs.Expert.simulator].
            For a panel, give a dict of these answers, keyed by expert name.
            ``pool=`` of [`Elicit`][elicito.elicit.Elicit] sets how the panel
            is fitted. The fit of a panel is experimental.

        overwrite
            replace the results of an earlier fit. Without it, a fitted eliobj
            raises an error.

        Returns
        -------
        :
            learned priors, with methods to inspect them. A panel returns a
            ``Panel``.

        Raises
        ------
        ValueError
            The eliobj is already fitted and ``overwrite`` is ``False``.

        ValueError
            ``experts`` do not match the targets. The keys must be the target
            names.

            ``experts`` mix answers and experts.

        AssertionError
            ``ground_truth`` for simulating expert data has the wrong
            dimension.

        Examples
        --------
        >>> eliobj.fit({"y_pred": [0.1, 0.5, 0.9]})  # doctest: +SKIP

        >>> eliobj.fit(answers, overwrite=True)  # doctest: +SKIP

        """
        if _is_panel(experts):
            # check the answers before the old results are deleted
            for answers in experts.values():
                _checks.check_expert(_expert(answers), self.targets, self.parameters)
            warnings.warn(
                ExperimentalWarning("The fit of a panel of experts"), stacklevel=2
            )
            self._delete_results(overwrite)
            start = time.perf_counter()
            self.panel = self._fit_panel(experts)
            # wall time of all fits: one per expert, or the stages of the pool
            self.panel.fit_time = time.perf_counter() - start
            return self.panel
        if self.settings["pool"] is not None:
            warnings.warn(
                "pool= is ignored, because the answers are of one expert.",
                UserWarning,
                stacklevel=2,
            )

        # check the answers before the old results are deleted
        expert = _expert(experts)
        _checks.check_expert(expert, self.targets, self.parameters)

        self._delete_results(overwrite)
        self.expert = expert
        start = time.perf_counter()

        self.temp_results = []
        self.temp_history = []

        seeds = self.settings["seeds"]
        # one seed runs in this process
        if len(seeds) == 1:
            results, history = self.workflow(seeds[0])
            # include seed information into results
            results["seed"] = seeds[0]
            # save results in list attribute
            self.temp_history.append(history)
            self.temp_results.append(results)
        # run multiple replications
        else:
            # run training simultaneously for multiple seeds. Live tables from
            # several processes overwrite each other, so the workers send
            # their tables to the parent. It shows one row for each seed.
            # The loky context starts the queue server without fork, which
            # can deadlock in a multi-threaded process.
            with get_context("loky").Manager() as manager:
                queue = manager.Queue()
                table = SeedTable(seeds, queue, disable=self.trainer["progress"] == 0)
                try:
                    res = joblib.Parallel(n_jobs=min(len(seeds), os.cpu_count() or 1))(
                        joblib.delayed(run_in_worker)(self.workflow, seed, row, queue)
                        for row, seed in enumerate(seeds)
                    )
                finally:
                    table.close()

            for i, seed in enumerate(seeds):
                self.temp_results.append(res[i][0])
                self.temp_history.append(res[i][1])
                self.temp_results[i]["seed"] = seed

        self.results = _outputs.create_datatree(
            self.temp_history,
            self.temp_results,
            self.trainer,
            self.parameters,
            self.targets,
            self.expert,
        )
        # wall time of all replications, with the initialization
        self.results.attrs["fit_time"] = time.perf_counter() - start

        delattr(self, "temp_history")
        delattr(self, "temp_results")
        return Fit(self)

    def sample(
        self,
        num_samples: int | None = None,
        B: int | None = None,
        seed: int | None = None,
    ) -> Any:
        """
        Simulate from the learned prior

        The learned trainable variables, the generative model and the
        parameter definitions reproduce the prior samples, the model
        simulations, the target quantities and the elicited summaries. The
        method runs one forward pass per replication.

        Parameters
        ----------
        num_samples
            number of prior samples per batch. Default is the value used
            for training.

        B
            batch size. Default is the value used for training.

        seed
            seed of the forward pass. Default is the seed of the
            corresponding replication. With the default, and with the
            training values for **num_samples** and **B**, the samples
            equal those of the last training epoch.

        Returns
        -------
        :
            xr.DataTree with the groups prior, model, target_quantity and
            elicited_summary.

        Raises
        ------
        AttributeError
            eliobj has not been fitted yet.

        ValueError
            The stored weights do not match the trainable variables.

        Examples
        --------
        >>> samples = eliobj.sample(num_samples=1_000)  # doctest: +SKIP
        >>> el.plots.prior_marginals(samples)  # doctest: +SKIP
        """
        if not hasattr(self, "results"):
            msg = "No results found. Run 'eliobj.fit()' before 'eliobj.sample()'."
            raise AttributeError(msg)

        seeds = self.results.history_stats.seed_replication.values

        simulated = []
        for i, replication_seed in enumerate(seeds):
            run_seed = int(replication_seed) if seed is None else int(seed)
            trainer = dict(self.trainer)
            trainer["seed"] = run_seed
            if num_samples is not None:
                trainer["num_samples"] = num_samples
            if B is not None:
                trainer["B"] = B

            # the build seed sets the static permutations of a flow, so it
            # stays the seed of the replication; `seed` changes the draws only
            prior_model = self._learned_prior_model(i, trainer, int(replication_seed))

            (elicits, prior_sim, model_sim, target_quants) = models.simulate_and_elicit(
                prior_model=prior_model,
                model=self.model,
                targets=self.targets,
                seed=run_seed,
            )
            simulated.append(
                dict(
                    prior_samples=prior_sim,
                    model_samples=model_sim,
                    target_quantities=target_quants,
                    elicited_statistics=elicits,
                )
            )

        return _outputs.create_sample_tree(simulated, self.parameters)

    def _prior_model(self, trainer: Any, seed: int) -> Any:
        """Build the prior model; its weights are placeholders"""
        # the build step reads an initial value for every hyperparameter.
        # The caller overwrites them, so any number does.
        return parameters.priors.Priors(
            ground_truth=False,
            init_matrix_slice=defaultdict(lambda: jnp.array(0.0)),
            trainer=trainer,
            parameters=self.parameters,
            network=self.network,
            expert=self._answers(),
            seed=seed,
        )

    def _weight_names(self) -> list[str]:
        """Return the names of the learned weights in the results"""
        prior_model = self._prior_model(self.trainer, self.trainer["seed"])
        params, _ = eqx.partition(prior_model.init_priors, eqx.is_inexact_array)
        if self.trainer["method"] == "parametric_prior":
            return list(params)
        return [f"weight_{j}" for j in range(len(jax.tree_util.tree_leaves(params)))]

    def _learned_prior_model(
        self, replication: int, trainer: dict[str, Any], seed: int
    ) -> Any:
        """Rebuild the prior model of one replication with its learned weights"""
        weights = self.results["learned_weights"].to_dataset()
        prior_model = self._prior_model(trainer, seed)
        params, static = eqx.partition(prior_model.init_priors, eqx.is_inexact_array)
        leaves, treedef = jax.tree_util.tree_flatten(params)
        if len(leaves) != len(weights.data_vars):
            msg = (
                f"The model has {len(leaves)} trainable variables but"
                f" {len(weights.data_vars)} are stored in the results."
                " The results belong to a different model specification."
            )
            raise ValueError(msg)

        def stored(key: str) -> Any:
            return jnp.asarray(weights[key].sel(replication=replication).values)

        if self.trainer["method"] == "parametric_prior":
            # keyed by hyperparameter name
            learned = {name: stored(name) for name in params}
        else:
            # the float arrays of the flow, in their order
            learned = jax.tree_util.tree_unflatten(
                treedef, [stored(f"weight_{j}") for j in range(len(leaves))]
            )
        return eqx.tree_at(
            lambda p: p.init_priors, prior_model, eqx.combine(learned, static)
        )

    def hyperparameters(self, replication: int = 0) -> dict[str, float]:
        """
        Return the learned hyperparameter values

        The values belong to the prior that the fit returns, on the scale of
        the prior family.

        Parameters
        ----------
        replication
            index of the replication

        Returns
        -------
        :
            learned value of each hyperparameter, by name

        Raises
        ------
        AttributeError
            eliobj has not been fitted yet.

        ValueError
            The method is not ``"parametric_prior"``.

        Examples
        --------
        >>> eliobj.hyperparameters()  # doctest: +SKIP
        """
        if not hasattr(self, "results"):
            msg = (
                "No results found. Run 'eliobj.fit()' before"
                " 'eliobj.hyperparameters()'."
            )
            raise AttributeError(msg)
        if self.trainer["method"] != "parametric_prior":
            msg = "Only method='parametric_prior' has hyperparameters."
            raise ValueError(msg)

        seed = int(self.results.history_stats.seed_replication.values[replication])
        prior_model = self._learned_prior_model(replication, dict(self.trainer), seed)
        constraints = _constraints(self.parameters)
        return {
            name: float(constraints[name](value))
            for name, value in prior_model.init_priors.items()
        }

    def save(
        self,
        name: str | None = None,
        file: str | None = None,
        overwrite: bool = False,
    ) -> None:
        """
        Save the eliobj on disk, with its results if it was fitted

        The file is a netCDF file. It holds the data: the results, a fitted
        panel of experts, and the number settings. It holds no code: build
        the eliobj again from code, and pass it to
        [`load`][elicito.elicit.load] to read the file.

        Parameters
        ----------
        name
            file name of the eliobj. The file is
            ``./results/{method}/{name}_{seed}.nc``, with 'method'
            ``parametric_prior`` or ``deep_prior``, and 'seed' the first of
            the ``seeds`` of [`Elicit`][elicito.elicit.Elicit].

        file
            path of the file, with or without ``.nc``. If you give
            ``file``, ``name`` must be ``None``.

        overwrite
            replace a file that exists at the same path. Without it, an
            existing file raises an error.

        Raises
        ------
        AssertionError
            ``name`` and ``file`` are both given, or both ``None``.
        FileExistsError
            The file exists and ``overwrite`` is ``False``.

        Examples
        --------
        >>> eliobj.save(name="toymodel")  # doctest: +SKIP

        >>> eliobj.save(file="res/toymodel", overwrite=True)  # doctest: +SKIP

        """
        return _storage.save(self, name=name, file=file, overwrite=overwrite)

    def update(self, **kwargs: Any) -> None:
        """
        Update the inputs of the Elicit object

        Updating an eliobj resets its results.

        Parameters
        ----------
        **kwargs
            new values for the arguments of [`Elicit`][elicito.elicit.Elicit],
            for example ``epochs=200`` or ``optimizer="adam"``.

        Raises
        ------
        ValueError
            a keyword is not an argument of [`Elicit`][elicito.elicit.Elicit].

        Examples
        --------
        >>> eliobj.update(epochs=200)  # doctest: +SKIP

        """
        inputs = self._inputs()
        unknown = set(kwargs) - set(inputs)
        if unknown:
            msg = f"{sorted(unknown)} are not arguments of Elicit."
            raise ValueError(msg)
        inputs.update(kwargs)
        # CMA-ES ignores an initializer: drop it, unless it is given here
        new_optimizer = inputs["optimizer"]
        if "initializer" not in kwargs and isinstance(new_optimizer, str):
            if new_optimizer == optimizers.cmaes.CMAES or (
                new_optimizer == _settings.AUTO and inputs["network"] is None
            ):
                inputs["initializer"] = None

        # the constructor runs the checks before self changes
        updated = type(self)(**inputs)
        self.__dict__.clear()
        self.__dict__.update(updated.__dict__)
        if kwargs:
            print("INFO: Results have been reset.")

    def _delete_results(self, overwrite: bool) -> None:
        """Delete the results of an earlier fit; refuse without overwrite"""
        fitted = [name for name in ("results", "panel") if hasattr(self, name)]
        if fitted and not overwrite:
            msg = (
                "eliobj is already fitted. Use overwrite=True to fit it "
                "again and replace the results."
            )
            raise ValueError(msg)
        for name in fitted:
            delattr(self, name)

    def _inputs(self) -> dict[str, Any]:
        """Return the arguments that build this eliobj"""
        return dict(
            model=self.model,
            targets=self.targets,
            # Elicit takes the dict of priors, keyed by parameter name
            parameters={param["name"]: param for param in self.parameters},
            **self.settings,
        )

    def _statistics(self, answer: dict[str, Any]) -> dict[str, Any]:
        """Return the answers of one expert; an oracle is simulated"""
        expert = _expert(answer)
        _checks.check_expert(expert, self.targets, self.parameters)
        if not _is_oracle(answer):
            return answer
        data, _ = utils.get_expert_data(
            self.trainer,
            self.model,
            self.targets,
            expert,
            self.parameters,
            None,
            self.settings["seeds"][0],
        )
        # drop the batch axis: the joint fit adds it again
        return {name: value[0] for name, value in data.items()}

    def _fit_joint(
        self, inputs: dict[str, Any], answers: dict[str, Any], penalty: Any
    ) -> Fit:
        """Fit the expanded setup of a pooled panel"""
        eliobj = type(self)(**inputs)
        eliobj.trainer["penalty"] = penalty
        fit: Fit = eliobj.fit(answers)
        return fit

    def _joint_inputs(self, n: int) -> dict[str, Any]:
        """Return the arguments of the expanded setup of a pooled panel"""
        pool = self.settings["pool"]
        partial = pool != _settings.COMPLETE
        correlations = [
            t["output"]
            for t in self.targets
            if t["query"]["name"] == "pearson_correlation"
        ]
        inputs = {
            **self._inputs(),
            "pool": None,
            "model": _panel.Model(self.model, n, not partial, correlations),
            "targets": _panel.targets(self.targets, n),
        }
        if partial:
            inputs["parameters"] = {
                param["name"]: param
                for param in _panel.parameters(self.parameters, n, pool["over"])
            }
        return inputs

    def _fit_panel(self, experts: dict[str, dict[str, Any]]) -> Panel:
        """Fit a panel of experts, as the pool says"""
        names = list(experts)
        pool = self.settings["pool"]
        if len(names) == 1 and pool is not None:
            warnings.warn(
                "pool= is ignored, because the panel has one expert.",
                UserWarning,
                stacklevel=3,
            )
            pool = None
        if pool is None:
            fits = {
                name: type(self)(**{**self._inputs(), "pool": None}).fit(experts[name])
                for name in names
            }
            return Panel(names, None, self.parameters, fits=fits, eliobj=self)

        n = len(names)
        partial = pool != _settings.COMPLETE
        answers = _panel.answers([self._statistics(experts[name]) for name in names])
        inputs = self._joint_inputs(n)
        if not partial:
            joint = self._fit_joint(inputs, answers, None)
            return Panel(names, pool, self.parameters, joint=joint, eliobj=self)

        over = pool["over"]
        tau = pool["tau"]
        if tau is None:
            # stage 1: a weak ridge, so the offsets follow the experts
            weak = dict.fromkeys(over, TAU_STAGE1)
            stage1 = self._fit_joint(inputs, answers, _ridge(over, weak, n))
            hyper = stage1.hyperparameters()
            tau = {
                name: max(
                    float(
                        np.std(
                            [hyper[_panel.suffix(name, e)] for e in range(n)], ddof=1
                        )
                    ),
                    TAU_FLOOR,
                )
                for name in over
            }
        elif not isinstance(tau, dict):
            tau = dict.fromkeys(over, float(tau))
        joint = self._fit_joint(inputs, answers, _ridge(over, tau, n))
        return Panel(names, pool, self.parameters, joint=joint, tau=tau, eliobj=self)

    def _answers(self) -> ExpertDict:
        """Return the answers of the last fit"""
        if self.expert is None:
            msg = "The eliobj has no answers. Call fit(experts) first."
            raise ValueError(msg)
        return self.expert

    def workflow(self, seed: int) -> tuple[Any, ...]:
        """
        Build the main workflow of the prior elicitation method.

        Get expert data, initialize method, run optimization.
        Results are returned for further post-processing.

        Parameters
        ----------
        seed
            seed information used for reproducing results.

        Returns
        -------
        :
            results and history object of the optimization process.

        """
        expert = self._answers()
        # overwrite global seed
        # TODO test correct seed usage for parallel processing
        utils.SEED = seed

        # get expert data; use trainer seed
        # (and not seed from list)
        expert_elicits, expert_prior = utils.get_expert_data(
            self.trainer,
            self.model,
            self.targets,
            expert,
            self.parameters,
            self.network,
            self.trainer["seed"],
        )

        # the prior draws its samples with the seed in the trainer, so each
        # replication needs a trainer with its own seed
        trainer: Trainer = {**self.trainer, "seed": seed}

        # initialization of hyperparameter
        (init_prior_model, loss_list, init_matrix) = initializers.methods.init_prior(
            expert_elicits,
            self.initializer,
            self.parameters,
            trainer,
            self.optimizer,
            self.model,
            self.targets,
            self.network,
            expert,
            seed,
            self.trainer["progress"],
        )
        # run dag with optimal set of initial values
        # save results in corresp. attributes

        # the optimizer is either an optax optimizer, or the name of a
        # derivative-free search
        extra: dict[str, Any] = {}
        fit_method: Callable[..., tuple[dict[Any, Any], dict[Any, Any]]]
        if self.optimizer["optimizer"] == optimizers.cmaes.CMAES:
            fit_method = optimizers.cmaes.cma_training
            if self.initializer is not None:
                extra["default_sigma0"] = optimizers.cmaes.box_step_size(
                    initializers.methods.resolve_init_method(self.initializer),
                    self.initializer,
                    self.parameters,
                )
        else:
            fit_method = optimizers.sgd.sgd_training

        history, results = fit_method(
            expert_elicits,
            init_prior_model,
            trainer,
            self.optimizer,
            self.model,
            self.targets,
            self.parameters,
            seed,
            self.trainer["progress"],
            **extra,
        )
        # add some additional results
        results["expert_elicited_statistics"] = expert_elicits
        try:
            expert["ground_truth"]
        except KeyError:
            pass
        else:
            results["expert_prior_samples"] = expert_prior

        if self.trainer["method"] == "parametric_prior":
            results["init_loss_list"] = loss_list
            results["init_matrix"] = init_matrix

        return tuple((results, history))


def _answers_of(results: Any) -> ExpertDict:
    """Return the answers that a fit used, from its results"""
    oracle = "oracle" in results.children
    stats = results["oracle" if oracle else "expert"].to_dataset()
    # an oracle group also holds the prior samples of the ground truth
    names = [name for name in stats.data_vars if not (oracle and name == "prior")]
    # the answers of replication 0; the batch axis of one expert stays
    data: dict[str, Any] = {
        name: jnp.asarray(stats[name].isel(replication=0).values, jnp.float32)
        for name in names
    }
    return dict(data=data)


def _attach(eliobj: Elicit, results: Any) -> Elicit:
    """Give an eliobj the saved results of its fit, if they fit its priors"""
    results = results.copy()
    results.name = "results"
    eliobj.expert = _answers_of(results)
    expected = eliobj._weight_names()
    stored = list(results["learned_weights"].data_vars)
    if set(expected) != set(stored):
        msg = (
            "The saved results do not fit the eliobj. The priors of the eliobj"
            f" have the weights {sorted(expected)}, the file has {sorted(stored)}."
            " Build the eliobj with the priors of the saved fit."
        )
        raise ValueError(msg)
    eliobj.results = results
    return eliobj


def _check_specs(eliobj: Elicit, info: dict[str, Any]) -> None:
    """Raise if the priors, targets or flow of the eliobj differ from the saved ones"""
    for kind, current in (
        ("priors", _storage.priors(eliobj)),
        ("targets", _storage.targets(eliobj)),
    ):
        stored = info[kind]
        differ = sorted(
            name
            for name in set(current) | set(stored)
            if current.get(name) != stored.get(name)
        )
        if differ:
            msg = (
                f"The saved results do not fit the eliobj. The {kind} {differ}"
                f" differ: the file has {[stored.get(n) for n in differ]}, the eliobj"
                f" has {[current.get(n) for n in differ]}. Build the eliobj with the"
                f" {kind} of the saved fit."
            )
            raise ValueError(msg)
    network = _storage.plain(eliobj.network)
    if network != info["network"]:
        msg = (
            f"The saved results do not fit the eliobj. The file has the flow"
            f" {info['network']}, the eliobj has {network}. Build the eliobj with"
            " the flow of the saved fit."
        )
        raise ValueError(msg)


def _load_panel(eliobj: Elicit, data: Any, info: dict[str, Any]) -> Panel:
    """Rebuild the saved panel on the loaded eliobj"""
    names = info["experts"]
    n = len(names)
    pool = eliobj.settings["pool"]
    # the fit of a panel of one expert ignores the pool, and so does load
    if _storage.plain(pool) != info["pool"] and n > 1:
        msg = (
            f"The file holds a panel with pool={info['pool']}, but the eliobj has"
            f" pool={pool}. Build the eliobj with the pool of the saved fit."
        )
        raise ValueError(msg)
    if info["pool"] is None:
        fits = {
            name: Fit(
                _attach(
                    type(eliobj)(**{**eliobj._inputs(), "pool": None}),
                    data[f"fits/{i}"],
                )
            )
            for i, name in enumerate(names)
        }
        eliobj.panel = Panel(names, None, eliobj.parameters, fits=fits, eliobj=eliobj)
        return eliobj.panel

    joint = type(eliobj)(**eliobj._joint_inputs(n))
    tau = info["tau"]
    if pool != _settings.COMPLETE:
        # the penalty is code: rebuild it from the saved spread of the offsets
        joint.trainer["penalty"] = _ridge(pool["over"], tau, n)
    eliobj.panel = Panel(
        names,
        pool,
        eliobj.parameters,
        joint=Fit(_attach(joint, data["joint"])),
        tau=tau,
        eliobj=eliobj,
    )
    return eliobj.panel


def load(file: str, eliobj: Elicit) -> "Elicit | Fit | Panel":
    """
    Load a saved ``eliobj``

    The file holds the data of the fit, not the code. Build the ``eliobj``
    again, with the same model, targets and priors, and pass it. ``load``
    returns a copy with the saved results; ``eliobj`` stays unfitted.

    Parameters
    ----------
    file
        path of the file that [`save`][elicito.elicit.Elicit.save] wrote.

    eliobj
        the [`Elicit`][elicito.elicit.Elicit] object of the saved fit,
        built from code.

    Returns
    -------
    result :
        the [`Fit`][elicito.fit.Fit] if the ``eliobj`` was fitted, the
        ``Panel`` if it was fitted to a panel of experts, else the
        [`Elicit`][elicito.elicit.Elicit] object.

    Raises
    ------
    ValueError
        The file is not a netCDF file of elicito 0.10 or newer, or the saved
        results do not fit the priors, the targets, the method or the pool of
        ``eliobj``. The code of the model, of a callable in a target, of a
        custom query and of a loss cannot be checked.

    Warns
    -----
    UserWarning
        The seeds, epochs, ``B``, ``num_samples`` or ``kappa`` of ``eliobj``
        differ from the saved ones. The loaded ``eliobj`` takes the saved
        values.

    Examples
    --------
    >>> fit = el.load("res/toymodel.nc", eliobj)  # doctest: +SKIP
    """
    data, info = _storage.read(file)
    method = eliobj.trainer["method"]
    if info["method"] != method:
        msg = (
            f"The file holds a fit with the {info['method']} method, but the"
            f" eliobj uses the {method} method. Build the eliobj with the priors"
            " of the saved fit."
        )
        raise ValueError(msg)
    _check_specs(eliobj, info)

    saved = {**info["settings"], "seeds": tuple(info["settings"]["seeds"])}
    differ = [
        key
        for key in saved
        if _storage.plain(eliobj.settings[key]) != _storage.plain(saved[key])
    ]
    if differ:
        warnings.warn(
            f"The settings {', '.join(differ)} of the eliobj differ from the saved"
            " ones. The loaded eliobj takes the saved values.",
            UserWarning,
            stacklevel=2,
        )
    loaded = type(eliobj)(**{**eliobj._inputs(), **saved})
    if "panel" in info:
        panel = _load_panel(loaded, data, info["panel"])
        panel.fit_time = info["panel"].get("fit_time")
        return panel
    if info["fitted"]:
        return Fit(_attach(loaded, data))
    return loaded
