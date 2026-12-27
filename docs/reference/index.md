# Function reference

This page lists the functions of `elicito` by task. Each name links to its full entry,
with all arguments. The examples in the docs import the package as `el`:

```python
import elicito as el
```

If you are new to `elicito`, start with the [tutorials](../tutorials/index.md).

## Set up the elicitation

| Function | What it does |
| :-- | :-- |
| [`el.Elicit`][elicito.elicit.Elicit] | puts the model, the priors and the questions together, with all settings of the fit |
| [`eliobj.update`][elicito.elicit.Elicit.update] | changes arguments of an `Elicit` object, and deletes its results |

## Describe the prior

| Function | What it does |
| :-- | :-- |
| [`el.prior`][elicito.specs.prior] | sets the prior family of one parameter, and names its hyperparameters |
| [`el.hyper`][elicito.specs.hyper] | sets the bounds of a hyperparameter, or shares it between priors |
| [`el.flow`][elicito.specs.flow] | sets the normalizing flow that learns a joint prior |

## Ask the expert

| Function | What it does |
| :-- | :-- |
| [`el.quantiles`][elicito.specs.quantiles] | asks for quantiles of a model output |
| [`el.correlation`][elicito.specs.correlation] | asks for the correlations between the parameters |
| [`el.identity`][elicito.specs.identity] | asks for draws of a model output |
| [`el.custom`][elicito.specs.custom] | asks for a statistic that you define |
| [`el.losses.MMD2`][elicito.losses.MMD2] | compares two samples: the maximum mean discrepancy |
| [`el.losses.L2`][elicito.losses.L2] | compares two values: the norm of their difference |

## Fit

| Function | What it does |
| :-- | :-- |
| [`eliobj.fit`][elicito.elicit.Elicit.fit] | takes the answers of the expert, or of a panel, and learns the prior |
| [`el.expert.simulator`][elicito.specs.Expert.simulator] | simulates the answers from a known prior, to test your setup |
| [`el.initializer`][elicito.initializers.spec.initializer] | sets how a gradient optimizer finds its start values |
| [`el.initializers.uniform`][elicito.initializers.sampling.uniform] | sets the range of the start values |
| [`el.utils.gumbel_softmax_trick`][elicito.utils.gumbel_softmax_trick] | samples smooth counts, so that a gradient optimizer can learn from a discrete likelihood |

## Look at the results

For one expert, `eliobj.fit` returns a `Fit` object, here called `fit`.

| Function | What it does |
| :-- | :-- |
| [`fit.summary`][elicito.fit.Fit.summary] | returns the learned priors and their fit to the expert |
| [`fit.hyperparameters`][elicito.fit.Fit.hyperparameters] | returns the learned hyperparameters by name |
| [`fit.sample`][elicito.fit.Fit.sample] | simulates parameters and model outputs from the learned prior |
| [`fit.best`][elicito.fit.Fit.best] | returns the index of the replication with the lowest loss (the first seed has the index 0) |
| [`fit.results`][elicito.fit.Fit.results] | holds the stored results of all seeds |
| [`fit.eliobj`][elicito.fit.Fit.eliobj] | holds the `Elicit` object of the fit |
| [`el.utils.add_derived`][elicito.utils.add_derived] | adds a parameter that you compute from other parameters to the samples |
| [`eliobj.save`][elicito.elicit.Elicit.save] | saves the results in a file |
| [`el.load`][elicito.elicit.load] | loads the results from a file |

## Plots

Each plot is a method of `fit.plot`. The plots need the extra `plots`.

| Function | What it shows |
| :-- | :-- |
| [`fit.plot.elicits`][elicito.plots.elicits] | the answers of the expert against the statistics of the learned prior |
| [`fit.plot.loss`][elicito.plots.loss] | the loss in each epoch |
| [`fit.plot.hyperparameter`][elicito.plots.hyperparameter] | the hyperparameters in each epoch |
| [`fit.plot.marginals`][elicito.plots.marginals] | the mean and the standard deviation of a joint prior in each epoch |
| [`fit.plot.prior_marginals`][elicito.plots.prior_marginals] | the learned prior of each parameter, for each seed that did not fail |
| [`fit.plot.prior_joint`][elicito.plots.prior_joint] | the learned priors, and each pair of parameters |
| [`fit.plot.priorpredictive`][elicito.plots.priorpredictive] | the distribution of a model output under the learned prior |
| [`fit.plot.prior_averaging`][elicito.plots.prior_averaging] | the average of the priors of all seeds, with the weight of each seed |
| [`fit.plot.initialization`][elicito.plots.initialization] | the start values that the initialization tried |

## Panels

For a panel of experts, `eliobj.fit` returns a `Panel` object, here called `panel`.
What it holds depends on the argument `pool` of `el.Elicit`:

- Without pooling (`pool=None`), `panel["name"]` returns the `Fit` of one expert.
- With pooling, the panel has one joint fit, and `panel.plot` has its plots.

| Function | What it does |
| :-- | :-- |
| [`el.partial`][elicito.specs.partial] | sets which hyperparameters differ between the experts, for the argument `pool` of `el.Elicit` |
| [`panel.hyperparameters`][elicito.fit.Panel.hyperparameters] | returns the hyperparameters of the panel, or of one expert |
| [`panel.offsets`][elicito.fit.Panel.offsets] | returns how far each expert is from the panel |
| [`panel.population_prior`][elicito.fit.Panel.population_prior] | samples the prior of the whole panel |
| [`panel.plot`][elicito.fit.Panel.plot] | has the plots of the joint fit; only with pooling |

## PyMC

Import the module first: `from elicito.adapter import pymc`.

| Function | What it does |
| :-- | :-- |
| [`pymc.model`][elicito.adapter.pymc.model] | translates a PyMC model into a model for `el.Elicit` |
| [`pymc.parameters`][elicito.adapter.pymc.parameters] | reads the priors of a PyMC model |
| [`pymc.set_hyperparameters`][elicito.adapter.pymc.set_hyperparameters] | writes the learned hyperparameters into the PyMC model |

The page [Supported PyMC functions](pymc-supported-functions.md) lists the
distributions and the functions that a PyMC model can use.

## Modules

The [list of all modules](../api/elicito/index.md) also has the internal functions.

| Module | What it contains |
| :-- | :-- |
| [`el.specs`][elicito.specs] | the functions for the priors, the questions and the panel |
| [`el.queries`][elicito.specs.Queries] | the settings behind the questions; use the functions in "Ask the expert" instead |
| [`el.expert`][elicito.specs.Expert] | the simulated expert |
| [`el.targets`][elicito.targets] | the statistics of the simulations |
| [`el.losses`][elicito.losses] | the loss functions |
| [`el.models`][elicito.models] | the simulation from the prior to the statistics |
| [`el.parameters`][elicito.parameters] | the parametric and the joint priors |
| [`el.initializers`][elicito.initializers] | the initialization methods |
| [`el.optimizers`][elicito.optimizers] | CMA-ES and the gradient optimizers |
| [`el.plots`][elicito.plots] | the plot functions |
| [`el.types`][elicito.types] | the types of the arguments |
| [`el.utils`][elicito.utils] | helper functions |
