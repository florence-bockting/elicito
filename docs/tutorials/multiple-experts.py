# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.16.6
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # A prior for a panel of experts
#
# > **Experimental:** the fit of a panel is not yet validated in simulation
# > studies. The API can change.
#
# In this tutorial, we learn a prior for a linear regression from the data of
# five experts. The experts do not agree. `elicito` learns a prior for each
# expert, and one prior for the whole panel: the **population prior**.
#
# At the end, we have this plot:
#
# ![Prior of each expert and the population prior](../../graphics/getting-started-panel-goal.png)
#
# Each line is the prior of one expert.
# The grey area is the population prior: the prior of a new expert from the same panel.
#
# We go through six steps:
#
# 1. Write the model.
# 2. Choose the prior families.
# 3. Choose the questions for the experts.
# 4. Get the expert data.
# 5. Learn the priors.
# 6. Check the result.
#
# Before you start, read
# [Getting started with parametric priors][getting-started-with-parametric-priors].
# It explains the first three steps in more detail.
# The tutorial runs in about five minutes on a laptop, without a GPU.

# %% tags=["hide"]
import joblib


def _warm() -> None:
    import elicito  # noqa: F401


joblib.Parallel(n_jobs=4)(joblib.delayed(_warm)() for _ in range(4))

# %% [markdown]
# First, we import the packages.

# %%
from typing import Any

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpyro.distributions as dist

import elicito as el

# %% [markdown]
# ## Step 1: Write the model
#
# The model is the same function as in the first tutorial. It simulates the
# outcome at three values of the predictor: $X_0$, $X_1$ and $X_2$.
# We write it for one expert. `elicito` runs it for each expert.

# %%
X = jnp.array([0.84, 1.68, 2.51])


def model(beta0: Any, beta1: Any, sigma: Any, *, key: Any) -> dict[str, Any]:
    """Simulate the outcome for one draw of the parameters"""
    epred = beta0 + beta1 * X
    ypred = dist.Normal(epred, sigma).sample(key)
    return dict(y_X0=ypred[0], y_X1=ypred[1], y_X2=ypred[2], ypred=ypred, epred=epred)


# %% [markdown]
# ## Step 2: Choose the prior families
#
# The prior families are also the same. Every expert gets a prior of these families.

# %%
parameters = {
    "beta0": el.prior(dist.Normal, loc="mu0", scale="sigma0"),
    "beta1": el.prior(dist.Normal, loc="mu1", scale="sigma1"),
    "sigma": el.prior(dist.HalfNormal, scale="sigma2"),
}

# %% [markdown]
# ## Step 3: Choose the questions for the experts
#
# We ask every expert the questions of the first tutorial: quantiles of the
# outcome at $X_0$, $X_1$ and $X_2$, and quantiles of $R^2$, the share of
# variance that the predictor explains.


# %%
def r_squared(ypred: Any, epred: Any) -> Any:
    """Compute the share of variance that the predictor explains"""
    var_epred = jnp.var(epred)
    var_noise = jnp.var(ypred - epred)
    return var_epred / (var_epred + var_noise)


PROBS = (0.05, 0.25, 0.50, 0.75, 0.95)

targets = [
    el.quantiles("y_X0", probs=PROBS),
    el.quantiles("y_X1", probs=PROBS),
    el.quantiles("y_X2", probs=PROBS),
    el.quantiles("R2", output=r_squared, loss=el.losses.L2, weight=0.5),
]

# %% [markdown]
# ## Step 4: Get the expert data
#
# For this tutorial, we simulate the five experts. We choose a prior for each
# expert, and use it only to create the expert data.
#
# The experts disagree about the intercept `beta0`: they expect values from 1 to 10.
# They almost agree about the slope `beta1`.


# %%
def simulate_expert(intercept: float, slope: float) -> Any:
    """Simulate an expert who expects this intercept and this slope"""
    expert_prior = {
        "beta0": dist.Normal(loc=intercept, scale=1.0),
        "beta1": dist.Normal(loc=slope, scale=1.0),
        "sigma": dist.HalfNormal(scale=7.0),
    }
    return el.expert.simulator(ground_truth=expert_prior, num_samples=10_000)


experts = {
    "expert 1": simulate_expert(intercept=1.0, slope=2.0),
    "expert 2": simulate_expert(intercept=3.0, slope=1.5),
    "expert 3": simulate_expert(intercept=5.0, slope=2.5),
    "expert 4": simulate_expert(intercept=6.0, slope=1.0),
    "expert 5": simulate_expert(intercept=10.0, slope=2.0),
}

# %% [markdown]
# A panel is a dictionary with one entry for each expert. It can have any size.
# For a real expert, replace the simulated expert by a dictionary of numbers, as in
# [Use the data of a real expert][use-the-data-of-a-real-expert].
#
# ## Step 5: Learn the priors
#
# The setting `pool` tells `elicito` how to combine the experts.
# With `el.partial(over=["mu0", "mu1"])`:
#
# - The panel has one value of `mu0` and one value of `mu1`.
# - Each expert gets an **offset** from these two values.
# - All experts share `sigma0`, `sigma1` and `sigma2`.
#
# The spread of the offsets is called `tau`. It measures the disagreement in the panel.

# %%
eliobj = el.Elicit(
    model,
    targets,
    parameters,
    pool=el.partial(over=["mu0", "mu1"]),
    seeds=(2025, 2026, 2027, 2028),
    epochs=3000,
    kappa=0.1,
)

# %% [markdown]
# Now, we start the training. `elicito` fits the panel twice: the first fit
# estimates `tau`, and the second fit uses it.
# [A panel of experts][a-panel-of-experts] explains why.

# %%
panel = eliobj.fit(experts)

# %%
panel

# %% [markdown]
# The row `panel` shows the values of the panel. The other rows add the offset of each expert.
# Notice that the rows differ in `mu0` and `mu1` only.
#
# The line `tau` shows the disagreement. It is much larger for `mu0` than for
# `mu1`: the experts disagree about the intercept, and almost agree about the slope.
#
# ## Step 6: Check the result
#
# ### Did the training converge?
#
# We look at the loss and at the hyperparameters. Each line is one replication.

# %%
panel.plot.loss(figsize=(7, 3));

# %%
panel.plot.hyperparameter(cols=5, figsize=(10, 6));

# %% [markdown]
# The loss falls and then stays flat. For most hyperparameters, the four lines
# end close together. The lines of `sigma0` do not: two end between 1 and 1.5,
# and two end near 0. Different values of `sigma0` can reproduce the expert data
# almost equally well.
# Look at this plot before you lower `epochs`.
#
# The plot `mu0, expert 1` shows the offset of expert 1 from `mu0`.
#
# ### Do the priors reproduce the expert data?
#
# This is the most important check. Each row is one expert.

# %%
panel.plot.elicits(cols=4, figsize=(9, 11));

# %% [markdown]
# The points of every expert lie on the diagonal or close to it. The median of
# $R^2$ differs most, for example for expert 4.
#
# Partial pooling is a compromise. The experts share the scales, and the second
# fit pulls each offset toward zero. So the priors need not match every answer exactly.
#
# ### Which priors did we learn?
#
# Last, we plot the prior of each expert and the population prior.
# `panel.hyperparameters()` returns the values of one expert.
# `panel.population_prior()` returns samples of the population prior.

# %%
population = panel.population_prior()
expert_values = {name: panel.hyperparameters(name) for name in panel.experts}

fig, axes = plt.subplots(1, 2, figsize=(9, 3))
for j, ax in enumerate(axes):
    samples = population[f"beta{j}"].values
    ax.hist(samples, bins=60, density=True, color="0.85", label="population prior")
    grid = jnp.linspace(samples.min(), samples.max(), 300)
    for name, values in expert_values.items():
        prior = dist.Normal(values[f"mu{j}"], values[f"sigma{j}"])
        ax.plot(grid, jnp.exp(prior.log_prob(grid)), label=name)
    ax.set(title=f"beta{j}", yticks=[])
    ax.spines[["left", "right", "top"]].set_visible(False)
axes[1].legend(frameon=False, fontsize="small")
fig.tight_layout();

# %% tags=["hide"]
fig.savefig("../graphics/getting-started-panel-goal.png", dpi=150)

# %% [markdown]
# This is the plot from the introduction. The priors of `beta0` lie far apart,
# so the population prior is much wider than the prior of one expert.
# The priors of `beta1` almost overlap, so the population prior is only a little wider.
#
# If your analysis needs one prior, use the population prior. It holds the
# uncertainty of each expert and the disagreement between them.
#
# ## Next steps
#
# You have learned a prior for each expert and a population prior for the panel,
# and checked that the priors reproduce the expert data.
#
# - [A panel of experts][a-panel-of-experts] explains the offsets and the two fits.
# - `pool=None` fits each expert alone. `pool="complete"` learns one prior for all experts.
#   [`Elicit`][elicito.elicit.Elicit] lists all settings.
# - [Save and load the eliobj][save-and-load-the-eliobj] keeps the fit for later.
