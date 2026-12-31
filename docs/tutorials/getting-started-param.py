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

# %% [markdown] editable=true slideshow={"slide_type": ""}
# # Getting started with parametric priors
#
# In this tutorial, we learn a prior for a linear regression from expert data.
# The expert does not state the prior.
# The expert states which outcomes they expect.
# `elicito` finds a prior that reproduces these statements.
#
# At the end, we have a prior for each model parameter, and this plot:
#
# ![Expert data against the statistics of the learned prior](../../graphics/getting-started-param-goal.png)
#
# Each point is one statement of the expert.
# A point on the diagonal means that the learned prior reproduces the statement.
#
# We go through six steps:
#
# 1. Write the model.
# 2. Choose the prior families.
# 3. Choose the questions for the expert.
# 4. Get the expert data.
# 5. Learn the prior.
# 6. Check the result.
#
# Before you start, [install `elicito`][installation].
# The tutorial runs in a few minutes on a laptop, without a GPU.

# %% tags=["hide"]
import joblib


def _warm() -> None:
    import elicito  # noqa: F401


joblib.Parallel(n_jobs=4)(joblib.delayed(_warm)() for _ in range(4))

# %% [markdown]
# First, we import the packages.

# %%
from typing import Any

import jax
import jax.numpy as jnp
import numpyro.distributions as dist

import elicito as el

# %% [markdown]
# ## Step 1: Write the model
#
# We use a linear regression with one predictor $X$:
#
# $$
# \begin{align*}
#     \beta_0 &\sim \text{Normal}(\mu_0, \sigma_0) \\
#     \beta_1 &\sim \text{Normal}(\mu_1, \sigma_1) \\
#     \sigma &\sim \text{HalfNormal}(\sigma_2) \\
#     \mu &= \beta_0 + \beta_1 X \\
#     y_{pred} &\sim \text{Normal}(\mu, \sigma)
# \end{align*}
# $$
#
# We do not know $\mu_0$, $\sigma_0$, $\mu_1$, $\sigma_1$ and $\sigma_2$.
# They are the **hyperparameters** that `elicito` learns.
#
# We ask the expert about the outcome at a low, a medium and a high value of
# the predictor: $X_0$, $X_1$ and $X_2$.
#
# The model is a function. It receives one draw of the parameters and a JAX
# random `key`. It returns a dictionary with the quantities that we need later.

# %%
X = jnp.array([0.84, 1.68, 2.51])


def model(beta0: Any, beta1: Any, sigma: Any, *, key: Any) -> dict[str, Any]:
    """Simulate the outcome for one draw of the parameters"""
    epred = beta0 + beta1 * X
    ypred = dist.Normal(epred, sigma).sample(key)
    return dict(y_X0=ypred[0], y_X1=ypred[1], y_X2=ypred[2], ypred=ypred, epred=epred)


# %% [markdown]
# Now, we call the model once to check it.

# %%
model(beta0=5.0, beta1=2.0, sigma=7.0, key=jax.random.key(0))

# %% [markdown]
# Notice that each of `y_X0`, `y_X1` and `y_X2` is one number.
# We write the model for one draw. `elicito` runs it for many draws.
# [Specify the generative model][specify-the-generative-model] shows more options.
#
# ## Step 2: Choose the prior families
#
# Next, we give each parameter a prior family, and a name for each
# hyperparameter of that family.

# %%
parameters = {
    "beta0": el.prior(dist.Normal, loc="mu0", scale="sigma0"),
    "beta1": el.prior(dist.Normal, loc="mu1", scale="sigma1"),
    "sigma": el.prior(dist.HalfNormal, scale="sigma2"),
}

# %% [markdown]
# `elicito` keeps each scale positive, because the family requires it.
#
# ## Step 3: Choose the questions for the expert
#
# A **target quantity** is a quantity that the expert can judge.
# We use four of them, and ask for quantiles of each one:
#
# | target quantity | question to the expert |
# | :-- | :-- |
# | outcome at $X_0$, $X_1$ and $X_2$ | 5%, 25%, 50%, 75% and 95% quantiles |
# | $R^2$, the share of variance that the predictor explains | 5%, 50% and 95% quantiles |
#
# $R^2$ helps to separate the effect of the predictor from the noise.
# The model does not return $R^2$, so we write a function for it.
# `elicito` passes the model outputs `ypred` and `epred` to this function by name.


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
# A loss measures the distance between the expert data and the model.
# The outcomes use the default loss, the
# [maximum mean discrepancy][maximum-mean-discrepancy-mmd].
# $R^2$ uses a squared distance, `L2`, with half the weight.
#
# ## Step 4: Get the expert data
#
# For this tutorial, we simulate the expert.
# We choose a prior for this expert, and `elicito` computes the quantiles that
# the expert would state. We use this prior only to create the expert data.

# %%
expert_prior = {
    "beta0": dist.Normal(loc=5.0, scale=1.0),
    "beta1": dist.Normal(loc=2.0, scale=1.0),
    "sigma": dist.HalfNormal(scale=7.0),
}

expert = el.expert.simulator(ground_truth=expert_prior, num_samples=10_000)

# %% [markdown]
# The last section shows how to use the data of a real expert.
#
# ## Step 5: Learn the prior
#
# Now, we put the model, the targets and the parameters together.
#
# - `seeds` repeats the training once for each seed. Each repeat is a **replication**.
# - `epochs` is the training budget.
# - `kappa` keeps a prior from collapsing to a single value.
#
# [`Elicit`][elicito.elicit.Elicit] lists all settings.

# %%
eliobj = el.Elicit(
    model, targets, parameters, seeds=(2025, 2026, 2027, 2028), epochs=1600, kappa=0.1
)
eliobj

# %% [markdown]
# Notice that the summary lists five hyperparameters and four targets.
#
# Then, we start the training. It takes less than a minute.

# %%
fit = eliobj.fit(expert)

# %% [markdown]
# We print the result.

# %%
fit

# %% [markdown]
# Notice the table `Fit to expert`. It has one row for each expert quantile.
# The columns `expert` and `elicited` are close to each other in every row.
#
# ## Step 6: Check the result
#
# ### Did the training converge?
#
# First, we look at the loss. Each line is one replication.

# %%
fit.plot.loss(figsize=(7, 3));

# %% [markdown]
# Notice that every line falls fast and then stays flat. The training converged.
# The x-axis has one point for each generation of the optimizer, not for each epoch.
#
# Next, we look at the hyperparameters.

# %%
fit.plot.hyperparameter(cols=3, figsize=(8, 4.5));

# %% [markdown]
# Notice that the lines of the four replications end close together, so the
# result does not depend much on the seed. The lines of `sigma0` differ most.
# Replications can also end at different values, if several priors reproduce the
# expert data equally well.
#
# ### Does the prior reproduce the expert data?
#
# This is the most important check. It is the plot from the introduction.

# %%
fit.plot.elicits(cols=4, figsize=(9, 2.6));

# %% tags=["hide"]
import matplotlib.pyplot as plt

fig, _ = fit.plot.elicits(cols=4, figsize=(9, 2.6))
fig.savefig("../graphics/getting-started-param-goal.png", dpi=150)
plt.close(fig)

# %% [markdown]
# Notice that all points lie on the diagonal or very close to it.
# The learned prior reproduces the expert data.
#
# ### Which prior did we learn?

# %%
fit.plot.prior_marginals(cols=3, figsize=(8, 2.4));

# %% [markdown]
# Each line is the prior of one replication.
# Notice that the four priors are similar, but not equal. All of them reproduce
# the expert data.
#
# This is expected. Different hyperparameters can lead to the same expert
# quantiles, so the expert data often do not identify one single prior.
# For this reason, we do not compare the learned hyperparameters with the values
# of the simulated expert. A difference does not mean that the training failed.
# The check that counts is the comparison with the expert data.
#
# Last, we look at $R^2$ under the learned prior.

# %%
fit.plot.priorpredictive(target="R2");

# %% [markdown]
# ## Use the data of a real expert
#
# A real expert gives numbers. We write them in a dictionary, with one entry
# for each target, and pass it to `fit()`.
#
# An `Elicit` object holds one fit, so we make a new one with the same settings.

# %%
expert_data = {
    "y_X0": [-12.5, -0.6, 3.3, 7.1, 19.1],
    "y_X1": [-11.2, 1.5, 5.0, 8.8, 20.4],
    "y_X2": [-9.3, 3.1, 6.8, 10.5, 23.3],
    "R2": [0.001, 0.09, 0.96],
}

eliobj_real = el.Elicit(
    model, targets, parameters, seeds=(2025, 2026, 2027, 2028), epochs=1600, kappa=0.1
)
fit_real = eliobj_real.fit(expert_data)

# %% [markdown]
# Again, we check whether the learned prior reproduces the expert data.

# %%
fit_real.plot.elicits(cols=4, figsize=(9, 2.6));

# %% [markdown]
# Notice that the points lie close to the diagonal again.
#
# ## Next steps
#
# You have learned a prior from expert data, and checked that it reproduces them.
#
# - [Getting started with a non-parametric joint prior][getting-started-with-a-non-parametric-joint-prior] learns a prior without a prior family.
# - [A prior for a panel of experts][a-prior-for-a-panel-of-experts] combines the data of several experts.
# - The [how-to guides][how-to-guides] solve one task each, for example a PyMC model.
