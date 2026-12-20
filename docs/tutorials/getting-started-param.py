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
# In this tutorial, we learn a prior for a linear regression from expert knowledge.
# The expert does not state the prior.
# The expert states what they expect to observe.
# `elicito` finds the prior that reproduces these expectations.
#
# We go through five steps:
#
# 1. Write the generative model.
# 2. Give each model parameter a prior family with hyperparameters.
# 3. Define the target quantities that we ask the expert about.
# 4. Learn the hyperparameters with CMA-ES.
# 5. Check the result with the diagnostic plots.

# %% tags=["hide"]
import joblib


def _warm() -> None:
    import elicito  # noqa: F401


joblib.Parallel(n_jobs=4)(joblib.delayed(_warm)() for _ in range(4))

# %% [markdown]
# ## Imports

# %%
from functools import partial
from typing import Any

import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist

import elicito as el

# %% [markdown]
# ## The model
#
# ### Probabilistic model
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
# ### Design matrix
#
# The predictor takes the values $0, 1, \dots, N-1$. We divide it by its
# standard deviation. We then ask the expert about the outcome at three
# values of the predictor: its 25th ($X_0$), 50th ($X_1$) and 75th ($X_2$)
# percentile.


# %%
def X_design(N: int, quantiles: list[float]) -> Any:
    """
    Compute the design matrix

    Parameters
    ----------
    N
        number of observations

    quantiles
        percentiles of the scaled predictor, from 0 to 100

    Returns
    -------
    :
        design matrix with one row per percentile
    """
    X = np.arange(N, dtype=np.float32)
    X_scaled = X / X.std()
    X_sel = np.percentile(X_scaled, quantiles)
    design = np.stack([np.ones(X_sel.shape), X_sel], -1)
    return jnp.asarray(design, dtype=jnp.float32)


X_design(N=30, quantiles=[25, 50, 75])

# %% [markdown]
# ### Generative model
#
# The generative model is a class with a `__call__` method. It receives one
# draw of the parameters, by name, and a JAX random `key`. It returns a
# dictionary with every quantity that a target can use.
# Bind every other argument, such as the design matrix, with
# `functools.partial`.
#
# `elicito` runs the model for every draw with `jax.vmap`. Write the model
# for one draw: each parameter is a scalar.


# %%
class ToyModel:
    """
    Generative model of the linear regression
    """

    def __call__(  # noqa: PLR0913
        self, beta0: Any, beta1: Any, sigma: Any, design_matrix: Any, *, key: Any
    ) -> dict[str, Any]:
        """
        Compute the target quantities from the generative model

        Parameters
        ----------
        beta0, beta1, sigma
            one draw of the model parameters

        design_matrix
            design matrix

        key
            JAX random key of this draw

        Returns
        -------
        :
            dictionary with the target quantities
        """
        # linear predictor
        epred = design_matrix @ jnp.stack([beta0, beta1])

        # prior predictive distribution
        ypred = dist.Normal(epred, sigma).sample(key)

        # outcome at the three selected predictor values
        y_X0, y_X1, y_X2 = ypred[0], ypred[1], ypred[2]

        return dict(y_X0=y_X0, y_X1=y_X1, y_X2=y_X2, ypred=ypred, epred=epred)


# %%
model = partial(ToyModel(), design_matrix=X_design(N=30, quantiles=[25, 50, 75]))

# %% [markdown]
# ## Model parameters
#
# Each model parameter gets a prior family. Each hyperparameter of that
# family is a value that `elicito` learns.
#
# | parameter | prior family | hyperparameters | constraint |
# | :-- | :-- | :-- | :-- |
# | intercept $\beta_0$ | Normal | $\mu_0$, $\sigma_0$ | $\sigma_0 > 0$ |
# | slope $\beta_1$ | Normal | $\mu_1$, $\sigma_1$ | $\sigma_1 > 0$ |
# | noise $\sigma$ | HalfNormal | $\sigma_2$ | $\sigma_2 > 0$ |
#
# [`el.prior`][elicito.specs.prior] takes the family and names each
# hyperparameter. The constraint of a hyperparameter comes from the family:
# a scale is positive.

# %%
parameters = {
    "beta0": el.prior(dist.Normal, loc="mu0", scale="sigma0"),
    "beta1": el.prior(dist.Normal, loc="mu1", scale="sigma1"),
    "sigma": el.prior(dist.HalfNormal, scale="sigma2"),
}

# titles for the plots, in the order of the hyperparameters above
TITLES = [r"$\mu_0$", r"$\sigma_0$", r"$\mu_1$", r"$\sigma_1$", r"$\sigma_2$"]

# %% [markdown]
# ## Target quantities and elicitation techniques
#
# A **target quantity** is a quantity that the expert can judge. The
# **elicitation technique** is the question that we ask the expert about it.
#
# | target quantity | elicitation technique | discrepancy measure | weight |
# | :-- | :-- | :-- | --: |
# | $y \mid X_0$, $y \mid X_1$, $y \mid X_2$ | quantiles $Q_p$, $p = 5, 25, 50, 75, 95$ | MMD² with energy kernel | 1.0 |
# | $R^2$ | quantiles $Q_p$, $p = 5, 50, 95$ | L2 loss | 0.5 |
#
# The model does not return $R^2$. The function `custom_r2` computes it from
# the model output of one draw. `elicito` matches its arguments to the keys
# of the model output by name.


# %%
def custom_r2(ypred: Any, epred: Any) -> Any:
    """Compute the coefficient of determination"""
    var_epred = jnp.var(epred)
    # variance of the difference between ypred and epred
    var_diff = jnp.var(ypred - epred)
    var_total = var_epred + var_diff
    # variance of the linear predictor divided by the total variance
    return var_epred / var_total


PROBS = (0.05, 0.25, 0.50, 0.75, 0.95)

targets = [
    el.quantiles("y_X0", probs=PROBS),
    el.quantiles("y_X1", probs=PROBS),
    el.quantiles("y_X2", probs=PROBS),
    el.quantiles("R2", output=custom_r2, loss=el.losses.L2, weight=0.5),
]

# %% [markdown]
# ## Expert elicitation
#
# We do not ask a real expert. We define a ground truth, the **oracle**, and
# simulate the answers that the oracle gives. Because we know the true
# prior, we can later see whether `elicito` recovers it.

# %%
ground_truth = {
    "beta0": dist.Normal(loc=5.0, scale=1.0),
    "beta1": dist.Normal(loc=2.0, scale=1.0),
    "sigma": dist.HalfNormal(scale=7.0),
}

expert = el.expert.simulator(ground_truth=ground_truth, num_samples=10_000)

# %% [markdown]
# ## Training
#
# We learn the hyperparameters with **CMA-ES**, the default for a parametric prior.
# We give three settings:
#
# - `seeds` runs one replication for each seed, in parallel.
#   The replications show if the result depends on the seed.
# - `epochs` is the budget in forward simulations.
#   The loss curve has one point per CMA-ES generation.
# - `kappa` keeps a prior from collapsing to a point mass.
#
# [`Elicit`][elicito.elicit.Elicit] lists all settings.

# %%
eliobj = el.Elicit(
    model, targets, parameters, seeds=(2025, 2026, 2027, 2028), epochs=800, kappa=0.1
)

# %% [markdown]
# Print the `eliobj` to see a summary of the settings.

# %%
eliobj

# %%
fit = eliobj.fit(expert)

# %% [markdown]
# `fit()` returns a `Fit` object. Print it to see a summary of the result.

# %%
fit

# %% [markdown]
# ## Results
#
# ### Convergence of the loss
#
# The loss must decrease and then stay flat. Each line is one replication.

# %%
fit.plot.loss(figsize=(7, 3));

# %% [markdown]
# ### Convergence of the hyperparameters
#
# Each hyperparameter must settle on one value. When the replications settle
# on the same value, the result does not depend on the seed.

# %%
fit.plot.hyperparameter(titles=TITLES, cols=5, figsize=(11, 2.4));

# %% [markdown]
# ### Expert expectations
#
# Each point compares one elicited quantile of the expert with the same
# quantile of the learned model. The points lie on the diagonal when the
# learned prior reproduces the expert data.

# %%
fit.plot.elicits(cols=4, figsize=(9, 2.6));

# %% [markdown]
# ### Learned prior distributions

# %%
fit.plot.prior_marginals(cols=3, figsize=(8, 2.4));

# %% [markdown]
# ### Prior predictive distribution of $R^2$

# %%
fit.plot.priorpredictive(target="R2");

# %% [markdown]
# ### Averaged prior over the replications
#
# The four replications give four priors. The plot averages them. The
# weight of a replication comes from its mean loss over the last 30 history
# points.

# %%
fit.plot.prior_averaging();

# %% [markdown]
# ## Use the answers of a real expert
#
# A real expert gives the answers as numbers.
# Give them to `fit()` as a dictionary.
# The key of each answer is the name of its target.

# %%
expert_dat = {
    "y_X0": [-12.5, -0.6, 3.3, 7.1, 19.1],
    "y_X1": [-11.2, 1.5, 5.0, 8.8, 20.4],
    "y_X2": [-9.3, 3.1, 6.8, 10.5, 23.3],
    "R2": [0.001, 0.09, 0.96],
}

eliobj_dat = el.Elicit(
    model, targets, parameters, seeds=(2025,), epochs=800, verbose=False
)

fit_dat = eliobj_dat.fit(expert_dat)

# %% [markdown]
# Check that the learned prior reproduces the answers.

# %%
fit_dat.plot.elicits(cols=4, figsize=(9, 2.6));

# %% [markdown]
# ## Next steps
#
# We learned a parametric prior from the answers of one expert.
# We checked it with the diagnostic plots.
#
# - [Getting started with a non-parametric joint prior][getting-started-with-a-non-parametric-joint-prior] learns a prior without a prior family.
# - [A prior for a panel of experts][a-prior-for-a-panel-of-experts] combines the answers of several experts.
# - The [how-to guides][how-to-guides] solve one task each, for example a PyMC model.
