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
# # Getting started with a non-parametric joint prior
#
# In this tutorial, we learn a **non-parametric joint prior** for a linear regression from expert knowledge.
# The expert does not state the prior.
# The expert states what they expect to observe.
# `elicito` finds the prior that reproduces these expectations.
#
# A parametric prior gives each model parameter a prior family.
# A non-parametric joint prior has no prior family.
# A normalizing flow learns the joint distribution of all model parameters.
#
# We go through six steps:
#
# 1. Write the generative model.
# 2. Declare the model parameters without a prior family.
# 3. Define the target quantities that we ask the expert about.
# 4. Set up the normalizing flow.
# 5. Learn the weights of the flow with gradient descent.
# 6. Check the result with the diagnostic plots.

# %% [markdown]
# ## Imports

# %%
from functools import partial
from typing import Any

import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import optax

import elicito as el

# %% [markdown]
# ## The model
#
# ### Probabilistic model
#
# We use a linear regression with one predictor $X$. The prior $p_\lambda$
# is a joint distribution of the three model parameters:
#
# $$
# \begin{align*}
#     (\beta_0, \beta_1, \sigma) &\sim p_\lambda(\cdot) \\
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

    def __call__(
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
# Each model parameter gets a name, but no prior family. The values that
# `elicito` learns are the weights $\lambda$ of the normalizing flow.
#
# | parameter | constraint |
# | :-- | :-- |
# | intercept $\beta_0$ | none |
# | slope $\beta_1$ | none |
# | noise $\sigma$ | $\sigma > 0$ |
#
# `el.prior()` without a family declares a parameter of the joint prior.
# `lower=0.0` constrains $\sigma$ to positive values.

# %%
parameters = {
    "beta0": el.prior(),
    "beta1": el.prior(),
    "sigma": el.prior(lower=0.0),
}


# %% [markdown]
# ## Target quantities and elicitation techniques
#
# A **target quantity** is a quantity that the expert can judge. The
# **elicitation technique** is the question that we ask the expert about it.
#
# | target quantity | elicitation technique | discrepancy measure | weight |
# | :-- | :-- | :-- | --: |
# | $y \mid X_0$, $y \mid X_1$, $y \mid X_2$ | quantiles $Q_p$, $p = 5, 25, 50, 75, 95$ | MMD² with energy kernel | 1.0 |
# | $R^2$ | quantiles $Q_p$, $p = 5, 25, 50, 75, 95$ | MMD² with energy kernel | 10.0 |
# | model parameters | correlation | L2 loss | 0.1 |
#
# The model does not return $R^2$. The function `custom_r2` computes it from
# the model output of one draw. `elicito` matches its arguments to the keys
# of the model output by name.
#
# The expert assumes that the model parameters are independent. The
# correlation target therefore pulls each correlation to zero.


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
    el.quantiles("R2", output=custom_r2, probs=PROBS, weight=10.0),
    el.correlation("cor", weight=0.1),
]

# %% [markdown]
# ## Expert elicitation
#
# We do not ask a real expert. We define a ground truth, the **oracle**, and
# simulate the answers that the oracle gives. We use the ground truth only to
# create these answers. Different priors can lead to the same answers, so we
# later check whether the learned prior reproduces the answers.

# %%
ground_truth = {
    "beta0": dist.Normal(loc=5.0, scale=1.0),
    "beta1": dist.Normal(loc=2.0, scale=1.0),
    "sigma": dist.HalfNormal(scale=7.0),
}

expert = el.expert.simulator(ground_truth=ground_truth, num_samples=10_000)

# %% [markdown]
# ## Normalizing flow
#
# The normalizing flow transforms samples from a standard normal base
# distribution into samples from the joint prior. It has one output for each
# model parameter. [`el.flow`][elicito.specs.flow] sets its size: three
# coupling layers, each with two dense layers of 128 units.

# %%
network = el.flow(num_layers=3, width=128, depth=2)

# %% [markdown]
# ## Training
#
# We learn the weights of the flow with the **Adam** gradient descent.
#
# - `network` makes the prior a deep prior: `elicito` learns a normalizing flow.
# - The default Adam learning rate is 0.1. The flow needs a smaller one, so
#   give an [optax](https://optax.readthedocs.io) optimizer. Gradient
#   clipping keeps one large step from breaking the flow.
# - `initializer=None`: the flow starts from its own random weights.
#
# > **Note:** CMA-ES does not support a deep prior. The flow has too many
# > weights for a search without a gradient.

# %%
eliobj = el.Elicit(
    model,
    targets,
    parameters,
    network=network,
    optimizer=optax.chain(optax.clip_by_global_norm(1.0), optax.adam(0.0001)),
    seeds=(2025,),
    epochs=500,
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
# The loss must decrease and then stay flat.

# %%
fit.plot.loss(figsize=(7, 3));

# %% [markdown]
# ### Convergence of the prior marginals
#
# A deep prior has no hyperparameter to plot. The plot shows the mean and
# the standard deviation of each prior marginal. Each must settle on one
# value.

# %%
fit.plot.marginals(figsize=(8.5, 3.5));

# %% [markdown]
# ### Expert expectations
#
# Each point compares one elicited quantile of the expert with the same
# quantile of the learned model. The points lie on the diagonal when the
# learned prior reproduces the expert data.

# %%
fit.plot.elicits(cols=5, figsize=(11, 2.4));

# %% [markdown]
# ### Learned prior distributions

# %%
fit.plot.prior_marginals(cols=3, figsize=(8, 2.4));

# %% [markdown]
# ### Learned joint prior
#
# The joint prior shows the dependence between the model parameters. The
# expert assumes independence, so the pairs must show no correlation.

# %%
fit.plot.prior_joint();

# %% [markdown]
# ## Next steps
#
# We learned a joint prior with a normalizing flow.
# We checked its marginals and its correlations with the plots.
#
# - [Getting started with parametric priors][getting-started-with-parametric-priors] gives each parameter a prior family.
# - The [how-to guides][how-to-guides] solve one task each, for example saving the `eliobj`.
