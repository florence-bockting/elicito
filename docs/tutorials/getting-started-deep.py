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
# In this tutorial, we learn a **joint prior** for a linear regression from
# expert data. The expert expects that two model parameters are correlated.
# We do not choose a prior family. A **normalizing flow**, a neural network,
# learns the joint distribution of all model parameters.
#
# At the end, we have this prior:
#
# ![Learned joint prior of the three model parameters](../../graphics/getting-started-deep-goal.png)
#
# The diagonal shows the prior of each parameter.
# The other panels show pairs of parameters.
# The tilted cloud of `beta0` and `beta1` is their correlation.
#
# We go through six steps:
#
# 1. Write the model.
# 2. Declare the parameters.
# 3. Choose the questions for the expert.
# 4. Get the expert data.
# 5. Learn the prior.
# 6. Check the result.
#
# Before you start, read
# [Getting started with parametric priors][getting-started-with-parametric-priors].
# It explains the model, the targets and the check of a fit in more detail.
# This tutorial runs in a few minutes on a laptop, without a GPU.
#
# First, we import the packages.

# %%
from typing import Any

import jax
import jax.numpy as jnp
import numpyro.distributions as dist
import optax

import elicito as el

# %% [markdown]
# ## Step 1: Write the model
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
# `elicito` learns $\lambda$, the weights of the flow.
#
# The model is the same function as in the first tutorial. It simulates the
# outcome at three values of the predictor: $X_0$, $X_1$ and $X_2$.

# %%
X = jnp.array([0.84, 1.68, 2.51])


def model(beta0: Any, beta1: Any, sigma: Any, *, key: Any) -> dict[str, Any]:
    """Simulate the outcome for one draw of the parameters"""
    epred = beta0 + beta1 * X
    ypred = dist.Normal(epred, sigma).sample(key)
    return dict(y_X0=ypred[0], y_X1=ypred[1], y_X2=ypred[2], ypred=ypred, epred=epred)


model(beta0=5.0, beta1=2.0, sigma=7.0, key=jax.random.key(0))

# %% [markdown]
# ## Step 2: Declare the parameters
#
# Next, we name each parameter. `el.prior()` without a family declares a
# parameter of the joint prior. The noise $\sigma$ must be positive, so we set
# a lower bound.

# %%
parameters = {
    "beta0": el.prior(),
    "beta1": el.prior(),
    "sigma": el.prior(lower=0.0),
}

# %% [markdown]
# ## Step 3: Choose the questions for the expert
#
# We ask for the same target quantities as in the first tutorial, and add a
# question about the correlations:
#
# | target quantity | question to the expert |
# | :-- | :-- |
# | outcome at $X_0$, $X_1$ and $X_2$ | 5%, 25%, 50%, 75% and 95% quantiles |
# | $R^2$, the share of variance that the predictor explains | 5%, 25%, 50%, 75% and 95% quantiles |
# | model parameters | correlation of each pair |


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
    el.quantiles("R2", output=r_squared, probs=PROBS, weight=10.0),
    el.correlation("cor", weight=0.1),
]

# %% [markdown]
# The weights set how much each target counts. At the start of the training, the
# outcome quantiles dominate the total loss. The loss of $R^2$ is small, because
# $R^2$ lies between 0 and 1. A weight of 10 makes it count more.
#
# ## Step 4: Get the expert data
#
# For this tutorial, we simulate the expert. The expert expects a correlation
# of -0.5 between `beta0` and `beta1`: a higher intercept goes with a smaller
# slope. A multivariate normal distribution describes this expectation.
# We use it only to create the expert data.

# %%
expert_prior = {
    # the joint distribution of beta0 and beta1
    "betas": dist.MultivariateNormal(
        loc=jnp.array([5.0, 2.0]),
        covariance_matrix=jnp.array([[1.0, -0.5], [-0.5, 1.0]]),
    ),
    "sigma": dist.HalfNormal(scale=7.0),
}

expert = el.expert.simulator(ground_truth=expert_prior, num_samples=10_000)

# %% [markdown]
# For the data of a real expert, see
# [Use the data of a real expert][use-the-data-of-a-real-expert].
#
# ## Step 5: Learn the prior
#
# First, we set the size of the flow: three coupling layers, each with two
# dense layers of 64 units.

# %%
network = el.flow(num_layers=3, width=64, depth=2)

# %% [markdown]
# Then, we put everything together.
#
# - `network` tells `elicito` to learn a joint prior.
# - `optimizer` is an [optax](https://optax.readthedocs.io) optimizer. A flow has
#   many weights, so we use gradient descent. The learning rate starts at 0.001 and
#   falls to zero. The clipping limits the size of each step.
# - `epochs` is the number of gradient steps.

# %%
EPOCHS = 1500

eliobj = el.Elicit(
    model,
    targets,
    parameters,
    network=network,
    optimizer=optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adam(optax.cosine_decay_schedule(0.001, EPOCHS)),
    ),
    seeds=(2025,),
    epochs=EPOCHS,
)
eliobj

# %% [markdown]
# Notice the first line of the summary. The flow has about 53,000 weights. The
# parametric prior of the first tutorial has five hyperparameters.
#
# Now, we start the training. It takes about four minutes.

# %%
fit = eliobj.fit(expert)

# %%
fit

# %% [markdown]
# Notice the three rows `cor`. They are the correlations of the pairs
# (`beta0`, `beta1`), (`beta0`, `sigma`) and (`beta1`, `sigma`).
# The summary has no table of hyperparameters, because the weights of a flow
# have no meaning of their own.
#
# ## Step 6: Check the result
#
# ### Did the training converge?
#
# First, we look at the loss.

# %%
fit.plot.loss(figsize=(7, 3));

# %% [markdown]
# The loss falls and then stays flat.
#
# Next, we look at the mean and the standard deviation of each parameter.
# They replace the plot of the hyperparameters.

# %%
fit.plot.marginals(figsize=(8.5, 3.5));

# %% [markdown]
# Each line settles on one value. Notice that the lines need more epochs than
# the loss. Look at both plots before you stop the training.
#
# ### Does the prior reproduce the expert data?
#
# This is the most important check.

# %%
fit.plot.elicits(cols=3, figsize=(8, 4.8));

# %% [markdown]
# The quantiles lie close to the diagonal. For the correlations, the plot shows
# the expert value and the learned value of each pair next to each other.
#
# ### Which prior did we learn?

# %%
fit.plot.prior_joint();

# %% tags=["hide"]
import matplotlib.pyplot as plt

fig, _ = fit.plot.prior_joint()
fig.savefig("../graphics/getting-started-deep-goal.png", dpi=150)
plt.close(fig)

# %% [markdown]
# This is the plot from the introduction. The cloud of `beta0` and `beta1` is
# tilted, as the expert expects. Independent priors cannot show this.
#
# Notice also two details that the expert did not ask for: a small peak of `sigma` at
# zero, and a few very large values. We chose no prior family, so no family makes the
# density smooth, and the expert data hardly limit these regions. For example, the
# highest quantile that we ask for is 95%. If you need a certain shape, use a
# parametric prior.
#
# The axes show the central 99% of the draws of each parameter. The note below the
# plot gives the full range of the parameters with extreme draws. They are part of the
# prior. To see them, use `fit.plot.prior_joint(central=None)`.
#
# ## Next steps
#
# You have learned a joint prior with a normalizing flow, and checked that it
# reproduces the expert data.
#
# - [A prior for a panel of experts][a-prior-for-a-panel-of-experts] combines the data of several experts.
# - [Save and load the eliobj][save-and-load-the-eliobj] keeps the fit for later.
