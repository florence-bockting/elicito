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
# # Use a discrete likelihood
#
# This guide shows how to learn a prior for a model with a discrete likelihood,
# such as a Binomial. The optimizer decides how the model samples the counts:
#
# | optimizer | how the model samples |
# | :-- | :-- |
# | CMA-ES, the default for a parametric prior | directly from the likelihood |
# | a gradient optimizer, such as Adam | with the Gumbel-softmax trick |
#
# A deep prior always needs a gradient optimizer. For a parametric prior, use
# CMA-ES.

# %% [markdown]
# ## Imports

# %%
from typing import Any

import jax
import jax.numpy as jnp
import numpyro.distributions as dist
import optax

import elicito as el

# %% [markdown]
# ## Write the model
#
# This guide uses a logistic regression. The outcome $y$ is the number of
# successes in 30 trials, at three values of the predictor $X$:
#
# $$
# \begin{align*}
#     \beta_0 &\sim \text{Normal}(\mu_0, \sigma_0) \\
#     \beta_1 &\sim \text{Normal}(\mu_1, \sigma_1) \\
#     p &= \text{sigmoid}(\beta_0 + \beta_1 X) \\
#     y &\sim \text{Binomial}(30, p)
# \end{align*}
# $$
#
# The model samples the Binomial directly:

# %%
X = jnp.array([-1.0, 0.0, 1.0])
TRIALS = 30


def model(beta0: Any, beta1: Any, *, key: Any) -> dict[str, Any]:
    """Simulate the number of successes for one draw of the parameters"""
    p = jax.nn.sigmoid(beta0 + beta1 * X)
    return dict(y=dist.Binomial(TRIALS, probs=p).sample(key))


model(beta0=0.0, beta1=0.5, key=jax.random.key(0))

# %% [markdown]
# ## Get the expert data
#
# We ask the expert for five quantiles of the number of successes, at each
# value of the predictor. The answers are counts:

# %%
parameters = {
    "beta0": el.prior(dist.Normal, loc="mu0", scale="sigma0"),
    "beta1": el.prior(dist.Normal, loc="mu1", scale="sigma1"),
}
targets = [
    el.quantiles(f"y_X{i}", output="y", select=i, probs=(0.05, 0.25, 0.50, 0.75, 0.95))
    for i in range(3)
]
expert_data = {
    "y_X0": [7, 11, 14, 17, 21],
    "y_X1": [9, 13, 16, 18, 22],
    "y_X2": [10, 14, 17, 20, 23],
}

# %% [markdown]
# ## Fit with CMA-ES
#
# CMA-ES needs no gradient, so the model needs no change. The fit takes one to
# two minutes:

# %%
eliobj = el.Elicit(model, targets, parameters, epochs=300, verbose=False)
fit = eliobj.fit(expert_data)
fit

# %% [markdown]
# Compare the quantiles of the learned prior with the answers of the expert:

# %%
fit.plot.elicits(cols=3, figsize=(6, 2));

# %% [markdown]
# ## Fit with a gradient optimizer
#
# A gradient cannot pass through a discrete sample. The Gumbel-softmax trick
# ([Jang et al., 2016](https://doi.org/10.48550/arXiv.1611.01144)) replaces the
# counts by smooth samples, which have a gradient.
#
# ### Choose the temperature
#
# The temperature `temp` sets how smooth the samples are. A high temperature
# also makes their spread too small. Compare the standard deviations before you
# choose a value:

# %%
likelihood = dist.Binomial(TRIALS, probs=0.5)
keys = jax.random.split(jax.random.key(0), 10_000)

print(f"Binomial:   sd = {jnp.sqrt(likelihood.variance):.2f}")
for temp in (1.6, 0.5, 0.1):
    smooth = jax.vmap(
        lambda key: el.utils.gumbel_softmax_trick(
            likelihood, TRIALS, key=key, temp=temp
        )
    )(keys)
    print(f"temp = {temp}: sd = {smooth.std():.2f}")

# %% [markdown]
# > **Warning:** if the temperature is too high, the learned prior is too wide.
# > The smooth samples spread less than the counts of the expert, and the prior
# > makes up for the difference.
#
# A low temperature makes the gradients noisier. We use `temp=0.1`.
#
# ### Change the model
#
# Replace `sample()` by `el.utils.gumbel_softmax_trick`. Its second argument is
# the largest possible count:


# %%
def model_smooth(beta0: Any, beta1: Any, *, key: Any) -> dict[str, Any]:
    """Simulate a smooth number of successes for one draw of the parameters"""
    p = jax.nn.sigmoid(beta0 + beta1 * X)
    y = el.utils.gumbel_softmax_trick(
        dist.Binomial(TRIALS, probs=p), TRIALS, key=key, temp=0.1
    )
    return dict(y=y)


model_smooth(beta0=0.0, beta1=0.5, key=jax.random.key(0))

# %% [markdown]
# A Poisson has no largest count. Choose one that the outcome rarely exceeds,
# because the smooth samples never exceed it.
#
# ### Fit the model
#
# Adam also needs an initializer.
# [Choose an initialization method][choose-an-initialization-method] helps you
# to pick one.

# %%
eliobj_adam = el.Elicit(
    model_smooth,
    targets,
    parameters,
    optimizer=optax.chain(optax.clip_by_global_norm(1.0), optax.adam(0.05)),
    initializer=el.initializer(
        method="sobol",
        iterations=32,
        distribution=el.initializers.uniform(radius=1.0, mean=0.0),
    ),
    epochs=300,
    verbose=False,
)
fit_adam = eliobj_adam.fit(expert_data)
fit_adam

# %%
fit_adam.plot.elicits(cols=3, figsize=(6, 2));

# %% [markdown]
# ## Compare the two fits
#
# Both fits use the same answers, so you can compare the learned priors:

# %%
print("CMA-ES:", fit.hyperparameters())
print("Adam:  ", fit_adam.hyperparameters())

# %% [markdown]
# The two priors are close, but not identical. Another seed also changes the
# learned scales by a few hundredths. To see how much your result depends on the
# seed, give more than one, for example `seeds=(0, 1, 2)`.
