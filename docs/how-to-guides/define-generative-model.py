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
# # Specify the generative model
#
# This guide shows how to write the generative model that you give to
# [`el.Elicit`][elicito.elicit.Elicit].
#
# The generative model takes the parameters and returns the quantities that the
# expert judges. Write it for **one draw** of the parameters. `elicito` runs it
# for many draws.
#
# If you have a PyMC model, you do not need this guide. Give the PyMC model to
# `el.Elicit`, as [Use a PyMC model][use-a-pymc-model] shows.

# %% [markdown]
# ## Imports

# %%
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpyro.distributions as dist

import elicito as el

# %% [markdown]
# ## Write the model
#
# This guide uses a linear regression. The expert judges the outcome at three
# values of the predictor.

# %%
X = jnp.array([-1.0, 0.0, 1.0])


def model(beta0: Any, beta1: Any, sigma: Any, *, key: Any) -> dict[str, Any]:
    """Simulate the outcome for one draw of the parameters"""
    epred = beta0 + beta1 * X
    ypred = dist.Normal(epred, sigma).sample(key)
    return dict(ypred=ypred, epred=epred)


# %% [markdown]
# A model follows these rules:
#
# - **Parameters:** it takes each parameter by name. A univariate parameter is
#   one number. A multivariate parameter is a vector.
# - **Randomness:** it takes the argument `key`, a JAX random key. Give this key
#   to `sample()`.
# - **Outputs:** it returns a dictionary. Each entry is a model output with a
#   name, and holds one number or one array.
# - **Libraries:** it computes with `jax.numpy` and NumPyro, not with NumPy.
#
# ## Test the model
#
# Call the model for one draw, before you fit it.

# %%
model(beta0=5.0, beta1=2.0, sigma=1.0, key=jax.random.key(0))

# %% [markdown]
# Each output has three values, one for each value of the predictor. There is
# no axis for the draws.
#
# ## Ask the expert about a model output
#
# A target reads a model output by its name. If the output is an array,
# `select` picks one value of its last axis:

# %%
parameters = {
    "beta0": el.prior(dist.Normal, loc="mu0", scale="sigma0"),
    "beta1": el.prior(dist.Normal, loc="mu1", scale="sigma1"),
    "sigma": el.prior(dist.HalfNormal, scale="sigma2"),
}
targets = [
    el.quantiles(f"y_X{i}", output="ypred", select=i, probs=(0.25, 0.50, 0.75))
    for i in range(3)
]

eliobj = el.Elicit(model, targets, parameters)

# %% [markdown]
# Without `select`, `el.quantiles` pools the three values into one distribution.
#
# `el.Elicit` checks the arguments of the model.
# [If elicito rejects the model](#if-elicito-rejects-the-model) lists the errors.
#
# ## Give data to the model
#
# The model above reads `X` from the script. To use one model with
# different data, make the data an argument:


# %%
def regression(
    beta0: Any, beta1: Any, sigma: Any, X: Any, *, key: Any
) -> dict[str, Any]:
    """Simulate the outcome at the values X of the predictor"""
    epred = beta0 + beta1 * X
    return dict(ypred=dist.Normal(epred, sigma).sample(key), epred=epred)


# %% [markdown]
# `elicito` passes only the parameters and `key`. Set each other argument with
# `functools.partial`:

# %%
model_wide = partial(regression, X=jnp.array([-2.0, 0.0, 2.0]))

model_wide(beta0=5.0, beta1=2.0, sigma=1.0, key=jax.random.key(0))

# %% [markdown]
# ## Sample more than once
#
# The same key always gives the same random numbers. If the model calls
# `sample()` more than once, split the key first. In this example, each
# observation belongs to a group with its own intercept:


# %%
def model_groups(beta0: Any, tau: Any, sigma: Any, *, key: Any) -> dict[str, Any]:
    """Simulate one observation in each of three groups"""
    key_group, key_y = jax.random.split(key)
    intercepts = dist.Normal(beta0, tau).expand([3]).sample(key_group)
    ypred = dist.Normal(intercepts, sigma).sample(key_y)
    return dict(ypred=ypred)


model_groups(beta0=5.0, tau=2.0, sigma=1.0, key=jax.random.key(0))

# %% [markdown]
# > **Warning:** if you use one key for both calls, the two samples depend on
# > each other. `elicito` cannot see this mistake.
#
# ## Write the model as a class
#
# A class with a `__call__` method also works. Give `el.Elicit` an instance,
# not the class:


# %%
class Regression:
    """Linear regression at fixed values of the predictor"""

    def __init__(self, X: Any) -> None:
        self.X = X

    def __call__(
        self, beta0: Any, beta1: Any, sigma: Any, *, key: Any
    ) -> dict[str, Any]:
        """Simulate the outcome for one draw of the parameters"""
        epred = beta0 + beta1 * self.X
        return dict(ypred=dist.Normal(epred, sigma).sample(key), epred=epred)


eliobj = el.Elicit(Regression(X), targets, parameters)

# %% [markdown]
# ## If elicito rejects the model
#
# | the error says | what to do |
# | :-- | :-- |
# | The model must be a PyMC model or a callable | give an instance, not the class |
# | The model must take the argument 'key' | add `key` to the arguments |
# | The model arguments [...] match no parameter | set them with `partial` |
# | The parameters [...] match no model argument | add them to the model |
# | A parameter cannot be named 'key' | rename the parameter |
# | The model takes the argument 'seed' | name it `key` |
# | The model arguments [...] are positional-only | remove the `/` from the signature |
#
# For example, `regression` needs `X`, and nothing sets it:

# %%
try:
    el.Elicit(regression, targets, parameters)
except ValueError as error:
    print(error)

# %% [markdown]
# ## Next steps
#
# - If the outcome is a count, read
#   [Use a discrete likelihood][use-a-discrete-likelihood].
# - To compute a quantity from the model outputs, such as $R^2$, read
#   [Getting started with parametric priors][getting-started-with-parametric-priors].
