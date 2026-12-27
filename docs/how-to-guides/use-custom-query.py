# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.16.6
#   kernelspec:
#     display_name: .venv
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Use a custom elicitation technique
#
# `el.quantiles`, `el.correlation` and `el.identity` cover the common questions.
# For another question, write the statistic yourself and give it to `el.custom`.
#
# This guide asks the expert for the probability that the outcome is larger
# than 10.

# %% [markdown]
# ## Imports

# %%
from typing import Any

import jax.numpy as jnp
import numpyro.distributions as dist

import elicito as el

# %% [markdown]
# ## Write the model
#
# The outcome $y$ is normal, with the mean $\mu$ and the standard deviation 1. We
# learn the prior $\mu \sim \text{Normal}(\mu_0, \sigma_0)$.


# %%
def model(mu: Any, *, key: Any) -> dict[str, Any]:
    """Simulate the outcome for one draw of the mean"""
    return dict(y=dist.Normal(mu, 1.0).sample(key))


parameters = {"mu": el.prior(dist.Normal, loc="mu0", scale="sigma0")}

# %% [markdown]
# ## Write the statistic
#
# The statistic is a function of the simulated outcomes:

# %%
THRESHOLD = 10.0


def prob_above_10(y: Any) -> Any:
    """Return the share of simulated outcomes that are larger than 10"""
    return jnp.mean(y > THRESHOLD, axis=1)


# %% [markdown]
# Follow these rules:
#
# - **Argument:** the function receives the values of a target by the name of the
#   target. Here, `y` is the name of the target in the next section.
# - **Shape of the argument:** `y` has the shape `(B, num_samples)`. The function
#   gets all draws at once, not one draw as the model does.
# - **Return value:** return one number for each of the `B` batches, or one row of
#   numbers for each batch.
#
# > **Note:** a share like this one has no useful gradient. It works with CMA-ES,
# > the default optimizer for a parametric prior, but not with Adam.
#
# ## Use the statistic in a target
#
# The first argument of `el.custom` is the name of the target. It must also be the
# name of a model output, here `y`. The expert's answer uses the same name as its
# key. There is no default loss, so give one with `loss`.
#
# One probability cannot fix two hyperparameters. We therefore also ask for the
# quartiles of $y$. This target needs another name, so `output` names the model
# output:

# %%
targets = [
    el.quantiles("y_quartiles", output="y", probs=(0.25, 0.50, 0.75)),
    el.custom("y", func=prob_above_10, loss=el.losses.L2),
]

# %% [markdown]
# ## Fit the model
#
# The expert gives the three quartiles, and a probability of 19 % that the outcome
# is larger than 10:

# %%
expert_data = {"y_quartiles": [6.5, 8.0, 9.5], "y": [0.19]}

eliobj = el.Elicit(model, targets, parameters, epochs=400, verbose=False)
fit = eliobj.fit(expert_data)
fit

# %% [markdown]
# Compare the statistics of the learned prior with the answers of the expert:

# %%
fit.plot.elicits(cols=2, figsize=(6, 2.6));
