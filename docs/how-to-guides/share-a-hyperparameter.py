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
# # Share a hyperparameter
#
# This guide shows how two priors can share one hyperparameter. Use this if the
# expert knows the average of each group, but expects the same uncertainty in
# all groups. The model then has fewer hyperparameters to learn.

# %% [markdown]
# ## Imports

# %%
from typing import Any

import jax
import numpyro.distributions as dist

import elicito as el

# %% [markdown]
# ## Write the model
#
# The outcomes $y_a$ and $y_b$ of two groups are normal, with the means $\mu_a$
# and $\mu_b$ and the standard deviation 1.


# %%
def model(mu_a: Any, mu_b: Any, *, key: Any) -> dict[str, Any]:
    """Simulate one outcome in each group, for one draw of the means"""
    key_a, key_b = jax.random.split(key)
    y_a = dist.Normal(mu_a, 1.0).sample(key_a)
    y_b = dist.Normal(mu_b, 1.0).sample(key_b)
    return dict(y_a=y_a, y_b=y_b)


# %% [markdown]
# ## Share the hyperparameter
#
# Create the hyperparameter with `el.hyper` and `shared=True`. Then use it in both
# priors:

# %%
scale = el.hyper("s", shared=True)
parameters = {
    "mu_a": el.prior(dist.Normal, loc="m_a", scale=scale),
    "mu_b": el.prior(dist.Normal, loc="m_b", scale=scale),
}

# %% [markdown]
# The priors have three hyperparameters: `m_a`, `m_b` and the shared `s`.
#
# ## Fit the model
#
# The expert gives the quartiles of the outcome in each group:

# %%
targets = [
    el.quantiles("y_a", probs=(0.25, 0.50, 0.75)),
    el.quantiles("y_b", probs=(0.25, 0.50, 0.75)),
]
expert_data = {"y_a": [3.5, 5.0, 6.5], "y_b": [8.5, 10.0, 11.5]}

eliobj = el.Elicit(model, targets, parameters, epochs=400, verbose=False)
fit = eliobj.fit(expert_data)
fit

# %% [markdown]
# The summary lists `s` once. Both priors use this value.
#
# Compare the quartiles of the learned prior with the answers of the expert:

# %%
fit.plot.elicits(cols=2, figsize=(6, 2.6));
