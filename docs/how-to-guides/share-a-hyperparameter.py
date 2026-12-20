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
# Two priors can share one hyperparameter.
# In this guide, the means of two groups share one prior scale.
# The model then has three hyperparameters instead of four.

# %% [markdown]
# ## Imports

# %%
from typing import Any

import jax
import numpyro.distributions as dist

import elicito as el

# %% [markdown]
# ## The generative model
#
# The outcomes $y_a$ and $y_b$ are normal, with means $\mu_a$ and $\mu_b$
# and standard deviation 1.


# %%
class Model:
    """Normal outcomes of two groups"""

    def __call__(self, mu_a: Any, mu_b: Any, *, key: Any) -> dict[str, Any]:
        """
        Simulate the outcomes of both groups

        Parameters
        ----------
        mu_a, mu_b
            one draw of the group means

        key
            JAX random key of this draw

        Returns
        -------
        :
            dictionary with the model outputs
        """
        key_a, key_b = jax.random.split(key)
        ya = dist.Normal(loc=mu_a, scale=1.0).sample(key_a)
        yb = dist.Normal(loc=mu_b, scale=1.0).sample(key_b)
        return dict(ya=ya, yb=yb)


# %% [markdown]
# ## The shared hyperparameter
#
# Give the hyperparameter the same name in both priors.
# Set `shared=True` in both.

# %%
scale = el.hyper("s", shared=True)
parameters = {
    "mu_a": el.prior(dist.Normal, loc="m_a", scale=scale),
    "mu_b": el.prior(dist.Normal, loc="m_b", scale=scale),
}
targets = [
    el.quantiles("ya", probs=(0.25, 0.50, 0.75)),
    el.quantiles("yb", probs=(0.25, 0.50, 0.75)),
]

# %% [markdown]
# ## Training
#
# The answers come from an oracle.
# Its priors are $\mu_a \sim \text{Normal}(5, 2)$ and $\mu_b \sim \text{Normal}(10, 2)$.

# %%
expert = el.expert.simulator(
    ground_truth={"mu_a": dist.Normal(5.0, 2.0), "mu_b": dist.Normal(10.0, 2.0)}
)
eliobj = el.Elicit(
    Model(), targets, parameters, seeds=(2025,), epochs=400, verbose=False
)
fit = eliobj.fit(expert)
fit

# %% [markdown]
# The summary lists three hyperparameters.
# The learned values must be near $m_a = 5$, $m_b = 10$ and $s = 2$.

# %%
fit.plot.hyperparameter(cols=3, figsize=(8, 2.4))
