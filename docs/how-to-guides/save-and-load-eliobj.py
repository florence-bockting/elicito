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
# # Save and load the eliobj
#
# This guide shows how to save an `eliobj` to disk and load it again.
# It works before and after the fit.

# %% tags=["hide"]
import shutil

# remove the files of an earlier run
shutil.rmtree("results", ignore_errors=True)

# %% [markdown]
# ## Imports

# %%
from typing import Any

import numpyro.distributions as dist

import elicito as el

# %% [markdown]
# ## Set up the eliobj
#
# Any `eliobj` works.
# This guide uses a normal outcome with an unknown mean.


# %%
class Model:
    """Normal outcome with an unknown mean"""

    def __call__(self, mu: Any, *, key: Any) -> dict[str, Any]:
        """
        Simulate the outcome

        Parameters
        ----------
        mu
            one draw of the mean

        key
            JAX random key of this draw

        Returns
        -------
        :
            dictionary with the model outputs
        """
        ypred = dist.Normal(loc=mu, scale=1.0).sample(key)
        return dict(ypred=ypred)


parameters = {"mu": el.prior(dist.Normal, loc="mu0", scale="sigma0")}
targets = [el.quantiles("ypred", probs=(0.25, 0.50, 0.75))]
expert = {"ypred": [6.5, 8.0, 9.5]}

eliobj = el.Elicit(Model(), targets, parameters, epochs=100, verbose=False)

# %% [markdown]
# ## Save the eliobj
#
# Give a `name` or a `file`, not both.
#
# - `name="m1"` saves to `./results/{method}/{name}_{seed}.pkl`.
#   `method` is `parametric_prior` or `deep_prior`.
#   `seed` is the first of the `seeds`.
# - `file="results/m1"` saves to `results/m1.pkl`.

# %%
eliobj.save(name="m1")
eliobj.save(file="results/m1")

# %% [markdown]
# ## Load and fit the eliobj
#
# `el.load` returns the saved `eliobj`.
# An unfitted `eliobj` needs the answers of the expert to fit.
#
# > **Note:** A file of elicito 0.9 or older does not load.
# > `el.load` raises a `ValueError`. Set up the `eliobj` again and fit it.

# %%
eliobj_m1 = el.load("results/m1.pkl")
fit = eliobj_m1.fit(expert)
fit

# %% [markdown]
# ## Save and load a fitted eliobj
#
# A fitted `eliobj` keeps its results and the answers of the expert.
# `el.load` then returns the fit, with the same methods as the result of `fit()`.

# %%
eliobj_m1.save(name="m2")

fit_m2 = el.load("results/parametric_prior/m2_0.pkl")
fit_m2

# %% [markdown]
# ## Fit a fitted eliobj again
#
# `fit.eliobj` is the loaded `eliobj`.
# `fit()` raises a `ValueError` for a fitted `eliobj`.
# To replace the results, set `overwrite=True`.

# %%
eliobj_m2 = fit_m2.eliobj
fit = eliobj_m2.fit(expert, overwrite=True)

# %% [markdown]
# ## Replace a saved file
#
# `save()` raises a `FileExistsError` if the file exists.
# To replace the file, set `overwrite=True`.

# %%
eliobj_m2.save(name="m1", overwrite=True)

# %% [markdown]
# ## Save and load a panel of experts
#
# A fitted panel is saved with its `eliobj`.
# `el.load` then returns the panel.

# %%
experts = {
    "expert 1": {"ypred": [6.5, 8.0, 9.5]},
    "expert 2": {"ypred": [7.5, 9.0, 10.5]},
}
eliobj_panel = el.Elicit(
    Model(), targets, parameters, pool="complete", epochs=100, verbose=False
)
eliobj_panel.fit(experts)
eliobj_panel.save(file="results/panel")

el.load("results/panel.pkl")
