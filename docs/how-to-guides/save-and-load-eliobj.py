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
# This guide shows how to save a fitted `eliobj` to disk and load it again.

# %% tags=["hide"]
import shutil

# remove the files of an earlier run
shutil.rmtree("results", ignore_errors=True)

# %% [markdown]
# ## Imports

# %%
from typing import Any

import numpyro.distributions as dist
import xarray as xr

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
# ## Save a fitted eliobj
#
# Give a `name` or a `file`, not both.
#
# - `name="m1"` saves to `./results/{method}/{name}_{seed}.nc`.
#   `method` is `parametric_prior` or `deep_prior`.
#   `seed` is the first of the `seeds`.
# - `file="results/m1"` saves to `results/m1.nc`.
#
# The file is a netCDF file. It holds data only: the results, the answers
# of the expert, and the number settings, such as `epochs` and `seeds`. It
# holds no code: the model, the targets, the priors and the optimizer stay
# in your script.

# %%
fit = eliobj.fit(expert)
eliobj.save(name="m1")
eliobj.save(file="results/m1")

# %% [markdown]
# ## Load the fit
#
# Build the `eliobj` again from code, with the same model, targets and
# priors. Then give it to `el.load` with the file. `el.load` returns the
# fit, with the same methods as the result of `fit()`. The `eliobj` that
# you give stays unfitted.
#
# The file and the `eliobj` must match:
#
# - other priors, other targets, another flow, another method or, for a panel of several
#   experts, another pool raise a `ValueError`;
# - other number settings give a `UserWarning`. The fit keeps the saved
#   settings.
#
# `el.load` cannot compare code. It does not see a change in the model, in a
# callable `output`, in a custom query or in a loss.
#
# > **Note:** A file of elicito 0.9 or older is a pickle and does not load.
# > `el.load` raises a `ValueError`. Set up the `eliobj` again and fit it.

# %%
same_setup = el.Elicit(Model(), targets, parameters, epochs=100, verbose=False)

fit_m1 = el.load("results/m1.nc", same_setup)
fit_m1

# %% [markdown]
# ## Read the file without elicito
#
# The results are an `xarray.DataTree`. Any tool that reads netCDF can open
# the file, for example `xarray`.

# %%
with xr.open_datatree("results/m1.nc", engine="h5netcdf") as tree:
    print(tree["history_stats/loss"]["total_loss"].values[:, -1])

# %% [markdown]
# ## Fit a loaded eliobj again
#
# `fit.eliobj` is the loaded `eliobj`.
# `fit()` raises a `ValueError` for a fitted `eliobj`.
# To replace the results, set `overwrite=True`.

# %%
eliobj_m1 = fit_m1.eliobj
fit = eliobj_m1.fit(expert, overwrite=True)

# %% [markdown]
# ## Replace a saved file
#
# `save()` raises a `FileExistsError` if the file exists.
# To replace the file, set `overwrite=True`.

# %%
eliobj_m1.save(file="results/m1", overwrite=True)

# %% [markdown]
# ## Save and load a panel of experts
#
# A fitted panel is saved with its `eliobj`. To load it, build the same
# `eliobj` again, with the same `pool`. `el.load` then returns the panel.

# %%
experts = {
    "expert 1": {"ypred": [6.5, 8.0, 9.5]},
    "expert 2": {"ypred": [7.5, 9.0, 10.5]},
}


def panel_setup() -> el.Elicit:
    """Build the eliobj of the panel"""
    return el.Elicit(
        Model(), targets, parameters, pool="complete", epochs=100, verbose=False
    )


eliobj_panel = panel_setup()
eliobj_panel.fit(experts)
eliobj_panel.save(file="results/panel")

el.load("results/panel.nc", panel_setup())
