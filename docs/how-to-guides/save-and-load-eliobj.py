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
# This guide shows how to save a fit to a file, and how to load it in another session.
#
# The file holds data only: the results, the expert data and the number
# settings, such as `epochs` and `seeds`. It holds no code. To load a fit, you
# need the code that builds the `eliobj`. So put this code in a function.

# %% tags=["hide"]
import shutil

# remove the files of an earlier run
shutil.rmtree("results", ignore_errors=True)

# %% [markdown]
# ## Write the setup as a function
#
# This guide uses a normal outcome with an unknown mean. You can save
# and load any `eliobj`.

# %%
import warnings
from typing import Any

import numpyro.distributions as dist
import xarray as xr

import elicito as el


def model(mu: Any, *, key: Any) -> dict[str, Any]:
    """Simulate a normal outcome with an unknown mean"""
    return dict(ypred=dist.Normal(mu, 1.0).sample(key))


def make_eliobj(
    probs: tuple[float, ...] = (0.25, 0.50, 0.75), epochs: int = 100, pool: Any = None
) -> el.Elicit:
    """Build the eliobj, to fit it or to load a fit"""
    return el.Elicit(
        model,
        targets=[el.quantiles("ypred", probs=probs)],
        parameters={"mu": el.prior(dist.Normal, loc="mu0", scale="sigma0")},
        epochs=epochs,
        pool=pool,
        verbose=False,
    )


# %% [markdown]
# In a project, put this function in a file that all your scripts import.
#
# ## Save a fit
#
# Fit the `eliobj`. Then call `save()` with the path of the file.

# %%
eliobj = make_eliobj()
fit = eliobj.fit({"ypred": [6.5, 8.0, 9.5]})

eliobj.save(file="results/m1")

# %% [markdown]
# `elicito` adds the suffix `.nc`, because the file is a netCDF file.
#
# With `save(name="m1")` instead of `file`, `elicito` chooses the path:
# `./results/{method}/m1_{seed}.nc`. The `method` is `parametric_prior` or
# `deep_prior`, and the `seed` is the first of the `seeds`.
#
# ## Load the fit
#
# Build the `eliobj` again, and give it to `el.load` with the path of the file.

# %%
loaded = el.load("results/m1.nc", make_eliobj())
loaded

# %% [markdown]
# `loaded` has the same methods as the result of `fit()`, for example
# `loaded.plot.elicits()`. It also has the same results. The prior in this guide is
# parametric, so you can compare the hyperparameters. A deep prior has none:

# %%
print("fitted:", fit.hyperparameters())
print("loaded:", loaded.hyperparameters())

# %% [markdown]
# ## If the setup does not match the file
#
# `el.load` compares the `eliobj` with the file.
#
# | what differs | what `el.load` does |
# | :-- | :-- |
# | priors, targets, flow, method, or the pool of a panel | raises a `ValueError` |
# | number settings, such as `epochs` | gives a `UserWarning`, keeps the saved values |
# | code: the model, a callable `output`, a custom query or a loss | cannot see it |
#
# For example, the file holds three quantiles, and this `eliobj` asks for two:

# %%
try:
    el.load("results/m1.nc", make_eliobj(probs=(0.25, 0.75)))
except ValueError as error:
    print(error)

# %% [markdown]
# Another number of epochs gives a warning. The loaded `eliobj` takes the saved number:

# %%
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    loaded = el.load("results/m1.nc", make_eliobj(epochs=500))

print(caught[0].message)
print("epochs:", loaded.eliobj.settings["epochs"])

# %% [markdown]
# > **Warning:** `el.load` cannot see a change in your code. If you change the
# > model after the fit, the loaded results do not belong to the new model.
#
# A file of elicito 0.9 or older is a pickle and does not load. Fit the `eliobj` again.
#
# ## Replace a saved file
#
# `save()` raises a `FileExistsError` if the file exists. To replace the file,
# set `overwrite=True`.

# %%
eliobj.save(file="results/m1", overwrite=True)

# %% [markdown]
# ## Fit a loaded eliobj again
#
# `loaded.eliobj` is the `eliobj` of the loaded fit. It holds results, so
# `fit()` raises a `ValueError`. To replace the results, set `overwrite=True`.

# %%
new_fit = loaded.eliobj.fit({"ypred": [5.5, 7.0, 8.5]}, overwrite=True)

# %% [markdown]
# This changes the results in memory only. Call `save()` to keep them.
#
# ## Save and load a panel of experts
#
# A panel works in the same way. Use the same `pool` for the fit and for `el.load`.

# %%
experts = {
    "expert 1": {"ypred": [6.5, 8.0, 9.5]},
    "expert 2": {"ypred": [7.5, 9.0, 10.5]},
}

eliobj_panel = make_eliobj(pool="complete")
eliobj_panel.fit(experts)
eliobj_panel.save(file="results/panel")

el.load("results/panel.nc", make_eliobj(pool="complete"))

# %% [markdown]
# ## Read the file without elicito
#
# Any tool that reads netCDF can open the file. In Python, use `xarray`. For
# example, this reads the final loss:

# %%
with xr.open_datatree("results/m1.nc", engine="h5netcdf") as tree:
    print(tree["history_stats/loss"]["total_loss"].values[:, -1])
