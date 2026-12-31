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
# # Use a PyMC model
#
# > **Experimental:** the PyMC adapter is not yet validated in simulation
# > studies. The API can change.
#
# Write the generative model once, in PyMC. `elicito` reads the priors from
# the PyMC model, learns their hyperparameters from the expert, and writes the
# learned values back. The same PyMC model then fits the data with the
# elicited priors.
#
# The example is the linear regression of the tutorial
# [Getting started with parametric priors][getting-started-with-parametric-priors].
#
# The module [`elicito.adapter.pymc`][elicito.adapter.pymc] has three
# functions. You call only two of them:
#
# - [`parameters`][elicito.adapter.pymc.parameters] reads the priors of the
#   PyMC model. `el.Elicit` calls it. Call it yourself to inspect the priors.
# - [`model`][elicito.adapter.pymc.model] translates the PyMC model into a
#   JAX model of one draw. Only `el.Elicit` calls it.
# - [`set_hyperparameters`][elicito.adapter.pymc.set_hyperparameters] writes
#   the learned values into the PyMC model. Call it after the fit.
#
# > **Note:** the adapter needs the optional dependency `pymc`. Install it
# > with `pip install "elicito[pymc]"`.

# %% tags=["hide"]
import joblib


def _warm() -> None:
    import elicito  # noqa: F401


_ = joblib.Parallel(n_jobs=5)(joblib.delayed(_warm)() for _ in range(5))

# %% [markdown]
# ## Imports

# %%
import sys
from typing import Any

import arviz as az
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pymc as pm

import elicito as el
from elicito.adapter import pymc as adapter_pymc

# %% [markdown]
# ## The PyMC model
#
# Follow these rules:
#
# - Make each hyperparameter a named `pm.Data` node. Its name becomes the name
#   of the hyperparameter in `elicito`.
# - Use Normal, HalfNormal, Uniform, Beta or Gamma priors. A free random
#   variable without a `pm.Data` input, such as a hierarchical effect, is not
#   a prior: the generative model samples it.
# - Use only the random variables and the functions of
#   [Supported PyMC functions][supported-pymc-functions], for example Binomial,
#   Categorical, Multinomial or MvNormal likelihoods, and indexing.
# - Make the predictor and the data `pm.Data` nodes too. You can then replace
#   them with `pm.set_data` before the fit.
# - Do not give the likelihood a `shape` argument. It takes its shape from
#   `observed`.
#
# For the elicitation, the predictor holds the three design points of the
# tutorial. The data are placeholders.

# %%
x_scaled = np.arange(30) / np.std(np.arange(30))
x_design = np.percentile(x_scaled, [25, 50, 75])

with pm.Model() as pymc_model:
    x = pm.Data("x", x_design)
    y_obs = pm.Data("y_obs", np.zeros(3))

    mu0, sigma0 = pm.Data("mu0", 0.0), pm.Data("sigma0", 1.0)
    mu1, sigma1 = pm.Data("mu1", 0.0), pm.Data("sigma1", 1.0)
    sigma2 = pm.Data("sigma2", 1.0)

    beta0 = pm.Normal("beta0", mu0, sigma0)
    beta1 = pm.Normal("beta1", mu1, sigma1)
    sigma = pm.HalfNormal("sigma", sigma2)

    epred = pm.Deterministic("epred", beta0 + beta1 * x)
    pm.Normal("ypred", epred, sigma, observed=y_obs)

# %% [markdown]
# ## From PyMC to elicito
#
# Give the PyMC model to `el.Elicit`. `elicito` reads the priors and
# translates the model. The translated model returns every observed variable
# and every `pm.Deterministic`, by name: here `ypred` and `epred`.
#
# `adapter_pymc.parameters` shows the priors that `elicito` reads, as a dict
# of `el.prior` specs.

# %%
[
    (name, p["family"].__name__)
    for name, p in adapter_pymc.parameters(pymc_model).items()
]

# %% [markdown]
# ## Target quantities
#
# The targets are those of the tutorial. `ypred` holds the outcome at the
# three design points. `select=i` picks design point `i`. A target function
# receives the model outputs of one draw by the names of its arguments.


# %%
def custom_r2(ypred: Any, epred: Any) -> Any:
    """Compute the coefficient of determination"""
    var_epred = jnp.var(epred)
    var_diff = jnp.var(ypred - epred)
    return var_epred / (var_epred + var_diff)


PROBS = (0.05, 0.25, 0.50, 0.75, 0.95)

targets = [
    *(el.quantiles(f"y_X{i}", output="ypred", select=i, probs=PROBS) for i in range(3)),
    el.quantiles("R2", output=custom_r2, loss=el.losses.L2, weight=0.5),
]

# %% [markdown]
# ## Expert and training
#
# A simulated expert answers with the ground truth of the tutorial. CMA-ES
# learns the hyperparameters. Five replications with different seeds show
# whether the result depends on the seed.

# %%
ground_truth = {
    "beta0": dist.Normal(loc=5.0, scale=1.0),
    "beta1": dist.Normal(loc=2.0, scale=1.0),
    "sigma": dist.HalfNormal(scale=7.0),
}

eliobj = el.Elicit(pymc_model, targets, seeds=(1, 2, 3, 4, 5), epochs=1200)
fit = eliobj.fit(el.expert.simulator(ground_truth=ground_truth, num_samples=10_000))

# %% [markdown]
# `hyperparameters(replication=r)` returns the learned values of one
# replication, by name.

# %%
for r in range(5):
    values = fit.hyperparameters(replication=r)
    print(r, {name: round(value, 2) for name, value in values.items()})

# %% [markdown]
# ## Check the replications
#
# The replications agree on the noise: all five learn `sigma2` between 6.8
# and 6.91. The final loss of each replication shows if the search succeeded.
# Here replications 1, 2 and 3 end between 0.07 and 0.09. Replications 0 and 4
# end higher, at 0.23 and 0.20. `fit.best()` returns the replication with the
# lowest loss.

# %%
print("final loss:", fit.summary()["loss"]["final_loss"].values.round(2))
print("best replication:", fit.best())

# %% [markdown]
# Replication 0 has the highest loss, and it learns `sigma1 = 0.0`: its prior of
# `beta1` is almost a point mass. A larger spread of `beta0` makes up for most of
# this: its `sigma0` is 1.81, and replications 1 to 3 learn 0.8 to 1.16. So the
# targets hardly tell the spread of `beta0` from the spread of `beta1`.
#
# Check the final loss of each replication before you use a prior. Use the
# best replication, or compare the priors of the good ones.

# %% [markdown]
# ## Back to PyMC
#
# Replace the design points with the observed data. Here we simulate 50
# observations.

# %%
n_obs = 50
x_data = np.arange(n_obs) / np.std(np.arange(n_obs))
rng = np.random.default_rng(2025)
y_data = 5.3 + 1.8 * x_data + rng.normal(0.0, 2.0, size=n_obs)

pm.set_data({"x": x_data, "y_obs": y_data}, model=pymc_model)

# %% [markdown]
# `set_hyperparameters` writes the learned values of one replication into the
# `pm.Data` nodes. The priors of the PyMC model are then the elicited priors of
# that replication. For each replication, we draw from the prior and fit the
# model.

# %%
var_names = ["beta0", "beta1", "sigma"]
priors, posteriors = {}, {}
for r in range(5):
    adapter_pymc.set_hyperparameters(pymc_model, eliobj, replication=r)
    key = f"replication {r}"
    prior = pm.sample_prior_predictive(draws=2_000, random_seed=2025, model=pymc_model)
    # the same variable order as in the posterior plot
    prior["prior"] = prior["prior"].to_dataset()[var_names]
    priors[key] = prior
    posteriors[key] = pm.sample(
        draws=500,
        tune=500,
        chains=4,
        random_seed=2026,
        progressbar=False,
        model=pymc_model,
        # JAX runs threads; forkserver starts the chains without os.fork().
        # Windows has no forkserver, and spawn does not fork either.
        mp_ctx="spawn" if sys.platform == "win32" else "forkserver",
    )

# %% [markdown]
# The five elicited priors.

# %%
pc_prior = az.plot_dist(
    priors,
    group="prior",
    var_names=var_names,
    visuals={"point_estimate_text": False},
)
pc_prior.add_legend("model")

# %% [markdown]
# The posteriors of the five elicited priors. The data have a noise of 2.
# With all five priors, the posterior of `sigma` is near 2.3. With
# replication 0, the posterior of `beta1` is almost a point mass: its prior
# holds `beta1` near 1.92, and the data cannot move it. The posterior of
# `beta0` is then also narrower than with the other priors.

# %%
pc_posterior = az.plot_dist(
    posteriors,
    var_names=var_names,
    visuals={"point_estimate_text": False},
)
pc_posterior.add_legend("model")
