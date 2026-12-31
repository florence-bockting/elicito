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
# # Initialization of the hyperparameters
#
# A gradient optimizer, such as Adam, improves the hyperparameters step by step from
# their start values. This page shows with one example why a bad start can spoil the
# fit, and how each initialization method deals with it.
#
# You need this page only if you learn a parametric prior with a gradient optimizer. The
# default optimizer, CMA-ES, ignores the initializer. The guide
# [Choose an initialization method][choose-an-initialization-method] gives the code for
# each method.
#
# ## The example
#
# The model has one parameter $\mu$, with a Normal prior. We learn its two
# hyperparameters, $\mu_0$ and $\sigma_0$:
#
# $$
# \mu \sim \text{Normal}(\mu_0, \sigma_0), \qquad y \sim \text{Normal}(\mu, 1)
# $$
#
# The expert gives five quantiles of $y$:

# %%
import matplotlib.pyplot as plt
import numpy as np
import numpyro.distributions as dist

import elicito as el


def model(mu, *, key):
    """Simulate one outcome"""
    return dict(y=dist.Normal(mu, 1.0).sample(key))


parameters = {"mu": el.prior(dist.Normal, loc="mu0", scale="sigma0")}
PROBS = (0.05, 0.25, 0.50, 0.75, 0.95)
targets = [el.quantiles("y", probs=PROBS)]
answers = {"y": [-2.7, -0.5, 1.0, 2.5, 4.7]}

# %% tags=["hide"]
# colours of the figures: one fixed colour for each entity
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#8a8984"
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e6e5e1",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "axes.titlesize": "medium",
        "legend.frameon": False,
    }
)

# %% [markdown]
# We compare four initializers. A box is the region in which a method looks for a start
# value. It is on the unconstrained scale: `elicito` learns
# $\text{softplus}^{-1}(\sigma_0)$ instead of $\sigma_0$, so that $\sigma_0$ stays
# positive.

# %%
box = el.initializers.uniform
initializers = {
    "sobol, box around 0": el.initializer(
        "sobol", iterations=32, distribution=box(mean=0, radius=1)
    ),
    "sobol, box around -4": el.initializer(
        "sobol", iterations=32, distribution=box(mean=-4, radius=1)
    ),
    "warmstart, from -4": el.initializer(
        "warmstart", iterations=50, distribution=box(mean=-4, radius=1)
    ),
    "cmaes, wide box": el.initializer(
        "cmaes", iterations=300, distribution=box(mean=0, radius=6)
    ),
}

fits = {}
for name, initializer in initializers.items():
    eliobj = el.Elicit(
        model,
        targets,
        parameters,
        optimizer="adam",
        initializer=initializer,
        seeds=(0, 1, 2),
        epochs=300,
        verbose=False,
    )
    fits[name] = eliobj.fit(answers)

# %% [markdown]
# ## Where the training starts, and where it ends
#
# The colour shows the loss for each pair of hyperparameters: dark is low. The white
# cross marks the lowest loss. Each panel shows the training of the first seed for one
# initializer:

# %% tags=["remove_input"]
search = el.optimizers.search
eliobj = fits["sobol, box around 0"].eliobj
expert_statistics, _ = el.utils.get_expert_data(
    eliobj.trainer,
    eliobj.model,
    eliobj.targets,
    eliobj.expert,
    eliobj.parameters,
    eliobj.network,
    0,
)
scorer = search.compile_score(
    expert_elicited_statistics=expert_statistics,
    parameters=eliobj.parameters,
    trainer=eliobj.trainer,
    model=eliobj.model,
    targets=eliobj.targets,
    expert=eliobj.expert,
    seed=0,
)
mu_grid = np.linspace(-6, 6, 41)
sigma_grid = np.linspace(-10, 4.5, 41)
surface = np.array(
    [[float(scorer(dict(mu0=m, sigma0=s))) for m in mu_grid] for s in sigma_grid]
)
low = np.unravel_index(surface.argmin(), surface.shape)


def unconstrained(sigma):
    """Return the inverse of the softplus"""
    return sigma + np.log(-np.expm1(-np.maximum(sigma, 1e-12)))


fig, axes = plt.subplots(
    2, 2, figsize=(8, 6.4), sharex=True, sharey=True, layout="constrained"
)
for ax, (name, fit) in zip(axes.flat, fits.items()):
    colours = ax.contourf(mu_grid, sigma_grid, np.log10(surface), 25, cmap="viridis")
    ax.grid(False)
    ax.plot(mu_grid[low[1]], sigma_grid[low[0]], "x", color="white", ms=10, mew=2.5)
    history = fit.results.history_stats.hyperparameter.sel(replication=0)
    path_mu = np.ravel(history["mu0"].values)
    path_sigma = unconstrained(np.ravel(history["sigma0"].values).astype(float))
    ax.plot(path_mu, path_sigma, color=ORANGE, lw=2.5, label="training")
    ax.plot(path_mu[0], path_sigma[0], "o", color="white", mec="black", label="start")
    ax.set(title=name, xlim=(-6, 6), ylim=(-10, 4.5))
axes[0, 0].legend(loc="lower left", labelcolor="white")
fig.supxlabel(r"$\mu_0$")
fig.supylabel(r"$\sigma_0$ on the unconstrained scale")
fig.colorbar(colours, ax=axes, label="log10 of the loss")
plt.show()

# %% [markdown]
# This is the final loss for each of the three seeds:

# %% tags=["remove_input"]
print(f"{'initializer':<22}{'seed 0':>8}{'seed 1':>8}{'seed 2':>8}")
for name, fit in fits.items():
    final = fit.results.history_stats.loss.total_loss.isel(epoch=-1).values
    print(f"{name:<22}" + "".join(f"{value:8.2f}" for value in final))

# %% [markdown]
# From the box around 0 and with `cmaes`, all seeds reach a loss of about 0.01. From the
# box around -4, two of the three seeds stop at about 0.46, both with `sobol` and with
# `warmstart`. What does a loss of 0.46 mean? We compare the quantiles of the learned
# prior with the answers of the expert, for the first seed:

# %% tags=["remove_input"]
print(f"{'quantile':<22}" + "".join(f"{p:8.0%}" for p in PROBS))
print(f"{'expert':<22}" + "".join(f"{value:8.1f}" for value in answers["y"]))
for name in ("sobol, box around 0", "sobol, box around -4"):
    draws = fits[name].sample()["elicited_summary"].to_dataset()
    values = (
        np.asarray(draws.isel(replication=0).to_array()).reshape(-1, 5).mean(axis=0)
    )
    print(f"{name:<22}" + "".join(f"{value:8.1f}" for value in values))

# %% [markdown]
# The training that started around -4 finds the right median, but its quantiles are much
# too narrow.
#
# ## Why the training gets stuck
#
# In the lower half of the figure, the loss changes from left to right, but almost not
# from top to bottom. So the training learns $\mu_0$, but it gets almost no signal for
# $\sigma_0$. There are two reasons:
#
# - **The effect is hidden.** The standard deviation of $y$ is $\sqrt{\sigma_0^2 + 1}$.
#   If $\sigma_0$ is much smaller than 1, only the 1 is visible.
# - **The scale is flat.** For very negative values, the softplus is close to 0 and
#   hardly changes.
#
# The loss comes from random draws, so it also has a random error. If the signal is
# smaller than this error, chance decides whether the training leaves the flat area.
# Here, seed 1 left it, and seeds 0 and 2 did not.
#
# ## What each method does
#
# | Method | How it finds the start value | Use it if |
# | :-- | :-- | :-- |
# | exact values | takes your values | you know good values |
# | `sobol`, `lhs`, `random` | takes the best of many points | you know the region |
# | `warmstart` (default) | searches around the box centre | its centre is plausible |
# | `cmaes` | searches the whole box | you know little; use a wide box |
#
# A local search does not solve the problem of a bad region. Above, `warmstart` found
# the right $\mu_0$ before the training of the first seed started, but the training
# stayed in the flat area. `cmaes` found the best region because its box was wide enough
# to contain it.
#
# ## How to notice a bad start
#
# - **Fit several seeds.** If their final losses differ much, some seeds are stuck.
# - **Compare the learned prior with the answers**, for example with
#   `fit.plot.elicits()`. With `warmstart`, seeds 0 and 2 agreed, but neither of them
#   matched the expert.
# - **Try the default optimizer.** CMA-ES needs no start values from you.
