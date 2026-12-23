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
# # A prior for a panel of experts
#
# In this tutorial, we learn one prior for a panel of five experts who do not agree.
# Each expert gets a prior of their own.
# The experts share a panel value, and each expert has an offset from it.
# The result is the **population prior**: the prior of a new expert from the same panel.
#
# We go through three steps:
#
# 1. Simulate the answers of five experts.
# 2. Fit the panel with partial pooling.
# 3. Check the offsets and the population prior.

# %% tags=["hide"]
import joblib


def _warm() -> None:
    import elicito  # noqa: F401


joblib.Parallel(n_jobs=4)(joblib.delayed(_warm)() for _ in range(4))

# %% [markdown]
# ## Imports

# %%
from functools import partial
from typing import Any

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import numpyro.distributions as dist

import elicito as el

# %% [markdown]
# ## The model of one expert
#
# The model is the linear regression of
# [Getting started with parametric priors][getting-started-with-parametric-priors].
# We write it for one expert.
# `elicito` runs it once for each expert.


# %%
def X_design(N: int, quantiles: list[float]) -> Any:
    """
    Compute the design matrix

    Parameters
    ----------
    N
        number of observations

    quantiles
        percentiles of the scaled predictor, from 0 to 100

    Returns
    -------
    :
        design matrix with one row per percentile
    """
    X = np.arange(N, dtype=np.float32)
    X_scaled = X / X.std()
    X_sel = np.percentile(X_scaled, quantiles)
    design = np.stack([np.ones(X_sel.shape), X_sel], -1)
    return jnp.asarray(design, dtype=jnp.float32)


class ToyModel:
    """
    Generative model of the linear regression
    """

    def __call__(
        self, beta0: Any, beta1: Any, sigma: Any, design_matrix: Any, *, key: Any
    ) -> dict[str, Any]:
        """
        Compute the target quantities from the generative model

        Parameters
        ----------
        beta0, beta1, sigma
            one draw of the model parameters

        design_matrix
            design matrix

        key
            JAX random key of this draw

        Returns
        -------
        :
            dictionary with the target quantities
        """
        # linear predictor
        epred = design_matrix @ jnp.stack([beta0, beta1])

        # prior predictive distribution
        ypred = dist.Normal(epred, sigma).sample(key)

        # outcome at the three selected predictor values
        y_X0, y_X1, y_X2 = ypred[0], ypred[1], ypred[2]

        return dict(y_X0=y_X0, y_X1=y_X1, y_X2=y_X2)


model = partial(ToyModel(), design_matrix=X_design(N=30, quantiles=[25, 50, 75]))

# %% [markdown]
# Each expert states five quantiles of the outcome at three values of the predictor.

# %%
parameters = {
    "beta0": el.prior(dist.Normal, loc="mu0", scale="sigma0"),
    "beta1": el.prior(dist.Normal, loc="mu1", scale="sigma1"),
    "sigma": el.prior(dist.HalfNormal, scale="sigma2"),
}

PROBS = (0.05, 0.25, 0.50, 0.75, 0.95)
targets = [el.quantiles(f"y_X{k}", probs=PROBS) for k in range(3)]

# %% [markdown]
# ## The panel
#
# We simulate the panel, so we know the truth.
# Expert $e$ has the prior $\beta_{j,e} \sim \text{Normal}(\mu_j + \delta_{j,e}, \sigma_j)$.
# The offsets $\delta_{j,e}$ have the spread $\tau_j$: the disagreement in the panel.
# The disagreement is large for the intercept ($\tau_0 = 3$) and small for the slope ($\tau_1 = 1$).

# %%
EXPERTS = (1, 2, 3, 4, 5)
MU = (5.0, 2.0)
SIGMA = (1.0, 1.0)
TAU = (3.0, 1.0)
S = 7.0

rng = np.random.default_rng(2025)
# one row per expert, one column per coefficient
DELTA = rng.normal(loc=0.0, scale=TAU, size=(len(EXPERTS), 2))


def oracle(e: int) -> Any:
    """Return the answers of expert e, simulated from their true prior"""
    d0, d1 = DELTA[e - 1]
    ground_truth = {
        "beta0": dist.Normal(loc=float(MU[0] + d0), scale=SIGMA[0]),
        "beta1": dist.Normal(loc=float(MU[1] + d1), scale=SIGMA[1]),
        "sigma": dist.HalfNormal(scale=S),
    }
    return el.expert.simulator(ground_truth=ground_truth, num_samples=10_000)


experts = {f"expert {e}": oracle(e) for e in EXPERTS}

# %% [markdown]
# Five offsets are a small sample.
# Their standard deviation is the best estimate of $\tau_j$ that any method can reach from this panel.

# %%
DELTA_SD = DELTA.std(axis=0, ddof=1)
print(f"sd of the true offsets: {DELTA_SD[0]:.2f}, {DELTA_SD[1]:.2f}")

# %% [markdown]
# ## Fit the panel
#
# `pool=el.partial(over=["mu0", "mu1"])` gives each expert an offset from the panel value of `mu0` and `mu1`.
# All experts share the other hyperparameters.
# `elicito` estimates the spread of the offsets from the answers.
# [`partial`][elicito.specs.partial] explains the settings.
#
# The panel fit is slow: it searches 15 hyperparameters, twice.

# %%
eliobj = el.Elicit(
    model,
    targets,
    parameters,
    pool=el.partial(over=["mu0", "mu1"]),
    seeds=(2025, 2026, 2027, 2028, 2029),
    epochs=3000,
    verbose=False,
)

panel = eliobj.fit(experts)
panel

# %% [markdown]
# ## Check the fit
#
# Each point compares one answer of one expert with the same quantile of the learned model.
# The points lie on the diagonal when the learned priors reproduce the answers.

# %%
panel.joint.plot.elicits(cols=3, figsize=(7, 11));

# %% [markdown]
# The learned spread of the offsets must be near the standard deviation of the true offsets.

# %%
for (name, tau), sd in zip(panel.tau.items(), DELTA_SD):
    print(f"{name}: learned tau = {tau:.2f}, sd of the true offsets = {sd:.2f}")

# %% [markdown]
# The learned offsets must follow the true offsets.
# The panel value takes the mean of the offsets, so we centre the truth.

# %%
offsets = panel.offsets()
truth = DELTA - DELTA.mean(axis=0)

fig, axes = plt.subplots(1, 2, figsize=(8, 3), sharex=True)
for j, (name, ax) in enumerate(zip(["mu0", "mu1"], axes)):
    ax.axhline(0, color="0.8", lw=1)
    ax.plot(EXPERTS, truth[:, j], "o", color="0.2", label="truth, centred")
    ax.plot(EXPERTS, offsets[name].values, "^", label="learned")
    ax.set(title=rf"$\delta_{{{j},e}}$", xlabel="expert", xticks=EXPERTS)
axes[0].legend(frameon=False)
fig.tight_layout();

# %% [markdown]
# ## The population prior
#
# A new expert from the same panel has the population prior
# $\beta_j \sim \text{Normal}\left(\mu_j, \sqrt{\sigma_j^2 + \tau_j^2}\right)$.
# The disagreement makes it wider than the prior of one expert.
#
# Five experts cannot show the true population prior.
# The dashed line is the population prior that this panel allows.
# Its centre is the mean of the five true priors.
# Its spread holds the standard deviation of the five true offsets.

# %%
population = panel.population_prior()

fig, axes = plt.subplots(1, 2, figsize=(9, 3))
for j, ax in enumerate(axes):
    draws = population[f"beta{j}"].values.ravel()
    centre = float(MU[j] + DELTA[:, j].mean())
    sd = float(np.sqrt(SIGMA[j] ** 2 + DELTA_SD[j] ** 2))
    grid = np.linspace(centre - 4 * sd, centre + 4 * sd, 300, dtype=np.float32)
    ax.hist(draws, bins=60, density=True, color="0.7", label="learned")
    density = np.exp(dist.Normal(centre, sd).log_prob(grid))
    ax.plot(grid, density, "k--", label="this panel")
    ax.set(title=rf"$\beta_{j}$", yticks=[])
    ax.spines[["left", "right", "top"]].set_visible(False)
axes[1].legend(frameon=False)
fig.tight_layout();

# %% [markdown]
# ## Next steps
#
# We learned the priors of five experts and the population prior of their panel.
#
# - [A panel of experts][a-panel-of-experts] explains the offsets, and why `elicito` fits the panel in two stages.
# - `pool=None` fits each expert alone. `pool="complete"` learns one prior for all experts. [`Elicit`][elicito.elicit.Elicit] lists all settings.
