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
# # The BART model of risk taking
#
# How much risk does a person take, and how strictly do they keep to their
# plan? The BART model of Lee & Wagenmakers (2013, chapter 16) answers these
# questions from a simple balloon game. This case study takes the PyMC
# version of the model and uses it in `elicito` with the PyMC adapter.
#
# The case study has three parts:
#
# 1. **Translate.** One call turns the PyMC model into a JAX model.
# 2. **Validate.** The two models give the same samples.
# 3. **Elicit.** Two simulated experts give their knowledge about the
#    number of pumps. `elicito` learns a prior from each expert. PyMC then
#    fits the model with each prior.
#
# **Main results**
#
# - The two models give the same distributions: the largest KS distance is
#   0.023.
# - The elicited quantiles agree with the quantiles of both experts.
# - An expert who agrees with the data changes the posterior only a little.
#   An expert who expects too much risk holds the posterior at the bound of
#   the Uniform prior.
#
# > **Note:** the adapter needs the optional dependency `pymc`. Install it
# > with `pip install "elicito[pymc]"`.

# %% tags=["hide"]
import os

# mkdocs runs the notebook in the repository root; the data are next to it
if os.path.isdir("docs/case-studies"):
    os.chdir("docs/case-studies")

# %%
from typing import Any

import jax
import matplotlib.pyplot as plt
import numpy as np
import numpyro.distributions as dist
import pymc as pm
import pytensor.tensor as pt
from scipy import stats

import elicito as el
from elicito.adapter import pymc as adapter_pymc

KEY = jax.random.fold_in(jax.random.key(2013), 16)
DRAWS = 10_000
TOL = 0.05  # largest KS distance D that shows agreement

# %% tags=["hide"]
import logging

# hide the INFO messages of pm.sample; the progress bar stays
logging.getLogger("pymc").setLevel(logging.WARNING)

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
# ## Try it yourself
#
# The [elicito app](https://github.com/florence-bockting/elicito-app) turns this
# case study into an interactive elicitation. Answer the two questions about the
# pumps by placing chips, as yourself or as one of three training personas, and
# see the prior that `elicito` learns from your answers, what it predicts, and
# how to use it in PyMC or brms. The app in the page shows fits that were made in
# advance with `elicito`; the desktop app also fits your own answers live.
#
# <details>
# <summary><b>Open the interactive demo</b> (loads about 12 MB)</summary>
# <iframe src="https://florence-bockting.github.io/elicito-app/?case=bart&embed=1"
#   title="elicito app: the BART case study" width="100%" height="820"
#   loading="lazy" allow="fullscreen; clipboard-write"
#   style="border: 1px solid #ddd; border-radius: 6px;"></iframe>
# </details>
#
# [Open the app in a new tab](https://florence-bockting.github.io/elicito-app/?case=bart)
# · [Run it on your computer](https://github.com/florence-bockting/elicito-app#run-it)

# %% [markdown]
# ## The balloon task
#
# In the Balloon Analogue Risk Task (BART), a participant pumps up a balloon
# on a computer screen. Each pump adds money to a temporary account. The
# participant can stop at any time and keep the money. If the balloon
# bursts first, the money of this trial is lost.
#
# Each pump bursts the balloon with probability $p = 0.15$. The data are 90
# trials of one participant, George, when he is sober.
#
# The figure shows the number of pumps in each trial. A trial ends when
# George stops, or when the balloon bursts.

# %% tags=["hide"]
BURST = 0.15  # probability that one pump bursts the balloon

pumps_obs, cash = np.loadtxt("data/GeorgeSober.txt", skiprows=1, usecols=(5, 6)).T
pumps_obs = pumps_obs.astype(int)
stopped = cash != 0  # a burst trial gives no cash

# one row per decision: d is 1 if George stops, k is the number of the pump
d_list: list[int] = []
k_list: list[int] = []
for n_pumps, stop in zip(pumps_obs, stopped.astype(int)):
    d_list += [0] * n_pumps + [1] * stop
    k_list += list(range(1, n_pumps + stop + 1))
d, k = np.array(d_list), np.array(k_list)

# %% tags=["remove_input"]
values = np.arange(pumps_obs.max() + 1)
n_stop = np.bincount(pumps_obs[stopped], minlength=values.size)
n_burst = np.bincount(pumps_obs[~stopped], minlength=values.size)

fig, ax = plt.subplots(figsize=(7, 3))
ax.bar(values, n_stop, color=BLUE, edgecolor="white", linewidth=2, label="stopped")
ax.bar(
    values,
    n_burst,
    bottom=n_stop,
    color=ORANGE,
    edgecolor="white",
    linewidth=2,
    label="burst",
)
ax.set(
    xlabel="pumps in the trial",
    ylabel="trials",
    xticks=values,
    title=f"George, sober: {len(pumps_obs)} trials, {len(d)} decisions",
)
ax.grid(axis="x", visible=False)
ax.legend()
plt.show()

# %% [markdown]
# George makes 2.4 pumps per trial on average, and never more than 7. The
# balloon bursts in 21 of the 90 trials.
#
# ## The model
#
# The model has two parameters:
#
# - $\gamma^+$ (`gammap`), the **risk propensity**. A large value means that
#   George takes much risk.
# - $\beta$ (`beta`), the **behavioural consistency**. A large value means
#   that George keeps strictly to his plan.
#
# George believes that the best number of pumps is
#
# $$\omega = -\frac{\gamma^+}{\log(1 - p)}.$$
#
# At pump number $k$, George stops with the probability
#
# $$\theta_k = \operatorname{logit}^{-1}\bigl(\beta (k - \omega)\bigr).$$
#
# Before pump $\omega$ he probably pumps again. After pump $\omega$ he
# probably stops. The decision $d_k$ is 1 if he stops:
#
# $$d_k \sim \operatorname{Bernoulli}(\theta_k), \qquad
# \gamma^+ \sim \operatorname{Uniform}(0, 10), \qquad
# \beta \sim \operatorname{Uniform}(0, 10).$$
#
# The book model predicts only the decisions $d_k$ of the observed trials.
# An expert cannot easily state knowledge about single decisions. We
# therefore add an output that an expert can observe: **the number of
# pumps in one trial**. A trial with $m$ pumps ends with a stop after pump
# $m$, or with a burst at pump $m$:
#
# $$P(m) = A_{m+1}\,\theta_{m+1} + A_m (1 - \theta_m)\,p, \qquad
# A_n = \prod_{i < n} (1 - \theta_i)(1 - p).$$
#
# The number of pumps mixes the plan of George with his consistency. A
# second output measures the consistency alone: **the share of trials in
# which George stops by himself within one pump of his plan**,
#
# $$\text{on plan} = \sum_{|m - \omega| < 1.5} A_{m+1}\,\theta_{m+1}.$$
#
# A consistent George (large $\beta$) stops near $\omega$ in many trials.
# With $\beta$ near 0, he stops at random, and rarely near his plan.
#
# The PyMC model follows the rules of [Use a PyMC model][use-a-pymc-model]:
# each input of a prior is a named `pm.Data` node.
#
# !!! warning
#     The translated model computes in float32. There, $\theta_k$ can be
#     exactly 1, and $\log(1 - \theta_k)$ is then $-\infty$. The model
#     therefore clips $1 - \theta_k$ before the logarithm. See
#     [Supported PyMC functions][supported-pymc-functions].

# %%
K = 20  # the largest number of pumps of the output
n = np.arange(1, K + 2)  # pump number n comes after n - 1 pumps
BEFORE = np.tril(np.ones((K + 1, K + 1)), -1)  # BEFORE[n, i] = 1 if i < n
SHIFT = np.eye(K + 1, k=-1)  # moves entry m - 1 to entry m
NEAR = 1.5  # |m - omega| < 1.5: within one pump of the plan


def uniform_prior(name: str) -> Any:
    """Add a Uniform(0, 10) prior with pm.Data bounds to the model"""
    lower = pm.Data(f"{name}_lower", 0.0)
    upper = pm.Data(f"{name}_upper", 10.0)
    return pm.Uniform(name, lower=lower, upper=upper)


with pm.Model() as model:
    gammap = uniform_prior("gammap")
    beta = uniform_prior("beta")
    omega = pm.Deterministic("omega", -gammap / np.log(1 - BURST))

    # the decisions of the observed trials
    theta_k = pm.math.invlogit(beta * (k - omega))
    pm.Bernoulli("djk", p=theta_k, observed=d)

    # the number of pumps in one trial
    theta_n = pm.math.invlogit(beta * (n - omega))
    log_go_on = pt.log(pt.clip(1 - theta_n, 1e-12, 1.0)) + np.log(1 - BURST)
    alive = pt.exp((BEFORE * log_go_on[..., None, :]).sum(axis=-1))  # A_n
    stop = alive * theta_n
    burst = alive * (1 - theta_n) * BURST
    total = stop + (SHIFT * burst[..., None, :]).sum(axis=-1)
    p_pumps = pm.Deterministic("p_pumps", total / total.sum(axis=-1, keepdims=True))
    pm.Deterministic("pumps", pm.Categorical.dist(p=p_pumps))

    # a stop at decision n comes after n - 1 pumps
    near_plan = pt.abs(n - 1 - omega) < NEAR
    pm.Deterministic("on_plan", (stop * near_plan).sum(axis=-1) / total.sum(axis=-1))

# %% [markdown]
# ## From PyMC to JAX
#
# `adapter_pymc.parameters` lists the priors that `elicito` reads.
# `adapter_pymc.model` returns the translated model. It returns each
# observed variable and each `pm.Deterministic` by name: here `djk`,
# `omega`, `pumps` and `on_plan`.

# %%
generative_model = adapter_pymc.model(model)()

# %% [markdown]
# ## Do the two models agree?
#
# Both models get the same priors. The JAX model and `pm.draw` each
# draw 10 000 samples. If the translation is correct, the two samples come
# from the same distribution.
#
# The Kolmogorov-Smirnov (KS) distance $D$ measures the largest difference
# between the two cumulative distributions. With 10 000 draws, a value
# below 0.05 shows agreement. For `djk`, the table shows the largest $D$ of
# the 284 decisions.


# %% tags=["hide"]
def sample_priors(pymc_model: Any, draws: int, key: Any) -> dict[str, Any]:
    """Sample the priors of a PyMC model with NumPyro, by parameter name"""
    parameters = adapter_pymc.parameters(pymc_model)
    keys = jax.random.split(key, len(parameters))
    samples = {}
    for (name, parameter), param_key in zip(parameters.items(), keys):
        args = {
            arg: float(pymc_model[hyper["name"]].get_value())
            for arg, hyper in parameter["hyperparams"].items()
        }
        samples[name] = parameter["family"](**args).sample(param_key, (draws,))
    return samples


OUTPUTS = ("omega", "pumps", "on_plan", "djk")
key_priors, key_model = jax.random.split(KEY)
prior_samples = sample_priors(model, DRAWS, key_priors)
# the translated model computes one draw; jax.vmap runs it for every draw
forward = jax.jit(jax.vmap(lambda p, k: generative_model(**p, key=k)))
model_keys = jax.random.split(key_model, DRAWS)
jax_out = forward(prior_samples, model_keys)
pm_out = pm.draw([model[name] for name in OUTPUTS], draws=DRAWS, random_seed=1)

# float32 and float64 differ in the last digits: round both, in float64
samples = {
    name: {
        "JAX": np.asarray(jax_out[name], dtype=float).reshape(DRAWS, -1).round(6),
        "PyMC": np.asarray(pm_values, dtype=float).reshape(DRAWS, -1).round(6),
    }
    for name, pm_values in zip(OUTPUTS, pm_out)
}
distance = {
    name: max(
        stats.ks_2samp(pair["JAX"][:, j], pair["PyMC"][:, j], method="asymp").statistic
        for j in range(pair["PyMC"].shape[1])
    )
    for name, pair in samples.items()
}

print(f"{'output':<8}{'JAX mean, sd':>22}{'PyMC mean, sd':>18}{'D':>8}")
for name, pair in samples.items():
    jax_stats, pm_stats = (
        f"{values.mean():.2f}, {values.std():.2f}" for values in pair.values()
    )
    print(f"{name:<8}{jax_stats:>22}{pm_stats:>18}{distance[name]:>8.3f}")
assert max(distance.values()) < TOL

# %% tags=["remove_input"]
fig, (ax_omega, ax_pumps) = plt.subplots(1, 2, figsize=(9, 3))

bins = np.linspace(0, 65, 40)
for (label, values), color in zip(samples["omega"].items(), (BLUE, ORANGE)):
    ax_omega.hist(
        values[:, 0],
        bins,
        density=True,
        histtype="step",
        lw=2,
        color=color,
        label=label,
    )
ax_omega.set(
    xlabel=r"best number of pumps $\omega$",
    ylabel="density",
    title=f"$\\omega$, D = {distance['omega']:.3f}",
)

values_m = np.arange(K + 1)
for offset, ((label, values), color) in zip(
    (-0.2, 0.2), zip(samples["pumps"].items(), (BLUE, ORANGE))
):
    share = np.bincount(values[:, 0].astype(int), minlength=K + 1) / DRAWS
    ax_pumps.bar(values_m + offset, share, width=0.4, color=color, label=label)
ax_pumps.set(
    xlabel="pumps in one trial",
    ylabel="share of the draws",
    title=f"pumps, D = {distance['pumps']:.3f}",
)
ax_pumps.grid(axis="x", visible=False)
ax_pumps.legend()
fig.tight_layout()
plt.show()

# %% [markdown]
# The distributions of the two models overlap. $\omega$ is uniform because
# its prior, $\gamma^+ \sim \operatorname{Uniform}(0, 10)$, is uniform.
#
# ## Two simulated experts
#
# A simulated expert answers with the quantiles that a chosen prior gives.
# A real expert gives these quantiles directly.
#
# | Expert | $\gamma^+$ | $\beta$ | Description |
# | :-- | :-- | :-- | :-- |
# | A | Uniform(0.3, 0.8) | Uniform(0.5, 1.5) | agrees with the data |
# | B | Uniform(1, 2) | Uniform(0.5, 1.5) | expects more risk |
#
# Each expert gives quantiles of three quantities:
#
# - **number of pumps:** "In one trial, how many times does George pump?"
# - **$\omega$:** "How many pumps does George plan to make?"
# - **on plan:** "In how many of 100 trials does George stop by himself
#   within one pump of his plan?" The expert answers with a share: 30 of
#   100 trials is 0.3.
#
# The expert answers each question with the 10 %, 25 %, 50 %, 75 % and
# 90 % quantiles. For the 10 % quantile, the question is: "Give a value
# that is too low with a probability of 10 %."
#
# The number of pumps alone is not sufficient. With the pumps alone,
# `elicito` can learn a prior with negative $\gamma^+$ and $\beta$. This
# prior also gives the quantiles of the expert, but a negative risk
# propensity has no meaning. $\omega$ is a model quantity, not an
# observation. A real expert can still answer the question "How many pumps
# does George plan to make?".
#
# $\omega$ depends on $\gamma^+$ only. The question about $\omega$ fixes
# the risk propensity; the question "on plan" gives the information about
# the consistency $\beta$.
#
# A negative consistency has no meaning either. We put this known fact into
# the prior: we replace the prior of $\beta$ that the adapter reads.
# `el.hyper` with `lower=0.0` keeps both bounds of the Uniform prior
# positive.

# %%
EXPERTS = {
    "Expert A": {"gammap": dist.Uniform(0.3, 0.8), "beta": dist.Uniform(0.5, 1.5)},
    "Expert B": {"gammap": dist.Uniform(1.0, 2.0), "beta": dist.Uniform(0.5, 1.5)},
}

# both bounds of the consistency beta are positive
parameters = adapter_pymc.parameters(model)
parameters["beta"] = el.prior(
    dist.Uniform,
    low=el.hyper("beta_lower", lower=0.0),
    high=el.hyper("beta_upper", lower=0.0),
)

PROBS = (0.1, 0.25, 0.5, 0.75, 0.9)
targets = [
    el.quantiles("pumps", probs=PROBS),
    el.quantiles("omega", probs=PROBS),
    el.quantiles("on_plan", probs=PROBS),
]

# %%
fits = {}
for expert, ground_truth in EXPERTS.items():
    eliobj = el.Elicit(
        model, targets, parameters, seeds=(1, 2, 3), epochs=400, verbose=False
    )
    fits[expert] = eliobj.fit(
        el.expert.simulator(ground_truth=ground_truth, num_samples=10_000)
    )

# %% [markdown]
# ## Did the elicitation succeed?
#
# The loss must go down and level off. The elicited quantiles must be near
# the quantiles of the expert: this is the check of the elicitation.
#
# Different priors can give the same quantiles. The learned prior can
# therefore differ from the prior of the simulated expert, and the
# elicitation is still correct.
#
# The learned prior of $\beta$ is narrower than the Uniform(0.5, 1.5) of
# the simulated experts. A consistent George stops near his plan in about
# the same share of trials for any large $\beta$. The answers therefore
# fix the lower bound of the prior better than the upper bound.
#
# `elicito` runs three replications, one for each seed. For expert B, one
# replication fails: its quantiles of $\omega$ and "on plan" lie on a
# horizontal line. The other two agree with the expert. We use the
# replication with the lowest loss.

# %% tags=["remove_input"]
for expert, fit in fits.items():
    fig, _ = fit.plot.loss(figsize=(7, 2.6))
    fig.suptitle(expert)
    plt.show()
    fig, _ = fit.plot.elicits(cols=2, figsize=(7, 2.6))
    fig.suptitle(expert)
    plt.show()

# %% [markdown]
# A Uniform prior has two bounds. The search can return them in the wrong
# order, for example a lower bound of 0.8 and an upper bound of 0.3. The
# samples are then the same, but PyMC needs `lower < upper`. We therefore
# sort each pair of bounds.
# The table lists the bounds of each prior.

# %%
PARAMETERS = ("gammap", "beta")


def bounds(fit: Any) -> dict[str, tuple[float, float]]:
    """Return the sorted Uniform bounds of each parameter, best replication"""
    values = fit.hyperparameters()
    return {
        name: tuple(sorted((values[f"{name}_lower"], values[f"{name}_upper"])))
        for name in PARAMETERS
    }


PRIORS = {"Book": {name: (0.0, 10.0) for name in PARAMETERS}}
PRIORS |= {expert: bounds(fit) for expert, fit in fits.items()}

print(f"{'prior':<10}{'gammap':>14}{'beta':>14}")
for label, prior in PRIORS.items():
    print(
        f"{label:<10}"
        + "".join(f"{f'{lo:.2f}, {hi:.2f}':>14}" for lo, hi in prior.values())
    )

# %% [markdown]
# ## From prior to posterior
#
# We now give each elicited prior back to the PyMC model with
# `pm.set_data`. PyMC then fits the model to George's data. The book prior,
# Uniform(0, 10), is the reference.

# %%
posteriors = {}
for label, prior in PRIORS.items():
    with model:
        pm.set_data(
            {
                f"{name}_{side}": value
                for name, pair in prior.items()
                for side, value in zip(("lower", "upper"), pair)
            }
        )
        # JAX runs threads; forkserver starts the chains without os.fork()
        idata = pm.sample(
            1000,
            tune=1000,
            chains=4,
            random_seed=1,
            progressbar=False,
            mp_ctx="forkserver",
        )
    posteriors[label] = idata.posterior

print(f"{'prior':<10}{'parameter':<10}{'mean':>6}{'90 % interval':>16}")
for label, posterior in posteriors.items():
    for name in PARAMETERS:
        values = posterior[name].values.ravel()
        low, high = np.quantile(values, [0.05, 0.95])
        print(
            f"{label:<10}{name:<10}{values.mean():>6.2f}{f'{low:.2f}, {high:.2f}':>16}"
        )

# %% tags=["remove_input"]
X_RANGE = {"gammap": (0.0, 2.5), "beta": (0.0, 2.0)}
SYMBOL = {"gammap": r"$\gamma^+$", "beta": r"$\beta$"}

fig, axs = plt.subplots(len(PARAMETERS), len(PRIORS), figsize=(9, 4.5), sharex="row")
for row, name in enumerate(PARAMETERS):
    grid = np.linspace(*X_RANGE[name], 1000)
    for col, (label, prior) in enumerate(PRIORS.items()):
        ax = axs[row, col]
        lower, upper = prior[name]
        prior_density = stats.uniform(lower, upper - lower).pdf(grid)
        ax.fill_between(grid, prior_density, color=GREY, alpha=0.3, lw=0)
        ax.plot(grid, prior_density, color=GREY, lw=1.5, label="prior")
        ax.hist(
            posteriors[label][name].values.ravel(),
            bins=np.linspace(*X_RANGE[name], 80),
            density=True,
            histtype="stepfilled",
            color=BLUE,
            alpha=0.6,
            label="posterior",
        )
        ax.set(xlim=X_RANGE[name])
        if row == 0:
            ax.set_title(label)
        if col == 0:
            ax.set_ylabel(f"density of {SYMBOL[name]}")
axs[0, 0].legend()
fig.tight_layout()
plt.show()

# %% [markdown]
# - **Book prior and expert A.** The posteriors are almost the same: mean
#   0.70 for $\gamma^+$ with both priors, 0.74 and 0.73 for $\beta$. The
#   data have 284 decisions, so they dominate a prior that agrees with them.
# - **Expert B.** Both posteriors stay at the lower bound of their prior:
#   $\gamma^+$ at 1 (90 % interval 1.00 to 1.01) and $\beta$ at 0.80
#   (0.80 to 0.83). The data cannot move a parameter past the bound of a
#   Uniform prior.
#
# ## Does the model fit the data?
#
# A posterior predictive check simulates new data from the fitted model.
# For each posterior draw, we simulate 90 trials and count the trials with
# each number of pumps. The figure repeats the first figure: the dots are
# George's trials, the bars and lines the median and the 90 % interval of
# the simulated trials.

# %% tags=["remove_input"]
rng = np.random.default_rng(1)
n_trials = len(pumps_obs)
shown = np.arange(11)  # George never makes more than 7 pumps
observed = np.bincount(pumps_obs, minlength=K + 1)[shown]

fig, axs = plt.subplots(1, len(PRIORS), figsize=(9, 2.8), sharey=True)
for ax, (label, posterior) in zip(axs, posteriors.items()):
    p_draws = posterior["p_pumps"].values.reshape(-1, K + 1)
    counts = rng.multinomial(n_trials, p_draws)[:, shown]
    low, mid, high = np.quantile(counts, [0.05, 0.5, 0.95], axis=0)
    ax.bar(shown, mid, color=BLUE, alpha=0.4, width=0.6, label="predicted")
    ax.vlines(shown, low, high, color=BLUE, lw=2)
    ax.plot(shown, observed, "o", color=ORANGE, ms=5, label="George")
    ax.set(title=label, xlabel="pumps in the trial", xticks=shown[::2])
    ax.grid(axis="x", visible=False)
axs[0].set_ylabel(f"trials of {n_trials}")
axs[0].legend()
fig.tight_layout()
plt.show()

# %% [markdown]
# The book prior and expert A show the same misfit. George never stops
# before the first pump, but the model predicts a median of 7 such trials.
# And George stops after one pump in 33 trials, more than the 90 % interval
# allows.
#
# With expert B, the misfit is larger. The posterior is held at the bounds
# of the prior, so the model expects more risk than George takes. It
# predicts too few trials with 1 and 3 pumps, and too many with 5 and 6
# pumps.
#
# ## Takeaways
#
# - **Translation.** One call translates the PyMC model. The largest KS
#   distance of the four outputs is 0.023.
# - **Elicitation.** Check the elicited quantiles against the quantiles of
#   the expert. Different priors can give the same quantiles.
# - **Posterior predictive check.** No prior repairs a misfit of the
#   model: George's trials with 0 and 1 pumps.
# - **Uniform priors.** A Uniform prior is a strong statement. The data
#   cannot move the posterior past its bounds. A wrong expert then gives a
#   wrong posterior, and the posterior predictive check shows it.
# - **Known facts.** Put what is known for sure into the prior
#   specification, for example a positive $\beta$. The questions to the
#   expert may not rule out impossible values.
#
# ## Appendix
#
# The PyMC3 model comes from the notebook
# [TheBARTModelofRiskTaking.ipynb](https://github.com/pymc-devs/pymc-resources/blob/main/BCM/CaseStudies/TheBARTModelofRiskTaking.ipynb)
# of pymc-resources (MIT licence). See the [case studies](index.md) for the
# credit.

# %%
import importlib.metadata
import sys

print(f"Python {sys.version.split()[0]}")
for package in ("elicito", "pymc", "jax", "numpyro"):
    print(f"{package} {importlib.metadata.version(package)}")

# %% [markdown]
# ## References
#
# - Lee, M. D., & Wagenmakers, E.-J. (2013). *Bayesian Cognitive Modeling: A
#   Practical Course*. Cambridge University Press.
