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
# # Memory retention: when the expert and the model disagree
#
# How fast do people forget? We ask an expert, and learn a prior for a forgetting curve
# from the answers. The learned prior does not match all answers, whatever seed we use.
# We show how to find the reason, and why such a prior can still be a good prior.
#
# - **Model:** the retention model of Lee & Wagenmakers (2013, chapter 10.1), in PyMC
# - **Before you start:**
#   [Getting started with parametric priors][getting-started-with-parametric-priors] and
#   [Use a PyMC model][use-a-pymc-model]
# - **Run time:** about four minutes

# %% tags=["hide"]
import os

# mkdocs runs the notebook in the repository root; the data are next to it
if os.path.isdir("docs/case-studies"):
    os.chdir("docs/case-studies")

# %%
import logging
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pymc as pm
import pytensor
import pytensor.tensor as pt
from scipy import optimize, special, stats

import elicito as el
from elicito.adapter import pymc as adapter_pymc

# %% tags=["hide"]
# hide the INFO messages of pm.sample; the import of pymc sets the level
logging.getLogger("pymc").setLevel(logging.ERROR)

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
# ## The recall task
#
# Participants study a list of 18 items. After a delay, they recall as many items as
# they can. The book gives the data of three participants at nine delays:

# %% tags=["hide"]
ITEMS = 18
t_obs = np.array([1, 2, 4, 7, 12, 21, 35, 59, 99])
recalled = np.array(
    [
        [18, 18, 16, 13, 9, 6, 4, 4, 4],
        [17, 13, 9, 6, 4, 4, 4, 4, 4],
        [14, 10, 6, 4, 4, 4, 4, 4, 4],
    ]
)
MARKERS = ("o", "s", "^")


def delay_axis(ax: Any) -> None:
    """Label the axes of a figure with the recalled items for each delay"""
    ax.set(xscale="log", xlabel="delay (seconds)", ylim=(0, ITEMS + 1))
    ax.set_xticks(t_obs, t_obs)
    ax.set_yticks(range(0, ITEMS + 1, 3))
    ax.minorticks_off()


# %% tags=["remove_input"]
fig, ax = plt.subplots(figsize=(7, 3))
for i, (counts, marker) in enumerate(zip(recalled, MARKERS)):
    ax.plot(
        t_obs,
        counts,
        marker=marker,
        color=ORANGE,
        alpha=0.4 + 0.3 * i,
        label=f"participant {i + 1}",
    )
delay_axis(ax)
ax.set_ylabel(f"recalled items of {ITEMS}")
ax.legend()
plt.show()

# %% [markdown]
# Recall drops fast at first. From a delay of 35 on, all three participants recall 4
# items. Our source of the data gives no unit for the delays. We use seconds, so that we
# can ask the expert a clear question.
#
# ## The model
#
# The model describes forgetting with two parameters:
#
# - **Decay rate** $\alpha$ (`alpha`): a large value means that people forget fast.
# - **Baseline** $\beta$ (`beta`): the share of items that people never forget.
#
# After a delay of $t$ seconds, a person recalls each item with the probability
#
# $$\theta_t = \min\bigl(1,\; e^{-\alpha t} + \beta\bigr),$$
#
# so the number of recalled items is Binomial with 18 items. Both parameters are between
# 0 and 1, so we learn a Beta prior for each one. elicito learns the two inputs `a` and
# `b` of each Beta prior.


# %%
DELAYS = (4, 12, 59)  # the delays that we ask the expert about, in seconds


def recall_probability(alpha: Any, beta: Any, t: Any) -> Any:
    """Compute the probability to recall an item after t seconds"""
    return pm.math.minimum(pm.math.exp(-alpha * t) + beta, 1.0)


def beta_prior(name: str) -> Any:
    """Add a Beta prior; elicito learns its two pm.Data inputs"""
    a = pm.Data(f"{name}_a", 1.0)
    b = pm.Data(f"{name}_b", 1.0)
    return pm.Beta(name, alpha=a, beta=b)


def retention_model() -> pm.Model:
    """Build the retention model"""
    with pm.Model() as retention:
        alpha, beta = beta_prior("alpha"), beta_prior("beta")

        # the data: all participants have the same curve
        theta = pm.math.stack([recall_probability(alpha, beta, t_obs)] * len(recalled))
        pm.Binomial("k", n=ITEMS, p=theta, observed=recalled)

        # the answers to the questions: a new person at three delays
        for t in DELAYS:
            count = pm.Binomial.dist(n=ITEMS, p=recall_probability(alpha, beta, t))
            pm.Deterministic(f"recall{t}", count)
    return retention


model = retention_model()

# %% [markdown]
# ## Ask the expert
#
# Our expert knows such memory tasks, but has not seen the data. We ask the same
# question for a delay of 4, 12 and 59 seconds:
#
# > "A new person studies 18 items. How many items does this person recall after 4
# > seconds?"
#
# The expert gives five quantiles for each delay. We invented these answers for this
# page:
#
# | question | 10, 25, 50, 75 and 90 % quantile |
# | :-- | :-- |
# | `recall4` | 14, 15, 16, 17, 18 |
# | `recall12` | 10, 12, 14, 15, 17 |
# | `recall59` | 4, 6, 9, 11, 13 |
#
# The expert explains: "After a few seconds, people have lost only one or two items.
# After a minute, they still know about half of the list."
#
# We learn the prior three times, each time with another seed:

# %%
PROBS = (0.1, 0.25, 0.5, 0.75, 0.9)
answers = {
    "recall4": [14, 15, 16, 17, 18],
    "recall12": [10, 12, 14, 15, 17],
    "recall59": [4, 6, 9, 11, 13],
}


def learn_prior(model: pm.Model) -> Any:
    """Learn the prior from the quantiles of the expert, with three seeds"""
    targets = [el.quantiles(name, probs=PROBS) for name in answers]
    eliobj = el.Elicit(model, targets, seeds=(1, 2, 3), epochs=400, verbose=False)
    return eliobj.fit(answers)


fit = learn_prior(model)


# %% tags=["hide"]
def print_answers(model: pm.Model, fit: Any) -> None:
    """Print the answers of the expert, and the quantiles of each learned prior"""
    tables = []
    for i in range(3):
        adapter_pymc.set_hyperparameters(model, fit, i)
        draws = pm.draw([model[name] for name in answers], draws=10_000, random_seed=1)
        tables.append(np.quantile(draws, PROBS, axis=1).T)
    print(f"{'':<10}{'':<9}" + "".join(f"{f'{p:.0%}':>6}" for p in PROBS))
    for row, (name, answer) in enumerate(answers.items()):
        rows = {"expert": np.array(answer)}
        rows |= {f"seed {i + 1}": table[row] for i, table in enumerate(tables)}
        for j, (label, values) in enumerate(rows.items()):
            print(
                f"{name if j == 0 else '':<10}{label:<9}"
                + "".join(f"{value:>6.0f}" for value in values)
            )
    misses = [np.abs(table - list(answers.values())).sum() for table in tables]
    print("\ntotal miss, summed over the 15 quantiles:")
    print(", ".join(f"seed {i + 1}: {m:.0f} items" for i, m in enumerate(misses)))


# %% [markdown]
# Do the learned priors match the answers of the expert?

# %% tags=["remove_input"]
print_answers(model, fit)

# %% [markdown]
# No. After 4 seconds, the expert expects 16 items, but all three seeds give 18. After
# 12 seconds, the expert expects 14 items, and the seeds give 12. All seeds miss the
# answers in the same way.
#
# ## Is it the search or the model?
#
# There are two possible reasons:
#
# - **The search:** a matching prior exists, but elicito did not find it.
# - **The model:** the curve with its two independent Beta priors cannot give these
#   answers.
#
# Three seeds with the same miss point to the model. This model has only four
# hyperparameters, so we can check it with a second search. We compute the quantiles
# directly from the model, without elicito, and minimize the total miss with a global
# optimizer. It searches the inputs `a` and `b` of both Beta priors between 0.05 and
# 400. We run it three times:


# %% tags=["hide"]
def smallest_miss() -> list[float]:
    """Search the Beta priors with the smallest total miss, with three seeds"""
    a, b = pt.dvector(), pt.dvector()
    shares = pytensor.function([a, b], [recall_probability(a, b, t) for t in DELAYS])
    points = stats.qmc.Sobol(2, seed=1).random(2**9)
    k = np.arange(ITEMS + 1)

    def quantiles(log_inputs: Any) -> Any:
        a1, b1, a2, b2 = np.exp(log_inputs)
        alphas = special.betaincinv(a1, b1, points[:, 0])
        betas = special.betaincinv(a2, b2, points[:, 1])
        rows = []
        for theta in shares(alphas, betas):
            theta = np.clip(theta, 0, 1)[:, None]  # noqa: PLW2901
            cdf = special.bdtr(k, ITEMS, theta).mean(axis=0)
            rows.append([np.argmax(cdf >= p - 1e-9) for p in PROBS])
        return np.array(rows)

    expert = np.array(list(answers.values()))
    results = []
    for seed in (1, 2, 3):
        best = optimize.differential_evolution(
            lambda x: np.abs(quantiles(x) - expert).sum(),
            bounds=[(np.log(0.05), np.log(400))] * 4,
            seed=seed,
            maxiter=60,
            polish=False,
        )
        results.append(best.fun)
    return results


# %%
for i, miss in enumerate(smallest_miss()):
    print(f"search {i + 1}: total miss of {miss:.0f} items")

# %% [markdown]
# No search comes close to 0. The best prior still misses the answers by 11 items, which
# is only a little better than the prior of elicito. So the search of elicito is not the
# problem: in this range, the answers do not fit the model with independent Beta priors.
#
# ## Why do the answers not fit the model?
#
# We look at one typical person, whose recall is equal to the medians of the expert.
# This person still knows about half of the list after a minute, so $\beta$ must be
# close to 0.5. We take $\beta = 0.5$, and compute the decay rate from each of the other
# two medians:
#
# - **16 items after 4 seconds** needs $\alpha = 0.24$. Then the person recalls only 10
#   items after 12 seconds, but the expert says 14.
# - **14 items after 12 seconds** needs $\alpha = 0.11$. Then the person recalls all 18
#   items after 4 seconds, but the expert says 16.
#
# In this model, such a person forgets fast until they reach the baseline. The expert
# expects that they forget slowly over the whole minute. These two views are not
# consistent.
#
# elicito can only learn priors of the form that we choose, here two independent Beta
# priors. If they cannot give the answers of the expert, the learned prior is a
# compromise.
#
# ## Show the expert what the prior predicts
#
# Is this compromise good enough? The expert decides. We show the expert what the
# learned prior predicts for all delays, next to the answers:


# %% tags=["hide"]
def draw_counts(t: Any) -> Any:
    """Draw the recalled items of new persons from the best learned prior"""
    adapter_pymc.set_hyperparameters(model, fit, "best")
    alphas, betas = pm.draw([model["alpha"], model["beta"]], 10_000, random_seed=1)
    theta = recall_probability(alphas[:, None], betas[:, None], np.array(t, float))
    return np.random.default_rng(1).binomial(ITEMS, theta.eval())


# %% tags=["remove_input"]
t_grid = np.geomspace(1, 99, 60)
low, mid, high = np.quantile(draw_counts(t_grid), (0.1, 0.5, 0.9), axis=0)
expert_low, _, expert_mid, _, expert_high = np.array(list(answers.values())).T

fig, ax = plt.subplots(figsize=(7, 3.2))
ax.fill_between(t_grid, low, high, color=BLUE, alpha=0.25, lw=0)
ax.plot(t_grid, mid, color=BLUE, lw=2, label="prior, median and 80 % interval")
ax.errorbar(
    DELAYS,
    expert_mid,
    yerr=(expert_mid - expert_low, expert_high - expert_mid),
    fmt="o",
    color=ORANGE,
    capsize=3,
    label="expert, median and 80 % interval",
)
delay_axis(ax)
ax.set_ylabel(f"recalled items of {ITEMS}")
ax.legend(loc="lower left")
plt.show()

print("prior, delays that we did not ask about")
print(f"{'delay':<8}" + "".join(f"{f'{p:.0%}':>6}" for p in PROBS))
for t, row in zip(
    (1, 30, 200), np.quantile(draw_counts((1, 30, 200)), PROBS, axis=0).T
):
    print(f"{f'{t} s':<8}" + "".join(f"{value:>6.0f}" for value in row))

# %% [markdown]
# The prior shows the typical shape of the model: recall is perfect for the first
# seconds, then it drops fast, and then it stays at the baseline. The medians of the
# expert are 2 items lower after 4 seconds, and 2 items higher after 12 seconds. After
# 59 seconds, they agree.
#
# The expert says: "I expected that people forget more slowly. But a difference of two
# items is small, and a fast drop is plausible too." So we keep the prior. Otherwise, we
# would ask the expert which answer to change, as in the
# [balloon game](bart-risk-taking.ipynb).
#
# ## Does the prior matter?
#
# We fit the model to the 27 counts in PyMC with two priors: the prior of the book,
# which is Beta(1, 1) for both parameters, and the elicited prior.
#
# Where the model cuts the sum to 1, every count below 18 is impossible, and the sampler
# cannot start there. So we choose the start values, and let the sampler take smaller
# steps with a higher `target_accept`:

# %%
posteriors = {}
for prior in ("book", "elicited"):
    retention = retention_model()
    if prior == "elicited":
        adapter_pymc.set_hyperparameters(retention, fit, "best")
    with retention:
        posteriors[prior] = pm.sample(
            2000,
            tune=2000,
            chains=4,
            cores=1,
            target_accept=0.99,
            initvals={"alpha": 0.3, "beta": 0.2},
            random_seed=1,
            progressbar=False,
        )

# %% tags=["hide"]
# check the sampler against the exact posterior on a grid
learned = {name: float(value) for name, value in fit.hyperparameters().items()}
grid = np.linspace(0.0025, 0.9975, 399)
grid_alpha, grid_beta = (g.ravel() for g in np.meshgrid(grid, grid))
theta = recall_probability(grid_alpha[:, None], grid_beta[:, None], t_obs.astype(float))
loglik = stats.binom.logpmf(recalled[:, None, :], ITEMS, theta.eval()).sum(axis=(0, 2))
for prior, idata in posteriors.items():
    weights = loglik.copy()
    if prior == "elicited":
        weights += stats.beta(learned["alpha_a"], learned["alpha_b"]).logpdf(grid_alpha)
        weights += stats.beta(learned["beta_a"], learned["beta_b"]).logpdf(grid_beta)
    weights = np.exp(weights - weights.max())
    summary = pm.stats.summary(idata, var_names=["alpha", "beta"], round_to="none")
    assert (summary["r_hat"].astype(float) < 1.02).all()  # noqa: PLR2004
    for name, values in (("alpha", grid_alpha), ("beta", grid_beta)):
        exact = np.average(values, weights=weights)
        draws = idata.posterior[name].values
        assert abs(draws.mean() - exact) < 0.005  # noqa: PLR2004

# %% tags=["remove_input"]
print(f"{'':<10}{'':>12}{'mean and 90 % interval':^42}")
print(f"{'prior':<10}{'divergences':>12}{'decay rate':>21}{'baseline':>21}")
for prior, idata in posteriors.items():
    cells = []
    for name in ("alpha", "beta"):
        values = idata.posterior[name].values
        low, high = np.quantile(values, (0.05, 0.95))
        cells.append(f"{values.mean():.2f} [{low:.2f}, {high:.2f}]")
    divergences = int(idata.sample_stats["diverging"].sum())
    print(f"{prior:<10}{divergences:>12}{cells[0]:>21}{cells[1]:>21}")

# %% [markdown]
# The prior makes a small difference. The posterior mean of the decay rate is 0.35 with
# the prior of the book, and 0.33 with the elicited prior. The 90 % interval is slightly
# narrower with the elicited prior.
#
# The elicited prior has a mean decay rate of 0.17. So the three participants forget
# faster than the expert expects: participants 2 and 3 lose at least half of the items
# in the first 4 seconds.
#
# The sampler reports one divergence, with the prior of the book. We compared the
# posterior means with an exact calculation on a grid, and they agree.
#
# ## Does the model fit the data?
#
# We simulate a new person from each posterior draw with the elicited prior, and compare
# them with the three participants:

# %% tags=["remove_input"]
draws = posteriors["elicited"].posterior
alphas, betas = (draws[name].values.reshape(-1, 1) for name in ("alpha", "beta"))
theta = recall_probability(alphas, betas, t_obs.astype(float)).eval()
new = np.random.default_rng(1).binomial(ITEMS, theta)
low, mid, high = np.quantile(new, (0.05, 0.5, 0.95), axis=0)

fig, ax = plt.subplots(figsize=(7, 3.2))
ax.fill_between(t_obs, low, high, color=BLUE, alpha=0.25, lw=0)
ax.plot(t_obs, mid, color=BLUE, lw=2, label="model, median and 90 % interval")
for i, (row, marker) in enumerate(zip(recalled, MARKERS)):
    ax.plot(
        t_obs,
        row,
        marker,
        color=ORANGE,
        alpha=0.4 + 0.3 * i,
        label=f"participant {i + 1}",
    )
delay_axis(ax)
ax.set_ylabel(f"recalled items of {ITEMS}")
ax.legend()
plt.show()

print("delays with a count outside the 90 % interval")
for i, row in enumerate(recalled):
    print(f"participant {i + 1}: {t_obs[(row < low) | (row > high)].tolist()}")

# %% [markdown]
# Not completely. Participant 1 recalls more items than the model predicts at the delays
# 2 to 12, and participant 3 recalls fewer at the delay 1. The model has one
# curve for all participants, so no prior can remove this misfit. The book continues
# with a model in which each participant has a different curve (chapter 10.2).
#
# ## The learned prior
#
# These are the priors that we elicited from the expert. They come from the seed with
# the lowest loss:

# %% tags=["remove_input"]
for name, label in (("alpha", "decay rate"), ("beta", "baseline")):
    a, b = learned[f"{name}_a"], learned[f"{name}_b"]
    beta_dist = stats.beta(a, b)
    print(f"{label:<12}{name:<6}~ Beta(a = {a:.2f}, b = {b:.2f})", end="")
    print(f"   mean {beta_dist.mean():.2f}, sd {beta_dist.std():.2f}")

# %% [markdown]
# ## What we learned
#
# - **Compare the learned prior with the answers.** A fit always returns a prior, also
#   if this prior does not match the expert.
# - **Find out why they differ.** Look for the same miss in several seeds. For a small
#   model, run a second search.
# - **A prior does not have to match every answer.** elicito can only learn priors of
#   the form that you choose for your model. If the expert expects something else, the
#   prior is a compromise.
# - **Let the expert decide.** Show what the prior predicts, and ask if the differences
#   are acceptable.
#
# ## Limits
#
# - A second search is only possible for a model with few hyperparameters.
# - The model has the same curve for all participants.
# - The priors of $\alpha$ and $\beta$ are independent. In a separate check, a joint
#   prior matched all answers. It has two groups of people: one forgets fast down to a
#   high baseline, the other one forgets slowly and has no baseline. The expert did not
#   describe such groups. See [the tutorial on joint
#   priors](../tutorials/getting-started-deep.ipynb).
#
# ## Appendix
#
# ### Check of the translation
#
# `elicito` translates the PyMC model into JAX. We draw 10 000 samples from each version
# of the model, with Beta(1, 1) priors. The table compares the means. It also
# shows the largest difference $D$ between the two cumulative distributions
# (Kolmogorov-Smirnov distance):

# %% tags=["remove_input"]
import jax
import numpyro.distributions as dist

DRAWS = 10_000
check_model = retention_model()
translated = adapter_pymc.model(check_model)()

keys = jax.random.split(jax.random.key(10), 3)
prior_draws = {
    name: dist.Beta(1.0, 1.0).sample(key, (DRAWS,))
    for name, key in zip(("alpha", "beta"), keys)
}
jax_out = jax.vmap(lambda draw, key: translated(**draw, key=key))(
    prior_draws, jax.random.split(keys[2], DRAWS)
)
pm_out = pm.draw([check_model[name] for name in answers], draws=DRAWS, random_seed=1)

print(f"{'output':<10}{'JAX mean':>10}{'PyMC mean':>11}{'D':>8}")
for name, pm_values in zip(answers, pm_out):
    pair = [np.asarray(values, dtype=float) for values in (jax_out[name], pm_values)]
    distance = stats.ks_2samp(*pair, method="asymp").statistic
    print(f"{name:<10}{pair[0].mean():>10.2f}{pair[1].mean():>11.2f}{distance:>8.3f}")
    assert distance < 0.03  # noqa: PLR2004

# %% [markdown]
# ### Source and versions
#
# The PyMC model and the data come from the notebook
# [MemoryRetention.ipynb](https://github.com/pymc-devs/pymc-resources/blob/main/BCM/CaseStudies/MemoryRetention.ipynb)
# of pymc-resources (MIT licence). See the [case studies](index.md) for the credit. We
# added the learned Beta priors and the outputs for the questions.

# %% tags=["remove_input"]
import importlib.metadata
import sys

print(f"Python {sys.version.split()[0]}")
for package in ("elicito", "pymc", "jax", "numpyro"):
    print(f"{package} {importlib.metadata.version(package)}")

# %% [markdown]
# ## References
#
# - Lee, M. D., & Wagenmakers, E.-J. (2013). *Bayesian Cognitive Modeling: A Practical
#   Course*. Cambridge University Press.
