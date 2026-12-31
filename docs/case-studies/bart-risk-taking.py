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
# # Risk taking in a balloon game (BART)
#
# How much risk does a player take in a balloon game, and how strictly does the player
# follow a plan? We elicit a prior for both from an expert. The first question to the
# expert leaves the prior underidentified: many priors give the same answer. We show how
# to notice this, and how to choose a better question.
#
# - **Model:** the BART model of Lee & Wagenmakers (2013, chapter 16), in PyMC
# - **Before you start:**
#   [Getting started with parametric priors][getting-started-with-parametric-priors] and
#   [Use a PyMC model][use-a-pymc-model]
# - **Run time:** about three minutes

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
import pytensor.tensor as pt
from scipy import stats

import elicito as el
from elicito.adapter import pymc as adapter_pymc

# %% tags=["hide"]
# hide the INFO messages of pm.sample; the import of pymc sets the level
logging.getLogger("pymc").setLevel(logging.WARNING)

# colours of the figures: one fixed colour for each entity
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#8a8984"
SEED_COLORS = ("#2a78d6", "#eb6834", "#3a9a5b")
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
# ## The balloon game
#
# In the Balloon Analogue Risk Task (BART), a participant pumps up a balloon on a
# screen. Each pump adds money to a temporary account. The participant can stop at any
# time and keep the money. If the balloon bursts first, the money of this trial is lost.
#
# In this case study, we follow a fictive participant, George. These are his data from
# 90 trials:

# %% tags=["hide"]
pumps_obs, cash = np.loadtxt("data/GeorgeSober.txt", skiprows=1, usecols=(5, 6)).T
pumps_obs = pumps_obs.astype(int)
stopped = cash != 0  # a burst trial gives no cash

# %% tags=["remove_input"]
values = np.arange(pumps_obs.max() + 1)
n_stop = np.bincount(pumps_obs[stopped], minlength=values.size)
n_burst = np.bincount(pumps_obs[~stopped], minlength=values.size)

fig, ax = plt.subplots(figsize=(7, 2.8))
ax.bar(values, n_stop, color=BLUE, edgecolor="white", label="George stopped")
ax.bar(
    values,
    n_burst,
    bottom=n_stop,
    color=ORANGE,
    edgecolor="white",
    label="the balloon burst",
)
ax.set(xlabel="pumps in the trial", ylabel="trials", xticks=values)
ax.grid(axis="x", visible=False)
ax.legend()
plt.show()

# %% [markdown]
# George makes 2.4 pumps per trial on average. The balloon bursts in 21 of the 90
# trials.
#
# ## The model
#
# The model explains each decision of George with two parameters:
#
# - **Risk propensity** $\gamma^+$ (`gammap`): a large value means that George takes
#   much risk. It sets his plan $\omega$, the number of pumps that he aims for:
#   $\omega = -\gamma^+ / \log(1 - p)$.
# - **Consistency** $\beta$ (`beta`): a large value means that George keeps strictly to
#   his plan. With a value near 0, he stops at random.
#
# In trial $j$, George stops at pump number $k$ with the probability
#
# $$\theta_{jk} = \operatorname{logit}^{-1}\bigl(\beta (k - \omega)\bigr).$$
#
# George believes that each pump bursts the balloon with the probability $p$. We use
# $p = 0.15$, as in the book.
#
# Both parameters are positive, so we learn a Gamma prior for each one:
#
# <div style="text-align: center">
# <img src="../../graphics/bart-plate.svg" alt="Plate figure of the BART model">
# </div>
#
# elicito learns the four orange hyperparameters: the shape $a$ and the rate $b$ of each
# Gamma prior.

# %%
BURST = 0.15  # the burst probability that George believes in
MAX_PUMPS = 20  # the largest number of pumps in the output

# pump number n comes after n - 1 pumps
n = np.arange(1, MAX_PUMPS + 2)
BEFORE = np.tril(np.ones((n.size, n.size)), -1)  # BEFORE[n, i] = 1 if i < n
SHIFT = np.eye(n.size, k=-1)  # moves entry m - 1 to entry m


def gamma_prior(name: str) -> Any:
    """Add a Gamma prior; elicito learns its two pm.Data inputs"""
    shape = pm.Data(f"{name}_shape", 1.0)
    rate = pm.Data(f"{name}_rate", 1.0)
    return pm.Gamma(name, alpha=shape, beta=rate)


def bart_model(prior: str = "gamma", trials: int = 90) -> pm.Model:
    """Build the model of the first trials, with Gamma or with book priors"""
    # one entry per decision: number of the pump, and 1 if George stops
    counts = list(zip(pumps_obs[:trials], stopped[:trials].astype(int)))
    pump = np.concatenate([np.arange(1, m + s + 1) for m, s in counts])
    stops = np.concatenate([[0] * m + [1] * s for m, s in counts])

    with pm.Model() as bart:
        if prior == "gamma":
            gammap, beta = gamma_prior("gammap"), gamma_prior("beta")
        else:
            gammap, beta = pm.Uniform("gammap", 0, 10), pm.Uniform("beta", 0, 10)
        omega = pm.Deterministic("omega", -gammap / np.log(1 - BURST))
        pm.Bernoulli("d", p=pm.math.invlogit(beta * (pump - omega)), observed=stops)

        # the possible ends of one trial
        theta = pm.math.invlogit(beta * (n - omega))
        log_go_on = pt.log(pt.clip(1 - theta, 1e-12, 1.0)) + np.log(1 - BURST)
        alive = pt.exp((BEFORE * log_go_on[..., None, :]).sum(axis=-1))
        stop = alive * theta
        burst = alive * (1 - theta) * BURST
        total = stop + (SHIFT * burst[..., None, :]).sum(axis=-1)

        p_pumps = total / total.sum(axis=-1, keepdims=True)
        p_pumps = pm.Deterministic("p_pumps", p_pumps)
        pm.Deterministic("pumps", pm.Categorical.dist(p=p_pumps))
        from_plan = (stop * pt.abs(n - 1 - omega)).sum(axis=-1)
        from_plan /= pt.clip(stop.sum(axis=-1), 1e-12, 1.0)
        pm.Deterministic("distance", from_plan)
        pm.Deterministic("burst", burst[..., :-1].sum(axis=-1) / total.sum(axis=-1))
    return bart


model = bart_model()

# %% [markdown]
# ## The expert
#
# Our expert knows the game, has watched many players, and can therefore express
# expectations about participants (such as George).
#
# ## First try: one question
#
# We start by asking the expert about the number of pumps:
#
# > "In one trial, what do you think, how many times does George pump?"
#
# The expert gives five quantiles. For the 10 % quantile, we ask for a value that is too
# high with a probability of only 10 %. To see how an expert can give such answers in
# practice, see for example the elicitation tools of
# [SHELF](https://shelf.sites.sheffield.ac.uk/software).
#
# | question | 10, 25, 50, 75 and 90 % quantile |
# | :-- | :-- |
# | `pumps` | 0, 1, 2, 4, 5 |
#
# The expert explains: "He is careful. Sometimes he takes the money at once."
#
# We learn the prior three times, each time with another seed:

# %%
PROBS = (0.1, 0.25, 0.5, 0.75, 0.9)
answers: dict[str, list[float]] = {"pumps": [0, 1, 2, 4, 5]}


def learn_prior(answers: dict[str, list[float]]) -> Any:
    """Learn the prior from the quantiles of the expert, with three seeds"""
    targets = [el.quantiles(name, probs=PROBS) for name in answers]
    eliobj = el.Elicit(model, targets, seeds=(1, 2, 3), epochs=400, verbose=False)
    return eliobj.fit(answers)


fit_one = learn_prior(answers)


# %% tags=["hide"]
def simulate(fit: Any, name: str, replication: Any = "best") -> Any:
    """Simulate one model output with a learned prior"""
    adapter_pymc.set_hyperparameters(model, fit, replication)
    return pm.draw(model[name], draws=10_000, random_seed=1)


def print_answers(fit: Any, answers: dict[str, list[float]]) -> None:
    """Print the answers of the expert, and the quantiles of each learned prior"""
    print(f"{'':<10}{'':<9}" + "".join(f"{f'{p:.0%}':>7}" for p in PROBS))
    for name, answer in answers.items():
        rows = {"expert": np.array(answer)}
        for i in range(3):
            rows[f"seed {i + 1}"] = np.quantile(simulate(fit, name, i), PROBS)
        for j, (label, row) in enumerate(rows.items()):
            print(
                f"{name if j == 0 else '':<10}{label:<9}"
                + "".join(f"{value:>7.2f}" for value in row)
            )


def plot_priors(*fits: Any, titles: tuple[str, ...]) -> None:
    """Draw the learned prior of the consistency, one line for each seed"""
    grid = np.linspace(0.005, 6, 600)
    fig, axs = plt.subplots(
        1, len(fits), figsize=(4.4 * len(fits), 2.8), sharey=True, squeeze=False
    )
    for ax, fit, title in zip(axs[0], fits, titles):
        for i, color in enumerate(SEED_COLORS):
            values = fit.hyperparameters(i)
            shape, rate = values["beta_shape"], values["beta_rate"]
            ax.plot(
                grid,
                stats.gamma(shape, scale=1 / rate).pdf(grid),
                color=color,
                lw=2,
                label=f"seed {i + 1}, mean {shape / rate:.2f}",
            )
        ax.set(xlabel=r"consistency $\beta$", title=title, ylim=(0, 1.8))
        ax.legend()
    axs[0, 0].set_ylabel("prior density")
    fig.tight_layout()
    plt.show()


# %% [markdown]
# Do the learned priors match the answers of the expert?

# %% tags=["remove_input"]
print_answers(fit_one, answers)

# %% [markdown]
# Yes: seeds 1 and 3 match the expert exactly, and seed 2 misses one quantile by one
# pump. However, this answer gives almost no information about the consistency $\beta$.
# Therefore, the prior of $\beta$ is highly underidentified:

# %% tags=["remove_input"]
plot_priors(fit_one, titles=("one question",))

# %% [markdown]
# Each seed learns a different prior. The mean of $\beta$ is between 3.23 and 23.47. The
# priors of seeds 1 and 3 have a peak at 0, which means that George often stops at
# random. The prior of seed 2 says the opposite: almost all of its values are above 6,
# so George almost always keeps to his plan. Its line is therefore flat in this figure.
#
# The reason is that two different players can make the same number of pumps. One plans
# many pumps, but often stops too early. The other plans fewer pumps, and keeps to the
# plan. We need another question to tell them apart.
#
# ## How to find a better question
#
# We need a question whose answer changes with the consistency $\beta$, but hardly with
# the plan $\omega$. We can test this before we ask the expert: we compute the answer
# for many values of $\beta$ and $\omega$.
#
# We compare three candidates:
#
# - **on plan:** the share of trials in which George stops within 1.5 pumps of his plan
# - **too early:** the share of trials in which George stops more than two pumps before
#   his plan
# - **distance:** the average distance between his last pump and his plan, in pumps
#
# For "too early" and "distance", we count only the trials in which George takes the
# money before the balloon bursts.


# %% tags=["hide"]
def candidates(omega: float, beta: float) -> tuple[float, float, float]:
    """Compute the three candidate answers for one pair of parameters"""
    theta = 1 / (1 + np.exp(-beta * (n - omega)))
    alive = np.concatenate([[1.0], np.cumprod((1 - theta) * (1 - BURST))[:-1]])
    stop = alive * theta
    distance = np.abs(n - 1 - omega)
    return (
        stop[distance < 1.5].sum(),  # noqa: PLR2004
        stop[n - 1 < omega - 2].sum() / stop.sum(),
        (stop * distance).sum() / stop.sum(),
    )


# %% tags=["remove_input"]
betas = np.linspace(0.3, 5, 80)
plans = np.linspace(2.5, 5, 51)
curves = np.array([[candidates(w, b) for w in plans] for b in betas])

fig, axs = plt.subplots(1, 3, figsize=(10, 2.8))
for j, (ax, title) in enumerate(zip(axs, ("on plan", "too early", "distance"))):
    low, high = curves[..., j].min(axis=1), curves[..., j].max(axis=1)
    ax.fill_between(betas, low, high, color=BLUE, alpha=0.4, lw=0)
    ax.set(title=title, xlabel=r"consistency $\beta$", ylim=(0, None))
axs[0].set_ylabel("answer (share)")
axs[2].set_ylabel("answer (pumps)")
fig.tight_layout()
plt.show()

# %% [markdown]
# Each band shows the answers for all plans from 2.5 to 5 pumps. A good question has a
# steep and narrow band. Steep means that the answer changes with $\beta$. Narrow means
# that the plan hardly changes the answer.
#
# "On plan" and "too early" have wide bands. "Distance" has the narrowest band for a
# $\beta$ above 1, so we choose this question. Its band becomes flat for a $\beta$ above
# 3. There, the answer gives little information about $\beta$.
#
# ## Second try: three questions
#
# We keep the first question, and ask the expert two more. The first one is about the
# plan (`omega`):
#
# > "What do you think, how many pumps does George plan to make?"
#
# The second one is about the distance to the plan (`distance`):
#
# > "Look only at the trials in which George takes the money before the balloon bursts.
# > What do you think, how far is he from his plan, on average, in pumps?"
#
# Again, the expert gives five quantiles for each question:
#
# | question | 10, 25, 50, 75 and 90 % quantile |
# | :-- | :-- |
# | `omega` | 2.5, 3.0, 3.6, 4.3, 5.0 |
# | `distance` | 1.0, 1.2, 1.5, 1.8, 2.2 |
#
# The expert explains:
#
# - **`omega`:** "Each pump adds little money. Three or four are worth the risk."
# - **`distance`:** "He gets nervous, so he often misses his plan by one or two pumps."
#
# We learn the prior again, now from all three answers:

# %%
answers |= {
    "omega": [2.5, 3.0, 3.6, 4.3, 5.0],
    "distance": [1.0, 1.2, 1.5, 1.8, 2.2],
}
fit_three = learn_prior(answers)

# %% tags=["remove_input"]
plot_priors(fit_one, fit_three, titles=("one question", "three questions"))

# %% [markdown]
# Now the three seeds learn similar priors. The mean of $\beta$ is between 0.96 and
# 1.07, and no prior has a peak at 0. The spread still differs: seed 3 learns a wider
# prior than the others.
#
# ## Show the expert what the prior predicts
#
# Before we use the prior, we show the expert what it predicts. We start with the three
# questions that the expert answered:

# %% tags=["remove_input"]
print_answers(fit_three, answers)

# %% [markdown]
# The learned priors match the answers for `omega` and `distance` well, but not all
# answers for `pumps`. For the two upper quantiles, the expert said 4 and 5, but all
# three seeds give 3 and 4. In this model, the three answers contradict each other.
#
# We tell the expert: "If George plans as you say, he makes more than four pumps in at
# most 10 % of the trials." The expert agrees, and changes the two upper quantiles for
# `pumps` to 3 and 4. We learn the prior again:

# %%
answers["pumps"] = [0, 1, 2, 3, 4]
fit = learn_prior(answers)

# %% tags=["remove_input"]
print_answers(fit, answers)

# %% [markdown]
# Now the priors also match the answers for `pumps`. Next, we show the expert a quantity
# that we did not ask about: the share of trials in which the balloon bursts.

# %%
adapter_pymc.set_hyperparameters(model, fit, "best")
burst = pm.draw(model["burst"], draws=10_000, random_seed=1)

for prob, value in zip(PROBS, np.quantile(burst, PROBS)):
    print(f"{prob:.0%} quantile: {value:.2f}")

# %% [markdown]
# The prior predicts that the balloon bursts in about 30 % of the trials. The expert
# finds this plausible, so we keep the prior. Otherwise, we would ask the expert which
# answer to change.
#
# ## Does the prior matter?
#
# We compare the elicited prior with the prior of the book, which is Uniform(0, 10) for
# both parameters. We fit the model with each prior in PyMC, first to the first 30
# trials and then to all 90 trials:

# %%
posteriors = {}
for prior in ("book", "elicited"):
    for trials in (30, 90):
        bart = bart_model("gamma" if prior == "elicited" else "uniform", trials)
        if prior == "elicited":
            adapter_pymc.set_hyperparameters(bart, fit, "best")
        with bart:
            posteriors[prior, trials] = pm.sample(
                chains=4,
                cores=1,
                random_seed=1,
                progressbar=False,
            )

# %% tags=["hide"]
for idata in posteriors.values():
    summary = pm.stats.summary(idata, var_names=["gammap", "beta"], round_to="none")
    assert (summary["r_hat"].astype(float) < 1.02).all()  # noqa: PLR2004
    assert int(idata.sample_stats["diverging"].sum()) == 0

# %% tags=["remove_input"]
print(f"{'':<11}{'':<10}{'mean and 90 % interval':^40}")
print(f"{'data':<11}{'prior':<10}{'risk propensity':>20}{'consistency':>20}")
for trials in (30, 90):
    for prior in ("book", "elicited"):
        cells = []
        for name in ("gammap", "beta"):
            draws = posteriors[prior, trials].posterior[name].values
            low, high = np.quantile(draws, [0.05, 0.95])
            cells.append(f"{draws.mean():.2f} [{low:.2f}, {high:.2f}]")
        print(f"{f'{trials} trials':<11}{prior:<10}{cells[0]:>20}{cells[1]:>20}")

# %% tags=["remove_input"]
elicited = fit.hyperparameters()
grid = np.linspace(0.005, 10, 1000)
DENSITY = {
    "book": np.full_like(grid, 0.1),
    "elicited": stats.gamma(
        elicited["beta_shape"], scale=1 / elicited["beta_rate"]
    ).pdf(grid),
}

fig, axs = plt.subplots(2, 2, figsize=(9, 4.6), sharex=True, sharey="row")
for row, trials in enumerate((30, 90)):
    for ax, (prior, density) in zip(axs[row], DENSITY.items()):
        ax.fill_between(grid, density, color=GREY, alpha=0.3, lw=0)
        ax.plot(grid, density, color=GREY, lw=1.5, label="prior")
        ax.hist(
            posteriors[prior, trials].posterior["beta"].values.ravel(),
            bins=np.linspace(0, 10, 101),
            density=True,
            histtype="stepfilled",
            color=BLUE,
            alpha=0.6,
            label="posterior",
        )
        ax.set_title(f"{prior} prior, {trials} trials")
    axs[row, 0].set_ylabel("density")
for ax in axs[1]:
    ax.set_xlabel(r"consistency $\beta$")
axs[0, 1].legend()
fig.tight_layout()
plt.show()

# %% [markdown]
# - **30 trials:** the prior makes a small difference. The 90 % interval of $\beta$ goes
#   from 0.70 to 1.59 with the book prior, and from 0.73 to 1.45 with the elicited
#   prior.
# - **90 trials:** the prior hardly matters. The interval goes from 0.56 to 0.94 with
#   the book prior, and from 0.61 to 0.95 with the elicited prior.
#
# The data have a larger effect than the prior: with either prior, the mean of $\beta$
# is about 1.1 after 30 trials, and about 0.75 after 90 trials.
#
# ## Does the model fit the data?
#
# We simulate 90 new trials from each posterior draw, and compare them with the trials
# of George:

# %% tags=["remove_input"]
rng = np.random.default_rng(1)
shown = np.arange(9)
p_draws = posteriors["elicited", 90].posterior["p_pumps"].values
counts = rng.multinomial(90, p_draws.reshape(-1, n.size))[:, shown]
low, mid, high = np.quantile(counts, [0.05, 0.5, 0.95], axis=0)
observed = np.bincount(pumps_obs, minlength=n.size)[shown]

fig, ax = plt.subplots(figsize=(7, 2.8))
ax.bar(shown, mid, color=BLUE, alpha=0.4, width=0.6, label="model, median")
ax.vlines(shown, low, high, color=BLUE, lw=2, label="model, 90 % interval")
ax.plot(shown, observed, "o", color=ORANGE, label="George")
ax.set(xlabel="pumps in the trial", ylabel="trials", xticks=shown)
ax.grid(axis="x", visible=False)
ax.legend()
plt.show()

print("pumps   George   model, median and 90 % interval")
for m in (0, 1):
    print(f"{m:>5}{observed[m]:>9}{mid[m]:>9.0f} [{low[m]:.0f}, {high[m]:.0f}]")

# %% [markdown]
# Not completely. The model predicts about 7 trials without any pump, but George always
# pumps at least once. He also makes exactly one pump in 33 trials, which is above the
# 90 % interval of 17 to 31. With 90 trials, the prior hardly matters, so another prior
# would not remove this misfit.
#
# ## The learned prior
#
# These are the priors that we elicited from the expert, with the shape $a$ and the rate
# $b$ of each Gamma distribution. They come from the seed with the lowest loss:

# %% tags=["remove_input"]
for name, label in (("gammap", "risk propensity"), ("beta", "consistency")):
    shape, rate = elicited[f"{name}_shape"], elicited[f"{name}_rate"]
    print(f"{label:<17}{name:<7}~ Gamma(a = {shape:.2f}, b = {rate:.2f})", end="")
    print(f"   mean {shape / rate:.2f}, sd {np.sqrt(shape) / rate:.2f}")

# %% [markdown]
# ## What we learned
#
# - **Compare several seeds.** With one question, all seeds matched the expert well, but
#   they learned different priors.
# - **Test a question before you ask it.** Compute its answer for many parameter values.
#   Choose a question whose answer changes with the underidentified parameter.
# - **Show the expert what the prior predicts.** Here, this revealed a contradiction
#   between the answers, and the expert corrected it.
#
# ## Limits
#
# - Seeds that agree are a good sign, but they do not prove that the prior is
#   identified.
# - The model uses $p = 0.15$ for all trials. In the data file, the burst probability is
#   10, 15 or 20 %, with 30 trials each.
#
# ## Appendix
#
# ### The outputs of the model
#
# The formulas are the same for each trial, so we omit the index $j$. George reaches
# pump $k$ with the probability
#
# $$A_k = \prod_{i < k} (1 - \theta_i)(1 - p).$$
#
# A trial with $m$ pumps ends in one of two ways:
#
# - George takes the money after $m$ pumps, with the probability
#   $S_m = A_{m+1}\,\theta_{m+1}$.
# - The balloon bursts at pump $m$, with the probability $B_m = A_m (1 - \theta_m)\,p$.
#
# From this, we compute the outputs:
#
# $$P(\text{pumps} = m) = S_m + B_m, \qquad
# \text{distance} = \frac{\sum_m S_m\,|m - \omega|}{\sum_m S_m}, \qquad
# \text{burst} = \sum_m B_m.$$
#
# ### Check of the translation
#
# `elicito` translates the PyMC model into JAX. We draw 10 000 samples from each
# version, with Gamma(1, 1) priors. The table compares the means. It also shows the
# largest difference $D$ between the two cumulative distributions (Kolmogorov-Smirnov
# distance):

# %% tags=["remove_input"]
import jax
import numpyro.distributions as dist

DRAWS = 10_000
OUTPUTS = ("omega", "pumps", "distance", "burst")
check_model = bart_model()
translated = adapter_pymc.model(check_model)()

keys = jax.random.split(jax.random.key(16), 3)
prior_draws = {
    name: dist.Gamma(1.0, 1.0).sample(key, (DRAWS,))
    for name, key in zip(("gammap", "beta"), keys)
}
jax_out = jax.vmap(lambda draw, key: translated(**draw, key=key))(
    prior_draws, jax.random.split(keys[2], DRAWS)
)
pm_out = pm.draw([check_model[name] for name in OUTPUTS], draws=DRAWS, random_seed=1)

print(f"{'output':<10}{'JAX mean':>10}{'PyMC mean':>11}{'D':>8}")
for name, pm_values in zip(OUTPUTS, pm_out):
    # float32 and float64 differ in the last digits: round both
    pair = [np.asarray(x, dtype=float).round(5) for x in (jax_out[name], pm_values)]
    distance = stats.ks_2samp(*pair, method="asymp").statistic
    print(f"{name:<10}{pair[0].mean():>10.3f}{pair[1].mean():>11.3f}{distance:>8.3f}")
    assert distance < 0.03  # noqa: PLR2004

# %% [markdown]
# ### Try it yourself
#
# The [elicito app](https://florence-bockting.github.io/elicito-app/?case=bart) turns
# this model into an interactive elicitation, with other questions than on this page.
#
# ### Source and versions
#
# The PyMC model comes from the notebook
# [TheBARTModelofRiskTaking.ipynb](https://github.com/pymc-devs/pymc-resources/blob/main/BCM/CaseStudies/TheBARTModelofRiskTaking.ipynb)
# of pymc-resources (MIT licence). See the [case studies](index.md) for the credit. We
# added the Gamma priors and the outputs for the questions.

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
