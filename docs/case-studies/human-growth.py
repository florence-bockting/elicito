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
# # How boys grow: ask about heights, not about parameters
#
# How tall is a boy at each age? A growth curve answers this with five parameters, but
# most people cannot say anything about these parameters. We show what happens if we ask
# for them anyway. Then we ask about heights, and show why the expert must see the whole
# curve that a prior predicts.
#
# - **Model:** the growth curve of Preece & Baines (1978), in JAX
# - **Before you start:**
#   [Getting started with parametric priors][getting-started-with-parametric-priors]
# - **Run time:** about one minute

# %% tags=["hide"]
import os

# mkdocs runs the notebook in the repository root; the data are next to it
if os.path.isdir("docs/case-studies"):
    os.chdir("docs/case-studies")

# %%
from typing import Any

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import numpyro.distributions as dist

import elicito as el

# %% tags=["hide"]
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
# ## The model
#
# Children grow more slowly from year to year, until the growth spurt of the teenage
# years. After the spurt, growth stops. Preece & Baines (1978) describe the height $h$
# at age $t$ with one curve:
#
# $$h(t) = h_1 - \frac{2\,(h_1 - h_*)}{e^{s_0 (t - t_*)} + e^{s_1 (t - t_*)}}$$
#
# - **Adult height** $h_1$, in cm.
# - **Turning point:** at the age $t_*$ (`ts`), the boy has the height $h_*$ (`hts`).
#   This is close to the growth spurt.
# - **Growth rates** $s_0$ (`s0`) and $s_1$: the first one controls the growth in
#   childhood, the second one the growth in the spurt.


# %%
def height(age: Any, hts: Any, dh: Any, ts: Any, s0: Any, ds: Any) -> Any:  # noqa: PLR0913
    """Compute the height in cm; dh = h1 - hts, and ds = s1 - s0"""
    slow, fast = s0 * (age - ts), (s0 + ds) * (age - ts)
    return hts + dh - 2 * dh * jnp.exp(-jnp.logaddexp(slow, fast))


# %% tags=["remove_input"]
example = dict(hts=163.0, dh=11.7, ts=14.6, s0=0.1, ds=1.1)
ages = np.linspace(2, 20, 200)

fig, ax = plt.subplots(figsize=(7, 3.2))
ax.plot(ages, height(ages, **example), color=BLUE, lw=2)
ax.axhline(174.7, color=GREY, lw=1, ls="--")
ax.plot(14.6, 163, "o", color=ORANGE)
ax.annotate("adult height $h_1$", (2, 178), color=GREY)
ax.annotate("turning point $(t_*, h_*)$", (14.9, 158), color=ORANGE)
ax.annotate("$s_0$: childhood", (5.5, 104))
ax.annotate("$s_1$: spurt", (12.0, 140))
ax.set(xlabel="age (years)", ylabel="height (cm)", ylim=(80, 188))
ax.set_xticks(range(2, 21, 2))
plt.show()

# %% [markdown]
# The figure uses values close to the average boy in Preece & Baines (1978).
#
# Each boy has his own curve. So we need a prior for the five parameters that describes
# the curves of all boys.
#
# ## First try: ask for the parameters
#
# Hartmann et al. (2020) tried this with five doctoral students. They explained the
# model, and asked each person for a prior for each parameter. These are the published
# means (standard deviations):
#
# | person | $h_1$ | $h_*$ | $s_0$ | $s_1$ | $t_*$ |
# | :-- | --: | --: | --: | --: | --: |
# | 1 | 176 (10.3) | 129 (5.8) | 1.2 (1.1) | 1.2 (1.1) | 12.5 (0.8) |
# | 2 | 173 (10.1) | 129 (5.6) | 0.5 (0.2) | 0.5 (0.2) | 12.9 (0.7) |
# | 3 | 175 (12.1) | 79 (6.1) | 0.2 (0.1) | 0.9 (0.1) | 6.9 (1.7) |
# | 4 | 51 (8.0) | 129 (5.6) | 5.1 (1.6) | 5.1 (1.6) | 12.9 (0.8) |
# | 5 | 160 (12.5) | 122 (7.6) | 3.3 (1.8) | 3.3 (1.8) | 11.7 (2.3) |
#
# Four of the five give a plausible adult height. But what heights do these priors
# predict for a child? We draw 200 curves from each prior:

# %% tags=["hide"]
# (mean, variance) of h1, h*, s0, s1 and t*: Table 1 of the paper for person 1, and
# Tables 1 to 4 of the supplement for the others. For person 2, the paper gives only the
# upper limit 0.04 for the variances of s0 and s1.
PARAMETER_ANSWERS = {
    1: [(176.2, 105.3), (129.1, 33.6), (1.2, 1.13), (1.2, 1.13), (12.5, 0.57)],
    2: [(172.7, 101.6), (129.1, 31.0), (0.51, 0.04), (0.5, 0.04), (12.9, 0.5)],
    3: [(174.6, 146.3), (78.5, 37.2), (0.2, 0.004), (0.9, 0.004), (6.9, 2.9)],
    4: [(50.5, 64.5), (129.1, 31.0), (5.1, 2.7), (5.1, 2.7), (12.9, 0.6)],
    5: [(159.66, 155.96), (121.75, 57.27), (3.3, 3.3), (3.3, 3.3), (11.7, 5.36)],
}


def published_curves(person: int, age: Any, draws: int = 10_000) -> Any:
    """Draw growth curves from the LogNormal priors of one person"""
    rng = np.random.default_rng(1)
    values = []
    for mean, variance in PARAMETER_ANSWERS[person]:
        scale2 = np.log(1 + variance / mean**2)
        loc = np.log(mean) - scale2 / 2
        values.append(rng.lognormal(loc, np.sqrt(scale2), (draws, 1)))
    h1, hts, s0, s1, ts = values
    exponent = np.logaddexp(s0 * (age - ts), s1 * (age - ts))
    return h1 - 2 * (h1 - hts) * np.exp(-exponent)


# %% tags=["remove_input"]
fig, axs = plt.subplots(1, 5, figsize=(11, 2.6), sharey=True)
for ax, person in zip(axs, PARAMETER_ANSWERS):
    curves = published_curves(person, ages, draws=200)
    ax.plot(ages, curves.T, color=BLUE, alpha=0.12, lw=0.8)
    ax.axhline(0, color=GREY, lw=1)
    ax.set(title=f"person {person}", xlabel="age (years)", ylim=(-100, 300))
axs[0].set_ylabel("height (cm)")
fig.tight_layout()
plt.show()

print("median height in cm")
print(f"{'person':<8}{'2.5 years':>12}{'10 years':>12}{'17.5 years':>12}")
for person in PARAMETER_ANSWERS:
    medians = np.median(published_curves(person, np.array([2.5, 10, 17.5])), axis=0)
    print(f"{person:<8}" + "".join(f"{value:>12.3g}" for value in medians))

# %% [markdown]
# These heights are absurd. For four of the five people, the median height at 2.5 years
# is negative. For person 4, it is far larger than the distance to the sun. The heights
# at 17.5 years are more plausible, because the adult height is easy to imagine.
#
# These five people know how tall children are. They do not know what a growth rate of
# $s_0 = 0.1$ means. We asked the wrong question.
#
# ## Second try: ask for heights
#
# Now we ask about something that the expert can see:
#
# > "Think of a boy, picked at random. How tall is he at the age of 2.5 years? And at 10
# > and 17.5 years?"
#
# Hartmann et al. also asked for heights, and all five people were more comfortable with
# these questions. The paper does not publish their answers, so we wrote the answers for
# this page. We rounded the percentiles of the
# [CDC growth charts](https://www.cdc.gov/growthcharts/) to whole cm:
#
# | question | 10, 25, 50, 75 and 90 % quantile |
# | :-- | :-- |
# | `h2.5` | 87, 89, 91, 94, 96 |
# | `h10` | 130, 134, 139, 143, 147 |
# | `h17.5` | 166, 171, 176, 181, 185 |
#
# We do not ask for the height at birth, because this curve does not describe the first
# two years of life.
#
# The model draws one boy, and returns his heights with a small measurement error. It
# also returns the age at which he grows fastest. We need this age later. The
# [appendix](#the-age-of-the-growth-spurt) explains the formula.

# %%
AGES = {"h2.5": 2.5, "h10": 10.0, "h14": 14.0, "h17.5": 17.5}
ERROR = 0.5  # standard deviation of the measurement error, in cm


def growth_model(  # noqa: PLR0913
    hts: Any, dh: Any, ts: Any, s0: Any, ds: Any, *, key: Any
) -> dict[str, Any]:
    """Simulate the measured heights of one boy, and the age of his growth spurt"""
    s1 = s0 + ds
    root = jnp.sqrt(jnp.maximum((s0 + s1) ** 2 - 8 * s0 * s1, 0.0))
    rate = (s0 + s1 + root) / 4
    spurt = ts + jnp.log(jnp.maximum(rate - s0, 1e-6) / (s1 - rate)) / ds

    errors = ERROR * jax.random.normal(key, (len(AGES),))
    heights = height(jnp.array(list(AGES.values())), hts, dh, ts, s0, ds) + errors
    return dict(zip(AGES, heights)) | {"spurt": jnp.clip(spurt, 0.0, 25.0)}


# %% [markdown]
# All parameters are positive, so we learn a LogNormal prior for each one. We learn
# $h_1 - h_*$ (`dh`) and $s_1 - s_0$ (`ds`) instead of $h_1$ and $s_1$. A positive
# difference guarantees that a boy never shrinks. We also give a wide range for the
# median of each parameter:

# %%
MEDIANS = {
    "hts": (130, 200),  # cm
    "dh": (3, 40),  # cm
    "ts": (10, 18),  # years
    "s0": (0.02, 0.5),  # 1 / year
    "ds": (0.3, 5),  # 1 / year
}

parameters = {
    name: el.prior(
        dist.LogNormal,
        loc=el.hyper(f"{name}_loc", lower=np.log(low), upper=np.log(high)),
        scale=el.hyper(f"{name}_scale", lower=0, upper=0.3),
    )
    for name, (low, high) in MEDIANS.items()
}

# %% [markdown]
# We learn the prior three times, each time with another seed:

# %%
PROBS = (0.1, 0.25, 0.5, 0.75, 0.9)
answers: dict[str, list[float]] = {
    "h2.5": [87, 89, 91, 94, 96],
    "h10": [130, 134, 139, 143, 147],
    "h17.5": [166, 171, 176, 181, 185],
}


def learn_prior(answers: dict[str, list[float]]) -> Any:
    """Learn the prior from the quantiles of the expert, with three seeds"""
    eliobj = el.Elicit(
        growth_model,
        [el.quantiles(name, probs=PROBS) for name in answers],
        parameters,
        cmaes={"sigma0": 1.0},
        seeds=(1, 2, 3),
        epochs=2000,
        B=32,
        num_samples=200,
        verbose=False,
    )
    return eliobj.fit(answers)


fit_three = learn_prior(answers)


# %% tags=["hide"]
def draw_boys(fit: Any, replication: Any = "best", draws: int = 10_000) -> Any:
    """Draw the parameters of boys from a learned prior"""
    values = fit.hyperparameters(replication)
    rng = np.random.default_rng(1)
    return {
        name: rng.lognormal(
            float(values[f"{name}_loc"]), float(values[f"{name}_scale"]), draws
        )
        for name in MEDIANS
    }


def simulate(fit: Any, replication: Any = "best") -> Any:
    """Simulate the outputs of the model with a learned prior"""
    boys = draw_boys(fit, replication)
    keys = jax.random.split(jax.random.key(1), len(boys["ts"]))
    return jax.vmap(lambda boy, key: growth_model(**boy, key=key))(boys, keys)


def print_answers(fit: Any, answers: dict[str, list[float]]) -> None:
    """Print the answers of the expert, and the quantiles of each learned prior"""
    outputs = [simulate(fit, i) for i in range(3)]
    print(f"{'':<8}{'':<9}" + "".join(f"{f'{p:.0%}':>7}" for p in PROBS))
    for name in (*AGES, "spurt"):
        if name not in answers:
            continue
        digits = 1 if name == "spurt" else 0
        rows = {"expert": np.array(answers[name])}
        for i, output in enumerate(outputs):
            rows[f"seed {i + 1}"] = np.quantile(np.asarray(output[name]), PROBS)
        for j, (label, row) in enumerate(rows.items()):
            print(
                f"{name if j == 0 else '':<8}{label:<9}"
                + "".join(f"{value:>7.{digits}f}" for value in row)
            )


def plot_curves(*fits: Any, titles: tuple[str, ...]) -> None:
    """Draw the median growth in cm per year, one line for each seed"""
    grid = np.linspace(3, 19, 161)
    fig, axs = plt.subplots(
        2, len(fits), figsize=(4.6 * len(fits), 4.8), sharex=True, sharey="row"
    )
    axs = np.reshape(axs, (2, len(fits)))
    for column, fit, title in zip(axs.T, fits, titles):
        for i, color in enumerate(SEED_COLORS):
            boys = {k: v[:, None] for k, v in draw_boys(fit, i, 2000).items()}
            curves = np.asarray(height(grid, **boys))
            speed = np.gradient(curves, grid, axis=1)
            for ax, lines in zip(column, (curves, speed)):
                ax.plot(
                    grid,
                    np.median(lines, axis=0),
                    color=color,
                    lw=2,
                    label=f"seed {i + 1}",
                )
        column[0].set_title(title)
        column[1].set_xlabel("age (years)")
    axs[0, 0].set_ylabel("height (cm)")
    axs[1, 0].set_ylabel("growth (cm per year)")
    axs[0, 0].legend()
    fig.tight_layout()
    plt.show()


# %% [markdown]
# Do the learned priors match the answers of the expert?

# %% tags=["remove_input"]
print_answers(fit_three, answers)

# %% [markdown]
# The medians match well: the largest difference is 4 cm, for seed 2 at 10 years. At 2.5
# years, the priors are wider than the answers. We come back to this below.
#
# So the prior looks good, and the three seeds agree. Can we use it?
#
# ## Show the expert the whole curve
#
# The expert answered for three ages only. Before we use the prior, we show what it
# predicts for all ages. For each seed, we draw the median height, and the median growth
# per year:

# %% tags=["remove_input"]
plot_curves(fit_three, titles=("three heights",))

for i in range(3):
    spurt = np.quantile(np.asarray(simulate(fit_three, i)["spurt"]), (0.1, 0.5, 0.9))
    low, mid, high = spurt
    print(f"seed {i + 1}: fastest growth at {mid:.1f} years [{low:.1f}, {high:.1f}]")

# %% [markdown]
# All three priors are wrong in the same way. They predict that boys grow faster and
# faster until the age of about 10. Real boys grow more slowly from year to year, and
# have their growth spurt later.
#
# ## Third try: ask about the growth spurt
#
# The expert objects: "Boys grow fastest at 13 or 14, not at 10." The three heights do
# not contain this information, because no question is about the years between 10 and
# 17.5. So we ask two more questions:
#
# > "How tall is a boy at the age of 14 years?"
# >
# > "At what age does a boy grow fastest?"
#
# The answers for the height again come from the CDC growth charts. We invented the
# answers for the age:
#
# | question | 10, 25, 50, 75 and 90 % quantile |
# | :-- | :-- |
# | `h14` | 154, 159, 164, 170, 174 |
# | `spurt` | 12.6, 13.1, 13.6, 14.1, 14.6 |

# %%
answers |= {
    "h14": [154, 159, 164, 170, 174],
    "spurt": [12.6, 13.1, 13.6, 14.1, 14.6],
}
fit = learn_prior(answers)

# %% tags=["remove_input"]
plot_curves(fit_three, fit, titles=("three heights", "with the growth spurt"))

# %% [markdown]
# Now all three seeds predict the growth that we know from real boys: it slows down
# until the age of 10, and has a peak of 8 to 9 cm per year at about 13.5 years. Do the
# priors still match the answers?

# %% tags=["remove_input"]
print_answers(fit, answers)

# %% [markdown]
# The medians match within 1 cm, and the median age of the spurt within 0.1 years. Two
# spreads do not match:
#
# - **Height at 2.5 years:** the prior is too wide. Its 80 % interval goes from about 83
#   to 100 cm, but the expert said 87 to 96 cm.
# - **Age of the spurt:** the prior is too narrow. Its 80 % interval goes from about
#   13.1 to 13.8 years, but the expert said 12.6 to 14.6 years.
#
# More training would probably not help, because the two answers pull the prior in
# different directions. In the learned prior, boys differ mostly in $h_*$. This
# parameter moves the whole curve up or down by the same number of cm, but real boys
# differ less at 2.5 years than at 17.5 years. If we also let the turning point vary as
# much as the expert says, the 80 % interval at 2.5 years becomes even wider, from 79 to
# 103 cm.
#
# ## Check the ages that we did not ask about
#
# The CDC growth charts give the heights for all ages from 2 to 20 years. We compare
# them with the prior. At 2.5, 10, 14 and 17.5 years, this is no independent check,
# because the answers come from the same charts. Between these ages, it is:

# %% tags=["remove_input"]
cdc = np.loadtxt("data/cdc-stature-boys.csv", delimiter=",", skiprows=3)
cdc_age, cdc_low, cdc_mid, cdc_high = cdc[:, [0, 1, 3, 5]].T
cdc_age = cdc_age / 12
curves = np.asarray(
    height(cdc_age, **{k: v[:, None] for k, v in draw_boys(fit).items()})
)
low, mid, high = np.quantile(curves, (0.1, 0.5, 0.9), axis=0)

fig, ax = plt.subplots(figsize=(7, 3.6))
ax.fill_between(cdc_age, low, high, color=BLUE, alpha=0.25, lw=0)
ax.plot(cdc_age, mid, color=BLUE, lw=2, label="prior, median and 80 % interval")
ax.plot(cdc_age, cdc_mid, color=ORANGE, lw=2, label="CDC, median and 80 % interval")
ax.plot(cdc_age, cdc_low, color=ORANGE, lw=1, ls="--")
ax.plot(cdc_age, cdc_high, color=ORANGE, lw=1, ls="--")
ax.plot(list(AGES.values()), [62] * 4, "^", color=GREY, label="ages of the questions")
ax.set(xlabel="age (years)", ylabel="height (cm)", ylim=(58, 195))
ax.set_xticks(range(2, 21, 2))
ax.legend(loc="lower right")
plt.show()

print("height in cm, median and 80 % interval")
print(f"{'age':<6}{'CDC':>18}{'prior':>18}")
for age in (4, 6, 8, 12, 16):
    j = np.abs(cdc_age - age).argmin()
    reference = f"{cdc_mid[j]:.0f} [{cdc_low[j]:.0f}, {cdc_high[j]:.0f}]"
    print(f"{age:<6}{reference:>18}{f'{mid[j]:.0f} [{low[j]:.0f}, {high[j]:.0f}]':>18}")

# %% [markdown]
# The median of the prior follows the growth chart closely at all ages. The largest
# difference in the table is 2 cm, at 6 years. The intervals are too wide for young
# children, as we saw above, and fit well from 10 years on.
#
# ## The learned prior
#
# This is the prior for the growth curve of a boy. It comes from the seed with the
# lowest loss:

# %% tags=["remove_input"]
LABELS = {
    "hts": "height at the turning point (cm)",
    "dh": "growth after it (cm)",
    "ts": "age at the turning point (years)",
    "s0": "growth rate s0 (1/year)",
    "ds": "difference s1 - s0 (1/year)",
}
learned = fit.hyperparameters()
for name, label in LABELS.items():
    loc, scale = float(learned[f"{name}_loc"]), float(learned[f"{name}_scale"])
    print(f"{label:<34}{name:<4}~ LogNormal({loc:>6.3f}, {scale:.3f})", end="")
    print(f"   median {np.exp(loc):.3g}")

# %% [markdown]
# The second number of each LogNormal is the spread. It is close to 0 for `dh`, `ts` and
# `s0`, so this prior treats these three parameters as almost the same for all boys. Do
# not use it for a single boy without a wider prior for them: a boy with an early or a
# late growth spurt is almost impossible under this prior.
#
# ## What we learned
#
# - **Ask about what the expert can see.** People know how tall children are, but not
#   what a growth rate of 0.1 per year means.
# - **Translate the parameters into heights.** This shows at once if a prior is absurd,
#   also if you choose the prior yourself.
# - **Show the whole curve, not only the answers.** The first prior matched the median
#   answers, and the three seeds agreed. The growth spurt was still years too early.
#
# ## Limits
#
# - We wrote the answers for this page. A real expert would not give the percentiles of
#   a growth chart.
# - The five parameters are independent in the prior. Real boys probably need a prior
#   with correlations, for example between the age and the height at the turning point.
# - The curve does not describe the first two years of life.
#
# ## Appendix
#
# ### The age of the growth spurt
#
# Let $y = h_1 - h$ be the growth that is left. The model says $y' = -s\,y$, where the
# rate $s$ rises from $s_0$ to $s_1$ with $s' = (s_1 - s)(s - s_0)$. The boy grows with
# the speed $s\,y$. The speed has its maximum where $s' = s^2$, so
#
# $$s = \tfrac14 \left(s_0 + s_1 + \sqrt{(s_0 + s_1)^2 - 8 s_0 s_1}\right), \qquad
# \text{age} = t_* + \frac{1}{s_1 - s_0} \log\frac{s - s_0}{s_1 - s}.$$
#
# If the root does not exist, the curve has no growth spurt. The code then sets the root
# to 0, so the age has no meaning for this boy. Under the learned priors, this happens
# for at most 0.1 % of the boys, too few to change the quantiles.
#
# ### Changes to the model of Hartmann et al.
#
# Hartmann et al. add a Weibull distribution around the curve, for the differences
# between people. We leave it out. In our tests, this distribution explained all
# differences, and the priors for the five curve parameters shrank to single points. In
# our model, the differences between boys must come from their curves.
#
# Their paper also gives the priors that they learned from the heights. We do not use
# these priors as answers, because the rounded numbers do not describe children. The
# prior of person 1 gives a median height of 89 cm at birth.
#
# ### Versions

# %% tags=["remove_input"]
import importlib.metadata
import sys

print(f"Python {sys.version.split()[0]}")
for package in ("elicito", "jax", "numpyro"):
    print(f"{package} {importlib.metadata.version(package)}")

# %% [markdown]
# ## References
#
# - Hartmann, M., Agiashvili, G., Bürkner, P., & Klami, A. (2020). Flexible prior
#   elicitation via the prior predictive distribution. *Proceedings of Machine Learning
#   Research*, 124, 1129-1138. [Paper and
#   supplement](https://proceedings.mlr.press/v124/hartmann20a.html).
# - Kuczmarski, R. J., et al. (2002). 2000 CDC growth charts for the United States:
#   Methods and development. *Vital and Health Statistics*, 11(246).
# - Preece, M. A., & Baines, M. J. (1978). A new family of mathematical models
#   describing the human growth curve. *Annals of Human Biology*, 5(1), 1-24.
