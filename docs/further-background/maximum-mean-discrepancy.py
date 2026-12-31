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
# # Maximum mean discrepancy (MMD)
#
# `elicito` compares the answers of the expert with the same statistics of the simulated
# data. The maximum mean discrepancy (MMD) is the default loss for this comparison. This
# page explains what it measures, and when a different loss or weight is better.
#
# ## The idea
#
# Take five quantiles from the expert, and the same five quantiles from the simulation.
# The MMD treats them as two sets of points on a line. It asks two questions:
#
# - How far are the points of one set from the points of the other set?
# - How far are the points from each other inside each set?
#
# If the two sets are equal, both distances are the same, and the loss is 0. The further
# the sets are apart, the larger is the loss.
#
# ## The formula
#
# Let $x_1, \dots, x_m$ be the answers of the expert, and $y_1, \dots, y_n$ the
# simulated statistics. `elicito` uses the biased estimate of the squared MMD (Gretton
# et al., 2012):
#
# $$
# \text{MMD}^2 = \frac{1}{m^2} \sum_{i,j=1}^m k(x_i, x_j)
# - \frac{2}{mn} \sum_{i=1}^{m} \sum_{j=1}^{n} k(x_i, y_j)
# + \frac{1}{n^2} \sum_{i,j=1}^n k(y_i, y_j)
# $$
#
# The kernel $k$ measures how similar two points are. The default is the **energy
# kernel**, $k(x, y) = -|x - y|$ (Feydy et al., 2019). It turns the formula into three
# mean distances:
#
# $$
# \text{MMD}^2 = 2 \, \overline{|x - y|} - \overline{|x - x'|} - \overline{|y - y'|}
# $$
#
# The other choice is the **Gaussian kernel**,
# $k(x, y) = \exp\left(-(x - y)^2 / (2 \sigma^2)\right)$. You must then choose its width
# $\sigma$.
#
# During the training, `elicito` first takes the mean of the simulated quantiles and
# correlations over the batches. It then computes this loss for each target, and adds up
# the targets with their weights. `identity` and `custom` targets keep one loss for each
# batch, because their values can be single draws.

# %%
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

import elicito as el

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
# For the examples, we use the 5, 25, 50, 75 and 95 % quantiles of Normal distributions:

# %%
PROBS = np.array([0.05, 0.25, 0.50, 0.75, 0.95])


def quantiles(mean, sd):
    """Return the five quantiles, as one batch"""
    return jnp.asarray(stats.norm.ppf(PROBS, mean, sd))[None, :]


energy = el.losses.MMD2(kernel="energy")
print(f"equal quantiles:      {energy(quantiles(0, 1), quantiles(0, 1)):.2f}")
print(f"means 0 and 1, sd 1:  {energy(quantiles(0, 1), quantiles(1, 1)):.2f}")

# %% [markdown]
# ## The loss grows with the difference
#
# We move the simulated quantiles away from the answers of the expert, step by step:

# %% tags=["remove_input"]
gaussian = el.losses.MMD2(kernel="gaussian", sigma=1.0)
shifts = np.linspace(-6, 6, 121)
fig, ax = plt.subplots(figsize=(6, 3.2), layout="constrained")
for loss, color, label in (
    (energy, BLUE, "energy kernel (default)"),
    (gaussian, ORANGE, r"Gaussian kernel, $\sigma = 1$"),
):
    values = [float(loss(quantiles(0, 1), quantiles(d, 1))) for d in shifts]
    ax.plot(shifts, values, color=color, lw=2, label=label)
ax.set_xlabel("simulated mean - mean of the expert")
ax.set_ylabel("squared MMD")
ax.legend()
plt.show()

# %% [markdown]
# With the energy kernel, the loss keeps growing. So an optimizer that starts far away
# still sees in which direction the answers are.
#
# With the Gaussian kernel, the curve is flat for a large difference. A gradient
# optimizer that starts there gets almost no signal. This is a reason to keep the
# default.
#
# ## The same difference counts less for wide answers
#
# Now the difference between the two means is always 3. We change the standard deviation
# of both sets:

# %% tags=["remove_input"]
sds = np.linspace(0.1, 6, 60)
values = [float(energy(quantiles(0, s), quantiles(3, s))) for s in sds]
fig, (left, right) = plt.subplots(1, 2, figsize=(8, 3), layout="constrained")
for row, sd in enumerate((0.5, 4.0)):
    for mean, color, label, shift in (
        (0, GREY, "expert", 0.09),
        (3, BLUE, "simulation", -0.09),
    ):
        left.plot(
            quantiles(mean, sd)[0],
            np.full(5, row + shift),
            "o",
            color=color,
            label=label if row == 0 else None,
        )
    loss = float(energy(quantiles(0, sd), quantiles(3, sd)))
    right.plot(sd, loss, "o", color=BLUE)
    right.annotate(f"{loss:.1f}", (sd, loss), xytext=(6, 6), textcoords="offset points")
left.set_yticks([0, 1], ["sd 0.5", "sd 4"])
left.set_ylim(-0.5, 1.8)
left.set_xlabel("quantiles")
left.legend(loc="upper left", ncols=2)
right.plot(sds, values, color=BLUE, lw=2)
right.set_ylim(0, None)
right.set_xlabel("standard deviation of both sets")
right.set_ylabel("squared MMD")
plt.show()

# %% [markdown]
# For narrow quantiles, a difference of 3 separates the two sets completely, and the
# loss is large. For wide quantiles, the two sets overlap, and the loss is small. This
# is what we want: a difference of 3 matters less if the quantiles cover a range of 13.
#
# ## What this means for your model
#
# **The unit of a target matters.** With the energy kernel, the loss has the unit of the
# data. The same answers in millimetres instead of centimetres give a loss that is 10
# times larger:

# %%
expert, simulation = quantiles(0, 1), quantiles(1, 1)
print(f"in centimetres:  {energy(expert, simulation):.2f}")
print(f"in millimetres:  {energy(10 * expert, 10 * simulation):.2f}")

# %% [markdown]
# A target with large numbers can dominate the total loss. Use the argument `weight` of
# the target, for example of [`el.quantiles`][elicito.specs.quantiles], to balance the
# targets.
#
# **The MMD ignores the order of the values.** This is no problem for quantiles, which
# are always sorted. If the position of a value has a meaning, use
# [`el.losses.L2`][elicito.losses.L2]. It compares the first value with the first value,
# the second with the second, and so on. [`el.correlation`][elicito.specs.correlation]
# uses it by default.
#
# You set the loss of each target with the argument `loss`:

# %%
target = el.quantiles("y", probs=tuple(PROBS), loss=el.losses.L2, weight=0.5)

# %% [markdown]
# ## References
#
# - Feydy, J., Séjourné, T., Vialard, F. X., Amari, S. I., Trouvé, A., & Peyré, G.
#   (2019). Interpolating between optimal transport and MMD using Sinkhorn divergences.
#   *AISTATS 22*, 2681-2690.
#   [PDF](http://proceedings.mlr.press/v89/feydy19a/feydy19a.pdf)
# - Gretton, A., Borgwardt, K. M., Rasch, M. J., Schölkopf, B., & Smola, A. (2012). A
#   kernel two-sample test. *Journal of Machine Learning Research, 13*(1), 723-773.
#   [PDF](https://www.jmlr.org/papers/volume13/gretton12a/gretton12a.pdf)
