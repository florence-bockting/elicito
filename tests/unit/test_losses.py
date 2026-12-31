"""
Unittests for losses.py module
"""

import jax
import jax.numpy as jnp
import pytest

from elicito.losses import L2, MMD2, indiv_loss, preprocess, spread_penalty, total_loss
from elicito.specs import correlation, custom, identity, quantiles

X = jnp.array([[0.0, 1.0, 2.0], [1.0, 1.0, 1.0]])
Y = jnp.array([[0.5, 1.5, 3.0], [0.0, 2.0, 4.0]])

KERNELS = {
    "energy": dict(kernel="energy"),
    "gaussian": dict(kernel="gaussian", sigma=2.0),
}
LOSSES = {
    "energy": MMD2(kernel="energy"),
    "gaussian": MMD2(kernel="gaussian", sigma=2.0),
    "L2": L2,
}


def draws(sd: float, seed: int = 0) -> jax.Array:
    """Return prior draws of shape [B, num_samples, num_params]."""
    return sd * jax.random.normal(jax.random.key(seed), (4, 500, 2))


def test_spread_penalty_is_a_scalar():
    assert spread_penalty(draws(1.0)).shape == ()


def test_spread_penalty_falls_with_the_spread():
    assert spread_penalty(draws(2.0)) < spread_penalty(draws(0.5))


def test_spread_penalty_is_large_and_finite_at_a_point_mass():
    penalty = spread_penalty(jnp.zeros((4, 500, 2)))
    assert jnp.isfinite(penalty)
    assert penalty > 18.0  # -log(1e-8) = 18.4


def test_spread_penalty_has_a_gradient_that_widens_the_prior():
    # a larger scale lowers the penalty
    assert jax.grad(lambda scale: spread_penalty(scale * draws(1.0)))(0.5) < 0.0


def test_spread_penalty_is_the_negative_mean_log_sd():
    # the two parameters have the sd 1 and sqrt(5)
    samples = jnp.array([[[0.0, 0.0], [2.0, 2.0], [0.0, 4.0], [2.0, 6.0]]])
    expected = -0.25 * jnp.log(5.0)
    assert float(spread_penalty(samples)) == pytest.approx(float(expected), abs=1e-6)


def test_energy_mmd_keeps_the_value_of_the_tensorflow_version():
    assert float(MMD2(kernel="energy")(X, Y)) == pytest.approx(0.99990, abs=1e-5)


def test_gaussian_mmd_divides_by_sigma_squared():
    x, y = jnp.array([[0.0, 1.0]]), jnp.array([[0.0, 2.0]])
    # for these points the MMD is (1 - k(1)) / 2, k(u) = exp(-u / (2 sigma**2))
    expected = (1.0 - jnp.exp(-1.0 / 8.0)) / 2.0
    mmd = MMD2(kernel="gaussian", sigma=2.0)(x, y)
    assert float(mmd) == pytest.approx(float(expected), abs=1e-6)


@pytest.mark.parametrize("kernel", KERNELS)
def test_mmd_of_identical_inputs_is_zero(kernel):
    assert float(MMD2(**KERNELS[kernel])(X, X)) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("kernel", KERNELS)
def test_mmd_is_symmetric(kernel):
    mmd = MMD2(**KERNELS[kernel])
    assert float(mmd(X, Y)) == pytest.approx(float(mmd(Y, X)), abs=1e-6)


@pytest.mark.parametrize("kernel", KERNELS)
def test_mmd_grows_with_the_shift(kernel):
    mmd = MMD2(**KERNELS[kernel])
    assert 0.0 < float(mmd(X, X + 0.5)) < float(mmd(X, X + 2.0))


def test_gaussian_mmd_needs_sigma():
    with pytest.raises(ValueError, match="^You need to pass a 'sigma'"):
        MMD2(kernel="gaussian")


def test_mmd_rejects_an_unknown_kernel():
    with pytest.raises(ValueError, match="^'kernel' must be either"):
        MMD2(kernel="laplace")


@pytest.mark.parametrize("B", [4, 16])
def test_l2_is_the_mean_norm_of_the_rows(B):
    assert float(L2(jnp.zeros((B, 3)), jnp.ones((B, 3)))) == pytest.approx(3**0.5)


def test_preprocess_adds_a_last_axis_to_a_vector():
    assert preprocess({"a": jnp.arange(4.0)})["a"].shape == (4, 1)


def test_preprocess_keeps_a_matrix():
    assert preprocess({"a": jnp.ones((4, 3))})["a"].shape == (4, 3)


def test_preprocess_rejects_three_axes():
    with pytest.raises(AssertionError, match="2 dimensions"):
        preprocess({"a": jnp.ones((2, 3, 4))})


def test_indiv_loss_gives_one_loss_per_target_in_target_order():
    targets = [identity("a", loss=L2), identity("b", loss=L2)]
    expert = {"a": jnp.zeros((1, 3)), "b": jnp.zeros((1, 2))}
    training = {"b": 2.0 * jnp.ones((4, 2)), "a": jnp.ones((4, 3))}

    losses = indiv_loss(expert, training, targets)

    assert [float(v) for v in losses] == pytest.approx([3**0.5, 8**0.5])


def test_total_loss_is_the_weighted_sum_of_the_losses():
    targets = [identity("a", loss=L2, weight=0.5), identity("b", loss=L2)]
    expert = {"a": jnp.zeros((1, 3)), "b": jnp.zeros((1, 2))}
    training = {"a": jnp.ones((4, 3)), "b": 2.0 * jnp.ones((4, 2))}

    loss, *_ = total_loss(training, expert, targets)

    assert float(jnp.squeeze(loss)) == pytest.approx(0.5 * 3**0.5 + 8**0.5)


@pytest.mark.parametrize("name", LOSSES)
def test_loss_gives_the_same_value_under_jit(name):
    loss = LOSSES[name]
    assert float(jax.jit(loss)(X, Y)) == pytest.approx(float(loss(X, Y)), abs=1e-6)


@pytest.mark.parametrize("name", LOSSES)
def test_loss_has_a_finite_gradient_that_is_not_zero(name):
    grad = jax.grad(LOSSES[name], argnums=1)(X, Y)
    assert jnp.all(jnp.isfinite(grad))
    assert jnp.any(grad != 0.0)


# two batches that scatter around the answers of the expert
ANSWERS = jnp.array([[0.0, 1.0, 2.0]])
SCATTERED = ANSWERS + jnp.array([[-0.3], [0.3]])


@pytest.mark.parametrize("loss", [MMD2(kernel="energy"), L2])
@pytest.mark.parametrize("query", [quantiles, correlation])
def test_summaries_are_averaged_over_the_batches_before_the_loss(query, loss):
    """the noise of one batch must not enter the loss"""
    targets = [query("a", loss=loss)]
    (value,) = indiv_loss({"a": ANSWERS}, {"a": SCATTERED}, targets)
    assert float(value) == pytest.approx(0.0, abs=1e-3)


@pytest.mark.parametrize(
    "target",
    [identity("a", loss=L2), custom("a", func=lambda a: a, loss=L2)],
    ids=["identity", "custom"],
)
def test_other_queries_keep_one_loss_per_batch(target):
    """their values can be draws, and the mean of draws is not a draw"""
    (value,) = indiv_loss({"a": ANSWERS}, {"a": SCATTERED}, [target])
    assert float(value) == pytest.approx(0.3 * 3**0.5, abs=1e-6)


def test_total_loss_returns_the_summaries_of_every_batch():
    *_, training = total_loss({"a": SCATTERED}, {"a": ANSWERS}, [quantiles("a")])
    assert training["a"].shape == (2, 3)
