"""
Unittests for the softmax-Gumbel trick of a discrete likelihood
"""

import jax
import jax.numpy as jnp
import numpyro.distributions as dist
import pytest

from elicito.utils import gumbel_softmax_trick

KEY = jax.random.key(0)


def poisson(shape: tuple[int, ...] = (4,), rate: float = 2.0) -> dist.Poisson:
    return dist.Poisson(rate=jnp.full(shape, rate))


def test_gumbel_softmax_works_for_one_draw():
    assert gumbel_softmax_trick(poisson(), upper_thres=10, key=KEY).shape == (4,)


def test_gumbel_softmax_keeps_the_batch_axes():
    ypred = gumbel_softmax_trick(poisson((2, 3, 4)), upper_thres=10, key=KEY)
    assert ypred.shape == (2, 3, 4)


def test_gumbel_softmax_stays_between_zero_and_the_threshold():
    ypred = gumbel_softmax_trick(poisson((1000,)), upper_thres=10, key=KEY)
    # a NaN fails both comparisons
    assert jnp.all((ypred >= 0.0) & (ypred <= 10.0))


def test_gumbel_softmax_returns_float32():
    assert gumbel_softmax_trick(poisson(), upper_thres=10, key=KEY).dtype == jnp.float32


def test_the_same_key_gives_the_same_output():
    first = gumbel_softmax_trick(poisson(), upper_thres=10, key=KEY)
    second = gumbel_softmax_trick(poisson(), upper_thres=10, key=KEY)
    assert jnp.array_equal(first, second)


def test_another_key_gives_another_output():
    first = gumbel_softmax_trick(poisson(), upper_thres=10, key=KEY)
    second = gumbel_softmax_trick(poisson(), upper_thres=10, key=jax.random.key(1))
    assert not jnp.array_equal(first, second)


def test_a_larger_rate_gives_a_larger_mean():
    def mean(rate):
        ypred = gumbel_softmax_trick(poisson((100,), rate), upper_thres=10, key=KEY)
        return jnp.mean(ypred)

    assert jax.grad(mean)(2.0) > 0.0


def test_at_a_low_temperature_the_mean_is_the_poisson_mean():
    ypred = gumbel_softmax_trick(poisson((20_000,)), upper_thres=10, key=KEY, temp=0.1)
    assert float(jnp.mean(ypred)) == pytest.approx(2.0, abs=0.05)
