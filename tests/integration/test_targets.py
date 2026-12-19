"""
Unittests for the target quantities and the elicited statistics
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import elicito as el
from elicito.targets import (
    computation_elicited_statistics,
    computation_target_quantities,
)

PROBS = (0.05, 0.25, 0.5, 0.75, 0.95)
# two batches of 11 draws; the second batch is twice as wide
DRAWS = jnp.stack([jnp.arange(11.0), 2.0 * jnp.arange(11.0)])
# one batch of 5 draws of 3 parameters, correlations 0.8, 0 and -1/sqrt(3)
CORRELATED = jnp.array(
    [
        [
            [1.0, 2.0, 0.0],
            [2.0, 1.0, 1.0],
            [3.0, 4.0, 0.0],
            [4.0, 3.0, 1.0],
            [5.0, 5.0, 0.0],
        ]
    ]
)
SIMULATIONS = {
    "ypred": jnp.arange(24.0).reshape(2, 4, 3),
    "epred": jnp.ones((2, 4, 3)),
}
STATISTICS = {
    "quantiles": (el.quantiles("tar", probs=PROBS), DRAWS),
    "correlation": (el.correlation("tar"), CORRELATED),
}


def median_unbiased(x: jax.Array) -> np.ndarray:
    """Quantiles from numpy (Hyndman-Fan type 8) over the last axis"""
    q = np.quantile(np.asarray(x), PROBS, axis=-1, method="median_unbiased")
    return np.moveaxis(q, 0, -1)


def elicit(target, quantity):
    """Elicited statistic of one target"""
    return computation_elicited_statistics({"tar": quantity}, [target])["tar"]


def test_elicited_statistics_have_one_entry_per_target():
    targets = [el.quantiles("a", probs=PROBS), el.identity("b")]
    res = computation_elicited_statistics({"a": DRAWS, "b": DRAWS}, targets)
    assert res.keys() == {"a", "b"}


def test_quantiles_are_median_unbiased():
    res = elicit(el.quantiles("tar", probs=PROBS), DRAWS)
    np.testing.assert_allclose(res, median_unbiased(DRAWS), rtol=1e-6)


def test_quantiles_have_one_row_per_batch():
    assert elicit(el.quantiles("tar", probs=PROBS), DRAWS).shape == (2, 5)


def test_quantiles_pool_the_last_two_axes():
    draws = jnp.arange(24.0).reshape(2, 4, 3)
    res = elicit(el.quantiles("tar", probs=PROBS), draws)
    np.testing.assert_allclose(res, median_unbiased(draws.reshape(2, 12)), rtol=1e-6)


@pytest.mark.parametrize("shape", [(11,), (2, 3, 4, 5)])
def test_quantiles_reject_one_or_four_axes(shape):
    with pytest.raises(ValueError, match="tar"):
        elicit(el.quantiles("tar", probs=PROBS), jnp.ones(shape))


def test_correlation_lists_the_pairs_in_order_and_keeps_a_zero():
    res = elicit(el.correlation("tar"), CORRELATED)
    np.testing.assert_allclose(res, [[0.8, 0.0, -(3**-0.5)]], atol=1e-6)


def test_identity_returns_the_target_quantity():
    np.testing.assert_array_equal(elicit(el.identity("tar"), DRAWS), DRAWS)


def test_custom_query_gets_the_target_quantities_by_name():
    def spread(low, high):
        return high - low

    target = el.custom("spread", func=spread, loss=el.losses.L2)
    res = computation_elicited_statistics({"low": DRAWS, "high": 3 * DRAWS}, [target])
    np.testing.assert_allclose(res["spread"], 2.0 * DRAWS)


def test_target_quantity_is_the_model_output_of_its_name():
    res = computation_target_quantities(SIMULATIONS, None, [el.identity("ypred")])
    np.testing.assert_array_equal(res["ypred"], SIMULATIONS["ypred"])


def test_callable_output_gets_the_model_outputs_by_name():
    def residual(ypred, epred):
        return ypred - epred

    target = el.quantiles("res", output=residual)
    res = computation_target_quantities(SIMULATIONS, None, [target])
    np.testing.assert_array_equal(res["res"], SIMULATIONS["ypred"] - 1.0)


def test_callable_output_runs_per_draw():
    def spread(ypred):
        # written for one draw: ypred has the shape (3,)
        return jnp.max(ypred) - jnp.min(ypred)

    target = el.quantiles("spread", output=spread)
    res = computation_target_quantities(SIMULATIONS, None, [target])
    np.testing.assert_allclose(res["spread"], jnp.full((2, 4), 2.0))


def test_callable_output_with_per_draw_false_gets_all_draws():
    def number_of_axes(ypred):
        return jnp.asarray(ypred.ndim, dtype=jnp.float32)

    target = el.quantiles("axes", output=number_of_axes, per_draw=False)
    res = computation_target_quantities(SIMULATIONS, None, [target])
    assert float(res["axes"]) == 3.0


def test_select_keeps_one_part_of_the_output():
    target = el.quantiles("y1", output="ypred")
    # Elicit turns select=1 into this index
    target["select"] = (Ellipsis, 1)
    res = computation_target_quantities(SIMULATIONS, None, [target])
    np.testing.assert_array_equal(res["y1"], SIMULATIONS["ypred"][..., 1])


def test_correlation_uses_the_prior_samples():
    res = computation_target_quantities(None, CORRELATED, [el.correlation("tar")])
    np.testing.assert_array_equal(res["tar"], CORRELATED)


def test_correlation_prefers_a_model_output_of_its_name():
    # a panel gives each expert its own prior samples as an output
    simulations = {"tar": 2.0 * CORRELATED}
    target = el.correlation("tar")
    res = computation_target_quantities(simulations, CORRELATED, [target])
    np.testing.assert_array_equal(res["tar"], 2.0 * CORRELATED)


@pytest.mark.parametrize("name", STATISTICS)
def test_statistic_gives_the_same_value_under_jit(name):
    target, quantity = STATISTICS[name]
    expected = elicit(target, quantity)
    res = jax.jit(lambda x: elicit(target, x))(quantity)
    np.testing.assert_allclose(res, expected, rtol=1e-6)


@pytest.mark.parametrize("name", STATISTICS)
def test_statistic_has_a_finite_gradient_that_is_not_zero(name):
    target, quantity = STATISTICS[name]
    grad = jax.grad(lambda x: jnp.sum(elicit(target, x) ** 2))(quantity)
    assert jnp.all(jnp.isfinite(grad))
    assert jnp.any(grad != 0.0)
