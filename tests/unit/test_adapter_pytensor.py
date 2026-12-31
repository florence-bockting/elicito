import re
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from elicito.adapter._pytensor import RULES, _constant, translate

pt = pytest.importorskip("pytensor.tensor")

KEY = jax.random.key(1)
M = np.arange(6.0).reshape(2, 3)


def test_integer_constant_stays_integer():
    assert _constant(pt.constant(np.array([0, 2]))).dtype == np.int32
    assert _constant(pt.constant(np.array([0.5]))).dtype == np.float32


def test_elementwise_op_upcasts_an_integer_input():
    x = pt.vector("x")
    [out] = translate([x + np.arange(3)], [x])([jnp.ones(3)], KEY)
    assert out.dtype == jnp.float32
    np.testing.assert_allclose(out, [1.0, 2.0, 3.0])


BUILDS = [
    pytest.param(lambda m: m[1:, 0], id="Subtensor"),
    pytest.param(lambda m: m[::-1], id="Subtensor-step"),
    pytest.param(lambda m: pt.concatenate([m, m], axis=1), id="Join"),
    pytest.param(lambda m: m.shape, id="Shape"),
    pytest.param(lambda m: pt.fill(m, 2.0), id="Second"),
    pytest.param(lambda m: m - 1.0, id="Sub"),
    pytest.param(lambda m: -m, id="Neg"),
    pytest.param(lambda m: m / 2, id="TrueDiv"),
    pytest.param(lambda m: pt.reciprocal(m + 1), id="Reciprocal"),
    pytest.param(lambda m: m**2, id="Pow"),
    pytest.param(lambda m: pt.exp(m), id="Exp"),
    pytest.param(lambda m: pt.log(m + 1), id="Log"),
    pytest.param(lambda m: pt.log1p(m), id="Log1p"),
    pytest.param(lambda m: pt.sqrt(m), id="Sqrt"),
    pytest.param(lambda m: pt.abs(m - 2.5), id="Abs"),
    pytest.param(lambda m: pt.sign(m - 2.5), id="Sign"),
    pytest.param(lambda m: pt.erf(m / 4), id="Erf"),
    pytest.param(lambda m: pt.sigmoid(m - 2.5), id="Sigmoid"),
    pytest.param(lambda m: pt.minimum(m, 2.5), id="Minimum"),
    pytest.param(lambda m: pt.maximum(m, 2.5), id="Maximum"),
    pytest.param(lambda m: pt.clip(m, 1, 4), id="Clip"),
    pytest.param(lambda m: pt.switch(m > 2, m, -m), id="Switch"),
    pytest.param(lambda m: pt.eq(m, 2), id="EQ"),
    pytest.param(lambda m: pt.lt(m, 2), id="LT"),
    pytest.param(lambda m: pt.gt(m, 2), id="GT"),
    pytest.param(lambda m: pt.cast(m, "int64"), id="Cast"),
    pytest.param(lambda m: pt.sum(m, axis=1), id="Sum"),
    pytest.param(lambda m: pt.sum(m), id="Sum-all"),
    pytest.param(lambda m: pt.prod(m + 1, axis=0), id="Prod"),
    pytest.param(lambda m: pt.argsort(-m, axis=1), id="ArgSortOp"),
    pytest.param(lambda m: pt.reshape(m, (3, -1)), id="Reshape"),
    pytest.param(lambda m: pt.stack([m[0, 0], m[1, 2]]), id="MakeVector"),
    pytest.param(lambda m: pt.repeat(m[0], 2), id="Alloc-repeat"),
    pytest.param(lambda m: pt.tile(m, (1, 2)), id="Alloc-tile"),
    pytest.param(lambda m: m[np.array([1, 0, 1])], id="AdvancedSubtensor"),
    pytest.param(lambda m: m[:, np.array([2, 0])], id="AdvancedSubtensor-slice"),
    pytest.param(
        lambda m: m[np.array([0, 1]), np.array([2, 0])], id="AdvancedSubtensor-two"
    ),
    pytest.param(lambda m: m[np.array([[0, 1], [1, 0]])], id="AdvancedSubtensor-2d"),
    pytest.param(lambda m: m[:, np.array([-1])], id="AdvancedSubtensor-negative"),
    pytest.param(lambda m: pt.dot(m, m.T), id="Dot"),
    pytest.param(
        lambda m: pt.set_subtensor(m[np.array([1, 0]), np.array([2, 0])], -1.0),
        id="AdvancedIncSubtensor-set",
    ),
    pytest.param(
        lambda m: pt.inc_subtensor(m[np.array([1, 1])], m[0]),
        id="AdvancedIncSubtensor-inc",
    ),
    pytest.param(lambda m: -1 * (m > 2), id="Mul-bool"),
    pytest.param(lambda m: pt.sum(m > 2, axis=1), id="Sum-bool"),
]


def _assert_matches(value, expected):
    assert (np.asarray(value).dtype == bool) == (expected.dtype == bool)
    np.testing.assert_allclose(
        np.asarray(value, dtype=float), expected.astype(float), rtol=1e-6
    )


@pytest.mark.parametrize("build", BUILDS)
def test_rule_matches_pytensor(build):
    m = pt.matrix("m")
    out = build(m)
    [value] = translate([out], [m])([jnp.asarray(M, jnp.float32)], KEY)
    _assert_matches(value, out.eval({m: M}))


@pytest.mark.parametrize("build", BUILDS)
def test_rule_matches_pytensor_for_each_draw_under_vmap(build):
    m = pt.matrix("m")
    out = build(m)
    run = translate([out], [m])
    batch = np.stack([M, M[::-1] * 0.5, M + 1.0])

    values = jax.vmap(lambda x: run([x], KEY)[0])(jnp.asarray(batch, jnp.float32))

    for value, x in zip(values, batch):
        _assert_matches(value, out.eval({m: x}))


def test_shape_ops_stay_static_under_jit():
    m = pt.matrix("m")
    out = pt.reshape(m, (m.shape[0] * m.shape[1],))[: m.shape[1]]
    run = translate([out], [m])

    value = jax.jit(lambda x: run([x], KEY)[0])(jnp.asarray(M, jnp.float32))

    np.testing.assert_allclose(value, M.ravel()[:3])


def test_rv_takes_its_size():
    x = pt.random.normal(0.0, 1.0, size=(2, 3))
    [out] = translate([x], [])([], KEY)
    assert out.shape == (2, 3)


def test_the_same_key_gives_the_same_draws():
    run = translate([pt.random.normal(0.0, 1.0, size=(5,))], [])
    np.testing.assert_array_equal(run([], KEY)[0], run([], KEY)[0])
    assert not np.array_equal(run([], KEY)[0], run([], jax.random.key(2))[0])


def test_two_rvs_draw_with_their_own_keys():
    x = pt.random.normal(0.0, 1.0, size=(5,))
    y = pt.random.normal(0.0, 1.0, size=(5,))
    [a, b] = translate([x, y], [])([], KEY)
    assert not np.array_equal(a, b)


def test_an_rv_draws_again_in_each_draw_under_vmap():
    mu = pt.scalar("mu")
    run = translate([pt.random.normal(mu, 1.0)], [mu])
    keys = jax.random.split(KEY, 10_000)

    draws = jax.vmap(lambda k: run([jnp.float32(3.0)], k)[0])(keys)

    assert abs(float(draws.mean()) - 3.0) < 0.05
    assert abs(float(draws.std()) - 1.0) < 0.05


COV = np.array([[1.0, 0.6], [0.6, 2.0]])


def _seeded_eval(out):
    """Evaluate a PyTensor graph with seeded generators, so the reference repeats"""
    from pytensor.graph.traversal import ancestors
    from pytensor.tensor.random.type import RandomGeneratorType

    for var in ancestors([out]):
        if isinstance(var.type, RandomGeneratorType):
            var.set_value(np.random.default_rng(0))
    return out.eval()


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(
            lambda size: pt.random.dirichlet(np.array([1.0, 2.0, 3.0]), size=size),
            id="DirichletRV",
        ),
        pytest.param(
            lambda size: pt.random.multinomial(
                10, np.array([0.2, 0.3, 0.5]), size=size
            ),
            id="MultinomialRV",
        ),
        pytest.param(
            lambda size: pt.random.multivariate_normal(
                np.array([1.0, -1.0]), pt.linalg.inv(np.linalg.inv(COV)), size=size
            ),
            id="MvNormalRV-MatrixInverse",
        ),
    ],
)
def test_multivariate_rv_matches_pytensor(build):
    """mean and covariance of 20000 draws, with the event axis last"""
    out = build((20000,))
    [value] = translate([out], [])([], KEY)
    expected = _seeded_eval(out)
    assert value.shape == expected.shape
    value = np.asarray(value, dtype=float)
    np.testing.assert_allclose(value.mean(0), expected.mean(0), atol=0.06)
    np.testing.assert_allclose(np.cov(value.T), np.cov(expected.T), atol=0.1)


def test_a_random_index_picks_from_a_constant_under_vmap():
    """A constant indexed by an RV: NumPy cannot take the traced index"""
    k = pt.random.categorical(np.array([0.2, 0.3, 0.5]))
    run = translate([pt.constant(np.array([1.0, 2.0, 3.0]))[k]], [])
    keys = jax.random.split(KEY, 1_000)

    values = jax.jit(jax.vmap(lambda key: run([], key)[0]))(keys)

    assert set(np.unique(values)) == {1.0, 2.0, 3.0}


def test_constant_subgraph_needs_no_rule():
    """Cos has no rule, but its input is a constant"""
    x = pt.vector("x")
    [out] = translate([x + pt.cos(pt.constant(0.0))], [x])([jnp.ones(2)], KEY)
    np.testing.assert_allclose(out, [2.0, 2.0])


def test_docs_list_every_rule():
    """the page of supported functions names the op of each rule, and no other"""
    page = Path(__file__).parents[2] / "docs/reference/pymc-supported-functions.md"
    rows = [line for line in page.read_text().splitlines() if line.startswith("|")]
    listed = {op for row in rows for op in re.findall(r"`(\w+)`", row.split("|")[-2])}
    assert listed == set(RULES)


def test_docs_show_the_error_of_an_op_without_a_rule():
    page = Path(__file__).parents[2] / "docs/reference/pymc-supported-functions.md"
    [op] = re.findall(
        r"`The adapter does not support the op (\w+)\.`", page.read_text()
    )
    assert op not in RULES


def test_matrix_inverse_of_a_singular_matrix_is_nan():
    """a singular or NaN matrix gives NaN, and the other matrices their inverse"""
    m = pt.tensor3("m")
    batch = np.array(
        [
            [[2.0, 0.0], [0.0, 4.0]],
            [[1.0, 1.0], [1.0, 1.0]],
            [[np.nan, 0.0], [0.0, 1.0]],
        ]
    )
    [value] = translate([pt.linalg.inv(m)], [m])([jnp.asarray(batch, jnp.float32)], KEY)
    np.testing.assert_allclose(value[0], [[0.5, 0.0], [0.0, 0.25]])
    assert np.isnan(value[1:]).all()
