"""
Unittests for the normalizing flow of a deep prior
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import elicito as el
from elicito.parameters.flow import ActNorm, AffineCoupling, Flow, Permutation
from elicito.parameters.methods import get_method
from elicito.parameters.priors import Priors
from elicito.specs import _name_priors

KEY = jax.random.key(0)
X = jax.random.normal(jax.random.key(1), (2, 5, 3))
METHOD = get_method("deep_prior")


def randomize(module, key=KEY):
    """Replace every float array by random numbers, so no layer is zero"""
    params, static = eqx.partition(module, eqx.is_inexact_array)
    leaves, treedef = jax.tree_util.tree_flatten(params)
    keys = jax.random.split(key, len(leaves))
    random = [0.5 * jax.random.normal(k, x.shape) for k, x in zip(keys, leaves)]
    return eqx.combine(jax.tree_util.tree_unflatten(treedef, random), static)


def deep_prior(seed=0, **trainer):
    parameters = _name_priors({"beta0": el.prior(), "sigma": el.prior(lower=0.0)})
    return Priors(
        ground_truth=False,
        init_matrix_slice=None,
        trainer={
            **dict(method="deep_prior", B=2, num_samples=500, seed=seed),
            **trainer,
        },
        parameters=parameters,
        network=el.flow(),
        expert=None,
        seed=seed,
    )


def test_act_norm_is_the_identity_at_the_start():
    np.testing.assert_array_equal(ActNorm(3)(X[0, 0]), X[0, 0])


def test_affine_coupling_is_the_identity_at_the_start():
    coupling = AffineCoupling(2, 1, width=8, depth=2, key=KEY)
    target, condition = jnp.array([0.3, -1.2]), jnp.array([0.7])
    np.testing.assert_array_equal(coupling(target, condition), target)


def test_soft_clamp_bounds_the_log_scale():
    coupling = randomize(AffineCoupling(1, 1, width=8, depth=1, key=KEY))
    # a huge condition gives a huge net output, which the clamp bounds
    log_scale = float(jnp.max(jnp.abs(coupling.log_scale(jnp.array([1e6])))))
    assert 1.5 < log_scale <= 1.9


def test_affine_coupling_scales_and_shifts_its_target():
    coupling = randomize(AffineCoupling(2, 1, width=8, depth=1, key=KEY))
    condition, target, zero = jnp.array([0.7]), jnp.array([0.3, -1.2]), jnp.zeros(2)

    slope = (coupling(target, condition) - coupling(zero, condition)) / target

    doubled = coupling(2.0 * target, condition) - coupling(zero, condition)
    np.testing.assert_allclose(doubled, 2.0 * slope * target, rtol=1e-5)
    assert jnp.all(slope > 0.0)


def test_permutation_holds_every_index_once():
    indices = Permutation(7, KEY).indices
    assert sorted(indices) == list(range(7))


def test_the_same_key_gives_the_same_permutation():
    assert Permutation(7, KEY).indices == Permutation(7, KEY).indices


def test_permutation_of_two_parameters_is_a_flip():
    assert Permutation(2, KEY).indices == (1, 0)


def test_flow_keeps_the_shape_and_starts_as_a_permutation():
    out = Flow(3, KEY)(X)
    assert out.shape == X.shape
    # the couplings and ActNorm start as the identity; only the permutations act
    np.testing.assert_allclose(np.sort(out, -1), np.sort(X, -1), atol=1e-6)


def test_the_same_key_gives_the_same_flow():
    first = randomize(Flow(3, KEY, num_layers=2, width=8))
    second = randomize(Flow(3, KEY, num_layers=2, width=8))
    np.testing.assert_array_equal(first(X), second(X))


def test_flow_works_for_one_parameter():
    flow = randomize(Flow(1, KEY, num_layers=2, width=8))
    out = flow(X[..., :1])
    assert out.shape == (2, 5, 1)
    assert jnp.all(jnp.isfinite(out))


def test_every_trainable_leaf_gets_a_finite_gradient():
    flow = randomize(Flow(3, KEY, num_layers=2, width=8))

    grads = eqx.filter_grad(lambda f: jnp.mean(f(X) ** 2))(flow)

    for grad in jax.tree_util.tree_leaves(grads):
        assert jnp.all(jnp.isfinite(grad))
        assert jnp.any(grad != 0.0)


def test_compiled_flow_gives_the_same_output():
    flow = randomize(Flow(3, KEY, num_layers=2, width=8))
    compiled = eqx.filter_jit(lambda f, x: f(x))(flow, X)
    # XLA fuses the ops, so the rounding differs a little
    np.testing.assert_allclose(compiled, flow(X), rtol=1e-5, atol=1e-5)


def test_deep_prior_samples_have_one_constrained_column_per_parameter():
    samples = deep_prior()()
    assert samples.shape == (2, 500, 2)
    assert samples.dtype == jnp.float32
    # sigma has lower=0
    assert jnp.all(samples[..., 1] > 0.0)


def test_an_unconstrained_parameter_is_standard_normal_at_the_start():
    samples = deep_prior(B=1, num_samples=20_000)()[0, :, 0]
    assert float(jnp.mean(samples)) == pytest.approx(0.0, abs=0.05)
    assert float(jnp.std(samples)) == pytest.approx(1.0, abs=0.05)


def test_the_same_seed_gives_the_same_deep_prior_samples():
    np.testing.assert_array_equal(deep_prior()(), deep_prior()())


def test_the_permutation_is_not_trainable():
    leaves = jax.tree_util.tree_leaves(METHOD.trainable_variables(deep_prior()))
    assert leaves
    assert all(jnp.issubdtype(leaf.dtype, jnp.floating) for leaf in leaves)


def test_history_records_the_means_and_sds_per_epoch():
    method = get_method("deep_prior")
    prior_model = deep_prior()
    history = method.new_history(prior_model, prior_model.parameters)
    samples = prior_model()

    method.record_epoch(history, samples, None, prior_model.parameters)

    np.testing.assert_allclose(history["means"][0], jnp.mean(samples, (0, 1)))
    np.testing.assert_allclose(history["stds"][0], jnp.mean(jnp.std(samples, 1), 0))


def test_finalize_stores_the_weight_shapes_and_the_weights():
    trainable = METHOD.trainable_variables(deep_prior())
    leaves = jax.tree_util.tree_leaves(trainable)
    output_res: dict = {}

    METHOD.finalize({}, output_res, [], trainable)

    assert output_res["num_NN_weights"] == [leaf.shape for leaf in leaves]
    weights = output_res["learned_weights"]
    assert len(weights) == len(leaves)
    assert all(isinstance(w, np.ndarray) for w in weights.values())


def test_check_needs_a_network():
    with pytest.raises(ValueError, match="needs a network"):
        METHOD.check(deep_prior().parameters, None, None)


def test_check_rejects_an_initializer():
    with pytest.raises(ValueError, match="initializer=None"):
        METHOD.check(deep_prior().parameters, el.flow(), el.initializer())


def test_check_rejects_a_single_parameter():
    """A coupling layer conditions one half on the other; one value has no other"""
    parameters = _name_priors({"beta0": el.prior()})
    with pytest.raises(ValueError, match="at least two parameters"):
        METHOD.check(parameters, el.flow(), None)
