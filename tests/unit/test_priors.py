"""
Unittests for the trainable parametric prior
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest
from jax.flatten_util import ravel_pytree

import elicito as el
from elicito.parameters._base import hyperparameter_values
from elicito.parameters.methods import get_method
from elicito.parameters.priors import Priors, sample_from_priors
from elicito.specs import _name_priors, hyper, prior

TRAINER = dict(method="parametric_prior", B=2, num_samples=1000, seed=0)
PARAMETERS = _name_priors(
    {
        "beta0": prior(dist.Normal, loc="mu0", scale="sigma0"),
        "sigma": prior(dist.HalfNormal, scale="sigma1"),
    }
)
INIT = {"mu0": jnp.array(1.0), "sigma0": jnp.array(0.5), "sigma1": jnp.array(-1.0)}
METHOD = get_method("parametric_prior")


def make_prior(parameters=PARAMETERS, init=INIT, **trainer):
    return Priors(
        ground_truth=False,
        init_matrix_slice=init,
        trainer={**TRAINER, **trainer},
        parameters=parameters,
        network=None,
        expert=None,
        seed=0,
    )


def test_trainable_values_have_one_entry_per_hyperparameter():
    assert METHOD.trainable_variables(make_prior()).keys() == set(INIT)


def test_a_shared_hyperparameter_is_one_entry():
    shared = hyper("s", shared=True)
    parameters = _name_priors(
        {
            "a": prior(dist.Normal, loc="m0", scale=shared),
            "b": prior(dist.Normal, loc="m1", scale=shared),
        }
    )
    init = {"m0": jnp.array(0.0), "m1": jnp.array(1.0), "s": jnp.array(0.0)}

    trainable = METHOD.trainable_variables(make_prior(parameters, init))

    assert trainable.keys() == {"m0", "m1", "s"}


def test_a_fixed_number_is_not_trainable_and_is_used():
    parameters = _name_priors({"a": prior(dist.Normal, loc=5.0, scale="s")})
    prior_model = make_prior(parameters, {"s": jnp.array(0.0)}, B=1, num_samples=4000)

    assert METHOD.trainable_variables(prior_model).keys() == {"s"}
    assert float(jnp.mean(prior_model())) == pytest.approx(5.0, abs=0.1)


def test_raw_values_equal_the_initial_values():
    trainable = METHOD.trainable_variables(make_prior())
    for name, value in INIT.items():
        np.testing.assert_allclose(trainable[name], value)


def test_samples_have_one_column_per_parameter_in_order():
    samples = make_prior()()
    assert samples.shape == (2, 1000, 2)
    assert samples.dtype == jnp.float32
    # the second parameter is half-normal
    assert jnp.all(samples[..., 1] >= 0.0)


def test_a_multivariate_parameter_gives_one_column_per_dimension():
    parameters = _name_priors(
        {
            "betas": prior(
                dist.MultivariateNormal,
                loc=hyper("mus", vtype="array", dim=3),
                scale_tril=hyper("tril", vtype="cov2tril", dim=3),
            ),
            "sigma": prior(dist.HalfNormal, scale="s"),
        }
    )
    init = {"mus": jnp.zeros(3), "tril": jnp.eye(3), "s": jnp.array(0.0)}

    assert make_prior(parameters, init)().shape == (2, 1000, 4)


def test_the_same_seed_gives_the_same_samples():
    np.testing.assert_array_equal(make_prior()(), make_prior()())


def test_another_seed_gives_other_samples():
    assert not jnp.array_equal(make_prior(seed=0)(), make_prior(seed=1)())


def test_two_parameters_with_the_same_prior_get_different_draws():
    loc, scale = hyper("m", shared=True), hyper("s", shared=True)
    parameters = _name_priors(
        {
            "a": prior(dist.Normal, loc=loc, scale=scale),
            "b": prior(dist.Normal, loc=loc, scale=scale),
        }
    )
    samples = make_prior(parameters, {"m": jnp.array(0.0), "s": jnp.array(0.0)})()

    assert not jnp.array_equal(samples[..., 0], samples[..., 1])


def test_samples_have_the_constrained_mean_and_sd():
    samples = make_prior(B=1, num_samples=20_000)()[0, :, 0]
    # loc mu0 = 1, scale softplus(0.5)
    assert float(jnp.mean(samples)) == pytest.approx(1.0, abs=0.05)
    assert float(jnp.std(samples)) == pytest.approx(0.974, abs=0.03)


def test_every_hyperparameter_gets_a_gradient():
    prior_model = make_prior()

    def second_moment(raw):
        model = eqx.tree_at(lambda p: p.init_priors, prior_model, raw)
        return jnp.mean(model() ** 2)

    grads = jax.grad(second_moment)(METHOD.trainable_variables(prior_model))

    for name, grad in grads.items():
        assert jnp.isfinite(grad), name
        assert grad != 0.0, name


def test_compiled_sampling_gives_the_same_samples():
    prior_model = make_prior()
    compiled = eqx.filter_jit(lambda p: p())(prior_model)
    # XLA fuses the ops, so the rounding differs a little
    np.testing.assert_allclose(compiled, prior_model(), rtol=1e-5, atol=1e-6)


def test_trainable_values_survive_a_flat_vector():
    trainable = METHOD.trainable_variables(make_prior())

    flat, unravel = ravel_pytree(trainable)

    assert flat.shape == (3,)
    for name, value in unravel(flat).items():
        np.testing.assert_array_equal(value, trainable[name])


def test_hyperparameter_values_are_constrained_and_named():
    values = hyperparameter_values(INIT, PARAMETERS)
    expected = {"mu0": 1.0, "sigma0": 0.974077, "sigma1": 0.313262}
    assert {k: float(v) for k, v in values.items()} == pytest.approx(expected)


def test_history_records_the_constrained_values_per_epoch():
    method = get_method("parametric_prior")
    history = method.new_history(make_prior(), PARAMETERS)

    method.record_epoch(history, None, {**INIT, "sigma0": jnp.array(0.0)}, PARAMETERS)

    assert history["sigma0"] == pytest.approx([0.974077, np.log(2.0)])


def test_finalize_stores_the_learned_weights_as_numpy_arrays():
    output_res: dict = {}
    res_ep = {"hyperparameter": METHOD.new_history(make_prior(), PARAMETERS)}

    METHOD.finalize(res_ep, output_res, [], INIT)

    weights = output_res["learned_weights"]
    assert len(weights) == 3
    assert all(isinstance(w, np.ndarray) for w in weights.values())


def test_ground_truth_samples_follow_the_parameter_order():
    expert = {
        "ground_truth": {"sigma": dist.HalfNormal(1.0), "beta0": dist.Normal(5.0, 0.1)},
        "num_samples": 1000,
    }

    samples = sample_from_priors(
        initialized_priors=None,
        ground_truth=True,
        num_samples=1000,
        B=2,
        seed=0,
        method="parametric_prior",
        parameters=PARAMETERS,
        network=None,
        expert=expert,
    )

    assert samples.shape == (1, 1000, 2)
    assert float(jnp.mean(samples[..., 0])) == pytest.approx(5.0, abs=0.05)


def test_check_rejects_a_repeated_name_that_is_not_shared():
    parameters = _name_priors(
        {
            "a": prior(dist.Normal, loc="m", scale="s0"),
            "b": prior(dist.Normal, loc="m", scale="s1"),
        }
    )
    with pytest.raises(ValueError, match=r"(?s)\['m'\].*shared=True"):
        METHOD.check(parameters, None, el.initializer())


def test_check_rejects_an_unknown_initial_value():
    initializer = el.initializer(
        method=None, distribution=None, iterations=None, hyperparams={"typo": 1.0}
    )
    with pytest.raises(ValueError, match="'typo'"):
        METHOD.check(PARAMETERS, None, initializer)


def test_check_needs_an_initializer_for_a_gradient_optimizer():
    with pytest.raises(ValueError, match="needs an initializer"):
        METHOD.check(PARAMETERS, None, None)
