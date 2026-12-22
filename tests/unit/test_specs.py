"""
Unittests for specs.py module
"""

import inspect

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest

import elicito as el
from elicito.specs import Dtype, VariableType, _name_priors, hyper, prior
from elicito.types import Parameter

INF = float("inf")


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize(
    "vtype, dim_exp",
    [
        (VariableType.real, 0),
        (VariableType.array, 1),
        (VariableType.cov, 2),
        (VariableType.cov2tril, 2),
    ],
)
@pytest.mark.parametrize("x", [0.1, 10.0, 100.0, 0.4])
def test_Dtype(x, vtype, dim, dim_exp):
    x_obs = Dtype(vtype, dim)(x)
    assert isinstance(x_obs, jax.Array)
    assert x_obs.dtype == jnp.float32
    assert x_obs.ndim == dim_exp


@pytest.mark.parametrize(
    ("kwargs", "msg"),
    [
        (dict(lower="some_string"), "Lower must be either '-inf' or a float."),
        (dict(upper="some_string"), "Upper must be either 'inf' or a float."),
        (dict(lower=5, upper=1), "The value for 'lower' must be smaller"),
        (dict(vtype="some_type"), "vtype must be either 'real', 'array'"),
        (dict(vtype="array", dim=1), "For vtype='array', the 'dim' argument"),
    ],
)
def test_hyper_rejects_invalid_arguments(kwargs, msg):
    with pytest.raises(ValueError, match=msg):
        hyper("b0", **kwargs)


@pytest.mark.parametrize(
    ("lower", "upper"), [(0.0, INF), (-INF, 5.0), (1.0, 5.0), (-INF, INF)]
)
def test_hyper_transform_maps_into_the_bounds_and_back(lower, upper):
    x = hyper("b0", lower, upper)
    raw = jnp.array([-5.0, 0.0, 5.0])

    value = x["constraint"](raw)

    assert jnp.all((value > lower) & (value < upper))
    np.testing.assert_allclose(x["unconstrain"](value), raw, atol=1e-4)


@pytest.mark.parametrize(
    ("family", "arg", "name"),
    [
        (dist.Normal, "loc", "identity"),
        (dist.Normal, "scale", "softplusL"),
        (dist.HalfNormal, "scale", "softplusL"),
        (dist.Gamma, "concentration", "softplusL"),
        (dist.Gamma, "rate", "softplusL"),
        (dist.Beta, "concentration1", "softplusL"),
        (dist.Exponential, "rate", "softplusL"),
        (dist.Weibull, "scale", "softplusL"),
        (dist.BernoulliProbs, "probs", "invlogit"),
    ],
)
def test_prior_takes_the_transform_from_the_family(family, arg, name):
    hyp = prior(family, **{arg: "h"})["hyperparams"][arg]
    support = family.arg_constraints[arg]

    value = hyp["constraint"](jnp.array([-10.0, 0.0, 10.0]))

    assert hyp["constraint_name"] == name
    assert jnp.all(support.check(value))


def test_prior_needs_bounds_for_a_dependent_constraint():
    with pytest.raises(ValueError, match="'low'"):
        prior(dist.Uniform, low="a", high="b")


def test_prior_needs_bounds_for_a_family_without_constraints():
    with pytest.raises(ValueError, match="TruncatedNormal"):
        prior(dist.TruncatedNormal, loc="m", scale="s", low=0.0)


def test_prior_accepts_explicit_bounds_for_a_family_without_constraints():
    p = prior(
        dist.TruncatedNormal,
        loc=hyper("m", lower=-INF),
        scale=hyper("s", lower=0.0),
        low=0.0,
    )
    assert p["hyperparams"]["scale"]["constraint_name"] == "softplusL"


def test_bounds_of_hyper_win_over_the_family():
    hyp = prior(dist.Normal, scale=hyper("s", lower=1.0))["hyperparams"]["scale"]
    assert jnp.all(hyp["constraint"](jnp.array([-10.0, 0.0])) > 1.0)


def test_prior_rejects_an_argument_that_the_family_lacks():
    with pytest.raises(ValueError, match="'mean'"):
        prior(dist.Normal, mean="m")


def test_prior_without_a_family_constrains_the_parameter():
    p = prior(lower=0.0)
    assert p["constraint_name"] == "softplusL"
    assert jnp.all(p["constraint"](jnp.array([-10.0, 0.0])) > 0.0)


def test_name_priors_keeps_the_order_and_sets_the_names():
    priors = {
        "sigma": prior(dist.HalfNormal, scale="s"),
        "beta0": prior(dist.Normal, loc="m", scale="t"),
    }
    assert [p["name"] for p in _name_priors(priors)] == ["sigma", "beta0"]


def test_initializer_defaults():
    """no argument gives a Nelder-Mead search on the default uniform box"""
    init = el.initializer()
    assert init["method"] == "warmstart"
    assert init["iterations"] == 100
    assert init["distribution"] == el.initializers.uniform()


def test_initializer():
    msg = "If method is None, 'distribution' must also be None."
    with pytest.raises(ValueError, match=msg):
        el.initializer(
            method=None, distribution=el.initializers.uniform(radius=1, mean=0)
        )

    msg = "If method is None, 'iterations' must also be None."
    with pytest.raises(ValueError, match=msg):
        el.initializer(method=None, iterations=12)

    msg = (  # type: ignore
        "Either 'method' or 'hyperparams' has"
        "to be specified. Use method for sampling from an"
        "initialization distribution and 'hyperparams' for"
        "specifying exact initial values per hyperparameter."
    )
    with pytest.raises(ValueError, match=msg):
        el.initializer(method=None, hyperparams=None)

    # the list of valid names comes from the initialization registry
    msg = (
        "Currently implemented initialization methods are "
        "'cmaes', 'lhs', 'random', 'sobol', 'warmstart', but got "
        "method='something' as input."
    )
    with pytest.raises(ValueError, match=msg):
        el.initializer(
            method="something",
            distribution=el.initializers.uniform(radius=1, mean=0),
            iterations=32,
        )


def test_custom_function_reads_the_signature():
    def func(y):
        return y + 1.0

    def renamed(**kw):
        return func(kw["y__e0"])

    renamed.__signature__ = inspect.Signature(
        [inspect.Parameter("y__e0", inspect.Parameter.KEYWORD_ONLY)]
    )
    out = el.targets.use_custom_functions({"y__e0": 1.0, "z": 5.0}, renamed)
    assert out == 2.0


def test_correlation_reads_its_output_if_the_model_gives_it():
    target = el.correlation("cor")
    prior_samples = jnp.zeros((1, 4, 2))
    own = jnp.ones((1, 4, 2))

    out = el.targets.computation_target_quantities({}, prior_samples, [target])
    assert out["cor"] is prior_samples
    out = el.targets.computation_target_quantities(
        {"cor": own}, prior_samples, [target]
    )
    assert out["cor"] is own


def test_flow_has_the_defaults_of_the_tutorials():
    assert el.flow() == dict(num_layers=3, width=128, depth=2, act_norm=True)


@pytest.mark.parametrize("option", ["num_layers", "width", "depth"])
def test_flow_rejects_an_option_below_one(option):
    with pytest.raises(ValueError, match=f"'{option}'"):
        el.flow(**{option: 0})


def test_the_fixed_attribute_is_the_fixed_entry():
    param = Parameter("beta0", None, None, "identity", lambda x: x)
    param.fixed["scale"] = 2.0

    assert param["fixed"] == {"scale": 2.0}


def test_a_hyperparameter_on_the_simplex_raises():
    with pytest.raises(ValueError, match="(?s)simplex.*logits"):
        _name_priors(
            {
                "k": el.prior(
                    dist.CategoricalProbs, probs=el.hyper("p", vtype="array", dim=3)
                )
            }
        )


def test_a_vector_of_positive_values_takes_the_softplus():
    [param] = _name_priors(
        {
            "w": el.prior(
                dist.Dirichlet, concentration=el.hyper("a", vtype="array", dim=3)
            )
        }
    )

    assert param["hyperparams"]["concentration"]["constraint_name"] == "softplusL"
