from functools import partial

import numpyro.distributions as dist
import pytest

import elicito as el
from elicito._checks import check_expert, check_model
from elicito.specs import _name_priors

NAMES = ["beta0", "sigma"]


class Model:
    def __call__(self, beta0, sigma, *, key):
        return dict(beta0=beta0)


class NeedsData:
    def __call__(self, beta0, sigma, X, *, key):
        return dict(beta0=beta0 + X)


class WithSeed:
    def __call__(self, beta0, sigma, seed):
        return dict(beta0=beta0)


class NoKey:
    def __call__(self, beta0, sigma):
        return dict(beta0=beta0)


def test_check_model_rejects_a_class():
    with pytest.raises(TypeError, match="instance of a class"):
        check_model(Model, NAMES)


def test_check_model_accepts_a_model_for_one_draw():
    check_model(Model(), NAMES)


def test_check_model_needs_a_key():
    with pytest.raises(ValueError, match="'key'"):
        check_model(NoKey(), NAMES)


def test_check_model_points_from_seed_to_key():
    with pytest.raises(ValueError, match="(?s)'seed'.*'key'"):
        check_model(WithSeed(), NAMES)


def test_check_model_accepts_a_parameter_named_seed():
    def model(beta0, seed, *, key):
        return dict(beta0=beta0)

    check_model(model, ["beta0", "seed"])


def test_check_model_rejects_a_parameter_named_key():
    def model(beta0, key):
        return dict(beta0=beta0)

    with pytest.raises(ValueError, match="parameter cannot be named 'key'"):
        check_model(model, ["beta0", "key"])


def test_check_model_rejects_a_positional_only_argument():
    def model(beta0, /, sigma, *, key):
        return dict(beta0=beta0)

    with pytest.raises(ValueError, match=r"(?s)\['beta0'\].*positional-only"):
        check_model(model, NAMES)


def test_check_model_rejects_an_argument_without_a_parameter():
    with pytest.raises(ValueError, match=r"\['sigma'\] match no parameter"):
        check_model(Model(), ["beta0"])


def test_check_model_rejects_a_parameter_without_an_argument():
    with pytest.raises(ValueError, match=r"\['tau'\] match no model argument"):
        check_model(Model(), [*NAMES, "tau"])


def test_check_model_asks_to_bind_data_with_partial():
    with pytest.raises(ValueError, match=r"(?s)\['X'\].*functools.partial"):
        check_model(NeedsData(), NAMES)


def test_check_model_accepts_data_bound_with_partial():
    check_model(partial(NeedsData(), X=1.0), NAMES)


def test_check_expert_rejects_a_ground_truth_of_the_wrong_size():
    parameters = _name_priors(
        {
            "beta0": el.prior(dist.Normal, loc="m", scale="s"),
            "sigma": el.prior(dist.HalfNormal, scale="t"),
        }
    )
    expert = el.expert.simulator({"beta0": dist.Normal(0.0, 1.0)})
    with pytest.raises(AssertionError, match="Dimensionality of ground truth"):
        check_expert(expert, [], parameters)
