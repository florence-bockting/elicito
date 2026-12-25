"""
Tests of the expansion of one expert into a panel of experts
"""

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest

import elicito as el
from elicito import _panel
from elicito.specs import _name_priors

PARAMETERS = _name_priors(
    {
        "beta0": el.prior(dist.Normal, loc="mu0", scale="sigma0"),
        "sigma": el.prior(dist.HalfNormal, scale="s"),
    }
)
KEY = jax.random.key(0)


def test_parameters_are_copied_in_the_order_of_the_experts():
    panel = _panel.parameters(PARAMETERS, n_experts=2, over=("mu0",))

    assert [p["name"] for p in panel] == [
        "beta0__e0",
        "sigma__e0",
        "beta0__e1",
        "sigma__e1",
    ]


def test_only_the_over_names_get_an_offset():
    panel = _panel.parameters(PARAMETERS, n_experts=2, over=("mu0",))
    hyper = panel[2]["hyperparams"]

    assert hyper["loc__offset"]["name"] == "mu0__e1"
    assert not hyper["loc__offset"]["shared"]
    assert {key: h["name"] for key, h in hyper.items() if h["shared"]} == {
        "loc": "mu0",
        "scale": "sigma0",
    }
    assert set(panel[3]["hyperparams"]) == {"scale"}


def test_the_offset_shifts_a_location():
    (par,) = _panel.parameters(PARAMETERS[:1], n_experts=1, over=("mu0",))
    prior = par["family"](loc=2.0, loc__offset=0.5, scale=1.0)

    assert float(prior.loc) == pytest.approx(2.5)


def test_the_offset_of_a_scale_keeps_the_bound():
    (par,) = _panel.parameters(PARAMETERS[:1], n_experts=1, over=("sigma0",))
    prior = par["family"](loc=0.0, scale=1.0, scale__offset=-50.0)

    assert float(prior.scale) > 0.0
    assert float(prior.scale) < 1.0


def test_targets_are_copied_for_each_expert():
    targets = [el.quantiles("y", probs=(0.5,)), el.correlation("cor")]
    panel = _panel.targets(targets, n_experts=2)

    assert [t["name"] for t in panel] == ["y__e0", "cor__e0", "y__e1", "cor__e1"]
    assert [t["output"] for t in panel] == ["y__e0", "cor__e0", "y__e1", "cor__e1"]


def test_a_custom_target_reads_the_quantities_of_its_expert():
    def stat(y):
        return jnp.mean(y)

    target = el.custom("y", stat, loss=el.losses.L2)
    panel = _panel.targets([target], n_experts=2)
    quantities = {"y__e0": jnp.array([1.0]), "y__e1": jnp.array([3.0])}

    out = el.targets.use_custom_functions(quantities, panel[1]["query"]["value"])
    assert float(out) == 3.0


def _model(beta0, sigma, *, key):
    return dict(y=beta0 + 10.0 * sigma)


def test_the_model_runs_for_each_expert_on_its_own_parameters():
    model = _panel.Model(_model, n_experts=2, pooled=False, correlations=["cor"])

    out = model(beta0__e0=1.0, sigma__e0=2.0, beta0__e1=3.0, sigma__e1=4.0, key=KEY)

    assert float(out["y__e0"]) == 21.0
    assert float(out["y__e1"]) == 43.0
    np.testing.assert_array_equal(out["cor__e1"], [3.0, 4.0])


def test_the_correlation_output_holds_every_value_of_a_vector_parameter():
    def model(beta, sigma, *, key):
        return dict(y=sigma)

    panel = _panel.Model(model, n_experts=2, pooled=False, correlations=["cor"])
    beta = jnp.array([1.0, 2.0])

    out = panel(beta__e0=beta, sigma__e0=3.0, beta__e1=beta, sigma__e1=4.0, key=KEY)

    np.testing.assert_array_equal(out["cor__e1"], [1.0, 2.0, 4.0])


def test_a_pooled_model_runs_once_for_all_experts():
    calls = []

    def model(beta0, sigma, *, key):
        calls.append(1)
        return _model(beta0, sigma, key=key)

    panel = _panel.Model(model, n_experts=3, pooled=True, correlations=[])
    out = panel(beta0=1.0, sigma=2.0, key=KEY)

    assert len(calls) == 1
    assert sorted(out) == ["y__e0", "y__e1", "y__e2"]
    assert float(out["y__e2"]) == 21.0


def test_the_model_gives_each_expert_its_own_key():
    def model(beta0, *, key):
        return dict(y=jax.random.normal(key))

    panel = _panel.Model(model, n_experts=2, pooled=False, correlations=[])
    out = panel(beta0__e0=0.0, beta0__e1=0.0, key=KEY)

    assert float(out["y__e0"]) != float(out["y__e1"])


def test_the_model_of_an_expert_runs_under_vmap():
    panel = _panel.Model(_model, n_experts=2, pooled=False, correlations=[])
    draws = jnp.arange(3.0)

    out = jax.vmap(
        lambda b, key: panel(
            beta0__e0=b, sigma__e0=1.0, beta0__e1=b, sigma__e1=2.0, key=key
        )
    )(draws, jax.random.split(KEY, 3))

    np.testing.assert_array_equal(out["y__e1"], draws + 20.0)


def test_answers_are_flattened():
    out = _panel.answers([{"y": [1.0]}, {"y": [2.0]}])
    assert out == {"y__e0": [1.0], "y__e1": [2.0]}


def test_a_label_names_the_expert():
    experts = ["Ada", "Ben"]

    assert _panel.label("y_X0__e1", experts) == "y_X0, Ben"
    assert _panel.label("total loss", experts) == "total loss"
    assert _panel.label("mean(mu0__e1)", experts) == "mean(mu0, Ben)"
    # only the last suffix belongs to the panel
    assert _panel.label("y__e0-x__e1", experts) == "y__e0-x, Ben"
    # not a suffix of this panel
    assert _panel.label("y__e2", experts) == "y__e2"
