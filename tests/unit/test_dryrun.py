import numpy as np
import numpyro.distributions as dist
import pytest

import elicito as el
from elicito import _settings
from elicito.specs import _name_priors


def model(mu, *, key):
    return dict(mu=mu, y_pred=dist.Normal(mu, 1.0).sample(key))


parameters = _name_priors(
    {"mu": el.prior(dist.Normal, loc="mu0", scale=el.hyper("sigma0", lower=0.0))}
)
targets = [
    el.identity("mu", loss=el.losses.MMD2(kernel="energy")),
    el.quantiles(
        "y_pred",
        probs=(0.05, 0.25, 0.50, 0.75, 0.95),
        loss=el.losses.MMD2(kernel="energy"),
    ),
]
trainer = _settings.trainer(
    network=None,
    seeds=(123,),
    epochs=1,
    B=128,
    num_samples=200,
    kappa=0.0,
    verbose=True,
)
initializer = el.initializer(
    method="sobol",
    iterations=32,
    distribution=el.initializers.uniform(radius=2.0, mean=0.0),
)


def test_dryrun():
    pytest.importorskip("scipy")
    res_dry = el.elicit._dry_run(
        model, parameters, targets, trainer, initializer, network=None
    )
    (elicited_statistics, prior_samples, *_) = res_dry

    np.testing.assert_equal(prior_samples.shape, (128, 200, 1))
    # the identity of a scalar parameter keeps one value per draw
    assert elicited_statistics["mu"].shape == (128, 200)
    assert elicited_statistics["y_pred"].shape == (128, 5)
