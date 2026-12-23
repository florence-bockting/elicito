# Specify the generative model

This guide shows how to write the generative model that you give to
[`Elicit`][elicito.elicit.Elicit].
The model takes one draw of the parameters and returns the quantities that the expert judges.

If your model is a PyMC model, give it to `el.Elicit` directly.
[Use a PyMC model][use-a-pymc-model] shows how.

## Write the model for one draw

The model is a function, or an instance of a class with a `__call__` method.
It must follow these rules:

- It takes each parameter by name.
  A univariate parameter is a scalar.
  A multivariate parameter is a vector.
- It takes the keyword argument `key`, a JAX random key of this draw.
- It returns a dictionary.
  Each key is the name of a model output.
  Each value is a scalar or an array of one draw.
- A target reads a model output by its name, or by `output=`.
  For an output with a last axis of `k` values, `select=` picks one of them.

`elicito` runs the model for every draw with `jax.vmap`.
Write it with `jax.numpy` and NumPyro, not with NumPy.

```python
import jax.numpy as jnp
import numpyro.distributions as dist


class Model:
    """Linear regression with three design points"""

    def __call__(self, beta0, beta1, design_matrix, *, key):
        # shape (3,)
        epred = design_matrix @ jnp.stack([beta0, beta1])
        ypred = dist.Normal(epred, 1.0).sample(key)
        return dict(ypred=ypred, epred=epred)
```

## Bind the other arguments

`elicito` passes the parameters and `key` only.
Bind every other argument with `functools.partial`.
Give the class instance, not the class.

```python
from functools import partial

X = jnp.array([[1.0, -1.0], [1.0, 0.0], [1.0, 1.0]])
model = partial(Model(), design_matrix=X)
```

## Draw more than one random value

Split the key for each `sample()` call.
The outputs then depend on the `seeds` of `Elicit` only.

```python
import jax


class TwoStageModel:
    def __call__(self, beta0, beta1, design_matrix, *, key):
        key_mu, key_y = jax.random.split(key)
        mu = dist.Normal(design_matrix @ jnp.stack([beta0, beta1]), 0.5).sample(key_mu)
        ypred = dist.Normal(mu, 1.0).sample(key_y)
        return dict(ypred=ypred)
```

## Test the model before the fit

Call the model for one draw.
Check the shape of each output.

```python
outputs = model(beta0=1.0, beta1=2.0, key=jax.random.key(0))
{name: value.shape for name, value in outputs.items()}
# {'ypred': (3,), 'epred': (3,)}
```

## Give the model to `Elicit`

```python
import elicito as el

parameters = {
    f"beta{i}": el.prior(dist.Normal, loc=f"mu{i}", scale=f"sigma{i}")
    for i in range(2)
}
targets = [
    el.quantiles(f"y_X{i}", output="ypred", select=i, probs=(0.05, 0.25, 0.50, 0.75, 0.95))
    for i in range(3)
]
eliobj = el.Elicit(model, targets, parameters)
```
