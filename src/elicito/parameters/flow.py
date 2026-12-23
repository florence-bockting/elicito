"""
Normalizing flow of a deep prior, built from affine couplings
"""

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp

# bound of the log-scale of an affine coupling
SOFT_CLAMP = 1.9


class _Constant(eqx.Module):
    """Conditioner without input: a learned constant"""

    value: jax.Array

    def __call__(self, condition: jax.Array) -> jax.Array:
        return self.value


def _conditioner(
    in_size: int, out_size: int, width: int, depth: int, key: jax.Array
) -> Any:
    """
    Network that maps the condition to a scale or a shift

    The output layer starts at zero, so a coupling starts as the identity.
    """
    if in_size == 0:
        # a parameter alone has no other half to condition on
        return _Constant(jnp.zeros(out_size))
    mlp = eqx.nn.MLP(in_size, out_size, width, depth, activation=jax.nn.relu, key=key)
    last = mlp.layers[-1]
    zeros = (jnp.zeros_like(last.weight), jnp.zeros(out_size))
    return eqx.tree_at(lambda m: (m.layers[-1].weight, m.layers[-1].bias), mlp, zeros)


class ActNorm(eqx.Module):
    """Learned shift and scale of each dimension; the identity at the start"""

    bias: jax.Array
    log_scale: jax.Array

    def __init__(self, dim: int):
        self.bias = jnp.zeros(dim)
        self.log_scale = jnp.zeros(dim)

    def __call__(self, x: jax.Array) -> jax.Array:
        """Scale and shift each dimension"""
        return jnp.exp(self.log_scale) * x + self.bias


class Permutation(eqx.Module):
    """
    Fixed permutation of the dimensions

    Two dimensions always get a flip, because a random permutation of two
    dimensions is the identity half the time. More dimensions get a random
    permutation, which each layer draws from its own key.
    """

    indices: tuple[int, ...]

    def __init__(self, dim: int, key: jax.Array):
        if dim == 2:  # noqa: PLR2004
            self.indices = (1, 0)
        else:
            self.indices = tuple(int(i) for i in jax.random.permutation(key, dim))

    def __call__(self, x: jax.Array) -> jax.Array:
        """Reorder the dimensions on the last axis"""
        return x[..., jnp.array(self.indices, dtype=jnp.int32)]


class AffineCoupling(eqx.Module):
    """Scale and shift one half of a vector, given the other half"""

    scale: Any
    shift: Any

    def __init__(
        self,
        dim_target: int,
        dim_condition: int,
        width: int,
        depth: int,
        key: jax.Array,
    ):
        scale_key, shift_key = jax.random.split(key)
        self.scale = _conditioner(dim_condition, dim_target, width, depth, scale_key)
        self.shift = _conditioner(dim_condition, dim_target, width, depth, shift_key)

    def log_scale(self, condition: jax.Array) -> jax.Array:
        """Log-scale, softly clamped to (-SOFT_CLAMP, SOFT_CLAMP)"""
        s = self.scale(condition)
        return (2.0 * SOFT_CLAMP / jnp.pi) * jnp.arctan(s / SOFT_CLAMP)

    def __call__(self, target: jax.Array, condition: jax.Array) -> Any:
        """Scale and shift the target, given the condition"""
        return target * jnp.exp(self.log_scale(condition)) + self.shift(condition)


class CouplingLayer(eqx.Module):
    """ActNorm, a permutation, and one affine coupling for each half"""

    act_norm: ActNorm | None
    permutation: Permutation
    first: AffineCoupling
    second: AffineCoupling
    split: int

    def __init__(
        self, dim: int, width: int, depth: int, act_norm: bool, key: jax.Array
    ):
        permutation_key, first_key, second_key = jax.random.split(key, 3)
        self.split = dim // 2
        self.act_norm = ActNorm(dim) if act_norm else None
        self.permutation = Permutation(dim, permutation_key)
        self.first = AffineCoupling(
            self.split, dim - self.split, width, depth, first_key
        )
        self.second = AffineCoupling(
            dim - self.split, self.split, width, depth, second_key
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        """Transform both halves of one vector"""
        if self.act_norm is not None:
            x = self.act_norm(x)
        x = self.permutation(x)
        u1, u2 = x[: self.split], x[self.split :]
        v1 = self.first(u1, u2)
        v2 = self.second(u2, v1)
        return jnp.concatenate([v1, v2])


class Flow(eqx.Module):
    """
    Normalizing flow: a stack of coupling layers

    It maps samples of a standard normal to samples of the prior. Only the
    forward direction exists; elicito needs no density.
    """

    layers: list[CouplingLayer]

    def __init__(  # noqa: PLR0913
        self,
        dim: int,
        key: jax.Array,
        num_layers: int = 3,
        width: int = 128,
        depth: int = 2,
        act_norm: bool = True,
    ):
        keys = jax.random.split(key, num_layers)
        self.layers = [CouplingLayer(dim, width, depth, act_norm, k) for k in keys]

    def __call__(self, x: jax.Array) -> jax.Array:
        """Push samples of shape (..., dim) through the flow"""
        flat = x.reshape(-1, x.shape[-1])
        return jax.vmap(self._one)(flat).reshape(x.shape)

    def _one(self, z: jax.Array) -> jax.Array:
        for layer in self.layers:
            z = layer(z)
        return z
