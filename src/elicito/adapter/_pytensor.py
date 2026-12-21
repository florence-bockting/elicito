"""
Translate a PyTensor graph into JAX

The translated function computes one draw. elicito runs it for every draw
with `jax.vmap`.

This module must not import elicito.
"""

import functools
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist

Rule = Callable[[Any, list[Any], Any], Any]


def _op_key(op: Any) -> str:
    """Name of the op, or of the scalar or core op that it wraps"""
    # a reduction such as Sum also has a scalar_op; it keeps its own name
    if type(op).__name__ == "Elemwise":
        return type(op.scalar_op).__name__
    return type(getattr(op, "core_op", None) or op).__name__


def _inputs(node: Any) -> list[Any]:
    """Return the inputs that carry values: for an RV, its size and parameters"""
    if hasattr(node.op, "dist_params"):
        from pytensor.tensor.type_other import NoneConst

        # a symbolic RV such as LKJCholeskyCov has the size None, not NoneConst
        size = node.op.size_param(node)
        return [NoneConst if size is None else size, *node.op.dist_params(node)]
    return list(node.inputs)


def _dtype(dtype: str) -> Any:
    """NumPy dtype of a PyTensor dtype: bool, int32 or float32"""
    if dtype == "bool":
        return np.bool_
    if np.issubdtype(np.dtype(dtype), np.integer):
        return np.int32
    return np.float32


def _is_static(x: Any) -> bool:
    """Tell if a value is known without tracing: a constant, a shape or None"""
    return x is None or isinstance(x, np.ndarray | np.generic | int | float | bool)


def _xp(args: list[Any]) -> Any:
    """
    NumPy while every input is static, else jax.numpy

    Inside `jax.jit`, jax.numpy turns even a constant into a tracer. A shape
    or an index computed from it is then no longer static, and `reshape` or
    a slice fails. NumPy keeps such a value static.
    """
    return np if all(_is_static(a) for a in args) else jnp


def _cast(x: Any, dtype: Any) -> Any:
    """Cast with NumPy while x is static, else with jax.numpy"""
    if x is None:
        return None
    return np.asarray(x, dtype=dtype) if _is_static(x) else jnp.asarray(x, dtype=dtype)


def _constant(var: Any) -> Any:
    """
    Value of a constant or of a pm.Data node; integers stay integers

    The size of an RV without a size is the constant None.
    """
    data = var.get_value() if hasattr(var, "get_value") else var.data
    if data is None:
        return None
    return np.asarray(data, dtype=_dtype(var.dtype))


def _upcast(node: Any, args: list[Any]) -> list[Any]:
    """Give the inputs of an elementwise op one dtype, as PyTensor does"""
    if not hasattr(node.op, "scalar_op"):
        return args
    if type(node.op).__name__ == "Elemwise":
        # a bool input takes part too: -1 * (x > 0) is an integer
        dtype = np.result_type(*[inp.dtype for inp in node.inputs])
    else:
        # a reduction such as Sum accumulates in its output dtype
        dtype = np.dtype(node.outputs[0].dtype)
    return [_cast(arg, _dtype(dtype.name)) for arg in args]


def _shape(value: Any) -> tuple[int, ...]:
    """Return a static shape as a tuple of integers"""
    parts = value if isinstance(value, list | tuple) else [value]
    if not all(_is_static(p) for p in parts):
        msg = "The adapter needs a shape that does not depend on a random variable."
        raise NotImplementedError(msg)
    return tuple(int(s) for p in parts for s in np.asarray(p).ravel())


def _dimshuffle(op: Any, x: Any) -> Any:
    """Drop, permute and add axes, as a PyTensor DimShuffle does"""
    xp = _xp([x])
    if op.drop:
        x = xp.squeeze(x, axis=tuple(op.drop))
    x = xp.transpose(x, tuple(op.shuffle))
    for axis in op.augment:
        x = xp.expand_dims(x, axis)
    return x


def _index(op: Any, idx: tuple[Any, ...]) -> tuple[Any, ...]:
    """Build the index of a (Inc)Subtensor; idx_list holds positions in idx"""

    def pick(pos: int | None) -> Any:
        return None if pos is None else idx[pos]

    return tuple(
        slice(pick(e.start), pick(e.stop), pick(e.step))
        if isinstance(e, slice)
        else idx[e]
        for e in getattr(op, "core_op", op).idx_list
    )


def _subtensor(op: Any, x: Any, *idx: Any) -> Any:
    """Index x as (Advanced)Subtensor does, with NumPy semantics"""
    # a NumPy array cannot take a traced index: convert x if an index is traced
    return _xp([x, *idx]).asarray(x)[_index(op, idx)]


def _inc_subtensor(op: Any, x: Any, y: Any, *idx: Any) -> Any:
    """Set or add y at an index of x, as AdvancedIncSubtensor does"""
    x = jnp.asarray(x)
    at = x.at[_index(op, idx)]
    y = jnp.asarray(y, dtype=x.dtype)
    if getattr(op, "core_op", op).set_instead_of_inc:
        return at.set(y)
    # a repeated index adds each time, as in PyTensor
    return at.add(y)


def _argsort(op: Any, x: Any, axis: Any = None) -> Any:
    """Sort along a constant axis"""
    # since pytensor 3.3.8 the axis is a property of the op, not an input
    if axis is None:
        axis = op.axis
    if not _is_static(axis):
        msg = "The adapter supports ArgSortOp along a constant axis only."
        raise NotImplementedError(msg)
    return _xp([x]).argsort(x, axis=int(np.asarray(axis).flat[0]))


def _matrix_inverse(op: Any, x: Any) -> Any:
    """
    Invert each matrix; a singular or non-finite matrix gives NaN

    `jnp.linalg.inv` gives inf for a singular matrix. NaN lets a search
    reject the candidate, as a failed Cholesky factor does.
    """
    x = jnp.asarray(x)
    det = jnp.linalg.det(x)
    ok = (jnp.isfinite(det) & (det != 0.0))[..., None, None]
    eye = jnp.eye(x.shape[-1], dtype=x.dtype)
    inverse = jnp.linalg.inv(jnp.where(ok, x, eye))
    return jnp.where(ok, inverse, jnp.nan)


def _lkj_cholesky_cov(n: Any, eta: Any, sd: Any, key: Any) -> Any:
    """
    Draw the packed Cholesky factor of a covariance, as LKJCholeskyCov does

    The factor is diag(sd) times the Cholesky factor of an LKJ correlation;
    the vector packs its lower triangle row by row.
    """
    dim = int(sd.shape[-1])
    eta = jnp.broadcast_to(eta, sd.shape[:-1])
    corr = dist.LKJCholesky(dim, eta).sample(key)
    rows, cols = np.tril_indices(dim)
    return (sd[..., :, None] * corr)[..., rows, cols]


def _multinomial(n: Any, p: Any, key: Any) -> Any:
    """Draw counts; the largest count must be static inside a trace"""
    n_max = int(np.max(n)) if _is_static(n) else None
    return dist.Multinomial(n, probs=p, total_count_max=n_max).sample(key)


def _broadcast(param: Any, size: tuple[int, ...], ndim: int) -> Any:
    """Broadcast an input of an RV to the size, plus its core shape"""
    core = param.shape[param.ndim - ndim :] if ndim else ()
    return jnp.broadcast_to(param, (*size, *core))


def _rv(sample: Callable[..., Any], *, keep: tuple[int, ...] = ()) -> Rule:
    """
    Rule for an RV: broadcast the parameters to the size, then sample

    The parameters at the positions in keep stay as they are, for example
    the static count of a Multinomial. Every other parameter becomes a float.
    """

    def rule(op: Any, args: list[Any], key: Any) -> Any:
        size, *params = args
        params = [
            p if i in keep else jnp.asarray(p, dtype=jnp.float32)
            for i, p in enumerate(params)
        ]
        if size is not None:
            params = [
                _broadcast(jnp.asarray(p), _shape(size), ndim)
                for p, ndim in zip(params, op.ndims_params, strict=True)
            ]
        return sample(*params, key=key)

    return rule


def _elementwise(name: str) -> Rule:
    """Rule for an elementwise function of NumPy and jax.numpy"""
    return lambda op, args, key: getattr(_xp(args), name)(*args)


def _variadic(name: str) -> Rule:
    """Rule for an op with any number of inputs, such as Add"""
    return lambda op, args, key: functools.reduce(getattr(_xp(args), name), args)


# op name -> JAX rule; a rule takes the op, its input values and a key.
# The input values of an RV are its size (None if not given) and parameters.
RULES: dict[str, Rule] = {
    "Add": _variadic("add"),
    "Mul": _variadic("multiply"),
    "Sub": _elementwise("subtract"),
    "Neg": _elementwise("negative"),
    "TrueDiv": _elementwise("true_divide"),
    "Reciprocal": _elementwise("reciprocal"),
    "Pow": _elementwise("power"),
    "Exp": _elementwise("exp"),
    "Log": _elementwise("log"),
    "Log1p": _elementwise("log1p"),
    "Sqrt": _elementwise("sqrt"),
    "Abs": _elementwise("abs"),
    "Sign": _elementwise("sign"),
    "Erf": lambda op, args, key: jax.scipy.special.erf(args[0]),
    "Sigmoid": lambda op, args, key: jax.nn.sigmoid(args[0]),
    "Minimum": _elementwise("minimum"),
    "Maximum": _elementwise("maximum"),
    "Clip": lambda op, args, key: _xp(args).minimum(
        _xp(args).maximum(args[0], args[1]), args[2]
    ),
    "Switch": lambda op, args, key: _xp(args).where(
        _cast(args[0], np.bool_), args[1], args[2]
    ),
    "EQ": _elementwise("equal"),
    "LT": _elementwise("less"),
    "GT": _elementwise("greater"),
    # the translated value takes the dtype of the PyTensor output
    "Cast": lambda op, args, key: args[0],
    "Second": lambda op, args, key: args[1] + _xp(args).zeros_like(args[0]),
    "Sum": lambda op, args, key: _xp(args).sum(args[0], axis=op.axis),
    "Prod": lambda op, args, key: _xp(args).prod(args[0], axis=op.axis),
    "ArgSortOp": lambda op, args, key: _argsort(op, *args),
    "Alloc": lambda op, args, key: _xp(args[:1]).broadcast_to(
        args[0], _shape(args[1:])
    ),
    "Reshape": lambda op, args, key: _xp(args[:1]).reshape(args[0], _shape(args[1])),
    "AdvancedSubtensor": lambda op, args, key: _subtensor(op, *args),
    "MakeVector": lambda op, args, key: _xp(args).stack(
        [_cast(arg, _dtype(op.dtype)) for arg in args]
    ),
    "DimShuffle": lambda op, args, key: _dimshuffle(op, args[0]),
    "Join": lambda op, args, key: _xp(args).concatenate(args, axis=op.axis),
    # a shape is static under jax.jit and jax.vmap
    "Shape": lambda op, args, key: np.asarray(np.shape(args[0]), dtype=np.int32),
    "Subtensor": lambda op, args, key: _subtensor(op, *args),
    "ScalarFromTensor": lambda op, args, key: args[0],
    "ViewOp": lambda op, args, key: args[0],
    "NormalRV": _rv(lambda loc, scale, key: dist.Normal(loc, scale).sample(key)),
    "HalfNormalRV": _rv(
        lambda loc, scale, key: loc + dist.HalfNormal(scale).sample(key)
    ),
    "TruncatedNormalRV": _rv(
        lambda loc, scale, low, high, key: dist.TruncatedNormal(
            loc, scale, low=low, high=high
        ).sample(key)
    ),
    "UniformRV": _rv(lambda low, high, key: dist.Uniform(low, high).sample(key)),
    "BetaRV": _rv(lambda a, b, key: dist.Beta(a, b).sample(key)),
    # GammaRV and ExponentialRV take a scale; NumPyro takes a rate
    "GammaRV": _rv(lambda shape, scale, key: dist.Gamma(shape, 1 / scale).sample(key)),
    "ExponentialRV": _rv(lambda scale, key: dist.Exponential(1 / scale).sample(key)),
    "BernoulliRV": _rv(lambda p, key: dist.Bernoulli(probs=p).sample(key)),
    # the count of a Binomial stays an integer
    "BinomialRV": _rv(
        lambda n, p, key: dist.Binomial(n, probs=p).sample(key), keep=(0,)
    ),
    "CategoricalRV": _rv(lambda p, key: dist.Categorical(probs=p).sample(key)),
    "MatrixInverse": lambda op, args, key: _matrix_inverse(op, args[0]),
    # Dot takes two matrices; a vector dot adds and drops axes around it
    "Dot": lambda op, args, key: _xp(args).matmul(*args),
    "AdvancedIncSubtensor": lambda op, args, key: _inc_subtensor(op, *args),
    "DirichletRV": _rv(lambda a, key: dist.Dirichlet(a).sample(key)),
    "MultinomialRV": _rv(_multinomial, keep=(0,)),
    "MvNormalRV": _rv(
        lambda mu, cov, key: dist.MultivariateNormal(mu, covariance_matrix=cov).sample(
            key
        )
    ),
    # WishartRV and _LKJCholeskyCovRV are symbolic RVs of PyMC
    "WishartRV": _rv(
        lambda nu, scale_chol, key: dist.Wishart(nu, scale_tril=scale_chol).sample(key)
    ),
    "_LKJCholeskyCovRV": _rv(_lkj_cholesky_cov),
}


def _fold(order: list[Any]) -> dict[Any, Any]:
    """Compute each node whose inputs are all constants, with PyTensor"""
    from pytensor.graph.basic import Constant

    folded: dict[Any, Any] = {}
    for node in order:
        if hasattr(node.op, "dist_params") or not all(
            isinstance(v, Constant) or v in folded for v in node.inputs
        ):
            continue
        storage: list[list[Any]] = [[None] for _ in node.outputs]
        node.op.prepare_node(node, None, None, "py")
        node.op.perform(
            node, [folded[v] if v in folded else v.data for v in node.inputs], storage
        )
        for out, cell in zip(node.outputs, storage, strict=True):
            folded[out] = cell[0]
    return folded


def translate(
    outputs: list[Any], inputs: list[Any]
) -> Callable[[list[Any], Any], list[Any]]:
    """
    Translate a PyTensor graph into a JAX function

    Parameters
    ----------
    outputs
        PyTensor variables to compute

    inputs
        PyTensor variables whose values the caller gives

    Returns
    -------
    :
        function that takes the input values and a JAX random key, and
        returns the output values

    Raises
    ------
    NotImplementedError
        the graph has an op without a rule
    """
    from pytensor.graph.basic import clone_get_equiv

    # PyMC gives each named variable a bound partial (str_repr) that the loky
    # pickler of joblib cannot reduce. A copy of the graph has none, so a fit
    # with several seeds can send the function to its workers.
    copies = clone_get_equiv([], outputs, copy_inputs=False, copy_orphans=False)
    outputs = [copies[v] for v in outputs]
    inputs = [copies.get(v, v) for v in inputs]

    # nodes in topological order; each node follows its inputs. A given input
    # ends the walk, also an RV such as a prior: the caller gives its value.
    order: list[Any] = []
    given = set(inputs)

    def visit(var: Any) -> None:
        node = var.owner
        if node is None or node in order or var in given:
            return
        for inp in _inputs(node):
            visit(inp)
        order.append(node)

    for out in outputs:
        visit(out)

    # a node with only constant inputs needs no rule; its value stays static
    folded = _fold(order)
    order = [node for node in order if node.outputs[0] not in folded]
    for node in order:
        if _op_key(node.op) not in RULES:
            msg = f"The adapter does not support the op {_op_key(node.op)}."
            raise NotImplementedError(msg)
    rv_nodes = [node for node in order if hasattr(node.op, "dist_params")]

    def run(args: list[Any], key: Any) -> list[Any]:
        values: dict[Any, Any] = dict(zip(inputs, args, strict=True))
        # one key for each RV, by its position in the graph
        rv_keys = {node: jax.random.fold_in(key, i) for i, node in enumerate(rv_nodes)}

        def value_of(v: Any) -> Any:
            if v in values:
                return values[v]
            if v in folded:
                return np.asarray(folded[v], dtype=_dtype(v.dtype))
            return _constant(v)

        for node in order:
            node_args = _upcast(node, [value_of(v) for v in _inputs(node)])
            rule = RULES[_op_key(node.op)]
            out = node.default_output()
            value = rule(node.op, node_args, rv_keys.get(node))
            # the value takes the dtype of the PyTensor output
            values[out] = _cast(value, _dtype(out.dtype))
        return [jnp.asarray(values[out]) for out in outputs]

    return run
