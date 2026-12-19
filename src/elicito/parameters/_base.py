"""
Seed helpers and constraints shared by the prior-learning methods
"""

from typing import Any

import tensorflow as tf

from elicito.types import (
    Parameter,
)


def seed_pair(seed: int) -> Any:
    """
    Turn an integer seed into a stateless seed pair

    A stateless pair makes every draw a function of the seed alone. The draws
    then repeat without ``tf.random.set_seed``, which a compiled forward pass
    cannot use: it clears the kernel caches of the whole graph.

    ``tfp.random.split_seed`` accepts an integer, but it turns one into a pair
    with a stateful ``tf.random.uniform``. That op branches on a value, which
    a graph cannot do, and it would make the draws differ between calls.

    Parameters
    ----------
    seed
        Seed of the current workflow run.

    Returns
    -------
    pair :
        Seed as a pair of integers.

    """
    return tf.constant([0, seed], dtype=tf.int32)


def _constraints(parameters: list[Parameter]) -> dict[str, Any]:
    """Map each hyperparameter name to its constraint function."""
    constraints: dict[str, Any] = {}
    for param in parameters:
        hyperparams = param["hyperparams"]
        if hyperparams is None:
            continue
        for hyp in hyperparams:
            constraints[hyperparams[hyp]["name"]] = hyperparams[hyp]["constraint"]
    return constraints


def hyperparameter_values(
    variables: dict[str, Any], parameters: list[Parameter]
) -> dict[str, Any]:
    """Map each hyperparameter name to its value on the constrained scale."""
    constraints = _constraints(parameters)
    return {name: constraints[name](value) for name, value in variables.items()}
