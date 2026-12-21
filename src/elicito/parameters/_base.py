"""
Constraints shared by the prior-learning methods
"""

from typing import Any

import numpy as np

from elicito.types import (
    Parameter,
)


def store_record(history: dict[str, Any], record: dict[str, Any]) -> None:
    """Append one epoch's record: a float for a scalar, else a NumPy array."""
    for key, value in record.items():
        array = np.asarray(value)
        history[key].append(float(array) if array.ndim == 0 else array)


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
