"""
Constraints shared by the prior-learning methods
"""

from typing import Any

from elicito.types import (
    Parameter,
)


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
