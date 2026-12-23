"""
Check user input of Elicit object
"""

import inspect
from collections.abc import Callable
from typing import Any

import jax

from elicito.optimizers import cmaes
from elicito.parameters import methods
from elicito.types import Target


def check_elicit(  # type: ignore  # noqa: PLR0913
    model,
    parameters,
    targets,
    trainer,
    optimizer,
    network,
    initializer,
) -> None:
    """
    Check whether input values to Elicit() are valid
    """
    check_model(model, [param["name"] for param in parameters])
    check_target_names(targets)

    # CMA-ES keeps a full covariance matrix of the search space. The weights
    # of a normalizing flow are thousands of dimensions, which it cannot search.
    if optimizer["optimizer"] == cmaes.CMAES and trainer["method"] == "deep_prior":
        msg = (
            f"optimizer='{cmaes.CMAES}' cannot learn a deep prior. A network "
            "has too many trainable variables for a derivative-free search. "
            "Use optimizer='auto' or an optax optimizer instead."
        )
        raise ValueError(msg)

    methods.get_method(trainer["method"]).check(parameters, network, initializer)


def check_model(model: Callable[..., Any], parameter_names: list[str]) -> None:
    """
    Check that the generative model takes one draw of the parameters and a key
    """
    if isinstance(model, type) or not callable(model):
        msg = (
            "The model must be a PyMC model or a callable, such as an "
            f"instance of a class with __call__. Got {model!r}."
        )
        raise TypeError(msg)
    if "key" in parameter_names:
        msg = (
            "A parameter cannot be named 'key': elicito passes the JAX PRNG "
            "key of each draw under this name. Rename the parameter."
        )
        raise ValueError(msg)
    params = inspect.signature(model).parameters
    if "seed" in params and "seed" not in parameter_names:
        msg = (
            "The model takes the argument 'seed'. Name it 'key': elicito "
            "passes a JAX PRNG key for each draw."
        )
        raise ValueError(msg)
    if "key" not in params:
        msg = "The model must take the argument 'key', a JAX PRNG key for each draw."
        raise ValueError(msg)
    unknown = [
        name
        for name, p in params.items()
        if name != "key"
        and name not in parameter_names
        and p.default is p.empty
        and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
    ]
    if unknown:
        msg = (
            f"The model arguments {unknown} match no parameter. Name them "
            "after the parameters, or bind data with functools.partial."
        )
        raise ValueError(msg)
    # elicito passes the parameters and the key by name
    positional_only = [
        name
        for name, p in params.items()
        if p.kind is p.POSITIONAL_ONLY and (name == "key" or name in parameter_names)
    ]
    if positional_only:
        msg = (
            f"The model arguments {positional_only} are positional-only. "
            "elicito passes them by name: remove the '/' from the signature."
        )
        raise ValueError(msg)
    takes_any = any(p.kind is p.VAR_KEYWORD for p in params.values())
    missing = [name for name in parameter_names if name not in params]
    if missing and not takes_any:
        msg = f"The parameters {missing} match no model argument."
        raise ValueError(msg)


def check_expert(expert: Any, targets: list[Target], parameters: Any) -> None:
    """
    Check the answers of an expert, or the ground truth of an oracle
    """
    # check expert data
    try:
        expert["ground_truth"]
    except KeyError:
        check_answers(expert["data"], targets)

    else:
        # oracle: ensure ground truth has same dim as number of model param
        expected_params = [param["name"] for param in parameters]
        num_params = 0
        if expert["ground_truth"] is None:
            pass
        else:
            for k in expert["ground_truth"]:
                # sample once; the shape is all we need
                distribution = expert["ground_truth"][k]
                num_params += distribution.sample(jax.random.key(0), (1,)).shape[-1]

        if len(expected_params) != num_params:
            msg = (
                "Dimensionality of ground truth in "
                "'expert' is not the same  as number of model "
                f"parameters. Got {num_params=}, expected "
                f"{len(expected_params)}."
            )
            raise AssertionError(msg)


def check_answers(answers: dict[str, Any], targets: list[Target]) -> None:
    """
    Check the expert answers against the targets

    Parameters
    ----------
    answers
        Expert answers, keyed by target name.

    targets
        List of target quantities.

    Raises
    ------
    ValueError
        An answer is missing, has no target, or has the wrong length.
    """
    names = [tar["name"] for tar in targets]
    missing = [name for name in names if name not in answers]
    unknown = [key for key in answers if key not in names]
    if missing or unknown:
        msg = (
            "The expert answers do not match the targets. "
            f"Missing answers: {missing}. Answers without a target: {unknown}."
        )
        raise ValueError(msg)

    for tar in targets:
        if tar["query"]["name"] != "quantiles":
            continue
        n_probs = len(tar["query"]["value"])
        n_values = answers[tar["name"]].shape[-1]
        if n_values != n_probs:
            msg = (
                f"The answer for target {tar['name']!r} has {n_values} values, "
                f"but the target asks for {n_probs} quantiles."
            )
            raise ValueError(msg)


# names of variables in the results that a target name must not take
RESERVED_NAMES = ("prior", "total_loss", "penalty")


def check_target_names(targets: list[Target]) -> None:
    """
    Check that the target names are unique and not reserved

    Parameters
    ----------
    targets
        List of target quantities.

    Raises
    ------
    ValueError
        Two targets have the same name, or a name is reserved.
    """
    names = [tar["name"] for tar in targets]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        msg = f"Target names must be unique. Duplicates: {duplicates}."
        raise ValueError(msg)
    reserved = [name for name in names if name in RESERVED_NAMES]
    if reserved:
        msg = f"Target names {reserved} are reserved. Use another name."
        raise ValueError(msg)
