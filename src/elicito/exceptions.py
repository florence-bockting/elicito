"""
Exceptions that are used throughout
"""

from __future__ import annotations


class ExperimentalWarning(UserWarning):
    """
    Raised when an experimental feature is used

    The feature is not yet validated in simulation studies, and its API can
    change in any release.
    """

    def __init__(self, feature: str) -> None:
        """
        Initialise the warning

        Parameters
        ----------
        feature
            The name of the feature, as the subject of the message
        """
        super().__init__(
            f"{feature} is experimental. It is not yet validated in simulation"
            " studies, and its API can change."
        )


class MissingOptionalDependencyError(ImportError):
    """
    Raised when an optional dependency is missing

    For example, plotting dependencies like matplotlib
    """

    def __init__(self, callable_name: str, requirement: str) -> None:
        """
        Initialise the error

        Parameters
        ----------
        callable_name
            The name of the callable that requires the dependency

        requirement
            The name of the requirement
        """
        error_msg = f"`{callable_name}` requires {requirement} to be installed"
        super().__init__(error_msg)
