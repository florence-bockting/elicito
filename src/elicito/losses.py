"""
Built-in loss functions
"""

from typing import Any, Optional

import jax
import jax.numpy as jnp

from elicito.types import Target

# queries whose values are summaries of the draws of one batch
SUMMARIES = ("quantiles", "pearson_correlation")


def preprocess(elicited_statistics: dict[str, jax.Array]) -> dict[str, jax.Array]:
    """
    Preprocess elicited statistics

    Preprocess elicited statistics such that they have the required format for
    computing the individual losses between expert- and simulated statistics.

    Parameters
    ----------
    elicited_statistics
        Dictionary including the elicited statistics.

    Returns
    -------
    preprocessed_elicits :
        Dictionary including all preprocessed elicited statistics which will
        enter the loss function to compute the individual loss components.

    Raises
    ------
    AssertionError
        ``elicited_statistics`` can only have 2 dimensions (tensor rank = 2)

    """
    preprocessed_elicits = dict()
    for name, tensor_elicit in elicited_statistics.items():
        if len(tensor_elicit.shape) > 2:  # noqa: PLR2004
            msg = "elicited statistics can only have 2 dimensions."
            raise AssertionError(msg)

        if len(tensor_elicit.shape) == 1:
            # add a last axis for loss computation
            preprocessed_elicits[name] = jnp.expand_dims(tensor_elicit, axis=-1)
        else:
            preprocessed_elicits[name] = tensor_elicit

    return preprocessed_elicits


def indiv_loss(
    elicit_expert: dict[str, jax.Array],  # tensor shape: [1,num_stats]
    elicit_training: dict[str, jax.Array],  # tensor shape: [B,num_stats]
    targets: list[Target],
) -> list[float]:
    """
    Compute the individual loss between expert data and model-simulated data.

    Quantiles and correlations are averaged over the batches first, and the
    loss compares this average with the answers of the expert. A loss for each
    batch would contain the sampling error of the batch, which more batches
    cannot reduce. The values of the other queries can be draws, so they
    keep one loss for each batch.

    Parameters
    ----------
    elicit_expert
        Dictionary including all preprocessed elicited statistics

    elicit_training
        Dictionary including all preprocessed model statistics

    targets
        Target quantities and specification of elicitation technique

    Returns
    -------
    indiv_losses :
        List of individual losses for each loss component

    """
    # create dictionary for storing results
    indiv_losses = []
    # compute discrepancy, in the order of the targets
    for tar in targets:
        name = tar["name"]
        loss_function = tar["loss"]
        training = elicit_training[name]
        if tar["query"]["name"] in SUMMARIES:
            training = jnp.mean(training, axis=0, keepdims=True)
        # broadcast expert loss to training data-shape
        elicit_expert_brdcst = jnp.broadcast_to(
            elicit_expert[name],
            shape=(training.shape[0], elicit_expert[name].shape[1]),
        )
        # compute loss
        indiv_loss = loss_function(elicit_expert_brdcst, training)
        indiv_losses.append(indiv_loss)

    return indiv_losses


def total_loss(
    elicit_training: dict[str, jax.Array],  # tensor shape: [B,num_stats]
    elicit_expert: dict[str, jax.Array],  # tensor shape: [1,num_stats]
    targets: list[Target],
) -> tuple[
    jax.Array,
    list[float],
    dict[str, jax.Array],
    dict[str, jax.Array],
]:  # shape: [B,num_stats]
    """
    Compute weighted average

    Compute the weighted average across all individual losses between expert
    data and model simulations.

    Parameters
    ----------
    elicit_training
        Elicited statistics simulated by the model.

    elicit_expert
        Elicited statistics as queried from the expert.

    targets
        Specification of target quantities and elicitation techniques.

    Returns
    -------
    loss :
        Weighted average across individual losses quantifying the discrepancy
        between expert data and model simulations.

    individual_losses :
        List of individual losses for each loss component.

    elicit_expert_prep :
        Dictionary including all preprocessed expert elicited statistics.

    elicit_training_prep :
        Dictionary including all preprocessed model-simulated elicited
        statistics.

    """
    # preprocess expert data and simulated data for usage in loss computation
    elicit_expert_prep = preprocess(elicit_expert)
    elicit_training_prep = preprocess(elicit_training)
    # compute individual losses for each loss component
    individual_losses = indiv_loss(elicit_expert_prep, elicit_training_prep, targets)
    # compute weighted average across individual losses to get the final loss
    loss = jnp.zeros((1,))
    for i in range(len(targets)):
        loss += individual_losses[i] * targets[i]["weight"]

    return (loss, individual_losses, elicit_expert_prep, elicit_training_prep)


def spread_penalty(
    prior_samples: jax.Array,  # shape=[B, num_samples, num_params]
    eps: float = 1e-8,
) -> jax.Array:  # shape=[]
    """
    Penalize priors that collapse to a point mass

    Compute the negative mean log standard deviation of the marginal priors.
    The value goes to infinity as one marginal standard deviation goes to
    zero. Add it to the loss to keep a non-identified hyperparameter away
    from a degenerate solution. See Manderson and Goudie (2023).

    Parameters
    ----------
    prior_samples
        Samples from the prior distributions.

    eps
        Constant added to the standard deviation. It keeps the logarithm
        finite.

    Returns
    -------
    penalty :
        Negative mean log standard deviation across all model parameters.

    """
    sd = jnp.std(prior_samples, axis=1)
    return -jnp.mean(jnp.log(sd + eps))


def L2(
    loss_component_expert: jax.Array,  # shape=[B, num_stats]
    loss_component_training: jax.Array,  # shape=[B, num_stats]
    axis: int = -1,
    ord: Optional[int] = None,
) -> jax.Array:  # shape=[]
    """
    Compute norm of a difference

    compute the norm of the difference between two tensors along the specified axis.
    Used for the correlation loss when priors are assumed to be independent

    Parameters
    ----------
    loss_component_expert
        Preprocessed expert-elicited data

    loss_component_training
        Preprocessed model-simulated data

    axis
        Axis along which to compute the norm of the difference. The default
        computes one norm for each row; the result is the mean of these norms.

    ord
        Order of the norm, as in `jnp.linalg.norm`. The default is the
        Euclidean norm.
    """
    difference = loss_component_expert - loss_component_training
    norm_values = jnp.linalg.norm(difference, ord=ord, axis=axis)
    return jnp.mean(norm_values)


class MMD2:
    """
    Maximum mean discrepancy loss
    """

    def __init__(self, kernel: str = "energy", **kwargs: dict[Any, Any]):
        """
        Compute the biased, squared maximum mean discrepancy

        Parameters
        ----------
        kernel
            Kernel type used for computing the MMD.
            When using a gaussian kernel an additional 'sigma' argument has to
            be passed.

        **kwargs
            additional keyword arguments that might be required by the
            different individual kernels

        Raises
        ------
        ValueError
            ``kernel`` must be either 'energy' or 'gaussian' kernel.

            ``sigma`` argument need to be passed if ``kernel = "gaussian"``

        Examples
        --------
        >>> el.losses.MMD2(kernel="energy")  # doctest: +SKIP

        >>> el.losses.MMD2(kernel="gaussian", sigma=1.0)  # doctest: +SKIP

        """
        # ensure that all additionally, required arguments are provided for
        # the respective kernel
        if (kernel == "gaussian") and ("sigma" not in list(kwargs.keys())):
            msg1 = (
                "You need to pass a 'sigma' argument when using a gaussian "
                "kernel in the MMD loss."
            )
            raise ValueError(msg1)

        # ensure correct kernel specification
        if kernel not in ["energy", "gaussian"]:
            msg2 = "'kernel' must be either 'energy' or 'gaussian' kernel."
            raise ValueError(msg2)

        if kernel == "gaussian":
            self.sigma: Any = kwargs["sigma"]
        self.kernel_name = kernel

    def __call__(
        self,
        x: jax.Array,  # shape: [B, num_stats]
        y: jax.Array,  # shape: [B, num_stats]
    ) -> jax.Array:  # shape: []
        """
        Compute the biased, squared maximum mean discrepancy of two samples

        Parameters
        ----------
        x
            Preprocessed expert-elicited statistics.
            Preprocessing refers to broadcasting expert data to same shape as
            model-simulated data.

        y
            Model-simulated statistics corresponding to expert-elicited
            statistics

        Returns
        -------
        MMD2_mean :
            Average biased, squared maximum mean discrepancy between expert-
            elicited and model simulated data.

        """
        # treat samples as column vectors
        x = jnp.expand_dims(x, -1)
        y = jnp.expand_dims(y, -1)

        # Step 1
        # compute dot product between samples
        xx = x @ jnp.swapaxes(x, -1, -2)
        xy = x @ jnp.swapaxes(y, -1, -2)
        yy = y @ jnp.swapaxes(y, -1, -2)

        # compute squared difference
        u_xx = self.diag(xx)[:, :, None] - 2 * xx + self.diag(xx)[:, None, :]
        u_xy = self.diag(xx)[:, :, None] - 2 * xy + self.diag(yy)[:, None, :]
        u_yy = self.diag(yy)[:, :, None] - 2 * yy + self.diag(yy)[:, None, :]

        # apply kernel function to squared difference
        XX = self.kernel(u_xx, self.kernel_name)
        XY = self.kernel(u_xy, self.kernel_name)
        YY = self.kernel(u_yy, self.kernel_name)

        # Step 2
        # compute biased, squared MMD
        MMD2 = jnp.mean(XX, (1, 2))
        MMD2 -= 2 * jnp.mean(XY, (1, 2))
        MMD2 += jnp.mean(YY, (1, 2))

        MMD2_mean = jnp.mean(MMD2)

        return MMD2_mean

    def clip(
        self,
        u: jax.Array,  # shape: [B, num_stats, num_stats]
    ) -> Any:  # shape: [B, num_stats, num_stats]
        """
        Upper and lower clipping of value `u` to improve numerical stability

        Parameters
        ----------
        u
            result of prior computation.

        Returns
        -------
        u_clipped :
            clipped u value with ``min = 1e-8`` and ``max = 1e10``.

        """
        u_clipped = jnp.clip(u, 1e-8, 1e10)
        return u_clipped

    def diag(
        self,
        xx: jax.Array,  # shape: [B, num_stats, num_stats]
    ) -> Any:  # shape: [B, num_stats]
        """
        Get diagonal elements of a matrix

        Get diagonale elements of a matrix, whereby the first tensor dimension
        are batches and should not be considered to get diagonale elements.

        Parameters
        ----------
        xx
            Similarity matrices with batch dimension in axis=0.

        Returns
        -------
        diag :
            diagonale elements of matrices per batch.

        """
        diag = jnp.diagonal(xx, axis1=1, axis2=2)
        return diag

    def kernel(
        self,
        u: jax.Array,
        kernel: str,  # shape: [B, num_stats, num_stats]
    ) -> Any:  # shape: [B, num_stats, num_stats]
        """
        Kernel used in MMD to compute discrepancy between samples.

        Parameters
        ----------
        u
            squared distance between samples.

        kernel
            name of kernel used for computing discrepancy.

        Returns
        -------
        d :
            discrepancy between samples.

        """
        if kernel == "energy":
            # clipping for numerical stability reasons
            d = -jnp.sqrt(self.clip(u))
        if kernel == "gaussian":
            d = jnp.exp(-u / (2.0 * self.sigma**2))
        return d
