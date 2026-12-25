"""
Saving an eliobj to a netCDF file, and reading it back

The file holds data only: the results, the panel, and the plain settings.
The model, the targets, the priors and the optimizer are code. The user
builds them again, and [`load`][elicito.elicit.load] puts the data into them.
"""

import importlib.metadata
import json
import os
from typing import Any, Optional

import numpy as np
import xarray as xr

STORAGE_FORMAT = 4
"""
Format of a saved file

1 and 2 are the pickles of elicito 0.9 and older. 3 is a netCDF file without
the targets; no release wrote it.
"""

SUFFIX = ".nc"

HDF5_SIGNATURE = b"\x89HDF\r\n\x1a\n"

HYPER_FIELDS = ("name", "lower", "upper", "constraint_name")
"""Fields of a hyperparameter that give the meaning of its saved weight."""

PLAIN_SETTINGS = ("seeds", "epochs", "B", "num_samples", "kappa")
"""Settings of `Elicit` that are numbers. The file keeps them."""

NOT_NETCDF = (
    "The file is not a netCDF file of elicito 0.10 or newer. elicito 0.9 and"
    " older saved a pickle, which this version cannot read. Build the Elicit"
    " object again and fit it."
)


def path(eliobj: Any, name: Optional[str], file: Optional[str]) -> str:
    """
    Return the path of the file that [`save`][elicito._storage.save] writes

    Parameters
    ----------
    eliobj
        Instance of the [`Elicit`][elicito.elicit.Elicit] class.

    name
        Name of the file in ``./results/{method}/{name}_{seed}.nc``.

    file
        Path of the file, with or without ``.nc``.

    Returns
    -------
    path :
        path of the file, with ``.nc``

    Raises
    ------
    AssertionError
        ``name`` and ``file`` are both given, or both ``None``.
    """
    if (name is not None) and (file is None):
        stem = name.removesuffix(SUFFIX)
        method = eliobj.trainer["method"]
        return f"./results/{method}/{stem}_{eliobj.trainer['seed']}{SUFFIX}"
    if (file is not None) and (name is None):
        return file.removesuffix(SUFFIX) + SUFFIX
    msg = (
        "Name and file cannot be both None or both specified. "
        "Either one has to be None."
    )
    raise AssertionError(msg)


def plain(value: Any) -> Any:
    """Return a value that JSON writes: a tuple becomes a list"""
    return json.loads(json.dumps(value))


def priors(eliobj: Any) -> dict[str, Any]:
    """
    Return the priors of one ``eliobj`` as plain values, by parameter name

    The saved weights fit only these priors: the family, the fixed values and
    the constraints of the hyperparameters give them their meaning.

    Parameters
    ----------
    eliobj
        Instance of the [`Elicit`][elicito.elicit.Elicit] class.

    Returns
    -------
    priors :
        family name, hyperparameters, fixed values, constraint and bounds of
        each parameter
    """
    described: dict[str, Any] = plain(
        {
            param["name"]: dict(
                family=getattr(param["family"], "__name__", None),
                hyperparameters={
                    arg: {field: spec[field] for field in HYPER_FIELDS}
                    for arg, spec in (param["hyperparams"] or {}).items()
                },
                fixed={
                    arg: np.asarray(value).tolist()
                    for arg, value in param["fixed"].items()
                },
                constraint=param["constraint_name"],
                lower=param["lower"],
                upper=param["upper"],
            )
            for param in eliobj.parameters
        }
    )
    return described


def targets(eliobj: Any) -> dict[str, Any]:
    """
    Return the targets of one ``eliobj`` as plain values, by target name

    ``sample()`` computes the elicited statistics again, so the saved results
    fit only these targets. The code of a callable cannot be compared: a
    callable ``output`` is stored as ``None``, and a custom query and a loss
    are not described.

    Parameters
    ----------
    eliobj
        Instance of the [`Elicit`][elicito.elicit.Elicit] class.

    Returns
    -------
    targets :
        query, probabilities in percent, output, selection and weight of each
        target
    """
    described: dict[str, Any] = plain(
        {
            tar["name"]: dict(
                query=tar["query"]["name"],
                percent=tar["query"]["value"]
                if tar["query"]["name"] == "quantiles"
                else None,
                output=None if callable(tar["output"]) else tar["output"],
                # an index with an Ellipsis or a slice, which JSON cannot write
                select=None if tar["select"] is None else repr(tar["select"]),
                weight=float(tar["weight"]),
                per_draw=tar["per_draw"],
            )
            for tar in eliobj.targets
        }
    )
    return described


def describe(eliobj: Any) -> dict[str, Any]:
    """
    Return the facts of one ``eliobj`` that the file keeps besides its results

    Parameters
    ----------
    eliobj
        Instance of the [`Elicit`][elicito.elicit.Elicit] class.

    Returns
    -------
    info :
        method, priors, targets, flow, plain settings, and the panel if one
        was fitted
    """
    info: dict[str, Any] = dict(
        version=importlib.metadata.version("elicito"),
        method=eliobj.trainer["method"],
        priors=priors(eliobj),
        targets=targets(eliobj),
        network=plain(eliobj.network),
        settings=plain({key: eliobj.settings[key] for key in PLAIN_SETTINGS}),
        fitted=hasattr(eliobj, "results"),
    )
    if hasattr(eliobj, "panel"):
        panel = eliobj.panel
        info["panel"] = plain(
            dict(
                experts=panel.experts,
                pool=panel.pool,
                tau=panel.tau,
                fit_time=panel.fit_time,
            )
        )
    return info


def tree(eliobj: Any) -> xr.DataTree:
    """
    Return the data of one ``eliobj`` as one tree

    Parameters
    ----------
    eliobj
        Instance of the [`Elicit`][elicito.elicit.Elicit] class.

    Returns
    -------
    tree :
        the results of a fit at the root; the fit of each expert in
        ``fits/{i}`` or the pooled fit in ``joint``; the facts of
        [`describe`][elicito._storage.describe] in the attrs
    """
    root = eliobj.results.copy() if hasattr(eliobj, "results") else xr.DataTree()
    if hasattr(eliobj, "panel"):
        panel = eliobj.panel
        if panel.fits is not None:
            for i, name in enumerate(panel.experts):
                root[f"fits/{i}"] = panel.fits[name].eliobj.results
        if panel.joint is not None:
            root["joint"] = panel.joint.eliobj.results
    root.attrs = {
        **root.attrs,
        "elicito_format": STORAGE_FORMAT,
        "elicito": json.dumps(describe(eliobj)),
    }
    return root


def save(
    eliobj: Any,
    name: Optional[str] = None,
    file: Optional[str] = None,
    overwrite: bool = False,
) -> None:
    """
    Save the data of the eliobj as a netCDF file

    Parameters
    ----------
    eliobj
        Instance of the [`Elicit`][elicito.elicit.Elicit] class.

    name
        Name of the saved file.
        File is saved as ./results/{method}/{name}_{seed}.nc

    file
        Path to file, with or without ``.nc``,
        e.g. file="res" (saved as res.nc) or
        file="method1/res" (saved as method1/res.nc)

    overwrite
        Whether to overwrite existing file.

    Raises
    ------
    FileExistsError
        The file exists and ``overwrite`` is ``False``.

    """
    target = path(eliobj, name, file)
    if os.path.isfile(target) and not overwrite:
        msg = f"The file '{target}' already exists. Use overwrite=True to replace it."
        raise FileExistsError(msg)

    # a bare file name has no directory
    directory = os.path.dirname(target)
    if directory:
        os.makedirs(directory, exist_ok=True)
    tree(eliobj).to_netcdf(target, mode="w", engine="h5netcdf")

    print(f"saved in: {target}")


def read(file: str) -> tuple[xr.DataTree, dict[str, Any]]:
    """
    Read the tree and the facts that [`save`][elicito._storage.save] wrote

    Parameters
    ----------
    file
        path of the saved file

    Returns
    -------
    tree :
        the data, in memory; the root attrs no longer hold the facts

    info :
        the facts of [`describe`][elicito._storage.describe]

    Raises
    ------
    ValueError
        The file is not a netCDF file of elicito 0.10 or newer, or it has
        another format than this version reads.
    """
    with open(file, "rb") as f:
        if f.read(len(HDF5_SIGNATURE)) != HDF5_SIGNATURE:
            raise ValueError(NOT_NETCDF)
    with xr.open_datatree(file, engine="h5netcdf") as opened:
        data = opened.load()
    attrs = dict(data.attrs)
    stored_format = attrs.pop("elicito_format", None)
    if stored_format is None or "elicito" not in attrs:
        raise ValueError(NOT_NETCDF)
    if stored_format != STORAGE_FORMAT:
        msg = (
            f"The file has the format {stored_format}, but this version of elicito"
            f" reads the format {STORAGE_FORMAT}. Load the file with the version of"
            " elicito that saved it, or fit the Elicit object again."
        )
        raise ValueError(msg)
    info: dict[str, Any] = json.loads(attrs.pop("elicito"))
    data.attrs = attrs
    return data, info
