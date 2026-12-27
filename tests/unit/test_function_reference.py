"""
The start page of the function reference names every public function
"""

import operator
import re
from pathlib import Path

import pytest

import elicito as el
from elicito.adapter import pymc
from elicito.fit import _PLOTS, Fit, Panel

PAGE = Path(__file__).parents[2] / "docs" / "reference" / "index.md"


def public_methods(cls):
    return [name for name in vars(cls) if not name.startswith("_")]


def functions_of(module):
    return [
        name
        for name, value in vars(module).items()
        if not name.startswith("_")
        and getattr(value, "__module__", "") == module.__name__
    ]


NAMES = [
    *(f"el.{name}" for name in el.__all__),
    *(f"eliobj.{name}" for name in ("fit", "update", "save")),
    *(f"fit.{name}" for name in public_methods(Fit)),
    *(f"fit.plot.{name}" for name in _PLOTS),
    *(f"panel.{name}" for name in public_methods(Panel)),
    *(f"pymc.{name}" for name in functions_of(pymc)),
]


@pytest.mark.parametrize("name", NAMES)
def test_the_page_names_every_public_function(name):
    assert f"`{name}`" in PAGE.read_text()


def test_every_el_name_on_the_page_exists():
    names = re.findall(r"`el\.([\w.]+)`", PAGE.read_text())
    assert names
    for name in names:
        assert operator.attrgetter(name)(el) is not None
