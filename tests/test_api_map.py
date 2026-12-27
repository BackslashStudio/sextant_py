"""The core API maps C++ 1:1 by name: every public method of a bound class is a
member of the C++ class it wraps, and every module function a free function in
sextant:: (or a class static). Python-only names are allowlisted with their reason.

Reads the headers of the sextant the module is built from (extern/sextant, or
SEXTANT_SOURCE_DIR): skipped when testing an installed wheel.
"""

import os
import pathlib
import re

import pytest

import sextant
from sextant import _sextant

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCE = pathlib.Path(os.environ.get("SEXTANT_SOURCE_DIR") or ROOT / "extern" / "sextant")
if not SOURCE.is_absolute():
    SOURCE = ROOT / SOURCE
HEADERS = SOURCE / "include" / "sextant"

pytestmark = pytest.mark.skipif(not (HEADERS / "axes.h").exists(), reason="needs sextant's headers")

# 1.4.0 methods C++ does not have, kept as deprecated shims for 1.4.1; remove in 1.5.0.
DEPRECATED = {"hist", "hist2d", "imshow", "contourf"}

# Python-only names, by class (None: the module), each with its reason.
PYTHON_ONLY = {
    None: {
        "colormaps": "Colormap::names(), a static of a class that is a caster in Python",
        "set_repr_formats": "Jupyter's _repr_png_/_repr_svg_ choice",
    },
    "Axes": {name: "deprecated shim" for name in DEPRECATED},
    "Plane2D": {"imshow": "deprecated shim", "contourf": "deprecated shim"},
    "Figure": {},
    "Axes3D": {},
    "PolarAxes": {},
}

CLASSES = {"Figure": "figure.h", "Axes": "axes.h", "Plane2D": "axes3d.h", "Axes3D": "axes3d.h",
           "PolarAxes": "polar_axes.h"}


def strip_comments(text):
    return re.sub(r"//[^\n]*|/\*.*?\*/", "", text, flags=re.S)


def class_body(text, name):
    m = re.search(rf"\bclass\s+SEXTANT_API\s+{name}\b[^;{{]*{{", text)
    assert m, f"class {name} not found"
    depth, i = 1, m.end()
    while depth:
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        i += 1
    return text[m.end():i - 1]


def called_names(text):
    """Every identifier followed by '(': the declared functions (and, harmlessly,
    a few names from default arguments)."""
    return set(re.findall(r"\b([a-z_][a-z0-9_]*)\s*\(", text))


def cpp_members(name):
    return called_names(class_body(strip_comments((HEADERS / CLASSES[name]).read_text(encoding="utf-8")), name))


def cpp_free_functions():
    """sextant::'s free functions and every class's statics (Figure::run() is
    sextant.run())."""
    names = set()
    for h in HEADERS.glob("*.h"):
        text = strip_comments(h.read_text(encoding="utf-8"))
        names |= set(re.findall(r"(?:SEXTANT_API|static)\s+[\w:<>&*\s]+?\b([a-z_][a-z0-9_]*)\s*\(", text))
    return names


def py_functions():
    return {n for n, v in vars(_sextant).items() if not n.startswith("_") and callable(v) and not isinstance(v, type)}


def py_methods(cls):
    return {n for n in vars(cls) if not n.startswith("_")}


@pytest.mark.parametrize("name", sorted(CLASSES))
def test_class_methods_are_cpp_members(name):
    extra = py_methods(getattr(_sextant, name)) - cpp_members(name) - PYTHON_ONLY[name].keys()
    assert not extra, f"sextant.{name} has methods sextant::{name} lacks: {sorted(extra)}"


def test_all_isosurface_methods_are_bound():
    expected = {n for n in cpp_members("Axes3D") if "isosurface" in n}
    assert {"isosurface", "isosurface_tet"} <= expected
    assert expected <= py_methods(sextant.Axes3D)


def test_all_volume_methods_are_bound():
    expected = {n for n in cpp_members("Axes3D") if "volume" in n}
    assert "volume" in expected
    assert expected <= py_methods(sextant.Axes3D)


def test_module_functions_are_cpp_free_functions():
    extra = py_functions() - cpp_free_functions() - PYTHON_ONLY[None].keys()
    assert not extra, f"sextant has functions sextant:: lacks: {sorted(extra)}"


def test_derived_layer_is_module_functions():
    # The derived layer is bound where C++ has it, and exported from the package.
    derived = {"hist", "ecdf", "hist2d", "hist_hex", "box_whisker", "violin", "imshow"}
    assert derived <= cpp_free_functions()
    for n in derived:
        assert getattr(sextant, n) is getattr(_sextant, n)


@pytest.mark.parametrize("name", [None, *sorted(CLASSES)])
def test_allowlist_has_no_stale_entries(name):
    # An allowlisted name must still be bound and still be missing in C++.
    if name is None:
        bound, cpp = py_functions(), cpp_free_functions()
    else:
        bound, cpp = py_methods(getattr(_sextant, name)), cpp_members(name)
    stale = {n for n in PYTHON_ONLY[name] if n not in bound or n in cpp}
    assert not stale, f"stale allowlist entries for {name}: {sorted(stale)}"
