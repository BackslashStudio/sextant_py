"""sextant's derived layer as module functions (sextant.hist, hist2d, imshow), and
the 1.4.0 methods they replace: deprecated shims until 1.5.0, drawing the same."""

import warnings

import numpy as np
import pytest

import sextant

DATA = np.array([0.1, 0.4, 0.4, 0.7, 0.9, 0.9, 0.9])
X, Y = np.array([0.1, 0.5, 0.9, 0.2]), np.array([0.3, 0.6, 0.6, 0.8])
GRID = np.arange(6.0).reshape(2, 3)
CX, CY = np.linspace(0, 2, 5), np.linspace(0, 1, 4)
CZ = np.add.outer(CX, CY)


def svg(draw):
    f = sextant.Figure(width=160, height=120)
    draw(f.axes())
    return f.render_svg()[0]


def plane_svg(draw):
    # Vector: a 3D group's image need not repeat bit for bit on Apple's software renderer.
    f = sextant.Figure(width=160, height=120)
    draw(f.add_subplot3d(1, 1, 1).plane("xy", 0.0))
    return f.render_svg(vectorize=True)[0]


def shim(draw):
    """Run a deprecated method; it warns once, naming its replacement."""
    with pytest.warns(DeprecationWarning, match="1.5.0: use ") as rec:
        out = draw()
    assert len(rec) == 1 and rec[0].filename == __file__
    return out


# --- the module functions ---------------------------------------------------

def test_module_functions_return_their_target_and_add_core_kinds():
    ax = sextant.Figure().axes()
    assert sextant.hist(ax, DATA, 3, density=True, color="red") is ax
    assert sextant.hist2d(ax, X, Y, xbins=2, ybins=2) is ax
    assert sextant.imshow(ax, GRID, cmap="viridis") is ax
    assert (ax.bar_count(), ax.heatmap_count()) == (1, 2)
    p = sextant.Figure().add_subplot3d(1, 1, 1).plane("xy", 0.0)
    assert sextant.imshow(p, GRID) is p and p.heatmap_count() == 1


@pytest.mark.parametrize("plane", [False, True])
def test_imshow_converts_pixels_and_labels_only_on_input(plane):
    f = sextant.Figure()
    ax = f.add_subplot3d(1, 1, 1).plane("xy", 0) if plane else f.axes()
    sextant.imshow(ax, GRID, hint_labels=list("abcdef"))
    d = ax.heatmap_data(0)
    assert (d.nx, d.ny) == (3, 2)
    np.testing.assert_array_equal(d.data, [[0, 3], [1, 4], [2, 5]])
    assert ax.heatmap_options(0)["hint_labels"] == list("adbecf")
    ax.set_heatmap_data(0, GRID, (0, 2), (0, 3))
    np.testing.assert_array_equal(ax.heatmap_data(0).data, GRID)
    assert (ax.heatmap_data(0).nx, ax.heatmap_data(0).ny) == (2, 3)


def test_module_functions_refuse_other_targets():
    plane = sextant.Figure().add_subplot3d(1, 1, 1).plane("xy", 0.0)
    for call in (lambda: sextant.hist(plane, DATA), lambda: sextant.hist2d(plane, X, Y),
                 lambda: sextant.imshow("ax", GRID), lambda: sextant.hist(None, DATA)):
        with pytest.raises(TypeError):
            call()


def test_module_functions_check_their_options():
    ax = sextant.Figure().axes()
    with pytest.raises(TypeError, match="bogus"):
        sextant.hist(ax, DATA, bogus=1)
    with pytest.raises(TypeError, match="bogus"):
        sextant.imshow(ax, GRID, bogus=1)
    with pytest.raises(ValueError):
        sextant.hist2d(ax, X, Y[:2])
    assert (ax.bar_count(), ax.heatmap_count()) == (0, 0)


def test_hist_keeps_its_bin_width_default():
    ax = sextant.Figure().axes()
    sextant.hist(ax, DATA, 3)
    sextant.hist(ax, DATA, 3, width=0.5)
    assert ax.bar_options(0)["width"] == 1.0 and ax.bar_options(1)["width"] == 0.5


# --- the deprecated shims ---------------------------------------------------

@pytest.mark.parametrize("old, new", [
    (lambda ax: ax.hist(DATA, 3, cumulative=True, color="red"),
     lambda ax: sextant.hist(ax, DATA, 3, cumulative=True, color="red")),
    (lambda ax: ax.hist2d(X, Y, xbins=2, ybins=3, cmap="magma"),
     lambda ax: sextant.hist2d(ax, X, Y, xbins=2, ybins=3, cmap="magma")),
    (lambda ax: ax.imshow(GRID, cmap="plasma"), lambda ax: sextant.imshow(ax, GRID, cmap="plasma")),
    (lambda ax: ax.contourf(CX, CY, CZ, nlevels=4), lambda ax: ax.contour(CX, CY, CZ, nlevels=4, filled=True)),
], ids=["hist", "hist2d", "imshow", "contourf"])
def test_axes_shim_warns_and_draws_the_same(old, new):
    assert shim(lambda: svg(old)) == svg(new)


@pytest.mark.parametrize("old, new", [
    (lambda p: p.imshow(GRID), lambda p: sextant.imshow(p, GRID)),
    (lambda p: p.contourf(CX, CY, CZ), lambda p: p.contour(CX, CY, CZ, filled=True)),
], ids=["imshow", "contourf"])
def test_plane_shim_warns_and_draws_the_same(old, new):
    assert shim(lambda: plane_svg(old)) == plane_svg(new)


def test_shim_returns_self_and_an_error_filter_stops_it():
    ax = sextant.Figure().axes()
    assert shim(lambda: ax.imshow(GRID)) is ax
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        with pytest.raises(DeprecationWarning):
            ax.hist(DATA)
    assert ax.bar_count() == 0
