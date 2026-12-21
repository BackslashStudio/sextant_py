"""Level surfaces on sampled grids and tetrahedral meshes."""

import numpy as np
import pytest

import sextant


@pytest.fixture
def ax():
    return sextant.Figure().add_subplot3d(1, 1, 1)


X, Y, Z = np.arange(2.), np.arange(3.), np.arange(4.)
FIELD = np.arange(24.).reshape(2, 3, 4)
POINTS = ([0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1])
VALUES = np.arange(4.)


@pytest.mark.parametrize("values", [FIELD.ravel(), np.asfortranarray(FIELD)])
def test_grid_layout_and_levels(ax, values):
    assert ax.isosurface(X, Y, Z, values, [8, 2, 8]) is ax
    d = ax.isosurface_data(-1)
    assert isinstance(d, sextant.IsosurfaceData) and "levels=" in repr(d)
    np.testing.assert_array_equal(d.values, FIELD)
    np.testing.assert_array_equal(d.levels, [2, 8])
    d.values[0, 0, 0] = -1  # read-back is independent of the stored field
    assert ax.set_isosurface_levels(0, 4.5) is ax
    d = ax.isosurface_data(0)
    np.testing.assert_array_equal(d.values, FIELD)
    np.testing.assert_array_equal(d.levels, [4.5])


def test_grid_setters(ax):
    ax.isosurface(X, Y, Z, FIELD, 1.)
    ax.set_isosurface_data(0, X, Y, Z, FIELD + 1)
    d = ax.isosurface_data(0)
    np.testing.assert_array_equal(d.levels, [1])
    np.testing.assert_array_equal(d.values, FIELD + 1)
    d.levels = 3.
    d.values = FIELD.ravel()
    ax.set_isosurface_data(-1, d)
    d = ax.isosurface_data(0)
    np.testing.assert_array_equal(d.values, FIELD)
    np.testing.assert_array_equal(d.levels, [3])
    for coords, expected in zip((d.x, d.y, d.z), (X, Y, Z), strict=True):
        np.testing.assert_array_equal(coords, expected)


def test_grid_refuses_wrong_shape_even_with_right_size(ax):
    expected = r"expected .*\(2, 3, 4\)"
    with pytest.raises(ValueError, match=expected):
        ax.isosurface(X, Y, Z, FIELD.T, 1.)
    with pytest.raises(ValueError):
        ax.isosurface(X, Y, Z, FIELD.reshape(6, 4), 1.)
    ax.isosurface(X, Y, Z, FIELD, 1.)
    with pytest.raises(ValueError, match=expected):
        ax.set_isosurface_data(0, X, Y, Z, FIELD.T)
    with pytest.raises(ValueError, match=expected):
        ax.set_isosurface_data(0, sextant.IsosurfaceData(X, Y, Z, FIELD.T, [2]))
    assert ax.isosurface_count() == 1
    np.testing.assert_array_equal(ax.isosurface_data(0).values, FIELD)


@pytest.mark.parametrize("tets", [[3, 2, 0, 1], np.array([[3, 2, 0, 1]], dtype=np.int16)])
def test_explicit_tets_and_updates(ax, tets):
    assert ax.isosurface_tet(*POINTS, VALUES, 1.5, tets) is ax
    assert ax.set_isosurface_tet_levels(-1, [2, 1]) is ax
    d = ax.isosurface_tet_data(0)
    assert isinstance(d, sextant.IsosurfaceTetData) and "tets=" in repr(d)
    np.testing.assert_array_equal(d.values, VALUES)
    np.testing.assert_array_equal(d.tets, [[3, 2, 0, 1]])
    np.testing.assert_array_equal(d.levels, [1, 2])
    ax.set_isosurface_tet_data(0, *POINTS, VALUES + 1)
    d = ax.isosurface_tet_data(0)
    np.testing.assert_array_equal(d.values, VALUES + 1)
    np.testing.assert_array_equal(d.tets, [[3, 2, 0, 1]])
    np.testing.assert_array_equal(d.levels, [1, 2])
    d.tets = [1, 0, 2, 3]
    d.levels = 2.5
    ax.set_isosurface_tet_data(0, d)
    d = ax.isosurface_tet_data(0)
    np.testing.assert_array_equal(d.tets, [[1, 0, 2, 3]])
    np.testing.assert_array_equal(d.levels, [2.5])
    for coords, expected in zip((d.x, d.y, d.z), POINTS, strict=True):
        np.testing.assert_array_equal(coords, expected)


def test_delaunay_tets_round_trip(ax):
    ax.isosurface_tet(*POINTS, VALUES, [1., 2.], tets=None)
    d = ax.isosurface_tet_data(0)
    assert d.tets.dtype == np.uint32 and d.tets.shape == (1, 4)
    np.testing.assert_array_equal(np.sort(d.tets[0]), [0, 1, 2, 3])
    ax.set_isosurface_tet_data(0, d).set_isosurface_tet_levels(0, 0.5)
    np.testing.assert_array_equal(ax.isosurface_tet_data(0).tets, d.tets)
    # Adding a point inside the tetrahedron forces a new triangulation.
    ax.set_isosurface_tet_data(0, *([*v, 0.2] for v in POINTS), np.arange(5.))
    updated = ax.isosurface_tet_data(0)
    assert updated.tets.shape == (4, 4)
    np.testing.assert_array_equal(updated.levels, [0.5])


@pytest.mark.parametrize("tets, error", [([0., 1., 2., 3.], TypeError), ([[0, 1], [2, 3]], ValueError),
                                         ([0, 1, 2, -1], ValueError), ([0, 1, 2, 2**32], ValueError),
                                         ([0, 1, 2, 4], ValueError), ([0, 1, 2], ValueError)])
def test_bad_tets(ax, tets, error):
    with pytest.raises(error):
        ax.isosurface_tet(*POINTS, VALUES, 1., tets=tets)
    assert ax.isosurface_tet_count() == 0


@pytest.mark.parametrize("kind, args", [("isosurface", (X, Y, Z, FIELD)), ("isosurface_tet", (*POINTS, VALUES))])
def test_options_visibility_pick_and_invalid_levels(ax, kind, args):
    plot = getattr(ax, kind)
    with pytest.raises(TypeError):
        plot(*args, [[1.]])
    plot(*args, 1., colormap=True, cmap="plasma", visible=False, zorder=3)
    assert ax.find_object(ax.last_object()) == (kind, 0)
    assert not getattr(ax, f"{kind}_visible")(0)
    assert getattr(ax, f"set_{kind}_visible")(-1, True) is ax
    assert getattr(ax, f"set_{kind}_options")(0, alpha=0.5, shading=0.) is ax
    opts = getattr(ax, f"{kind}_options")(0)
    assert opts["visible"] and opts["colormap"] and opts["cmap"] == "plasma"
    assert opts["alpha"] == 0.5 and opts["shading"] == 0. and opts["zorder"] == 3
    levels = getattr(ax, f"set_{kind}_levels")
    with pytest.raises(IndexError):
        levels(1, 1.)
    for bad in ([], np.nan):
        with pytest.raises(ValueError):
            levels(0, bad)
    np.testing.assert_array_equal(getattr(ax, f"{kind}_data")(0).levels, [1.])


def test_sphere_png():
    fig = sextant.Figure(width=300, height=300)
    ax = fig.add_subplot3d(1, 1, 1).set_axis_visible(False)
    t = np.linspace(-1, 1, 13)
    x, y, z = np.meshgrid(t, t, t, indexing="ij")
    ax.isosurface(t, t, t, x*x + y*y + z*z, 0.64, color="#ff0000", shading=0.)
    png = fig.render_png()
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    # render_rgba is the pixel buffer render_png encodes.
    img = fig.render_rgba()
    red = (img[..., 0] > 200) & (img[..., 1] < 40) & (img[..., 2] < 40)
    assert red[140:160, 140:160].all() and not red[:30, :30].any()
    ax.set_isosurface_levels(0, 4.)  # outside the field
    assert fig.render_png() != png
