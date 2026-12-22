"""Volume fields, opacity curves and raster-only SVG export."""

import numpy as np
import pytest

import sextant


@pytest.fixture
def ax():
    return sextant.Figure().add_subplot3d(1, 1, 1)


X, Y, Z = [1, 0], [0, 1, 3], [1, 2, 3, 4]
FIELD = np.arange(24.).reshape(2, 3, 4)


@pytest.mark.parametrize("values", [FIELD.ravel(), np.asfortranarray(FIELD)])
def test_field_layout_and_ownership(ax, values):
    assert ax.volume(X, Y, Z, values) is ax
    d = ax.volume_data(-1)
    assert isinstance(d, sextant.VolumeData) and "values=" in repr(d)
    for coords, expected in zip((d.x, d.y, d.z), (X, Y, Z), strict=True):
        np.testing.assert_array_equal(coords, expected)
    np.testing.assert_array_equal(d.values, FIELD)
    d.values[0, 0, 0] = -1
    assert ax.volume_data(0).values[0, 0, 0] == 0


def test_replace_grid_then_update_values_only(ax):
    ax.volume(X, Y, Z, FIELD)
    data = sextant.VolumeData(Z, Y, X, FIELD.T)
    assert ax.set_volume_data(-1, data) is ax
    np.testing.assert_array_equal(ax.volume_data(0).values, FIELD.T)
    with pytest.raises(ValueError, match=r"expected .*\(4, 3, 2\)"):
        ax.set_volume_data(0, FIELD)
    assert ax.set_volume_data(0, values=FIELD.T + 1) is ax
    np.testing.assert_array_equal(ax.volume_data(0).values, FIELD.T + 1)
    ax.set_volume_data(-1, FIELD.ravel())
    d = ax.volume_data(0)
    np.testing.assert_array_equal(d.values, FIELD.reshape(4, 3, 2))
    for coords, expected in zip((d.x, d.y, d.z), (Z, Y, X), strict=True):
        np.testing.assert_array_equal(coords, expected)


def test_bad_grid_does_not_change_field(ax):
    ax.volume(X, Y, Z, FIELD)
    for bad in (FIELD.T, FIELD.reshape(6, 4), FIELD.ravel()[:-1]):
        with pytest.raises(ValueError, match="values"):
            ax.volume(X, Y, Z, bad)
        with pytest.raises(ValueError, match="values"):
            ax.set_volume_data(0, bad)
        with pytest.raises(ValueError, match="values"):
            ax.set_volume_data(0, sextant.VolumeData(X, Y, Z, bad))
    assert ax.volume_count() == 1
    np.testing.assert_array_equal(ax.volume_data(0).values, FIELD)


def test_volume_data_field_replaced_during_conversion(ax):
    ax.volume(X, Y, Z, FIELD)

    class Replaces:
        def __array__(self, dtype=None, copy=None):
            d.x = np.array(X, dtype=float)
            return np.zeros((2, 2))

        def __repr__(self):
            return "<replaced>"

    d = sextant.VolumeData(X, Y, Z, FIELD)
    d.x = Replaces()
    with pytest.raises((TypeError, ValueError), match=r"VolumeData\.x"):
        ax.set_volume_data(0, d)
    np.testing.assert_array_equal(ax.volume_data(0).values, FIELD)


def test_options_visibility_and_pick(ax):
    ax.volume(X, Y, Z, FIELD, cmap="plasma", visible=False, zorder=3, opacity_depth=0.25)
    assert ax.find_object(ax.last_object()) == (sextant.PickKind.VOLUME, 0)
    assert not ax.volume_visible(0)
    assert ax.set_volume_visible(-1, True) is ax
    assert ax.set_volume_options(-1, alpha=0.5) is ax
    opts = ax.volume_options(0)
    assert opts["visible"] and opts["cmap"] == "plasma" and opts["zorder"] == 3
    assert opts["opacity"] == [] and opts["opacity_depth"] == 0.25 and opts["alpha"] == 0.5
    with pytest.raises(IndexError):
        ax.set_volume_options(1, opacity=[])


CURVE = [(1., 0.), (1.000000001, 0.25), (12., 1.)]


@pytest.mark.parametrize("curve", [CURVE, np.asfortranarray(CURVE)])
def test_opacity_round_trip_and_reset(ax, curve):
    ax.volume(X, Y, Z, FIELD, opacity=curve)
    assert ax.volume_options(0)["opacity"] == CURVE
    ax.set_volume_options(0, opacity=[])
    assert ax.volume_options(0)["opacity"] == []
    ax.set_volume_options(0, opacity=curve)
    opts = ax.volume_options(0)
    assert opts["opacity"] == CURVE
    ax.volume(X, Y, Z, FIELD, **opts)
    assert ax.volume_options(1)["opacity"] == CURVE
    ax.set_volume_options(1, opacity=np.empty((0, 2)))
    assert ax.volume_options(1)["opacity"] == []


@pytest.mark.parametrize("bad", [None, 1., [0, 1], [(1, 0), (2,)], np.zeros((2, 3)),
                                 np.empty((0, 3)), np.zeros((1, 2, 1))])
def test_opacity_requires_pairs(ax, bad):
    expected = r"(?s)opacity.*\(n, 2\)"
    with pytest.raises(TypeError, match=expected):
        ax.volume(X, Y, Z, FIELD, opacity=bad)
    ax.volume(X, Y, Z, FIELD, opacity=CURVE)
    with pytest.raises(TypeError, match=expected):
        ax.set_volume_options(0, opacity=bad)
    assert ax.volume_options(0)["opacity"] == CURVE


@pytest.mark.parametrize("bad", [{"opacity": [(1, 0), (1, 1)]}, {"opacity": [(0, 1.5)]}, {"opacity_depth": 0}])
def test_invalid_curve_or_depth(ax, bad):
    ax.volume(X, Y, Z, FIELD, opacity=CURVE)
    with pytest.raises(ValueError, match="opacity"):
        ax.set_volume_options(0, **bad)
    assert ax.volume_options(0)["opacity"] == CURVE


def test_svg_requires_a_raster_group_for_visible_volume():
    fig = sextant.Figure(width=200, height=150)
    ax = fig.add_subplot3d(1, 1, 1).volume(X, Y, Z, FIELD, zorder=-3)
    with pytest.raises(ValueError, match="volume"):
        fig.render_svg(vectorize=(ax, -3))
    svg, report = fig.render_svg(vectorize=True, raster_res={(ax, -3): 96})
    assert "<image" in svg and not report.raster_fallback
    ax.set_volume_visible(0, False)
    svg, _ = fig.render_svg(vectorize=True)
    assert "<image" not in svg


def test_svg_cannot_fall_back_to_vectors_when_rasterization_fails(tmp_path):
    fig = sextant.Figure(width=200, height=150)
    ax = fig.add_subplot3d(1, 1, 1).volume(X, Y, Z, FIELD)
    # An oversized plane texture makes GL reject this raster group.
    ax.plane("xy", 1).heatmap(np.zeros((1, 131072)), (0, 1), (0, 3))
    path = tmp_path / "volume.svg"
    with pytest.raises(RuntimeError, match=r"GL rasterization.*volume"):
        fig.savefig(path)
    assert not path.exists()
