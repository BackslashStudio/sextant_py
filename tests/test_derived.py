"""sextant's derived layer as module functions (sextant.hist, ecdf, hist2d, hist_hex, imshow), and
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
def test_box_whisker_ids_and_statistics(plane):
    fig = sextant.Figure()
    ax = fig.add_subplot3d(1, 1, 1).plane("xy", 0) if plane else fig.axes()
    parts = sextant.box_whisker(target=ax, data=[[1, 2, 3, 4, 100], [], np.array([1, np.nan, 5])],
                                colors=['red', 'green', 'blue'], means=True, widths=.4, name='boxes')
    assert isinstance(parts, sextant.BoxWhiskerParts)
    assert repr(parts) == f'BoxWhiskerParts(boxes={parts.boxes}, outliers={parts.outliers}, means={parts.means})'
    assert [len(parts.boxes), len(parts.outliers), len(parts.means)] == [3, 1, 2]
    ids = parts.boxes + parts.outliers + parts.means
    assert [ax.find_object(i)[1] for i in ids] == list(range(6))
    assert ids[-1] == ax.last_object()
    assert np.isnan(ax.scatter_data(1).y[0])
    assert [ax.scatter_data(i).y[0] for i in [0, 2, 3, 4, 5]] == [3, 3, 100, 22, 3]
    err = ax.scatter_errorbar(0)
    assert [err.y_box_lo[0], err.y_box_hi[0], err.y_cap_lo[0], err.y_cap_hi[0]] == [1, 1, 2, 1]
    assert [ax.scatter_options(i)['name'] for i in range(6)] == ['boxes', '', '', '', '', '']
    assert all(ax.remove(i) for i in ids)
    assert ax.scatter_count() == 0


def test_box_whisker_one_sample_and_empty_groups():
    ax = sextant.Figure().axes()
    for data in ([1, 2, 2, 3, 8, 50], np.array([1, 2, 2, 3, 8, 50], dtype=np.int16)):
        parts = sextant.box_whisker(ax, data, whis_percentiles=(10, 90), orientation='horizontal')
        assert len(parts.boxes) == len(parts.outliers) == 1 and not parts.means
        np.testing.assert_array_equal(ax.scatter_data(-1).x, [1, 50])
        assert ax.scatter_data(-2).x[0] == 2.5
    for data in ([], [[], [np.nan]]):
        empty = sextant.box_whisker(ax, data, means=True)
        assert empty.boxes == empty.means == empty.outliers == []
    assert ax.scatter_count() == 4


def test_box_whisker_sequence_of_arrays():
    from collections import UserList

    ax = sextant.Figure().axes()
    groups = UserList([np.array([2]), np.array([1, 7])])
    parts = sextant.box_whisker(ax, groups, colors=['blue', 'red'])
    assert len(parts.boxes) == 2
    np.testing.assert_equal(ax.scatter_data(1).y, [4])


def test_box_whisker_array_protocol_groups_and_scalars():
    class Sample:
        def __init__(self, values):
            self.values = values

        def __array__(self, dtype=None, copy=None):
            groups[1] = [100]  # conversion must use the snapshot of the outer list
            return np.array(self.values, dtype=dtype)

    ax = sextant.Figure().axes()
    groups = [Sample([2]), Sample([1, 7])]
    parts = sextant.box_whisker(ax, groups, colors=['blue', 'red'])
    assert len(parts.boxes) == 2
    np.testing.assert_equal(ax.scatter_data(1).y, [4])
    for scalars in ([np.array(2), np.array(4)], [np.float32(1), np.int64(5)]):
        sextant.box_whisker(ax, scalars)
        np.testing.assert_equal(ax.scatter_data(-1).y, [3])


def test_box_whisker_rejects_bad_groups_and_options_before_drawing():
    ax = sextant.Figure().axes()
    for data in (1, [1, [1]], [[1], [[2]]], np.ones((2, 2))):
        with pytest.raises(TypeError):
            sextant.box_whisker(ax, data)
    with pytest.raises(TypeError, match='whiskers'):
        sextant.box_whisker(ax, [1], whiskers=True)
    for kw in (dict(colors=['red']), dict(positions=[1]), dict(whis_percentiles=(80, 10)), dict(widths=[1, 0])):
        with pytest.raises(ValueError):
            sextant.box_whisker(ax, [[1], [2]], **kw)
    assert ax.scatter_count() == 0


@pytest.mark.parametrize("plane", [False, True])
def test_violin_ids_density_and_empty_slots(plane):
    fig = sextant.Figure()
    ax = fig.add_subplot3d(1, 1, 1).plane('xy', 0) if plane else fig.axes()
    parts = sextant.violin(target=ax, data=[[1, 1, np.nan, 2, 5], [], [4], np.array([7, 7])],
                           points=5, bandwidth=.6, widths=2, orientation='horizontal', name='sample')
    assert isinstance(parts, sextant.ViolinParts)
    assert repr(parts) == f'ViolinParts(bodies={parts.bodies}, lines={parts.lines})'
    assert [ax.find_object(i)[1] for i in parts.bodies] == [0, 1, 2, 3]
    assert parts.lines == [ax.last_object()]
    assert [ax.fill_visible(i) for i in range(4)] == [True, False, False, False]
    body = ax.fill_data(0)
    np.testing.assert_equal(body.x, [1, 2, 3, 4, 5])
    # matplotlib 3.11.2 cbook.violin_stats, GaussianKDE factor .6, divided by the peak.
    radius = np.array([1, .890779077435, .490609569736, .355111875456, .385943390879])
    np.testing.assert_allclose(body.y1, 1 - radius, rtol=1e-6)
    np.testing.assert_allclose(body.y2, 1 + radius, rtol=1e-6)
    np.testing.assert_equal(ax.scatter_data(0).x, [1.5, np.nan, 4, 7])
    np.testing.assert_equal(ax.scatter_errorbar(0).x_cap_hi, [3.5, 0, 0, 0])
    assert all(ax.remove(i) for i in parts.bodies + parts.lines)
    assert ax.fill_count() == ax.scatter_count() == 0


def test_violin_single_split_and_rejected_samples():
    ax = sextant.Figure().axes()
    for data in (1, [1, [2]], [[1], [[2]]], np.ones((2, 2))):
        with pytest.raises(TypeError):
            sextant.violin(ax, data)
    for kw in (dict(colors=['red']), dict(positions=[1]), dict(bandwidth=0), dict(widths=[1, 0]), dict(points=1)):
        with pytest.raises(ValueError):
            sextant.violin(ax, [[1], [2]], **kw)
    assert ax.fill_count() == ax.scatter_count() == 0
    single = sextant.violin(ax, np.arange(3), medians=False, lines=False)
    assert len(single.bodies) == 1 and not single.lines
    parts = sextant.violin(ax, [[1, 3], [5]], colors=['blue', 'red'])
    assert len(parts.bodies) == len(parts.lines) == 2
    assert [ax.scatter_data(i).y[0] for i in range(2)] == [2, 5]


@pytest.mark.parametrize("plane", [False, True])
def test_hist_hex_flat_counts_and_filter(plane):
    fig = sextant.Figure()
    ax = fig.add_subplot3d(1, 1, 1).plane("xy", 0) if plane else fig.axes()
    opts = dict(xbins=2, ybins=None, xrange=(0, 2), yrange=(0, 1), cmap="MaGmA", name="counts")
    assert sextant.hist_hex(target=ax, x=[0, 0, 1.5, np.nan], y=[0, 0, 0.5, 1], **opts) is ax
    d = ax.heatmap_tri_data(0)
    np.testing.assert_array_equal(d.values, np.repeat([2, 0, 0, 0, 0, 0, 0, 1], 6))
    assert d.tri.shape == (32, 3)
    assert ax.heatmap_tri_options(0)["name"] == "counts"
    assert sextant.hist_hex(ax, [0], [1], cmin=2, **opts) is ax
    assert ax.heatmap_tri_count() == 1


def test_hist_hex_errors_leave_target_untouched():
    ax = sextant.Figure().axes()
    with pytest.raises(TypeError):
        sextant.hist_hex(sextant.Figure().add_subplot_polar(1, 1, 1), X, Y)
    with pytest.raises(TypeError, match="cmax"):
        sextant.hist_hex(ax, X, Y, cmax=1)
    with pytest.raises(ValueError):
        sextant.hist_hex(ax, X, Y[:-1])
    for kw in (dict(ybins=0), dict(xrange=(0, 1e-310)), dict(yrange=(-1e308, 1e308))):
        with pytest.raises(ValueError):
            sextant.hist_hex(ax, X, Y, **kw)
    assert ax.heatmap_tri_count() == 0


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
    polar = sextant.Figure().add_subplot_polar(1, 1, 1)
    for call in (lambda: sextant.ecdf(polar, DATA), lambda: sextant.hist2d(plane, X, Y),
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


@pytest.mark.parametrize("plane", [False, True])
def test_hist_edges_and_ecdf_weights(plane):
    f = sextant.Figure()
    ax = f.add_subplot3d(1, 1, 1).plane("xy", 0) if plane else f.axes()
    assert sextant.hist(ax, [0, 1, 2, np.nan, 4, 5], 0, range=(9, 1), edges=[0, 1, 3, 4],
                        weights=np.arange(12.)[::2], width=0.5) is ax
    d = ax.bar_data(0)
    np.testing.assert_array_equal(d.height, [0, 6, 8])
    np.testing.assert_array_equal(d.widths, [0.5, 1, 0.5])
    assert sextant.ecdf(ax, [3, 1, np.nan, 3, 2], weights=[1, 2, 42, 3, 2], complementary=True,
                        color="red", drawstyle="default") is ax
    line = ax.line_data(0)
    np.testing.assert_array_equal(line.x, [1, 2, 3, 3, 3])
    np.testing.assert_array_equal(line.y, [1, 0.75, 0.5, 0.375, 0])
    assert ax.line_options(0)["drawstyle"] == "steps_pre"


def test_hist_polar_wraps_and_defaults_to_one_turn():
    p = sextant.Figure().add_subplot_polar(1, 1, 1)
    assert sextant.hist(p, [-0.1, 0, 2 * np.pi], 2) is p
    np.testing.assert_allclose(p.bar_data(0).x, [np.pi / 2, 3 * np.pi / 2])
    np.testing.assert_array_equal(p.bar_data(0).height, [2, 1])
    with pytest.raises(ValueError):
        sextant.hist(p, [0], orientation="horizontal")
    assert p.bar_count() == 1


@pytest.mark.parametrize("unset", [None, np.array([])])
def test_hist_and_ecdf_unset_vectors(unset):
    ax = sextant.Figure().axes()
    sextant.hist(ax, [0, 1, 2, 3], 2, range=(0, 2), edges=unset, weights=unset)
    np.testing.assert_array_equal(ax.bar_data(0).height, [1, 2])
    assert ax.bar_data(0).widths is None
    sextant.ecdf(ax, [2, 1], weights=unset)
    np.testing.assert_array_equal(ax.line_data(0).y, [0, 0.5, 1])


def test_distribution_validation_and_empty_samples_add_nothing():
    ax = sextant.Figure().axes()
    for fn in (sextant.hist, sextant.ecdf):
        assert fn(ax, [np.nan, 1], weights=[1, np.nan]) is ax
        with pytest.raises(ValueError, match="weights"):
            fn(ax, DATA, weights=[1])
        with pytest.raises(TypeError, match="bogus"):
            fn(ax, DATA, bogus=True)
    with pytest.raises(ValueError):
        sextant.ecdf(ax, [1, 2], weights=[1, -1])
    with pytest.raises(ValueError):
        sextant.hist(ax, DATA, edges=[0, 1, 1])
    with pytest.raises(ValueError):
        sextant.hist(ax, DATA, range=(2, 2))
    assert (ax.bar_count(), ax.line_count()) == (0, 0)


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


def test_weights_take_a_number_for_one_sample():
    ax = sextant.Figure().add_subplot(1, 1, 1)
    sextant.hist(ax, [1], bins=1, weights=2.0)
    assert ax.bar_data(0).height.tolist() == [2]
    sextant.ecdf(ax, [1], weights=2.0)
    assert ax.line_data(0).y.tolist() == [0, 1]
    with pytest.raises(TypeError, match="weights"):
        sextant.ecdf(ax, [1], weights="x")
