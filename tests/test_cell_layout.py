"""Figure-local cell lifetime, placement and grid layout."""

import numpy as np
import pytest

import sextant
import sextant.pyplot as plt
from sextant import _mpl, _sextant


@pytest.fixture(autouse=True)
def fresh_figures():
    plt.close('all')
    yield
    plt.close('all')


def test_grid_selections_and_subplot2grid():
    from sextant.gridspec import GridSpec

    fig = plt.figure()
    grid = fig.add_gridspec(2, 3, width_ratios=[2, 1, 1], height_ratios=[3, 2])
    assert isinstance(grid, GridSpec) and not fig.axes
    left = fig.add_subplot(grid[:, 0])
    top = plt.subplot(grid[0, 1:])
    assert plt.subplot2grid((2, 3), (0, 0), rowspan=2, fig=fig) is left
    assert plt.subplot2grid((2, 3), (0, 1), colspan=2) is top
    assert fig.add_subplot(grid[1:3]) is top
    assert fig.add_subplot(grid[-1, -1]) is plt.subplot(plt.GridSpec(2, 3)[-1])
    assert fig.core.col_ratios() == [2, 1, 1] and fig.core.row_ratios() == [3, 2]
    for key in (6, -7, (2, 0), (0, slice(2, 2)), slice(None, None, 2), slice(2, 4)):
        with pytest.raises(IndexError):
            grid[key]
    with pytest.raises(ValueError):
        plt.subplot2grid((2, 3), (1, 1), rowspan=2)
    other = plt.figure()
    with pytest.raises(ValueError):
        other.add_subplot(grid[1, 1])
    assert not other.axes


@pytest.mark.parametrize('detail', ['style', 'state'])
def test_relative_spacing_yaml(detail):
    fig, _ = plt.subplots(2, 2, gridspec_kw={'wspace': .8, 'hspace': .05})
    expected, _ = plt.subplots(2, 2, gridspec_kw={'wspace': .8, 'hspace': .05})
    text = fig.core.style_yaml(detail)
    fig.core.set_subplot_gaps(2, 3)
    pixels = fig.core.style_yaml(detail)
    assert fig.core.apply_style_yaml(text) == []
    for side in (540, 870):
        size = dict(width=side, height=side)
        assert np.array_equal(fig.core.render_rgba(**size), expected.core.render_rgba(**size))
        assert fig.core.render_svg(**size)[0] == expected.core.render_svg(**size)[0]
    assert fig.core.apply_style_yaml(pixels) == []
    assert fig.core.style_yaml(detail) == pixels


@pytest.mark.parametrize('how', [np.bool_(True), 1])
def test_subplots_boolean_sharing(how):
    _, axes = plt.subplots(2, 2, sharex=how)
    axes[0, 0].set_xlim(5, 10)
    assert axes[1, 1].get_xlim() == (5, 10)


def test_nested_mosaic_matches_weighted_grid_through_resize():
    fig, axes = plt.subplot_mosaic([['A', [['B', 'C'], ['D', '.']]], ['E', 'E']],
                                   width_ratios=[2, 2], height_ratios=[2, 1],
                                   gridspec_kw={'wspace': .25, 'hspace': .25})
    assert list(axes) == list('ABCDE') and len(fig.axes) == 5
    explicit = sextant.Figure()
    explicit.set_col_ratios([2, 1, 1])
    explicit.set_row_ratios([1, 1, 1])
    for (name, ax), slot in zip(axes.items(), [(1, 4), 2, 3, 5, (7, 9)], strict=True):
        ax.set_title(name)
        explicit.add_subplot(3, 3, slot).set_title(name)
    for w, h, gx, gy in [(720, 580, 50, 40), (1420, 1140, 100, 80)]:
        fig.set_size_inches(w / 100, h / 100)
        explicit.resize(w, h)
        explicit.set_subplot_gaps(gx, gy)
        assert fig.core.render_png() == explicit.render_png()
    assert fig.add_subplot(3, 3, 6) not in axes.values()  # empty, not a hidden axes


def test_mosaic_unions_distinct_subdivisions_and_keeps_empty_tracks():
    fig, axes = plt.subplot_mosaic([[[['a', 'b']]], [[['c', '.', 'd']]]])
    # Boundaries at 0, 1/3, 1/2, 2/3, 1. The hole crosses the centre.
    assert fig.core.col_ratios() == pytest.approx([1/3, 1/6, 1/6, 1/3])
    assert fig.add_subplot(2, 4, (1, 2)) is axes['a']
    assert fig.add_subplot(2, 4, (3, 4)) is axes['b']
    assert fig.add_subplot(2, 4, (6, 7)) not in axes.values()


@pytest.mark.parametrize('options', [{'gridspec_kw': {'wspace': -1}}, {'sharey': 'bad'},
                                     {'subplot_kw': {'projection': 'bad'}}])
def test_subplots_reject_before_clear_or_registration(options):
    fig, old = plt.subplots()
    with pytest.raises(ValueError):
        plt.subplots(1, 2, num=fig, clear=True, **options)
    assert fig.axes == [old]
    with pytest.raises(ValueError):
        plt.subplots(1, 2, **options)
    assert plt.gcf() is fig


def test_single_grid_selection_sharing_preflight():
    fig = plt.figure()
    grid = fig.add_gridspec(1, 2)
    a = fig.add_subplot(grid[0])
    a.set_aspect('equal', adjustable='datalim')
    with pytest.raises(ValueError, match='Datalim'):
        fig.add_subplot(grid[1], sharex=a, sharey=a)
    assert fig.axes == [a]
    with pytest.raises(ValueError, match='Datalim'):
        plt.subplot2grid((1, 2), (0, 1), sharex=a, sharey=a)
    assert fig.axes == [a]
    fig.add_subplot(grid[1], sharey=a)  # failed attempts did not link x


def test_grid_rejects_natively_detached_target_before_allocation():
    fig = plt.figure()
    a = fig.add_subplot(121)
    fig.core.remove_axes(a.core)
    with pytest.raises(ValueError, match='attached'):
        fig.subplot_mosaic('AB', per_subplot_kw={'B': {'sharex': a}})
    assert fig.axes == [a]
    fig.core.add_subplot3d(1, 2, (1, 2))  # neither slot was reserved


def test_grid_reuses_prepared_color_after_clear():
    fig, _ = plt.subplots()
    _, panels = plt.subplot_mosaic('AB', num=fig, clear=True,
                                   per_subplot_kw={'B': {'facecolor': iter([1., 0., 0.])}})
    assert panels['B'].get_facecolor() == (1., 0., 0., 1.)
    _, pair = plt.subplots(1, 2, num=fig, clear=True, subplot_kw={'facecolor': iter([0., 1., 0.])})
    assert all(ax.get_facecolor() == (0., 1., 0., 1.) for ax in pair)


def test_unstyled_batch_notifies_after_creation(monkeypatch):
    fig = plt.figure()
    fig.add_subplot(121)
    seen = []
    monkeypatch.setattr(fig, '_changed', lambda: seen.append(len(fig.axes)))
    fig.subplot_mosaic('AB')
    assert seen == [2]


def test_grid_selection_shape_is_fixed():
    grid = plt.GridSpec(2, 2)
    selection = grid[1, 0]
    for name in ('nrows', 'ncols'):
        with pytest.raises(AttributeError):
            setattr(grid, name, 3)
    assert plt.subplot(selection) is plt.subplot(223)


@pytest.mark.parametrize('horizontal', [False, True])
def test_subplot2grid_widens_numpy_indices_before_adding_spans(horizontal):
    fig = plt.figure()
    shape = (1, 240) if horizontal else (240, 1)
    loc = (0, np.int8(120)) if horizontal else (np.int8(120), 0)
    spans = {'colspan' if horizontal else 'rowspan': np.int8(30)}
    ax = plt.subplot2grid(shape, loc, fig=fig, **spans)
    assert ax is fig.add_subplot(*shape, (121, 150))


def test_subplot2grid_rejects_extra_dimension():
    with pytest.raises(ValueError):
        plt.subplot2grid((2, 3, 4), (0, 0))
    assert not plt.get_fignums()


def test_grid_selection_revalidates_changed_options():
    fig = plt.figure()
    grid = fig.add_gridspec(1, 2)
    grid.width_ratios = (1,)
    with pytest.raises(ValueError):
        fig.add_subplot(grid[0])
    assert not fig.axes and fig._grid is None


def test_ratio_only_grid_notifies_after_applying_both_dimensions(monkeypatch):
    fig, _ = plt.subplots(2, 2)
    seen = []
    monkeypatch.setattr(fig, '_changed', lambda: seen.append((fig.core.col_ratios(), fig.core.row_ratios())))
    fig.subplot_mosaic('AB;CD', width_ratios=[3, 1], height_ratios=[2, 1])
    assert seen == [([3, 1], [2, 1])]


def test_grid_sharing_preflight():
    fig = plt.figure()
    a = fig.add_subplot(121)
    a.set_aspect('equal', adjustable='datalim')
    with pytest.raises(ValueError, match='Datalim'):
        fig.subplot_mosaic('AB', sharex=True, sharey=True, width_ratios=[1, 2])
    assert fig.axes == [a] and not fig.core.col_ratios()
    with pytest.raises(ValueError, match='Datalim'):
        fig.subplot_mosaic('AB', sharex=True, per_subplot_kw={'B': {'sharey': a}})
    assert fig.axes == [a]
    # A single row shares no y axes in column mode.
    fig.subplots(1, 2, sharex=True, sharey='col')


def test_mosaic_rejected_before_clear_or_registration():
    fig, old = plt.subplots()
    bad = {'B': {'projection': 'unknown'}}
    with pytest.raises(ValueError):
        plt.subplot_mosaic('AB', num=fig, clear=True, per_subplot_kw=bad)
    assert fig.axes == [old]
    with pytest.raises(ValueError):
        plt.subplot_mosaic('AB', per_subplot_kw=bad)
    assert plt.gcf() is fig


def test_all_empty_mosaic_rejected_before_registration():
    with pytest.raises(ValueError):
        plt.subplot_mosaic('..;..', width_ratios=[2, 1])
    assert not plt.get_fignums()


def test_grid_rejections_are_atomic():
    fig = plt.figure()
    for bad in ('AA;A.', 'AB;C', [['a', [['a']]]], [['a', {'mosaic': 'BC', 'wspace': .3}]]):
        with pytest.raises(ValueError):
            fig.subplot_mosaic(bad)
    for opts in ({'width_ratios': [1]}, {'height_ratios': [1, 0]}, {'wspace': np.inf}, {'hspace': -1}):
        with pytest.raises(ValueError):
            fig.subplots(2, 2, gridspec_kw=opts)
    assert not fig.axes and fig._grid is None
    old = fig.add_subplot(2, 2, (3, 4))
    fig.core.set_col_ratios([3, 1])
    with pytest.raises(ValueError):
        plt.subplot_mosaic('XX;X.', num=fig, clear=True)
    current = plt.figure()
    with pytest.raises(ValueError):
        plt.subplot_mosaic('ABC', num=fig.number)
    assert plt.gcf() is current
    for bad in ('ABC', 'AB;CD'):
        with pytest.raises(ValueError):
            fig.subplot_mosaic(bad, width_ratios=[1] * len(bad.split(';')[0]))
    with pytest.raises(ValueError):
        fig.subplot_mosaic('AB;CC', per_subplot_kw={'C': {'projection': 'polar'}})
    with pytest.raises(ValueError):
        fig.subplot_mosaic('AB;CC', per_subplot_kw={'C': {'projection': 'unknown'}})
    assert fig.axes == [old] and fig.core.col_ratios() == [3, 1]
    assert fig.add_subplot(2, 2, (1, 2)) is not old


def test_mosaic_strings_empty_sentinel_and_mixed_projections():
    fig = plt.figure()
    axes = fig.subplot_mosaic('''
        AA
        B-
    ''', empty_sentinel='-', per_subplot_kw={'B': {'projection': 'polar'}})
    assert list(axes) == ['A', 'B'] and isinstance(axes['B'], plt.PolarAxes)
    assert fig.add_subplot(2, 2, (1, 2)) is axes['A']
    assert fig.add_subplot(2, 2, 4) not in axes.values()


@pytest.mark.parametrize(('method', 'projection'), [
    ('add_axes', None), ('add_axes3d', '3d'), ('add_axes_polar', 'polar'),
])
def test_free_cells(method, projection):
    rect = (-0.125, 0.125, 0.75, 0.75)
    moved = (0.125, -0.25, 0.625, 0.625)
    fig = sextant.Figure(width=320, height=240)
    add = getattr(fig, method)
    a = add(rect)
    b = add(list(rect))
    assert a.cell_id() != b.cell_id()
    assert a.position() == rect
    assert a.set_position(moved) is a
    assert a.cell_zorder() == b.cell_zorder() == 0
    assert a.set_cell_zorder(np.int64(-2)) is a
    assert a.cla().position() == moved
    assert a.cell_zorder() == -2
    with pytest.raises(TypeError):
        a.set_cell_zorder(1.5)
    with pytest.raises(OverflowError):
        a.set_cell_zorder(2**31)
    assert _sextant._cell_event(fig, a.cell_id(), -1).inaxes is a
    a.set_title('Free cell')
    svg, _ = fig.render_svg()
    assert 'Free cell' in svg
    assert fig.render_png().startswith(b'\x89PNG')
    assert fig.add_subplot(2, 2, (1, 2)) is fig.axes()
    for invalid in ((0, 0, 0, 1), (0, 0, 1, -1), (float('nan'), 0, 1, 1), (0, float('inf'), 1, 1)):
        with pytest.raises(ValueError):
            add(invalid)
        with pytest.raises(ValueError):
            a.set_position(invalid)
    assert a.position() == moved

    adapter = plt.figure()
    ax = adapter.add_axes(rect, projection=projection)
    bx = adapter.add_axes(rect, projection=projection)
    assert adapter.axes == [ax, bx] and adapter.gca() is bx
    assert ax is not bx and ax.position() == rect
    ax.set_cell_zorder(3)
    assert ax.cell_zorder() == 3 and bx.cell_zorder() == 0
    ax.set_position(moved)
    assert ax.position() == moved and bx.position() == rect
    grid = adapter.add_subplot(2, 2, 1)
    with pytest.raises(ValueError):
        grid.position()
    with pytest.raises(ValueError):
        grid.set_position(rect)
    ax.remove()
    assert ax.position() == moved and adapter.axes == [bx, grid]


@pytest.mark.parametrize('method', ['add_axes', 'add_axes3d', 'add_axes_polar'])
def test_native_insets(method):
    fig = sextant.Figure()
    host = getattr(fig, method)((0, 0, 1, 1))
    rect = (0.1, 0.2, 0.5, 0.6)
    children = [host.inset_axes(rect), host.inset_axes3d(rect), host.inset_axes_polar(rect)]
    host.cla()
    for child in children:
        assert child.cla().position() == rect
        assert _sextant._cell_event(fig, child.cell_id(), -1).inaxes is child
    with pytest.raises(ValueError):
        host.inset_axes((0, 0, -1, 1))
    fig.clear()
    for ax in [host, *children]:
        assert _sextant._cell_event(fig, ax.cell_id(), -1).inaxes is None
        with pytest.raises(ValueError):
            ax.inset_axes(rect)


def test_native_inset_indicators():
    fig = sextant.Figure()
    ax = fig.axes()
    box = (.6, .6, .4, .4)
    zoom = ax.inset_axes(box)
    before = ax.xlim(), ax.ylim()
    assert ax.indicate_inset((3, 4, 5, 6), zoom, color='red', linewidth=2, linestyle='dashed') is ax
    fixed = ax.last_object()
    assert ax.indicate_inset_zoom(zoom, alpha=.4, visible=False) is ax
    live = ax.last_object()
    assert live != fixed and ax.inset_indicator_count() == 2
    assert (ax.xlim(), ax.ylim()) == before
    assert not ax.inset_indicator_visible(-1)
    assert ax.remove(fixed) and ax.inset_indicator_count() == 1
    assert ax.set_inset_indicator_visible(0, True) is ax
    assert ax.inset_indicator_visible(0)
    with pytest.raises(ValueError):
        ax.indicate_inset_zoom(fig.add_axes(box))
    with pytest.raises(ValueError):
        ax.indicate_inset_zoom(sextant.Figure().axes())
    with pytest.raises(TypeError):
        ax.indicate_inset_zoom(ax.inset_axes_polar(box))
    fig.remove_axes(zoom)
    assert ax.inset_indicator_count() == 0


@pytest.mark.parametrize('visible', [False, True])
def test_indicator_numpy_visibility(visible):
    _, ax = plt.subplots()
    inset = ax.inset_axes((.5, .5, .4, .4))
    fixed = ax.indicate_inset((1, 2, 3, 4), inset, visible=np.bool_(visible))
    live = ax.indicate_inset_zoom(inset, visible=np.bool_(not visible))
    fixed.set_color('blue')  # replay both indicators
    assert fixed.get_visible() is visible
    assert live.get_visible() is not visible
    assert ax.core.inset_indicator_visible(0) is visible
    assert ax.core.inset_indicator_visible(1) is not visible


def test_indicator_replay_and_cleanup():
    fig, ax = plt.subplots()
    first = ax.inset_axes((.6, .6, .4, .4))
    second = ax.inset_axes((.1, .6, .4, .4))
    plt.sca(ax)
    line, = ax.plot([0, 10], [0, 10])
    fixed = plt.indicate_inset([1, 2, 2, 1], inset_ax=first, ec='r', lw=2, ls='--', label='omit')
    live = plt.indicate_inset_zoom(second, visible=False)
    assert fixed in ax.get_children() and ax.get_legend_handles_labels() == ([], [])
    line.set_color('green')
    assert ax.core.inset_indicator_count() == 2 and not ax.core.inset_indicator_visible(1)
    fixed.set_color('blue')
    fixed.set_linestyle(':')
    fixed.set_linewidth(3)
    fixed.set_alpha(.5)
    assert 'stroke-dasharray' in fig.core.render_svg()[0]
    first.remove()
    assert fixed not in ax.get_children() and ax.core.inset_indicator_count() == 1
    with pytest.raises(ValueError):
        fixed.set_visible(False)
    live.set_visible(True)
    line.remove()
    assert ax.core.inset_indicator_visible(0)
    live.remove()
    assert ax.core.inset_indicator_count() == 0
    replacement = ax.indicate_inset_zoom(second)
    fig.clear()
    with pytest.raises(ValueError):
        replacement.remove()
    assert ax.core.inset_indicator_count() == 0


@pytest.mark.parametrize('remove_line', [False, True])
def test_indicator_native_detach_before_replay(remove_line):
    fig, ax = plt.subplots()
    z = ax.inset_axes((.4, .4, .4, .4))
    h = ax.indicate_inset_zoom(z)
    line, = ax.plot([0, 1])
    ax.plot([1, 0])
    fig.core.remove_axes(z.core)
    if remove_line:
        line.remove()
    else:
        line.set_color('red')
    assert ax.core.line_count() == (1 if remove_line else 2)
    assert h not in ax.get_children()


def test_indicator_stale_handle():
    fig, ax = plt.subplots()
    z = ax.inset_axes((.4, .4, .4, .4))
    h = ax.indicate_inset_zoom(z)
    ax.core.remove(ax.core.last_object())
    new = ax.indicate_inset_zoom(z, color='red', linewidth=12)
    with pytest.raises(ValueError):
        h.set_visible(False)
    assert ax.core.inset_indicator_visible(0)
    new.set_color('red')
    assert ax.core.inset_indicator_count() == 1
    assert '<polygon fill="none" stroke="rgb(255,0,0)"' in fig.core.render_svg()[0]


def test_indicator_mixed_native_cleanup():
    _, ax = plt.subplots()
    z = ax.inset_axes((.6, .6, .4, .4))
    other = ax.inset_axes((.1, .2, .3, .4))
    ax.core.indicate_inset_zoom(other.core).indicate_inset_zoom(z.core)
    h = ax.indicate_inset_zoom(z)
    other.remove()
    h.set_visible(False)
    assert ax.core.inset_indicator_visible(0) and not ax.core.inset_indicator_visible(1)
    h.set_color('blue')  # replay drops the native-only entry
    h.set_visible(True)
    assert ax.core.inset_indicator_visible(0)


@pytest.mark.parametrize('field,value', [('alpha', float('nan')), ('linewidth', float('inf'))])
def test_indicator_nonfinite(field, value):
    _, ax = plt.subplots()
    z = ax.inset_axes((.6, .6, .4, .4))
    h = ax.indicate_inset_zoom(z)
    oid = ax.core.last_object()
    with pytest.raises(ValueError):
        getattr(h, 'set_' + field)(value)
    with pytest.raises(ValueError):
        ax.indicate_inset_zoom(z, **{field: value})
    assert ax.core.last_object() == oid and ax.core.inset_indicator_count() == 1


def test_nested_inset_removal():
    fig, root = plt.subplots()
    rect = (0.1, 0.1, 0.8, 0.8)
    middle = plt.inset_axes(rect, polar=True)
    view = plt.inset_axes(rect, projection='3d')
    sibling = root.inset_axes(rect)
    leaf = view.inset_axes(rect, sharex=root)
    twin = leaf.twinx()
    extra = twin.inset_axes(rect)
    twin.remove()
    assert plt.gca() is extra
    middle.cla()
    view.cla()
    root.set_xlim(1, 5)
    assert leaf.get_xlim() == (1, 5)
    extra.set_title('Nested leaf')
    event = _sextant._cell_event(fig.core, extra.cell_id(), -1)
    assert event.inaxes is extra.core
    assert 'Nested leaf' in fig.core.render_svg()[0]
    assert fig.core.render_png().startswith(b'\x89PNG')
    middle.remove()
    assert event.inaxes is None
    assert fig.axes == [root, sibling] and plt.gca() is sibling
    leaf.set_xlim(2, 8)
    assert root.get_xlim() == (1, 5)
    for ax in (middle, view, leaf, extra):
        assert _mpl.axes_for(ax.core) is None
        with pytest.raises(ValueError):
            ax.inset_axes(rect)
        with pytest.raises(ValueError):
            fig.core.remove_axes(ax.core)
    assert sibling.inset_axes(rect) is plt.gca()


def test_free_cartesian_share_and_twin_position():
    fig = plt.figure()
    grid = fig.add_subplot(1, 2, 1)
    ax = fig.add_axes((0.1, 0.2, 0.5, 0.6), sharex=grid)
    grid.set_xlim(2, 8)
    assert ax.get_xlim() == (2, 8)
    twin = ax.twinx()
    moved = (0.15, 0.25, 0.5, 0.6)
    twin.set_cell_zorder(4)
    assert ax.cell_zorder() == 4
    twin.set_position(moved)
    assert ax.position() == moved
    twin.remove()
    twin.set_position((0.2, 0.3, 0.4, 0.5))
    assert ax.position() == moved


@pytest.mark.parametrize('units', ['width', 'height'])
def test_free_quiver_uses_the_uncropped_cell(units):
    def render(scale):
        fig = plt.figure(figsize=(3.2 * scale, 2.4 * scale))
        ax = fig.add_axes((0, 1 - 2 / scale, 2 / scale, 2 / scale))
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.quiver([0.1], [0.75], [0.3], [0], scale=1, scale_units='xy',
                  width=0.02, units=units, color='#ff0000')
        rgba = fig.core.render_rgba()[:240, :320]
        return (rgba[..., 0] > 200) & (rgba[..., 1] < 50)

    reference = render(2)
    assert reference.sum() > 500
    np.testing.assert_array_equal(render(1), reference)


def test_nested_inset_quiver_units_follow_ancestors():
    assert 'inset_axes' in plt.__all__
    fig = plt.figure(figsize=(8, 6))
    half = (0, 0, 0.5, 0.5)
    root = fig.add_axes(half)
    middle = root.twinx().inset_axes(half, polar=True)
    leaf = middle.inset_axes(half)
    assert leaf._frame_px() == (100, 75)
    root.set_position((0, 0, 1, 0.5))
    twin = leaf.twinx()
    assert twin._frame_px() == (200, 75)
    middle.remove()
    root.set_position(half)
    assert leaf._frame_px() == twin._frame_px() == (200, 75)


def test_free_share_checks_native_groups_before_joining():
    fig, (a, b, c) = plt.subplots(1, 3)
    rect = (0.1, 0.1, 0.4, 0.4)
    b.core.sharex(c.core)
    b.set_aspect('equal', adjustable='datalim')
    fig.sca(a)
    before = list(fig.axes)
    with pytest.raises(ValueError, match='Datalim'):
        fig.add_axes(rect, sharex=a, sharey=b)
    a.set_aspect('equal', adjustable='datalim')
    with pytest.raises(ValueError, match='Datalim'):
        fig.add_axes(rect, sharex=a, sharey=a)
    assert fig.axes == before and fig.gca() is a
    joined = fig.add_axes(rect, sharex=a, sharey=c)
    a.set_xlim(3, 8)
    c.set_ylim(4, 9)
    assert joined.get_xlim() == (3, 8) and joined.get_ylim() == (4, 9)


@pytest.mark.parametrize('kwargs', [
    {'facecolor': 'not-a-color'},
    {'projection': 'polar', 'facecolor': (1, 0, np.nan)},
    {'projection': '3d', 'computed_zorder': np.array([True, False])},
])
def test_rejected_free_cell_preserves_pristine_export(kwargs):
    expected, _ = plt.figure().core.render_svg()
    fig = plt.figure()
    with pytest.raises((ValueError, TypeError)):
        fig.add_axes((0, 0, 1, 1), **kwargs)
    assert not fig.axes
    actual, _ = fig.core.render_svg()
    assert actual == expected


def test_failed_free_cell_setup_does_not_attach_it():
    fig = plt.figure()
    grid = fig.add_subplot(1, 2, 1)
    rect = (0.1, 0.2, 0.5, 0.6)
    shared = fig.add_axes(rect, sharey=grid)
    shared.set_aspect('equal', adjustable='datalim')
    fig.sca(grid)
    with pytest.raises(ValueError, match='Datalim'):
        fig.add_axes(rect, sharex=shared)
    shared.remove()
    shared = fig.add_axes(rect, sharex=grid)
    shared.set_aspect('equal', adjustable='datalim')
    fig.sca(grid)
    with pytest.raises(ValueError, match='Datalim'):
        fig.add_axes(rect, sharex=grid, sharey=shared)
    with pytest.raises((TypeError, ValueError), match='not-a-color'):
        fig.add_axes(rect, sharex=grid, facecolor='not-a-color')
    assert fig.axes == [shared, grid] and fig.gca() is grid


@pytest.mark.parametrize('method', ['add_subplot', 'add_subplot3d', 'add_subplot_polar'])
def test_replace_span(method):
    fig = sextant.Figure()
    old = getattr(fig, method)(2, 2, (1, 2))
    other = sextant.Figure()
    foreign = getattr(other, method)(2, 2, (1, 2))
    with pytest.raises(ValueError):
        fig.remove_axes(foreign)
    event = _sextant._cell_event(fig, old.cell_id(), 1)
    assert event.inaxes is old
    fig.remove_axes(old)
    with pytest.raises(ValueError):
        fig.add_subplot(1, 2, 1)
    new = fig.add_subplot((1, 2))
    with pytest.raises(ValueError):
        fig.remove_axes(old)
    old.cla()
    assert new.cell_id() != old.cell_id() and event.inaxes is None
    assert fig.add_subplot(2, 2, (1, 2)) is new
    fig.clear()
    assert fig.add_subplot(3, 1, 1).cell_id() not in {old.cell_id(), new.cell_id()}


@pytest.mark.parametrize('index', [0, 1])
def test_retained_shared_handle_and_replay(index):
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True)
    old, live = axes[index], axes[1 - index]
    old_line, = old.plot([1, 2], [3, 4])
    live_line, = live.plot([2, 4], [5, 6])
    old.set_xlim(3, 8)
    live.set_xlim(4, 9)
    old.set_yscale('log', base=2)
    old.set_ylim(2, 16)
    old.set_xmargin(0.2)
    fig.delaxes(old)
    assert fig.gca() is live and plt.axes_for(old.core) is None
    old_line.set_color('red')
    assert old.get_xlim() == (4, 9)
    old.set_xlim(100, 200)
    old.set_ymargin(0.7)
    live_line.set_color('blue')
    assert live.get_xlim() == (4, 9) and live.get_ylim() == (2, 16)
    assert live.get_yscale() == 'log' and live.margins() == (0.2, 0.05)
    assert old.core.line_count() == live.core.line_count() == 1
    for a, b in ((live, old), (old, live)):
        with pytest.raises(ValueError):
            a.sharex(b)
    with pytest.raises(ValueError):
        old.remove()
    new = fig.add_subplot(1, 2, index + 1)
    old.cla()
    assert new is not old and new.core.line_count() == 0


@pytest.mark.parametrize('index', [0, 1])
def test_replay_does_not_restore_limits_discarded_by_log(index):
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True)
    a, b = axes
    lines = [ax.plot([1, 2], [3, 4])[0] for ax in axes]
    b.set_xlim(-1, 10)
    a.set_xscale('log')
    a.set_ylim(10, -1)
    b.set_yscale('log')
    a.set_yscale('linear')
    axes[index].remove()
    for line, ax in zip(lines, axes, strict=True):
        limits = ax.get_xlim(), ax.get_ylim()
        line.set_color('r')
        assert (ax.get_xlim(), ax.get_ylim()) == limits
        assert ax.get_xscale() == 'log' and ax.get_yscale() == 'linear'


def test_reject_bad_share_before_reserving_a_subplot():
    fig, old = plt.subplots()
    old.remove()
    _, foreign = plt.subplots()
    for kw in ({'sharex': old}, {'sharey': foreign}):
        with pytest.raises(ValueError):
            fig.add_subplot(111, **kw)
        assert not fig.axes
    assert fig.add_subplot(111, projection='polar') is fig.axes[0]


def test_queued_event_does_not_follow_a_replaced_twin():
    fig, host = plt.subplots()
    right = host.twinx()
    event = _sextant._cell_event(fig.core, host.cell_id(), 1, right.core)
    assert _mpl.MplEvent(fig, 'motion_notify_event', event).inaxes is right
    right.remove()
    host.twinx()
    assert _mpl.MplEvent(fig, 'motion_notify_event', event).inaxes is host


def test_remove_twin_split_registry_and_replay():
    fig, host = plt.subplots()
    right, top = host.twinx(), host.twiny()
    line, = right.plot([2, 3], zorder=3.4)
    main, = host.plot([1, 2], zorder=2.5)
    event = _sextant._cell_event(fig.core, host.cell_id(), 1)
    right.remove()
    assert event.inaxes is host.core and fig.axes == [host, top]
    assert plt.axes_for(right.core) is None
    replacement = host.twinx()
    assert replacement is not right and plt.gca() is replacement
    line.set_zorder(-1.5)
    line.set_color('green')
    right.set_xlabel('detached')
    right.set_xlim(-1, 2)
    main.set_zorder(1.5)
    assert host.get_xlabel() == '' and replacement.get_xlim() == host.get_xlim() != (-1, 2)
    assert replacement.core.line_count() == 0 and right.core.line_count() == 1
    plt.delaxes()
    assert plt.gca() is top
    plt.delaxes(host)
    assert not fig.axes and plt.axes_for(top.core) is None and event.inaxes is None
    assert host.core.line_count() == 1
    with pytest.raises(ValueError):
        host.twinx()


def test_delaxes_without_current_axes_leaves_grid_unchanged():
    plt.delaxes()
    assert plt.get_fignums() == []
    fig = plt.figure()
    plt.delaxes()
    old = fig.add_subplot(121)
    plt.delaxes()
    plt.delaxes()
    assert not fig.axes
    with pytest.raises(ValueError):
        plt.delaxes(old)
    with pytest.raises(ValueError):
        fig.add_subplot(211)
    fig.add_subplot(122)
    plt.clf()
    plt.delaxes()
    ax = fig.add_subplot(211)
    assert fig.axes == [ax]
    plt.close('all')
    with pytest.raises(ValueError):
        plt.delaxes(ax)
    assert plt.get_fignums() == []


def test_clf_preserves_figure_not_grid_or_artists():
    fig, (ax, other) = plt.subplots(2, 1, height_ratios=[2, 1])
    handle = ax.imshow([[1, 2], [3, 4]])
    assert plt.gci() is handle
    number, canvas, core = fig.number, fig.canvas, fig.core
    plt.clf()
    assert plt.gcf() is fig and fig.canvas is canvas and fig.core is core and fig.number == number
    assert not fig.axes and plt.gci() is None
    assert all(plt.axes_for(a.core) is None for a in (ax, other))
    with pytest.raises(ValueError):
        plt.sci(handle)
    ax.imshow([[6, 5], [3, 4]])
    assert plt.gci() is None
    new = fig.add_subplot(1, 3, 1)
    assert new.cell_id() > other.cell_id()
    assert plt.figure(fig, clear=True) is fig and not fig.axes
    assert plt.gca() is fig.axes[0]
    foreign = plt.figure()
    with pytest.raises(ValueError):
        plt.sca(new)
    assert plt.gcf() is foreign
    with pytest.raises(ValueError):
        foreign.delaxes(fig.axes[0])


@pytest.mark.window
def test_show_after_last_removal_does_not_fill_the_empty_grid():
    fig = sextant.Figure(width=240, height=160)
    ax = fig.add_subplot(2, 2, (1, 2))
    fig.remove_axes(ax)
    fig.show(block=False)
    try:
        new = fig.add_subplot_polar((1, 2))
        assert new.cell_id() != ax.cell_id()
        fig.refresh()
    finally:
        fig.close()


@pytest.mark.window
def test_clear_open_window_keeps_connections_and_blank_export():
    fig = sextant.Figure(width=300, height=200, background='#ff0000')
    fig.suptitle('before')
    ax = fig.add_subplot(1, 2, 1)
    got = []
    fig.connect('close', got.append)
    fig.show(block=False)
    try:
        fig.clear()
        fig.refresh()
        assert fig.is_open() and not got
        rgba = fig.render_rgba()
        assert rgba.shape == (200, 300, 4) and np.all(rgba == [255, 0, 0, 255])
        fig.add_subplot(3, 1, 2).line([0, 1], [0, 1])
        fig.refresh()
        assert _sextant._cell_event(fig, ax.cell_id(), 1).inaxes is None
    finally:
        fig.close()
    fig.dispatch_events()
    assert len(got) == 1
