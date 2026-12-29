"""Figure-owned decorations, independent of axes and their replay logs."""

import numpy as np
import pytest

import sextant as sx
import sextant.pyplot as plt


@pytest.fixture(autouse=True)
def fresh_figures():
    plt.close('all')
    plt.ioff()
    yield
    plt.close('all')


@pytest.mark.parametrize('width,height', [(320, 240), (640, 400)])
def test_pixel_image_layers(width, height):
    fig = sx.Figure(background='white')
    ax = fig.add_subplot(1, 1, 1)
    ax.set_axes_style(background='black')
    x, y = 170, 120
    rgb = np.array([[[255, 0, 0], [0, 255, 0]], [[0, 0, 255], [255, 255, 255]]], np.uint8)
    fig.figimage(rgb, x, y, zorder=100)
    def pixels():
        return fig.render_rgba(width=width, height=height)[height-y-2:height-y, x:x+2, :3]
    assert not pixels().any()
    fig.figimage(rgb, x, y, origin='lower', layer='foreground', alpha=.5, zorder=-100)
    np.testing.assert_allclose(pixels(), rgb[::-1] * .5, atol=2)
    fig.set_image_options(1, origin='upper', alpha=1.)
    np.testing.assert_allclose(pixels(), rgb, atol=1)
    svg = fig.render_svg(width=width, height=height)[0]
    assert svg.count('data:image/png;base64,') == 2
    fig.set_image_visible(1, False)
    assert not pixels().any()
    assert fig.render_png(width=width, height=height).startswith(b'\x89PNG')


def test_figure_image_scalar_and_lifecycle():
    fig = sx.Figure()
    a = np.array([[1., 10., 100.]])
    fig.figimage(a, 4, 3, cmap='gray', norm='log', vmin=1, vmax=100)
    oid = fig.last_object()
    a[:] = 0
    data = fig.image_data(-1)
    assert isinstance(data, sx.FigureImageData)
    np.testing.assert_array_equal(data.data, [[1, 10, 100]])
    rgb = fig.render_rgba(width=320, height=240)[-4, 4:7, :3]
    np.testing.assert_allclose(rgb[:, 0], [0, 128, 255], atol=3)
    data.data[0, 1] = 4
    assert fig.image_data(0).data[0, 1] == 10
    fig.set_image_data(0, data)
    assert fig.image_data(0).data[0, 1] == 4
    fig.set_image_data(0, np.ones((2, 3, 4)))
    assert fig.image_data(0).data.shape == (2, 3, 4)
    fig.text(.5, .5, 'kept')
    tid = fig.last_object()
    assert tid != oid and fig.image_index(oid) == 0 and fig.text_index(oid) is None
    assert fig.remove(oid) and fig.image_count() == 0 and fig.last_object() == tid
    fig.figimage(np.ones((2, 2)))
    fig.clear()
    assert not fig.image_count() and not fig.text_count()


@pytest.mark.parametrize('detail', ['style', 'state'])
def test_figure_image_cosmetics_only(detail):
    src = sx.Figure()
    src.figimage(np.full((4, 5), 12345.), alpha=.25, layer='foreground', zorder=7)
    yaml = src.style_yaml(detail)
    assert '12345' not in yaml
    dst = sx.Figure()
    dst.apply_style_yaml(yaml)
    assert dst.image_count() == 0
    dst.figimage(np.zeros((2, 3)))
    assert dst.apply_style_yaml(yaml) == []
    opts = dst.image_options(0)
    assert opts['alpha'] == .25 and opts['zorder'] == 7 and opts['layer'] == 'foreground'
    np.testing.assert_array_equal(dst.image_data(0).data, np.zeros((2, 3)))


def test_figimage_clipped_rgba_and_masked_log():
    f = sx.Figure(background=(0, 0, 0, 0))
    rgb = np.zeros((2, 70000, 3), dtype=np.uint8)
    rgb[0, -1, 0] = 255
    f.figimage(rgb, -69999, -1, alpha=.5)
    np.testing.assert_allclose(f.render_rgba()[-1, 0], [255, 0, 0, 128], atol=1)
    a = plt.figimage([[-1., 0.]], norm='log')
    a.set_norm('log')
    assert a.get_clim() == (None, None)
    before = a.figure.core.render_rgba()
    a.set_visible(False)
    np.testing.assert_array_equal(before, a.figure.core.render_rgba())


def test_figimage_extreme_finite_ranges():
    f = sx.Figure()
    f.figimage([[-1e308, 0., 1e308]], cmap='gray')
    f.figimage([[-1e-200, 0., 1e-200]], yo=1, cmap='gray', norm=sx.ColorNorm.two_slope(0))
    np.testing.assert_allclose(f.render_rgba()[-2:, :3, 0], [[0, 128, 255]] * 2, atol=3)


def test_figimage_narrow_bounds_and_arraylike_storage():
    f = sx.Figure()
    f.figimage([[0., 10.]], vmin=0., vmax=1e-308, cmap='gray')
    hi = np.nextafter(1e300, np.inf)
    f.figimage([[1e300, hi]], yo=1, vmin=1e300, vmax=hi, norm='log', cmap='gray')
    f.figimage([[1e300, hi]], yo=2, vmin=hi, vmax=1e300, norm='log', cmap='gray')
    np.testing.assert_allclose(f.render_rgba()[-3:, :2, 0], [[255, 0], [0, 255], [0, 255]], atol=1)
    rgb = [[[255, 0, 128]]]
    d = sx.FigureImageData(rgb)
    assert d.data is rgb
    f.set_image_data(0, d)
    np.testing.assert_allclose(f.image_data(0).data, [[[1, 0, 128 / 255]]])


def test_native_figimage_masks():
    f = sx.Figure()
    f.figimage(np.ma.array([[999, 1, 2]], mask=[[True, False, False]]), cmap='gray')
    np.testing.assert_allclose(f.image_data(0).data, [[np.nan, 1, 2]])
    pixels = f.render_rgba()[-1, 1:3, 0]
    np.testing.assert_allclose(pixels, [0, 255], atol=1)
    rgb = np.ma.array([[[255, 128, 0], [0, 255, 255]]], mask=[[[0, 0, 0], [1, 0, 0]]], dtype=np.uint8)
    f.set_image_data(0, rgb)
    np.testing.assert_allclose(f.image_data(0).data, [[[1., 128 / 255, 0.], [np.nan, 1., 1.]]])


def test_figimage_mask_and_independent_layer_ranks():
    f = plt.figure()
    a = f.figimage(np.ma.array([[10, 999]], mask=[[False, True]]), zorder=.2)
    assert np.isnan(a.get_array()[0, 1])
    a.set_array(np.ma.array([[999, 1]], mask=[[True, False]]))
    assert np.isnan(a.get_array()[0, 0])
    b = f.figimage([[1.]], zorder=.75, layer='foreground')
    src = sx.Figure()
    src.figimage([[1.]], zorder=1)
    f.core.apply_style_yaml(src.style_yaml())
    assert a.get_zorder() == 1 and b.get_zorder() == .75
    f.figimage([[1.]], zorder=.5, layer='foreground')
    assert f.core.image_options(1)['zorder'] > f.core.image_options(2)['zorder']


def test_inline_image_only(monkeypatch):
    import sys
    from types import ModuleType

    shown = []
    display = ModuleType('IPython.display')
    display.display = shown.append
    monkeypatch.setitem(sys.modules, 'IPython.display', display)
    plt.figure()
    f = plt.figure()
    f.figimage([[0, 1]])
    plt._flush_inline()
    assert shown == [f.core] and not plt.get_fignums()


def test_figimage_handles():
    a = plt.figimage(np.ones((2, 2)), xo=10, yo=7, zorder=1.25)
    f = plt.gcf()
    aid = f.core.last_object()
    b = f.figimage(np.zeros((3, 2)), zorder=-.5, visible=False)
    assert not f.axes and f.images == [a, b] and a.get_offset() == (10, 7)
    assert not b.get_visible() and b.get_zorder() == -.5
    b.set_visible(True)
    b.set_zorder(3.75)
    b.set_offset((-2, 8))
    b.set_alpha(.5)
    b.set_data(np.array([[1., 10., 100.]]))
    b.set_norm('log')
    b.set_cmap('gray')
    b.set_clim(1, 100)
    assert b.get_offset() == (-2, 8) and b.get_alpha() == .5 and b.get_clim() == (1, 100)
    assert b.get_visible() and b.get_zorder() == 3.75
    src = sx.Figure()
    src.figimage(np.zeros((1, 1)), zorder=8)
    src.figimage(np.zeros((1, 1)), zorder=1)
    assert f.core.apply_style_yaml(src.style_yaml()) == []
    assert f.core.remove(aid) and f.images == [b] and b.get_zorder() == 1
    np.testing.assert_array_equal(b.get_array(), [[1, 10, 100]])
    with pytest.raises(ValueError):
        a.set_alpha(1)
    assert b in plt.findobj() and a not in plt.findobj()
    b.remove()
    assert b not in plt.findobj()
    c = f.figimage(np.ones((2, 2, 3)))
    with pytest.raises(ValueError):
        b.set_visible(False)
    f.clear()
    assert not f.images
    with pytest.raises(ValueError):
        c.set_data(np.ones((1, 1)))


def test_shared_title_bands_and_styles():
    fig = sx.Figure()
    fig.add_subplot(1, 1, 1)
    fig.suptitle('overall')
    before = fig.render_svg()[0]
    fig.supxtitle('shared-x', fontsize=30)
    fig.set_supxtitle_style(color='red')
    assert fig._shared_title(False)[1]['fontsize'] == 16.5
    only_x = fig.render_svg()[0]
    fig.supytitle('shared-y', fontsize=19)
    fig.set_supytitle_style(color='blue', fontsize=19)
    both = fig.render_svg()[0]
    assert 'shared-x' in both and 'shared-y' in both and 'overall' in both and 'rotate(-90' in both
    style, state = fig.style_yaml(), fig.style_yaml('state')
    assert 'shared-x' not in style and 'shared-y' not in style
    assert 'shared-x' in state and 'shared-y' in state
    fig.supytitle('')
    assert fig.render_svg()[0] == only_x
    fig.supxtitle('')
    assert fig.render_svg()[0] == before
    assert fig.apply_style_yaml(style) == []
    assert fig.render_svg()[0] == before
    assert fig.apply_style_yaml(state) == []
    assert fig.render_svg()[0] == both


def test_shared_title_handles():
    fig, _ = plt.subplots()
    x = fig.supxlabel('horizontal', fontsize=13, color='red')
    y = fig.supylabel('vertical', visible=False)
    assert x.get_fontsize() == pytest.approx(13) and x.get_color()[0] == 1
    assert y.get_rotation() == 90 and not y.get_visible()
    assert 'vertical' not in fig.core.render_svg()[0]
    y.set_text('updated-y')
    y.set_color('blue')
    y.set_fontsize(15)
    assert y.get_text() == 'updated-y' and 'updated-y' not in fig.core.render_svg()[0]
    y.set_visible(True)
    assert y.get_fontsize() == pytest.approx(15) and y.get_color()[2] == 1
    assert fig.supxlabel('updated-x') is x
    assert x.get_text() == 'updated-x' and x.get_fontsize() == pytest.approx(13)
    state = fig.core.style_yaml('state')
    x.set_visible(False)
    assert 'updated-x' not in fig.core.render_svg()[0]
    assert fig.core.apply_style_yaml(state) == []
    assert x.get_visible() and x.get_text() == 'updated-x'
    y.remove()
    svg = fig.core.render_svg()[0]
    assert 'updated-x' in svg and 'updated-y' not in svg
    assert fig.supylabel('replacement') is not y
    with pytest.raises(ValueError):
        y.set_text('stale')
    fig.clear()
    with pytest.raises(ValueError):
        x.set_visible(True)


def test_figure_text_identity():
    f = sx.Figure()
    assert f.last_object() == 0
    assert f.text(.1, .2, 'first') is f
    first = f.last_object()
    f.text(.3, .4, 'second', zorder=5)
    second = f.last_object()
    ax = f.add_subplot(1, 1, 1)
    ax.text('axes', 0, 0)
    assert f.last_object() == second != first
    with pytest.warns(RuntimeWarning, match='no object with id'):
        assert not f.remove(ax.last_object()) and not ax.remove(first)
    assert f.text_count() == 2 and f.text_index(second) == 1
    d = f.text_data(-1)
    assert isinstance(d, sx.FigureTextData) and (d.text, d.x, d.y) == ('second', .3, .4)
    d.text, d.x = 'edited', .6
    assert f.text_data(1).text == 'second'
    assert f.set_text_data(-1, d) is f and f.text_data(1).x == .6
    assert f.zorder(second) == 5 and f.text_index(second) == 1
    assert f.set_zorder(second, -2) and f.zorder(second) == -2
    svg = f.render_svg()[0]
    assert svg.index('>axes<') < svg.index('>edited<') < svg.index('>first<')
    assert f.set_text_visible(-1, False) is f and not f.text_visible(1)
    assert 'edited' not in f.render_svg()[0]
    assert f.remove(first)
    with pytest.warns(RuntimeWarning, match='no object with id'):
        assert not f.remove(first)
    assert f.text_index(second) == 0 and f.text_index(first) is None
    f.set_text_data(0, 'new', .5, .6).set_text_visible(0, True)
    assert f.last_object() == second and '>new<' in f.render_svg()[0]
    f.clear()
    assert f.last_object() == f.text_count() == 0
    with pytest.warns(RuntimeWarning, match='no object with id'):
        assert f.zorder(second) is None
    with pytest.raises(IndexError):
        f.text_data(-1)


def test_figure_text_validation_is_atomic():
    f = sx.Figure()
    f.text(.1, .2, 'good')
    oid = f.last_object()
    for bad in [np.inf, -np.inf, np.nan]:
        with pytest.raises(ValueError):
            f.text(bad, 0, 'bad')
        with pytest.raises(ValueError):
            f.set_text_data(0, sx.FigureTextData('bad', 0, bad))
    for opts in [dict(coords='data'), dict(arrow={}), dict(zorder=1.5)]:
        with pytest.raises(TypeError):
            f.text(.2, .3, 'bad', **opts)
    assert f.text_count() == 1 and f.last_object() == oid and f.text_data(0).text == 'good'


@pytest.mark.parametrize('width,height', [(320, 240), (640, 400)])
def test_figure_text_resize_rotation_and_edge_clip(width, height):
    f = sx.Figure()
    f.text(0, .25, 'wide text\n$x^2$', fontsize=15, rotation=90, ha='center', va='center',
           background='#ff0000', alpha=.75, pad=5)
    rgba = f.render_rgba(width=width, height=height)
    red = (rgba[..., 0] > 210) & (rgba[..., 1] < 110)
    y, x = np.nonzero(red)
    assert x.min() == 0 and x.max() < 40 and np.ptp(y) > 45
    assert abs((y.max() + y.min()) / 2 - height * .75) < 4
    assert f.render_png(width=width, height=height).startswith(b'\x89PNG')
    svg = f.render_svg(width=width, height=height)[0]
    assert 'wide text' in svg and 'rotate(-90' in svg and '<tspan' in svg


@pytest.mark.parametrize('detail', ['style', 'state'])
def test_figure_text_cosmetics_only(detail):
    src, dst = sx.Figure(), sx.Figure()
    src.text(.2, .4, 'secret', color='#ff00ff')
    yaml = src.style_yaml(detail)
    assert 'secret' not in yaml
    dst.apply_style_yaml(yaml)
    assert dst.text_count() == 0
    dst.text(.7, .8, 'destination')
    oid = dst.last_object()
    assert dst.apply_style_yaml(yaml) == []
    d = dst.text_data(0)
    assert (d.text, d.x, d.y) == ('destination', .7, .8) and dst.last_object() == oid
    assert 'rgb(255,0,255)' in dst.render_svg()[0]


def test_figtext_edits_preserve_imported_style():
    f = plt.figure()
    label = f.text(.1, .2, 'existing', rotation=15)
    src = sx.Figure()
    src.text(.5, .5, 'other', rotation=45, color='#ff00ff')
    assert f.core.apply_style_yaml(src.style_yaml()) == []
    label.set_alpha(.7)
    assert label.get_rotation() == 45 and label.get_alpha() == pytest.approx(.7)
    assert 'rgb(255,0,255)' in f.core.render_svg()[0]


def test_partial_and_invalid_text_order_import():
    f = plt.figure()
    a = f.text(.5, .5, 'first', zorder=10)
    f.text(.5, .5, 'second', zorder=20)
    src = sx.Figure()
    src.text(.5, .5, 'source', zorder=5)
    yaml = src.style_yaml()
    assert f.core.apply_style_yaml(yaml.replace('zorder: 5', 'zorder: 1.5'))
    assert a.get_zorder() == 10
    assert f.core.apply_style_yaml(yaml) == []
    f.text(.5, .5, 'later', zorder=30)
    svg = f.core.render_svg()[0]
    assert svg.index('>second<') < svg.index('>first<') < svg.index('>later<')


@pytest.mark.parametrize('direct', [False, True])
def test_figtext_imported_order(direct):
    f = plt.figure()
    a = f.text(.5, .5, 'first', zorder=1.5)
    aid = f.core.last_object()
    b = f.text(.5, .5, 'second', zorder=2.5)
    src = sx.Figure()
    src.text(.5, .5, 'a', zorder=8)
    src.text(.5, .5, 'b', zorder=-2)
    assert f.core.apply_style_yaml(src.style_yaml()) == []
    before = f.core.style_yaml()
    with pytest.raises(ValueError):
        f.text(float('nan'), 0, 'bad')
    assert f.core.style_yaml() == before
    assert a.get_zorder() == 8 and b.get_zorder() == -2
    c = f.text(.5, .5, 'middle', zorder=3)
    c.set_zorder(.5)
    svg = f.core.render_svg()[0]
    assert svg.index('>second<') < svg.index('>middle<') < svg.index('>first<')
    c.remove()
    b.set_zorder(9)
    src.set_zorder(src.last_object(), 1)
    assert f.core.apply_style_yaml(src.style_yaml()) == []
    if direct:
        assert f.core.remove(aid)
    else:
        a.remove()
    assert b.get_zorder() == 1
    f.text(.5, .5, 'later', zorder=2)
    svg = f.core.render_svg()[0]
    assert svg.index('>second<') < svg.index('>later<')


@pytest.mark.filterwarnings('error::RuntimeWarning')
def test_figtext_prunes_before_insertion():
    f = plt.figure()
    f.text(.5, .5, 'first')
    f.core.remove(f.core.last_object())
    f.text(.5, .5, 'second', zorder=2)
    f.core.clear()
    last = f.text(.5, .5, 'last', zorder=1)
    assert f.texts == [last]


def test_figtext_outline_only():
    f = plt.figure()
    t = f.text(.5, .5, 'label', bbox=dict(fill=False, edgecolor='red'))
    assert f.core.text_options(0)['background'][3] == 0
    assert f.core.text_options(0)['edgecolor'][0] == 1
    t.set_bbox(dict(fill=False, facecolor='red', edgecolor='blue'))
    assert f.core.text_options(0)['background'][3] == 0
    assert f.core.text_options(0)['edgecolor'][2] == 1


def test_figtext_handle_lifecycle():
    f = plt.figure()
    a = plt.figtext(0, .5, 'first', zorder=2.5)
    b = f.text(.5, .5, 'second', transform=f.transFigure, zorder=2.1)
    assert f.axes == [] and f.texts == [a, b] and a.figure is f and a.axes is None
    oid = f.core.last_object()
    svg = f.core.render_svg()[0]
    assert svg.index('>second<') < svg.index('>first<')
    b.set_zorder(2.6)
    svg = f.core.render_svg()[0]
    assert svg.index('>second<') > svg.index('>first<')
    a.remove()
    b.set_text('updated')
    b.set_position((.25, .75))
    b.set_visible(False)
    b.set_rotation(30)
    b.set_color('red')
    b.set_ha('center')
    b.set_va('top')
    b.set_bbox(dict(facecolor='blue'))
    b.set_alpha(.5)
    b.set_fontsize(14)
    assert not b.get_visible() and 'updated' not in f.core.render_svg()[0]
    b.set_visible(True)
    assert b.get_text() == 'updated' and b.get_position() == (.25, .75)
    assert b.get_rotation() == 30 and b.get_fontsize() == pytest.approx(14)
    assert f.core.last_object() == oid and f.texts == [b] and 'updated' in f.core.render_svg()[0]
    ax = f.add_subplot(1, 1, 1)
    with pytest.raises(ValueError):
        f.text(1, 1, 'bad', transform=ax.transData)
    line, = ax.plot([1, 2], [3, 4])
    line.set_color('blue')
    assert f.core.last_object() == oid
    plt.clf()
    assert not f.texts and f.core.last_object() == 0
    c = f.text(.3, .1, 'replacement')
    with pytest.raises(ValueError):
        b.set_text('stale')
    with pytest.raises(ValueError):
        b.remove()
    assert f.texts == [c] and c.get_text() == 'replacement'
