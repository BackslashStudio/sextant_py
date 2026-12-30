"""Owned native transforms and secondary edge handles."""

import gc
import threading
import weakref

import numpy as np
import pytest

import sextant as sx

T = sx.AxisTransform


def test_exact_and_table_transforms():
    temp = T.affine(1.8, 32)
    assert temp.forward(100) == 212 and temp.inverse(32) == 0
    freq = T.reciprocal(10)
    assert freq.inverse(freq.forward(-2)) == -2
    assert freq.forward(0) is freq.inverse(0) is None
    y = np.array([10., 6., 0.])
    table = T.table([1, 2, 4], y)
    y[:] = 0
    assert table.forward(3) == 3 and table.inverse(8) == 1.5
    assert table.forward(0) is table.inverse(-1) is None
    with pytest.raises(ValueError):
        T.affine(0, 1)
    with pytest.raises(ValueError):
        T.reciprocal(np.inf)
    with pytest.raises(ValueError):
        T.table([2, 1], [0, 1])


def test_handle_identity_and_detachment():
    ax = sx.Figure().axes()
    first = T.affine(2, 1)
    top = ax.secondary_xaxis(first)
    assert isinstance(top, sx.SecondaryAxis) and top.attached()
    old = top.transform()
    assert ax.secondary_xaxis(T.reciprocal(2)) is top
    assert old.forward(2) == first.forward(2) == 5 and top.transform().forward(2) == 1
    with pytest.raises(ValueError):
        ax.twiny()
    twin = ax.twinx()
    with pytest.raises(ValueError):
        ax.secondary_yaxis(first)
    with pytest.raises(ValueError):
        twin.secondary_xaxis(first)
    assert top.remove() and not top.remove() and not top.attached()
    replacement = ax.secondary_xaxis(first)
    assert replacement is not top and top.transform().inverse(2) == 1
    ax.cla()
    assert not replacement.attached()


def test_secondary_settings():
    fig = sx.Figure()
    right = fig.axes().set_ylim(1, 10).secondary_yaxis(T.affine(2, 0))
    assert right.set_title('linked').set_scale('log', base=2).set_tick_count(4) is right
    assert right.set_tick_format('%.1f').set_ticks([4, 8], ['four', 'eight']) is right
    assert right.set_style(spine={'color': '#ff0000'}, tick_length=9).set_tick_rotation(30) is right
    style = right.style()
    assert style['spine']['color'] == (1, 0, 0, 1)
    assert style['tick_length'] == 9 and style['tick_rotation'] == 30
    assert right.set_style(**style).style() == style
    assert right.title() == 'linked' and right.visible()
    assert 'four' in fig.render_svg()[0]
    assert right.set_visible(False) is right and not right.visible()
    assert 'linked' not in fig.render_svg()[0]
    with pytest.raises(TypeError):
        right.set_style(typo=True)
    with pytest.raises(ValueError):
        right.set_style(tick_length=-1)


@pytest.mark.parametrize('opts,expected', [
    ({}, [1, 4.75, 8.5, 12.25, 16]),
    ({}, [-1e308, -5e307, 0, 5e307, 1e308]),
    ({'scale': 'log', 'base': 2}, [1, 2, 4, 8, 16]),
    ({'scale': sx.Scale.SYMLOG, 'base': 2, 'linthresh': 2, 'linscale': .5}, [-4, -2, 0, 2, 4]),
])
def test_sampling_grid(opts, expected):
    seen = []

    def negate(x):
        seen.append(x.copy())
        x *= -1
        return x

    t = T.sample(negate, negate, [expected[-1], expected[0]], count=np.int64(5), **opts)
    assert len(seen) == 2
    np.testing.assert_allclose(seen[0], expected)
    np.testing.assert_allclose(seen[1], -np.array(expected))
    assert t.forward(expected[0]) == -expected[0]
    assert t.forward(np.nextafter(expected[-1], np.inf)) is None


def test_sampling_callbacks_are_synchronous_and_collectible():
    calls = []

    def forward(x):
        calls.append((threading.get_ident(), x.dtype, x.shape))
        return x**2

    def inverse(y):
        calls.append((threading.get_ident(), y.dtype, y.shape))
        return np.sqrt(y)

    refs = weakref.ref(forward), weakref.ref(inverse)
    fig = sx.Figure()
    ax = fig.axes().set_xlim(1, 3)
    top = ax.secondary_xaxis(T.sample(forward, inverse, (1, 3)))
    assert top.transform().forward(2) == 4
    del forward, inverse
    gc.collect()
    assert all(ref() is None for ref in refs)
    for width, limits in [(320, (2, 4)), (640, (0, 1)), (480, (3, 1))]:
        ax.set_xlim(*limits)
        fig.render_svg(width=width, height=300)
    assert calls == [(threading.get_ident(), np.float64, (1025,))] * 2


@pytest.mark.parametrize('domain,opts', [
    ((0, 1), {'count': 1}), ((0, 1), {'count': 2.5}), ((0, 1), {'scale': 'log'}),
    ((1, 2), {'scale': 'log', 'base': 1}), ((0, 1), {'scale': 'symlog', 'linthresh': 0}),
    ((0, 1), {'scale': 'symlog', 'linscale': np.nan}), ((1, 1), {}), ((0, np.inf), {}), ((0,), {}),
])
def test_invalid_grid(domain, opts):
    with pytest.raises((TypeError, ValueError)):
        T.sample(np.negative, np.negative, domain, **opts)


@pytest.mark.parametrize('forward,inverse', [
    (np.square, np.sqrt), (np.negative, np.positive), (lambda x: 1, np.positive),
    (np.positive, lambda y: y[:, None]), (lambda x: x * np.nan, np.positive),
    (np.positive, lambda y: y * np.nan), (lambda x: x + 1j, np.positive),
])
def test_invalid_samples(forward, inverse):
    with pytest.raises(ValueError):
        T.sample(forward, inverse, (-1, 1))


@pytest.mark.parametrize('lo,hi,shift', [(0, 1e-15, 1e-16), (1e12, 1e12 + 1, .1)])
def test_inverse_validation_resolves_small_spans(lo, hi, shift):
    with pytest.raises(ValueError, match='inverse'):
        T.sample(np.positive, lambda y: y + shift, (lo, hi))


@pytest.mark.parametrize('inverse', [False, True])
def test_masked_samples_are_undefined(inverse):
    def masked(x):
        return np.ma.array(x, mask=True)

    with pytest.raises(ValueError, match='masked'):
        T.sample(*(np.positive, masked) if inverse else (masked, np.positive), (1, 2))


@pytest.mark.parametrize('scale, sign', [('log', 1), ('symlog', 1), ('symlog', -1)])
def test_narrow_log_grid(scale, sign):
    a = sign * 1e100
    t = T.sample(np.positive, np.positive, (a, a * (1 + 1e-12)), scale=scale, count=100)
    assert t.forward(a) == a


def test_symlog_grid_does_not_underflow_within_linear_core():
    t = T.sample(np.positive, np.positive, (1e-50, 2e-50), scale='symlog', linthresh=1e300, count=5)
    assert t.forward(1.5e-50) == 1.5e-50


def test_inverse_roundoff_cannot_hide_a_large_fraction_of_the_domain():
    with pytest.raises(ValueError, match='inverse'):
        T.sample(np.positive, lambda y: y + 16, (1e16, 1e16 + 80), count=2)


@pytest.mark.parametrize('threshold, extent, linear', [(1e-100, 2e-100, 1e308), (1e-200, 1e200, 1.)])
def test_symlog_grid_avoids_intermediate_overflow(threshold, extent, linear):
    seen = []

    def record(x):
        seen.append(x)
        return x

    T.sample(record, np.positive, (-extent, extent), count=3, scale='symlog',
             linthresh=threshold, linscale=linear)
    np.testing.assert_array_equal(seen[0], [-extent, 0, extent])


@pytest.mark.parametrize('sign', [-1, 1])
def test_narrow_symlog_grid_crossing_threshold(sign):
    domain = (sign * 999999.9999995, sign * 1000000.0000005)
    t = T.sample(np.positive, np.positive, domain, scale='symlog', linthresh=1e6)
    assert t.forward(sign * 1e6) == sign * 1e6


def test_tiny_symlog_core_between_asymmetric_wings():
    def forward(x):
        np.testing.assert_allclose(x, [-2, -1 / 3, 2, 4])
        return x

    T.sample(forward, np.positive, (-2, 4), count=4, scale='symlog', base=2, linscale=1e-20)


def test_object_array_cannot_hide_complex_samples():
    with pytest.raises(ValueError, match='real vector'):
        T.sample(lambda x: np.array(list(x + 1j), dtype=object), np.positive, (0, 1), count=3)


def test_tiny_symlog_core_retains_symmetric_midpoint():
    def forward(x):
        assert x[11] == 0
        return x

    T.sample(forward, np.positive, (-2, 2), count=23, scale='symlog', linscale=1e-20)


def test_inverse_validation_on_adjacent_floats():
    with pytest.raises(ValueError, match='inverse'):
        T.sample(np.positive, lambda y: y + 4, (1e16, 1e16 + 2), count=2)


@pytest.mark.parametrize('opts', [{'scale': 'log'}, {'scale': 'symlog', 'linthresh': 1e-20}])
def test_inverse_validation_across_decades(opts):
    with pytest.raises(ValueError, match='inverse'):
        T.sample(np.positive, lambda y: y + 1e-13, (1e-20, 1), **opts)


@pytest.mark.parametrize('detail', ['style', 'state'])
def test_apply_style_keeps_conversion(detail):
    fig = sx.Figure()
    top = fig.axes().secondary_xaxis(T.affine(2, 1))
    top.set_style(tick_length=10).set_title('source').set_ticks([1, 2])
    yaml = fig.style_yaml(detail)
    dst = sx.Figure()
    edge = dst.axes().secondary_xaxis(T.reciprocal(12)).set_title('target')
    assert dst.apply_style_yaml(yaml) == []
    assert edge.style()['tick_length'] == 10
    assert edge.title() == ('source' if detail == 'state' else 'target')
    assert edge.transform().forward(3) == 4
