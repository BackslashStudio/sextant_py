"""A secondary edge survives artist replay without retaining Python conversions."""
import gc
import io
import threading
import weakref

import numpy as np
import pytest

import sextant.pyplot as plt


@pytest.fixture(autouse=True)
def fresh_figures():
    plt.close('all')
    yield
    plt.close('all')


def test_callback_removes_native_host():
    fig, ax = plt.subplots()

    def detach(x):
        fig.core.remove_axes(ax.core)
        return x

    with pytest.raises(ValueError, match='attached host'):
        ax.secondary_xaxis(functions=(detach, np.positive))
    with pytest.raises(ValueError, match='attached host'):
        ax.secondary_yaxis(functions=(pytest.fail, np.positive))


def test_sample_once_even_after_replay_and_export():
    fig, ax = plt.subplots()
    line, = ax.plot([1, 100], [10, 12])
    ax.set_xscale('log')
    ax.set_xlim(100, 1)
    calls = []

    class Conversion:
        def __init__(self, factor):
            self.factor = factor

        def __call__(self, values):
            calls.append((threading.get_ident(), values.copy()))
            return self.factor * values

    forward, inverse = Conversion(-2), Conversion(-.5)
    refs = weakref.ref(forward), weakref.ref(inverse)
    edge = ax.secondary_xaxis('top', functions=(forward, inverse))
    del forward, inverse
    gc.collect()
    assert all(ref() is None for ref in refs)
    assert len(calls) == 2
    assert all(t == threading.get_ident() for t, _ in calls)
    np.testing.assert_allclose(calls[0][1], np.geomspace(1, 100, 1025))
    np.testing.assert_array_equal(calls[1][1], -2 * calls[0][1])
    edge.set_xlabel('distance')
    edge.set_xticks([-2, -20, -200], ['near', 'middle', 'far'])
    edge.set_xscale('linear')
    edge.set_visible(False)
    line.set_color('green')
    assert not edge.get_visible() and edge.core.attached()
    edge.set_visible(True)
    fig.set_size_inches(7, 5)
    ax.set_xlim(500, 200)
    assert edge.core.transform().forward(250) is None
    fig.savefig(io.BytesIO(), format='png')
    ax.set_xlim(100, 1)
    line.remove()
    assert edge.get_xlabel() == 'distance' and edge.core.attached()
    assert edge.core.transform().forward(10) == pytest.approx(-20)
    fig.savefig(io.BytesIO(), format='svg')
    assert len(calls) == 2 and fig.axes == [ax]
    ax.cla()
    assert not edge.core.attached()
    with pytest.raises(ValueError, match='detached'):
        edge.set_visible(False)


@pytest.mark.parametrize('x', [True, False])
def test_default_domain_includes_datalim_widening(x):
    _, ax = plt.subplots(figsize=(9, 3) if x else (3, 9))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect('equal', adjustable='datalim')
    attach = ax.secondary_xaxis if x else ax.secondary_yaxis
    edge = attach(functions=(np.positive, np.positive))
    assert edge.core.transform().forward(-.1) == pytest.approx(-.1)
    assert edge.core.transform().forward(1.1) == pytest.approx(1.1)
    assert ax.get_xlim() == ax.get_ylim() == (0, 1)
    attach(functions=(np.positive, np.positive), domain=(0, 1))
    assert edge.core.transform().forward(-.1) is None


def test_shared_symlog_sampling_and_replacement():
    _, (a, b) = plt.subplots(1, 2, sharey=True)
    a.core.set_yscale('symlog', base=2, linthresh=2, linscale=.5)
    a.set_ylim(-4, 4)
    values = []

    def forward(x):
        values.append(x.copy())
        return x * 2

    edge = b.secondary_yaxis('right', functions=(forward, lambda v: v / 2), count=5)
    np.testing.assert_allclose(values[0], [-4, -2, 0, 2, 4])
    edge.set_ylabel('converted')
    edge.set_yscale('symlog')
    edge.set_yticks([-4, 4])
    with pytest.raises(ValueError):
        b.secondary_yaxis(functions=(np.square, np.sqrt))
    assert edge.core.transform().forward(-2) == pytest.approx(-4)
    same = b.secondary_yaxis(functions=(np.square, np.sqrt), domain=(2, 3), count=2)
    assert same is edge and same.get_ylabel() == 'converted'
    assert same.core.transform().forward(2.5) == pytest.approx(6.5)
    edge.remove()
    new = b.secondary_yaxis(functions=(np.negative, np.negative))
    assert new is not edge and not edge.core.attached()
    with pytest.raises(ValueError):
        edge.remove()
    assert new.core.attached()


@pytest.mark.parametrize('clear', ['remove', 'cla', 'native'])
def test_removed_edge_released(clear):
    _, ax = plt.subplots()
    edge = ax.secondary_xaxis(functions=(np.negative, np.negative))
    ref = weakref.ref(edge)
    if clear == 'cla':
        ax.cla()
    elif clear == 'native':
        edge.core.remove()
    else:
        edge.remove()
    del edge
    gc.collect()
    assert ref() is None


def test_reject_wrong_edges_and_twin_before_sampling():
    _, ax = plt.subplots()
    twin = ax.twinx()

    def unexpected(x):
        pytest.fail('unexpected callback')

    for method, location in [(ax.secondary_xaxis, 'bottom'), (ax.secondary_yaxis, 'right'),
                             (twin.secondary_xaxis, 'top')]:
        with pytest.raises(ValueError):
            method(location, functions=(unexpected, unexpected))
    edge = ax.secondary_xaxis(functions=(np.negative, np.negative))
    with pytest.raises(ValueError):
        ax.twiny()
    assert edge.core.attached()
