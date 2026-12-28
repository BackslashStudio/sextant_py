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
