"""Integer paint order in 2D and groups in 3D; pyplot artists keep float zorders."""

import math

import numpy as np
import pytest

import sextant
import sextant.pyplot as plt

X = np.array([0.0, 1.0, 2.0, 3.0])
Y = np.array([1.0, 3.0, 2.0, 4.0])


@pytest.fixture(autouse=True)
def fresh_state():
    plt.close("all")
    yield
    plt.close("all")


def figure():
    return sextant.Figure(width=240, height=180)


class IndexOnly:
    def __index__(self):
        return -7


@pytest.fixture(params=["axes", "polar", "plane", "3d"])
def holder(request):
    fig = figure()
    if request.param == "axes":
        ax = fig.axes()
        return ax, lambda z: ax.line(X, Y, zorder=z)
    if request.param == "polar":
        ax = fig.add_subplot_polar(1, 1, 1)
        return ax, lambda z: ax.plot(X, Y, zorder=z)
    ax = fig.add_subplot3d(1, 1, 1)
    if request.param == "plane":
        plane = ax.plane("xy", 0)
        return plane, lambda z: plane.line(X, Y, zorder=z)
    return ax, lambda z: ax.line3d(X, Y, X, zorder=z)


@pytest.mark.parametrize("value, expected", [
    (2, 2), (np.int64(-4), -4), (IndexOnly(), -7), (2.0, 2),
    (-2**31, -2**31), (2**31 - 1, 2**31 - 1),
])
def test_core_zorder_accepts_indices_and_integral_floats(holder, value, expected):
    ax, plot = holder
    plot(value)
    oid = ax.last_object()
    assert type(ax.zorder(oid)) is int and ax.zorder(oid) == expected
    assert ax.set_zorder(oid, 0) and ax.set_zorder(oid, value)
    assert type(ax.zorder(oid)) is int and ax.zorder(oid) == expected


@pytest.mark.parametrize("bad, error", [
    (2.5, TypeError), (math.nan, TypeError), (math.inf, TypeError), (True, TypeError), ("2", TypeError),
    (2**31, OverflowError), (-2**31 - 1, OverflowError), (1 << 100, OverflowError), (1e50, OverflowError),
])
def test_bad_core_zorder_does_not_change_the_graph(holder, bad, error):
    ax, plot = holder
    plot(-1)
    oid = ax.last_object()
    with pytest.raises(error):
        plot(bad)
    with pytest.raises(error):
        ax.set_zorder(oid, bad)
    assert ax.last_object() == oid and ax.zorder(oid) == -1


def test_core_zorder_options():
    ax = figure().axes()
    ax.scatter(X, Y, zorder=-1)
    opts = ax.scatter_options(0)
    assert type(opts["zorder"]) is int and opts["zorder"] == -1
    with pytest.raises(TypeError, match="zorder"):
        ax.set_scatter_options(0, zorder=2.5)
    with pytest.raises(TypeError, match="zorder"):
        ax.line(X, Y, not_an_option=1)  # the field list names zorder


def kinds(h):
    """One object of each kind a holder takes; their ids."""
    cells = np.arange(4.0).reshape(2, 2)
    ids = []
    for call in (lambda: h.line(X, Y), lambda: h.scatter(X, Y), lambda: h.scatter_z(X, Y, Y),
                 lambda: h.bar(X, Y), lambda: h.heatmap(cells, (0.0, 1.0), (0.0, 1.0)),
                 lambda: h.fill(X, Y, 0.0), lambda: h.quiver(X, Y, Y, X)):
        call()
        ids.append(h.last_object())
    return ids


def test_core_set_zorder_round_trips_on_every_2d_kind():
    ax = figure().add_subplot(1, 1, 1)
    ids = kinds(ax)
    ax.axline(1.0)
    ids.append(ax.last_object())
    ax.axspan(1.0, 2.0)
    ids.append(ax.last_object())
    for n, i in enumerate(ids):
        assert ax.zorder(i) == 0
        assert ax.set_zorder(i, 1 + n) is True
        assert ax.zorder(i) == 1 + n

    plane = figure().add_subplot3d(1, 1, 1).plane(sextant.PlaneOrientation.XY, 0.0)
    for n, i in enumerate(kinds(plane)):
        assert plane.set_zorder(i, -2 - n) is True
        assert plane.zorder(i) == -2 - n


def test_core_set_zorder_stale_ids(messages):
    ax = figure().add_subplot(1, 1, 1)
    ax.line(X, Y)
    ln = ax.last_object()
    ax.scatter(X, Y)
    sc = ax.last_object()
    ax.text("t", 0.0, 0.0)
    tx = ax.last_object()
    assert ax.remove(sc)
    messages.clear()
    assert ax.set_zorder(sc, 3) is False and len(messages) == 1
    assert ax.set_zorder(tx, 3) is False and len(messages) == 2
    assert ax.zorder(sc) is None and ax.zorder(tx) is None
    assert ax.zorder(ln) == 0


def test_core_plane_group_is_independent_of_sheet_order():
    ax = figure().add_subplot3d(1, 1, 1)
    plane = ax.plane("xy", 0, zorder=4)
    pid = ax.last_plane()
    plane.scatter(X, Y, zorder=-8)
    assert ax.zorder(pid) == 4
    assert ax.set_zorder(pid, -3) and ax.zorder(pid) == -3
    assert plane.zorder(plane.last_object()) == -8


def test_core_3d_text_overlay_order():
    fig = figure()
    ax = fig.add_subplot3d(1, 1, 1)
    ax.text("Upper", 0.5, 0.5, 0.5, zorder=2)
    text = ax.last_object()
    ax.annotate(0.5, 0.5, 0.5, "Lower", 10, 10, zorder=-1)
    assert ax.zorder(text) == 2 and ax.zorder(ax.last_object()) == -1
    svg, _ = fig.render_svg()
    assert svg.index("Lower") < svg.index("Upper")
    assert ax.set_zorder(text, -2)
    svg, _ = fig.render_svg()
    assert svg.index("Upper") < svg.index("Lower")


def test_core_3d_higher_group_covers_nearer_surface():
    fig = sextant.Figure(width=300, height=300)
    ax = fig.add_subplot3d(1, 1, 1)
    ax.set_view(0, 90).set_xlim(0, 1).set_ylim(0, 1).set_zlim(0, 1)
    edge = [0, 1]
    ax.surface("xy", edge, edge, np.full((2, 2), 0.2), color="#ff0000", shading=0, zorder=1)
    far = ax.last_object()
    ax.surface("xy", edge, edge, np.full((2, 2), 0.8), color="#0000ff", shading=0)
    assert red_pixels(fig) > 35000
    assert ax.set_zorder(far, 0)
    assert red_pixels(fig) < 500  # depth wins again in a shared group


def red_pixels(fig):
    img = fig.render_rgba()
    return int(((img[..., 0] > 240) & (img[..., 1] < 20) & (img[..., 2] < 20)).sum())


def test_core_set_zorder_changes_the_picture():
    """A red square made first, a viridis one over it: raising the red one puts it on top."""
    def render(raise_red):
        fig = figure()
        ax = fig.add_subplot(1, 1, 1)
        ax.set_xlim(0.0, 10.0)
        ax.set_ylim(0.0, 10.0)
        ax.scatter([5.0], [5.0], color="#ff0000", size=40.0, marker="square", alpha=1.0)
        red = ax.last_object()
        ax.scatter_z([5.0], [5.0], [0.0], size=40.0, marker="square", alpha=1.0, vmin=0.0, vmax=1.0)
        if raise_red:
            ax.set_zorder(red, 1)
        return red_pixels(fig)

    assert render(False) < 20 and render(True) > 500


# --- sextant.pyplot ------------------------------------------------------------------

def new_axes():
    fig, ax = plt.subplots(figsize=(3, 2))
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 10.0)
    return fig, ax


def reds(fig):
    return red_pixels(fig.core)


LINE_RED = dict(color="#ff0000", linewidth=8)


def test_pyplot_imshow_after_plot_leaves_the_line_on_top():
    """matplotlib's defaults: images 0, lines 2 (it used to be call order)."""
    fig, ax = new_axes()
    ax.plot([0, 10], [5, 5], **LINE_RED)
    ax.imshow(np.zeros((2, 2)), extent=(0, 10, 0, 10), cmap="Blues")
    assert reds(fig) > 100


def test_pyplot_bar_after_plot_leaves_the_line_on_top():
    fig, ax = new_axes()
    ax.plot([0, 10], [2, 2], **LINE_RED)
    ax.bar([5], [6], width=8, color="#0000ff")
    assert reds(fig) > 100


def test_pyplot_explicit_zorder_wins_and_none_is_the_default():
    fig, ax = new_axes()
    line = ax.plot([0, 10], [5, 5], zorder=0.5, **LINE_RED)[0]
    assert line.get_zorder() == 0.5
    ax.imshow(np.zeros((2, 2)), extent=(0, 10, 0, 10), zorder=1.0)
    assert reds(fig) < 20  # an image above a line, by explicit zorder
    fig, ax = new_axes()
    ax.plot([0, 10], [5, 5], zorder=None, **LINE_RED)
    ax.imshow(np.zeros((2, 2)), extent=(0, 10, 0, 10))
    assert reds(fig) > 100


@pytest.mark.parametrize("make, expected", [
    (lambda ax: ax.plot([0, 1], [0, 1])[0], 2.0),
    (lambda ax: ax.plot([0, 1], [0, 1], "o")[0], 2.0),
    (lambda ax: ax.scatter([0, 1], [0, 1]), 1.0),
    (lambda ax: ax.bar([0, 1], [1, 2]), 1.0),
    (lambda ax: ax.fill_between([0, 1], [0, 1], 0), 1.0),
    (lambda ax: ax.axhline(0.5), 2.0),
    (lambda ax: ax.axvspan(0.2, 0.4), 1.0),
    (lambda ax: ax.imshow(np.zeros((2, 2))), 0.0),
    (lambda ax: ax.pcolormesh(np.zeros((2, 2))), 1.0),
    (lambda ax: ax.quiver([0, 1], [0, 1], [1, 1], [1, 1]), 1.0),
])
def test_pyplot_default_zorders_are_matplotlibs(make, expected):
    fig, ax = new_axes()
    assert make(ax).get_zorder() == expected


def test_pyplot_set_zorder_changes_the_picture_and_survives_replays():
    fig, ax = new_axes()
    line = ax.plot([0, 10], [5, 5], **LINE_RED)[0]
    ax.imshow(np.zeros((2, 2)), extent=(0, 10, 0, 10), zorder=3.0)
    other = ax.axhline(9.0)
    assert reds(fig) < 20
    line.set_zorder(5.0)
    assert line.get_zorder() == 5.0 and reds(fig) > 100
    other.remove()  # replays the log
    assert line.get_zorder() == 5.0 and reds(fig) > 100


def test_pyplot_zorder_insertion_shifts_only_higher_ranks_across_twins():
    _, ax = new_axes()
    right, top = ax.twinx(), ax.twiny()
    ax.plot(X, Y)
    low = ax.core.last_object()
    right.plot(X, Y, zorder=3)
    high = right.core.last_object()
    assert ax.core.zorder(low) == 0 and right.core.zorder(high) == 1
    mid = top.scatter(X, Y, zorder=2.5)
    assert mid.get_zorder() == 2.5
    assert ax.core.zorder(low) == 0 and right.core.zorder(high) == 2
    assert top.core.zorder(top.core.last_object()) == 1
    ax.axhline(1, zorder=2.5)
    assert ax.core.zorder(ax.core.last_object()) == 1 and right.core.zorder(high) == 2
    top.cla()
    top.plot(X, Y, zorder=-1e50)
    assert ax.core.zorder(low) == 1 and right.core.zorder(high) == 3


def test_pyplot_zorder_removal_leaves_gap_and_replay_rebuilds_live_ranks():
    _, ax = new_axes()
    line, = ax.plot(X, Y, zorder=2.75)
    ax.scatter(X, Y, zorder=2)
    mid = ax.axhline(1, zorder=2.5)
    mid.remove()
    assert ax.core.line_options(0)["zorder"] == 2  # no compaction on removal
    line.set_color("red")  # ordinary replay: rebuild from the remaining floats
    assert ax.core.line_options(0)["zorder"] == 1 and line.get_zorder() == 2.75
    ax.scatter(X, Y, zorder=2.625)
    assert ax.core.line_options(0)["zorder"] == 2  # renumber the replay's new id
    ax.cla()
    ax.scatter(X, Y, zorder=1e50)
    assert ax.core.zorder(ax.core.last_object()) == 0


def test_pyplot_failed_call_does_not_insert_a_zorder():
    _, ax = new_axes()
    ax.plot(X, Y)
    oid = ax.core.last_object()
    with pytest.raises(TypeError):
        ax.scatter(X, Y, zorder=1.5, not_an_option=True)
    assert ax.core.zorder(oid) == 0


def test_pyplot_set_zorder_sets_every_part_of_a_handle():
    fig, ax = new_axes()
    ax.axhline(1, zorder=3)
    ref = ax.core.last_object()
    h = ax.plot([1, 2], [1, 2], "o-")[0]
    h.set_zorder(4.0)
    assert ax.core.line_options(0)["zorder"] == ax.core.scatter_options(0)["zorder"]
    assert ax.core.zorder(ref) == 0  # same id, now below both parts
    assert ax.core.scatter_options(0)["zorder"] == 1
    assert ax.core.line_count() == 1 and h.get_zorder() == 4.0
    with pytest.raises(ValueError):
        h.set_zorder(float("nan"))


def test_pyplot_set_zorder_keeps_a_rank_still_used_on_a_twin():
    _, ax = new_axes()
    twin = ax.twinx()
    line, = ax.plot(X, Y)
    oid = ax.core.last_object()
    twin.plot(X, Y)
    other = twin.core.last_object()
    ax.scatter(X, Y, zorder=3)
    high = ax.core.last_object()
    line.set_zorder(2.5)
    assert (twin.core.zorder(other), ax.core.zorder(oid), ax.core.zorder(high)) == (0, 1, 2)
    line.set_zorder(2)
    assert (twin.core.zorder(other), ax.core.zorder(oid), ax.core.zorder(high)) == (0, 0, 1)


def test_pyplot_marker_and_line_share_an_explicit_zorder():
    fig, ax = new_axes()
    h = ax.plot([1, 2], [1, 2], "o-", zorder=7)[0]
    assert h.get_zorder() == 7.0
    assert ax.core.zorder(ax.core.last_object()) == ax.core.line_options(0)["zorder"] == 0


def test_pyplot_nan_zorder_raises_at_the_call():
    fig, ax = new_axes()
    with pytest.raises(ValueError):
        ax.plot([0, 1], [0, 1], zorder=float("nan"))


def test_pyplot_3d_still_ignores_zorder():
    fig = plt.figure(figsize=(3, 2))
    ax = fig.add_subplot(projection="3d")
    line = ax.plot([0, 1], [0, 1], [0, 1], zorder=5)[0]
    assert ax.core.zorder(ax.core.last_object()) == 0
    line.set_zorder(3.5)
    assert line.get_zorder() == 3.5 and ax.core.zorder(ax.core.last_object()) == 0
    ax.scatter([0, 1], [0, 1], [0, 1], zorder=5)
    assert ax.core.zorder(ax.core.last_object()) == 0


def test_pyplot_3d_computed_zorder_switches_between_depth_and_groups():
    fig, ax = plt.subplots(figsize=(3, 3), subplot_kw={"projection": "3d"})
    ax.view_init(elev=90, azim=0)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_zlim(0, 1)
    line, = ax.plot([0.2, 0.8], [0.5, 0.5], [0.2, 0.2], zorder=1.5, **LINE_RED)
    oid = ax.core.last_object()
    x, y = np.meshgrid([0, 1], [0, 1])
    ax.plot_surface(x, y, np.full((2, 2), 0.8), color="blue")
    assert ax.computed_zorder is True and reds(fig) < 20
    ax.computed_zorder = False
    assert line.get_zorder() == 1.5 and ax.core.zorder(oid) == 1 and reds(fig) > 100
    ax.computed_zorder = True
    assert ax.core.zorder(oid) == 0 and reds(fig) < 20


def test_pyplot_3d_zorder_includes_text_and_survives_replay():
    ax = plt.subplot(projection="3d", computed_zorder=False)
    t = ax.text(0, 0, 0, "label", zorder=1.25)
    oid = ax.core.last_object()
    ax.scatter(X, Y, X)
    line, = ax.plot(X, Y, X)
    overlay = ax.text2D(0, 0, "title")
    assert t.get_zorder() == 1.25 and ax.core.zorder(oid) == 1
    assert line.get_zorder() == 2 and overlay.get_zorder() == 3
    assert ax.core.zorder(ax.core.last_object()) == 3
    t.set_zorder(2.5)
    assert t.get_zorder() == 2.5 and ax.core.zorder(oid) > ax.core.line3d_options(0)["zorder"]
    t.set_color("red")
    assert ax.core.line3d_options(0)["zorder"] == 1
    assert ax.core.zorder(ax.core.last_object()) == 3
    ax.computed_zorder = True
    assert ax.core.zorder(ax.core.last_object()) == 0
    ax.computed_zorder = False
    assert ax.core.zorder(ax.core.last_object()) == 3


def test_pyplot_text_zorder_is_read_back_only():
    fig, ax = new_axes()
    t = ax.text(1, 1, "hi")
    assert t.get_zorder() == 3.0
    t.set_zorder(9)
    assert t.get_zorder() == 9.0 and ax.core.text_count() == 1


def test_pyplot_set_zorder_after_a_failed_replay_rebuilds_first():
    _, ax = new_axes()
    ax.pie([1.0, 2.0])
    pie_options = ax._log[-1][2]
    (line,) = ax.plot(X, Y)
    pie_options['radius'] = 0  # inject a bad record; pie owns a copy of the input array
    with pytest.raises(ValueError, match='radius'):
        line.set_color("red")  # the replay fails at the pie, before the line is remade
    pie_options['radius'] = 1.0
    line.set_zorder(4)
    assert line.get_zorder() == 4.0
    assert ax.core.zorder(ax.core.last_object()) == 1  # pie 1 -> rank 0, line 4 -> rank 1
