"""Legend layout through the native binding and pyplot."""

import pytest

import sextant
import sextant.pyplot as plt


@pytest.fixture(autouse=True)
def fresh_state():
    plt.close("all")
    plt.ioff()
    yield
    plt.close("all")


@pytest.mark.parametrize("kind", ["cartesian", "polar", "3d"])
def test_native_legend_layout(kind):
    fig = sextant.Figure()
    v = [0, 1]
    if kind == "polar":
        ax = fig.add_subplot_polar(1, 1, 1)
        ax.plot(v, v, name="one").plot(v, v, name="two")
    elif kind == "3d":
        ax = fig.add_subplot3d(1, 1, 1)
        ax.line3d(v, v, v, name="one").line3d(v, v, v, name="two")
    else:
        ax = fig.add_subplot(1, 1, 1)
        ax.line(v, v, name="one").line(v, v, name="two")
    without = fig.render_svg()[0]
    ax.legend(entries=[{"id": ax.last_object(), "label": "chosen"}])
    assert ">chosen</text>" in fig.render_svg()[0]
    assert ax.remove_legend() is ax
    assert fig.render_svg()[0] == without
    ax.legend(entries=[])
    assert fig.render_svg()[0] == without
    ax.legend(entries=None)
    default = fig.render_svg()[0]
    ax.legend(ncols=0, title="", title_fontsize=50)
    assert fig.render_svg()[0] == default
    opts = dict(anchor=sextant.LegendAnchor.OUTSIDE_TC, title="Heading", title_color="#ff00ff", title_fontsize=22)
    ax.legend(ncols=2, **opts)
    svg = fig.render_svg()[0]
    assert ">Heading</text>" in svg and 'fill="rgb(255,0,255)"' in svg
    ax.legend(ncols=999, **opts)
    assert fig.render_svg()[0] == svg
    with pytest.raises(ValueError, match="ncols"):
        ax.legend(ncols=-1)
    assert fig.render_svg()[0] == svg
    for size in [0, -1, float('inf'), float('nan')]:
        with pytest.raises(ValueError, match='title_fontsize'):
            ax.legend(title='Bad', title_fontsize=size)
        assert fig.render_svg()[0] == svg


def test_automatic_legend_retains_named_markerless_and_zero_width_series():
    fig = sextant.Figure()
    ax = fig.add_subplot(1, 1, 1)
    ax.scatter([0], [1], marker="none", name="reference")
    first = ax.last_object()
    ax.line([0, 1], [1, 2], linewidth=0, name="zero")
    second = ax.last_object()
    before = fig.render_svg()[0]
    ax.legend()
    auto = fig.render_svg()[0]
    assert ">reference</text>" in auto and ">zero</text>" in auto
    ax.legend(entries=[dict(id=first), dict(id=second)])
    assert fig.render_svg()[0] == before
    ax.legend(entries=None)
    assert fig.render_svg()[0] == auto


def test_explicit_keys_need_visible_ink():
    fig = sextant.Figure()
    ax = fig.add_subplot(1, 1, 1)
    ax.scatter([0], [1], filled=False, edge_linewidth=0)
    before = fig.render_rgba()[0]
    ax.legend(entries=[dict(id=ax.last_object(), label="hollow")])
    assert ">hollow</text>" not in fig.render_svg()[0]
    assert (before == fig.render_rgba()[0]).all()
    ax.line([0, 1], [1, 2], alpha=0)
    invisible = [ax.last_object()]
    ax.scatter_z([0], [1], [0], filled=False, edge_linewidth=0)
    invisible.append(ax.last_object())
    ax.scatter([0], [1], marker="none", err=sextant.ErrorBar(y_box_lo=[1]),
               errorbar=dict(linewidth=0, box_line=0))
    invisible.append(ax.last_object())
    ax.legend(entries=[dict(id=i, label="invisible") for i in invisible])
    assert ">invisible</text>" not in fig.render_svg()[0]
    ax.scatter([0], [1], filled=False, edge_linewidth=1, edgecolor="red")
    ax.legend(entries=[dict(id=ax.last_object(), label="outlined")])
    assert ">outlined</text>" in fig.render_svg()[0]


@pytest.mark.parametrize("width", [0, 2])
def test_explicit_outline_and_whisker_keys(width):
    fig = sextant.Figure()
    ax = fig.add_subplot(1, 1, 1)
    clear = (1., 0., 0., 0.)
    opts = dict(edgecolor="blue", linewidth=width)
    ax.bar([0], [1], color=clear, **opts)
    ids = [ax.last_object()]
    ax.bar_stack([0], [[1], [2]], colors=[clear, clear], **opts)
    ids.append(ax.last_object())
    ax.axspan(0, 1, color=clear, **opts)
    ids.append(ax.last_object())
    ax.scatter_z([0], [1], [2], marker="none", err=sextant.ErrorBar(y_cap_lo=[1]),
                 errorbar=dict(linewidth=width))
    ids.append(ax.last_object())
    ax.legend(entries=[dict(id=i, label="outline") for i in ids])
    assert fig.render_svg()[0].count(">outline</text>") == (5 if width else 0)


@pytest.mark.parametrize("edges,width", [(False, 1), (True, 0), (True, 1)])
def test_explicit_outline_only_3d_keys(edges, width):
    fig = sextant.Figure()
    ax = fig.add_subplot3d(1, 1, 1)
    opts = dict(color=(1., 0., 0., 0.), edges=edges, edgecolor="blue", edge_linewidth=width)
    grid = ([0, 1], [0, 1], [[1, 2], [2, 1]])
    ax.bar3d("xy", *grid, **opts)
    ids = [ax.last_object()]
    ax.surface("xy", *grid, colormap=False, **opts)
    ids.append(ax.last_object())
    ax.surface_tri([0, 1, 0], [0, 0, 1], [1, 2, 1], [0, 1, 2], **opts)
    ids.append(ax.last_object())
    ax.legend(entries=[dict(id=i, label="wire") for i in ids])
    assert fig.render_svg()[0].count(">wire</text>") == (3 if edges and width else 0)


def test_native_components_and_cell_boundaries():
    fig = sextant.Figure()
    ax = fig.add_subplot(1, 2, 1)
    other = fig.add_subplot(1, 2, 2)
    other.line([0, 1], [0, 1], name="foreign")
    ax.text("note", 0, 0)
    text = ax.last_object()
    ax.stack([0, 1], [[1, 2], [2, 1]], names=["lower", "upper"], show_legend=False)
    stack = ax.last_object()
    ax.pie([1, 2], labels=["wedge", ""])
    pie = ax.last_object()
    ax.legend(entries=[dict(id=pie, component=1, label="alias"), dict(id=stack),
                       dict(id=pie, component=0, label="alias"), dict(id=stack, component=0, label="")])
    svg = fig.render_svg()[0]
    assert svg.count(">wedge</text>") == 1  # original wedge label only
    assert svg.count(">alias</text>") == svg.count(">lower</text>") == 2
    assert svg.index(">alias</text>") < svg.index(">lower</text>") < svg.index(">upper</text>")
    for bad in [dict(id=other.last_object()), dict(id=text), dict(id=pie, component=2),
                dict(id=stack, component=2), {}, dict(id=0)]:
        with pytest.raises(ValueError, match="legend"):
            ax.legend(entries=[dict(id=stack), bad])
    with pytest.raises(TypeError, match="component"):
        ax.legend(entries=[dict(id=pie, component=-1)])
    assert fig.render_svg()[0] == svg


@pytest.mark.parametrize(("loc", "anchor"), [(5, "inside_cr"), (6, "inside_cl"), (7, "inside_cr"),
                                              (8, "inside_bc"), (9, "inside_tc"), (10, "inside_c"),
                                              ("outside right center", "outside_rc")])
def test_pyplot_legend_alignment(loc, anchor):
    fig, ax = plt.subplots()
    ax.plot([0, 1], label="one")
    plt.legend(loc=loc, bbox_to_anchor=(1.1, 0.25), borderaxespad=0, ncol=2, title="Heading",
               title_color="m", title_fontsize=18)
    svg = fig.core.render_svg()[0]
    ax.core.legend(anchor=anchor, anchor_x=1.1, anchor_y=0.25, margin=0, ncols=2, title="Heading",
                   title_color=(0.75, 0, 0.75), title_fontsize=25)
    assert fig.core.render_svg()[0] == svg


def test_pyplot_point_and_validation():
    fig, ax = plt.subplots()
    ax.plot([0, 1], label="one")
    ax.plot([1, 0], label="two")
    ax.legend(loc=(0.4, 0.6), ncols=2, ncol=1)
    svg = fig.core.render_svg()[0]
    ax.core.legend(anchor="inside_bl", anchor_x=0.4, anchor_y=0.6, margin=0, ncols=2)
    assert fig.core.render_svg()[0] == svg
    with pytest.raises(ValueError, match="rectangle"):
        ax.legend(["changed"], bbox_to_anchor=(0, 0, 1, 1))
    with pytest.raises(ValueError, match="finite"):
        ax.legend(bbox_to_anchor=(float("inf"), 0))
    with pytest.raises(ValueError, match="ncols"):
        ax.legend(["changed"], ncols=-1)
    for invalid in [dict(title_color='not-a-colour'), dict(loc='not-a-location'),
                    dict(borderaxespad=float('inf')), dict(offset_y=float('nan'))]:
        with pytest.raises((ValueError, TypeError)):
            ax.legend(['changed'], **invalid)
    assert fig.core.render_svg()[0] == svg
    ax.legend(fontsize='12')
    numeric_string = fig.core.render_svg()[0]
    ax.legend(fontsize=12)
    assert fig.core.render_svg()[0] == numeric_string
