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
    ax.legend()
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
