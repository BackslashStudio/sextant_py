"""Axes3D and Plane2D: plotting, planes, camera, read-back and updates."""

import numpy as np
import pytest

import sextant
from sextant import PlaneOrientation, Projection


@pytest.fixture
def fig():
    return sextant.Figure(width=240, height=180)


@pytest.fixture
def ax(fig):
    return fig.add_subplot3d(1, 1, 1)


U, V = np.arange(3.0), np.arange(2.0)
H = np.arange(6.0).reshape(3, 2) + 1  # (len(U), len(V))


# --- plotting ----------------------------------------------------------------

def test_every_kind(ax):
    x = np.array([0.0, 1.0, 0.0, 1.0])
    y = np.array([0.0, 0.0, 1.0, 1.0])
    (ax.bar3d("xy", U, V, H)
       .surface("yz", U, V, H)
       .surface_tri(x, y, x + y, [[0, 1, 2], [1, 3, 2]])
       .surface_tri(x, y, x * y, orient="xy", colors=x)
       .scatter3d(x, y, x, colors=y)
       .line3d(x, y, x))
    assert (ax.bar3d_count(), ax.surface_count(), ax.surface_tri_count(),
            ax.scatter3d_count(), ax.line3d_count()) == (1, 1, 2, 1, 1)


def test_heights_flat_or_u_by_v(ax):
    ax.bar3d("xy", U, V, H.ravel())
    ax.bar3d("xy", U, V, H)
    np.testing.assert_array_equal(ax.bar3d_data(0).heights, ax.bar3d_data(1).heights)
    with pytest.raises(ValueError, match=r"expected \(len\(u\), len\(v\)\) = \(3, 2\)"):
        ax.bar3d("xy", U, V, H.T)  # right length, wrong layout
    with pytest.raises(ValueError, match=r"bottoms"):
        ax.bar3d("xy", U, V, H, bottoms=np.zeros((2, 3)))


def test_surface_tri_needs_exactly_one_topology(ax):
    x, y, z = [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]
    with pytest.raises(TypeError, match="exactly one"):
        ax.surface_tri(x, y, z)
    with pytest.raises(TypeError, match="exactly one"):
        ax.surface_tri(x, y, z, [0, 1, 2], orient="xy")
    with pytest.raises(TypeError, match="integers"):
        ax.surface_tri(x, y, z, [0.0, 1.0, 2.0])
    with pytest.raises(ValueError, match="negative"):
        ax.surface_tri(x, y, z, [0, -1, 2])


@pytest.mark.parametrize("dtype", [np.int8, np.int32, np.int64, np.uint16, np.uint64])
def test_triangle_index_dtypes(ax, dtype):
    ax.surface_tri([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 2.0], np.array([[0, 1, 2]], dtype=dtype))
    tri = ax.surface_tri_data(0).tri
    assert tri.dtype == np.uint32 and tri.shape == (1, 3)


def test_errorbar3d(ax):
    x = np.arange(4.0)
    ax.scatter3d(x, x, x, err=sextant.ErrorBar3D(z_cap_lo=np.full(4, 0.2), x_box_hi=np.ones(4)))
    ax.line3d(x, x, x, colors=x, err=sextant.ErrorBar3D(y_cap_hi=np.ones(4)))
    with pytest.raises(ValueError):
        ax.scatter3d(x, x, x, err=sextant.ErrorBar3D(z_cap_lo=[1.0]))


def test_2d_and_3d_share_a_grid(fig):
    a2 = fig.add_subplot(1, 2, 1)
    a3 = fig.add_subplot3d(1, 2, 2)
    assert isinstance(a2, sextant.Axes) and isinstance(a3, sextant.Axes3D)
    assert fig.add_subplot3d(2) is a3
    with pytest.raises(ValueError):
        fig.add_subplot3d(1)  # holds the 2D axes


# --- planes --------------------------------------------------------------------

def test_plane_is_one_object(ax):
    p = ax.plane("zx", 0.5, alpha=0.8)
    assert ax.plane_count() == 1
    assert ax.plane_at(0) is p and ax.plane_at(-1) is p
    assert p.orientation() is PlaneOrientation.ZX and p.orientation() == "zx"
    assert p.offset() == 0.5
    p.set_offset(1.5).set_alpha(0.5)
    assert p.offset() == 1.5
    with pytest.raises(IndexError):
        ax.plane_at(1)


def test_plane_carries_the_2d_kinds(ax):
    p = ax.plane(PlaneOrientation.XY, 0.0)
    x = np.arange(3.0)
    (p.line(x, x).scatter(x, x).scatter_z(x, x, x).bar(x, x + 1)
      .heatmap(np.ones((2, 2)), (0, 1), (0, 1)))
    sextant.imshow(p, np.eye(2))
    assert (p.line_count(), p.scatter_count(), p.scatter_z_count(),
            p.bar_count(), p.heatmap_count()) == (1, 1, 1, 1, 2)
    p.set_line_data(0, [0, 1], [5, 6])
    np.testing.assert_array_equal(p.line_data(0).y, [5, 6])
    p.cla()
    assert p.line_count() == 0


def test_plane_keeps_its_figure_alive():
    p = sextant.Figure(width=64, height=48).add_subplot3d(1, 1, 1).plane("xy", 0)
    p.line([0.0, 1.0], [0.0, 1.0])
    assert p.line_count() == 1


# --- camera, box and decoration ---------------------------------------------------

def test_camera_round_trip(ax):
    ax.set_view(10, 20).set_projection("perspective").set_fov(60)
    cam = ax.camera()
    assert cam["azimuth"] == 10 and cam["elevation"] == 20 and cam["fov"] == 60
    assert cam["projection"] is Projection.PERSPECTIVE
    ax.set_camera(azimuth=0, target=(0.1, 0, 0), zoom=2)
    assert ax.camera()["target"] == (0.1, 0.0, 0.0) and ax.camera()["projection"] == "orthographic"
    ax.set_camera(**cam)
    assert ax.camera() == cam
    ax.set_default_camera(elevation=45)
    ax.set_view(0, 200)
    assert ax.camera()["elevation"] == 89  # clamped


def test_auto_limits(ax):
    ax.line3d([0, 10], [0, 20], [0, 30]).set_xlim(1, 2).set_ylim(3, 4).set_zlim(5, 6)
    assert ax.set_xlim_auto() is ax
    assert ax.xlim() == (-0.5, 10.5) and ax.ylim() == (3, 4) and ax.zlim() == (5, 6)
    assert ax.set_ylim_auto() is ax
    assert ax.ylim() == (-1, 21) and ax.zlim() == (5, 6)
    assert ax.set_zlim_auto() is ax
    ax.line3d([10, 20], [20, 40], [30, 60])
    assert ax.xlim() == (-1, 21) and ax.ylim() == (-2, 42) and ax.zlim() == (-3, 63)


def test_decoration_and_limits(ax):
    ax.scatter3d([0, 1], [0, 2], [0, 3])
    r = (ax.set_title("T").set_xtitle("X").set_ytitle("Y").set_ztitle("Z")
           .set_xlim(-1, 1).set_zlim(0, 10).set_xticks([0], ["zero"]).set_zticks([0, 5])
           .grid(False).set_axes_style(label_fontsize=8).set_box_style(pane_xy=False, pane_color="white")
           .set_box_aspect((2, 1, 1)).legend(anchor="inside_tl").set_colorbar_style(anchor="left"))
    assert r is ax
    assert (ax.title(), ax.xtitle(), ax.ytitle(), ax.ztitle()) == ("T", "X", "Y", "Z")
    assert ax.xlim() == (-1.0, 1.0) and ax.zlim() == (0.0, 10.0)
    lo, hi = ax.ylim()
    assert lo <= 0 and hi >= 2


def test_cla(ax):
    ax.bar3d("xy", U, V, H).plane("xy", 0)
    ax.cla()
    assert ax.bar3d_count() == 0


# --- read-back and updates ----------------------------------------------------------

def test_bar3d_round_trip_with_bottoms(ax):
    ax.bar3d("yz", U, V, H, bottoms=-H)
    d = ax.bar3d_data(0)
    assert d.orient is PlaneOrientation.YZ
    np.testing.assert_array_equal(d.heights, H)
    np.testing.assert_array_equal(d.bottoms, -H)
    ax.bar3d("xy", U, V, H)
    assert ax.bar3d_data(1).bottoms is None
    d.heights = d.heights * 2
    ax.set_bar3d_data(0, d)
    np.testing.assert_array_equal(ax.bar3d_data(0).heights, 2 * H)
    ax.set_bar3d_data(0, "xy", [0, 1], [0, 1], [[1, 2], [3, 4]])
    d = ax.bar3d_data(0)
    assert d.orient == "xy" and d.heights.shape == (2, 2) and d.bottoms is None


def test_surface_round_trip(ax):
    ax.surface("xy", U, V, H)
    d = ax.surface_data(0)
    np.testing.assert_array_equal(d.heights, H)
    ax.set_surface_data(0, "zx", U, V, H + 1)
    assert ax.surface_data(0).orient == "zx"
    d = ax.surface_data(0)
    d.heights = np.zeros((3, 2))
    ax.set_surface_data(0, d)
    assert ax.surface_data(0).heights.sum() == 0


def test_surface_tri_round_trip(ax):
    x, y, z = [0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0], [0.0, 1.0, 2.0, 3.0]
    ax.surface_tri(x, y, z, orient="xy")
    d = ax.surface_tri_data(0)
    assert d.tri.shape == (2, 3) and d.colors is None
    ax.set_surface_tri_data(0, x, y, z, [0, 1, 2], colors=[1, 2, 3, 4])
    d = ax.surface_tri_data(0)
    assert d.tri.shape == (1, 3)
    np.testing.assert_array_equal(d.colors, [1, 2, 3, 4])
    d.colors = None
    ax.set_surface_tri_data(0, d)
    assert ax.surface_tri_data(0).colors is None


@pytest.mark.parametrize("kind", ["scatter3d", "line3d"])
def test_point_kinds_round_trip(ax, kind):
    x = np.arange(3.0)
    getattr(ax, kind)(x, x, x, colors=x)
    get = getattr(ax, f"{kind}_data")
    put = getattr(ax, f"set_{kind}_data")
    np.testing.assert_array_equal(get(0).colors, x)
    put(0, x, x, x + 1)  # without colors: flat
    assert get(0).colors is None
    d = get(-1)
    d.colors = x * 2
    put(0, d)
    np.testing.assert_array_equal(get(0).colors, x * 2)


def test_optional_parts_take_none(ax):
    x = np.arange(3.0)
    ax.bar3d("xy", U, V, H, bottoms=None).scatter3d(x, x, x, colors=None, err=None)
    ax.set_bar3d_data(0, sextant.Bar3DData("xy", U, V, H, bottoms=None))
    ax.set_scatter3d_data(0, sextant.Scatter3DData(x, x, x, colors=None))
    ax.line3d(x, x, x).set_line3d_data(0, sextant.Line3DData(x, x, x, colors=None))
    ax.surface_tri(x, [0, 1, 0], x, [0, 1, 2], colors=None)
    ax.set_surface_tri_data(0, sextant.SurfaceTriData(x, [0, 1, 0], x, [[0, 1, 2]], colors=None))
    assert ax.bar3d_data(0).bottoms is None and ax.scatter3d_data(0).colors is None


def test_3d_renders(fig, ax):
    before = fig.render_rgba()
    ax.bar3d("xy", U, V, H, color="red")
    after = fig.render_rgba()
    red = ((after[..., 0] > 150) & (after[..., 1] < 90) & (after[..., 2] < 90)).sum()
    assert red > 100 and not np.array_equal(before, after)


# --- scales, aspect, axis and box visibility (sextant 1.4.1) -------------------------

def test_3d_scales_read_back_and_check_options(ax):
    assert (ax.xscale(), ax.yscale(), ax.zscale()) == ("linear", "linear", "linear")
    r = ax.set_xscale("log").set_yscale(sextant.Scale.SYMLOG, linthresh=0.5).set_zscale("log", base=2)
    assert r is ax
    assert ax.xscale() is sextant.Scale.LOG and ax.yscale() == "symlog" and ax.zscale() == "log"
    with pytest.raises(ValueError, match="base"):
        ax.set_zscale("log", base=1)
    with pytest.raises(TypeError, match="ScaleOptions fields"):
        ax.set_xscale("log", subs=[2, 5])


def test_3d_log_scale_renders(fig, ax):
    x = np.array([1.0, 10.0, 100.0])
    ax.scatter3d(x, x, x)
    before = fig.render_rgba()
    ax.set_xscale("log").set_ztick_format("%.0e")
    assert not np.array_equal(before, fig.render_rgba())


def test_3d_tick_formats_chain(ax):
    assert ax.set_xtick_format("%.1f").set_ytick_format("").set_ztick_format("%g m") is ax
    with pytest.raises(ValueError, match="conversion"):
        ax.set_ztick_format("{:g}")


def test_aspect3d(ax):
    assert ax.aspect() is sextant.Aspect3D.AUTO
    for name in ("equal", "equalxy", "equalxz", "equalyz", "auto"):
        assert ax.set_aspect(name) is ax and ax.aspect() == name
    ax.set_aspect(sextant.Aspect3D.EQUALXZ)
    assert ax.aspect() is sextant.Aspect3D.EQUALXZ
    with pytest.raises(TypeError):
        ax.set_aspect("square")


def test_3d_axis_visibility(fig, ax):
    ax.scatter3d([0, 1], [0, 1], [0, 1])
    assert ax.xaxis_visible() and ax.yaxis_visible() and ax.zaxis_visible() and ax.axis_visible()
    before = fig.render_rgba()
    ax.set_zaxis_visible(False)
    assert not ax.zaxis_visible() and ax.xaxis_visible()
    assert not np.array_equal(before, fig.render_rgba())
    ax.set_axis_visible(False)
    assert not ax.axis_visible()
    assert not (ax.xaxis_visible() or ax.zaxis_visible() or ax.box_visible("xy"))  # axes and panes
    ax.set_axis_visible(True)
    assert ax.axis_visible() and ax.box_visible("zx")
    ax.set_box_visible("xy", False)
    assert not ax.axis_visible() and ax.xaxis_visible()


def test_box_visible_overloads(ax):
    assert all(ax.box_visible(p) for p in ("xy", "yz", "zx"))
    assert ax.set_box_visible("yz", False) is ax
    assert not ax.box_visible(PlaneOrientation.YZ) and ax.box_visible("xy")
    ax.set_box_visible(False)
    assert not any(ax.box_visible(p) for p in ("xy", "yz", "zx"))
    ax.set_box_visible()
    assert all(ax.box_visible(p) for p in ("xy", "yz", "zx"))
    with pytest.raises(TypeError):
        ax.set_box_visible("xz", False)


def test_box_style_panes_is_deprecated(fig, ax):
    ax.set_box_style(pane_xy=False, pane_yz=True, pane_zx=False)
    with pytest.warns(DeprecationWarning, match="pane_xy"), pytest.raises(TypeError, match=r"'panes'.*bool"):
        ax.set_box_style(panes="off")
    with pytest.warns(DeprecationWarning, match="pane_xy"):
        ax.set_box_style(panes=False)
    no_panes = fig.render_rgba()
    ax.set_box_style(pane_xy=False, pane_yz=False, pane_zx=False)
    assert np.array_equal(no_panes, fig.render_rgba())
    with pytest.warns(DeprecationWarning):
        ax.set_box_style(panes=False, pane_zx=True)  # the explicit field wins
    assert not np.array_equal(no_panes, fig.render_rgba())


def test_3d_kinds_take_a_norm(fig, ax):
    x = np.array([1.0, 2.0, 3.0, 4.0])
    (ax.scatter3d(x, x, x, colors=x, norm="log")
       .line3d(x, x, x, colors=x, norm=sextant.ColorNorm.log())
       .surface("xy", U, V, H, colormap=True, norm="log")
       .surface_tri(x, [0, 1, 0, 1], x, orient="xy", norm=sextant.ColorNorm.two_slope(2.0)))
    fig.render_rgba()
    with pytest.raises(TypeError, match="norm"):
        ax.scatter3d(x, x, x, norm="bogus")


def test_minor_zticks(fig, ax):
    ax.scatter3d([0, 1], [0, 1], [0, 1])
    before = fig.render_rgba()
    ax.set_axes_style(minor_zticks=True, minor_ztick_length=6)
    assert not np.array_equal(before, fig.render_rgba())