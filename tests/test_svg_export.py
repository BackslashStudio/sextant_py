"""SVG output modes: one embedded PNG or vector geometry per 3D zorder group."""

import base64
import io
import re
import struct
from fractions import Fraction

import numpy as np
import pytest

import sextant


@pytest.fixture
def scene():
    fig = sextant.Figure(width=160, height=120, margins=dict.fromkeys(("left", "right", "top", "bottom"), 0))
    ax = fig.add_subplot3d(1, 1, 1)
    ax.set_axis_visible(False)
    ax.scatter3d([0, 1], [0, 1], [0, 1], color="#ff0000", depthshade=False, zorder=-2)
    ax.scatter3d([0, 1], [1, 0], [1, 0], color="#0000ff", depthshade=False, zorder=3)
    return fig, ax


def image_widths(svg):
    # PNG IHDR, not the SVG placement width (which is independent of dpi).
    return [struct.unpack_from(">I", base64.b64decode(data), 16)[0]
            for data in re.findall(r'data:image/png;base64,([^"]+)', svg)]


def test_vectorize_figure_axes_group_and_list(scene):
    fig, ax = scene
    assert image_widths(fig.render_svg()[0]) == [320, 320]
    svg, _ = fig.render_svg(vectorize=(ax, np.int64(-2)))
    assert image_widths(svg) == [320] and "rgb(255,0,0)" in svg and "rgb(0,0,255)" not in svg
    for rule in (True, ax, [(ax, -2.0), (ax, 3)], [True], [ax]):
        svg, report = fig.render_svg(vectorize=rule)
        assert "<image" not in svg and "rgb(255,0,0)" in svg and "rgb(0,0,255)" in svg
        assert report.raster_fallback is False and "raster_fallback=False" in repr(report)
    with pytest.raises(AttributeError):
        report.raster_fallback = True


def test_axes_rules_stay_in_their_cell():
    fig = sextant.Figure(width=340, height=140)
    left, right = (fig.add_subplot3d(1, 2, i) for i in (1, 2))
    for ax in (left, right):
        ax.set_axis_visible(False).line3d([0, 1], [0, 1], [0, 1])
    svg, _ = fig.render_svg(vectorize=left, raster_res={right: 96})
    assert image_widths(svg) == [160]


def test_raster_res_and_rule_precedence(scene):
    fig, ax = scene
    assert image_widths(fig.render_svg(raster_res=Fraction(144))[0]) == [240, 240]
    # A group beats its axes even if the axes rule comes later.
    svg, _ = fig.render_svg(vectorize=True, raster_res={(ax, 3.0): np.float32(144), ax: 96})
    assert image_widths(svg) == [160, 240]
    svg, _ = fig.render_svg(raster_res={(ax, np.int32(3)): 96}, vectorize=[True, ax])
    assert image_widths(svg) == [160] and "rgb(255,0,0)" in svg
    # Only ties are decided by keyword order, at all three scopes.
    for vector, raster, raster_last, vector_last in (
        (True, 96, [160, 160], []),
        (ax, {ax: 96}, [160, 160], []),
        ((ax, 3), {(ax, 3): 96}, [320, 160], [320]),
    ):
        assert image_widths(fig.render_svg(vectorize=vector, raster_res=raster)[0]) == raster_last
        assert image_widths(fig.render_svg(raster_res=raster, vectorize=vector)[0]) == vector_last


@pytest.mark.parametrize("noop", [False, None, [], {}])
def test_no_rules(scene, noop):
    fig, _ = scene
    assert image_widths(fig.render_svg(vectorize=noop, raster_res=noop)[0]) == [320, 320]
    assert "<image" not in fig.render_svg(vectorize=True, raster_res=noop)[0]


def test_savefig_path_and_stream(scene, tmp_path):
    fig, ax = scene
    path = tmp_path / "groups.svg"
    report = fig.savefig(path, vectorize=True, raster_res={(ax, -2): 96})
    assert not report.raster_fallback and image_widths(path.read_text(encoding="utf-8")) == [160]
    buf = io.StringIO()
    fig.savefig(buf, format="svg", raster_res=96, vectorize=(ax, 3))
    assert image_widths(buf.getvalue()) == [160] and "rgb(0,0,255)" in buf.getvalue()
    with pytest.raises(TypeError, match="vectorize"):
        fig.savefig(io.BytesIO(), vectorize=True)


@pytest.mark.parametrize(("dpi", "error"), [(0, ValueError), (-1, ValueError), (float("nan"), ValueError),
                                          (float("inf"), ValueError), (10**400, ValueError),
                                          ("96", TypeError), (1j, TypeError), (True, TypeError)])
def test_invalid_raster_dpi(scene, dpi, error):
    fig, ax = scene
    for rule in (dpi, {ax: dpi}, {(ax, 3): dpi}):
        with pytest.raises(error, match="dpi"):
            fig.render_svg(raster_res=rule)


def test_axes_must_be_3d_and_belong_to_figure(scene):
    fig, ax = scene
    other = sextant.Figure().add_subplot3d(1, 1, 1)
    for bad, error in ((sextant.Figure().axes(), TypeError), (object(), TypeError), (other, ValueError)):
        for target in (bad, (bad, 3)):
            with pytest.raises(error, match="Axes3D"):
                fig.render_svg(vectorize=[ax, target])
            with pytest.raises(error, match="Axes3D"):
                fig.render_svg(raster_res={target: 96})
    for invalid in ((ax,), (ax, 1, 2), [ax, 2], 1):
        with pytest.raises(TypeError, match="Axes3D"):
            fig.render_svg(vectorize=invalid)
    with pytest.raises(TypeError, match="rules"):
        fig.render_svg(rules=[])


@pytest.mark.parametrize(("z", "error"), [(2.5, TypeError), (True, TypeError), (2**31, OverflowError)])
def test_group_zorder_conversion(scene, z, error):
    fig, ax = scene
    with pytest.raises(error, match="zorder"):
        fig.render_svg(vectorize=(ax, z))
    with pytest.raises(error, match="zorder"):
        fig.render_svg(raster_res={(ax, z): 96})


def test_perspective_plane_image():
    fig = sextant.Figure(width=200, height=150)
    ax = fig.add_subplot3d(1, 1, 1)
    ax.set_projection("perspective")
    ax.plane("xy", 0).heatmap(np.eye(2), (-1, 1), (-1, 1))
    svg, _ = fig.render_svg(vectorize=True, plane_image="warped")
    assert "<image" in svg and 'transform="matrix(' not in svg
    with pytest.warns(RuntimeWarning):
        svg, report = fig.render_svg(vectorize=True, plane_image=sextant.PlaneImage.AFFINE)
    assert 'transform="matrix(' in svg and report.warning and not report.raster_fallback
    with pytest.raises(TypeError, match=r"warped.*affine"):
        fig.render_svg(plane_image="flat")


def test_oversized_plane_texture_reports_raster_fallback():
    fig = sextant.Figure(width=200, height=150)
    ax = fig.add_subplot3d(1, 1, 1)
    # A thin source texture wider than GL can upload forces vector fallback.
    ax.plane("xy", 0).heatmap(np.zeros((1, 131072)), (-1, 1), (-1, 1))
    with pytest.warns(RuntimeWarning, match="rasterization unavailable"):
        _, report = fig.render_svg()
    assert report.raster_fallback is True and "raster_fallback=True" in repr(report)
    assert "rasterization unavailable" in report.warning
