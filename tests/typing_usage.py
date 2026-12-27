"""Type-checked by test_stubs.py with mypy --strict, never run.

Each `# type: ignore[code]` marks a call the stubs must reject; mypy runs with
--warn-unused-ignores, so an error that stops being reported fails the test.
"""

import numpy as np
import numpy.typing as npt

import sextant
from sextant import LineStyle


def plots() -> None:
    fig = sextant.Figure(width=800, height=600, title="t", theme="light", margins={"left": 0.1})
    ax: sextant.Axes = fig.add_subplot(2, 2, 1)

    # Chained calls keep their type.
    same: sextant.Axes = ax.line([0, 1, 2], [0, 1, 0], color="red", linestyle="--", linewidth=2.0) \
        .scatter(np.arange(3), np.ones(3), marker="o", errorbar={"capsize": 4.0}) \
        .set_title("title")
    ax.set_scatter_options(0, errorbar={"whisker_from_box": True, "box_line": 2.5, "box_line_color": "red"})
    ax.set_scatter_options(0, errorbar={"box_line_color": None})
    ax.line([1, 2], linestyle=LineStyle.DASHED, hint_labels=["a", "b"])
    ax.bar([0, 1], [3, 4], color=(0.1, 0.2, 0.3), edgecolor="#336699")
    ax.heatmap(np.eye(3), (0.0, 1.0), (0.0, 1.0), cmap="viridis", colorbar=True)
    ax.heatmap(np.eye(3), (0.0, 1.0), (0.0, 1.0), norm="log").heatmap(np.eye(3), (0.0, 1.0), (0.0, 1.0),
                                                                      norm=sextant.ColorNorm.two_slope(0.5))
    ax.legend(anchor="outside_tr", frameon=False)

    # The derived layer: module functions that return their target.
    same = sextant.hist(ax, [1.0, 2.0, 2.0], 2, range=(0, 3), density=True, weights=np.ones(3), color="red")
    same = sextant.ecdf(ax, [1, 2], weights=[3, 1], complementary=True, linestyle="--")
    polar = fig.add_subplot_polar(2, 2, 3)
    polar = sextant.hist(polar, [0, 1], edges=[0, 1, 3], width=0.5)
    sextant.ecdf(polar, [0, 1])  # type: ignore[call-overload]
    same = sextant.hist2d(ax, [0, 1], [1, 0], xbins=2, cmap="magma")
    same = sextant.hist_hex(ax, [0, 1], [1, 0], xbins=2, ybins=None, cmin=1, norm="log")
    sextant.hist_hex(polar, [0], [0])  # type: ignore[call-overload]
    sextant.hist_hex(ax, [0], [0], cmax=1)  # type: ignore[call-overload]
    same = sextant.imshow(ax, np.eye(2), cmap="viridis")
    sextant.hist(ax, [1.0], bogus=1)  # type: ignore[call-overload]
    ax.hist([1.0, 2.0])  # type: ignore[deprecated]
    ax.contourf([0, 1], [0, 1], np.eye(2))  # type: ignore[deprecated]

    ax3: sextant.Axes3D = fig.add_subplot3d(2, 2, 2)
    ax3.scatter3d([0], [0], [0], errorbar={"box_line": 2.0})  # type: ignore[typeddict-unknown-key]
    sheet: sextant.Plane2D = sextant.hist_hex(ax3.plane("xy", 0), [1], [2], ybins=2)
    ax3.surface("xy", [0, 1], [0, 1], [[0, 1], [1, 0]], cmap="coolwarm", edges=True)
    grid = np.arange(2.)
    volume = np.arange(8.).reshape(2, 2, 2)
    ax3.isosurface(grid, grid, grid, volume, 2., colormap=True, cmap="plasma").set_isosurface_levels(0, [1., 2.])
    iso: sextant.IsosurfaceData = ax3.isosurface_data(0)
    field: npt.NDArray[np.float64] = iso.values
    ax3.set_isosurface_data(0, iso).set_isosurface_data(0, grid, grid, grid, field)
    x, y, z = [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]
    ax3.isosurface_tet(x, y, z, x, [0.5], tets=None).set_isosurface_tet_levels(0, 0.3)
    mesh: sextant.IsosurfaceTetData = ax3.isosurface_tet_data(0)
    tets: npt.NDArray[np.uint32] = mesh.tets
    ax3.isosurface_tet(x, y, z, y, 0.5, tets, shading=0.).set_isosurface_tet_data(0, mesh)
    ax3.set_isosurface_tet_data(0, x, y, z, z).set_isosurface_tet_options(0, visible=True)
    ax3.isosurface(grid, grid, grid, volume, 2., edges=True)  # type: ignore[call-arg]
    ax3.set_isosurface_tet_options(0, alpha="half")  # type: ignore[arg-type]
    ax3.volume(grid, grid, grid, volume, opacity=[(0., 0.), (7., 0.5)], cmap="magma").set_volume_visible(0, True)
    vol_data: sextant.VolumeData = ax3.volume_data(-1)
    field = vol_data.values
    ax3.set_volume_data(0, vol_data).set_volume_data(0, field)
    ax3.set_volume_options(0, opacity=np.eye(2), opacity_depth=0.2)
    ax3.set_volume_options(0, opacity=[1., 2.])  # type: ignore[list-item]
    ax3.volume(grid, grid, grid, volume, shading=1.)  # type: ignore[call-arg]
    ax3.set_camera(azimuth=30.0, elevation=20.0, projection="perspective", target=(0.0, 0.0, 0.0))
    plane: sextant.Plane2D = ax3.plane("zx", 0.5, alpha=0.5, zorder=np.int64(2))
    plane.line([0, 1], [1, 0], zorder=-1)
    ax3.set_zorder(ax3.last_plane(), 2.0)
    group: int | None = ax3.zorder(ax3.last_plane())
    ax.set_zorder(ax.last_object(), "2")  # type: ignore[arg-type]
    same_plane: sextant.Plane2D = sextant.imshow(plane, np.eye(2))
    same_plane = sextant.hist(plane, [1, 2], edges=None, weights=None)
    same_plane = sextant.ecdf(plane, [1, 2], linewidth=2)
    parts: sextant.BoxWhiskerParts = sextant.box_whisker(ax, [[1], [2, 3]], means=True, whis_percentiles=(5, 95))
    ax.remove(parts.boxes[0])
    parts = sextant.box_whisker(plane, [1, 2], widths=.5, orientation='horizontal')
    violins: sextant.ViolinParts = sextant.violin(ax, [[1], [2, 3]], medians=False, bandwidth=.25)
    ax.remove(violins.bodies[0])
    violins = sextant.violin(plane, [1, 2], widths=.5, orientation='horizontal')
    plane.remove(violins.lines[0])
    sextant.violin(polar, [1])  # type: ignore[call-overload]
    sextant.violin(ax, [1], quantiles=True)  # type: ignore[call-overload]
    sextant.box_whisker(polar, [1])  # type: ignore[call-overload]
    sextant.box_whisker(ax, [1], notch=True)  # type: ignore[call-overload]
    orient: sextant.PlaneOrientation = plane.orientation()

    ax.text("t", 0.5, 0.9, coords="fraction", ha="center", va=sextant.VAlign.TOP, edgecolor=None)
    ax.annotate(1.0, 2.0, "peak", 0.6, 0.8, xcoords="axes fraction", arrow={"head": "open", "arc": 0.2})
    td: sextant.TextData = ax.text_data(0)
    where_x: sextant.Coords = td.xcoords
    ax3.text2d("caption", 0.02, 0.95).annotate(1.0, 1.0, 1.0, "tip", 40.0, 30.0, arrow={"tail": "bar"})
    t3: sextant.Text3DData = ax3.text_data(0)

    ax.shape_poly([0, 1, 0], [0, 0, 1], space="fraction", edgecolor="k", linewidth=1.0)
    ax.shape_circle(50, 50, 20, coords="pixels", rcoords="pixels", color="red")
    ax.shape_wedge(0, 0, 2, 0, 90, inner=0.5).axline(0, 0, slope=2.0).axline(0, 0, 1, 1, coords="fraction")
    ax.set_shape_circle_data(0, 1, 2, 3, coords="data").set_shape_wedge_data(0, 0, 0, 2, 0, 90, inner=0.1)
    plane.axspan(0, 1, color="red").shape_circle(0, 0, 1)
    cd: sextant.CircleData = ax.shape_circle_data(0)
    pd: sextant.PolyData = ax.shape_poly_data(0)
    wd: sextant.WedgeData = plane.shape_wedge_data(0)
    ald: sextant.AxLineData = ax.axline_data(0)
    mode: sextant.AxLineMode = ald.mode
    pk: sextant.PickKind = sextant.PickKind.WEDGE

    data: sextant.LineData = ax.line_data(0)
    xs: npt.NDArray[np.float64] = data.x
    rgba: npt.NDArray[np.uint8] = fig.render_rgba(width=64, height=48, dpi=1.0)
    svg, report = fig.render_svg(max_splits=10, vectorize=[ax3, (ax3, np.int64(2))], plane_image="warped")
    text: str = svg
    fallback: bool = report.raster_fallback
    saved: sextant.SvgSaveReport | None = fig.savefig("out.svg", max_tests=100, vectorize=True,
                                                     raster_res={ax3: 120, (ax3, 2): 96},
                                                     plane_image=sextant.PlaneImage.AFFINE)
    fig.render_svg(vectorize=(ax3, 2.0), raster_res=144)
    fig.render_svg(vectorize={}, raster_res=[])
    fig.render_svg(vectorize=[], raster_res={ax3: np.float32(96)})
    fig.render_svg(vectorize=ax)  # type: ignore[arg-type]
    fig.render_svg(plane_image="nearest")  # type: ignore[arg-type]
    fig.savefig("out.png", peel_layers=8)
    style_text: str = fig.style_yaml("state")
    skipped: list[str] = fig.apply_style_yaml(style_text)
    fig.save_style("s.yaml", "style")
    skipped = fig.load_style("s.yaml")
    fig.load_style(3)  # type: ignore[arg-type]

    def on_event(ev: sextant.Event) -> None:
        where: sextant.Axes | sextant.Axes3D | sextant.PolarAxes | None = ev.inaxes
        twin_y: float = ev.y2data
        whose: int = ev.pick_twin

    fig.connect("button_press_event", on_event)
    prev = sextant.set_message_handler(print)
    with fig as f:
        g: sextant.Figure = f

    # sextant 1.2: color cycle, colormaps by name, scales, sharing, twins, aspect.
    ax.line([0, 1], color=None).set_color_cycle(["red", (0.0, 0.5, 1.0)])
    ax.scatter_z([0], [0], [0], cmap="RdBu_r").scatter_z([0], [0], [0], cmap=sextant.Colormap.TWILIGHT)
    name: str = sextant.register_colormap("typing_map", ["red", "blue"], cyclic=True)
    names: list[str] = sextant.colormaps()
    ax.set_xscale("log", base=2.0).set_yscale(sextant.Scale.SYMLOG, linthresh=0.5).set_xtick_format("%.1f")
    scale: sextant.Scale = ax.xscale()
    ax.set_axes_style(minor_xticks=True, show_ytick_labels=None).grid(True, minor=True, minor_color="gray")
    other: sextant.Axes = fig.add_subplot(2, 2, 3).sharex(ax).sharey(ax)
    twin: sextant.Axes = ax.twinx()
    ax.set_aspect(1.0, "datalim")
    adj: sextant.Adjustable = ax.adjustable()

    # Markers, steps, per-point sizes, bar bases, reference lines.
    ax.scatter([0, 1], [0, 1], marker="x", sizes=[4.0, 8.0]).line([0, 1], drawstyle="steps-mid")
    ax.bar([0, 1], [1, 2], bottom=0.5, orientation=sextant.Orientation.HORIZONTAL)
    ax.axline(0.5, orientation="vertical", from_=0.2, to=0.8).axspan(0, 1, edgecolor="k", linewidth=1.0)
    level: float = ax.axline_data(0).value
    sizes = ax.scatter_data(0).sizes
    ax.set_bar_data(0, sextant.BarData([0, 1], [1, 2], bottom=None)).set_axspan_data(0, 1.0, 2.0)
    style: sextant.DrawStyle = sextant.DrawStyle.STEPS_PRE

    # Filled areas and arrow fields.
    ax.fill([0, 1], [1, 2], 0.5, exclude=[False, True], drawstyle="steps-post").fill([0, 1], [1, 2], [0, 1])
    ax.stack([0, 1], [[1, 2], [3, 4]], baseline="weighted_wiggle", colors=["red", (0.0, 0.0, 1.0)])
    ax.quiver([0, 1], [0, 1], [1, 1], [0, 1], [0.5, 1.0], amp=0.5, pivot="mid", cmap="plasma")
    mask = ax.fill_data(0).exclude
    arrows: sextant.QuiverData = ax.quiver_data(0)
    ax.set_fill_data(0, sextant.FillData([0, 1], [1, 2], [0, 0], exclude=None)).set_quiver_data(0, arrows)
    base: sextant.StackBaseline = sextant.StackBaseline.SYM
    ax.line([0, 1], visible=False).set_line_visible(-1, True).set_text_visible(0, False)
    shown: bool = ax.axspan_visible(0) and plane.fill_visible(0) and ax3.surface_visible(0)
    ax3.set_line3d_visible(0, False).set_text_visible(0, True)

    # What the stubs must reject.
    ax.axline(0.5, orientation="diagonal")  # type: ignore[call-overload]
    ax.axline(0.5, xmin=0.2)  # type: ignore[call-overload]
    ax.axline(0, 0, 1)  # type: ignore[call-overload]  # a point needs slope=
    ax.shape_circle(0, 0, 1, rcoords="inches")  # type: ignore[arg-type]
    ax.line([0, 1], colour="red")  # type: ignore[call-arg]
    ax.line([0, 1], linestyle="dashy")  # type: ignore[arg-type]
    ax.line([0, 1], linewidth="thick")  # type: ignore[arg-type]
    ax.scatter([0], [0], errorbar={"capsise": 4.0})  # type: ignore[typeddict-unknown-key]
    ax3.bar3d("xz", [0], [0], [[1]])  # type: ignore[arg-type]
    fig.render_png(max_splits=3)  # type: ignore[call-arg]
    bad: sextant.Axes3D = ax.grid(True)  # type: ignore[assignment]
    ax.text("t", 0, 0, coords="inches")  # type: ignore[arg-type]
    ax.annotate(0, 0, "t", 1, 1, arrow={"style": "->"})  # type: ignore[arg-type]
    ax.set_xscale("logit")  # type: ignore[arg-type]
    ax.heatmap(np.eye(3), (0.0, 1.0), (0.0, 1.0), norm=1.0)  # type: ignore[arg-type]
    ax3.text2d("c", 0.0, 0.0).annotate(0, 0, 0, "t", 1, 1, ha="left", dx=2.0)  # type: ignore[misc]
    ax.set_xscale("log", subs=[2])  # type: ignore[call-arg]
    ax.set_aspect(1.0, "frame")  # type: ignore[arg-type]
    ax.stack([0, 1], [[1, 2]], baseline="silhouette")  # type: ignore[arg-type]
    ax.quiver([0], [0], [1], [0], pivot="head")  # type: ignore[arg-type]
    ax.line([0, 1], visible="no")  # type: ignore[arg-type]
    ax.quiver([0], [0], [1], [0], scale=2.0)  # type: ignore[call-arg]
