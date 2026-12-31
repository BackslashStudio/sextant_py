# sextant for Python: `sextant.pyplot`

> **Deprecated in 1.5.0.** The first import of `sextant.pyplot` issues a `DeprecationWarning`.
> The module will be removed in 2.0.0. See [Moving to the core API](pyplot_migration.md).

```python
import sextant.pyplot as plt
```

`sextant.pyplot` runs matplotlib-style code on sextant: the implicit current figure and axes, `plt.plot(x, y,
"r--")`, `fig, ax = plt.subplots()`, `ax.set_xlabel()`, `plt.show()`. Often the import line is the only
change a matplotlib script needs.

Unsupported calls generally raise an exception. Some layout and rendering options are accepted but ignored.

This page lists what is supported and where it differs from matplotlib. The core API underneath is in
[api.md](api.md) and [3d.md](3d.md).

- [A first example](#a-first-example)
- [Figures and axes](#figures-and-axes)
- [Plotting (2D)](#plotting-2d)
- [Plotting (3D)](#plotting-3d)
- [Polar axes](#polar-axes)
- [Draw order](#draw-order)
- [Decoration](#decoration) · [spines](#spines)
- [Scales, shared axes, twins and aspect](#scales-shared-axes-twins-and-aspect)
- [Text and annotations](#text-and-annotations)
- [Colours, sizes and format strings](#colours-sizes-and-format-strings)
- [Changing what is drawn](#changing-what-is-drawn) · [hiding artists](#hiding-artists) ·
  [reading back](#reading-back)
- [Settings: rcParams](#settings-rcparams)
- [Showing, animation and interactive mode](#showing-animation-and-interactive-mode)
- [Events](#events)
- [Saving](#saving)
- [Jupyter](#jupyter)
- [Reaching the core objects](#reaching-the-core-objects)
- [Not supported](#not-supported)

---

## A first example

```python
import numpy as np
import sextant.pyplot as plt

x = np.linspace(0, 10, 100)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(x, np.sin(x), "r-", label="sin")
ax.scatter(x[::10], np.cos(x[::10]), label="cos, sampled")
ax.set_xlabel("x")
ax.set_title("waves")
ax.legend()
plt.savefig("waves.png")
plt.show()
```

The window that opens is sextant's: pan, zoom, hover readouts, and the Cosmetic and Data panels
([api.md](api.md#what-the-window-offers)). Mouse navigation is on by default. Use
`plt.subplots(navigate=False)` to start with it off.

---

## Figures and axes

| Call | Notes |
|---|---|
| `plt.figure(num=None, figsize=None, dpi=None, clear=False)` | `num` an int or a str label; an existing number makes that figure current |
| `plt.subplots(nrows=1, ncols=1, *, figsize=, dpi=, num=, facecolor=, width_ratios=, height_ratios=, squeeze=True, subplot_kw=)` | Returns `(fig, ax)` or `(fig, array of axes)` as matplotlib does |
| `plt.subplot(nrows, ncols, index)`, `plt.subplot(221)`, `plt.axes(projection=None, polar=False)` | |
| `fig.add_subplot(nrows, ncols, index, projection=None, polar=False)` | `projection="3d"` for an `Axes3D` (with `computed_zorder=`, see [Draw order](#draw-order)), `"polar"` (or `polar=True`) for a [polar axes](#polar-axes); `index` may be a `(first, last)` span |
| `plt.gcf()`, `plt.gca()`, `plt.sca(ax)`, `fig.sca(ax)` | |
| `plt.fignum_exists(num)`, `plt.get_figlabels()`, `plt.figaspect(arg)` | |
| `plt.close(fig=None)` | The current figure, a `Figure`, a number or label, or `"all"` |
| `plt.clf()`, `fig.clear()` | Clear the figure in place, including the grid and figure decorations |
| `plt.cla()`, `ax.cla()` / `ax.clear()` | Clear one axes, keeping its insets |
| `plt.delaxes(ax=None)`, `fig.delaxes(ax)`, `ax.remove()` | Remove a cell, its twins and nested insets without resetting the grid. Removing just a twin keeps the host. `plt.delaxes()` uses the current axes |
| `fig.add_axes(rect, *, projection=None, polar=False, **kw)` | Place a new cell in figure fractions without occupying the grid |
| `ax.inset_axes(bounds, *, projection=None, polar=False, **kw)`, `plt.inset_axes(...)` | Place a new cell in parent frame fractions and make it current |
| `plt.get_fignums()` | |
| `fig.set_size_inches(w, h)`, `fig.get_size_inches()`, `fig.get_figwidth()`, `fig.get_figheight()`, `fig.dpi`, `fig.get_dpi()` | |
| `fig.tight_layout()`, `fig.align_labels()`, `plt.tight_layout()` | Accepted and ignored: sextant measures its own layout |
| `fig.subplots_adjust(wspace=, hspace=)`, `plt.subplots_adjust(...)` | Relative gaps; `left`, `right`, `top`, `bottom` are ignored |
| `plt.subplot2grid(shape, loc, rowspan=1, colspan=1, fig=None)` | Zero-based `(row, column)` location |
| `plt.subplot_mosaic(mosaic, ...)`, `fig.subplot_mosaic(mosaic, ...)` | Returns `(fig, axes_by_label)` or just `axes_by_label` on an existing figure |

**One subplot grid per figure.** sextant lays a figure out on one grid, fixed by its first subplot. A later
position on a grid that divides it evenly is mapped onto it: on a 2×2 figure, `add_subplot(2, 1, 2)` is the
bottom row (cells 3–4). A position that does not fit is a `ValueError`.

`fig.add_gridspec(rows, cols, ...)` or `plt.GridSpec(rows, cols, figure=fig, ...)` describes a grid without
creating axes. Use zero-based flat indices or `[row, column]`, including negative indices and contiguous
slices. The selection must be a rectangle. The same class is available from `sextant.gridspec`.

```python
fig = plt.figure()
gs = fig.add_gridspec(2, 3, width_ratios=[2, 1, 1], wspace=0.1)
left = fig.add_subplot(gs[:, 0])
top = fig.add_subplot(gs[0, 1:])
corner = plt.subplot(gs[-1])

fig, panels = plt.subplot_mosaic('AA;B.', gridspec_kw={'hspace': 0.2})
```

`width_ratios` and `height_ratios` weight whole cells. `wspace` and `hspace` are nonnegative fractions of
the mean column width and row height after margins, title and gaps; they follow resize. Pass these settings
to `GridSpec` or via `gridspec_kw` to `subplots` or `subplot_mosaic`. They apply to the whole grid.

A mosaic accepts a string (rows separated by newlines or `;`) or an array of labels. Repeated labels must
fill rectangles. `.` (or `empty_sentinel`) leaves a hole; at least one label is required.
A nested array subdivides one cell; its boundaries
refine the entire grid, splitting the parent weights proportionally. All tracks share one spacing policy;
independent nested spacing is not supported. For example `[['A', [['B'], ['C']]]]` stacks B above C beside A.

**Free cells and insets.** A rectangle is `(left, bottom, width, height)` from the bottom left.
Unlike matplotlib, it includes the cell's decorations. `ax.position()` and `ax.set_position(rect)`
use the same fractions and are not available for grid cells. `ax.set_cell_zorder(n)` orders whole
cells separately from artists. See [free cells and insets](api.md#free-cells-and-insets).

For a Cartesian parent and direct Cartesian inset, `ax.indicate_inset_zoom(detail)` follows the
inset limits. `ax.indicate_inset(bounds, detail)` takes fixed bounds in parent data units instead.
Both return one artist for the outline and connectors. For the `plt` forms, select the parent with
`plt.sca(ax)` after creating the inset.

**Example: replace a panel and label the whole figure.** The mosaic fixes a 1×2 grid. Reuse its
second slot with a zero-based `subplot2grid` location. The right edge converts the temperature
without plotting a second curve. Give the conversion a domain wide enough for later zooming out.

```python
import numpy as np
import sextant.pyplot as plt

fig, panels = plt.subplot_mosaic("AB", figsize=(9, 4))
plt.delaxes(panels["B"])
right = plt.subplot2grid((1, 2), (0, 1), fig=fig)
t = np.arange(5)
room, = panels["A"].plot(t, [20, 21, 22, 26, 32], label="Probe A")
water, = right.plot(t, [15, 16, 17, 19, 22], color="orange", label="Probe B")
edge = right.secondary_yaxis("right", functions=(lambda c: 1.8*c + 32, lambda f: (f - 32)/1.8),
                             domain=(0, 50))
edge.set_ylabel("Fahrenheit")
fig.supxlabel("Time (s)")
fig.supylabel("Celsius")
plt.figlegend([room, water], ["Room", "Water"], loc="outside_tc", ncols=2, title="Sensors")
plt.figimage(np.ones((10, 10, 3)) * [0.2, 0.6, 0.3], 8, 8, layer="foreground")
plt.figtext(.03, .03, "Run 1")
fig.savefig("sensors.png")
```

`subplots(sharex=, sharey=)` takes `True`/`"all"`/`"col"`/`"row"`/`False`/`"none"` as matplotlib does, and
`add_subplot(sharex=, sharey=)` and `ax.sharex(other)` / `ax.sharey(other)` share one axis; see
[Scales, shared axes, twins and aspect](#scales-shared-axes-twins-and-aspect).

---

## Plotting (2D)

These calls work on an axes or through `plt`. Most `plt` calls use the current axes. `plt.matshow` makes a
new figure by default.

The methods removed in 1.5.0 were on **core** objects: `hist` and `hist2d` on `sextant.Axes`, and
`imshow` and `contourf` on `sextant.Axes` and `sextant.Plane2D`. All four calls still work on the 2D
axes returned by `plt.subplots()` and through `plt`.

**Named data.** With `data=table`, `plot("time", "value", data=table)` looks up both columns. A key that
also looks like a format string wins, with a warning. `plot` and `fill` take one group with `data=`.
`step`, `scatter`, `errorbar`, `hlines`, `vlines`, `stem`, `stairs`, `eventplot`, `bar`, `barh`, `broken_barh`,
`hist`, `ecdf`, `boxplot`, `violinplot`, `pie`, `fill_between`, `fill_betweenx`, `stackplot`, `quiver`, `imshow`,
`pcolor`, `pcolormesh`, `hist2d`, `hexbin`, `contour` and `contourf` also accept `data=`. Lookup applies to
selected arguments, not every string. For example, `hist` looks up `x` and `weights`, `violinplot` only `dataset`.

| Call | Returns | Notes |
|---|---|---|
| `plot([x], y, [fmt], [x2], y2, [fmt2], ..., **kw)` | list of `Line2D` | Format strings, several groups, 2-D `y` (one line per column), `data=` |
| `line(...)` | the same | sextant's name for `plot`; the two are the same function |
| `scatter(x, y, s=None, c=None, marker=None, cmap=, norm=, vmin=, vmax=, alpha=, label=, colorbar=False, edgecolors=, linewidths=, facecolors=)` | `PathCollection` | `c` a colour, or one value per point to colour-map; `s` one area in points² or one per point (a bubble chart). `edgecolors`/`linewidths` draw an outline (matplotlib's default `'face'` outline is not drawn); `facecolors='none'` makes hollow markers |
| `step(x, y, [fmt], *, where="pre", **kw)` | list of `Line2D` | `where` is `"pre"`, `"mid"` or `"post"`; also `plot(drawstyle="steps-mid")`. Markers stay on the points |
| `bar(x, height, width=0.8, bottom=None, *, align="center", color=, edgecolor=, linewidth=, label=, alpha=, yerr=, xerr=, ecolor=, capsize=, error_kw=, tick_label=)` | `BarContainer` | `width` and `bottom` take one number or one per bar. `bottom` stacks; `color` takes one colour or cycles through a sequence |
| `barh(y, width, height=0.8, left=None, *, align="center", ...)` | `BarContainer` | Horizontal bars; `height` and `color` work like `width` and `color` on `bar`. `xerr` is the length error, `tick_label` names the y ticks |
| `broken_barh(xranges, yrange, align="bottom", ...)` | `PolyCollection` | `(start, width)` pairs in one strip. `align` also takes `"center"` or `"top"` |
| `grouped_bar(heights, positions=, group_spacing=1.5, bar_spacing=0, tick_labels=, labels=, orientation=, colors=, ...)` | Result with `bar_containers` and `remove()` | One dataset per list entry, mapping key or matrix column. Mapping keys supply the labels; passing `labels=` too raises. Positions must be equally spaced |
| `bar_label(container, labels=None, fmt="%g", label_type="edge", padding=0, ...)` | List of texts | `"center"` labels segment lengths. `fmt` can be a function |
| `hist(x, bins=10, range=None, density=False, weights=None, cumulative=False, bottom=None, histtype="bar", orientation="vertical", color=, label=, alpha=, rwidth=, edgecolor=, linewidth=, *, align="mid", log=False, stacked=False)` | `(n, edges, bars)` | One `BarContainer` or a list for several datasets. `align` also takes `"left"` or `"right"`. `stacked=True` or `histtype="barstacked"` returns cumulative tops in `n`. `log=True` puts the counts on a log scale. Negative `cumulative` sums from the right |
| `ecdf(x, weights=None, *, complementary=False, compress=False)` | `Line2D` | Empirical cumulative distribution. `compress=True` combines tied values |
| `boxplot(x, orientation=, whis=, positions=, widths=, patch_artist=, showmeans=, showcaps=, showbox=, showfliers=, tick_labels=, manage_ticks=, capwidths=, label=, ...)` | Dict of handles | One sample per column or list of samples. `sym` styles the fliers |
| `violinplot(dataset, positions=None, orientation=, widths=, showmeans=, showextrema=, showmedians=, points=100, bw_method=, facecolor=, linecolor=)` | Dict of handles | Gaussian densities. Empty and constant samples have hidden bodies |
| `hlines(y, xmin, xmax, colors=, linestyles=, ...)`, `vlines(x, ymin, ymax, ...)` | `LineCollection` | Finite segments in data coordinates |
| `stem([locs,] heads, [linefmt], markerfmt=, basefmt=, bottom=0, label=, orientation=)` | `StemContainer` | Marker line, stems and baseline |
| `stairs(values, edges=None, orientation=, baseline=0, fill=False, ...)` | `StepPatch` | One more edge than values. A scalar or stepped baseline |
| `eventplot(positions, orientation=, lineoffsets=, linelengths=, linewidths=, colors=, alpha=, linestyles=)` | List of `EventCollection` | One row per group of events |
| `triplot(x, y, [triangles], [fmt], mask=, ...)`, `triplot(triang, [fmt])` | Two `Line2D` handles | Unique edges and vertex markers |
| `axline(xy1, xy2=None, slope=None, ...)` | `AxLine` | Infinite line through two points or a point and a slope |
| `fill([x], y, [fmt], ...)` | List of `Polygon` | One closed polygon per column |
| `arrow(x, y, dx, dy, width=, head_width=, head_length=, shape=, overhang=, length_includes_head=, head_starts_at_zero=)` | `FancyArrow` | Dimensions in data units. `shape` is `"full"`, `"left"` or `"right"` |
| `fill_between(x, y1, y2=0, where=None, interpolate=False, step=None, **kw)`, `fill_betweenx(y, x1, x2=0, ...)` | `FillBetweenPolyCollection` | `where` leaves points out; `step` is `"pre"`, `"mid"` or `"post"`; `facecolor`/`color`, `edgecolor`, `alpha`, `linewidth`, `label` |
| `stackplot(x, *ys, labels=(), colors=None, baseline="zero", **kw)` | list of `StackLayer` | One stack, a handle per layer; `baseline` is `"zero"`, `"sym"`, `"wiggle"` or `"weighted_wiggle"`; `hatch` raises |
| `quiver([X, Y], U, V, [C], scale=, scale_units=, units=, angles=, width=, headwidth=, headlength=, pivot=, cmap=, clim=, norm=, color=, alpha=, label=)` | `Quiver` | An arrow per point, black by default; `C` colour-maps (with `colorbar=` or `fig.colorbar(q)`). See below |
| `axhline(y=0, xmin=0, xmax=1)`, `axvline(x=0, ymin=0, ymax=1)` | `RefLine` | Reference lines across the frame; `color`, `linewidth`, `linestyle`, `alpha`, `label` |
| `axhspan(ymin, ymax, xmin=0, xmax=1)`, `axvspan(xmin, xmax, ymin=0, ymax=1)` | `Span` | Bands; opaque unless `alpha=`, no outline unless `edgecolor` (or `color=` with `linewidth`) |
| `errorbar(x, y, yerr=None, xerr=None, fmt="", ecolor=, elinewidth=, capsize=, label=, errorevery=1)` | `Line2D` | `errorevery` selects bars by stride or `(start, stride)` without dropping markers. `yerr`/`xerr` a scalar, `(N,)`, or `(2, N)` lower/upper; `fmt="none"` for bars alone |
| `imshow(X, cmap=, norm=, vmin=, vmax=, origin=None, extent=None, alpha=, label=, colorbar=False)` | `AxesImage` | 2-D scalar data, or an RGB(A) image `(rows, cols, 3 or 4)` (floats in [0, 1] or `uint8`), which `alpha=` fades |
| `matshow(A, fignum=None, ...)` | `AxesImage` | Column ticks above. `fignum=0` uses the current axes. Omit `fignum` on `ax.matshow` |
| `spy(Z, precision=0, marker=, markersize=, aspect="equal", origin="upper")` | `AxesImage` or `Line2D` | Sparsity pattern. Sparse input or a marker style selects markers |
| `pcolor([X, Y,] C, shading=, cmap=, norm=, vmin=, vmax=)` | `PolyQuadMesh` | Scalar cells. Give edges for flat shading or centres for nearest |
| `hexbin(x, y, gridsize=100, bins=, extent=, mincnt=, cmap=, norm=, vmin=, vmax=)` | `TriMesh` | Counts per hexagon. `bins="log"` maps counts logarithmically |
| `pcolormesh([X, Y,] C, cmap=, norm=, vmin=, vmax=, shading=)` | `AxesImage` | Cell edges or centres, evenly spaced or not (1-D, or a meshgrid of them); a curvilinear mesh raises. Supply edges rather than centres for a single row or column. `shading` is ignored |
| `tripcolor(x, y, [triangles,] C, shading="gouraud", cmap=, norm=, vmin=, vmax=)`, `tripcolor(triang, C)` | `TriMesh` | One value per vertex, interpolated across each triangle; no `triangles` = Delaunay. `shading="flat"` raises. `facecolors`, `edgecolors`, `linewidth`, `linewidths` and `alpha` are ignored |
| `hist2d(x, y, bins=10, range=None, density=False, weights=None, cmin=None, cmax=None, cmap=, norm=, vmin=, vmax=)` | `(counts, xedges, yedges, AxesImage)` | `bins` takes an int, a pair or edges. Weighted counts use `numpy.histogram2d` |
| `contour([X, Y,] Z, [levels], colors=, cmap=, norm=, vmin=, vmax=, linewidths=, alpha=)`, `contourf(...)` | `ContourSet` | Lines at, or bands between, the levels; `origin`/`extent` for `contour(Z)` as `imshow`'s. `levels` an int or values |
| `clabel(cs, fontsize=None)` | | Writes the levels on a `contour`'s lines |
| `pie(x, explode=, labels=, colors=, autopct=, pctdistance=0.6, labeldistance=1.1, startangle=0, radius=1, counterclock=True, wedgeprops=, textprops=, center=(0, 0), normalize=True)` | `PieContainer`, unpacked as `(wedges, texts)`, plus `autotexts` with `autopct` | The axes takes equal aspect; `wedgeprops` takes `width` (a ring), `edgecolor`, `linewidth`, `alpha`; `textprops` `fontsize`, `color` |
| `pie_label(container, labels, distance=0.6, textprops=, rotate=False, alignment="auto")` | List of texts | Pass the whole `pie()` result. Format strings can use `{absval}` and `{frac}` |

`ax.add_patch(patch)` takes `Circle`, `Wedge`, `Polygon`, `Rectangle` and `Ellipse` from `sextant.patches`.
`plt.Rectangle(xy, width, height, angle=0, rotation_point="xy")` and `plt.Ellipse(xy, width, height, angle=0)`
are also available. Angles are in degrees. A rectangle can rotate about its anchor, `"center"` or a point.

Behaviour and differences from matplotlib:

- `imshow`: `origin="upper"` (the default) puts row 0 at the top with the y axis pointing down; pixel centres
  sit on integers; `extent=(left, right, bottom, top)` places the image. If you set the y limits or freeze
  them with `autoscale(False)`, `imshow` keeps those limits and their direction.
- `norm=` takes the norms of `sextant.colors` (`Normalize`, `LogNorm`, `TwoSlopeNorm`, `BoundaryNorm`, which
  mirror matplotlib's), or `"linear"`/`"log"`, on `imshow`, `pcolor`, `pcolormesh`, `tripcolor`, `hist2d`,
  `hexbin`, `scatter`, `quiver` and the contours, and in 3D on `scatter`, `plot_surface` and `plot_trisurf`. `hist2d(norm=LogNorm())` leaves empty bins blank, as matplotlib.
- `contour`/`contourf` draw on a grid (1-D `X`, `Y` or a meshgrid of them). Non-solid `linestyles`, `extend` other than `"neither"`,
  `hatches` and a curvilinear grid raise.
- `pie`: `explode` is in data units, as matplotlib; `shadow`, `hatch`, `rotatelabels` and a callable `autopct`
  raise. `legend(["a", "b", ...])` gives slices legend entries without changing their drawn labels.
- `vmin`/`vmax` default to the data's range (in the core API they default to 0..1).
- `plot` with only a marker in its format (`"o"`) draws markers without a line; a format with both draws both.
- Draw order follows `zorder`, with matplotlib's defaults: see [Draw order](#draw-order).
- `autoscale()` on an inverted axis takes the limits of the data so far, still inverted; data added later does not widen them.
- A hidden artist (`set_visible(False)`) also leaves the automatic limits; matplotlib's still count.
- `legend(loc=...)` takes matplotlib's names and codes (`"best"` is upper right), or a native anchor such as
  `"outside_tc"` (above, centred). `loc=(x, y)` places the lower-left corner at a point in axes fractions.
  `bbox_to_anchor=(x, y)` aligns the corner or edge named by `loc` to that point, with `borderaxespad` in
  font-size units (default gap 10 px). Points reserve no space; rectangles are not supported.
  `ncols` (or `ncol`) fills columns top to bottom; zero keeps automatic wrapping. `title` accepts mathtext;
  `title_fontsize` (points) and `title_color` default to the entry settings.
  `ax.legend()` replaces the cell legend. `fig.legend()` (or `plt.figlegend()`) independently collects
  across cells in creation order, even when their own legends are off. Outside figure legends reserve
  grid space but never move free axes. Point coordinates on a figure are figure fractions.
  Pass labels in plot order, live handles, or both (`legend([line, wedge], ["a", "b"])`, also
  `handles=` and `labels=`). Pairs stop at the shorter list; `reverse=True` reverses the selected keys.
  Labels affect only that legend. Handles must belong to the cell or figure; proxy artists and custom
  handlers are unsupported. Use the returned legend's `remove()` to remove just that legend.
  Heatmaps and `hexbin` have no legend key and take no label from the list.
- Lines and patches (scatter, bars, surfaces) take colours from separate `tab10` cycles, as in matplotlib.
  `ax.set_prop_cycle(color=[...])` (or `set_prop_cycle(cycler(color=[...]))`, or `None` for the default)
  replaces the list and restarts it; colours only.
- `axhline`/`axvline`/`axhspan`/`axvspan` take the first cycle colour and do not advance it, as in matplotlib.
- `quiver` follows matplotlib's argument forms (no `X`, `Y`: the index grid of `U`; 1-D `X`, `Y` spanning a 2-D
  `U`: a meshgrid). Arrows are drawn in data units (`angles="uv"` is drawn as `"xy"`, the same at equal aspect),
  and without `scale` sextant's own rule picks the length and keeps it, so `set_UVC()` frames stay comparable.
  With an explicit `scale`, use `scale_units="xy"`, `"x"`, `"y"`, `"width"` or `"height"`.

Unknown keywords are passed on to the core call, so sextant's own options work in pyplot code too:
`ax.plot(x, y, loop=True)`, `ax.scatter(x, y, hint_labels=names)`. Anything that is neither matplotlib's nor
sextant's fails there, listing sextant's options. A set of matplotlib keywords that only tune rendering details
(`antialiased`, `picker`, `rasterized`, `clip_on`, `rstride`, `cstride`, …) is accepted and ignored.

---

## Plotting (3D)

`fig.add_subplot(projection="3d")` or `plt.subplots(subplot_kw={"projection": "3d"})` gives an `Axes3D` with
mplot3d's calls. `scatter`, `quiver` and `bar3d` accept `data=`:

| Call | Notes |
|---|---|
| `ax.plot(xs, ys, zs=0, [fmt], **kw)` / `ax.line(...)` | A path; with only a marker in `fmt`, markers. One colour, so `norm=` raises unless sextant's `colors=` (a value per point) is given |
| `ax.scatter(xs, ys, zs=0, s=None, c=None, depthshade=True, marker=, cmap=, norm=, vmin=, vmax=, alpha=, label=, colorbar=False)` | `c` per point colour-maps |
| `ax.plot_surface(X, Y, Z, cmap=, norm=, color=, alpha=, edgecolor=, linewidth=, label=, vmin=, vmax=)` | A meshgrid (`"xy"` or `"ij"` indexing) or 1-D axes becomes a sextant surface; any other mesh (a sphere, a torus) becomes a triangle mesh. `norm=` needs `cmap=` |
| `ax.plot_wireframe(X, Y, Z, color=, linewidth=)` | A surface with transparent faces and drawn edges |
| `ax.plot_trisurf(x, y, z, triangles=None, cmap=, norm=, color=, ...)` | Without `triangles`, a Delaunay triangulation in xy |
| `ax.bar3d(x, y, z, dx, dy, dz, color=, alpha=, shade=True, edgecolor=, label=)` | The bars must form a grid (every x with every y, once). `datavalues` returns a flat array in the original `dz` order. `set_heights` takes values in that order or one scalar for all bars. If you resize the grid through the core, both use flat grid order (v varies fastest). |
| `ax.quiver(X, Y, Z, U, V, W, length=1, arrow_length_ratio=, pivot="tail", normalize=False, color=, alpha=, label=)` | An arrow per point, `length` times the vector (`normalize=True`: all `length` long). The arrows are flat and face the eye |
| `ax.text(x, y, z, s, **kw)`, `ax.text2D(x, y, s, **kw)` | `text2D` takes fractions of the axes (`ax.transAxes`); see [Text and annotations](#text-and-annotations). 3D text always faces the viewer (no `zdir`) |
| `ax.set_zlabel`, `set_zlim`, `get_zlim`, `set_zticks` | |
| `ax.view_init(elev=None, azim=None)` | No `roll`; z is up |
| `ax.set_proj_type("persp" or "ortho", focal_length=None)` | |
| `ax.set_box_aspect(aspect)` | `None` is matplotlib's default box (4, 4, 3) |
| `ax.set_xscale`, `set_yscale`, `set_zscale`, `get_xscale()`, ... | As in 2D: `"linear"`, `"log"`, `"symlog"` (see [Scales](#scales-shared-axes-twins-and-aspect)) |
| `ax.set_aspect(aspect)`, `get_aspect()` | `"auto"`, `"equal"` (a data unit as long on all three axes), `"equalxy"`, `"equalxz"`, `"equalyz"`; a number raises. sextant sizes the box from the limits: `adjustable=` is accepted and not used |
| `ax.set_axis_off()`, `set_axis_on()`, `ax.axison` | Off hides every axis (lines, ticks, labels, grid) and the panes; `axison` is true only while all are on |
| `ax.xaxis`, `yaxis`, `zaxis`: `set_visible(b)`, `get_visible()`, `set_major_formatter(f)`, `get_scale()` | One axis at a time; the formatter as in 2D |
| `ax.minorticks_on()`, `minorticks_off()` | On all three axes |
| `ax.computed_zorder` | `True` (the default) sorts by depth alone; `False` follows `zorder` ([Draw order](#draw-order)) |

The panes are not objects: `ax.xaxis.pane`, `set_pane_color` and `pane.fill` are not mapped. Hide panes on the core:
`ax.core.set_box_visible("xy", False)` (or `set_box_visible(False)` for all three), colour them with
`ax.core.set_box_style(pane_color=...)`.

---

## Polar axes

```python
fig = plt.figure()
ax = fig.add_subplot(projection="polar")
theta = np.linspace(0, 4 * np.pi, 400)
ax.plot(theta, theta / (4 * np.pi))
ax.set_theta_zero_location("N")
ax.set_theta_direction(-1)
ax.set_rmax(1.2)
```

`projection="polar"` (or `polar=True`) on `add_subplot`, `subplot`, `subplots(subplot_kw=)` or `plt.axes`, and
`plt.polar(theta, r)`, give a polar axes over the core [`PolarAxes`](api.md#polar-axes). Its data is (θ, r),
θ in radians; angles are in degrees where matplotlib's are (`set_thetagrids`, `set_thetamin`/`set_thetamax`,
`set_rlabel_position`, the zero location's offset).

| Call | Notes |
|---|---|
| `plot`, `step`, `scatter`, `bar`, `fill`, `fill_between`, `text`, `annotate` | As on a 2D axes, in (θ, r); a `bar` is a ring sector `width` radians wide, without error bars |
| `set_rlim`, `set_rmin`, `set_rmax`, `set_ylim`, `set_rticks`, `set_rgrids`, `set_rlabel_position` | `plt.rgrids(radii, labels=None, angle=None)` |
| `set_thetagrids(angles, labels=None)`, `set_xticks`, `set_thetamin`, `set_thetamax`, `set_thetalim`, `set_xlim` | `plt.thetagrids(...)`; a sector when the span is under 360° |
| `set_theta_zero_location(loc, offset=0)`, `set_theta_offset`, `set_theta_direction` | `loc` `"N"`, `"NW"`, `"W"`, …; direction `1`/`-1` or `"clockwise"` |
| `grid`, `set_title`, `legend`, `set_facecolor` | |

`set_rorigin`, a log r axis and error bars raise: sextant draws a linear r from the centre.

**`fill` in polar differs from matplotlib.** sextant runs a polygon's edges straight in (θ, r), so it bends
with the circles, where matplotlib draws them straight on screen. A closed curve given as many points looks
the same, but few points (a radar chart) do not: the fill follows arcs and spirals between them. For a region
from the centre out to a curve, use `fill_between(theta, 0, r)`: it fills inside the curve (its edges still
follow (θ, r), as matplotlib's own polar `fill_between`). Give a radar chart more points per side for straight
edges.

---

## Draw order

Objects draw in ascending `zorder`, equal ones in call order, with matplotlib's defaults: images and meshes
(`imshow`) 0, patches and collections (`tripcolor`, `pcolor`, `pcolormesh`, `hist2d`, `hexbin`, `contourf`, `bar`, `fill_between`,
`stackplot`, `scatter`, spans, `pie`) 1, lines (`plot`, `contour`, reference lines, error bars) 2. So a line stays above an
`imshow` drawn after it. Every 2D plotting call takes `zorder=`, and the handles have `set_zorder(z)` and
`get_zorder()`; a `zorder` is any finite float, as in matplotlib. Texts always draw above the data (their
`get_zorder()` reads 3).

A 3D axes sorts by depth and ignores `zorder` while `ax.computed_zorder` is `True`, mplot3d's default. Set it to
`False` (or pass `add_subplot(projection="3d", computed_zorder=False)`) and a higher `zorder` draws over a
lower one whatever their depth, depth still sorting artists of equal `zorder`; texts stay above the scene,
ordered the same way among themselves.

```python
ax = fig.add_subplot(projection="3d", computed_zorder=False)
ax.plot_surface(X, Y, Z, cmap="viridis", alpha=0.6, zorder=1)
ax.scatter(xs, ys, zs, c="red", zorder=2)          # over the surface from any angle
```

---

## Decoration

On axes (2D and 3D): `set_title`, `set_xlabel`, `set_ylabel` (with `fontsize=` and `color=`), `get_title`, `get_xlabel`,
`get_ylabel`; `set_xlim`/`set_ylim` (positional, a pair, or `left=`/`right=`/`bottom=`/`top=`),
`get_xlim`/`get_ylim`, `invert_xaxis`, `invert_yaxis`; `set_xticks(ticks, labels=None)`,
`set_yticks`, `set_xticklabels`/`set_yticklabels` (after `set_xticks`/`set_yticks`); `grid(visible=None,
color=, linestyle=, linewidth=, alpha=)`; `legend(handles=None, labels=None, reverse=False, loc=None, fontsize=None, frameon=None, ncols=None, ncol=None, title=None, title_fontsize=None, title_color=None, bbox_to_anchor=None, borderaxespad=None)`;
`ax.set_facecolor(color)` (2D); `ax.set(title=..., xlabel=..., xlim=..., ...)`.

On 2D Cartesian axes, `ax.tick_params(axis="both", which="major", ...)` takes `colors`, `color`,
`labelcolor`, `labelsize`, `labelrotation` (or `rotation`),
`length`, `width` and `labelbottom`/`labeltop`/`labelleft`/`labelright` (`which="minor"` sets the minor mark
length only; `direction` and `pad` raise), also as `ax.xaxis.set_tick_params(...)`.
Use `reset=True` to restore defaults for the selected axes and tick groups before applying new options.
Major and minor marks share colour and width, so either group resets both. Only a major reset restores
label styles. Tick positions and minor tick visibility stay unchanged.

Also available: `ax.xaxis.label.set_color()`/`set_fontsize()` and `ax.label_outer()`. `set_xticks([])` hides the
ticks and their labels, as in matplotlib (the core API's `set_xticks([])` means automatic ticks).

`fig.figimage(X, xo=0, yo=0)` and `plt.figimage` place unscaled scalar or RGB(A) pixels
at a lower-left pixel offset. Use `layer="foreground"` to cover cells instead of sitting
behind them. `origin` controls row order. Scalar images take `cmap`, `norm`, `vmin`, `vmax`;
`alpha` multiplies opacity. The handle in `fig.images` supports `set_data`, `set_offset((x, y))`,
`set_alpha`, `set_cmap`, `set_clim`, `set_norm`, `set_visible`, `set_zorder` and `remove`.
`resize=True` is not supported. Neither figure decoration needs an axes.

`fig.text(x, y, s)` and `plt.figtext(x, y, s)` take bottom-left figure fractions (`fig.transFigure`),
not axes or data coordinates. They accept multiline math, `ha`, `va`, `rotation`, `bbox`, `alpha` and
`zorder` among figure texts. The returned handle in `fig.texts` supports `set_text`, `set_position`,
`set_color`, `set_fontsize`, `set_rotation`, `set_ha`, `set_va`, `set_bbox`, `set_alpha`, `set_zorder`,
`set_visible` and `remove`. No axes are created.

`fig.supxlabel(t, **kw)` and `fig.supylabel(t, **kw)` label the entire grid below and
on the left. Each returns a handle with `set_text`, `set_color`, `set_fontsize` (points),
`set_visible` and `remove`. Repeating a call updates the same handle. Hiding a label
releases its band and keeps the text on the handle until shown again. Free axes stay put.

On the figure: `fig.suptitle(t, fontsize=None)`, `fig.colorbar(mappable=None, ax=None, label="",
orientation="vertical")`, `fig.set_facecolor(color)`/`get_facecolor()`. `facecolor=` on `plt.figure()`
colours the figure as it is made, and on `fig.add_subplot()` the axes.

**Math.** Titles, labels, legend entries, tick labels and texts take `$...$` math, a large subset of
matplotlib's mathtext, fractions, roots and accents included ([api.md](api.md#math-in-text)).
`plt.figure(mathtext=False)` turns it off for a figure; `plt.figure(math_fontset="cm")` (or `"stix"`,
`"stixsans"`, `"dejavusans"`, `"dejavuserif"`, `"custom"` with `math_font_path=`) chooses the font math is drawn
in (or `rcParams["mathtext.fontset"]`, read when a figure is made);
`parse_math=False` turns it off for one `text()` or `annotate()` (on a title or label it raises, pointing to
the figure's switch). `usetex=True` raises: sextant draws its own math, with no LaTeX. Math that does not parse
is drawn as written, with a `RuntimeWarning`.

The same through `plt`: `title`, `xlabel`, `ylabel`, `xlim`, `ylim` (no arguments: get), `xticks`, `yticks`,
`grid`, `legend`, `suptitle`, `colorbar`. On 2D Cartesian axes, `plt.xticks(rotation=angle)` and
`plt.yticks(rotation=angle)` rotate existing labels. `set_xticklabels` and `set_yticklabels` also take `rotation=`.
An empty label list hides the labels.

**Colorbars** belong to the colour-mapped object in sextant: `plt.colorbar()` (or `fig.colorbar(im)`) turns
on the colorbar of the last (or given) colour-mapped object, and `label=` titles it. `orientation="horizontal"`
puts the axes' colorbars below the frame. Passing `colorbar=True` to `imshow`, `scatter` or a surface does the
same at once. A `contourf`'s colorbar is stepped at its levels; `fig.colorbar(h[3])` takes `hist2d`'s image.

### Spines

```python
ax.spines[["top", "right"]].set_visible(False)
ax.spines["left"].set_color("tab:red")
```

`ax.spines["left"]` (`"right"`, `"top"`, `"bottom"`), a list of them or `[:]` take `set_visible`,
`set_linewidth`, `set_color`/`set_edgecolor` and `set_alpha`. Visibility and colour belong to each edge
alone; the line width is one for the whole frame. On a twin, its own edge (right on a `twinx()`, top on a
`twiny()`) is the twin's and the others are the host's. `set_position` and `set_bounds` raise.

---

## Scales, shared axes, twins and aspect

| Call | Notes |
|---|---|
| `ax.set_xscale(value, **kw)`, `set_yscale`, `get_xscale()`, `get_yscale()`, `plt.xscale()`, `plt.yscale()` | `"linear"`, `"log"`, `"symlog"` with `base`, `linthresh`, `linscale`; `subs` and `nonpositive` are dropped (sextant's log clips by itself) |
| `autoscale(enable=True, axis="both", tight=None)` | Follow the data or freeze the limits. `tight=True` clears margins on axes set to follow |
| `margins(*margins, x=None, y=None, tight=True)` | Read both margins or set one or both as fractions of the data span |
| `locator_params(axis="both", tight=None, nbins=)` | Set the target number of intervals on automatic ticks. `nbins="auto"` restores 7 |
| `semilogx(...)`, `semilogy(...)`, `loglog(...)` | Axes method and `plt.` function |
| `ax.xaxis.set_major_formatter(f)`, `ax.yaxis...` | A format string (`"%.1f"`), `FormatStrFormatter` or `StrMethodFormatter` (`"{x:.2f}"`). `ScalarFormatter`/`LogFormatter` restore the default; a `FuncFormatter` raises `TypeError` |
| `minorticks_on()`, `minorticks_off()`, `grid(which="minor"\|"both")` | sextant's minor grid takes the major grid's style, so `which="minor"` alone turns the grid on |
| `subplots(sharex=, sharey=)`, `add_subplot(sharex=, sharey=)`, `ax.sharex(other)`, `ax.sharey(other)` | One set of limits and one scale per group; inner tick labels hide by themselves. There is no unsharing |
| `ax.secondary_xaxis('top', functions=(forward, inverse))`, `ax.secondary_yaxis('right', functions=...)` | A converted edge, not another axes. Each function is called once with a NumPy vector. `domain=` defaults to the visible range at the call (including aspect widening, before adding the edge), `count=1025` in primary scale space. No extrapolation, automatic resampling or callbacks on replay. Repeat to replace the conversion. Use `set_xlabel`, `set_xticks`, `set_xscale` (y variants on the right), `set_visible` and `remove`; `.core` exposes [native styling and conversions](api.md#secondary-axes). |
| `ax.twinx()`, `ax.twiny()`, `plt.twinx(ax=None)`, `plt.twiny(ax=None)` | The twin is in `fig.axes` and `plt.` makes it current. sextant has one twin per side, so a second call returns the same one |
| `ax.set_aspect(aspect, adjustable=None)`, `get_aspect()`, `set_adjustable()`, `get_adjustable()` | `aspect` is `"auto"`, `"equal"` or a number; `anchor` only `"C"` |
| `ax.axis(arg)`, `plt.axis(arg)` | `"equal"` (limits widen), `"scaled"`/`"image"` (frame shrinks), `"square"`, `"auto"`, `"on"`/`"off"`, a `[xmin, xmax, ymin, ymax]` list; `"tight"` raises |
| `ax.set_axis_off()`, `set_axis_on()`, `ax.axison` | Off hides the frame, ticks, labels, grid and background, as matplotlib |
| `ax.xaxis.set_visible(b)`, `ax.yaxis...`, `get_visible()` | One axis: its spine, ticks, labels, title and grid lines; the other axis stays. On a twin, its shared axis is the host's |

Differences that are sextant's design:

- `locator_params(nbins=N)` targets N intervals. Rounding the step can give more; `"auto"` restores the
  default target of 7. `tight` has no effect: limits are never rounded to ticks.
- **A twin shares the cell.** Its title, legend (which lists both axes' series, in call order), colorbars and
  shared axis belong to the host: `set_title()`, `legend()` and the shared axis' label, ticks and format called
  on the twin act on the host. Objects of both axes draw in call order, not the twin on top. A twin's own axis
  is hidden by `axis("off")` on the twin only.
- An event over a twinned axes reports `inaxes` as the last twin made, with that twin's `xdata`/`ydata`.
- `imshow` keeps its frame unless you pass `aspect=`, whatever matplotlib's `aspect="equal"` default.
- `fill_between(interpolate=True)` runs a region on only where the curves really cross.

---

## Text and annotations

```python
ax.text(5, 0.8, "peak", ha="center", fontsize=12)
ax.text(0.02, 0.95, "run 41", transform=ax.transAxes, va="top")
ax.annotate("first peak", xy=(t0, y0), xytext=(30, 20), textcoords="offset points",
            arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0.2"),
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray"))
```

`text(x, y, s, fontdict=None, *, transform=None, **kw)` and `annotate(text, xy, xytext=None, xycoords="data",
textcoords=None, arrowprops=None, **kw)`, on the axes and through `plt`. Both return a `Text`.

- **Where:** `transform` is `ax.transData` (the default) or `ax.transAxes`. `xycoords` is `"data"` or
  `"axes fraction"` (an arrow needs `"data"`); `textcoords` adds `"offset points"` and `"offset pixels"`.
- **Text keywords:** `fontsize`/`size` (points, or `"small"`, `"large"`, ...), `color`, `alpha`,
  `ha`/`horizontalalignment`, `va`/`verticalalignment`, `rotation` (degrees, `"horizontal"`, `"vertical"`),
  `linespacing`, `clip_on`, `fontdict`, and `bbox` (`boxstyle`, `pad`, `facecolor`/`fc`, `edgecolor`/`ec`,
  `linewidth`/`lw`, `alpha`); every box draws square. sextant's own [TextOptions](reference.md#textoptions)
  names pass through.
- **`arrowprops`:** an `arrowstyle` among `-`, `->`, `-|>`, `<-`, `<|-`, `<->`, `<|-|>`, `|-|`, `-[`, `]-`,
  `]-[`, `fancy`, `simple`, `wedge` (the last three draw a filled head), with `head_length`/`head_width`;
  without one, matplotlib's default arrow (`width`, `headwidth`, `headlength`). Also `color`, `linewidth`,
  `linestyle`, `shrinkA`/`shrinkB`, and `connectionstyle="arc3,rad=..."`; other connection styles raise.

A text keeps a constant size on screen, never widens the limits, and is hidden while its data position is out
of view (`clip_on=True` cuts it at the frame instead).

---

## Colours, sizes and format strings

**Colours** accept what matplotlib accepts: `"C0"`–`"C9"`, `"tab:blue"` and the other tab10 names, the
single letters `b g r c m y k w`, `"#rgb"`, `"#rgba"`, `"#rrggbb"`, `"#rrggbbaa"`, grey levels as strings
(`"0.5"`), RGB/RGBA tuples, `"none"`, and the common CSS names with matplotlib's values (`"green"` is
`#008000`). Other names are looked up in matplotlib's table when matplotlib is installed.

**Sizes are in points**, as in matplotlib: a `figsize` in inches is the figure size at 100 dpi, and
`linewidth`, `markersize`, `fontsize`, `capsize` and `elinewidth` are points. Scatter `s` is a marker area in
points², default 36, one value or one per point.

**dpi**: `plt.figure()` saves 640×480 by default, and `dpi=200` (on the figure or in `savefig`) doubles it, as
in matplotlib.

**Format strings** combine a colour, a marker and a line style in any order (`"r--"`, `"o"`, `"k:"`,
`"C2-."`). sextant draws sixteen marker shapes, and matplotlib's codes map onto them: `o` circle, `s` square,
`^ v < >` the triangles, `D d` diamond, `*` star, `p` pentagon, `h H` hexagon, `x` and `+` the thin line
crosses, `X` and `P` the filled ones, `| _` the line markers. A few have only a stand-in: `. , 8` draw circles
and `1 2 3 4` triangles.

---

## Changing what is drawn

The returned handles have the usual setters:

| Handle | Methods |
|---|---|
| `Line2D` | `get_data`, `set_data`, `get_xdata`, `set_xdata`, `get_ydata`, `set_ydata`, `get_color`, `set_color`, `set_linewidth`, `set_linestyle`, `set_alpha`, `get_drawstyle`, `set_drawstyle`, `get_label`, `set_label` |
| `PathCollection` (scatter) | `get_offsets`, `set_offsets`, `get_array`, `set_array`, `get_sizes`, `set_sizes`, `set_clim`, `set_cmap` |
| `FillBetweenPolyCollection` (fill_between) | `set_data(t, f1, f2, *, where=None)`, `get_data` (sextant's), `get_facecolor`, `set_facecolor`, `get_edgecolor`, `set_edgecolor`, `set_color`, `set_linewidth`, `set_linestyle`, `set_alpha` |
| `StackLayer` (stackplot) | The layer's own: `get_label`, `set_label`, `get_facecolor`, `set_facecolor`, `set_color`, `get_data` (sextant's: x and the layer's own values, not stacked), `set_data(t, f1, f2=None)` (the layer's values, `f1` or the thickness `f2 - f1`; the layers above restack). The whole stack's: `get_edgecolor`, `set_edgecolor`, `set_linewidth`, `set_linestyle`, `set_alpha`, `set_zorder`, `set_visible`, `remove()` |
| `Quiver` | `X`, `Y`, `U`, `V`, `N`, `set_UVC(U, V, C=None)`, `get_offsets`, `set_offsets`, `get_array`, `set_array`, `set_clim`, `set_cmap`, `set_color`, `set_alpha` |
| `RefLine` (axhline, axvline) | `get_xdata`, `set_xdata`, `get_ydata`, `set_ydata`, `get_color`, `set_color`, `set_linewidth`, `set_linestyle`, `set_alpha` |
| `Span` (axhspan, axvspan) | `get_span`, `set_span(lo, hi)` (sextant's), `get_facecolor`, `set_facecolor`, `set_edgecolor`, `set_linewidth`, `set_alpha` |
| `AxesImage` (imshow, pcolormesh, matshow, image spy, hist2d) | `get_array`, `set_data` (except a counted hist2d), `set_clim`, `set_cmap`, `get_extent` |
| `TriMesh` (tripcolor, hexbin), `PolyQuadMesh` (pcolor) | `get_array`, `set_array` (one value per vertex, drawn hexagon or cell respectively). `hexbin` also has `get_offsets` for centres |
| `LineCollection`, `EventCollection` | `get_segments`, `set_segments`; events also have `get_positions`, `set_positions` |
| `StepPatch` | `get_data`, `set_data(values=, edges=, baseline=)` |
| `AxLine` | `get_xy1`, `set_xy1` and either `get_xy2`, `set_xy2` or `get_slope`, `set_slope` |
| `Rectangle`, `Ellipse` | `set_width`, `set_height`, `set_angle`; `set_xy` and `set_bounds` for rectangles, `set_center` for ellipses |
| `ContourSet` (contour, contourf) | `levels`, `set_clim`, `set_cmap` |
| `PieWedge` (pie) | `theta1`, `theta2`, `r`, `center`, `get_label`, `set_label`, `set_facecolor`, `set_alpha` |
| `BarContainer` (bar, hist, bar3d) | `datavalues`, `set_heights(heights)` (sextant's; matplotlib changes bars one by one) |
| `Path3D` (3D plot, scatter) | `get_data_3d`, `set_data_3d` (a scatter keeps its per-point colours while the point count holds; a new count drops them) |
| `Surface3D` | `set_cmap` |
| `Text` (text, annotate, 3D text) | `get_text`, `set_text`, `get_position`, `set_position`, `set_color`, `set_fontsize`, `set_rotation` |

For animation, line `set_data` and `set_ydata`, scatter `set_offsets` and quiver `set_UVC` update the plot
in place. Editing a collection of segments can redraw the axes if the grouping changes. Style setters
(`set_color`, `set_linewidth`, `set_clim`, `colorbar()`) can redraw the axes from scratch,
which resets a view panned or zoomed in the window.

Every handle also has `set_zorder()`/`get_zorder()` ([Draw order](#draw-order)).

### Hiding artists

Every handle has `set_visible(b)` / `get_visible()`, and the plotting calls take `visible=`. Hiding is cheap
like a data setter. For a `plot()` with markers it hides both the line and its markers; for `hist()`, every
bar in that container; for any layer of a `stackplot()`, the whole stack. Unlike matplotlib, a hidden artist
leaves the automatic limits.

### Reading back

`ax.lines`, `ax.texts`, `ax.patches`, `ax.collections`, `ax.images` and `ax.get_children()` list the handles,
`ax.get_legend_handles_labels()` and `ax.get_legend()` the legend's, `ax.get_facecolor()` the background. As
in matplotlib, a `pie()`'s slices are in `ax.patches` and its label and percent texts in `ax.texts`.
`get_xbound()`/`set_xbound()` (and y) read and set the limits low to high, `xaxis_inverted()` tells.
`get_xticks()` and `get_xticklabels()` return ticks set with `set_xticks()`; automatic ticks are chosen at draw
time, so for them they raise a `RuntimeError`. `plt.setp(artist, **props)`, `plt.getp(artist, name)` and
`plt.findobj(match=None)` work on these handles.

---

## Settings: rcParams

```python
plt.rcParams["axes.grid"] = True
with plt.rc_context({"figure.figsize": (8, 4), "image.cmap": "magma"}):
    fig, ax = plt.subplots()
```

`plt.rcParams`, `plt.rc(group, **kw)`, `plt.rc_context()` (also a decorator) and `plt.rcdefaults()` hold
matplotlib's keys. sextant reads `figure.figsize`, `figure.dpi`, `figure.facecolor`, `axes.facecolor`,
`axes.grid`, `axes.prop_cycle` (colours) and `mathtext.fontset` when a figure or axes is made. Colour-mapped
plots, including `contour` and `contourf`, pick up changes to `rcParams["image.cmap"]` at plotting time
unless you supply `cmap=` or give `contour` a line colour with `colors=`. Setting another key stores it and
warns once.

**Colormaps:** `plt.colormaps` (also `plt.cm`), `plt.get_cmap(name)`, and the current image's `plt.gci()`,
`plt.sci(im)`, `plt.clim(vmin, vmax)`, `plt.set_cmap(name)` and the per-map shortcuts. `gray()`, `hot()`,
`hsv()`, `jet()`, `magma()`, `inferno()`, `plasma()` and `viridis()` work out of the box. The other 11
shortcuts listed under [Not supported](#not-supported) need their maps registered first. `set_cmap` changes
the current image and the default for future plots.

---

## Showing, animation and interactive mode

`plt.show(block=None)` shows every figure. In a script it blocks until all their windows are closed; at an
interactive prompt (REPL, `python -i`, IPython) it returns at once and the windows stay live. Figures stay
registered until `plt.close()`, or until the user closes a window `show()` opened.

**Interactive mode.** `plt.ion()` (or a prompt) makes `show()` non-blocking and sends every change to an open
window immediately. Otherwise changes reach an open window at `plt.draw()`, `plt.pause()`,
`fig.canvas.draw()`, `fig.canvas.flush_events()` or `plt.show()`. `plt.ioff()` and `plt.isinteractive()` as
in matplotlib.

**Animation** is the usual `pause` loop:

```python
x = np.linspace(0, 2 * np.pi, 200)
fig, ax = plt.subplots()
(line,) = ax.plot(x, np.sin(x))
ax.set_ylim(-1.2, 1.2)
for k in range(300):
    line.set_ydata(np.sin(x + k / 10))
    plt.pause(0.02)              # shows the window, updates it, handles events
```

`plt.pause(t)` shows figures not yet shown, brings open windows up to date and processes events for `t`
seconds. On macOS it is also what keeps the windows responding.

---

## Events

```python
def onclick(event):
    if event.inaxes is ax:
        print(event.button, event.xdata, event.ydata)

cid = fig.canvas.mpl_connect("button_press_event", onclick)
fig.canvas.mpl_disconnect(cid)
```

Event names: `button_press_event`, `button_release_event`, `motion_notify_event`, `scroll_event`,
`key_press_event`, `key_release_event`, `resize_event`, `close_event`, `pick_event`. `plt.connect()` and
`plt.disconnect()` act on the current figure.

The event follows matplotlib's conventions: `x`, `y` in pixels with `y` measured from the bottom; `inaxes` the
pyplot axes or `None`; `xdata`/`ydata` `None` away from data; `button` 1 (left), 2 (middle), 3 (right), and
`"up"`/`"down"` with `step` for the wheel; `key`; `dblclick`. A `pick_event` has `artist` (the handle that was
clicked, for objects drawn through pyplot) and `ind` (the point index, as an array); a click on a
`stackplot()` gives the layer's `StackLayer` and the layer index, one on a `pie()` the slice's wedge. sextant's own event is
`event.sextant_event`.

Callbacks run while the program waits in `plt.show()`, `plt.pause()` or `fig.canvas.flush_events()`, or at
an interactive prompt.

---

## Saving

```python
plt.savefig("figure.png")
fig.savefig("figure.svg")
fig.savefig("figure@2x.png", dpi=200)
fig.savefig(buffer, format="png")          # a file object
```

`fname` is a path or a file object; `format` is `"png"` or `"svg"` (by default the extension). In a PNG `dpi`
scales the picture; in an SVG it sets the resolution of the 3D images (by default twice the figure's dpi,
`dpi="figure"` for once). `facecolor=` and `transparent=True` recolour the figure background for that file
only (a transparent PNG or SVG). matplotlib's `bbox_inches`, `pad_inches`, `metadata` and similar keywords
are accepted and ignored. Saving needs no window.

**3D in SVG.** Each zorder group of a 3D axes is one image by default, with the box, ticks, labels and text
vector ([3d.md](3d.md#svg-output)). `vectorize=` (`True`, a 3D axes, an `(ax, zorder)` group or a list of
these) writes groups as polygons, `raster_res=` (a dpi, or a dict of axes and groups to dpi) as images, and
`plane_image="warped"` or `"affine"` places plane images in vector groups; they take pyplot axes. With
`computed_zorder=True` an axes is one group, so `(ax, z)` selects all of it; otherwise `z` must be the
`zorder` of one of its artists (a `ValueError` if not). `raster_res` is in the same dpi as `dpi=`.

```python
fig.savefig("scene.svg", dpi=300)                        # 3D images at 300 dpi
fig.savefig("scene.svg", vectorize=[(ax, 2)])            # the zorder=2 artists as polygons
```

---

## Jupyter

In a Jupyter kernel, pyplot behaves like matplotlib's inline backend: after each cell, every figure with
something on it is displayed as a PNG and closed. `plt.show()` in a cell displays at once. To get a live
window from a notebook instead, use the core API's `Figure.show()` ([api.md](api.md#interactive-sessions)).

---

## Reaching the core objects

Each pyplot figure or axes wraps a core sextant object, available as `.core`:

```python
fig, ax = plt.subplots()
ax.plot(x, y)
ax.core.set_axes_style(origin_x=0, origin_y=0)   # anything from the core API
fig.core.set_margins(left=60, right=20)
```

Calls made directly on `.core` are not replayed when a style setter redraws the axes
([Changing what is drawn](#changing-what-is-drawn)); make them after the pyplot calls, or prefer data setters.

`plt.axes_for(core_axes)` maps a core `Axes`/`Axes3D` (for example a core event's `inaxes`) back to its pyplot
axes.

---

## Not supported

These raise rather than draw something different:

- `quiverkey`, hatching, per-arrow `angles` or visible quiver outlines. An explicit `scale` cannot use
  dots or inches. An explicit shaft `width` takes `units` of `"width"`, `"height"`, `"dots"` or `"inches"`;
- `axline` outside data coordinates, or both `xy2` and `slope`. An infinite line has no finite x or y data;
- `plot` with neither a line nor a marker, or a property cycle other than colours. Pass only one group
  with `data=`. `fill` does not accept line styles or markers in its format string;
- `pie` with `shadow`, `rotatelabels` or a callable `autopct`. Use a format string instead;
- `violinplot` with `quantiles`, `side='low'` or `'high'`, a callable `bw_method`, or `'silverman'` with
  different nonempty sample sizes. `points` must be between 2 and 65536. Masked and non-finite samples
  are skipped;
- `boxplot` with `notch=True`, `boxprops`, `whiskerprops`, `capprops`, `bootstrap`, `usermedians`,
  `conf_intervals`, `autorange=True` or `meanline=True`. `medianprops` takes only `color` and `linewidth`;
  `flierprops` and `meanprops` take `marker`, `markersize`, `color`, `markerfacecolor` and `markeredgecolor`.
  `sym` cannot connect fliers with a line. On a median, whisker or cap, `set_visible()` and `set_zorder()`
  affect the whole box, even with `showbox=False`. Whiskers and caps cannot be styled separately. With
  `patch_artist=True` a box's outline and whiskers take its fill colour (black in matplotlib). A box, its
  median, whiskers and caps cannot be removed individually. Masked and non-finite samples are skipped;
- `hlines` and `vlines` with per-segment widths, alpha or line styles. Give one colour or one per
  segment. `set_segments` takes two endpoints per segment;
- different widths, line styles or alpha for `eventplot` rows of the same colour, or different line
  styles for same-colour strokes in `stem`. Each colour shares one stroke when plotted;
- custom dash patterns (`dashes` or dash tuples), transforms and colour mapping on these line
  collections, `stairs` and `triplot`. Use a named line style and explicit colours instead;
- `stem(use_line_collection=...)` (stems are always a collection); `stairs(fill=True, baseline=None)`
  or a `facecolor` on unfilled stairs;
- `broken_barh` or `grouped_bar` with hatches, dashed outlines, transforms or mapped colours. Use numeric
  coordinates (no date or categorical unit conversion) and explicit colours. `broken_barh` cycles face colours
  but takes one edge colour, line width and alpha for the strip. `grouped_bar` cycles face and edge colours and
  line widths by dataset, with one alpha. Its `error_kw` takes `ecolor`, `elinewidth` and `capsize`.
  Unlike Matplotlib, `grouped_bar` omits empty datasets from the legend but keeps their labels on the handles;
- `bar_label` with explicit alignment, or `bar_label` and `pie_label` with text styles unavailable on `text()`
  (such as `fontweight` or `usetex=True`). Labels are independent texts at fixed data positions; a centered
  bar label uses the segment's data midpoint, not the visible rectangle's midpoint after clipping or nonlinear
  scaling. Editing a bar or wedge does not move its labels. The limits keep
  the room made for `pie_label` texts when those are edited or removed. As with other 2D texts, they draw above the data
  and cannot be picked. Use a `BarContainer` or the whole result of `pie()` from the same axes;
- `hist(histtype="step")`, `hist(edges=...)` or a `hist` on polar axes. Pass increasing finite edges as `bins`.
  `histtype="stepfilled"` still draws bars. `tick_label` is supported for a single dataset only;
- per-point `scatter` outlines: give one `linewidths` value and one `edgecolors` colour, `"face"`, or `"none"`.
  Put scalar bounds on a `norm` object itself, not alongside it as `vmin`/`vmax` (named norms can take bounds);
- `errorbar(errorevery=...)` with slices or fancy indices: give an integer step or a `(start, step)` pair;
- unfilled or hatched `Rectangle` and `Ellipse` patches, or transforms outside data coordinates. Ellipses use a
  128-vertex polygon in data coordinates, so the edges are straight between those vertices;
- `data=` does not resolve inputs to calls that lack named-data lookup in matplotlib, such as `tripcolor`,
  `triplot`, `matshow`, `spy`, or 3D lines and surfaces. Give the arrays directly. `plot` and `fill` take
  one group per call with `data=`; use more calls or pass the arrays directly for several groups;
- `ecdf` with horizontal orientation, `drawstyle` or `ds`, empty, masked or non-finite samples, or non-finite weights;
- `hexbin` with `C` or an explicit `reduce_C_function` (counts only), integer or sequence `bins` (only
  `None` and `"log"`), log x or y binning, `marginals=True`, a `colorizer`, or `alpha` other than 1.
  Hexagons have no separate stroke: use `edgecolors="face"` or `"none"`, or zero `linewidths`;
  requesting a visible outline raises. Each grid dimension must be positive (`gridsize=1` gives zero rows);
- a curvilinear `pcolor`, `pcolormesh`, `contour` or `contourf` mesh. For `hexbin`, use `gridsize` and
  `extent` instead of `xbins`, `ybins`, `xrange` or `yrange`. Do not combine `mincnt` with `cmin`;
- `tripcolor` without Gouraud shading or with values per face. A `TriMesh` has no rectangular extent.
  `triplot` cannot override a triangulation's triangles or mask;
- multiple line colours on `contour`, `colors` on `contourf`, dashed contours, extended ends or hatches.
  `origin` and `extent` require the form without X and Y. `clabel` cannot select levels or turn off inline labels;
- `pcolor` with visible cell outlines, hatching or shading other than `'flat'`, `'nearest'` or `'auto'`.
  Coordinates must be finite and strictly monotone. Give edges for a single row or column when supplying
  coordinates. As for other heatmaps, a label names the object but there is no legend key; use a colorbar;
- `pcolor`, `matshow` and image-style `spy` with RGB(A) input, a `colorizer` or `alpha` other than 1.
  Use a nonempty scalar matrix (masked and non-finite cells are missing; `spy` counts them as zero) or `imshow` for RGB(A);
- `matshow` or upper-origin `spy` after `twiny()`: the twin uses the top axis needed for column labels;
- `matshow` with interpolated pixels, `spy` with `interpolation` or a connecting line, or either with a custom
  `extent`. `spy(precision='present')` requires sparse input. Marker-style `spy` has no separate marker
  edge colour or width. Matrix ticks are fixed to the original grid,
  with marks only on the labelled side. `matshow(fignum=...)` reuses an existing figure's current axes
  rather than overlaying another axes;
- `fill` and `arrow` with open or unfilled polygons or transforms outside data coordinates. Each polygon
  needs at least three finite vertices; split paths at missing values before calling `fill`;
- `autumn()`, `bone()`, `cool()`, `copper()`, `flag()`, `pink()`, `prism()`, `spring()`, `summer()`,
  `winter()` and `nipy_spectral()` unless the corresponding colormap is registered. The other named
  shortcuts use built-in maps; see `plt.colormaps` for the available names. Like `set_cmap()`, they
  raise if the current image is RGB(A), which has no scalar colormap;
- negative margins (matplotlib allows values above −0.5); margins on 3D or polar axes;
- `tick_params`, tick label rotation and `locator_params` on 3D or polar axes; `labelrotation=("auto", angle)`;
  tick directions, padding or per-side tick marks on 2D axes;
  `locator_params` keywords other than `axis`, `tight` and `nbins` (such as `integer`, `steps` or `prune`);
- `set_xticks(..., minor=True)` and `set_yticks(..., minor=True)` raise `NotImplementedError` rather than replacing major ticks.
- `set_xticklabels(..., minor=True)` and its y equivalent, or a nonempty label list of the wrong length.
  For explicit tick labels, the only supported text property is `rotation`, including in `fontdict`.
  Set explicit ticks before setting their labels. The axes cannot read back automatic ticks or labels;
- `set_xticks(..., rotation=...)` and `set_yticks(..., rotation=...)`: use `tick_params` or rotate the labels
  with `set_xticklabels` or `set_yticklabels` after setting the ticks;
- scales other than linear, log and symlog, `axis("tight")`, aspect anchors other than `"C"`, or moving or
  trimming spines. Set aspect on the host, not a twin. `adjustable="datalim"` needs an unshared axis;
- in polar axes: `set_rorigin`, a nonlinear r axis, axis titles or error bars. `plt.polar` cannot replace a
  nonpolar current axes. `thetagrids` and `rgrids` need polar axes;
- `bar3d` with missing or repeated grid positions, nonzero camera roll, a vertical axis other than z,
  numeric 3D aspect, `Axes3D.plot` with `zdir` other than `"z"` or `norm` without `colors`, `zdir` on 3D
  text or a `text2D` transform other than `transAxes`;
- a `FuncFormatter` or a tick format that cannot be expressed as one printf value. `usetex=True` and
  `parse_math=False` on titles or labels raise. Use `figure(mathtext=False)` to turn math off throughout;
- text transforms outside data or axes coordinates, annotation arrows pointing outside data coordinates,
  or connection styles other than `arc3`. See [Text and annotations](#text-and-annotations) for arrow heads;
- `colorbar` without a colour-mapped object,
  `clim` without a suitable image, or `setp` without properties to set;
- `set_dpi` after creation, sharing 3D or polar axes, other projections, or subplot positions that do not fit
  the figure's grid ([Figures and axes](#figures-and-axes)).

Some options do **not** raise. Layout calls have no effect. Scalar `imshow`, `pcolormesh` and contours warn
and ignore unsupported alpha values. `errorbar` ignores `capthick`, `barsabove` and limit flags. Legend
options such as `shadow`, `fancybox` and `markerscale` are accepted but ignored.
