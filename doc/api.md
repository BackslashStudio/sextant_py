# sextant for Python: API guide

```python
import sextant
```

This guide covers the core API: figures, 2D plots, saving, the window, live updates and events. 3D has its
own page, **[3d.md](3d.md)**. Every keyword option, enum and data class is tabulated in
**[reference.md](reference.md)**. matplotlib-style code (`import sextant.pyplot as plt`) is in
**[pyplot.md](pyplot.md)**. Installing is in **[install.md](install.md)**.

The core API follows sextant's C++ API name for name, so the C++ documentation applies too, read through the
[conventions](#conventions) below.

**Contents**

- [The model](#the-model)
- [Conventions](#conventions): [options](#options-are-keyword-arguments) · [enums](#enums-are-strings) ·
  [colours](#colours) · [arrays](#arrays) · [tuples](#tuples) · [typing](#typing)
- [2D plot types](#2d-plot-types): [line](#line) · [scatter](#scatter) · [scatter_z](#scatter_z) ·
  [bar](#bar) · [hist](#hist) · [ecdf](#ecdf) · [box_whisker](#box_whisker) · [violin](#violin) ·
  [heatmap and imshow](#heatmap-and-imshow) · [imshow_rgb](#imshow_rgb) ·
  [heatmap_rec](#heatmap_rec) · [heatmap_tri](#heatmap_tri) · [hist2d](#hist2d) · [hist_hex](#hist_hex) ·
  [fill](#fill) · [stack](#stack) · [bar_stack](#bar_stack) · [quiver](#quiver) ·
  [axline and axspan](#axline-and-axspan) · [shapes](#shapes) · [pie](#pie)
- [Error bars](#error-bars)
- [Contours](#contours)
- [Colormaps](#colormaps): [colour norms](#colour-norms)
- [Titles, legends, colorbars and ticks](#titles-legends-colorbars-and-ticks)
- [Scales, shared and twin axes](#scales-shared-and-twin-axes): [log and symlog](#log-and-symlog-axes) ·
  [tick formats and minor ticks](#tick-formats-and-minor-ticks) · [shared axes](#shared-axes) ·
  [twin axes](#twin-axes) · [equal aspect](#equal-aspect)
- [Text and annotations](#text-and-annotations)
- [Math in text](#math-in-text)
- [Styling](#styling)
- [Layout](#layout): [subplots and spans](#subplots-and-spans) · [free cells and insets](#free-cells-and-insets) · [sizing a figure](#sizing-a-figure)
- [Polar axes](#polar-axes)
- [Saving and rendering](#saving-and-rendering)
- [Style files](#style-files)
- [Jupyter and IPython display](#jupyter-and-ipython-display)
- [The window](#the-window): [show() and waiting](#show-and-waiting) · [interactive sessions](#interactive-sessions) ·
  [what the window offers](#what-the-window-offers)
- [Live updates](#live-updates)
- [Events](#events)
- [Objects and ids](#objects-and-ids)
- [Reading back](#reading-back): [error bars](#error-bars-after-the-call) · [options](#options-after-the-call)
- [Threads](#threads)
- [Errors and warnings](#errors-and-warnings)
- [Lifetime](#lifetime)

---

## The model

A `Figure` is a window, or an image file. Inside it is a grid of cells, each holding an `Axes` (a 2D plot
area) or an `Axes3D` (a 3D scene, see [3d.md](3d.md)). An `Axes3D` can in turn hold `Plane2D`s: 2D plot
areas placed in the scene.

```python
import numpy as np
import sextant

x = np.linspace(0, 10, 400)
fig = sextant.Figure(width=900, height=500, title="first plot")
ax = fig.axes()                      # the single axes of a 1x1 grid
ax.line(x, np.sin(x), name="sin").grid().legend()
fig.savefig("first.png")             # no window needed
fig.show()                           # in a script: blocks until the window is closed
```

Every plotting and decorating method of `Axes` returns the axes itself, so calls chain:

```python
(fig.axes()
    .line(x, y, name="signal")
    .scatter(px, py, name="samples")
    .set_title("Run 41")
    .legend()
    .grid())
```

**Data is copied.** Each call copies what it needs, so you can reuse or change your arrays afterwards. To
change what is plotted, use [`set_<kind>_data()`](#live-updates).

**Draw order.** Objects draw in the order of the calls, unless a `zorder` says otherwise: every 2D plotting
call takes `zorder=`, an integer (0 by default), and objects draw in ascending `zorder`, equal ones in call
order. The window, PNG, SVG, planes, twins and the hover hint follow it; the legend and colorbars stay in call
order. In 3D, `zorder=` sorts the scene into groups instead ([3d.md](3d.md#zorder-groups)).

```python
ax.bar(x, h).line(x, trend, zorder=-1)       # the line goes behind the bars
ax.set_zorder(ax.last_object(), 2)           # ...and back in front: see Objects and ids
```

**Objects keep their identity.** `fig.axes() is fig.axes()`, and `fig.add_subplot(2, 2, 1)` returns the same
object every time it is asked for that cell. An `Axes` keeps its figure alive: a figure whose `Figure` object
you dropped stays open as long as you hold one of its axes.

---

## Conventions

### Options are keyword arguments

Each plotting call takes its options as keywords. They are the fields of the matching C++ options struct
(`LineOptions` for `line()`, and so on), listed with their defaults in [reference.md](reference.md):

```python
ax.line(t, volts, color="blue", linewidth=2, linestyle="--", name="channel A")
```

A misspelled option is an error, which lists the ones that exist:

```text
TypeError: line() got an unexpected keyword argument 'colour' (LineOptions fields: color, linewidth,
linestyle, name, show_legend, visible, zorder, alpha, loop, marker, markersize, drawstyle, errorbar, hint_labels)
```

A nested options struct is a dict: `errorbar={"capsize": 3, "color": "black"}`,
`margins={"left": 30, "right": 30}`.

Every method's docstring lists its keywords (`help(sextant.Axes.line)`).

**Calls that set a whole style reset the fields you leave out.** `set_axes_style()`, `legend()`,
`set_colorbar_style()`, `Figure.set_suptitle_style()`, `Figure.set_margins()`, and in 3D `set_box_style()`,
`set_camera()` and `set_default_camera()` each replace the complete style: the fields you do not name return to
their defaults, not to what an earlier call set. Pass everything you want in one call.

### Enums are strings

Wherever sextant takes an enum, pass its name as a string. Names are lower snake case, as listed in
[reference.md](reference.md#enums). Matching ignores case, `_`, `-` and spaces, so `"dash_dot"`, `"DashDot"`
and `"dashdot"` are the same; a few short aliases are taken as well:

| Enum | Aliases |
|---|---|
| `LineStyle` | `"-"` solid, `"--"` dashed, `":"` dotted, `"-."` dashdot, `""` none |
| `MarkerStyle` | matplotlib's codes: `"o"` circle, `"s"` square, `"^"` `"v"` `"<"` `">"` the triangles, `"D"`/`"d"` diamond, `"*"` star, `"p"` pentagon, `"h"` hexagon, `"X"` cross, `"P"` plus, `"x"` thin_cross, `"+"` thin_plus, `"\|"` vline, `"_"` hline, `""` none |
| `DrawStyle` | matplotlib's `"steps"`, `"steps-pre"`, `"steps-mid"`, `"steps-post"` |
| `QuiverPivot` | `"mid"` middle |
| `MathFontset` | matplotlib's `"stixsans"`, `"dejavusans"`, `"dejavuserif"` |
| `Colormap` | `"grey"`; any name with `"_r"` for the reversed map |
| `HAlign` | `"centre"` |
| `Projection` | `"ortho"`, `"persp"` |
| `EventKind` | matplotlib's event names, see [Events](#events) |

The same names are also available as `str`-valued enum classes, for discoverability and autocompletion:
`sextant.LineStyle.DASHED`, `sextant.Colormap.VIRIDIS`, and so on. A member *is* its string
(`sextant.LineStyle.DASHED == "dashed"`), so the two are interchangeable everywhere. Calls that return an enum
return a member. Calling the class resolves any accepted spelling: `sextant.LineStyle("--") is
sextant.LineStyle.DASHED`. (Marker codes are the one case-sensitive spelling: `"x"` and `"X"` are different
shapes.)

### Colours

A colour is one of:

- a name: `"red"`, `"blue"`, `"green"`, `"orange"`, `"purple"`, `"cyan"` (matplotlib's tab10 shades, so
  `"blue"` is `#1f77b4`), `"black"`, `"white"`, `"gray"`/`"grey"`;
- a hex string: `"#rrggbb"` or `"#rrggbbaa"`;
- a tuple or list of 3 or 4 floats in [0, 1]: `(0.2, 0.4, 0.9)`, `(0.2, 0.4, 0.9, 0.5)`.

Colours read back as `(r, g, b, a)` tuples. A plot call's `color` is `None` by default: the series takes the
next colour of the axes' [colour cycle](#colour-cycle). An error bar's `color` may also be `None`, meaning the
series' own colour. (`sextant.pyplot` understands matplotlib's wider set: `"C0"`, `"k"`, `"tab:blue"`, CSS names.)

### Colour cycle

A series plotted without a `color` takes the axes' next colour from a ten-colour cycle (matplotlib's tab10),
for `line`, `ecdf`, `scatter`, `bar`, `hist`, `fill` (and each layer of a `stack` or `bar_stack`), `quiver` without
`c`, and `axline`; a span takes none. Colour-mapped objects take no colour from it. `set_color_cycle()` replaces the
palette and restarts it; `[]` restores the default; `cla()` restarts it. Objects already plotted keep their
colour, and a twin continues its host's cycle.

```python
ax.set_color_cycle(["#264653", "#2a9d8f", "#e9c46a", "#f4a261", "#e76f51"])
ax.line(x, a).line(x, b).line(x, c)         # taken in turn
```

Lines are drawn in the order you plotted them, whatever their kind: a later heatmap covers an earlier line.

### Arrays

Every data argument takes anything numpy can turn into a float64 array: numpy arrays of any numeric dtype,
lists, tuples, ranges, pandas columns. An aligned, C-contiguous float64 array is used without a copy into a
temporary; a misaligned one is copied, and anything else goes through `numpy.asarray(x, dtype=float64)`. An array of the wrong dimensionality is a
`TypeError`; lengths that do not match are a `ValueError`.

**Sample grids have x first**: `heatmap`, `heatmap_rec` and `contour` take 2-D arrays of shape `(nx, ny)`, as
`numpy.meshgrid(x, y, indexing="ij")` lays them out, and in 3D `bar3d`/`surface` heights are
`(len(u), len(v))` and `isosurface`/`volume` values `(len(x), len(y), len(z))`. Pass `Z.T` for a grid in
matplotlib's `(ny, nx)` layout. Images (`imshow`, `imshow_rgb`) are `(rows, cols)`. Data read back comes as
numpy arrays that you own.

### Tuples

Small C++ structs are tuples: a range is `(lo, hi)`, a subplot span `(first, last)`, a figure size
`(width, height)`, a 3D point or box aspect `(x, y, z)`.

### Typing

The package ships type information (`py.typed`). A type checker (mypy, pyright) sees every keyword option
with its type, so `ax.line(x, y, colour="red")` or `linestyle="dashy"` is flagged before it runs. Enum
arguments are typed as the enum member or one of its canonical names and aliases; the case- and
separator-insensitive spellings work at run time but are type errors.

---

## 2D plot types

### line

```python
ax.line(x, y=None, *, err=None, **LineOptions) -> Axes
```

```python
ax.line(t, volts, color="blue", linewidth=2.0, linestyle="dashed", name="channel A")
ax.line(samples)                    # one argument: plotted against 0, 1, 2, ...
```

Line styles are `solid`, `dashed`, `dotted`, `dashdot` and `none`. `none` draws no stroke at all, and a series
set to it drops out of the legend. Dashing is honoured in the window, PNG and SVG alike.

`loop=True` adds a closing segment from the last point back to the first. It adds no point, so limits, hover
and the legend are unchanged. A NaN breaks the line: the next finite point starts a new segment.

`drawstyle` draws the line as steps (matplotlib's `drawstyle` and `step()`): `"steps_pre"`, `"steps_mid"` or
`"steps_post"` put the riser before, between or after each point. The vertices, hover and picks are still the
data's.

**Markers on a line.** `marker` (a [marker shape](#scatter), `"none"` by default) and `markersize` (a
diameter in pixels) draw a marker at each point in the line's colour, over the stroke, as matplotlib's
`plot(x, y, "o-")`; the legend key shows the stroke with its marker. With `linestyle="none"` the markers draw
alone. For outlines, hollow markers or a size per point, draw a `scatter()` over the same data. A
`PolarAxes`' `plot()` ignores them.

```python
ax.line(t, volts, marker="o", markersize=8, name="sampled")
```

Lines are the kind that scales: a million points pan and zoom smoothly.

### scatter

```python
ax.scatter(x, y, *, err=None, **ScatterOptions) -> Axes
```

```python
ax.scatter(px, py, color="orange", size=24, marker="diamond", alpha=0.6)
```

`size` is the marker's diameter in pixels and stays the same when you zoom. There are sixteen markers, as
matplotlib's `o s ^ v < > D * p h X P x + | _`: `circle`, `square`, `triangle`, `triangle_down`,
`triangle_left`, `triangle_right`, `diamond`, `star`, `pentagon`, `hexagon`, `cross`, `plus`, the line markers
`thin_cross`, `thin_plus`, `vline` and `hline` (stroked `edge_linewidth` thick), and `none`. One colour per
series.

**A size per point** makes a bubble chart: `sizes` holds one diameter in pixels per point (`None`: all
`size`). A NaN or non-positive size hides that point. `scatter_z` and `scatter3d` take it too, and
`ScatterData.sizes` reads and sets it.

```python
ax.scatter(x, y, sizes=8 + 40 * weight, alpha=0.5)
```

**Outlines and hollow markers.** `edge_linewidth` (pixels, 0 by default) draws an outline inside the marker,
so `size` stays its full diameter. `edgecolor` sets its colour (unset: the marker's own). `filled=False` draws
the outline alone: a hollow marker. Every shape takes one, `cross` and `plus` included (both are filled
shapes). `scatter_z` and `scatter3d` take the same keywords.

```python
ax.scatter(px, py, color="orange", size=16, filled=False, edge_linewidth=2)  # hollow
```

**One alpha rule.** Every part of an object, fill, outline and error bars alike, is drawn at its own colour's
alpha times the object's `alpha`. For a faint fill with a solid outline, give `color` the alpha and leave
`alpha` at 1: `color=(1, 0.5, 0, 0.3), edgecolor="black"`. `alpha=0` hides the whole object.

### scatter_z

A scatter whose colour carries a third value.

```python
ax.scatter_z(x, y, z, *, err=None, **ScatterZOptions) -> Axes
```

```python
ax.scatter_z(x, y, temperature, vmin=-10, vmax=40, colorbar=True, name="T (°C)")
```

Each point's colour is `z[i]` mapped through `cmap`, `vmin` and `vmax`. **`vmin`/`vmax` default to 0 and 1**,
not to the data's range, so set them for data outside [0, 1]. `colorbar=True` draws a bar explaining the
mapping; `name` titles it and keys the series in the legend (its marker shape, filled white).

### bar

```python
ax.bar(x, height, *, err=None, **BarOptions) -> Axes
```

```python
ax.bar(months, balance, color="blue", width=0.7, name="surplus", edgecolor="black")
```

Bars are centred on `x`. `width` is a fraction of the spacing between bars, so `1.0` makes them touch.
Missing bars contribute neither their centres, bases nor error bars to automatic limits.
Negative heights draw downward from zero. `orientation="horizontal"` lays the bars along x (matplotlib's
`barh`: `x` then holds the bar positions on y, and `height` the lengths), and `bottom` gives each bar a base
other than 0: one value per bar, or one number, which stacks bars:

```python
ax.bar(q, a, name="A").bar(q, b, bottom=a, name="B")
ax.bar(names, counts, orientation="horizontal")
```

Name the positions with [`set_xticks()`](#ticks). For bars of different widths or colours, give one value
per bar (unlike `bottom`, a single value is not repeated):

```python
ax.bar([1, 2, 4], [3, 5, 2], widths=[0.4, 0.8, 1.5], colors=["blue", "orange", "blue"])
```

`widths` overrides `width` and is in data units (radians on polar axes). A NaN width hides the bar and
its error bars. `colors` overrides `color` without advancing the colour cycle; the first colour appears in
the legend. `alpha`, `edgecolor` and `linewidth` still apply to all the bars.

### hist

```python
sextant.hist(ax, data, bins=10, *, density=False, cumulative=False, range=None,
             edges=None, weights=None, **BarOptions) -> Axes or Plane2D or PolarAxes
```

```python
sextant.hist(ax, a, 40, color="blue", alpha=0.6, density=True, name="A")
sextant.hist(ax, b, 40, color="orange", alpha=0.6, density=True, name="B").legend()
```

`hist()`, `hist2d()` and `imshow()` are module functions: pass the axes first and get it back. They replace
the `Axes` methods of the same names and `Plane2D.imshow()`, removed in 1.5.0.

On an `Axes` or `Plane2D`, `bins` divides the data range (or `range=(lo, hi)`) into equal bins. Give
increasing `edges` instead for unequal bins; they override both `bins` and `range`. Each bin includes its
left edge, and the last includes its right edge too. Values outside the range do not count.

```python
sextant.hist(ax, [0, 1, 2, 4], edges=[0, 1, 3, 4], weights=[2, 1, 3, 1], cumulative=True)
# Bin heights: 2, 6, 7
```

`weights` gives one weight per sample to sum instead of counting. Non-finite samples and NaN weights are
skipped. `density=True` divides by the total and each bin's width so the area is 1. `cumulative=True` gives
running totals, or running fractions with `density=True` (a zero total gives zeros). `width` defaults to
`1.0` so bins touch; `widths` overrides it in data units. Read the bars back with `bar_data()`.

On a [polar axes](#polar-axes), `sextant.hist(pax, theta, 12)` draws twelve sectors over 0 to 2π. Angles
are in radians and wrap into one turn starting at the first edge. Only vertical bars are supported.

### ecdf

```python
sextant.ecdf(target, data, *, weights=None, complementary=False, **LineOptions) -> Axes or Plane2D
```

```python
sextant.ecdf(ax, [1, 2, 2, 5], weights=[1, 1, 2, 1], name="observed").legend()
```

The empirical cumulative distribution steps up at each observation, without binning. `complementary=True`
draws 1 minus the distribution instead. Samples and weights follow `hist()`'s rules, but a zero total is a
`ValueError`. The call chooses the step style and returns the axes or plane; `line_data()` gives the sorted
steps.

### box_whisker

```python
sextant.box_whisker(target, data, **BoxWhiskerOptions) -> BoxWhiskerParts
```

```python
parts = sextant.box_whisker(ax, [[1, 2, 3, 4, 9], [2, 3, 5, 6]], means=True, colors=["blue", "orange"])
```

Give an `Axes` or `Plane2D` one sample or a list of samples. Each box spans the middle two quartiles, with
a line at the median. Whiskers reach the outermost observations within `whis` times the interquartile range
(default `1.5`) beyond the box. `whis_percentiles=(5, 95)` sets their reach by percentile instead.
`outliers=False` hides the points beyond them; `means=True` marks the means.

Here and in `violin()`, non-finite observations are skipped. `positions` defaults to 1, 2, … on x (on y
with `orientation="horizontal"`). `widths` takes one width in data units or one per group; `colors` takes
one colour per group.

The result holds scatter [object ids](#objects-and-ids), not the axes. `parts.boxes` has one id for all
boxes, or one per group with `colors`. `parts.outliers` and `parts.means` omit empty series. With no finite
observations all three lists are empty.

### violin

```python
sextant.violin(target, data, **ViolinOptions) -> ViolinParts
```

```python
parts = sextant.violin(ax, [[1, 2, 2, 3, 5], [2, 4, 5, 5, 6]], widths=0.8, lines=False)
```

The same inputs as `box_whisker()`, drawn as a mirrored Gaussian density estimate for each group. `points`
(default 100) sets how many places to sample it between the extremes. `bandwidth` multiplies the sample
standard deviation (Scott's factor by default). Each body reaches its full `widths` value at the peak.
`medians=False` hides the median dots and `lines=False` hides the lines joining the extremes.

`parts.bodies` holds one fill id per group (a hidden fill for an empty or constant sample). `parts.lines`
holds the scatter ids for the dots and ranges, one for all groups or one per group with `colors`.

### heatmap and imshow

```python
ax.heatmap(data, xrange, yrange, **HeatmapOptions) -> Axes
sextant.imshow(ax_or_plane, data, **HeatmapOptions) -> Axes or Plane2D
```

```python
# field.shape == (140, 90): 140 cells over 400..700 nm by 90 over -1..1
ax.heatmap(field, (400, 700), (-1, 1), cmap="inferno", vmin=0, vmax=1, colorbar=True, name="intensity")

# Or, when the indices are the coordinates:
sextant.imshow(ax, field, colorbar=True)
```

`heatmap` takes a 2-D array of shape `(nx, ny)`: `data[i, j]` is the cell at x index *i* and y index *j*, and
its label is `hint_labels[i * ny + j]`. Values are stored in single precision.

`xrange` and `yrange` place the image in data space. They are the **outer edges** of the mesh, not cell
centres, so a cell is `(hi - lo) / nx` wide. The mesh is uniform. A reversed range (`lo > hi`) mirrors that axis; an empty or non-finite one is a
`ValueError`.

`sextant.imshow()` takes a matrix as an image, of shape `(rows, cols)` with `hint_labels` row by row, and draws
it over `(0, cols)` by `(0, rows)`: one unit per cell, on an `Axes` or a `Plane2D`. After the call it is a
heatmap with `nx = cols` and `ny = rows`: `heatmap_data()`, `set_heatmap_data()` and picks have x first.

`origin="lower"` (the default) draws y index 0 (row 0 of an `imshow()`) at the bottom, `"upper"` at the top. As with `scatter_z`,
**`vmin`/`vmax` default to 0 and 1**; `norm=` changes how values land on the colormap
([colour norms](#colour-norms)).

**A NaN cell is empty** (transparent), and contours leave out the squares that touch one; hover says "no
value". A heatmap draws on a log or symlog axis, each cell placed through the scale; on a log axis the part of
a cell at or below 0 is not drawn.

Automatic limits never pad a heatmap: the image meets the frame. Hovering a cell in the window reports the x
and y of its centre and its value.

(`sextant.pyplot`'s `imshow` follows matplotlib instead: row 0 at the top, cell centres on integers, colour
limits from the data.)

### imshow_rgb

An RGB or RGBA image:

```python
ax.imshow_rgb(data, **ImageOptions) -> Axes
```

```python
img = np.zeros((64, 96, 3), dtype=np.uint8)            # rows, cols, channels
img[..., 0] = np.linspace(0, 255, 96).astype(np.uint8)
ax.imshow_rgb(img)
```

`data` is `(rows, cols, 3)` or `(rows, cols, 4)`: floats in [0, 1] (clamped) or `uint8` bytes. `xrange` and
`yrange` place it (the pixel index by default), and `origin` is `"upper"` by default, as matplotlib's
`imshow`. A NaN channel leaves its pixel empty. An image counts as a heatmap: `heatmap_count()`,
`heatmap_data(i)` (its `data` is `(cols, rows, channels)`, x first, in [0, 1]), `set_heatmap_data(i, ...)` (the channel
count cannot change),
visibility, `remove()` and picks work as for heatmaps. It has no colorbar and no contours; hover shows the
pixel's colour.

### heatmap_rec

Cells of any size, as matplotlib's `pcolormesh`:

```python
ax.heatmap_rec(data, x_edges, y_edges, **HeatmapRecOptions) -> Axes
```

```python
xe = np.logspace(0, 3, 13)                          # 12 cells in x, even on a log axis
ye = np.array([0.0, 1.0, 3.0, 6.0, 10.0])          # 4 in y: field.shape == (12, 4)
ax.heatmap_rec(field, xe, ye, cmap="magma", colorbar=True).set_xscale("log")
```

`data` is `(len(x_edges) - 1, len(y_edges) - 1)`; `data[i, j]` spans `x_edges[i]..x_edges[i+1]` and
`y_edges[j]..y_edges[j+1]`, so y index 0 is at the first y edge (there is no `origin`). Edges are strictly increasing or decreasing. The options
are the heatmap's colormap, `vmin`/`vmax`, `norm`, colorbar and contour fields. It counts as a heatmap:
`heatmap_data(i)` returns its edges in `HeatmapData.x_edges` / `y_edges` (`None` for the other kinds), and
`set_heatmap_data(i, d)` takes new ones. A wrong edge count, unordered or non-finite edges are a `ValueError`.

### heatmap_tri

One value per vertex of a triangle mesh, interpolated across each triangle, as matplotlib's
`tripcolor(shading="gouraud")`:

```python
ax.heatmap_tri(x, y, values, tri=None, **HeatmapTriOptions) -> Axes
```

```python
ax.heatmap_tri(px, py, np.hypot(px, py), cmap="viridis", colorbar=True)   # Delaunay of the points
ax.heatmap_tri(x, y, v, triangles)                                        # an (n, 3) index array
```

Without `tri` the points are triangulated (Delaunay). Edges are straight on screen on any scale; a NaN value,
or a vertex at or below 0 on a log axis, leaves out its triangles. Limits are the vertices' extent, unpadded.
It is its own kind: `heatmap_tri_count()`, `heatmap_tri_data(i)` (`HeatmapTriData`),
`set_heatmap_tri_data(i, ...)`, `set_heatmap_tri_visible()`, `PickKind.HEATMAP_TRI`; hover shows the
interpolated value and the nearest vertex's `hint_labels` entry. `set_heatmap_tri_data(i, x, y, values)`
without triangles keeps the mesh while `x` and `y` are unchanged (only the values moved) and otherwise
triangulates the points again, as `heatmap_tri()` does, so the point count may change.

### hist2d

Points binned into a heatmap, as matplotlib's `hist2d`:

```python
sextant.hist2d(ax, x, y, **Hist2dOptions) -> Axes
```

```python
sextant.hist2d(ax, hx, hy, xbins=40, ybins=40, cmin=1, norm=sextant.ColorNorm.log(), colorbar=True)
```

`xbins`/`ybins` and `xrange`/`yrange` set the bins, or `x_edges`/`y_edges` give them (then the result is a
`heatmap_rec`). `density` normalises; bins below `cmin` or above `cmax` are empty. `vmin`/`vmax` default to the
bins' extent (under a log norm, the smallest count above 0). Bins are numpy's: half-open, the last including
its upper edge; points outside or NaN are not counted. The result is a heatmap: it reads back (x first), picks
and removes as one. Unequal lengths, a bin count below 1 or an empty range are a `ValueError`.

### hist_hex

```python
sextant.hist_hex(target, x, y, **HistHexOptions) -> Axes or Plane2D
```

```python
sextant.hist_hex(ax, hx, hy, xbins=40, cmin=1, colorbar=True)
```

Count finite pairs in hexagons on an `Axes` or `Plane2D` and return it. `xrange` and `yrange` set the
extent. `xbins` defaults to 100, `ybins` to `max(1, floor(xbins / sqrt(3)))`. `cmin` omits counts below
it; `cmin=1` hides empty hexagons. If no bins meet `cmin`, nothing is added. The result is one
`heatmap_tri`: `heatmap_tri_data()` gives six vertices per hexagon, each with the bin's count.

### fill

The area between two curves, as matplotlib's `fill_between`:

```python
ax.fill(x, y1, y2=0.0, **FillOptions) -> Axes
```

```python
(ax.fill(x, lo, hi, color="blue", alpha=0.3, interpolate=True, name="±σ")
   .line(x, mean, color="blue"))
```

`y2` is a number or one value per point. `orientation="vertical"` fills between two x curves along y
(`fill_betweenx`; the arrays then read `y, x1, x2`). `exclude` is one flag per point that leaves it out (the
inverse of matplotlib's `where`), and a NaN splits the fill; each run left is a region of its own. Where the
two curves cross, `interpolate=True` runs a region on to the crossing instead of stopping at the last point.
`drawstyle` steps the curves, and `edgecolor` with `linewidth` outlines the region. Lengths that disagree are a
`ValueError`.

Automatic limits cover every point of both curves. A fill draws in call order, has a legend key, and is picked
and hovered anywhere inside it (`PickKind.FILL`, with the segment under the cursor in `pick_index`).
`fill_data(i)` / `set_fill_data(i, ...)` read and replace it, and the Data panel edits it. `Plane2D` has
`fill()` too.

### stack

Stacked areas, as matplotlib's `stackplot`: each layer fills from the top of the layers below it.

```python
ax.stack(x, ys, **StackOptions) -> Axes
```

```python
ax.stack(t, layers, baseline="wiggle", names=["a", "b", "c", "d"])
```

`ys` is a 2-D array with one row per layer, or a sequence of 1-D arrays, each one value per `x`. `baseline` is
`"zero"`, `"sym"` (centred on zero), `"wiggle"` or `"weighted_wiggle"` (streamgraphs). `colors` and `names` are
empty or one per layer (the legend lists `names`), and `alpha`, `edgecolor`, `linewidth`, `linestyle` and
`drawstyle` apply to all; `name` names the stack itself, in the Data panel and the hover. A layer of another
length is a `ValueError`. A NaN carries up the stack.

A stack is **one object**, a kind of its own: `stack_count()`, `stack_data(i)` (`StackData`: `x` and the
layers `ys` as given, not stacked), `set_stack_data(i, ...)`, `set_stack_visible()`, and `PickKind.STACK` with
the layer in `pick_index`. The curves are worked out from the layers when drawn, so editing a layer restacks the
ones above it; a new layer count trims `colors` and `names`, or extends them from the colour cycle and with
empty names. It is not a fill: `fill_count()` does not count it. `Plane2D` has `stack()` too.

```python
d = ax.stack_data(0)
d.ys[1] *= 2                       # layer 1 doubles, the layers above it move up
ax.set_stack_data(0, d)
```

### bar_stack

Stacked bars, one object for all the layers:

```python
ax.bar_stack(x, heights, **BarStackOptions) -> Axes
```

```python
quarter = [1, 2, 3, 4]
ax.bar_stack(quarter, [north, south, west], names=["north", "south", "west"], width=0.6).legend()
```

`heights` is a 2-D array with one row per layer, or a sequence of 1-D arrays, each one value per position of
`x`; layer *k*'s bar *i* sits on the layers below it. Positive heights stack up from the bar's `bottom` (`None`:
0, one number for every bar, or one value per bar) and negative ones down from it, each on its own running sum;
a NaN height draws no bar and moves neither. `orientation="horizontal"` lays the bars on y and stacks them
along x. `colors` and `names` are empty or one per layer, as for `stack()`; `width` (a fraction of the bar
spacing), `alpha`, `edgecolor` and `linewidth` apply to every layer, `name` names the stack itself, and
`hint_labels` take one entry per bar position. A layer of another length is a `ValueError`. It takes no error
bars.

It is a kind of its own: `bar_stack_count()`, `bar_stack_data(i)` (`BarStackData`: `x`, the `heights` as
given and `bottom`, `None` for bars on 0), `set_bar_stack_data(i, ...)`, `set_bar_stack_visible()`, and
`PickKind.BAR_STACK` with the layer in `pick_row` and the bar in `pick_col`; the hover names the layer. It is
restacked when drawn, so editing a layer moves the ones above it. `set_bar_stack_data(i, x, heights)` keeps
`bottom` while the bar count holds; a `BarStackData` passed back sets `bottom` as it holds it (`None` clears
it). `Plane2D` has `bar_stack()` too.

### quiver

An arrow per point, as matplotlib's `quiver` with `angles='xy'` and `scale_units='xy'`:

```python
ax.quiver(x, y, u, v, c=None, **QuiverOptions) -> Axes
```

```python
ax.quiver(x, y, u, v, speed, cmap="viridis", colorbar=True, amp=0.18, pivot="middle").set_aspect(1.0)
```

An arrow runs from `(x, y)` along `(u, v)` times `amp`, **in data units**, so it points the way the data does
only at [equal aspect](#equal-aspect). `amp` (matplotlib's `1/scale`) is chosen from the data when unset and
then kept, so the frames of an animation stay comparable. `pivot` is `"tail"`, `"middle"` or `"tip"`; `width`,
`head_width` and `head_length` are in pixels. With `c` (one value per arrow), each arrow is coloured through
`cmap`, `vmin` and `vmax`, with an optional colorbar; an arrow with a NaN, a zero vector or an end at or below
0 on a log axis is not drawn. Automatic limits cover whole arrows. Hover shows the vector (`PickKind.QUIVER`),
and `quiver_data(i)` / `set_quiver_data(i, ...)` read and replace it. `Plane2D` has `quiver()` too.

**On a grid**, as matplotlib's: `x` one value per column, `y` one per row, and `u`, `v` (and `c`) 2-D arrays of
shape `(len(y), len(x))`, or flat with `len(x) * len(y)` values, row-major. `quiver_data()` reads back one
point per arrow.

```python
qx = np.linspace(-2, 2, 9); qy = np.linspace(-1, 1, 5)
QX, QY = np.meshgrid(qx, qy)
ax.quiver(qx, qy, -QY, QX, np.hypot(QX, QY), cmap="viridis").set_aspect(1.0)
```

### axline and axspan

Reference lines and bands across the frame:

```python
ax.axline(value, **AxLineOptions) -> Axes
ax.axspan(lo, hi, **AxSpanOptions) -> Axes
```

```python
(ax.axspan(0.7, 1.3, color="green", name="±0.3")                          # axhspan
   .axline(1.0, linestyle="dashed", name="mean")                          # axhline
   .axline(6.2, orientation="vertical", name="event"))                    # axvline
```

Horizontal by default (at y = `value`, over y); `orientation="vertical"` puts them on x. `from_` and `to`
(fractions of the frame, 0 to 1; `from_` because `from` is a Python keyword) limit them to part of it, and a
span can be outlined with `edgecolor` and `linewidth`. They stay put through pan and zoom along their length,
draw in call order, have legend keys, and are edited in the Data panel. Automatic limits include their values
(on a log axis only those > 0); a non-finite value is a `ValueError`. They are read back and moved with
`axline_data(i)` / `set_axline_data(i, value)` and `axspan_data(i)` / `set_axspan_data(i, lo, hi)`. They are
decorations: never hovered or picked.

**Sloped lines** go through a point with a slope, or through two points:

```python
ax.axline(x, y, *, slope, coords="data", **AxLineOptions) -> Axes
ax.axline(x1, y1, x2, y2, *, coords="data", **AxLineOptions) -> Axes
```

```python
(ax.axline(0, 0, slope=1.0, linestyle="dashed", name="y = x")
   .axline(0, 1, 1, 0, coords="fraction", color="gray"))     # corner to corner of the frame
```

In data units it is the line of the data: straight on linear axes, a curve on log and symlog axes. If a point is
a `"fraction"` or `"pixels"` position (`coords`, or `xcoords`/`ycoords` per axis), it is a straight screen line.
`orientation`, `from_` and `to` do not apply. `AxLineData` carries `mode` (`"value"`, `"point_slope"`,
`"two_points"`), `x`, `y`, `x2`, `y2` and `slope`.

### shapes

A filled polygon, circle, and wedge or ring:

```python
ax.shape_poly(x, y, **PolyOptions) -> Axes
ax.shape_circle(cx, cy, r, *, coords="data", **CircleOptions) -> Axes
ax.shape_wedge(cx, cy, r, theta1, theta2, *, coords="data", **WedgeOptions) -> Axes
```

```python
(ax.shape_poly([0.5, 2.0, 1.2], [0.5, 0.8, 2.2], color="orange", alpha=0.6)
   .shape_circle(3.0, 1.0, 0.5, edgecolor="black")
   .shape_wedge(3.0, 2.4, 0.5, 30, 300, inner=0.25, color="green")
   .shape_circle(0.9, 0.9, 12, coords="fraction", rcoords="pixels", color="red"))   # a dot that stays round
```

`coords` (or `xcoords`/`ycoords`/`rcoords` one by one) is `"data"`, `"fraction"` of the frame or `"pixels"`
from its bottom left. A radius in data units follows the axes (an ellipse where the scales differ); in pixels or
as a fraction of the frame's shorter side it stays round. A wedge's `inner` makes it a ring; angles are in
degrees, counter-clockwise from +x. `shape_poly` takes `space=` for its vertices. The options are `color`,
`alpha`, an outline (`edgecolor`, `linewidth`, `linestyle`), `name`, `show_legend`, `visible` and `zorder`.
Limits include only shapes in data units. Each has its own count and data calls (`shape_poly_count()`,
`shape_poly_data(i)` as `PolyData`, `CircleData`, `WedgeData`), a legend key, hover and a pick
(`PickKind.POLY`, `CIRCLE`, `WEDGE`). A radius <= 0 or fewer than 3 vertices is a `ValueError`.

### pie

```python
ax.pie(values, **PieOptions) -> Axes
```

```python
ax.pie([35, 25, 20, 20], labels=["A", "B", "C", "D"], autopct="%1.0f%%", explode=[0.08, 0, 0, 0],
       startangle=90)
```

As matplotlib's `pie`: `labels`, `explode` (a fraction of the radius), `colors`, `autopct` (matplotlib's format
strings), `labeldistance` and `pctdistance`, `startangle`, `counterclock`, `radius`, the centre `cx`/`cy`,
`normalize`, a ring through `inner`, and `edgecolor`, `linewidth`, `alpha`, `fontsize`, `textcolor`. `pie()`
turns the axis off and sets aspect 1. One legend entry per labelled slice; hover shows `label: value (pct%)`
and a pick (`PickKind.PIE`) gives the slice in `pick_index`. `pie_count()`, `pie_data(i)` (`PieData`),
`set_pie_data()`, `set_pie_visible()`. Bad values or a bad `autopct` are a `ValueError`.

---

## Error bars

An error bar decorates a series. Its **data** is a `sextant.ErrorBar` passed as `err=`; its **style** is the
series' `errorbar=` keyword, a dict of [ErrorBarOptions](reference.md#errorbaroptions). An error bar has two
shapes, either of which can be left out:

- a **capped whisker**, for an observed range (`x_cap_lo`, `x_cap_hi`, `y_cap_lo`, `y_cap_hi`);
- a **box**, for a spread such as one standard deviation (`x_box_lo`, `x_box_hi`, `y_box_lo`, `y_box_hi`).

Every value is an **offset from the point**, not a coordinate, and is read as a size (a negative number counts
as its absolute value). Give one end only and the bar is symmetric; a zero or NaN leaves that side undrawn,
which makes a one-sided bar. Each array holds one value per point.

```python
from sextant import ErrorBar

# A whisker for the observed range and a box for one standard deviation:
ax.line(x, y, err=ErrorBar(y_cap_lo=lo, y_cap_hi=hi, y_box_lo=sigma), color="blue", name="measured")

# One-sided "at least this much": zeros below, arrow caps above.
ax.scatter(x, y, err=ErrorBar(y_cap_lo=np.zeros_like(up), y_cap_hi=up), errorbar={"capstyle": "arrow"})

# Bars hang theirs off the tip:
ax.bar(centers, heights, err=ErrorBar(y_cap_lo=e), errorbar={"color": "black", "capsize": 10})

# x and y together; a box in both directions is a rectangle:
ax.scatter(x, y, err=ErrorBar(x_box_lo=sx, y_box_lo=sy))
```

`line`, `scatter`, `scatter_z` and `bar` take error bars (`hist`, `stack` and `bar_stack` do not). They can
also be added, read back, replaced or removed after the call: see
[error bars after the call](#error-bars-after-the-call). Without box data in a direction the box is
`boxwidth` pixels across. Automatic limits widen to fit the bars. An unset `color` is the series' own (a bar's
edge colour; black for `scatter_z`).

To start the whiskers at the box edges rather than at the point, set `whisker_from_box=True` in
`errorbar=`. A whisker that does not reach past the edge then has no stem or cap. `box_line` draws a line
across the box at the point: give its width in pixels (0 turns it off) and optionally `box_line_color`.

```python
ax.scatter([1], [5], err=sextant.ErrorBar(y_cap_lo=[3], y_box_lo=[1]),
           errorbar={"whisker_from_box": True, "box_line": 2, "box_line_color": "black"})
```

---

## Contours

A heatmap can trace iso-lines through itself:

```python
ax.heatmap(field, (-3, 3), (-3, 3), cmap="coolwarm", vmin=-8, vmax=8, colorbar=True,
           contours=[-6, -4, -2, 0, 2, 4, 6], contour_color="#222222", contour_labels=True)
```

Levels are values in the data's own units, the numbers on the colorbar. They are sorted and de-duplicated for
you. `contour_labels=True` writes each level on its line. Lines pass through cell centres, so they stop half a
cell inside the image, and a heatmap smaller than 2×2 traces nothing.

### contour

Contour lines, or with `filled=True` filled bands, as plots of their own, as matplotlib's `contour` /
`contourf` with 1-D x and y, except that `z` has x first:

```python
ax.contour(x, y, z, **ContourOptions) -> Axes
```

```python
gx = np.linspace(-3, 3, 80); gy = np.linspace(-2, 2, 60)
X, Y = np.meshgrid(gx, gy, indexing="ij")             # x first: Z.shape == (80, 60)
Z = np.exp(-X**2 - Y**2) - 0.5 * np.exp(-(X - 1.5)**2 - (Y - 0.5)**2)
(ax.contour(gx, gy, Z, filled=True, nlevels=9, cmap="coolwarm", colorbar=True)
   .contour(gx, gy, Z, nlevels=9, line_color="black", labels=True))
```

`z` is `(len(x), len(y))`, the transpose of matplotlib's `Z`, NaN allowed (its squares are left out). `levels` gives the values, or `nlevels` nice
values over z's range (7 by default). A line is coloured at its level through `cmap`, `norm` and `vmin`/`vmax`,
or all in `line_color`; a band at its midpoint. A filled contour leaves values outside the first..last level
unfilled and has a stepped colorbar; contour lines over filled bands of the same data follow the band edges.
`labels=True` breaks each line at its level (`fontsize`); a plane draws the lines without labels. It is its own
kind: `contour_count()`, `contour_data(i)` (`ContourData`), `set_contour_data(i, ...)` (with or without new
levels), `set_contour_visible()`, `PickKind.CONTOUR`. Hover shows a band's value and levels, or a line's level.
Wrong lengths, unordered x or y, or a non-finite level are a `ValueError`. On `Axes` and `Plane2D`, use
`ax.contour(x, y, z, filled=True)` in place of the `contourf()` method removed in 1.5.0.

---

## Colormaps

Every colour-mapped kind takes `cmap=`: `heatmap`/`imshow`, `hist2d`, `hist_hex`, `scatter_z`,
`quiver` with a `c`, and in 3D
`surface`, `surface_tri`, `scatter3d` and `line3d`. There are 26 built-in maps:

| `cmap` | For |
|---|---|
| `"viridis"` | The default. Perceptually uniform, readable in greyscale |
| `"plasma"` | Like viridis with more contrast |
| `"inferno"`, `"magma"` | Dark to bright: data that should glow against black |
| `"cividis"` | Designed for colour-vision deficiency |
| `"turbo"` | A rainbow, for readers used to jet; not perceptually uniform |
| `"gray"`, `"Greys"`, `"hot"`, `"jet"` | Greyscale images, and the classic heat and rainbow maps |
| `"Blues"`, `"Greens"`, `"Reds"`, `"Oranges"`, `"Purples"`, `"YlOrRd"`, `"YlGnBu"` | Sequential, light to dark: counts, densities |
| `"coolwarm"`, `"RdBu"`, `"Spectral"`, `"BrBG"`, `"PiYG"` | Diverging: data with a meaningful centre, such as signed values |
| `"twilight"`, `"twilight_shifted"`, `"hsv"`, `"phase"` | Cyclic: angles and phases, whose ends meet |

The colours match matplotlib's maps of the same names. `vmin` and `vmax` choose the data range the map spans;
values outside it take the end colours, **except with a cyclic map, where they wrap round it**, so an angle reads
right past ±π.

Any name takes `"_r"` for the reversed map (`cmap="RdBu_r"`), in any case. Your own map is registered for the
rest of the process and then used by name:

```python
sextant.register_colormap("sunset", ["blue", "white", "red"])
sextant.register_colormap("clock", colors, cyclic=True)    # wraps instead of clamping
ax.heatmap(field, (0, 1), (0, 1), cmap="sunset_r")
sextant.colormaps()                                        # every name, registered ones last
```

`register_colormap()` spreads two or more colours evenly from `vmin` to `vmax` (alpha included) and returns the
name; a name already taken, empty or ending in `"_r"` is a `ValueError`, and a registered map cannot be removed.
The panel's colormap list shows registered maps too, with a Reversed toggle.

### Colour norms

`norm=` sets how values land on the colormap between `vmin` and `vmax`, as matplotlib's norms. It is taken by
`heatmap`/`imshow`, `heatmap_rec`, `heatmap_tri`, `hist2d`, `hist_hex`, `contour`, `scatter_z`, `quiver` with a `c`, and
in 3D `surface`, `surface_tri`, `scatter3d`, `line3d` and `quiver3d`:

| `norm=` | matplotlib | |
|---|---|---|
| `"linear"`, `ColorNorm.linear()` | `Normalize` | The default |
| `"log"`, `ColorNorm.log()` | `LogNorm` | `vmin` and `vmax` above 0; a value at or below 0 has no colour, as NaN |
| `ColorNorm.two_slope(center)` | `TwoSlopeNorm` | `center` at the middle of the map, strictly between `vmin` and `vmax` |
| `ColorNorm.boundaries(b)` | `BoundaryNorm` | One colour per band `[b[i], b[i+1])`; `vmin`/`vmax` unused; a stepped colorbar |

```python
from sextant import ColorNorm
sextant.imshow(ax, anomaly, cmap="coolwarm", vmin=-0.6, vmax=1.0, norm=ColorNorm.two_slope(0.0), colorbar=True)
```

A norm that does not fit its `vmin`/`vmax` is a `ValueError`; one that stops fitting after a panel edit draws
as linear until it fits again. A triangle heatmap applies the norm per pixel. The Data panel has a Norm choice,
a Centre and a Bounds field. (`sextant.pyplot` takes matplotlib's norm objects, see [pyplot.md](pyplot.md).)

---

## Titles, legends, colorbars and ticks

```python
(ax.set_title("Run 41", 18)
   .set_xtitle("time (s)")
   .set_ytitle("voltage (V)")
   .set_xlim(0, 10)
   .set_ylim(-1, 1)
   .grid()
   .legend())

fig.suptitle("Experiment 7")      # one title over the whole subplot grid
fig.supxtitle("Elapsed time (s)")  # below the grid
fig.supytitle("Response (mV)")     # along the left edge, rotated 90°
fig.set_supxtitle_style(color="#000080")  # resets other fields, including size (16.5 px)
fig.supytitle("")                 # release only the left band
```

"Title" names an axis or the whole axes; "label" is the text at a tick. Font sizes are pixels as drawn.

Limits are automatic, error bars included, until you set them. `xlim()`/`ylim()` read back the limits as
drawn. `set_xlim_auto()` and `set_ylim_auto()` let each axis follow the data again. `Axes3D` has both
and `set_zlim_auto()`; `PolarAxes` has `set_rlim_auto()`.

```python
ax.set_xlim_auto().set_xmargin(0).set_ylim_auto().set_ymargin(0.1)
```

On `Axes`, each margin is the fraction of the scaled span added at **each** end (default `0.05`, finite
and non-negative). Fixed limits and heatmap extents get no padding.

**Legend.** By default, a series is listed when it has a non-empty `name` and `show_legend` is left `True`. `legend()`
shows the legend and places it: `anchor` puts it inside the frame (`"inside_c"` centres it without taking
space) or outside it (`"outside_rt"` by default; the plot shrinks to make room). By default the keys wrap
above and below the frame and form one column elsewhere. Set `ncols` to fill columns from top to bottom.

```python
ax.legend(anchor="outside_tc", fontsize=12, ncols=2, title="Signals $x_i$")
```

`fig.legend(**opts)` replaces a separate figure legend. It collects across attached cells in creation
order, keeping duplicates and ignoring cell legend switches and selections. Explicit entries can refer
to any supported object in the figure. Outside anchors reserve grid space; inside anchors overlay the
figure. Neither moves free rectangles. `fig.remove_legend()` removes only this legend. Style files save
appearance and columns; State also saves the title. Neither transfers object selections.

On an axes, `legend()` replaces the cell's legend; `remove_legend()` removes it. Select live keys by
`last_object()` ID from this cell, including its twins or planes:

```python
ax.legend(entries=[{"id": ax.last_object(), "label": "Signal"}])
```

Entries keep order and duplicates and ignore `show_legend`. The optional `component` selects a
zero-based stack layer or pie slice; omit it for all. Missing, `None` or empty `label` follows the
source name; an override never changes the plot. Hidden, removed, undrawable or still unnamed keys
are skipped. Negative components fail unsigned conversion with `TypeError`. Nonnegative out-of-range components, unsupported objects and IDs outside the cell raise `ValueError`
without replacing the legend.

**Colorbars.** A colorbar appears because a plot object asked for one (`colorbar=True` on `heatmap`,
`imshow` or `scatter_z`), and that object's `name` titles it. Several can share an axes: each gets its own bar,
stacked outward in plot order. `set_colorbar_style()` styles all of an axes' bars and chooses the side
(`anchor="left"`, `"right"`, `"top"`, `"bottom"`).

### Ticks

```python
days = [0, 1, 2, 3, 4]
ax.set_xticks(days, ["Mon", "Tue", "Wed", "Thu", "Fri"])
ax.set_xticks(days)              # positions only; the values are the labels
ax.set_xticks([])                # back to automatic ticks
```

`set_xticks([])` means automatic ticks, not none (`sextant.pyplot`'s follows matplotlib and hides them). To
hide an axis' ticks, see [Styling](#styling).

```python
ax.set_xtick_count(5).set_ytick_count(4)
ax.set_axes_style(xtick_rotation=45, ytick_rotation=0)
```

On `Axes`, a tick count is a positive target for automatic ticks (default 7), not an exact count. Explicit
positions take precedence. Label rotations are in degrees counter-clockwise and must be finite.

`cla()` resets the axes completely: plot objects, limits, titles, styles, legend and ticks. To change a
series' data and keep everything else, use [`set_<kind>_data()`](#live-updates).

> **Ordering.** `set_title(text, fontsize)` stores its size in the axes style, so a later `set_axes_style()`
> resets it. Call `set_axes_style()` first.

---

## Scales, shared and twin axes

### Log and symlog axes

```python
ax.set_xscale("log").set_yscale("symlog", linthresh=1.0).grid(True, minor=True)
```

The scales are `"linear"` (the default), `"log"` and `"symlog"`, with `base` (10), and for symlog `linthresh`
(the linear range around 0) and `linscale`, as matplotlib's. `xscale()` / `yscale()` read them back. **Limits
stay in data units**; pan and zoom move whole decades.

On a log axis values <= 0 are clipped off the frame (a bar stands on its bottom edge) and ignored by the
automatic limits, and `set_xlim()` / `set_ylim()` with an end <= 0 is a `ValueError`. Switching to `"log"` drops
set limits that reach 0 back to automatic. Ticks fall on the decades, labelled `10^3`; symlog adds 0 and the
negative decades. Heatmaps and images draw on log and symlog axes too, each cell placed through the scale.

### Tick formats and minor ticks

`set_xtick_format("%.1f")` / `set_ytick_format()` take printf's format for one number (`%f`, `%e` or `%g`,
with flags, width and precision, plus any text, [math](#math-in-text) included): `"%.0f%%"`, `"$%.1f$ ms"`. It
labels the generated ticks and any `set_xticks()` positions given without a label. Empty restores the default;
anything else (no conversion, or two) is a `ValueError`.

Minor ticks are unlabelled marks between the major ones, on by default for log and symlog axes;
`set_axes_style(minor_xticks=, minor_yticks=)` turn them on or off, and `minor_tick_length` sizes them.
`grid(minor=True)` adds grid lines at them, in `minor_color`.

`set_axes_style()` also has per-axis variants of the tick and label fields (`xtick_color`, `ytick_length`,
`zlabel_fontsize`, …), unset by default so the shared field applies, and `show_xtick_labels` /
`show_ytick_labels` to hide an axis' labels while keeping its marks.

### Shared axes

```python
top.line(x, a)
bottom.line(x, b).sharex(top)           # also sharey()
top.set_xlim(2, 8)                      # moves both
```

Axes that share an axis hold **one set of limits and one scale**: `set_xlim()`, `set_xscale()`, pan, zoom and
the panel's fields on any of them move them all, and automatic limits cover all their data. Margins and
automatic tick counts are shared too. Explicit tick positions, formats and titles stay per axes. Inner
subplots hide their tick labels by themselves, as `plt.subplots(sharex=True)`, and give the room back;
frames along a shared axis stay aligned. There is no
unsharing. Sharing an axes of another figure is a `ValueError`, as is putting a heatmap on a log-scaled group.

### Secondary axes

Use a secondary axis to show **the same data in other units**. Use a twin to plot other data.

```python
import sextant as sx

fig = sx.Figure()
ax = fig.add_subplot(1, 1, 1)
ax.set_xlim(0, 100).set_xtitle('Celsius')
top = ax.secondary_xaxis(sx.AxisTransform.affine(1.8, 32))
top.set_title('Fahrenheit').set_tick_format('%.0f')
```

A Cartesian host has one top (`secondary_xaxis`) and one right (`secondary_yaxis`) edge, each exclusive
with a twin on that side. Calling again replaces the conversion on the same `SecondaryAxis`. The edge
follows the host view; `set_scale`, `set_ticks(positions, labels)`, `set_tick_count`, `set_tick_rotation`,
`set_style(**options)` and `set_visible` control its own marks and labels. `remove()` or `ax.cla()`
detaches the handle. `transform()` returns an owned conversion even after removal.

`AxisTransform.affine(a, b)` computes `a*x+b`; `reciprocal(k)` computes `k/x`. Neither multiplier can be
zero. `table(x, y)` takes increasing x and strictly increasing or decreasing y and interpolates linearly in
both directions. `forward(x)` and `inverse(y)` return `None` for undefined results, including outside a table.

For custom units, `AxisTransform.sample(forward, inverse, domain, count=1025, scale='linear')` makes a table.
Pass two primary endpoints and a pair of array functions. Each receives one NumPy float64 vector on the
calling thread and returns a vector of the same shape. The inverse must recover the sample positions.
Sampling uses the primary scale (`linear`, `log` or `symlog`, with `base`, `linthresh`, `linscale` as in
`set_xscale`). Only numbers survive construction; navigation cannot call Python or extend the domain.

### Twin axes

```python
host = fig.axes()
host.line(t, temperature).set_ytitle("temperature [°C]")
twin = host.twinx()                     # shares x, its own y on the right
twin.line(t, rain).set_ytitle("rain [mm/h]")
host.set_axes_style(spines={"left": {"color": "red"}})
twin.set_axes_style(spines={"right": {"color": "blue"}})
```

`twinx()` returns a second axes over the same frame that shares the x axis and has its own y axis on the right;
`twiny()` the same with the axes swapped. It is the same object on every call. Plot into it as into any axes;
the objects of both draw in the order they were plotted, the twin continues the host's colour cycle, and pan,
zoom and reset move both.

The cell's title, legend (which lists both axes' series), colorbars and shared axis stay the host's: on a
`twinx()`, `set_title()`, `legend()`, `set_xtitle()`, `set_xticks()` and `set_xtick_format()` act on the host.
A `twinx()` owns the frame's right edge and a `twiny()` its top, so `spines=` on each colours its axis'
edge in its series' colour; the twin's edge is drawn only while the host's is on. Events report the twin's
coordinate as `Event.y2data` (`x2data` for a `twiny()`), and a pick names whose object it found in
`Event.pick_twin`. In the window, a menu-bar selector next to the subplot selector picks which layer the panels
edit.

### Equal aspect

`set_aspect(ratio, adjustable="box")` draws one y unit `ratio` x units long, as matplotlib's: `1.0` keeps a
circle round, `0` (the default) fills the frame. Units are the scales', so on log-log a decade is as long on
both axes.

```python
ax.line(cx, cy, loop=True).set_aspect(1.0)
```

`"box"` (the default) shrinks the frame, centred, with its ticks, titles, legend and colorbars; `"datalim"`
keeps the frame and widens one axis' limits. Pan and zoom keep the ratio. `aspect()` and `adjustable()` read
them back; `cla()` resets them. A negative or non-finite ratio is a `ValueError`, as is `set_aspect()` on a twin
(its host's aspect sets the cell).

---

## Text and annotations

```python
ax.text(s, x, y, *, coords="data", xcoords=None, ycoords=None, **TextOptions) -> Axes
ax.annotate(px, py, s, tx, ty, *, coords="data", xcoords=None, ycoords=None,
            arrow=None, **TextOptions) -> Axes
```

`text()` writes a string over the plot; `annotate()` writes one with an arrow to the data point `(px, py)`.
Each coordinate of the text's position is in data units or, with `"fraction"`, a fraction of the plot frame
from its left (x) or bottom (y) edge. `coords` sets both; `xcoords` and `ycoords` set one each, so a label
can follow the data on one axis and stay put on the other:

```python
(ax.text("threshold", 2.5, 0.95, ycoords="fraction", va="top")
   .text("n = 120", 0.02, 0.04, coords="fraction")
   .annotate(t_peak, x_peak, "first peak", 0.6, 0.8, coords="fraction",
             fontsize=14, background="white", edgecolor="gray", edge_linewidth=1,
             arrow={"arc": 0.2}))
```

The keywords ([TextOptions](reference.md#textoptions)) set the look: `fontsize` (pixels), `color`, `alpha`,
`font_path`; `ha`/`va`, how the block sits against its anchor (`va="baseline"` by default); `rotation` in
degrees; `dx`/`dy`, a nudge in pixels (y up); multi-line text (`"\n"`) with `linespacing`; and a box,
`background` filled and `edge_linewidth` outlined, `pad` pixels out. `arrow` is a dict of
[ArrowOptions](reference.md#arrowoptions): `head` and `tail` (`"none"`, `"open"`, `"filled"`, `"bar"`), their
size, `linewidth`, `color` (unset: the text's), `linestyle`, the gaps left at the text and the point, and
`arc`, which bows the arrow (as matplotlib's `arc3`).

Texts are drawn over the data at a fixed pixel size: they never widen the automatic limits and reserve no
room. A text whose **data** coordinate leaves the view is hidden whole; `clip_to_frame=True` cuts it at the
frame instead. An annotation is hidden while its point is out of view. A non-finite coordinate is a
`ValueError`.

Texts appear in the window, PNG and SVG, have a tab in the Data panel, and read back like plot objects:
`text_count()`, `text_data(i)` (a `TextData`: the string, both coordinates and their `Coords`, the arrow and
its point) and `set_text_data(i, ...)`, either with a `TextData` or as `set_text_data(i, s, x, y)`, which keeps
each coordinate's coords and an annotation's arrow unless told otherwise. 3D has `text()`, `text2d()` and
`annotate()` of its own; see [3d.md](3d.md#text-and-annotations).

---

## Figure text

```python
fig.text(0.5, 0.05, "Run 7\n$x^2$", ha="center", va="bottom", background="white", alpha=0.8)
key = fig.last_object()
fig.set_text_data(fig.text_index(key), "Run 8", 0.5, 0.06)
```

Unlike `ax.text`, `fig.text(x, y, text, **opts)` takes the string **last**. Both numbers are fractions of the
whole figure from its bottom left. The anchor follows a resize; the figure edges clip the result. Use
[TextOptions](reference.md#textoptions) for rotation, alignment, box and opacity. No data coordinates,
arrows, effect on limits or legend entries. Higher `zorder` draws above other figure text only.

`fig.text_count()` includes hidden text. `fig.text_data(i)` returns a writable copy (`FigureTextData(text, x, y)`);
pass it to `fig.set_text_data(i, data)` to apply edits. `text_options(i)` returns the current style; `set_text_options(i, **opts)` changes only the named fields.
Use `text_visible(i)` and `set_text_visible(i, visible)` to toggle drawing without losing the ID.
`fig.zorder(key)`, `fig.set_zorder(key, zorder)` and `fig.remove(key)` take IDs, not indices. Removing an
object can shift indices: `fig.text_index(key)` resolves the current index or returns `None` after removal
or `fig.clear()`. Neither style nor state files recreate figure text; they apply cosmetics to existing text.

### Figure images

`fig.figimage(X, xo=0, yo=0, **options)` places the lower-left corner of an image at a
signed pixel offset from the lower-left corner of the figure. Resizing the window does not
stretch it. A `(rows, cols)` array uses a colormap and normalization. RGB(A) arrays have
three or four channels last: integer colours use 0–255, floating-point colours use 0–1.
`origin="upper"` puts row zero at the top; `"lower"` flips the row order, not the offset.

```python
fig.figimage(pixels, 12, 8, layer="foreground", alpha=0.8)
image_id = fig.last_object()
i = fig.image_index(image_id)
d = fig.image_data(i)             # FigureImageData with an independent NumPy array
d.data[:] = d.data[::-1]
fig.set_image_data(i, d)          # or pass a replacement array directly
fig.set_image_options(i, xo=32)   # leaves alpha and the layer unchanged
fig.set_image_visible(i, False)
fig.remove(image_id)
```

Background images (default) sit behind all cells. Foreground images sit above cells but
below figure text, titles and legend. `zorder` sorts only within a layer. Both persistence
modes apply cosmetics to existing images, never recreate pixels.

## Math in text

Every string sextant draws can hold math: titles, axis titles, the suptitle, legend and colorbar names,
custom tick labels and texts, in 2D and 3D. Write it between dollars, as in matplotlib (a raw string keeps the
backslashes):

```python
ax.set_xtitle(r"$\theta$ [rad]")
ax.set_title(r"Damped oscillator: $x(t) = e^{-\gamma t}\sin(\omega t)$")
```

It is a large subset of matplotlib's mathtext, laid out by sextant itself:

- superscripts and subscripts, `x^2`, `x_i`, `x_{i,j}^{2}`, nestable;
- Greek letters and about 150 symbols by name: `\alpha`, `\Delta`, `\pm`, `\times`, `\leq`, `\neq`,
  `\approx`, `\infty`, `\nabla`, `\rightarrow`, ...;
- function names set upright, `\sin`, `\cos`, `\log`, `\exp`, `\max`, ...;
- **fractions and roots**: `\frac{a}{b}` (also `\tfrac`, `\dfrac`), `\binom{n}{k}`, `\sqrt{x}`, `\sqrt[n]{x}`,
  `\overline{}`, `\underline{}`;
- **accents**: `\hat`, `\bar`, `\tilde`, `\dot`, `\ddot`, `\acute`, `\grave`, `\breve`, `\check`, `\mathring`,
  `\vec`, and over a whole body `\widehat`, `\widetilde`, `\overrightarrow`, `\overleftarrow`;
- **sized delimiters**: `\left( … \middle| … \right)` grow to their contents; `\big`, `\Big`, `\bigg`, `\Bigg`
  give a fixed size;
- **big operators with limits**: `\sum`, `\prod`, `\int`, `\iint`, `\oint`, `\bigcup`, … draw larger, and
  `\lim`, `\max`, `\sup` and the like take limits above and below; also `\overset`, `\underset`, `\stackrel`,
  `\substack`, `\operatorname`;
- TeX spacing (`\,`, `\;`, `\quad`, ...) and the spacing around operators;
- fonts: `\mathrm{}` (upright), `\mathit{}` (italic), `\text{}` (upright, spaces kept), `\mathbf{}` (bold),
  and the alphabets `\mathcal{}`, `\mathscr{}`, `\mathbb{}`, `\mathfrak{}`, `\mathsf{}`, `\mathtt{}`.

```python
ax.set_title(r"$\frac{1}{\sqrt{2\pi}\sigma} e^{-\frac{(x-\mu)^2}{2\sigma^2}}$")
ax.text(r"$\int_0^\infty e^{-x^2}\,dx = \frac{\sqrt{\pi}}{2}$", 0.5, 0.5, coords="fraction")
```

Letters draw italic, as in TeX; digits, symbols, Greek capitals and function names stay upright. Symbols the
font lacks come from a system symbol font. The SVG writes math as `<tspan>`s, so it stays text.

**Math font sets.** `sextant.Figure(math_fontset=...)` chooses what the math is drawn in: `"text"` (the
default: the text font, as before), `"stix"`, `"cm"` (Computer Modern), or `"custom"` with
`math_font_path="/path/to/font.otf"`. They use fonts installed on the machine (none is bundled): with none
found the text font is used, and creating the figure issues a `RuntimeWarning`. matplotlib's names
`"stixsans"`, `"dejavusans"` and `"dejavuserif"` are accepted too.

**When a string is math.** As in matplotlib: when it has an even, nonzero number of `$` not preceded by a
backslash. `\$` is a literal dollar, and a string with one `$` or none draws as written. Math that does not
parse (an unknown command, an unclosed brace) is drawn as written, and the call that set it issues a
`RuntimeWarning` (see [Errors and warnings](#errors-and-warnings)).

Turn it off for a whole figure with `sextant.Figure(mathtext=False)`, or for one text with
`parse_math=False`. Automatic tick labels, contour labels and hover text are never math. Not supported:
`\boldsymbol` and `\color` (drawn as written, with a warning), and `usetex`.

---

## Styling

Four calls cover an axes' appearance, each taking the keywords of one options struct:

```python
ax.set_axes_style(spine_color="gray", spines={"top": {"on": False}, "right": {"on": False}},
                  label_fontsize=13, font_path="C:/Windows/Fonts/times.ttf")
ax.grid(True, color=(0.85, 0.85, 0.85), linestyle="dashed")
ax.legend(fontsize=12, frameon=True)
ax.set_colorbar_style(anchor="bottom")
fig.set_suptitle_style(fontsize=26, align="left")
```

`font_path` is an absolute path to a `.ttf`, `.ttc` or `.otf` file. Left empty, sextant uses a font it finds
among the system fonts. The legend, colorbars and suptitle each have their own `font_path` and do not inherit
the axes'.

**Where the axes sit.** By default the x axis runs along the bottom of the frame and the y axis up its left
side. `xaxis_y` and `yaxis_x` move them (`"low"`, `"mid"`, `"high"`), and `origin_x`/`origin_y` put them
through a data value: `set_axes_style(origin_x=0, origin_y=0)` draws axes crossing at the origin.
`spines=` sets each frame edge on its own: a dict by edge (`"bottom"`, `"left"`, `"top"`, `"right"`) of `on`
and `color` (`None` = `spine_color`), as in `spines={"top": {"on": False}, "left": {"color": "red"}}`. An edge
left out stays on in `spine_color`. `spines=` replaces `spine_<edge>=`, `xaxis_color=` and `yaxis_color=`.
In 3D, `set_box_style()` takes `pane_xy=`, `pane_yz=` and `pane_zx=` instead of `panes=`.

**Backgrounds.** `sextant.Figure(background=...)` (or `fig.set_background(color)`) fills behind the whole
figure: margins, gaps and the suptitle, light gray by default. `set_axes_style(background=...)` fills a 2D plot
area, white by default (a 3D box colours its panes with `set_box_style(pane_color=...)`). Alpha 0 leaves a PNG
or SVG transparent there; the window shows its panel colour instead.

**Hiding ticks.** `set_axes_style(show_xticks=False)` (and `show_yticks`, and `show_zticks` in 3D) drops that
axis' tick marks and labels and gives their room back to the plot; grid lines stay.

```python
fig = sextant.Figure(background="#dde6ef")
fig.axes().set_axes_style(background="#1e1f29", show_xticks=False)
```

**Axis off.** `ax.set_axis_visible(False)`, as matplotlib's `axis('off')`, hides the spines, ticks, tick labels,
axis titles, grid and background, and the frame grows into the freed room. Data, title, legend, colorbars and
texts stay; `set_axis_visible(True)` brings back exactly what was set, and `axis_visible()` reads it. The window
has an "Axis" checkbox.

One axis alone: `ax.set_xaxis_visible(False)` (or `set_yaxis_visible`) hides its spine, ticks, labels, title
and grid lines, and gives their room to the frame; the other axis and the background stay. `xaxis_visible()`
and `yaxis_visible()` read them; `set_axis_visible()` sets both, and `cla()` turns them back on.

The window's side panels (not the plot) take a theme when the figure is made:
`sextant.Figure(theme="dark", panel_width=300)`; `"light"` is the default, `"classic"` the third.

---

## Layout

### Subplots and spans

```python
fig = sextant.Figure(width=1000, height=620, subplot_col_gap=10, subplot_row_gap=10)

fig.add_subplot(2, 3, (1, 3)).line(x, y)     # the whole top row
sextant.hist(fig.add_subplot(4), n, 30)      # the grid shape is known by now
fig.add_subplot(5).bar(bx, bh)
fig.add_subplot(6).heatmap(f, (-2, 2), (-2, 2))
```

Cells are numbered `1 .. rows*cols`, row by row, as in matplotlib. A span `(first, last)` covers the rectangle
from its top-left cell to its bottom-right one.

A figure has **one grid shape**, fixed by the first call that gives one (`axes()` counts as 1×1). After that,
`add_subplot(index)` and `add_subplot((first, last))` use it, and a different shape is a `ValueError`. Asking
again for the same cell or span returns the axes already there; a request overlapping an occupied cell is a
`ValueError`. A span is addressed later by its first cell.

`add_subplot3d()` puts an `Axes3D` in a cell under the same rules, so 2D and 3D subplots share a grid; see
[3d.md](3d.md).

**Column and row weights** share the grid out unevenly:

```python
fig.set_col_ratios([2, 1, 1])     # the first column twice as wide
fig.set_row_ratios([1, 2])
fig.set_col_ratios([])            # equal again
```

A weight sizes the whole cell, decorations included. Enable **Edit → Resize grid** (off by default)
to drag a boundary between columns or rows, or double-click it to give the two equal weight.

`fig.set_subplot_gaps(col_gap, row_gap)` sets the space between whole cells, including their decorations.
Both values are finite, nonnegative logical pixel counts. They stay fixed on resize and replace any relative
spacing set through pyplot.

`set_margins(left=, right=, top=, bottom=)` sets the border between the figure edge and the grid (10 pixels
each by default).

The space for titles, tick labels, legends and colorbars is measured from their text, so there is no
`tight_layout()` to call.

### Free cells and insets

`fig.add_axes(rect)` places a cell relative to the figure. `ax.inset_axes(rect)` places one relative
to the parent's fitted data frame. Both take `(left, bottom, width, height)` in fractions from the
bottom left, including decorations. Width and height must be positive. Here the inset follows the
main frame as it resizes, while the note stays put:

```python
import sextant as sx

fig = sx.Figure()
ax = fig.add_axes((.03, .10, .94, .88))
t, temp = [0, 1, 2, 3, 4], [20, 21, 22, 26, 32]
ax.line(t, temp, name="Probe A").set_xtitle("Time (s)").set_ytitle("Celsius")
probe = ax.last_object()
ax.secondary_yaxis(sx.AxisTransform.affine(1.8, 32)).set_title("Fahrenheit")
detail = ax.inset_axes((.06, .56, .38, .40))
detail.line(t, temp).set_xlim(0, 2).set_ylim(19, 23)
ax.indicate_inset_zoom(detail)
ax.legend(anchor="inside_br")
fig.legend(anchor="inside_br", entries=[{"id": probe, "label": "Room temperature"}])
fig.text(.04, .05, "Warm-up run")
fig.savefig("warmup.png")
```

Each call creates a distinct cell without taking a grid slot. Use `add_axes3d` or `add_axes_polar`
for other projections. Any projection can host `inset_axes`, `inset_axes3d` or `inset_axes_polar`,
including another inset. `position()` and `set_position(rect)` use the original coordinate system
and reject grid cells. Twins share their host's position and `cell_zorder()`.

`set_cell_zorder(n)` orders whole cells, not individual plots. Lower integers paint first. Ties
(default zero) draw grid then free cells, each in creation order. Insets stay above their parent.
The top frame gets input even when transparent.

`ax.indicate_inset_zoom(detail)` outlines the inset's displayed limits with two automatic connectors.
For fixed parent data bounds use `ax.indicate_inset((x, y, width, height), detail)`. Both require a
Cartesian parent and direct Cartesian inset. The strokes form one parent object, excluded from
limits and legends. `ax.cla()` removes the indicator but keeps the inset.

`fig.remove_axes(ax)` frees the slot and detaches the host, its twins and all nested insets. Removing
just a twin keeps the host. Retained handles keep their data but cannot reattach. The grid shape and
weights stay fixed. `fig.clear()` removes the grid and figure decorations too, keeping the window and
callbacks.

### Sizing a figure

Sizes in sextant (`width`/`height`, font sizes, line widths, marker sizes, margins) are **logical pixels**,
1/96 inch. The window draws them at the display's scale, so a figure looks the same on every monitor.

`width`/`height` (default 800×600) and `resize(w, h)` set the **plot area**, which is what `savefig()`
writes. An open window grows by its menu bar and panels, so the plot keeps the size you asked for.

A PNG has `dpi / 96` pixels per logical pixel: at the default `dpi=96`, an 800×600 figure is an 800×600 file;
at `dpi=192` it is 1600×1200 with the same layout.

To size from the data area instead:

```python
w, h = fig.size_for_frame(400, 300)          # figure size giving a 400x300 data frame
fig.resize_to_frame(400, 300)                # ...and apply it
fig.resize_to_frame(400, 300, slot_index=2)  # for subplot 2's frame
```

---

## Polar axes

```python
fig.add_subplot_polar(rows, cols, index) -> PolarAxes
```

```python
pax = fig.add_subplot_polar(1, 2, 2)
th = np.linspace(0, 4 * np.pi, 400)
(pax.plot(th, th / (4 * np.pi), name="spiral")
    .set_theta_zero_location("n")       # θ = 0 at the top
    .set_theta_direction(-1)            # clockwise
    .set_rmax(1.2))
```

A `PolarAxes` takes a grid cell as `add_subplot()` does (also a span, or the figure's grid alone), as
matplotlib's `projection="polar"`. **θ is in radians in data** (`plot()`, `line_data()`, events) **and in
degrees in every setter** that places the frame or its grid, as matplotlib's. `plot(theta, r)` and `plot(r)`
draw curved lines with the `LineOptions` keywords; `scatter`, `scatter_z` (with a colorbar), `bar(theta,
height)` as ring sectors, `fill(theta, r1, r2=0)` (`fill(theta, r)` fills inside a curve: a radar chart),
`shape_poly(theta, r)`, `text(s, theta, r)` and `annotate(theta, r, s, ttheta, tr)` take the options of
their `Axes` counterparts. Edges are straight in (θ, r), so arcs where θ changes; everything is cut to the r
limits and the sector.

- **r**: `set_rlim()`, `set_rmin()`, `set_rmax()`. `set_rlim_auto()` restores automatic limits without
  changing the sector: from 0 for non-negative data to the largest r rounded up to a tick. Set the grid
  and labels with `set_rticks()`, `set_rtick_format()` and `set_rlabel_position()`.
- **θ**: `set_thetagrids()` (every 45° by default), `set_theta_zero_location("n")` (`"e"`, `"n"`, `"w"`, `"s"`,
  `"ne"`, …) or `set_theta_offset()`, `set_theta_direction(±1)`, and a sector with `set_thetamin()` /
  `set_thetamax()` / `set_thetalim()`.
- `rlim()`, `rlabel_position()`, `theta_offset()`, `theta_direction()` and `thetalim()` read them back;
  `grid()` turns the rings and spokes on and off.

Objects read back, change, hide, remove and order as on `Axes` (`line_data(i)` has θ in `x`, r in `y`); picks
are the 2D kinds, and an event's `xdata`/`ydata` are θ and r (`inaxes` is the `PolarAxes`). With [Navigate](#what-the-window-offers) on (the default),
drag turns the frame, Shift-drag moves r and the wheel zooms r. `add_subplot()` on a polar cell, and
`add_subplot_polar()` on another kind, are a `ValueError`.

---

## Saving and rendering

```python
fig.savefig("plot.png")
fig.savefig("plot.svg")
```

**No window is needed**: both formats work before `show()`, after the window has closed, or on a machine with
no display. SVG needs OpenGL only for the images of 3D scenes (below); without it they are written as
vectors.

```python
savefig(fname, *, format=None, width=0, height=0, **options)
```

- `fname` is a path (`str` or `pathlib.Path`) or a file object with a `write()` method. On Windows a path may
  not contain `:` other than a drive letter's (NTFS would read it as a hidden data stream): `OSError`.
- `format` is `"png"` or `"svg"`. Without it, a path's extension decides (anything else is a `ValueError`),
  and a file object gets PNG.
- `width`/`height` render at another size; `0` uses the figure's.
- The keyword options are the format's own: `dpi` and `peel_layers` for PNG; `vectorize`, `raster_res`,
  `plane_image`, `max_splits` and `max_tests` for SVG ([reference](reference.md#pngexportoptions)). An option
  of the other format is a `TypeError`.
- For SVG it returns an `SvgSaveReport`; for PNG, `None`.

```python
fig.savefig("plot@2x.png", dpi=192)        # twice the pixels, same layout
fig.savefig("small.png", width=640, height=400)

buf = io.BytesIO()
fig.savefig(buf)                            # PNG bytes into memory
with open("plot.svg", "w", encoding="utf-8") as f:
    fig.savefig(f, format="svg")            # a text file gets str
```

PNG is supersampled (`Figure(supersample=2)` by default; 1 to 4) and matches the figure size exactly. SVG is
vector, except that each [zorder group](3d.md#zorder-groups) of a 3D axes is by default one transparent image
at twice the figure's `dpi`; the box, ticks, labels and text stay vector. `vectorize=` writes groups as
polygons instead, and `raster_res=` sets an image's dpi. Each names the figure (`True`, or a dpi), an `Axes3D`
or a group `(ax, zorder)`, alone or in a list (`raster_res` in a dict); the most specific rule wins, and
between equally specific ones the last keyword:

```python
fig.savefig("scene.svg", vectorize=True)                           # every 3D group as polygons
fig.savefig("scene.svg", vectorize=ax3, raster_res={(ax3, 1): 300})  # ax3 vector, except group 1
```

`plane_image="affine"` (`sextant.PlaneImage`) keeps a plane's heatmap in a vector group under perspective as
an editable affine image where it can; the default `"warped"` samples it as the camera sees it.

Without touching a file:

| Call | Returns |
|---|---|
| `fig.render_png(*, width=0, height=0, **PngExportOptions)` | The PNG file as `bytes` |
| `fig.render_svg(*, width=0, height=0, **SvgExportOptions)` | `(svg_text, SvgSaveReport)` |
| `fig.render_rgba(*, width=0, height=0, **PngExportOptions)` | A `(height, width, 4)` `uint8` array, top row first |

`render_rgba()` hands the pixels to numpy, Pillow (`Image.fromarray(a)`), OpenCV (after RGBA→BGRA) or a video
writer without encoding a PNG.

**SvgSaveReport.** A vector 3D group whose translucent objects pass through each other is sorted polygon by
polygon, within a work bound. If the bound is hit the file is still written, with part of it in plain depth
order: `scene_order_exact` is then `False`, `warning` says which bound and the number to beat, and a
`RuntimeWarning` is issued. See [3d.md](3d.md#translucency-and-depth-order). `raster_fallback` is `True` when
the images could not be made (no OpenGL) and every group was written as vectors.

**Exports and processes.** Exports without a window (PNG, and the images in an SVG) run on one export thread
shared by the process, one at a time. On Linux and macOS, an export in a `fork()`ed child after the parent
has exported raises `RuntimeError`: give `multiprocessing` the `"spawn"` or `"forkserver"` start method.

---

## Style files

A figure's looks can be written out as a readable YAML file and applied to another figure, shown or not:

```python
fig.style_yaml(detail="style") -> str
fig.save_style(fname, detail="style") -> None
fig.apply_style_yaml(text) -> list[str]
fig.load_style(fname) -> list[str]
```

```python
fig.save_style("house.yaml")                         # the looks only
fig.save_style("run41.yaml", detail="state")         # and titles, limits, size

other = sextant.Figure()
other.axes().line(x, y)
for msg in other.load_style("house.yaml"):
    print("skipped:", msg)
```

`detail="style"` is how the figure looks: margins, gaps and background, each axes' style, grid, legend,
colorbars, scales, tick formats and aspect, the 3D camera and box, polar rings, and every plot object's
options. `"state"` adds what is content-like: titles and the suptitle, limits, tick positions and labels, and
the figure size. Plot data is never written, nor annotation text or `dpi`. The file starts with
`sextant_style: 1`, its format version. `style_yaml()` of a shown figure includes the edits made in the window.

`apply_style_yaml()` and `load_style()` match axes by cell, then by kind, and plot objects by kind and order.
What the file names and this figure lacks (another grid shape, a missing axes, fewer plots) and any bad value
are skipped and described in the returned list (`[]` when everything applied); what the file does not mention
is left alone. A shown figure is updated, as `refresh()` would. Text that is not YAML, not a sextant style
file, or of a newer format version than this library reads is a `ValueError`; a path that cannot be read or
written is an `OSError` (`FileNotFoundError`, …). `fname` is a `str` or `pathlib.Path`.

The window does the same from **File → Export Style…** and **Import Style…**.

---

## Jupyter and IPython display

A `Figure` displays itself as the value of a notebook cell:

```python
fig = sextant.Figure(width=600, height=350)
fig.axes().line(x, np.sin(x))
fig            # the cell shows the PNG
```

`sextant.set_repr_formats("png")` is the default. `set_repr_formats("svg")`, `("png", "svg")` or none at all
(`set_repr_formats()`) choose what a figure offers; SVG is opt-in because a vector 3D scene can be large
and slow to order on every display.

A notebook can also open real windows with `fig.show()`; see [Interactive sessions](#interactive-sessions).

---

## The window

`fig.show()` opens a window and renders the figure there, on a thread of its own.

### show() and waiting

```python
fig.show(block=None)
```

| `block` | Behaviour |
|---|---|
| `None` (default) | In a script: wait until the window is closed. In an interactive session: return at once |
| `True` | Wait until the window is closed |
| `False` | Return at once; the window stays open |

The window stays open until the user closes it or you call `fig.close()`, even if no variable refers to the
figure any more: `show(False)` inside a function leaves its window open, callbacks and all, after the function
returns, as in matplotlib. At interpreter exit, every window is closed.

Other ways to wait:

| Call | |
|---|---|
| `fig.wait_closed(timeout=None)` | Wait until this window is closed (`True`) or `timeout` seconds pass (`False`) |
| `sextant.run()` | Wait until every open figure is closed |
| `fig.is_open()` | Whether the window is open now |
| `sextant.poll_events()` | Process window events once, without waiting; see [Live updates](#live-updates) |

All waits answer Ctrl+C within a tenth of a second (`KeyboardInterrupt`).

Several windows at once:

```python
a = sextant.Figure(title="raw");      a.axes().line(raw)
b = sextant.Figure(title="filtered"); b.axes().line(smooth)
a.show(False)
b.show(False)
sextant.run()                         # until both are closed
```

A `Figure` is also a context manager that closes its window on exit:

```python
with sextant.Figure() as fig:
    fig.axes().line(y)
    fig.show(False)
    ...                               # the window closes when the block ends
```

### Interactive sessions

At a prompt (the plain REPL, `python -i`, IPython, Jupyter), `show()` returns immediately and the window keeps
working between statements: you can pan and zoom it while typing the next line, and changes you make reach it
with `fig.refresh()`.

- **REPL and `python -i`**: sextant pumps the window while the prompt waits for input.
- **IPython in a terminal**: sextant registers an event-loop hook (`%gui sextant`) on the first `show()`,
  unless another GUI loop (Qt, Tk) is active; then it leaves that alone and the window responds during
  sextant's own waits.
- **Jupyter**: windows open on the machine running the kernel. The first `show()` starts a sextant event loop
  in the kernel (`%gui sextant`), unless another GUI loop is active: the window responds, on macOS too, and
  callbacks connected with `connect()` run between cells, without `wait_closed()` or `poll_events()`. Their
  printed output appears under the last cell run. The loop stops by itself when the last window closes;
  `%gui sextant` starts it by hand (it then stays on until `%gui`).

### What the window offers

The window has a **Cosmetic** panel and a **Data** panel docked beside the plot, and menus:

| | |
|---|---|
| **File → Save** | PNG or SVG (by the name's `.png`/`.svg`) at a chosen size, or a chosen plot-frame size. A failed save says why in the window and is issued as a `RuntimeWarning` |
| **File → Resize to plot frame** | Resize the window so a plot area hits a target size |
| **File → Refit layout** | Re-measure tick labels after panning has widened them |
| **File → Export Style… / Import Style…** | Write or apply a [style file](#style-files), for the whole figure or one axes, style or state |
| **View** | Show or hide either panel |
| **Edit → Navigate** | Pan, zoom, box-zoom (2D), orbit and fly (3D) with the mouse and keys |
| **Edit → Back / Forward / Home** | Step through the views: pans, zooms, boxes and 3D camera moves |
| **Edit → Hints** | Hover for values (on by default) |

Click a subplot to select it; the panels edit the selected subplot. Mouse navigation is on by default. Use
`Figure(navigate=False)` to start with it off, or toggle **Edit → Navigate** at any time.

In 2D, with Navigate on, left-drag pans, the wheel zooms at the cursor, and Shift+drag draws a box to zoom to
(a thin box zooms one axis, Esc cancels; with an aspect ratio the box keeps the frame's shape). On a log axis
pan and zoom move whole decades. 3D navigation is in [3d.md](3d.md#camera).

**Back, Forward and Home** step through the views. Home is the limits and camera *your program set*
(automatic where it set none), and a **double-click goes Home** for its subplot, so it returns to your
`set_xlim()` or `set_view()` rather than to automatic limits; a 3D axes with `set_default_camera()` still
returns to that camera.

**Hints** read out the values under the cursor. Give points extra hover text with `hint_labels`, one string
per point:

```python
ax.line(x, y, hint_labels=["", "", "Peak", "", "Trough"])
```

The **Cosmetic** panel edits titles, limits, ticks, grid, frame, legend, colorbars, suptitle, margins, gaps and
grid weights, live. The **Data** panel has a tab per plot object with its appearance and its data as an
editable table.

---

## Live updates

The window renders from a snapshot of the figure. Change the figure from Python, then publish the change with
`fig.refresh()`:

```python
fig = sextant.Figure()
ax = fig.axes()
ax.line(x, y, name="u(t)").set_title("simulation")
fig.show(block=False)

while not fig.wait_closed(1 / 60):     # until the user closes the window
    y = step(y)
    ax.set_line_data(0, x, y)          # replace series 0's data, keep everything else
    fig.refresh()                      # publish
```

**`set_<kind>_data(i, ...)` replaces object `i`'s data** and keeps its options, the axes' titles, limits and
styles, and anything edited in the window. It exists for every kind: `set_line_data`, `set_scatter_data`,
`set_scatter_z_data`, `set_bar_data`, `set_heatmap_data`, `set_fill_data`, `set_stack_data`,
`set_bar_stack_data`, `set_quiver_data`, and the 3D ones. It takes either the plotting call's own data
arguments or the object `<kind>_data(i)` returns:

```python
ax.set_line_data(0, x, y)
ax.set_scatter_z_data(1, x, y, z)
ax.set_heatmap_data(0, field, (0, 1), (0, 1))

d = ax.line_data(0)
d.y *= 2
ax.set_line_data(0, d)
```

`i` counts within the kind, in plotting order (the first `scatter()` is scatter 0 whatever came before it);
negative indices count from the end. The new data is checked as the plotting call would check it, and a bad
one changes nothing. Error bars and `hint_labels` stay while the point count is unchanged and are dropped
otherwise; to replace the error bars with the data, pass them too: `set_line_data(i, d, err=ErrorBar(...))`
(see [error bars after the call](#error-bars-after-the-call)).

`set_bar_data(i, x, height)` keeps `bottom`, `widths` and `colors` while the bar count stays the same.
To replace or clear them, pass a `BarData` object instead (`None` clears a field).

**Hiding an object** keeps it and its data: `set_<kind>_visible(i, False)` (or `visible=False` when plotting)
hides it, `<kind>_visible(i)` reads it. A hidden object is not drawn or exported, has no legend key or colorbar,
takes no hover or pick, and leaves the automatic limits; its colour and draw order stay, so showing it again
puts it back as it was. It exists for every kind, texts included (`set_text_visible`), and the Data panel has a
Visible checkbox per object.

```python
ax.set_line_visible(1, False)
fig.refresh()
```

**Rules:**

- `refresh()` is a `RuntimeError` before `show()` or after the window has closed. Check `fig.is_open()` if you
  are not sure.
- You do not need `refresh()` before `savefig()`: saving uses the figure as you last changed it.
- **Edits made in the window survive `refresh()`**: typed titles, a panned view, retyped data. When you and
  the user change the same thing, the later change wins. `cla()` resets everything, window edits included.
- **macOS**: windows only respond while the main thread is inside sextant. In a loop on the main thread, wait
  with `wait_closed(timeout)` as above, or call `sextant.poll_events()` every iteration (it does nothing on
  Windows and Linux, so the loop stays portable). `poll_events()` raises `RuntimeError` off the main thread on
  macOS.

`fig.frame_stats()` reports render timing since `show()`: `frames`, `total_ms` (render work, excluding
vsync waits), `last_ms`, `max_ms`. Make the figure with `vsync=False` to measure the full cost.

---

## Events

`fig.connect(kind, callback)` calls `callback(event)` for each event of a kind and returns an id for
`fig.disconnect(id)`:

```python
def on_click(e):
    if e.inaxes is ax and e.has_data:
        print(f"clicked ({e.xdata:.3g}, {e.ydata:.3g}) with {e.modifiers}")

cid = fig.connect("mouse_down", on_click)
fig.connect("key_down", lambda e: e.key == "escape" and fig.close())
fig.show()
```

| `kind` | matplotlib name (also accepted) | When |
|---|---|---|
| `"close"` | `"close_event"` | The window closed |
| `"mouse_down"`, `"mouse_up"` | `"button_press_event"`, `"button_release_event"` | A mouse button |
| `"mouse_move"` | `"motion_notify_event"` | The pointer moved over the plot |
| `"scroll"` | `"scroll_event"` | The wheel |
| `"key_down"`, `"key_up"` | `"key_press_event"`, `"key_release_event"` | A key |
| `"resize"` | `"resize_event"` | The plot area changed size |
| `"pick"` | `"pick_event"` | A click on a plot object (a point, bar, cell, …) |

The `Event` fields are listed in [reference.md](reference.md#event). The useful ones:

- `x`, `y`: pixels from the top left of the plot area; `inaxes`: the original Cartesian, polar or 3D host
  under the pointer, or `None`. Compare `cell_id` with `ax.cell_id()` independently of grid position
  (zero for a miss);
- `has_data`, `xdata`, `ydata` (`zdata`): the pointer in data coordinates, NaN when it is not over data;
- `button` (0 left, 1 right, 2 middle), `double_click`, `modifiers` (`("ctrl", "shift")`, …), `key`
  (`"a"`, `"ctrl+a"`, `"escape"`, `"f5"`, `"left"`, …), `scroll_y`, `width`/`height` for resize;
- `x2data`/`y2data`: over an axes with a `twiny()` / `twinx()`, the twin's coordinate under the pointer (NaN
  without one); `xdata`/`ydata` stay the host's;
- for a pick: `pick_kind` (`"line"`, `"scatter"`, `"bar"`, `"heatmap"`, `"quiver"`, `"fill"`, `"pie"`, …),
  `pick_object` (the object's [id](#objects-and-ids), 0 = none; `find_object(id)` gives its kind and the `i` of
  `<kind>_data(i)`), `pick_index` (the point, bar, slice or vertex; a fill's segment *i*, between its points *i*
  and *i* + 1; a stack's layer; an isosurface's level; a volume's sample), `pick_row`/`pick_col` (a heatmap
  cell's x and y index; a `bar_stack`'s layer and bar), `pick_rows`/`pick_cols` (that grid's size as drawn),
  `pick_plane` (in 3D: the plane's id, 0 for an object of
  the axes itself), `pick_twin` (0 the axes' own, 1 its `twinx()`, 2 its `twiny()`; in a twinned cell, ask the
  axes it names).

```python
def on_pick(e):
    if e.pick_kind == "scatter":
        found = e.inaxes.find_object(e.pick_object)       # None if removed since
        if found:
            d = e.inaxes.scatter_data(found[1])
            print("picked point", e.pick_index, d.x[e.pick_index], d.y[e.pick_index])

fig.connect("pick", on_pick)
```

**What a press picks.** A point, marker, arrow or path vertex within the **pick radius** answers first, the
nearest (`Figure(pick_radius=12)` by default, or `fig.set_pick_radius(px)`); otherwise the topmost bar, fill or
heatmap cell the press is *inside*, whose position is the event's `xdata`/`ydata`. Reference lines, spans and
texts are decorations and are never picked.

`consumed` says what sextant itself did with the input (`"navigate"` for a pan, `"select"` for selecting a
subplot, …); your callback still runs.

**Where callbacks run.** Events are queued by the window and delivered on your thread, while it is inside
`show()` (blocking), `wait_closed()`, `run()`, `poll_events()` or `fig.dispatch_events()`, or waiting at an
interactive prompt. A script that never waits receives no events. A callback can change the figure and call
`refresh()`.

An exception in a callback is reported through `sys.unraisablehook` (printed, by default) and delivery
continues. `KeyboardInterrupt` is raised from the wait that was delivering. A callback lives as long as the
`Figure` object it was connected through.

---

## Objects and ids

Every plotting call's object has an id. `last_object()` is the id of the object the latest call made (a
`stack()` or `bar_stack()` is one object, all its layers); `remove(id)` takes it out for good:

```python
ax.line(x, y, name="data")
fit = ax.last_object()
ax.line(x, model(x), linestyle="dashed", name="fit")
kind, i = ax.find_object(fit)          # (PickKind.LINE, 1): the i of line_data(i)
ax.set_zorder(fit, 2)                  # draw it on top
ax.remove(fit)                         # gone; True
```

- An id stays valid when other objects are removed; removing shifts the indices of the later objects of its
  kind, so `<kind>_data(i)` follows the new order.
- An id that is not there (removed already, unknown, another axes') changes nothing: `remove()` and
  `set_zorder()` return `False`, `find_object()` and `zorder()` `None`, and a warning goes through the message
  handler.
- A `zorder` is a signed 32-bit int. An integral float such as `2.0` is accepted; `2.5` (or NaN) is a
  `TypeError`, a value outside the range an `OverflowError`.
- `Plane2D` and `PolarAxes` have the same calls; `Axes3D` has `last_object()`, `remove()`, `find_object()`,
  `set_zorder()` and `zorder()` for its own objects, plus `last_plane()`, `remove_plane(id)` and
  `plane_index(id)` (the `i` of `plane_at(i)`). Its `set_zorder()` takes an object's or a plane's id and sets
  its group: a higher group paints over a lower one, depth sorts within one ([3d.md](3d.md#zorder-groups)).
  A removed `Plane2D` stays usable but is no longer drawn.

---

## Reading back

`Axes` (and `Plane2D`, `Axes3D`) report what they hold now, including edits made in the window:

```python
ax.title(); ax.xtitle(); ax.ytitle()
ax.xlim()                      # (lo, hi) as drawn: set, panned, or automatic
ax.xscale(); ax.aspect()       # the scale and the aspect ratio
ax.line_count()
d = ax.line_data(0)            # LineData(x=array(...), y=array(...))
```

Each kind has `<kind>_count()` and `<kind>_data(i)`, returning an object named after the kind (`LineData`,
`ScatterData`, `ScatterZData`, `BarData`, `HeatmapData`, `HeatmapTriData`, `ContourData`, `FillData`,
`StackData`, `BarStackData`, `QuiverData`, `AxLineData`, `AxSpanData`, `PolyData`, `CircleData`, `WedgeData`,
`PieData`; in 3D `Bar3DData`, `SurfaceData`, `SurfaceTriData`, `IsosurfaceData`, `IsosurfaceTetData`,
`VolumeData`, `Scatter3DData`, `Line3DData`, `Quiver3DData`) whose attributes are numpy arrays named after the plotting call's arguments.
Texts read back the same way: `text_count()`, `text_data(i)` (`TextData`, in 3D `Text3DData`).
`bar_data` covers `sextant.hist()` (bin centres and heights). `BarData.widths` and `BarData.colors` are
one width and one RGBA row per bar respectively, or `None` when not set per bar. `line_data` covers
`sextant.ecdf()`, `heatmap_tri_data` covers `sextant.hist_hex()` and `heatmap_data` covers `sextant.imshow()`
and `sextant.hist2d()`. `HeatmapData.data` is `(nx, ny)`, x first for images too, rounded to single
precision. `ScatterData.sizes` and `BarData.bottom` are `None` when the
whole series shares one `size` or stands on 0; `StackData.ys` and `BarStackData.heights` hold the layers as
given, one row each, not stacked. Error bars and options read back through their own calls, below.

The arrays are yours: change them in place and pass the object back to `set_<kind>_data(i, d)`. The data
classes can also be built directly: `sextant.LineData(x, y)`.

### Error bars after the call

`line_errorbar(i)`, `scatter_errorbar(i)`, `scatter_z_errorbar(i)` and `bar_errorbar(i)` on `Axes` and
`Plane2D` (`scatter3d_errorbar(i)` and `line3d_errorbar(i)` on `Axes3D`, see [3d.md](3d.md#error-bars))
return the object's error bars as it holds them: an `ErrorBar` whose ends (`y_cap_lo`, `x_box_hi`, …) are
read-only, each a numpy array with one value per point or `None`. `any()` is `False` when every end is `None`:
the object has none. Pass it back to any call that takes one.

`set_<kind>_errorbar(i, err)` adds, replaces or, with `None` (or an `ErrorBar` with no ends), removes them,
keeping the points; each end given must hold one value per point, else `ValueError`. Their look stays the
options' `errorbar`. `set_<kind>_data(i, d, err=...)` replaces the data and the error bars together, so the
point count may change:

```python
sigma = np.full(len(x), 0.2)
ax.set_line_errorbar(0, ErrorBar(y_box_lo=sigma))       # add them after the call
ax.line_errorbar(0).y_box_lo                             # array([0.2, 0.2, ...])
ax.set_line_errorbar(0, None)                            # and take them off
ax.set_line_data(0, sextant.LineData(x2, y2), err=ErrorBar(y_cap_lo=e2))   # new points, new error bars
```

### Options after the call

`<kind>_options(i)` returns the options an object holds, as a dict of the plotting call's keywords: what the
call took, with the colour it took from the cycle filled in, and later edits (the panels,
`set_<kind>_visible()`, `set_zorder()`). Enums come back as members, colours as `(r, g, b, a)` tuples, and
`errorbar` as a dict. `set_<kind>_options(i, **opts)` changes only the keywords given; the rest keep their
current values. They are checked as the plotting call checks them (a bad one changes nothing), and the data,
error bars, id and index stay, as do the object's `hint_labels` (a `hint_labels` keyword here is ignored).
Both exist for `line`, `scatter`, `scatter_z`, `bar`, `heatmap` (with `sextant.imshow()`, `imshow_rgb()`,
`heatmap_rec()` and, on `Axes` only, `sextant.hist2d()`), `heatmap_tri` (including `sextant.hist_hex()`) and
`contour` on `Axes` and `Plane2D`, and `surface`, `surface_tri`, `isosurface`, `isosurface_tet`, `volume`,
`scatter3d` and `line3d` on `Axes3D`:

```python
ax.line_options(0)["linewidth"]                  # 1.5
ax.set_line_options(0, linewidth=3, marker="o")  # the colour, name, ... stay
ax.set_scatter_options(1, **ax.scatter_options(0))   # scatter 1 takes scatter 0's look
```

To carry the looks of a whole figure to another, use a [style file](#style-files).

---

## Threads

sextant objects can be used from any Python thread; calls on one figure are serialized. Waiting
(`show()`, `wait_closed()`, `run()`) releases the GIL, so other Python threads run meanwhile, and one thread
can update a figure while another waits on it:

```python
import threading

def worker():
    while fig.is_open():
        ax.set_line_data(0, x, acquire())
        fig.refresh()

fig.show(block=False)
threading.Thread(target=worker, daemon=True).start()
fig.wait_closed()
```

On macOS, window events are processed only on the main thread, so keep `show()` and the waiting there and let
other threads do the updating; `poll_events()` raises `RuntimeError` on any other thread. Callbacks run on the thread that delivers them (see [Events](#events)).
For exports from several processes, see [Exports and processes](#saving-and-rendering).

---

## Errors and warnings

| Raised | When |
|---|---|
| `TypeError` | An unknown keyword option (the message lists the valid ones); an option or argument of the wrong type, including an unknown enum name or colour; an array of the wrong dimensionality; a `zorder` that is not an integer (`2.5`) |
| `ValueError` | Mismatched lengths; a non-finite text coordinate; an error-bar array that is not one per point; an empty or non-finite heatmap range; a bad subplot index, a second grid shape, or an occupied cell; a non-finite reference line; a log scale on a
heatmap's axes; a bad tick format; a negative aspect; a non-positive `resize()` size or dpi, or `raster_res`; an unknown `savefig` format; a 2-D grid of the wrong shape; a style file that is not one, or is newer than the library; for 3D see [3d.md](3d.md#errors) |
| `IndexError` | A `<kind>_data(i)` or `set_<kind>_data(i, …)` index out of range |
| `OverflowError` | A `zorder` outside the signed 32-bit range |
| `RuntimeError` | `refresh()` before `show()` or after the window closed; `poll_events()` off the main thread on macOS; a window that cannot be created (on Linux without an X display, with a hint about `DISPLAY`); an export in a `fork()`ed child after the parent exported |
| `OSError` | Writing a file, or reading a style file, failed (`FileNotFoundError`, `PermissionError`, … as the cause dictates); on Windows, a file name with `:` other than a drive letter's |

A call that raises changes nothing.

**Warnings.** Problems that do not stop a call (no usable font found, math that does not parse, an SVG export
that hit its work bound) are issued as `RuntimeWarning`, so the `warnings` module controls them:

```python
import warnings
warnings.simplefilter("error", RuntimeWarning)       # make them exceptions, or:
sextant.set_message_handler(lambda msg: log.info(msg))   # route them elsewhere
sextant.set_message_handler(None)                     # back to warnings
```

The handler runs on the thread whose call raised the message. What a window reports by itself, such as a failed
File > Save, arrives when the figure's events are delivered, or in `close()`. The handler may use the figure; on
macOS that is a `RuntimeError` while `show()` on another thread waits for its window. An exception from it is
reported through `sys.unraisablehook`.

---

## Lifetime

- A figure lives while any Python object refers to it: the `Figure`, or one of its `Axes`, `Axes3D` or
  `Plane2D`.
- A shown figure also lives while its window is open: sextant holds it, with its callbacks, until the window
  is closed by the user or by `fig.close()`, then lets it go.
- `fig.close()` closes the window but keeps the figure: it can still be saved, changed and shown again.
- At interpreter exit, sextant closes every window first, so a script may end with windows open.
