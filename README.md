<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/BackslashStudio/sextant/v1.5.1/doc/icons/sextant-logo-dark.svg">
    <img src="https://raw.githubusercontent.com/BackslashStudio/sextant/v1.5.1/doc/icons/sextant-banner.svg" alt="sextant" height="96">
  </picture>
</p>

<p align="center"><b>Plotting for Python that never gets in the way.</b></p>

<p align="center">
  <a href="https://pypi.org/project/pysextant/"><img src="https://img.shields.io/pypi/v/pysextant" alt="PyPI"></a>
  <img src="https://img.shields.io/pypi/pyversions/pysextant" alt="Python versions">
  <img src="https://img.shields.io/badge/platforms-Windows%20%7C%20Linux%20%7C%20macOS-lightgrey" alt="Windows | Linux | macOS">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="MIT"></a>
</p>

![A wave-interference heatmap, a surface over its own contour map, and the Lorenz attractor, drawn by sextant](https://raw.githubusercontent.com/BackslashStudio/sextant/v1.5.1/doc/images/hero/banner.png)

Python bindings for [sextant](https://github.com/BackslashStudio/sextant), a C++20 library for scientific
data visualization: 2D and 3D figures in an interactive OpenGL window, and PNG/SVG export with or without a
display. It exists so that looking at your data takes a few lines and no notebook. Use the core API for new code.
The [matplotlib-style interface](#matplotlib-style-code) is deprecated.

```python
fig.axes().line(t, signal, color="blue", name="x(t)").grid()
fig.show()                 # in a REPL the window opens and your prompt stays live
```

Aimed at people who want to see what a simulation is doing while it runs, or to inspect an array during a
debugging session, with an interactive window that needs no event loop.

---

## Install

```sh
python -m pip install pysextant
```

On PyPI it is **`pysextant`** (`sextant` there is an unrelated project); it imports as `sextant`. Wheels cover
Python 3.10 or later on Windows (x86-64), Linux (x86-64, glibc 2.27+) and macOS 11+ (Apple Silicon and Intel);
the only dependency is numpy. **[doc/install.md](https://github.com/BackslashStudio/sextant_py/blob/v1.5.1/doc/install.md)** has everything else: building
[from source](https://github.com/BackslashStudio/sextant_py/blob/v1.5.1/doc/install.md#from-source), [conda](https://github.com/BackslashStudio/sextant_py/blob/v1.5.1/doc/install.md#in-a-conda-environment),
[what each platform needs at run time](https://github.com/BackslashStudio/sextant_py/blob/v1.5.1/doc/install.md#running-it) (X11/EGL on Linux, the main thread on macOS,
OpenGL 3.3 on Windows) and [troubleshooting](https://github.com/BackslashStudio/sextant_py/blob/v1.5.1/doc/install.md#troubleshooting).

## Why you might want it

- **`show()` returns at a prompt.** In a REPL, IPython or Jupyter the window runs on its own thread and your
  session stays live. In a loop, `show(block=False)`, update the data in place, and call `refresh()`. There is
  no event loop to hand your program over to.
- **Typed, with enums as strings.** Options are plain keyword arguments, `color="blue", linewidth=2,
  name="fit"`, and enums are strings, `linestyle="dashed"`. The package ships type information (`py.typed`
  and a generated stub), so your editor completes option names and a type checker rejects a wrong option or
  enum value (tested with mypy).
- **2D and 3D in one grid.** A 3D scene is just another subplot. It holds bars, surfaces, meshes, point
  clouds, paths, and 2D planes carrying any 2D plot, and orbits, pans and zooms with the mouse.
- **A control panel and a data panel come with the window.** Titles, limits, ticks, colours and fonts are
  editable live; so is the data itself, in shaded tables, with every edit redrawn as you type.
- **What you see is what you save.** The window, the PNG and the SVG go through one layout pass, so a saved
  file matches the screen rather than approximating it.
- **Stays interactive at scale.** A million-point line pans and zooms smoothly.
- **Hands your data straight in.** numpy arrays and anything array-like go in as they are.
- **Talks back.** Clicks, keys and picks on the plot reach your callbacks with the data coordinates and the
  object under the cursor.
- **Matplotlib habits carry over.** `sextant.pyplot` runs the common matplotlib calls; what sextant cannot
  draw raises an error instead of being ignored.

## Quick start

```python
import numpy as np
import sextant

t = np.arange(300) * 0.04
envelope = np.exp(-0.25 * t)
signal = envelope * np.sin(4.0 * t)

fig = sextant.Figure(width=900, height=480)
(fig.axes()
    .line(t, signal, color="blue", linewidth=2, name="displacement")
    .line(t, envelope, color="red", linestyle="--", name="envelope")
    .set_title("Damped oscillator")
    .set_xtitle("time (s)")
    .set_ytitle("x (m)")
    .legend()
    .grid())

fig.savefig("quickstart.png")   # needs no window
fig.show()                      # in a script, blocks until the window is closed
```

![A damped sine curve with its dashed envelope](https://raw.githubusercontent.com/BackslashStudio/sextant/v1.5.1/doc/images/readme/quickstart.png)

## 2D plots

![Six subplots: styled lines with a legend, a series with error bars, a heatmap with labelled contours, a histogram, a bar chart, and a colour-mapped scatter](https://raw.githubusercontent.com/BackslashStudio/sextant/v1.5.1/doc/images/readme/gallery_2d.png)

|                     |                                                                                                                           |
|---------------------|---------------------------------------------------------------------------------------------------------------------------|
| `line`              | Polylines, solid, dashed, dotted or dash-dot, any width, open or closed, optionally stepped, with markers. Millions of points. |
| `scatter`           | Sixteen marker shapes, per-series colour and size, or a size per point (bubble charts).                                   |
| `scatter_z`         | Scatter whose colour comes from a third value, with a colorbar.                                                           |
| `bar`               | Vertical or horizontal bars, with per-bar widths, colours and bases (`bottom`).                                         |
| `bar_stack`         | Stacked bars from layers of heights, negative ones stacking downward; hover names the layer.                              |
| `sextant.hist`      | Histograms with even or unequal bins, weights, density and cumulative counts.                                         |
| `heatmap`, `sextant.imshow` | Colour-mapped matrices over real coordinates or indices, with traced and labelled **contour lines**, on linear, log or symlog axes. |
| `imshow_rgb`        | RGB and RGBA images, drawn as given.                                                                                      |
| `heatmap_rec`       | Cells of any size, between given edges (matplotlib's `pcolormesh`).                                                       |
| `heatmap_tri`       | Values on a triangle mesh, smoothly shaded (`tripcolor`).                                                                 |
| `sextant.ecdf`      | Empirical cumulative distributions and their complements. |
| `sextant.box_whisker`, `sextant.violin` | Compare groups with box plots or smoothed distributions. |
| `sextant.hist_hex`  | Count points in hexagonal bins. |
| `sextant.hist2d`    | Points binned into a heatmap, evenly or by edges.                                                                         |
| `contour`           | Contour lines, or filled bands with `filled=True`, of a gridded z, with labels and a stepped colorbar.                    |
| `fill`              | The area between two curves, or down to a value. Gaps, steps and crossings handled.                                       |
| `stack`             | Stacked areas with a zero, symmetric or streamgraph baseline.                                                             |
| `quiver`            | An arrow per point or per grid cell, optionally coloured through a colormap with a colorbar.                              |
| `axline`, `axspan`  | Reference lines and bands across the frame, horizontal, vertical or (lines) at any slope.                                 |
| shapes              | Polygons, circles, wedges and rings, in data, frame-fraction or pixel coordinates.                                        |
| `pie`               | Pie and donut charts with labels, percentages and exploded slices.                                                        |
| polar axes          | `add_subplot_polar()`: lines, markers, bars, fills and text over θ and r, with a full or partial circle.                 |
| error bars          | A capped whisker for an observed range plus a box for a spread, one- or two-sided, on lines, bars and both scatter kinds. |

`sextant.hist`, `sextant.hist2d` and `sextant.imshow` take the axes first and return it:
`sextant.hist(ax, samples, edges=[0, 1, 2, 5, 10])`. For a box plot, pass one sample per group:
`parts = sextant.box_whisker(ax, [control, treatment])`.

Drawn in one figure: a confidence band with a reference line and span, a streamgraph, an arrow field, a
log-log plot with minor ticks, a second y axis, and stacked horizontal bars.

![Six subplots: fill with a line and a span, a streamgraph, a quiver field, a log-log plot, twin y axes, and stacked horizontal bars](https://raw.githubusercontent.com/BackslashStudio/sextant/v1.5.1/doc/images/readme/gallery_2d_more.png)

Series without a colour take the next one from a ten-colour cycle, so several lines in one axes come out
distinct with no styling at all. Objects draw in the order you plot them, whatever their kind, unless a
`zorder` says otherwise. Any of them can be hidden with `visible=False` (a hidden object also leaves the
automatic limits), or removed by the id its call returned. Colour-mapped kinds take a log, two-slope or
boundary norm.

## 3D plots

![Six 3D subplots: bars, a colour-mapped surface, a triangulated mesh, point clouds, a coloured knot, and heatmap slices](https://raw.githubusercontent.com/BackslashStudio/sextant/v1.5.1/doc/images/readme/gallery_3d.png)

```python
fig = sextant.Figure(width=1100, height=520)
fig.add_subplot(1, 2, 1).line(t, signal).set_title("2D")
ax3 = fig.add_subplot3d(1, 2, 2)                 # beside the 2D cell in the same grid
ax3.surface("xy", x, y, heights, colormap=True, colorbar=True)
ax3.plane("xy", -10.0).heatmap(field, (-3, 3), (-3, 3))   # a 2D plane inside the scene
```

|               |                                                                                              |
|---------------|----------------------------------------------------------------------------------------------|
| `bar3d`       | Bars on a grid, standing along any axis, stackable with per-bar bases.                       |
| `surface`     | A sheet over a grid, flat or colour-mapped by height, with an optional wireframe.            |
| `surface_tri` | A sheet on a triangle mesh: give the triangles, or let sextant triangulate scattered points. |
| `isosurface`  | The surfaces where a sampled 3D field equals given levels, on a grid or scattered points.    |
| `volume`      | A 3D field as a translucent medium, with an opacity curve over its values.                   |
| `scatter3d`   | Markers in space, flat or colour-mapped, with depth shading.                                 |
| `line3d`      | A path through space, flat or colour-mapped along its length, open or closed.                |
| `quiver3d`    | An arrow per point in space, flat or colour-mapped.                                          |
| `plane`       | A plane in the scene carrying any 2D plot: heatmaps, lines, scatter, bars, fills, arrows.    |
| error bars    | Whiskers and boxes on `scatter3d` and `line3d`, along any axis.                              |
| camera        | Orthographic or perspective, orbit, pan and zoom, a box of any aspect or equal units.        |
| axes          | Linear, log or symlog on each axis, minor ticks, tick formats, any axis or pane hidden.      |

Anything can be translucent: bars through a sheet through a plane are ordered correctly per pixel. A `zorder`
puts objects in groups, a higher one drawn over a lower one from any angle:

```python
ax3.set_zscale("log")
ax3.scatter3d(xs, ys, zs, color="red", zorder=1)          # over the surface, whatever the camera
fig.savefig("scene.svg")                                # each 3D group one image, the rest vector
```

See [the 3D guide](https://github.com/BackslashStudio/sextant_py/blob/v1.5.1/doc/3d.md).

## Axes, layout and style

![Three axes: log-log with a minor grid, a log y axis, and a symlog y axis](https://raw.githubusercontent.com/BackslashStudio/sextant/v1.5.1/doc/images/docs/scales.png)

- **Scales.** `set_xscale()` / `set_yscale()` (and `set_zscale()` in 3D) take `"log"` or `"symlog"`; ticks
  fall on decades, minor ticks and a minor grid are one switch, and pan and zoom move whole decades.
- **Several axes in one frame.** `twinx()` / `twiny()` add a second y (x) axis over the same frame,
  `sharex()` / `sharey()` tie limits and scales across subplots, and `set_aspect(1.0)` keeps a circle round.
  For the same data in different units, use `secondary_xaxis()` on top or `secondary_yaxis()` on the right.
- **Layout.** `add_subplot(rows, cols, index)` grids, cells spanning several columns or rows, adjustable
  column and row ratios. Place a free cell or zoom inset with `add_axes()` or `inset_axes()` without changing the grid.
  In pyplot, use `GridSpec` for slices or `subplot_mosaic()` for named panels.
- **Decoration.** Shared titles, figure text and fixed-pixel images. Give each cell and the figure their own
  multi-column legend with live keys. Colorbars on any side, grids, explicit ticks and tick labels,
  axes that cross at any point, per-axis fonts, colours
  and tick lengths. In 2D, rotate tick labels, set a target tick count or adjust the margins around the data.
- **Colormaps.** 26 of them: perceptual (viridis, plasma, inferno, magma, cividis, turbo), sequential,
  diverging and cyclic ones that wrap. Add your own with `register_colormap()`.
- **Styling.** Figure and plot-area backgrounds (transparent if you like), hidden ticks per axis, marker
  outlines and hollow markers.
- **Read-back.** Every plot's data, options and error bars, the titles and the limits as drawn can be read
  back, including what the user edited in the window, and replaced after the call.
- **Style files.** `save_style()` writes a figure's look as readable YAML, and `load_style()` applies it to
  another figure; the window's File menu does the same.
- **Diagnostics.** `sextant.set_message_handler()` routes sextant's warnings to your logger.

## Text and math

Labels over the plot, with or without an arrow, and math in any string: titles, axis titles, legends,
colorbars, tick labels and texts.

![A damped oscillator whose title, axis titles and legend are math, with annotations holding a fraction, a root and an integral, beside a 3D surface with its maximum labelled and its minimum annotated](https://raw.githubusercontent.com/BackslashStudio/sextant/v1.5.1/doc/images/readme/text_math.png)

```python
(ax.set_title(r"Damped oscillator: $x(t) = e^{-\gamma t}\sin(\omega t)$")
   .text(r"$\omega_d = \sqrt{\omega^2 - \gamma^2}$", 8.5, 0.7, ycoords="fraction")
   .annotate(t_peak, x_peak, "first peak", 0.6, 0.8, coords="fraction"))   # an arrow to the data point
```

Each coordinate is a data value or a fraction of the frame, so a label can follow the data on one axis and stay
put on the other. Texts work in 3D too, keep their pixel size under zoom, and render the same in the window, the
PNG and the SVG.

Math is written between dollars, TeX style, and laid out by sextant itself:

![Each math string as written beside how it draws: scripts, fractions, roots, accents, sized delimiters, sums and integrals with limits, bold and blackboard letters](https://raw.githubusercontent.com/BackslashStudio/sextant/v1.5.1/doc/images/docs/mathtext.png)

Sub- and superscripts, Greek letters and about 150 symbols, `\frac` and `\binom`, `\sqrt[n]{}`, accents
(`\hat`, `\vec`, `\widehat`), `\left( \right)` and `\big` delimiters sized to their contents, `\sum \int \lim`
with limits, `\mathbf`, `\mathbb`, `\mathcal`, and italic letters as in TeX. `Figure(math_fontset="stix")`
draws it in STIX or Computer Modern when installed.

## matplotlib-style code

> **Deprecated in 1.5.0.** `sextant.pyplot` will be removed in 2.0.0.
> See [Moving to the core API](https://github.com/BackslashStudio/sextant_py/blob/v1.5.1/doc/pyplot_migration.md).

`sextant.pyplot` covers the common calls: `plot`, `step`, `scatter`, `bar`/`barh`, `hist`, `ecdf`,
`hexbin`, `boxplot`, `violinplot`, `fill_between`,
`stackplot`, `quiver`, `axhline`/`axvspan`, `errorbar`, `imshow`, `pcolormesh`, log scales, `twinx`, shared
axes, 3D `plot_surface`/`scatter`/`bar3d` with log scales and `computed_zorder`, `text`/`annotate`, `$...$`
math in labels, colorbars, `mpl_connect` events and `pause`/`ion`.

```python
import numpy as np
import sextant.pyplot as plt

x = np.linspace(0, 10, 100)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(x, np.sin(x), "r-", label="sin")
ax.scatter(x[::10], np.cos(x[::10]), label="cos, sampled")
ax.set_xlabel("x")
ax.legend()
plt.savefig("mpl.png")
plt.show()
```

In Jupyter a figure displays inline as PNG. The [pyplot guide](https://github.com/BackslashStudio/sextant_py/blob/v1.5.1/doc/pyplot.md)
lists what is and is not supported.

## React to the user

Callbacks get the mouse, the keyboard and what was clicked. They run on your thread, so they can change the
figure freely. At a prompt or in Jupyter they run between commands; in a script they run inside
`wait_closed()` or `poll_events()`.

```python
ax.line(x, y, name="fit")
fit = ax.last_object()                      # the id a pick reports

def on_click(e):
    if e.inaxes is ax and e.has_data:
        print(f"clicked at ({e.xdata:.3g}, {e.ydata:.3g})")

def on_pick(e):
    if e.pick_object == fit:
        print("picked the fit, point", e.pick_index)

fig.connect("mouse_down", on_click)
fig.connect("pick", on_pick)
fig.show(block=False)
while not fig.wait_closed(1 / 60):          # deliver events until the window closes
    pass
```

A pick finds a point, marker or arrow within `pick_radius` pixels, or the bar, fill, stack layer, heatmap cell, shape or
pie slice the cursor is inside, and names it by its id.

## Watch it run

Plot once, then replace the data in place and publish it. The window keeps up on its own thread; closing it
ends the loop.

```python
fig = sextant.Figure()
ax = fig.axes()
ax.line(x, y)
fig.show(block=False)

while not fig.wait_closed(1 / 60):      # until the window is closed
    y = simulate_step(y)
    ax.set_line_data(0, x, y)           # keeps titles, limits and styles
    fig.refresh()
```

## Output

- **A live window: `fig.show()`.** Pan, zoom, box-zoom with Shift+drag, orbit, hover for values, step back and
  forward through views, edit the plot and its data, save from the File menu.
- **PNG: `fig.savefig("out.png")`.** Supersampled, at any DPI: `dpi=192` writes the same layout at twice the
  pixels.
- **SVG: `fig.savefig("out.svg")`.** Vector and resolution-independent. A 3D scene's geometry is embedded as
  one image per zorder group, so it opens without seams in Inkscape or Illustrator, while its box, ticks and
  text stay vector; `vectorize=True` writes it all as polygons. Where no OpenGL context can be made the file
  is written all vector, so it works on any headless server.
- **In memory: `render_png()`, `render_svg()`.** The same bytes the files would hold, for a web server, a GUI
  or a test.
- **No display needed on Linux.** PNG export runs in containers, CI and SSH sessions through EGL.

## Documentation

[doc/README.md](https://github.com/BackslashStudio/sextant_py/blob/v1.5.1/doc/README.md) indexes it: the [core API guide](https://github.com/BackslashStudio/sextant_py/blob/v1.5.1/doc/api.md), [3D plots](https://github.com/BackslashStudio/sextant_py/blob/v1.5.1/doc/3d.md),
[`sextant.pyplot`](https://github.com/BackslashStudio/sextant_py/blob/v1.5.1/doc/pyplot.md) and the [option reference](https://github.com/BackslashStudio/sextant_py/blob/v1.5.1/doc/reference.md).

## Agent skill

[`skills/sextant/`](https://github.com/BackslashStudio/sextant_py/tree/v1.5.1/skills/sextant) is an
[Agent Skill](https://agentskills.io) that teaches a coding agent the core `Figure`/`Axes` API: where it differs
from matplotlib, the signatures (generated from the type stub) and runnable examples. Copy or symlink the
folder into your agent's skills folder (Claude Code `~/.claude/skills/`, Codex `~/.agents/skills/`). It is
written for the `pysextant` version it ships with.

## License

MIT. The extension links sextant and the code it bundles (FreeType, libpng, zlib, GLFW, Dear ImGui, NanoVG,
stb, glad); their notices are in `extern/sextant/THIRD_PARTY_NOTICES.md`, which every wheel and sdist carries
(`*.dist-info/licenses/`). Portions of this software are copyright © 2026 The FreeType Project
(www.freetype.org). All rights reserved.
