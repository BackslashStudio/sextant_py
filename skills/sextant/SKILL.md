---
name: sextant
description: Plot and visualise data from Python with sextant (PyPI `pysextant`, `import sextant`) through its core Figure/Axes API — line, scatter, bar, histogram, heatmap, contour, quiver, 3D, polar and pie charts saved to PNG or SVG without a display. Use when the user asks for a chart or figure with sextant, or when the project already imports sextant.
---

# sextant (Python, core API)

Written for **pysextant 1.5**. Check what is installed first:

```bash
python -c "import importlib.metadata as m; print(m.version('pysextant'))"
```

If it is another minor version, names below may differ: trust the installed stub (see *Finding a signature*).
Install with `pip install pysextant`. Use the core API shown here, not `sextant.pyplot` (a matplotlib
look-alike), unless the user asks for pyplot.

## The model

- `fig = sextant.Figure(width=800, height=600)` — size in **pixels**, not inches.
- One grid per figure: `fig.add_subplot(rows, cols, index)` (1-based), a span `add_subplot(rows, cols, (first, last))`;
  `fig.axes()` is the single 1×1 cell. Also `add_subplot3d(...)` → `Axes3D`, `add_subplot_polar(...)` → `PolarAxes`.
- On any projection, `ax.inset_axes((left, bottom, width, height))` creates a Cartesian inset. Use
  `inset_axes3d` or `inset_axes_polar` for other projections. The whole cell, including decorations, fits
  in fractions of the parent's data frame. Insets can nest; `cla()` keeps them, `fig.remove_axes(ax)` removes them.
- Plot methods are on the axes and **return the axes**, so calls chain. Data is copied (numpy, lists, pandas columns).
- Options are **keyword arguments**; enum values are **strings** (`linestyle="--"`, `marker="o"`, `cmap="viridis"`).
- `fig.savefig("out.png")` or `"out.svg"`. **No window or display is needed.** Never call `show()` unless asked.

```python
import numpy as np
import sextant

x = np.linspace(0, 10, 200)
fig = sextant.Figure(width=900, height=500)
ax = fig.add_subplot(1, 1, 1)
(ax.fill(x, np.sin(x) - 0.2, np.sin(x) + 0.2, color="gray", alpha=0.2, name="band")   # drawn first
   .line(x, np.sin(x), color="blue", linewidth=2, name="sin")
   .scatter(x[::10], np.cos(x[::10]), color="orange", size=8, marker="o", name="cos samples")
   .set_title("Example").set_xtitle("t (s)").set_ytitle("value")
   .grid(True).legend(anchor="inside_tr"))
fig.savefig("example.png")
```

## Work loop

1. Write the script to a file; keep data generation and plotting in it.
2. Run it. An error names the problem precisely: a wrong keyword raises `TypeError` **listing every valid
   keyword**, a bad colour lists the colour forms — read it and fix, don't guess.
3. **Open the PNG and look at it** (read the image file). Check titles, ranges, colours, legend, nothing clipped.
4. Fix and repeat. Deliver the script and the image path.

## Where sextant differs from matplotlib

| You might write (matplotlib) | In sextant |
|---|---|
| `ax.plot(x, y, "o-")` | `ax.line(x, y)`; no format string, **no markers on a line**: add `ax.scatter(x, y)` |
| `set_xlabel` / `set_ylabel` | `set_xtitle` / `set_ytitle` (3D: `set_ztitle`) |
| `ax.errorbar(x, y, yerr=e)` | `ax.line(x, y, err=sextant.ErrorBar(y_cap_lo=e))` — offsets, one end = symmetric; also on `scatter`, `bar` |
| `barh(y, w)` | `bar(y, w, orientation="horizontal")`; `width` is a **fraction of the bar spacing** |
| `axhline(y)` / `axvline(x)` | `axline(y)` / `axline(x, orientation="vertical")`; spans `axspan(lo, hi)` |
| `fill_between(x, y1, y2)` | `fill(x, y1, y2)` |
| `stackplot` | `stack(x, [y1, y2], names=[...])` |
| `scatter(x, y, c=z)` | `scatter_z(x, y, z, vmin=..., vmax=..., colorbar=True)` |
| `s=` (area, pt²) | `size=` marker **diameter in pixels**; `sizes=` per point. 2D scatter `alpha` defaults to **0.8** |
| `imshow(Z, extent=...)` | `heatmap(Z.T, (x0, x1), (y0, y1))` — **outer cell edges**; y index 0 at the **bottom** (`origin="lower"`) |
| colour maps default to the data range | `heatmap`/`imshow`/`scatter_z`/`quiver`: `vmin`/`vmax` default to **0..1** — set them. `contour`, `hist2d`, `hist_hex` and 3D use the data range |
| `plt.colorbar(im)` | `colorbar=True` on the plot call; `name=` titles it |
| `"C0"`, `"k"`, `"tab:blue"` | not accepted: `"blue"`, `"black"`, `"#1f77b4"`, `(r, g, b[, a])` floats 0..1. Names are tab10's |
| `legend()` inside, best place | default is **outside right**; `legend(anchor="inside_tl")` … `"inside_br"` |
| `set_xticks([])` hides ticks | `[]` restores automatic ticks; hide with `set_axes_style(show_xticks=False, show_xtick_labels=False)` |
| `ax.spines["top"].set_visible(False)` | `set_axes_style(spines={"top": {"on": False}, "right": {"on": False}})` |
| `ax.hist(x)` / `ax.hist2d(x, y)` / `ax.imshow(Z)` | `sextant.hist(ax, x)` etc.: module functions, axes first; they return the axes (compute counts with numpy) |
| `ax.boxplot([a, b], showmeans=True)` | `parts = sextant.box_whisker(ax, [a, b], means=True)` — returns lists of object ids |
| `ax.violinplot([a, b])` | `parts = sextant.violin(ax, [a, b], medians=False)` — fill and scatter ids |
| `ax.hexbin(x, y, gridsize=n, mincnt=m)` | `sextant.hist_hex(ax, x, y, xbins=n, cmin=m)` — counts only, drawn as a triangle mesh |
| `contourf(x, y, Z)` | `contour(x, y, Z.T, filled=True)` — core grids are **(nx, ny)** in 1.4.2, unlike matplotlib |
| `ax.pie(...)` | same idea; also **turns the axis off and sets aspect 1** |
| polar `ax.plot(theta, r)` | `PolarAxes.plot(theta, r)` — data θ in **radians**, frame setters (`set_thetagrids`, `set_thetalim`) in **degrees** |

Two more:
- **Style calls reset what you leave out**: `set_axes_style`, `legend`, `set_colorbar_style`, `set_margins`
  set the whole style struct. Pass every field you want in **one** call.
- **Draw order**: higher `zorder=` draws on top (signed 32-bit int, default 0; `2.0` works, `2.5` raises).
  Ties use call order in 2D and depth in 3D. Text draws above the data.

## Finding a signature

The package ships its full typed stub. Find it and grep it instead of guessing:

```bash
python -c "import sextant, os; print(os.path.join(os.path.dirname(sextant.__file__), '_sextant.pyi'))"
grep -n "def heatmap(self" -A10 <that path>          # docstring + its keyword list
grep -n "^class HeatmapOptions" -A20 <that path>       # every keyword with its type
```

Each method's docstring ends with `Keyword options (XOptions): ...`, the complete keyword list.

## Reference files

Read only the one the task needs:

| File | When |
|---|---|
| [references/plots_2d.md](references/plots_2d.md) | line, scatter, bar/hist, fill/stack, error bars, reference lines, shapes, step lines |
| [references/fields.md](references/fields.md) | heatmap/imshow, contour/contourf, hist2d, hist_hex, quiver, colormaps, norms (log, diverging), colorbars |
| [references/plots_3d.md](references/plots_3d.md) | surface, scatter3d, line3d, bar3d, surface_tri, isosurface, isosurface_tet, volume, quiver3d, 2D planes in 3D, camera |
| [references/polar_pie.md](references/polar_pie.md) | polar axes (θ/r setup, bars, fills) and pie/donut charts |
| [references/styling.md](references/styling.md) | colours, line/marker styles, titles, ticks, scales, limits, legend, frame, text, annotations, math |
| [references/layout.md](references/layout.md) | grids, free cells, insets, shared, twin and secondary axes, aspect, margins, figure text and images |
| [references/export.md](references/export.md) | PNG/SVG options, dpi, size, bytes/arrays in memory, headless servers |

Complete scripts that run as they are (each writes a PNG) are in `examples/`: `quickstart.py`, `plots_2d.py`, `fields.py`, `plots_3d.py`, `polar_pie.py`, `layout_style.py`.
