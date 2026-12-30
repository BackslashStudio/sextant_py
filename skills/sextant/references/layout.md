# Layout: grids, spans, sharing, twins, size

## The grid

```python
fig = sextant.Figure(width=1000, height=620)          # plot area in pixels (default 800 x 600)
a = fig.add_subplot(2, 3, (1, 3))                     # span: cells 1..3 = the whole top row
b = fig.add_subplot(4)                                # grid shape known now: cell 4
c = fig.add_subplot(2, 3, 5)
d = fig.add_subplot3d(6)                              # 2D, 3D and polar share one grid
```

- Cells are numbered `1 .. rows*cols` row by row; a span `(first, last)` covers the rectangle from its top-left
  to its bottom-right cell.
- **One grid shape per figure**, fixed by the first call that gives one (`fig.axes()` counts as 1×1). Mixing
  `add_subplot(2, 2, 1)` with `add_subplot(1, 2, 2)` is a `ValueError`: use the finer grid and spans instead
  (e.g. a 2×2 grid with a top span `(1, 2)` and two bottom cells 3, 4).
- No `plt.subplots(...)` returning an array: loop and keep a list,
  `axs = [fig.add_subplot(2, 2, i + 1) for i in range(4)]`.
- Asking again for the same cell returns the axes already there. Use `ax.cell_id()` for identity within the
  figure, not the grid position. Twins share the host's id. In callbacks, `event.cell_id` is zero for no hit;
  `event.inaxes` resolves the original host and `event.pick_twin` distinguishes the layer.

- `fig.remove_axes(ax)` frees a span without changing the grid shape. Removing a host also removes its twins;
  removing one twin keeps its host. Retained axes keep their data but no longer share with the figure.
- `fig.clear()` removes all axes and the grid, so you can choose new rows and columns. It keeps the window,
  figure appearance and callbacks. Use `ax.cla()` instead to clear one axes in place.

## Spacing

<!-- sig: Figure.set_subplot_gaps -->
```
set_subplot_gaps(col_gap, row_gap)
```
<!-- /sig -->

Change both gaps after creation in nonnegative logical pixels, measured between whole cells including decorations.

```python
fig = sextant.Figure(width=1000, height=700, subplot_col_gap=20, subplot_row_gap=30)   # pixels between cells
fig.set_col_ratios([2, 1, 1]); fig.set_row_ratios([1, 2])      # uneven cells; [] = equal
fig.set_margins(left=10, right=10, top=10, bottom=10)          # figure border (resets fields left out)
fig.suptitle("Overall title")
```

Space for titles, tick labels, legends and colorbars is measured from the text: there is no tight_layout to call.
If cells look cramped, make the figure bigger or add a gap. Enable **Edit → Resize grid** to drag boundaries.

## Figure decorations

- `fig.supxtitle("Time (s)")` and `fig.supytitle("Voltage (V)")` reserve space below and left of the grid.
  An empty string releases that band. These titles and outside legends do not move free cells.
- `fig.text(.05, .95, "Run 2")` uses bottom-left figure fractions, not data units.
- `fig.figimage(pixels, 10, 8, layer="foreground")` draws scalar or RGB(A) pixels above the cells,
  offset from bottom left in logical pixels, without stretching on resize. The default layer is behind cells.
  Figure text draws above both. Save `fig.last_object()` after either call for `fig.remove(id)`.

## Shared axes

```python
b.sharex(a)            # same x limits and scale; inner tick labels hide themselves
c.sharey(b)
```

Shared axes hold one set of limits: `set_xlim` on any of them moves all. There is no unsharing.

## Secondary axes

For the same data in other units, use `ax.secondary_yaxis(sextant.AxisTransform.affine(1.8, 32))`
(Celsius to Fahrenheit on the right) or `ax.secondary_xaxis(transform)` on top. Name the returned edge
with `set_title`. It follows pan and zoom and cannot share an edge with a twin. For a different series,
use a twin instead. `sextant.AxisTransform.reciprocal(k)` omits ticks when the view includes zero.
`sextant.AxisTransform.table(x, y)` needs increasing x and strictly monotone y; no extrapolation.
`sextant.AxisTransform.sample(forward, inverse, domain)` samples vector functions once, not on redraw.

## Twin axes

```python
host = fig.add_subplot(1, 1, 1)
host.line(t, temp, color="red", name="temperature").set_ytitle("°C")
twin = host.twinx()                               # shares x, own y axis on the right; twiny() swaps
twin.bar(t, rain, color="blue", alpha=0.4, name="rain").set_ytitle("mm")
host.legend()                                     # one legend listing both axes' series
host.set_axes_style(spines={"left": {"color": "red"}})   # each y axis' frame edge in its series' colour
twin.set_axes_style(spines={"right": {"color": "blue"}})  # a twin owns its right edge (a twiny: top)
```

On a twin, `set_title`, `legend`, `set_xtitle`, `set_xticks` act on the host. The twin continues the host's
colour cycle. `set_aspect` on a twin is a `ValueError`.

## Aspect

`ax.set_aspect(1.0)` makes one y unit as long as one x unit (circles stay round); `adjustable="datalim"`
keeps the frame and widens limits instead of shrinking the frame. `0` (default) fills the cell.

## Free cells and insets

`ax = fig.add_axes((.1, .1, .8, .8))` creates a cell without taking a grid slot. `ax.set_position(rect)`
uses the same `(left, bottom, width, height)` in figure fractions and includes labels. Use `add_axes3d`
or `add_axes_polar` for other projections. `ax.set_cell_zorder(1)` lifts the entire cell above cells
at the default zero, independently of plot order.

On any projection, `detail = ax.inset_axes((.5, .5, .45, .45))` places a Cartesian cell in the upper right.
Use `inset_axes3d` or `inset_axes_polar` for other projections. The whole decorated rectangle is measured
in fractions of the parent's fitted data frame, not data coordinates. Insets may nest and stay above their
parent. `ax.cla()` keeps them; `fig.remove_axes(detail)` removes the inset and all its descendants.

For a Cartesian parent and direct Cartesian inset, `ax.indicate_inset_zoom(detail)` outlines the
inset's displayed limits. Use `ax.indicate_inset((x, y, width, height), detail)` for fixed data bounds.

<!-- sig: Axes.indicate_inset Axes.indicate_inset_zoom -->
```
indicate_inset(bounds, inset_ax, **opts)  color, linewidth, linestyle, alpha
indicate_inset_zoom(inset_ax, **opts)     (as indicate_inset)
```
<!-- /sig -->

The outline and two automatic connectors share the stroke, `visible` and one parent `last_object()` id.
They never affect autoscale or legends. Use `ax.set_inset_indicator_visible(i, False)` or `ax.remove(id)`;
removing the inset drops them too.
