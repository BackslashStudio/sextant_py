# 2D plot kinds

Signatures list each kind's own keywords. Most kinds also take `name` (legend label, colorbar title),
`show_legend`, `visible`, `zorder` and `hint_labels`; they are left out below. Calls return the axes except
`sextant.box_whisker` and `sextant.violin`, which return object ids grouped by role.

<!-- sig: Axes.line Axes.scatter Axes.bar sextant.hist sextant.ecdf sextant.box_whisker sextant.violin Axes.bar_stack Axes.fill Axes.stack Axes.axline Axes.axspan Axes.shape_poly Axes.shape_circle Axes.shape_wedge -->
```
line(x, y=None, *, err=None, **opts)          color, linewidth, linestyle, alpha, loop, marker, markersize, drawstyle, errorbar
scatter(x, y, *, err=None, **opts)            color, size, sizes, marker, alpha, filled, edgecolor, edge_linewidth, errorbar
bar(x, height, *, err=None, **opts)           color, orientation, bottom, width, alpha, edgecolor, linewidth, errorbar, widths, colors
sextant.hist(ax, data, bins=10, *, density=False, cumulative=False, range=None, edges=None, weights=None, **opts)
                                              (as bar)
sextant.ecdf(target, data, *, weights=None, complementary=False, **opts)
                                              (as line)
sextant.box_whisker(target, data, **opts) -> BoxWhiskerParts
                                              positions, widths, orientation, whis, whis_percentiles, capsize, outliers, outlier_marker, outlier_size, outlier_color, means, mean_marker, mean_size, mean_color, colors, median_color, median_linewidth, linewidth, box_alpha
sextant.violin(target, data, **opts) -> ViolinParts
                                              positions, widths, orientation, points, bandwidth, medians, median_marker, median_size, median_color, lines, linewidth, line_color, capsize, body_alpha, edgecolor, edge_linewidth, colors
bar_stack(x, heights, **opts)                 orientation, bottom, colors, names, width, alpha, edgecolor, linewidth
fill(x, y1, y2=0, **opts)                     orientation, color, alpha, edgecolor, linewidth, linestyle, drawstyle, exclude, interpolate
stack(x, ys, **opts)                          orientation, baseline, colors, names, alpha, edgecolor, linewidth, linestyle, drawstyle
axline(value, **opts)                         orientation, color, linewidth, linestyle, alpha, from_, to
axline(x, y, *, slope, coords='data', xcoords=None, ycoords=None, **opts)
                                              (as above)
axline(x1, y1, x2, y2, *, coords='data', xcoords=None, ycoords=None, **opts)
                                              (as above)
axspan(lo, hi, **opts)                        orientation, color, alpha, edgecolor, linewidth, from_, to
shape_poly(x, y, **opts)                      color, alpha, edgecolor, linewidth, linestyle, space
shape_circle(cx, cy, r, *, coords='data', xcoords=None, ycoords=None, rcoords=None, **opts)
                                              color, alpha, edgecolor, linewidth, linestyle
shape_wedge(cx, cy, r, theta1, theta2, *, coords='data', xcoords=None, ycoords=None, rcoords=None, **opts)
                                              color, alpha, edgecolor, linewidth, linestyle, inner
```
<!-- /sig -->

`scatter_z` (colour-mapped markers) is in [fields.md](fields.md).

## Lines

```python
ax.line(x, y, color="blue", linewidth=2, linestyle="--", name="fit")
ax.line(y)                                   # x = 0, 1, 2, ...
ax.line(x, y, drawstyle="steps-post")        # matplotlib's step(where="post"); also "steps-pre", "steps-mid"
```

- A NaN in the data breaks the line there.
- No markers on a line. For "line with markers", plot `line(x, y)` then `scatter(x, y, color=<same>)`, and
  give the legend name to one of them only.
- `linestyle`: `"-"`, `"--"`, `":"`, `"-."` or `"solid"`, `"dashed"`, `"dotted"`, `"dashdot"`, `"none"`.
- `loop=True` closes the line back to its first point.

## Markers

```python
ax.scatter(x, y, color="orange", size=8, marker="s", name="samples")
ax.scatter(x, y, sizes=10 + 40 * w, alpha=0.6)        # a bubble chart: one diameter per point
ax.scatter(x, y, filled=False, edge_linewidth=1.5)     # hollow: outline only (needs edge_linewidth > 0)
```

- `size` is the marker's **diameter in pixels** (default 20), not matplotlib's area in pt².
- `alpha` defaults to 0.8 in 2D. Pass `alpha=1` for opaque markers.
- `marker`: `"o"` circle, `"s"` square, `"^"` `"v"` `"<"` `">"` triangles, `"D"` diamond, `"*"` star, `"x"`,
  `"+"`, `"X"`, `"P"`, `"p"` pentagon, `"h"` hexagon, `"|"`, `"_"`, or the full names (`"circle"`, `"triangle_down"`, ...).

## Bars and histograms

```python
cats = np.arange(4)
ax.bar(cats - 0.2, a, width=0.4, name="2025").bar(cats + 0.2, b, width=0.4, name="2026")   # grouped
ax.set_xticks(cats, ["north", "east", "south", "west"])                                   # category labels
ax.bar_stack(cats, [a, b, c], names=["a", "b", "c"])                                      # stacked
ax.bar(cats, values, orientation="horizontal")                                             # barh
sextant.hist(ax, samples, bins=30, density=True, color="purple", edgecolor="white")
sextant.ecdf(ax, samples, weights=w, complementary=True)
```

- Bars sit at numeric positions. For categories, plot at `0..n-1` and label with `set_xticks(pos, labels)`.
- `width` is a fraction of the spacing between the bars' own positions (default 0.8), not data units.
- `sextant.hist(ax, data)` draws touching bars (`width=1.0`). Use `bins` and `range=(lo, hi)` for even bins,
  or `edges=[0, 1, 3, 6]` instead. On polar axes angles wrap into one turn from the first edge.
- `sextant.ecdf(ax, data)` draws a stepped cumulative distribution. Both functions take `weights` per sample,
  work on `Axes` and `Plane2D` and return the target.
- `parts = sextant.box_whisker(ax, [a, b], means=True)` accepts unequal samples or one sample on `Axes` or
  `Plane2D`. `parts.boxes`, `parts.outliers` and `parts.means` list object ids for `ax.remove(id)`. With
  `colors` there is a box per group, otherwise one object holds all boxes. `whis_percentiles=(5, 95)`
  replaces the default 1.5 IQR rule. Non-finite samples are skipped; no finite data gives no ids.
- `parts = sextant.violin(ax, [a, b], medians=False)` draws Gaussian densities with Scott's rule or
  `bandwidth=` times the sample standard deviation. `parts.bodies` lists one fill id per sample (hidden for
  empty or constant data). `parts.lines` lists the median/range scatter ids: one together, or one per group
  with `colors`, none with both `lines=False` and `medians=False`.
- `bar_stack` stacks each layer on the ones below (negative heights stack down); `bottom=` lifts the whole stack.

## Error bars

Data is a `sextant.ErrorBar` passed as `err=`; style is a dict passed as `errorbar=`.

```python
from sextant import ErrorBar
ax.line(x, y, err=ErrorBar(y_cap_lo=sigma), name="mean ± σ")             # symmetric whisker
ax.scatter(x, y, err=ErrorBar(y_cap_lo=lo, y_cap_hi=hi, y_box_lo=sd))    # whisker + box
ax.bar(cats, h, err=ErrorBar(y_cap_lo=e), errorbar={"color": "black", "capsize": 6})
ax.scatter(x, y, err=ErrorBar(x_cap_lo=sx, y_cap_lo=sy))                  # both directions
```

- Every value is an **offset from the point** (a size), one per point. Giving only `_lo` makes it symmetric.
- `errorbar` keys: `color`, `linewidth`, `capsize`, `capstyle` (`"arrow"` for one-sided limits), `boxwidth`,
  `box_alpha`, `whisker_from_box`, `box_line`, `box_line_color`.
- `whisker_from_box=True` starts whiskers at the box edges instead of drawing through the box. `box_line` draws
  a line across the box at the point (width in pixels, 0 = off). `box_line_color=None` uses the error bar's color.

## Areas

```python
ax.fill(x, lower, upper, color="gray", alpha=0.25, name="95% band")      # fill_between
ax.fill(x, y)                                                            # down to 0
ax.fill(x, y1, y2, exclude=y1 < y2, interpolate=True)                    # matplotlib's where=~mask
ax.stack(x, [a, b, c], names=["a", "b", "c"], baseline="zero")           # stackplot
```

Plot an area **before** the lines that sit on it: later calls draw on top.

## Reference lines, spans, shapes

```python
ax.axline(0, color="black", linewidth=0.8)                     # horizontal at y = 0
ax.axline(5, orientation="vertical", linestyle="--")           # vertical at x = 5
ax.axline(0, 0, slope=1, color="gray")                         # y = x
ax.axspan(2, 4, orientation="vertical", color="red", alpha=0.15, name="outage")
ax.shape_circle(0.5, 0.5, 0.1, coords="fraction", color=(0, 0, 0, 0), edgecolor="red", linewidth=2)
ax.shape_poly([0, 1, 1], [0, 0, 1], color="green", alpha=0.3)
```

`coords="fraction"` places a shape in frame fractions (0..1) instead of data units.

There is no `"none"` colour: a transparent fill is `(0, 0, 0, 0)`.
