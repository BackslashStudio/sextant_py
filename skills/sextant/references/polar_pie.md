# Polar axes and pie charts

## Polar

`ax = fig.add_subplot_polar(rows, cols, index)` returns a `PolarAxes` on the same grid as 2D cells. **θ in data
is radians; every frame setter takes degrees** (as matplotlib).

<!-- sig: PolarAxes.plot PolarAxes.scatter PolarAxes.scatter_z PolarAxes.bar PolarAxes.fill PolarAxes.shape_poly PolarAxes.text -->
```
plot(theta, r=None, **opts)                  color, linewidth, linestyle, alpha, loop, marker, markersize, drawstyle, errorbar
scatter(theta, r, **opts)                    color, size, sizes, marker, alpha, filled, edgecolor, edge_linewidth, errorbar
scatter_z(theta, r, z, **opts)               cmap, size, sizes, marker, alpha, filled, edgecolor, edge_linewidth, vmin, vmax, norm, colorbar, errorbar
bar(theta, height, **opts)                   color, orientation, bottom, width, alpha, edgecolor, linewidth, errorbar, widths, colors
fill(theta, r1, r2=0, **opts)                orientation, color, alpha, edgecolor, linewidth, linestyle, drawstyle, exclude, interpolate
shape_poly(theta, r, **opts)                 color, alpha, edgecolor, linewidth, linestyle, space
text(s, theta, r, *, coords='data', **opts)  fontsize, color, alpha, font_path, ha, va, rotation, dx, dy, linespacing, background, edgecolor, edge_linewidth, pad, clip_to_frame, parse_math
```
<!-- /sig -->

Polar `plot` is named `plot` (2D `Axes` uses `line`). A segment is straight in (θ, r), so it draws as an arc.

```python
th = np.linspace(0, 2 * np.pi, 361)
ax = fig.add_subplot_polar(1, 1, 1)
(ax.fill(th, 1 + 0.5 * np.cos(3 * th), color="cyan", alpha=0.3)
   .plot(th, 1 + 0.5 * np.cos(3 * th), color="blue", linewidth=2)
   .set_rlim(0, 1.6))
```

Frame setters (all chain):

| Call | Effect |
|---|---|
| `set_rlim(lo, hi)`, `set_rmin`, `set_rmax` | r range; automatic is 0 to the largest r rounded up |
| `set_rticks(positions, labels=[])`, `set_rtick_format("%.1f")` | rings |
| `set_rlabel_position(deg)` | angle the r labels sit along |
| `set_thetagrids(degrees, labels=[])` | spokes and their labels (default every 45°) |
| `set_theta_zero_location("n", offset=0)` | where θ = 0 points: `e` (default), `n`, `w`, `s`, `ne`, ... |
| `set_theta_direction(-1)` | clockwise (default 1, counter-clockwise) |
| `set_thetalim(0, 180)` / `set_thetamin` / `set_thetamax` | a sector, in degrees |

`bar` `width` is a **fraction of the θ spacing between bars** (default 0.8), not an angle: `width=0.9` makes
neighbours nearly touch whatever the number of directions. Passing radians gives thin spikes.

Compass / wind rose: `set_theta_zero_location("n").set_theta_direction(-1)`, bars at `np.deg2rad(dirs)`:

```python
ax.bar(np.deg2rad([0, 45, 90, 135, 180, 225, 270, 315]), counts, width=0.9, edgecolor="white")
```

Titles, legend, `grid`, `set_axes_style`, colour cycle work as on `Axes`. No `set_xtitle`/`set_ytitle`.

## Pie and donut

`pie` is a method of a normal 2D `Axes`. It **turns the axis off and sets aspect 1** (as matplotlib).

<!-- sig: Axes.pie -->
```
pie(values, **opts)  labels, explode, colors, autopct, pctdistance, labeldistance, startangle, counterclock, radius, cx, cy, normalize, inner, edgecolor, linewidth, alpha, fontsize, textcolor
```
<!-- /sig -->

```python
ax = fig.add_subplot(1, 1, 1)
ax.pie([35, 25, 20, 20], labels=["rent", "food", "travel", "other"], autopct="%1.0f%%",
       startangle=90, explode=[0.08, 0, 0, 0])
ax.pie(values, inner=0.5, labels=names)          # inner > 0: a donut (ring), inner radius 0.5
```

- `explode` is a fraction of the radius, one per slice. `autopct` is a printf format of the percent.
- Slices start at `startangle` degrees and go counter-clockwise (`counterclock=False` for clockwise).
- With `normalize=False` and a sum below 1, the rest of the circle stays empty.
- Labelled slices get legend entries: `ax.legend()` lists them.
- Two pies side by side: two subplots, or one axes with `cx=`/`cy=` centres (data units, `radius` 1).
