# Grids, fields and colour mapping

Every kind below also takes `name` (titles its colorbar), `visible`, `zorder` and (most) `hint_labels`.
`imshow`, `hist2d` and `hist_hex` are module functions taking the axes first (`sextant.imshow(ax, Z)`); they return it.
Filled contours are `contour(..., filled=True)`.

<!-- sig: Axes.heatmap sextant.imshow Axes.imshow_rgb Axes.heatmap_rec Axes.heatmap_tri Axes.contour sextant.hist2d sextant.hist_hex Axes.scatter_z Axes.quiver -->
```
heatmap(data, xrange, yrange, **opts)        cmap, vmin, vmax, norm, colorbar, origin, contours, contour_color, contour_linewidth, contour_labels, contour_fontsize
sextant.imshow(target, data, **opts)         (as heatmap)
imshow_rgb(data, **opts)                     xrange, yrange, origin
heatmap_rec(data, x_edges, y_edges, **opts)  cmap, vmin, vmax, norm, colorbar, contours, contour_color, contour_linewidth, contour_labels, contour_fontsize
heatmap_tri(x, y, values, tri=None, **opts)  cmap, vmin, vmax, norm, colorbar
contour(x, y, z, **opts)                     levels, nlevels, filled, cmap, norm, vmin, vmax, line_color, linewidth, labels, fontsize, colorbar
sextant.hist2d(ax, x, y, **opts)             xbins, ybins, xrange, yrange, x_edges, y_edges, density, cmin, cmax, cmap, norm, vmin, vmax, colorbar
sextant.hist_hex(target, x, y, **opts)       xbins, ybins, xrange, yrange, cmin, cmap, norm, vmin, vmax, colorbar
scatter_z(x, y, z, *, err=None, **opts)      cmap, size, sizes, marker, alpha, filled, edgecolor, edge_linewidth, vmin, vmax, norm, colorbar, errorbar
quiver(x, y, u, v, c=None, **opts)           color, alpha, cmap, vmin, vmax, norm, colorbar, amp, pivot, width, head_width, head_length
```
<!-- /sig -->

## Grid shapes — the usual source of wrong pictures

- Since 1.4.2, `contour`, `heatmap`, `heatmap_rec` and `hist2d` use **(nx, ny)**, x slowest.
  For `contour(x, y, Z)`, use `np.meshgrid(x, y, indexing="ij")`: `Z[i, j]` is at `(x[i], y[j])`.
  Transpose a matplotlib grid even when it is square. `sextant.pyplot` keeps matplotlib's order.
- `heatmap(Z, (x0, x1), (y0, y1))`: the ranges are the **outer edges** of the cell block, not cell centres.
  For centres `xc` with spacing `dx`: `(xc[0] - dx/2, xc[-1] + dx/2)`.
- Y index 0 is drawn at the **bottom** (`origin="lower"`, the default for `heatmap`/`imshow`). For an image
  whose row 0 is the top, pass `origin="upper"`.
- `sextant.imshow(ax, Z)` takes `(rows, cols)` over x in `[0, cols]`, y in `[0, rows]`.
- `imshow_rgb(img)` shows an `(h, w, 3|4)` image (uint8 or floats 0..1); its default origin is `"upper"`.
- Both image calls take `hint_labels` in image order. `heatmap_data(i)` and `set_heatmap_data` use
  `(nx, ny)` or `(nx, ny, channels)` even for images. Picks and heatmap labels use `i*ny + j`.
- Uneven cell edges: `heatmap_rec(Z, x_edges, y_edges)` with `Z.shape == (len(x_edges)-1, len(y_edges)-1)`.
- Scattered values: `heatmap_tri(x, y, values)` (Delaunay, or pass `tri` as `(n, 3)` indices).

## Colour range

`heatmap`, `imshow`, `heatmap_rec`, `heatmap_tri`, `scatter_z` and `quiver` map **`vmin=0, vmax=1` by
default**, not the data range: pass `vmin=data.min(), vmax=data.max()` (or a meaningful fixed range).
`contour`, `hist2d` and `hist_hex` default to the data range.

```python
ax.heatmap(Z, (-3, 3), (-2, 2), cmap="inferno", vmin=Z.min(), vmax=Z.max(), colorbar=True, name="T (K)")
ax.scatter_z(x, y, t, vmin=0, vmax=40, cmap="turbo", colorbar=True, name="°C")
```

A colorbar is drawn only with `colorbar=True`; `name=` is its title. Place or style all of an axes'
colorbars with `ax.set_colorbar_style(anchor="bottom", ...)` (it resets fields you leave out).

## Norms

```python
norm="log"                                   # or sextant.ColorNorm.log(); values must be > 0
norm=sextant.ColorNorm.two_slope(0.0)        # diverging around 0 (use a diverging cmap: "RdBu_r", "coolwarm")
norm=sextant.ColorNorm.boundaries([0, 1, 5, 10, 50])   # discrete steps
```

## Colormaps

`viridis` (default), `plasma`, `inferno`, `magma`, `cividis`, `turbo`, `coolwarm`, `gray`, `Blues`, `Greens`,
`Reds`, `Oranges`, `Purples`, `Greys`, `YlOrRd`, `YlGnBu`, `hot`, `jet`, `RdBu`, `Spectral`, `BrBG`, `PiYG`,
cyclic `twilight`, `twilight_shifted`, `hsv`, `phase` (values wrap). Any name + `"_r"` reverses it.
Others (e.g. `"RdYlBu"`, `"seismic"`) do not exist: register one from colours,
`sextant.register_colormap("mine", ["blue", "white", "red"])`, then `cmap="mine"`.

## Contours

```python
ax.contour(x, y, Z, nlevels=8, cmap="viridis", labels=True)          # coloured lines, values on them
ax.contour(x, y, Z, levels=[0.5], line_color="black", linewidth=2)   # one iso-line, one colour
ax.contour(x, y, Z, filled=True, levels=np.linspace(-1, 1, 11), cmap="RdBu_r", colorbar=True)   # filled bands
ax.heatmap(Z, (-3, 3), (-2, 2), vmin=-1, vmax=1, contours=[-0.5, 0, 0.5], contour_color="white")
```

`levels` are values in Z's units; without them `nlevels` (7) nice values span Z's range.

## 2D histogram

```python
sextant.hist2d(ax, x, y, xbins=50, ybins=50, norm="log", cmap="magma", colorbar=True, name="count")
```

`cmin` hides cells below a count (matplotlib's `cmin`); `density=True` normalises.

For hexagonal bins on an axes or plane, use `sextant.hist_hex(ax, x, y, xbins=50, cmin=1)`.
Omit `cmin` to include empty bins. Read one count per retained hexagon with
`ax.heatmap_tri_data(-1).values[::6]`; if no bins survive, no mesh is added.

## Vector fields

```python
X, Y = np.meshgrid(xs, ys)
ax.quiver(X.ravel(), Y.ravel(), U.ravel(), V.ravel(), np.hypot(U, V).ravel(),
          cmap="viridis", vmin=0, vmax=speed_max, colorbar=True, amp=0.2, pivot="middle").set_aspect(1.0)
ax.quiver(xs, ys, U, V)                       # grid form: U has len(xs) * len(ys) values, row-major by y
```

`amp` scales vectors into data units (default: automatic); `pivot` is `"tail"`, `"middle"` or `"tip"`.
The fifth argument `c` colour-maps the arrows; without it they take one `color`.
