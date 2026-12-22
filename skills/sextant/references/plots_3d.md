# 3D plots

`ax = fig.add_subplot3d(rows, cols, index)` returns an `Axes3D` (a sibling of `Axes`, not a subclass) on the
same grid as 2D cells. Plot kinds also take `name`, `show_legend`, `visible` and integer `zorder`.
`volume` has no `show_legend` option. Most kinds take `hint_labels`; `volume`, `isosurface` and `isosurface_tet` do not.

<!-- sig: Axes3D.surface Axes3D.surface_tri Axes3D.isosurface Axes3D.isosurface_tet Axes3D.volume Axes3D.scatter3d Axes3D.line3d Axes3D.bar3d Axes3D.quiver3d Axes3D.plane Axes3D.text Axes3D.text2d -->
```
surface(orient, u, v, heights, **opts)        color, colormap, cmap, vmin, vmax, norm, colorbar, alpha, shading, edges, edgecolor, edge_linewidth
surface_tri(x, y, z, triangles=None, *, orient=None, colors=None, **opts)
                                              color, cmap, vmin, vmax, norm, colorbar, alpha, shading, edges, edgecolor, edge_linewidth
isosurface(x, y, z, values, levels, **opts)   color, colormap, cmap, vmin, vmax, norm, colorbar, alpha, shading
isosurface_tet(x, y, z, values, levels, tets=None, **opts)
                                              (as isosurface)
volume(x, y, z, values, **opts)               cmap, vmin, vmax, norm, opacity, opacity_depth, alpha, colorbar
scatter3d(x, y, z, *, colors=None, err=None, **opts)
                                              color, size, sizes, marker, alpha, filled, edgecolor, edge_linewidth, depthshade, cmap, vmin, vmax, norm, colorbar, errorbar
line3d(x, y, z, *, colors=None, err=None, **opts)
                                              color, linewidth, alpha, loop, depthshade, cmap, vmin, vmax, norm, colorbar, errorbar
bar3d(orient, u, v, heights, *, bottoms=None, **opts)
                                              color, alpha, width, depth, bottom, shading, edges, edgecolor, edge_linewidth
quiver3d(x, y, z, u, v, w, c=None, **opts)    color, alpha, cmap, vmin, vmax, norm, colorbar, amp, pivot, width, head_width, head_length, depthshade
plane(orient, offset=0.0, **opts) -> Plane2D  alpha
text(s, x, y, z, **opts)                      fontsize, color, alpha, font_path, ha, va, rotation, dx, dy, linespacing, background, edgecolor, edge_linewidth, pad, clip_to_frame, parse_math
text2d(s, fx, fy, **opts)                     (as text)
```
<!-- /sig -->

Higher `zorder` groups cover lower ones regardless of distance. Depth decides within a group (default 0).
Use `ax.last_object()` or `ax.last_plane()` for the id. A plane's group is independent of the order of the
plots on it. Text uses `zorder` within a separate overlay above the scene.

<!-- sig: Axes3D.set_zorder Axes3D.zorder -->
```
set_zorder(id, zorder) -> bool
zorder(id) -> int | None
```
<!-- /sig -->

## Grid data: `orient`, `u`, `v`, `heights`

`surface` and `bar3d` take a grid over two axes and rise along the third. `orient` names the grid's axes:
`"xy"` (rise along z, the usual case), `"yz"` (along x), `"zx"` (along y).

**`heights` has shape `(len(u), len(v))`** — the transpose of `np.meshgrid(u, v)`'s default. Use
`indexing="ij"` or pass `Z.T`. A wrong shape is a `ValueError`.

```python
u = np.linspace(-2, 2, 40); v = np.linspace(-1, 1, 30)
U, V = np.meshgrid(u, v, indexing="ij")                  # (40, 30)
ax.surface("xy", u, v, np.exp(-(U**2 + V**2)), colormap=True, cmap="viridis", colorbar=True, name="z", edges=True)
```

- `surface` is one flat `color` unless `colormap=True`. In 3D `vmin`/`vmax` default to the data's range.
- `bar3d` widths are fractions of the grid spacing; stack with `bottoms=<previous heights>`:

```python
ax.bar3d("xy", quarters, regions, a, color="blue", width=0.6, depth=0.6, name="A")
ax.bar3d("xy", quarters, regions, b, bottoms=a, color="orange", width=0.6, depth=0.6, name="B")
```

## Level surfaces

Pass one level or a 1-D sequence. For `isosurface`, use `values` shaped `(len(x), len(y), len(z))` from
`np.meshgrid(x, y, z, indexing="ij")`, or flatten in C order. For `isosurface_tet`, pass one value per point
and `(m, 4)` or flat integer vertex indices; omitting `tets` fills the convex hull by Delaunay. Use
`colormap=True` to colour by level. Change levels without resending the field:

<!-- sig: Axes3D.set_isosurface_levels Axes3D.set_isosurface_tet_levels -->
```
set_isosurface_levels(i, levels)
set_isosurface_tet_levels(i, levels)
```
<!-- /sig -->

## Volumes

`volume` takes the same grid as `isosurface`, without levels. Set `opacity` to `(value, alpha)` pairs in
increasing value order or an `(n, 2)` array. Use `[]` for the default ramp. `opacity_depth` gives the
thickness that has this opacity, as a fraction of the longest side. For SVG, keep the volume's group raster.

```python
ax.volume(x, y, z, values, cmap="magma", opacity=[(0, 0), (1, 0.5)])
ax.set_volume_data(0, new_values)  # same grid; pass a sextant.VolumeData to change the grid too
```

## Points, paths, meshes, arrows

```python
ax.scatter3d(x, y, z, color="orange", size=10, name="obs")
ax.scatter3d(x, y, z, colors=values, cmap="plasma", colorbar=True, name="value")   # colour by a 4th quantity
ax.line3d(x, y, z, color="gray", linewidth=2, name="path")                          # no linestyle in 3D
ax.surface_tri(x, y, z, orient="xy", colors=z, colorbar=True)    # scattered points, Delaunay in the xy plane
ax.surface_tri(x, y, z, tri)                                     # or explicit (n, 3) vertex indices
ax.quiver3d(x, y, z, u, v, w, color="red")
```

- **`z` is a coordinate in 3D**; the colour value is `colors=` (in 2D's `scatter_z`, z is the colour).
- 3D `scatter3d` alpha defaults to 1 (2D: 0.8). `depthshade` (0..1) darkens far markers.
- `surface_tri` takes exactly one of `triangles` and `orient`.

## 2D plots on a plane in the scene

```python
ax.plane("xy", 0.0).heatmap(Z, (0, 4), (0, 4), cmap="magma", vmin=Z.min(), vmax=Z.max())   # floor at z = 0
ax.plane("zx", 4.0).line(zs, xs, name="profile")           # wall at y = 4; coordinates (z, x)
```

A `Plane2D` has `line`, `scatter`, `scatter_z`, `bar`, `heatmap`, `contour`, `fill`, `stack`,
`quiver`, shapes, and `sextant.imshow(plane, Z)` draws on it. Coordinates are the plane's two axes in the order
its name gives (`"yz"`: y then z).

## Frame and camera

```python
ax.set_xtitle("x").set_ytitle("y").set_ztitle("z").set_title("...")
ax.set_xlim(0, 10).set_zlim(-1, 1)
ax.set_view(-60, 30)                       # azimuth, elevation in degrees (matplotlib's view_init(elev, azim): swapped!)
ax.set_projection("perspective").set_fov(40)
ax.set_box_aspect((2, 1, 0.5))             # box proportions; limits do not change them
ax.set_aspect("equalxy")                   # or "equal", "equalxz", "equalyz", "auto": box sides from the limits
ax.set_zscale("log").set_ztick_format("%g")  # 3D scales and tick formats as in 2D
ax.set_axis_visible(False)                 # matplotlib's set_axis_off(); one axis: set_zaxis_visible(False)
ax.set_box_visible("xy", False)            # one back pane; set_box_visible(False) hides all three
```

- Every axis is normalised onto the box: with `aspect="auto"` (the default) limits relabel and remap, they do
  not stretch the box; an `"equal*"` aspect sizes the box from the limits.
- The grid is on by default in 3D; `ax.grid(False)` turns it off.
- `set_camera(...)` and `set_axes_style(...)` replace the whole struct: fields you leave out reset.
- SVG draws each 3D group as an image by default. Text stays vector.
