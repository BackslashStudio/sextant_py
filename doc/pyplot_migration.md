# Moving from `sextant.pyplot` to `sextant`

`sextant.pyplot` is deprecated in 1.5.0 and will be removed in 2.0.0. Keep the figure and axes in variables
instead of relying on a current figure. Draw on the axes. Save or show the figure.

Before:

```python
import sextant.pyplot as plt

plt.figure(figsize=(6, 4))
plt.plot([0, 1, 2], [1, 4, 2], "r--", label="run")
plt.xlabel("time")
plt.legend()
plt.savefig("run.png")
plt.close()
```

After:

```python
import sextant as sx

fig = sx.Figure(width=600, height=400)
ax = fig.axes()
ax.line([0, 1, 2], [1, 4, 2], color="#ff0000", linestyle="--", name="run")
ax.set_xtitle("time")
ax.legend()
fig.savefig("run.png")
```

Most drawing calls return the axes, not an artist. Derived functions such as `sx.hist` take the axes first.
Pass arrays directly instead of using `data=`. For example, replace a column name with `data["time"]`.
See the [option reference](reference.md) for keyword names. In 1.5.0 use the module functions below, not the former `ax.hist`, `ax.hist2d`, `ax.imshow` or `ax.contourf` shortcuts.

## Figures and axes

| pyplot | Core | What changes |
|---|---|---|
| `plt.figure()` | `fig = sx.Figure()` | No number or registry. Use `title=` for the window title. |
| `plt.axes()` | `ax = fig.axes()` | For a single 2D plot. |
| `fig.add_axes(rect)` | `fig.add_axes(rect)` | Bottom-left figure fractions including decorations. Use `add_axes3d` or `add_axes_polar` for other projections. |
| `plt.indicate_inset(bounds, inset_ax=detail)` | `ax.indicate_inset(bounds, detail)` | Fixed `(left, bottom, width, height)` in parent data units. Requires a direct Cartesian inset of a Cartesian parent. |
| `plt.indicate_inset_zoom(detail)` | `ax.indicate_inset_zoom(detail)` | Follows displayed limits. Both forms return one artist for the outline and two automatic connectors, excluded from autoscale and legends. Use `set_color`, `set_linewidth` (points), `set_linestyle`, `set_alpha`, `set_visible` or `remove`. The `plt` forms use the current axes; select the parent after creating the inset. |
| `plt.inset_axes(bounds)` | `ax.inset_axes(bounds)` | Use `inset_axes3d` or `inset_axes_polar` for other projections. Bounds include decorations and are relative to the parent frame. |
| `plt.subplot(rows, cols, i)` | `fig.add_subplot(rows, cols, i)` | Index from 1. Use three arguments instead of a three-digit code. |
| `plt.subplots(rows, cols)` | `fig.add_subplot(rows, cols, i)` for each cell | Keep the axes in your own list. Use `ax.sharex(other)` or `ax.sharey(other)` to share limits. |
| `plt.gcf()` | No counterpart | Keep `fig`. |
| `plt.gca()` | No counterpart | Keep `ax`. `fig.axes()` does not track the last subplot. |
| `plt.sca(ax)` | No counterpart | Call the desired axes directly. |
| `plt.axes_for(core_axes)` | No counterpart | Use the core axes as is, including `event.inaxes`. |
| `plt.get_fignums()` | No counterpart | Keep your own figure numbers. |
| `plt.get_figlabels()` | No counterpart | Keep labels as dictionary keys. |
| `plt.fignum_exists(num)` | No counterpart | Check your dictionary. `fig.is_open()` checks for a window. |
| `plt.figaspect(arg)` | No direct counterpart | Set `width` and `height` in logical pixels. |
| `plt.cla()` | `ax.cla()` | Clears data and resets decorations and limits. |
| `plt.delaxes(ax)` | `fig.remove_axes(ax)` | Pass the axes explicitly. The grid shape stays fixed. |
| `plt.clf()` | `fig.clear()` | Remove all axes and reset the grid without closing the figure. |
| `plt.close()` | `fig.close()` | Closes one window. Loop over your figures for `"all"`. |
| `plt.tight_layout()` | No call needed | Layout is automatic. |
| `plt.subplots_adjust()` | `fig.set_subplot_gaps(col_gap, row_gap)` | Use logical pixels instead of relative spacing. For the outside border use `fig.set_margins()`. |
| `plt.subplot2grid()` | `fig.add_subplot(rows, cols, (first, last))` | Convert the rectangle's corners to one-based row-major indices. |
| `plt.subplot_mosaic()` | `fig.add_subplot(rows, cols, (first, last))` per label | Refine nested layouts to a single grid, skip empty cells and keep a dictionary of axes. |

## Plotting (2D)

The recipes use `import numpy as np`.

| pyplot | Core or derived call | What changes |
|---|---|---|
| `plt.plot(x, y)` | `ax.line(x, y)` | One series per call. Pass `marker=`, `color=` and `linestyle=` separately. |
| `plt.line(y)` | `ax.line(y)` | Same implicit x indices as `plot(y)`. |
| `plt.step(x, y)` | `ax.line(x, y, drawstyle="steps_pre")` | Also `steps_mid` and `steps_post`. |
| `plt.scatter(x, y)` | `ax.scatter(x, y)` or `ax.scatter_z(x, y, c)` | Use the latter for scalar colours. `size` and `sizes` are diameters, not areas. |
| `plt.errorbar(x, y, yerr=e)` | `ax.line(x, y, err=sx.ErrorBar(y_cap_lo=e))` | Give one magnitude per point. Add `y_cap_hi` for asymmetric errors. Use zeros to skip bars. |
| `plt.hlines(y, xmin, xmax)` | `ax.line([xmin, xmax], [y, y])` | One segment here. Separate several with NaNs. |
| `plt.vlines(x, ymin, ymax)` | `ax.line([x, x], [ymin, ymax])` | Both ends are data coordinates. |
| `plt.stem(x, y)` | No single call | Combine vertical segments, `ax.scatter(x, y)` and a baseline. |
| `plt.stairs(values, edges)` | No single call | For `baseline=None`, call `ax.line(edges, np.r_[values, values[-1]], drawstyle="steps_post")`. For the default outline use `ax.line(np.repeat(edges, 2), np.r_[0, np.repeat(values, 2), 0])`. |
| `plt.eventplot(positions)` | No direct counterpart | Build a short segment per event and draw with `ax.line`. |
| `plt.triplot(x, y, triangles)` | No direct counterpart | Draw the unique triangle edges with `ax.line` and vertices with `ax.scatter`. |
| `plt.axline(p, q)` | `ax.axline(*p, *q)` | Or `ax.axline(*p, slope=m)` for one point and a slope. |
| `plt.axhline(y)` | `ax.axline(y, orientation="horizontal")` | Use `from_` and `to` for frame fractions. |
| `plt.axvline(x)` | `ax.axline(x, orientation="vertical")` | Same fractions along y. |
| `plt.axhspan(lo, hi)` | `ax.axspan(lo, hi, orientation="horizontal")` | Bounds are y values. |
| `plt.axvspan(lo, hi)` | `ax.axspan(lo, hi, orientation="vertical")` | Bounds are x values. |
| `plt.bar(x, height)` | `ax.bar(x, height)` | Give centres. Use `widths`, `bottom` and `colors` for individual bars. |
| `plt.barh(y, width)` | `ax.bar(y, width, orientation="horizontal")` | `bottom` is the left end. `width` is a fraction of the spacing. Use `widths` for thicknesses in data units. |
| `plt.broken_barh(ranges, (y, h))` | `ax.bar(centres, heights, bottom=y, widths=lengths)` | For each range use its midpoint, height `h` and absolute length. |
| `plt.grouped_bar(heights)` | No single call | Offset the centres and call `ax.bar` once per dataset. |
| `plt.bar_label(bars)` | No direct counterpart | Use `ax.bar_data(i)` and place each label with `ax.text`. |
| `plt.hist(x, bins=n)` | `sx.hist(ax, x, bins=n)` | Use `edges=` for explicit edges. Read `ax.bar_data(-1)` only if `ax.bar_count()` increased. With no valid samples the core adds nothing, not zero-height bars. Group or stack layers yourself. |
| `plt.ecdf(x)` | `sx.ecdf(ax, x)` | `weights` and `complementary` carry over. Read `ax.line_data(-1)` for steps. |
| `plt.boxplot(samples)` | `sx.box_whisker(ax, samples)` | For a 2D NumPy array pass `list(samples.T)`, one sample per column. The result holds object IDs, not artists. |
| `plt.violinplot(samples)` | `sx.violin(ax, samples, medians=False)` | For a 2D NumPy array pass `list(samples.T)`. Use `bandwidth=` for a numeric factor. The result holds body and line IDs. |
| `plt.fill(x, y)` | `ax.shape_poly(x, y)` | One closed polygon per call. |
| `plt.fill_between(x, a, b)` | `ax.fill(x, a, b)` | Invert the `where` mask for `exclude`. |
| `plt.fill_betweenx(y, a, b)` | `ax.fill(y, a, b, orientation="vertical")` | The two curves are x values. |
| `plt.stackplot(x, a, b)` | `ax.stack(x, [a, b])` | One row per layer. Use `names=` for labels. |
| `plt.arrow(x, y, dx, dy)` | No exact counterpart | Use `ax.shape_poly` for a data-sized head or `ax.quiver` for a vector. |
| `plt.quiver(x, y, u, v)` | `ax.quiver(x, y, u, v)` | Flatten the arrays. `amp` multiplies the vectors in data units. |
| `plt.pie(values)` | `ax.pie(values)` | Use `cx` and `cy` for the centre. `explode` is a fraction of the radius. |
| `plt.pie_label(pie, labels)` | No separate call | Pass `labels=` and `labeldistance=` to `ax.pie` or add texts yourself. |

### Images and fields

Image input keeps row, column order. Other core grids put x first. Below, `C` and `Z` are NumPy arrays in
pyplot order. Set `vmin` and `vmax` explicitly when the core's default 0 to 1 range does not fit.

| pyplot | Core or derived call | What changes |
|---|---|---|
| `plt.imshow(A)` | `sx.imshow(ax, A, origin="upper")` or `ax.imshow_rgb(A)` | Use the second for RGB(A). Both put row zero at the top, but the default extent starts at 0, not −0.5. |
| `plt.matshow(A)` | `sx.imshow(ax, A, origin="upper")` | Choose the figure size, aspect and integer ticks yourself. |
| `plt.spy(A)` | No direct counterpart | For dense data use `mask = np.ma.filled(np.isfinite(A) & (A != 0), False)` and `sx.imshow(ax, mask, origin="upper")`, or scatter column and row indices. |
| `plt.pcolor(xe, ye, C)` | `ax.heatmap_rec(C.T, xe, ye)` | Give 1D cell edges, not centres. |
| `plt.pcolormesh(xe, ye, C)` | `ax.heatmap_rec(C.T, xe, ye)` | For uniform cells use `ax.heatmap(C.T, xrange, yrange)`. |
| `plt.tripcolor(x, y, tri, c)` | `ax.heatmap_tri(x, y, c, tri)` | One value per vertex. Omit triangles for Delaunay. |
| `plt.hist2d(x, y)` | `sx.hist2d(ax, x, y)` | Set `xbins` and `ybins`. For weights, bin first and draw with `ax.heatmap_rec`. |
| `plt.hexbin(x, y)` | `sx.hist_hex(ax, x, y)` | Use `xbins`, `ybins` and `cmin` instead of `gridsize` and `mincnt`. |
| `plt.contour(x, y, Z)` | `ax.contour(x, y, Z.T)` | Give 1D coordinates. Use `levels` for values or `nlevels` for a count. |
| `plt.contourf(x, y, Z)` | `ax.contour(x, y, Z.T, filled=True)` | Same grid as line contours. |
| `plt.clabel(cs)` | `ax.contour(x, y, Z.T, labels=True)` | Request labels when plotting. |

To keep integer pixel centres **and** downward y coordinates, use `rows, cols = A.shape[:2]`,
`xr = (-0.5, cols - 0.5)` and `yr = (-0.5, rows - 0.5)`. Draw `ax.heatmap(A.T, xr, yr, origin="lower")`
for scalar data or `ax.imshow_rgb(A, xrange=xr, yrange=yr, origin="lower")` for RGB(A), then call
`ax.set_ylim(*yr[::-1])`. The axis reversal puts row zero at the top.

## Plotting (3D)

Replace `fig.add_subplot(projection="3d")` with `fig.add_subplot3d(1, 1, 1)`. See [3D plots](3d.md).

| On a pyplot 3D axes | Core | What changes |
|---|---|---|
| `ax.plot(x, y, z)` or `ax.line(x, y, z)` | `ax.line3d(x, y, z)` | Supply all three arrays. |
| `ax.scatter(x, y, z)` | `ax.scatter3d(x, y, z)` | Pass scalar colours as `colors=`. |
| `ax.plot_surface(X, Y, Z)` | `ax.surface("xy", x, y, Z.T)` | For an xy meshgrid, use the two 1D axes. Triangulate other meshes. |
| `ax.plot_wireframe(X, Y, Z)` | `ax.surface("xy", x, y, Z.T, color=(0, 0, 0, 0), edges=True)` | Use transparent faces. `alpha=0` would hide the wires too. |
| `ax.plot_trisurf(x, y, z)` | `ax.surface_tri(x, y, z, orient="xy")` | For explicit triangles, pass `triangles=` instead of `orient=`. |
| `ax.bar3d(x, y, z, dx, dy, dz)` | `ax.bar3d("xy", u, v, heights, bottoms=bases)` | Supply centres and grids in u, v order. |
| `ax.quiver(x, y, z, u, v, w)` | `ax.quiver3d(x, y, z, u, v, w)` | Flatten the arrays. |
| `ax.view_init(elev, azim)` | `ax.set_view(azim, elev)` | Reverse the arguments. |

## Polar axes

Use `p = fig.add_subplot_polar(1, 1, 1)`. Data angles are radians. Grid angles, theta limits and the core's
theta offset are degrees.

| pyplot | Core | What changes |
|---|---|---|
| `plt.polar(theta, r)` | `p.plot(theta, r)` | Create the polar axes first. |
| `plt.thetagrids(angles, labels)` | `p.set_thetagrids(angles, labels)` | Omit labels for degree labels. |
| `plt.rgrids(radii, labels)` | `p.set_rticks(radii, labels)` | Set the angle with `p.set_rlabel_position(angle)`. |

## Decoration

| pyplot | Core | What changes |
|---|---|---|
| `plt.title(s)` | `ax.set_title(s)` | Font size is in pixels. |
| `plt.xlabel(s)` | `ax.set_xtitle(s)` | Likewise for `ax.set_xlabel`. |
| `plt.ylabel(s)` | `ax.set_ytitle(s)` | Likewise for `ax.set_ylabel`. |
| `plt.figimage(X, xo, yo)` | `fig.figimage(X, xo, yo)` | Unscaled image, signed lower-left pixel offset. `layer="foreground"` draws above cells. |
| `plt.figtext(x, y, s)` | `fig.text(x, y, s)` | Bottom-left figure fractions. Use `fig.last_object()` for the ID and `fig.text_index(id)` for indexed edits. |
| `fig.supxlabel(s)` / `fig.supylabel(s)` | `fig.supxtitle(s)` / `fig.supytitle(s)` | Pass an empty string to remove the band. |
| `plt.suptitle(s)` | `fig.suptitle(s)` | Belongs to the figure. |
| `plt.xlim(lo, hi)` | `ax.set_xlim(lo, hi)` | Read with `ax.xlim()`. |
| `plt.ylim(lo, hi)` | `ax.set_ylim(lo, hi)` | Read with `ax.ylim()`. |
| `plt.autoscale()` | `ax.set_xlim_auto()` and `ax.set_ylim_auto()` | Reset each axis separately. Unlike pyplot, this loses inversion. To restore downward y, call `ax.set_ylim(*ax.ylim()[::-1])` after resetting. This freezes the limits. |
| `plt.margins(x=a, y=b)` | `ax.set_xmargin(a)` and `ax.set_ymargin(b)` | Data margins, not figure margins. |
| `plt.xticks(ticks, labels)` | `ax.set_xticks(ticks, labels)` | An empty tick list restores automatic ticks. |
| `plt.yticks(ticks, labels)` | `ax.set_yticks(ticks, labels)` | To hide ticks use `show_yticks=False` in the axes style. |
| `plt.locator_params(nbins=n)` | `ax.set_xtick_count(n)` and `ax.set_ytick_count(n)` | Use 7 for the default. |
| `plt.tick_params(labelrotation=a)` | `ax.set_axes_style(xtick_rotation=a, ytick_rotation=a)` | Give all style changes together. Omitted fields reset. |
| `plt.minorticks_on()` | `ax.set_axes_style(minor_xticks=True, minor_yticks=True)` | Include `minor_zticks` in 3D. |
| `plt.minorticks_off()` | `ax.set_axes_style(minor_xticks=False, minor_yticks=False)` | Separate switches per axis. |
| `plt.grid()` | `ax.grid(True)` | Set explicitly rather than toggle. |
| `plt.legend()` | `ax.legend()` | Use `name=` when drawing and `anchor=` instead of `loc=`. For explicit handles pass `entries` with live object IDs and optional component and label. |
| `plt.figlegend()` | `fig.legend()` | Same options, independent of cell legends. Collects across cells by default. |
| `plt.colorbar()` | `colorbar=True` on the drawing call | No current image. Use `ax.set_colorbar_style` for styling. |

## Scales, twins and aspect

| pyplot | Core | What changes |
|---|---|---|
| `plt.xscale(scale)` | `ax.set_xscale(scale)` | `linear`, `log` or `symlog`. |
| `plt.yscale(scale)` | `ax.set_yscale(scale)` | Use `base=` for a different log base. |
| `plt.semilogx(x, y)` | `ax.set_xscale("log").line(x, y)` | Pass scale options to the first call. |
| `plt.semilogy(x, y)` | `ax.set_yscale("log").line(x, y)` | Pass line options to the second call. |
| `plt.loglog(x, y)` | `ax.set_xscale("log").set_yscale("log").line(x, y)` | Both scales persist. |
| `ax.secondary_xaxis("top", functions=(f, g))` | `ax.secondary_xaxis(sx.AxisTransform.sample(f, g, domain))` | Supply the primary domain and scale explicitly for sampling. Prefer `AxisTransform.affine(a, b)` or `reciprocal(k)` for exact conversions. Use `secondary_yaxis` on the right. See [secondary axes](api.md#secondary-axes). |
| `plt.twinx()` | `right = ax.twinx()` | Draw on `right` for a second y axis. |
| `plt.twiny()` | `top = ax.twiny()` | Draw on `top` for a second x axis. |
| `plt.axis(mode)` | `ax.set_axis_visible(False)` for off, `ax.set_aspect(1, "datalim")` for equal | Use `set_aspect(1)` for scaled, `set_aspect(0)` for auto, and the limit setters for bounds. |

## Text and annotations

| pyplot | Core | What changes |
|---|---|---|
| `plt.text(x, y, s)` | `ax.text(s, x, y)` | String first. Use `coords="axes fraction"` for relative positions. |
| `plt.annotate(s, (x, y), (tx, ty))` | `ax.annotate(x, y, s, tx, ty)` | Target first. Use `arrow=` for arrow options or `ax.text` for plain text. |

## Colours, sizes and draw order

Use hex colours or RGB(A) fractions instead of cycle codes. Multiply point sizes by 100/72 for logical pixels.
For scatter areas, take the square root first. Use integer `zorder` values. In 3D use the same value for all
objects to sort by depth alone.

## Changing what is drawn

| pyplot | Core | What changes |
|---|---|---|
| `plt.setp(line, color=c)` | `ax.set_line_options(i, color=c)` | Index by kind, starting at 0. Use `ax.set_line_data(i, x, y)` for data. |
| `plt.getp(line, "color")` | `ax.line_options(i)["color"]` | Read coordinates with `ax.line_data(i)`. |
| `plt.findobj()` | No general search | Keep `oid = ax.last_object()` after drawing. `ax.find_object(oid)` gives the kind and index. |

Use `ax.remove(oid)` to remove an object. Indices can change after removal. Use `ax.set_line_visible(i, False)`
to hide a line without removing it.

## Settings and colormaps

| pyplot | Core | What changes |
|---|---|---|
| `plt.rc(group, **kw)` | No global counterpart | Pass options to figures, axes or plots. |
| `plt.rc_context(settings)` | No counterpart | Keep local dictionaries of keyword arguments. |
| `plt.rcdefaults()` | No counterpart | Omit your overrides for new figures. |
| `plt.colormaps` or `plt.cm` | `sx.colormaps()` | Returns names. Use `sx.register_colormap(name, colors)` to add one. |
| `plt.get_cmap(name)` | Use `name` directly | Pass a string to `cmap=`. |
| `plt.gci()` | No counterpart | Keep the axes, kind and index of the image. |
| `plt.sci(im)` | No counterpart | Address that object directly. |
| `plt.clim(lo, hi)` | `ax.set_heatmap_options(i, vmin=lo, vmax=hi)` | For a scalar heatmap. Other kinds have their own setters. |
| `plt.set_cmap(name)` | `ax.set_heatmap_options(i, cmap=name)` | Only this image changes. Pass `cmap=` on future calls. |

The shortcuts below become keywords on a plot, not changes to a global default. Register missing maps first.

| pyplot | Plot option | Availability |
|---|---|---|
| `plt.autumn()` | `cmap="autumn"` | Register first. |
| `plt.bone()` | `cmap="bone"` | Register first. |
| `plt.cool()` | `cmap="cool"` | Register first. |
| `plt.copper()` | `cmap="copper"` | Register first. |
| `plt.flag()` | `cmap="flag"` | Register first. |
| `plt.gray()` | `cmap="gray"` | Built in. |
| `plt.hot()` | `cmap="hot"` | Built in. |
| `plt.hsv()` | `cmap="hsv"` | Built in. |
| `plt.jet()` | `cmap="jet"` | Built in. |
| `plt.pink()` | `cmap="pink"` | Register first. |
| `plt.prism()` | `cmap="prism"` | Register first. |
| `plt.spring()` | `cmap="spring"` | Register first. |
| `plt.summer()` | `cmap="summer"` | Register first. |
| `plt.winter()` | `cmap="winter"` | Register first. |
| `plt.magma()` | `cmap="magma"` | Built in. |
| `plt.inferno()` | `cmap="inferno"` | Built in. |
| `plt.plasma()` | `cmap="plasma"` | Built in. |
| `plt.viridis()` | `cmap="viridis"` | Built in. |
| `plt.nipy_spectral()` | `cmap="nipy_spectral"` | Register first. |

## Showing, animation and interactive mode

| pyplot | Core | What changes |
|---|---|---|
| `plt.show()` | `fig.show()` | For several windows, call `fig.show(block=False)` on each, then `sx.run()`. In a notebook, display `fig` for inline output. |
| `plt.draw()` | `fig.refresh()` | Updates one open window. |
| `plt.pause(t)` | No timed counterpart | Refresh open figures and call `sx.poll_events()` in a timed loop. |
| `plt.pause_loop(t)` | `sx.poll_events()` in a loop | Each call pumps events once. |
| `plt.ion()` | No global switch | Use `fig.show(block=False)` and refresh after edits. |
| `plt.ioff()` | No global switch | Use `fig.show(block=True)` to wait. |
| `plt.isinteractive()` | No counterpart | Choose `block` explicitly or leave it to the session default. |
| `plt.interactive_session()` | No counterpart | `fig.show()` detects interactive sessions. |

## Events and saving

| pyplot | Core | What changes |
|---|---|---|
| `plt.connect(kind, fn)` | `cid = fig.connect(kind, fn)` | The callback gets a core event. Pixel y starts at the top. Buttons are 0 left, 1 right, 2 middle. |
| `plt.disconnect(cid)` | `fig.disconnect(cid)` | Use the figure that owns the callback. |
| `plt.savefig(path)` | `fig.savefig(path)` | For PNG multiply pyplot dpi by 96/100. For SVG set `raster_res` in core dpi. |
