# Export: PNG, SVG, memory, headless

<!-- sig: Figure.savefig Figure.render_png Figure.render_svg Figure.render_rgba -->
```
savefig(fname, *, format=None, width=0, height=0, **opts) -> SvgSaveReport | None
                                              peel_layers, dpi, max_splits, max_tests, plane_image, vectorize, raster_res
render_png(*, width=0, height=0, **opts) -> bytes
                                              peel_layers, dpi
render_svg(*, width=0, height=0, **opts) -> tuple[str, SvgSaveReport]
                                              max_splits, max_tests, plane_image, vectorize, raster_res
render_rgba(*, width=0, height=0, **opts) -> numpy.typing.NDArray[numpy.uint8]
                                              (as render_png)
```
<!-- /sig -->

```python
fig.savefig("plot.png")                     # format from the extension: .png or .svg only
fig.savefig("plot.svg")                     # each 3D zorder group an image; returns an SvgSaveReport
fig.savefig("paths.svg", vectorize=True)    # draw 3D geometry as vectors throughout
fig.savefig("print.svg", raster_res=300)    # 300 dpi for 3D images, same layout
fig.savefig("plot@2x.png", dpi=192)         # twice the pixels, same layout (dpi / 96 pixels per logical pixel)
fig.savefig("small.png", width=640, height=400)   # render at another size (0 = the figure's)
buf = io.BytesIO(); fig.savefig(buf)        # PNG bytes into a file object (format="svg" for SVG text)
png = fig.render_png()                      # bytes, no file
img = fig.render_rgba()                     # uint8 array (height, width, 4) for numpy / Pillow / OpenCV
```

- Only PNG and SVG. For PDF or JPEG, convert the SVG/PNG with another tool.
- `dpi` and `peel_layers` are PNG-only. For SVG use `raster_res`, not `dpi`. Mixing formats' options raises
  `TypeError`.
- Sizes are logical pixels (1/96 inch). `Figure(width=, height=)` is the PNG size at the default `dpi=96`.
  For a print size of W×H inches at D dpi: `Figure(width=W*96, height=H*96)` and `savefig(..., dpi=D)`.
- Output is supersampled (`Figure(supersample=2)` by default, 1..4).
- A Windows path may not contain `:` except after the drive letter.

## Choosing SVG output for 3D

By default each 3D group is an image at twice the figure dpi. Text stays vector. For an `Axes3D` named `ax`
in this figure, `fig.render_svg(vectorize=ax, raster_res={(ax, 2): 300})` draws that cell as vectors except
for zorder 2, which is an image at 300 dpi.

- `vectorize` takes `True` (whole figure), `ax`, `(ax, zorder)` or a list of these. `raster_res` takes a
  positive finite dpi for the figure or a dict such as `{ax: 144, (ax, 2): 300}`.
- Group rules override axes rules, which override figure rules. At the same scope the last rule wins, in
  keyword then list or dict order. `False`, `None` and empty lists or dicts add no rule.
- Plane images inside a vector group follow perspective by default (`plane_image="warped"`). Use `"affine"`
  for an editable approximation. `max_splits` and `max_tests` bound vector ordering work.
- Check `report.warning` for approximations. `report.raster_fallback` means the requested images had to be
  rendered as vectors; `report.scene_order_exact` reports ordering separately.

## Without a display

`savefig` needs no window: it works in scripts, CI, notebooks and SSH sessions. PNG and the
images of an SVG's 3D groups render offscreen (EGL on Linux when there is no display); without OpenGL the 3D
groups fall back to vector. Do not call `fig.show()` in a script that should just write a file: it opens a
window and blocks until it is closed.

In Jupyter, a `Figure` as the last expression of a cell displays inline as a PNG.

## Checking the result

After saving, open the PNG and look at it. For automated checks, `render_rgba()` gives the pixels, and
`ax.xlim()` / `ax.ylim()` give the limits actually drawn.
