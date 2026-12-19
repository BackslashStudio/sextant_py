# Export: PNG, SVG, memory, headless

<!-- sig: Figure.savefig Figure.render_png Figure.render_svg Figure.render_rgba -->
```
savefig(fname, *, format=None, width=0, height=0, **opts) -> SvgSaveReport | None
                                              peel_layers, dpi, max_splits, max_tests
render_png(*, width=0, height=0, **opts) -> bytes
                                              peel_layers, dpi
render_svg(*, width=0, height=0, **opts) -> tuple[str, SvgSaveReport]
                                              max_splits, max_tests
render_rgba(*, width=0, height=0, **opts) -> numpy.typing.NDArray[numpy.uint8]
                                              (as render_png)
```
<!-- /sig -->

```python
fig.savefig("plot.png")                     # format from the extension: .png or .svg only
fig.savefig("plot.svg")                     # vector; each 3D zorder group an image; returns an SvgSaveReport
fig.savefig("plot@2x.png", dpi=192)         # twice the pixels, same layout (dpi / 96 pixels per logical pixel)
fig.savefig("small.png", width=640, height=400)   # render at another size (0 = the figure's)
buf = io.BytesIO(); fig.savefig(buf)        # PNG bytes into a file object (format="svg" for SVG text)
png = fig.render_png()                      # bytes, no file
img = fig.render_rgba()                     # uint8 array (height, width, 4) for numpy / Pillow / OpenCV
```

- Only PNG and SVG. For PDF or JPEG, convert the SVG/PNG with another tool.
- PNG options: `dpi`, `peel_layers`. SVG options: `max_splits`, `max_tests`. An option of the other format is a
  `TypeError`.
- Sizes are logical pixels (1/96 inch). `Figure(width=, height=)` is the PNG size at the default `dpi=96`.
  For a print size of W×H inches at D dpi: `Figure(width=W*96, height=H*96)` and `savefig(..., dpi=D)`.
- Output is supersampled (`Figure(supersample=2)` by default, 1..4).
- A Windows path may not contain `:` except after the drive letter.

## Without a display

`savefig` needs no window: it works in scripts, CI, notebooks and SSH sessions. PNG and the
images of an SVG's 3D groups render offscreen (EGL on Linux when there is no display); without OpenGL the 3D
groups fall back to vector. Do not call `fig.show()` in a script that should just write a file: it opens a
window and blocks until it is closed.

In Jupyter, a `Figure` as the last expression of a cell displays inline as a PNG.

## Checking the result

After saving, open the PNG and look at it. For automated checks, `render_rgba()` gives the pixels, and
`ax.xlim()` / `ax.ylim()` give the limits actually drawn.
