# Styling: colours, titles, ticks, scales, legend, frame, text

## Colours

`"red"`, `"blue"`, `"green"`, `"orange"`, `"purple"`, `"cyan"` (matplotlib's tab10 shades), `"black"`,
`"white"`, `"gray"`; `"#rrggbb"`, `"#rrggbbaa"`; `(r, g, b)` or `(r, g, b, a)` floats in 0..1. **Not**
`"C0"`, `"k"`, `"tab:blue"`, `"none"` or CSS names (`"navy"`): use hex. Transparent is `(0, 0, 0, 0)`.

A series without `color` takes the next of ten tab10 colours. `ax.set_color_cycle(["#264653", "#2a9d8f", ...])`
sets the palette (`[]` restores it).

## Titles and limits

<!-- sig: Axes.set_title Axes.set_xtitle Axes.set_xlim Axes.grid Axes.set_xscale Axes.set_xticks Axes.set_xtick_format Figure.suptitle -->
```
set_title(text, fontsize=18.0)
set_xtitle(text, fontsize=16.5)
set_xlim(lo, hi)
grid(enable=True, **opts)         color, linestyle, linewidth, minor, minor_color
set_xscale(scale, **opts)         base, linthresh, linscale
set_xticks(positions, labels=[])
set_xtick_format(fmt)
suptitle(text, fontsize=21.0)
```
<!-- /sig -->

```python
ax.set_title("Response").set_xtitle(r"$f$ (Hz)").set_ytitle("gain (dB)")
ax.set_xlim(0, 100).set_ylim(-40, 5)
ax.set_xscale("log").grid(True, minor=True)
ax.set_yscale("symlog", linthresh=1.0)
ax.set_xticks([0, 1, 2], ["low", "mid", "high"])     # fixed ticks with labels
ax.set_xticks([])                                     # back to AUTOMATIC ticks (does not hide them)
```

Each x call has its y twin (`set_ytitle`, `set_ylim`, `set_yscale`, `set_yticks`, `set_ytick_format`); 3D adds z.
`set_xlim(hi, lo)` inverts the axis. Scales: `"linear"`, `"log"`, `"symlog"`. A tick format is one
`%f`/`%e`/`%g` conversion plus text: `"%.1f"`, `"%.0f%%"`, `"%.0e s"` (`"%d"` is refused).

Read back what was drawn: `ax.xlim()`, `ax.ylim()`, `ax.title()`, `ax.xscale()`.
Tick labels cannot be rotated: shorten labels or use `orientation="horizontal"` bars for long categories.

## Math

Any drawn string can hold `$...$` math (matplotlib's mathtext subset); use raw strings:
`ax.set_title(r"$x(t) = e^{-\gamma t}\sin(\omega t)$")`.

## Legend

`legend(**opts)` shows entries for every series given a `name`. Options: `anchor`, `fontsize`, `frameon`,
`margin`, `offset_x`, `offset_y`, `text_color`, `frame_color`, `border_color`, `border_linewidth`, `font_path`.

- `anchor`: `"inside_tl"`, `"inside_tr"`, `"inside_bl"`, `"inside_br"`, `"inside_tc"`, `"inside_bc"`, `"inside_cl"`,
  `"inside_cr"`, `"inside_c"`, or outside the frame `"outside_rt"` (**the default**: right side, top),
  `"outside_rb"`, `"outside_lt"`, `"outside_lb"`, `"outside_tl"`, `"outside_tr"`, `"outside_bl"`, `"outside_br"`,
  `"outside_tc"`, `"outside_bc"`, `"outside_lc"`, `"outside_rc"`. `anchor_x`, `anchor_y` override position in
  frame fractions from the lower left and reserve no space.
- `ncols=0` wraps above/below and uses one column elsewhere; positive counts fill down columns.
  `title` accepts mathtext; `title_fontsize` and `title_color` inherit the entry settings.
- `legend()` replaces the whole legend: unnamed fields reset. `show_legend=False` skips automatic collection.
- `fig.legend(ncols=2, title="Sensors")` collects across cells independently of cell legends.
  To select a live key, save `probe = ax.last_object()` immediately after plotting, then use
  `fig.legend(entries=[{"id": probe, "label": "Room"}])`. The override does not rename the series.
  Cell legends accept IDs from that cell only. Hidden or removed sources disappear from both legends.

## Frame: `set_axes_style`

One call with every field you want (fields left out return to defaults):

```python
ax.set_axes_style(spines={"top": {"on": False}, "right": {"on": False}},  # despine
                  background="#f7f7f7", label_fontsize=11,
                  show_xticks=False, show_xtick_labels=False)     # hide x ticks
ax.set_axes_style(origin_x=0, origin_y=0)                          # axes cross at (0, 0)
ax.set_axis_visible(False)                                         # matplotlib's axis("off")
```

Other fields: `spine_color`, `spine_linewidth`, `tick_color`, `tick_length`, `tick_linewidth`, `minor_xticks`,
`minor_yticks`, `label_color`, `xlabel_color`, `title_color`, `title_fontsize`, `xtitle_fontsize`,
`ytitle_fontsize`, `font_path`, `frame_margin` (grep `class AxesStyle` in the stub for all).

## Text and annotations

On a figure, use bottom-left figure fractions, **string last**. `visible` and `zorder` apply within
figure text. Use `fig.text_index(fig.last_object())` for the current index; keep the ID across removals.

<!-- sig: Figure.text Figure.last_object Figure.text_index Figure.text_count Figure.text_data Figure.set_text_data Figure.text_options Figure.set_text_options Figure.text_visible Figure.set_text_visible Figure.zorder Figure.set_zorder Figure.remove -->
```
text(x, y, text, **opts)        fontsize, color, alpha, font_path, ha, va, rotation, dx, dy, linespacing, background, edgecolor, edge_linewidth, pad, clip_to_frame, parse_math
last_object() -> int
text_index(id) -> int | None
text_count() -> int
text_data(i) -> FigureTextData
set_text_data(i, data)
set_text_data(i, text, x, y)
text_options(i) -> dict
set_text_options(i, **opts)     (as text)
text_visible(i) -> bool
set_text_visible(i, visible)
zorder(id) -> int | None
set_zorder(id, zorder) -> bool
remove(id) -> bool
```
<!-- /sig -->

On an axes:

<!-- sig: Axes.text Axes.annotate -->
```
text(s, x, y, *, coords='data', xcoords=None, ycoords=None, **opts)
                                              fontsize, color, alpha, font_path, ha, va, rotation, dx, dy, linespacing, background, edgecolor, edge_linewidth, pad, clip_to_frame, parse_math
annotate(px, py, s, tx, ty, *, coords='data', xcoords=None, ycoords=None, arrow=None, **opts)
                                              (as text)
```
<!-- /sig -->

```python
ax.text("peak", 3.1, 0.98, ha="center", va="bottom", fontsize=12)
ax.text("n = 120", 0.03, 0.95, coords="fraction", background="white")     # frame fractions 0..1
ax.annotate(15, 23.0, "max", 19, 10, arrow={"color": "black", "head": "filled"})   # point, text, text position
```

- `coords="fraction"` places in the frame (0..1); `xcoords`/`ycoords` mix (e.g. data x, fraction y).
- `arrow` keys: `head`/`tail` (`"none"`, `"open"`, `"filled"`, `"bar"`), `head_length`, `head_width`,
  `linewidth`, `color`, `linestyle`, `gap_text`, `gap_point`, `arc`.
- Note the argument order: **text first** in `text(s, x, y)`, the point first in `annotate(px, py, s, tx, ty)`.
