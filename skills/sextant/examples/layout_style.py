"""Spans, shared, twin and secondary axes, live legends and annotations. Writes layout_style.png/.svg."""
import numpy as np
import sextant

t = np.linspace(0, 24, 241)
temp = 15 + 8 * np.sin((t - 9) / 24 * 2 * np.pi)
rain = np.clip(np.sin(t / 3) * 3, 0, None)

fig = sextant.Figure(width=1000, height=700)
fig.suptitle("Layout and styling")

top = fig.add_subplot(2, 2, (1, 2))               # a span: cells 1..2 of the 2x2 grid
(top.line(t, temp, color="red", name="temperature")
    .set_ytitle("°C").set_title("span (1, 2) with twinx")
    .set_axes_style(spines={"top": {"on": False}}))
temperature = top.last_object()
right = top.twinx()                               # second y axis on the same cell
right.bar(t[::10], rain[::10], width=0.6, color="blue", alpha=0.4, name="rain").set_ytitle("mm")
top.legend(anchor="inside_tl", ncols=2)           # includes the twin's series
fig.legend(anchor="outside_bc", title="Daily readings", ncols=2,
           entries=[{"id": temperature, "label": "Air temperature"},
                    {"id": right.last_object(), "label": "Hourly rain"}])
top.annotate(15, temp[150], "peak", 19, 10, arrow={"color": "black"})

left = fig.add_subplot(2, 2, 3)
f = np.logspace(0, 4, 100)
(left.line(f, 1 / np.sqrt(1 + (f / 100) ** 2), name="|H|")
     .set_xscale("log").set_yscale("log").grid(True, minor=True)
     .set_xtitle("frequency (Hz)").set_title("log-log, minor grid"))

br = fig.add_subplot(2, 2, 4)
br.sharex(left)                                   # same x limits and scale as the cell on its left
(br.line(f, -np.degrees(np.arctan(f / 100)), color="green")
   .set_ytitle("phase (°)").set_title(r"shared x, $\phi = -\arctan(f/f_c)$")
   .text("f_c = 100 Hz", 0.05, 0.1, coords="fraction"))

# A second scale for the same phase data, not another plotting layer.
radians = br.secondary_yaxis(sextant.AxisTransform.affine(np.pi / 180, 0))
radians.set_title("phase (rad)")

fig.savefig("layout_style.png")
report = fig.savefig("layout_style.svg")          # SVG returns a report; PNG returns None
