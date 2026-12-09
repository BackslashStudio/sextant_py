"""Bars with error bars, horizontal bars, step + stack, a scatter_z. Writes plots_2d.png."""
import numpy as np
import sextant

rng = np.random.default_rng(1)
fig = sextant.Figure(width=1000, height=760)

# Grouped bars: shift x yourself; width is a fraction of the x spacing.
ax = fig.add_subplot(2, 2, 1)
cats = np.arange(4)
a, b = np.array([3, 5, 2, 6]), np.array([4, 3, 5, 5])
(ax.bar(cats - 0.2, a, width=0.4, name="2025",
        errorbar={"capsize": 4}, err=sextant.ErrorBar(y_cap_lo=-0.5 * np.ones(4), y_cap_hi=0.5 * np.ones(4)))
   .bar(cats + 0.2, b, width=0.4, name="2026")
   .set_xticks(cats, ["north", "east", "south", "west"])
   .set_title("Grouped bars").legend(anchor="inside_tl"))

ax = fig.add_subplot(2, 2, 2)
(ax.bar([0, 1, 2], [7, 3, 5], orientation="horizontal", color="green")
   .set_yticks([0, 1, 2], ["alpha", "beta", "gamma"]).set_title("barh"))

ax = fig.add_subplot(2, 2, 3)
x = np.arange(10)
(ax.stack(x, [rng.uniform(1, 3, 10), rng.uniform(1, 3, 10)], names=["in", "out"], alpha=0.7)
   .line(x, rng.uniform(2, 5, 10), drawstyle="steps-post", color="black", name="limit")
   .set_title("stack + step").legend())

ax = fig.add_subplot(2, 2, 4)
px, py = rng.normal(size=300), rng.normal(size=300)
(ax.scatter_z(px, py, np.hypot(px, py), vmin=0, vmax=3, cmap="viridis", size=6, colorbar=True, name="|r|")
   .set_aspect(1.0).set_title("scatter_z"))

fig.savefig("plots_2d.png")
