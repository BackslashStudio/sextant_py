"""Heatmap with contours and colorbar, filled contours with a diverging norm, quiver, hist2d with a log norm. Writes fields.png."""
import numpy as np
import sextant

x = np.linspace(-3, 3, 120)          # one per column
y = np.linspace(-2, 2, 80)           # one per row
X, Y = np.meshgrid(x, y)             # shape (len(y), len(x)): rows are y
Z = np.sin(X) * np.cos(Y) * np.exp(-0.1 * X**2)

fig = sextant.Figure(width=1000, height=760)

ax = fig.add_subplot(2, 2, 1)
# heatmap takes the OUTER edges of the cells, and vmin/vmax default to 0..1: set them.
(ax.heatmap(Z, (-3, 3), (-2, 2), cmap="inferno", vmin=Z.min(), vmax=Z.max(), colorbar=True, name="z")
   .contour(x, y, Z, nlevels=6, line_color="white", linewidth=0.8)
   .set_title("heatmap + contour"))

ax = fig.add_subplot(2, 2, 2)
(ax.contour(x, y, Z, filled=True, nlevels=10, cmap="coolwarm", norm=sextant.ColorNorm.two_slope(0.0), colorbar=True,
            name="z")
   .set_title("filled contour, two_slope(0)"))

ax = fig.add_subplot(2, 2, 3)
gx, gy = np.meshgrid(np.linspace(-2, 2, 12), np.linspace(-2, 2, 12))
u, v = -gy, gx
(ax.quiver(gx.ravel(), gy.ravel(), u.ravel(), v.ravel(), np.hypot(u, v).ravel(),
           cmap="viridis", vmin=0, vmax=3, colorbar=True, amp=0.15, pivot="middle", name="speed")
   .set_aspect(1.0).set_title("quiver"))

ax = fig.add_subplot(2, 2, 4)
rng = np.random.default_rng(2)
# hist2d is a module function taking the axes first; it returns the axes.
(sextant.hist2d(ax, rng.normal(size=20000), rng.normal(size=20000), xbins=40, ybins=40,
                norm="log", cmap="magma", colorbar=True, name="count")
   .set_title("hist2d, log norm"))

fig.savefig("fields.png")
