"""Surface, scatter3d + line3d, stacked bar3d. Writes plots_3d.png."""
import numpy as np
import sextant

fig = sextant.Figure(width=1200, height=420)

u = np.linspace(-2, 2, 40)
v = np.linspace(-2, 2, 30)
U, V = np.meshgrid(u, v, indexing="ij")          # heights must be (len(u), len(v)): use indexing="ij"
ax = fig.add_subplot3d(1, 3, 1)
(ax.surface("xy", u, v, np.exp(-(U**2 + V**2)) * np.cos(2 * U), colormap=True, cmap="viridis",
            colorbar=True, name="z", edges=True)
   .set_xtitle("x").set_ytitle("y").set_ztitle("z")
   .set_view(-60, 30).set_title("surface"))

t = np.linspace(0, 6 * np.pi, 300)
ax = fig.add_subplot3d(1, 3, 2)
(ax.line3d(np.cos(t), np.sin(t), t / 10, color="gray", linewidth=2, name="helix")
   .scatter3d(np.cos(t[::15]), np.sin(t[::15]), t[::15] / 10, colors=t[::15], cmap="plasma", size=8, name="t")
   .set_title("line3d + scatter3d").legend())

q, r = [1, 2, 3, 4], [1, 2, 3]
base = np.array([[3, 2, 4], [5, 3, 2], [4, 4, 3], [6, 2, 5]])     # (len(q), len(r))
ax = fig.add_subplot3d(1, 3, 3)
(ax.bar3d("xy", q, r, base, color="blue", width=0.6, depth=0.6, name="A")
   .bar3d("xy", q, r, base * 0.5, bottoms=base, color="orange", width=0.6, depth=0.6, name="B")
   .set_xtitle("quarter").set_ytitle("region").set_title("stacked bar3d").legend())

fig.savefig("plots_3d.png")
