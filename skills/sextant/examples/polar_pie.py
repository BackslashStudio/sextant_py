"""Polar line + fill + bar, a pie and a donut. Writes polar_pie.png."""
import numpy as np
import sextant

fig = sextant.Figure(width=1200, height=420)

th = np.linspace(0, 2 * np.pi, 361)              # data angles are RADIANS
ax = fig.add_subplot_polar(1, 3, 1)
(ax.fill(th, 1 + 0.5 * np.cos(3 * th), color="cyan", alpha=0.3)
   .plot(th, 1 + 0.5 * np.cos(3 * th), color="blue", linewidth=2, name="r = 1 + cos 3θ / 2")
   .set_rlim(0, 1.6)
   .set_theta_zero_location("N").set_theta_direction(-1)   # compass style; frame setters take DEGREES
   .set_title("polar plot"))

ax = fig.add_subplot_polar(1, 3, 2)
dirs = np.deg2rad(np.arange(0, 360, 45))
(ax.bar(dirs, [4, 2, 3, 6, 5, 1, 2, 3], width=0.9, color="orange", edgecolor="white")
   .set_thetagrids(np.arange(0, 360, 45), ["E", "NE", "N", "NW", "W", "SW", "S", "SE"])
   .set_title("wind rose"))

ax = fig.add_subplot(1, 3, 3)
(ax.pie([35, 25, 20, 20], labels=["rent", "food", "travel", "other"], autopct="%1.0f%%",
        explode=[0.08, 0, 0, 0], startangle=90, inner=0.45)    # inner > 0 makes a ring
   .set_title("pie (axis off, aspect 1)"))

fig.savefig("polar_pie.png")
