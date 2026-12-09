"""Two panels: lines with markers and a band, then a histogram. Writes quickstart.png."""
import numpy as np
import sextant

x = np.linspace(0, 10, 200)
noise = np.random.default_rng(0).normal(0, 0.15, x.size)

fig = sextant.Figure(width=1000, height=420)
fig.suptitle("Damped signal")

ax = fig.add_subplot(1, 2, 1)
(ax.fill(x, -np.exp(-x / 4), np.exp(-x / 4), color="gray", alpha=0.2, name="envelope")  # drawn first: call order is draw order
   .line(x, np.exp(-x / 4) * np.sin(2 * x), color="blue", linewidth=2, name="model")
   .scatter(x[::8], (np.exp(-x / 4) * np.sin(2 * x) + noise)[::8], color="orange", size=7, name="samples")
   .axline(0, color="black", linewidth=0.8)
   .set_title("Signal").set_xtitle("t (s)").set_ytitle("amplitude")
   .grid(True)
   .legend(anchor="inside_tr"))

ax2 = fig.add_subplot(1, 2, 2)
(sextant.hist(ax2, noise, bins=20, color="purple", edgecolor="white")
    .set_title("Residuals").set_xtitle("value").set_ytitle("count"))

fig.savefig("quickstart.png")
