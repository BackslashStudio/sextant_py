"""matplotlib.patches over sextant: ``from sextant.patches import Circle`` and ``ax.add_patch(...)``
on a ``sextant.pyplot`` axes."""

from ._mpl import Circle, Ellipse, Polygon, Rectangle, Wedge

__all__ = ["Circle", "Ellipse", "Polygon", "Rectangle", "Wedge"]
