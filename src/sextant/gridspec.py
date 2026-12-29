"""Rectangular selections and mosaic compilation for sextant.pyplot."""

import math
import operator
from fractions import Fraction
from itertools import pairwise
from textwrap import dedent
from typing import NamedTuple

import numpy as np


class _SubplotSpec(NamedTuple):
    grid: 'GridSpec'
    first: int
    last: int


def _number(value, name, *, positive=False):
    value = float(value)
    if not math.isfinite(value) or value > np.finfo(np.float32).max or value < 0 or (
            positive and value < np.finfo(np.float32).smallest_subnormal):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}")
    return value


def _ratios(values, count, name):
    if values is None:
        return None
    result = tuple(_number(x, name, positive=True) for x in values)
    if len(result) != count:
        raise ValueError(f"{name} must have {count} entries")
    return result


def _bounds(key, size):
    if isinstance(key, slice):
        start, stop, step = key.indices(size)
        if step != 1 or start >= stop:
            raise IndexError("a grid slice must be nonempty with step 1")
        return start, stop - 1
    i = operator.index(key)
    if i < 0:
        i += size
    if not 0 <= i < size:
        raise IndexError("grid index out of range")
    return i, i


class GridSpec:
    """A lazy grid. Index by flat position or [row, column], using zero-based indices or slices.

    Pass the selection to fig.add_subplot(). Ratios and relative gaps apply to
    the whole figure, not just to the selected rectangle.
    """

    def __init__(self, nrows, ncols, figure=None, *, width_ratios=None, height_ratios=None,
                 wspace=None, hspace=None):
        self._nrows, self._ncols = operator.index(nrows), operator.index(ncols)
        if min(self.nrows, self.ncols) <= 0 or self.nrows * self.ncols >= 1 << 20:
            raise ValueError("grid dimensions must be positive with fewer than 1048576 cells")
        self.figure = figure
        self.width_ratios = _ratios(width_ratios, self.ncols, 'width_ratios')
        self.height_ratios = _ratios(height_ratios, self.nrows, 'height_ratios')
        self.wspace = None if wspace is None else _number(wspace, 'wspace')
        self.hspace = None if hspace is None else _number(hspace, 'hspace')

    # Selections retain flat indices, so their stride must never change.
    @property
    def nrows(self):
        return self._nrows

    @property
    def ncols(self):
        return self._ncols

    def __getitem__(self, key):
        if isinstance(key, tuple):
            if len(key) != 2:
                raise IndexError("expected row and column")
            r0, r1 = _bounds(key[0], self.nrows)
            c0, c1 = _bounds(key[1], self.ncols)
            first, last = r0 * self.ncols + c0, r1 * self.ncols + c1
        else:
            first, last = _bounds(key, self.nrows * self.ncols)
            if first // self.ncols != last // self.ncols and (first % self.ncols or (last + 1) % self.ncols):
                raise IndexError("flat slice is not a rectangle")
        return _SubplotSpec(self, first + 1, last + 1)


def _grid_options(width_ratios, height_ratios, gridspec_kw):
    opts = dict(gridspec_kw or {})
    for name, value in [('width_ratios', width_ratios), ('height_ratios', height_ratios)]:
        if value is not None:
            if name in opts:
                raise ValueError(f"{name} specified twice")
            opts[name] = value
    return opts


def _rows(layout):
    if isinstance(layout, str):
        layout = dedent(layout).strip('\n').replace(';', '\n').splitlines()
    if isinstance(layout, dict):
        raise ValueError("nested mosaics cannot specify independent spacing or grid options")
    rows = []
    for row in layout:
        if isinstance(row, dict):
            raise ValueError("nested mosaics cannot specify independent spacing or grid options")
        rows.append(list(row))
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("a mosaic needs nonempty rows of equal length")
    return rows


def _mosaic(layout, empty, opts, subplot_kw, per_subplot_kw):
    """Union exact subdivision boundaries, including those around empty cells.

    Coordinates are in top-level track units. A split in one cell refines the
    entire grid; unrelated cells cross those new boundaries as spans.
    """
    rows = _rows(layout)
    outer = GridSpec(len(rows), len(rows[0]), **opts)
    xs, ys, boxes = set(), set(), {}

    def visit(rows, left, top, width, height):
        dx, dy = width / len(rows[0]), height / len(rows)
        xs.update(left + i * dx for i in range(len(rows[0]) + 1))
        ys.update(top + i * dy for i in range(len(rows) + 1))
        local = {}
        for r, row in enumerate(rows):
            for c, label in enumerate(row):
                x, y = left + c * dx, top + r * dy
                if isinstance(label, (list, tuple, dict, np.ndarray)):
                    visit(_rows(label), x, y, dx, dy)
                elif label != empty:
                    if label not in local:
                        if label in boxes:
                            raise ValueError(f"duplicate nested mosaic label {label!r}")
                        boxes[label] = None  # reserve encounter order across nesting levels
                        local[label] = []
                    local[label].append((r, c))
        for label, cells in local.items():
            rr, cc = zip(*cells, strict=True)
            r0, r1, c0, c1 = min(rr), max(rr) + 1, min(cc), max(cc) + 1
            if len(cells) != (r1 - r0) * (c1 - c0):
                raise ValueError(f"mosaic label {label!r} does not form a rectangle")
            boxes[label] = left + c0 * dx, top + r0 * dy, left + c1 * dx, top + r1 * dy

    visit(rows, Fraction(0), Fraction(0), Fraction(outer.ncols), Fraction(outer.nrows))

    if not boxes:
        raise ValueError('a mosaic needs at least one nonempty cell')

    def tracks(edges, weights):
        ordered = sorted(edges)
        indices = {value: i for i, value in enumerate(ordered)}
        sizes = [float(b - a) * (weights[int(a)] if weights else 1) for a, b in pairwise(ordered)]
        return indices, sizes if weights or any(x != 1 for x in sizes) else None

    ix, widths = tracks(xs, outer.width_ratios)
    iy, heights = tracks(ys, outer.height_ratios)
    grid = GridSpec(len(iy) - 1, len(ix) - 1, width_ratios=widths, height_ratios=heights,
                    wspace=outer.wspace, hspace=outer.hspace)
    specs = {key: grid[iy[top]:iy[bottom], ix[left]:ix[right]]
             for key, (left, top, right, bottom) in boxes.items()}
    options = {key: dict(subplot_kw or {}) for key in specs}
    for keys, kw in (per_subplot_kw or {}).items():
        if isinstance(layout, str) and isinstance(keys, str):
            keys = tuple(keys)
        for key in keys if isinstance(keys, tuple) else (keys,):
            if key not in options:
                raise ValueError(f'unknown mosaic label {key!r}')
            options[key].update(kw)
    return grid, specs, options
