"""matplotlib-shaped adapters over sextant's core objects, for sextant.pyplot.

``Figure``, ``Axes`` and ``Axes3D`` here wrap a core ``sextant.Figure`` /
``sextant.Axes`` / ``sextant.Axes3D`` (``.core``) and speak matplotlib: format
strings, ``c=``/``s=``/``label=``, the tab10 colour cycle, sizes in points,
``set_xlabel``/``get_xlim``, ``plot_surface``, ``fig.canvas.mpl_connect``.
What sextant has no equivalent for is not offered (an AttributeError), rather
than accepted and ignored -- except a few calls that only tune a layout
sextant does by itself (``tight_layout``, ``align_labels``).

sextant has no per-object setters, so every adapter records the core calls it
made (``_log``); changing an option of an existing object -- ``set_color``,
``colorbar()`` -- clears the core axes and replays the
record. Data updates (``set_data``, ``set_ydata``, ...) go straight to the core
``set_*_data`` calls and replay nothing.
"""

import functools
import inspect
import itertools
import math
import numbers
import operator
import os
import re
import statistics
import string
import sys
import time
import warnings
import weakref
from bisect import bisect_left
from collections.abc import MappingView
from contextlib import ExitStack
from copy import copy, deepcopy
from typing import NamedTuple

import numpy as np

from . import _rc, _sextant
from .colors import resolve_norm
from .gridspec import GridSpec, _grid_options, _mosaic, _SubplotSpec

# Sizes in points become pixels at matplotlib's default 100 dpi: a figsize in
# inches times 100 is the figure's size in sextant's logical pixels.
PT = 100.0 / 72.0

TAB10 = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
         "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]
_TAB = dict(zip(["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple",
                 "tab:brown", "tab:pink", "tab:gray", "tab:olive", "tab:cyan"], TAB10, strict=True))
_TAB["tab:grey"] = _TAB["tab:gray"]
_BASE = {"b": (0.0, 0.0, 1.0), "g": (0.0, 0.5, 0.0), "r": (1.0, 0.0, 0.0), "c": (0.0, 0.75, 0.75),
         "m": (0.75, 0.0, 0.75), "y": (0.75, 0.75, 0.0), "k": (0.0, 0.0, 0.0), "w": (1.0, 1.0, 1.0)}
# Common CSS names, with the values matplotlib gives them ("green" is #008000,
# not sextant's). Names beyond these go to matplotlib when it is installed.
_CSS = {"red": "#ff0000", "green": "#008000", "blue": "#0000ff", "orange": "#ffa500", "purple": "#800080",
        "cyan": "#00ffff", "aqua": "#00ffff", "magenta": "#ff00ff", "fuchsia": "#ff00ff",
        "yellow": "#ffff00", "black": "#000000", "white": "#ffffff", "gray": "#808080", "grey": "#808080",
        "lightgray": "#d3d3d3", "lightgrey": "#d3d3d3", "darkgray": "#a9a9a9", "darkgrey": "#a9a9a9",
        "silver": "#c0c0c0", "brown": "#a52a2a", "pink": "#ffc0cb", "navy": "#000080", "teal": "#008080",
        "olive": "#808000", "lime": "#00ff00", "maroon": "#800000", "gold": "#ffd700",
        "darkblue": "#00008b", "darkred": "#8b0000", "darkgreen": "#006400", "skyblue": "#87ceeb",
        "salmon": "#fa8072", "violet": "#ee82ee", "indigo": "#4b0082", "crimson": "#dc143c",
        "coral": "#ff7f50", "tomato": "#ff6347", "turquoise": "#40e0d0"}

# matplotlib marker -> sextant marker. Stand-ins: "." "," "8" draw circles, the tri
# markers "1"-"4" filled triangles pointing the same way, "H" a hexagon, "d" a diamond.
_MARKERS = {".": "circle", ",": "circle", "o": "circle", "8": "circle",
            "v": "triangle_down", "^": "triangle", "<": "triangle_left", ">": "triangle_right",
            "1": "triangle_down", "2": "triangle", "3": "triangle_left", "4": "triangle_right",
            "s": "square", "p": "pentagon", "h": "hexagon", "H": "hexagon", "*": "star",
            "+": "thin_plus", "x": "thin_cross", "P": "plus", "X": "cross", "|": "vline", "_": "hline",
            "D": "diamond", "d": "diamond"}
_LINE_MARKERS = frozenset(_MARKERS[m] for m in 'x+_|')
_LINESTYLES = {"-": "solid", "--": "dashed", ":": "dotted", "-.": "dashdot", "": "none", " ": "none",
               "None": "none", "none": "none", "solid": "solid", "dashed": "dashed",
               "dotted": "dotted", "dashdot": "dashdot"}
_LOC = {"best": "inside_tr", "upper right": "inside_tr", "upper left": "inside_tl",
        "lower left": "inside_bl", "lower right": "inside_br", "right": "inside_cr",
        "center left": "inside_cl", "center right": "inside_cr", "lower center": "inside_bc",
        "upper center": "inside_tc", "center": "inside_c",
        "outside upper center": "outside_tc", "outside lower center": "outside_bc",
        "outside left center": "outside_lc", "outside right center": "outside_rc"}
_LOC_CODES = ["best", "upper right", "upper left", "lower left", "lower right", "right",
              "center left", "center right", "lower center", "upper center", "center"]

# matplotlib keywords that only tune rendering details sextant has no knob for.
_IGNORED = {"zorder", "antialiased", "aa", "rasterized", "clip_on", "picker", "pickradius", "gid",
            "url", "snap", "animated", "solid_capstyle", "solid_joinstyle", "dash_capstyle",
            "dash_joinstyle", "markeredgecolor", "mec", "markeredgewidth", "mew", "interpolation",
            "filternorm", "resample", "rstride", "cstride", "ccount", "rcount",
            "antialiaseds", "shade_surface"}

MOUSE_BUTTONS = {0: 1, 1: 3, 2: 2}  # sextant left/right/middle -> matplotlib 1/3/2

_adapters = weakref.WeakValueDictionary()  # id(core object) -> adapter


def axes_for(core):
    """The adapter wrapping a core Axes/Axes3D (e.g. an Event's inaxes), or None."""
    return _adapters.get(id(core)) if core is not None else None


# --- colours and formats ----------------------------------------------------------

def to_rgba(c, alpha=None):
    """A matplotlib colour spec as an (r, g, b, a) tuple sextant takes. Unknown
    names go to matplotlib's colour table when matplotlib is installed, else
    through unchanged, for sextant to accept or refuse."""
    if c is None:
        return None
    rgba = None
    if isinstance(c, str):
        s = c.strip()
        low = s.lower()
        if low == "none":
            rgba = (0.0, 0.0, 0.0, 0.0)
        elif re.fullmatch(r"c\d+", low):
            rgba = _hex(TAB10[int(low[1:]) % 10])
        elif low in _TAB:
            rgba = _hex(_TAB[low])
        elif s in _BASE:
            rgba = _BASE[s] + (1.0,)
        elif low in _CSS:
            rgba = _hex(_CSS[low])
        elif re.fullmatch(r"#[0-9a-fA-F]{3,4}", s):
            rgba = _hex("#" + "".join(ch * 2 for ch in s[1:]))
        elif re.fullmatch(r"#[0-9a-fA-F]{6}([0-9a-fA-F]{2})?", s):
            rgba = _hex(s)
        elif re.fullmatch(r"\d*\.?\d+", s) and 0.0 <= float(s) <= 1.0:
            rgba = (float(s),) * 3 + (1.0,)  # grayscale, as matplotlib reads "0.5"
        else:
            try:
                from matplotlib.colors import to_rgba as mpl_to_rgba
                rgba = tuple(float(v) for v in mpl_to_rgba(s))
            except (ImportError, ValueError):
                if alpha is not None:
                    raise ValueError(f"unknown colour {c!r}") from None
                return s
    else:
        v = [float(x) for x in c]
        if len(v) not in (3, 4):
            raise ValueError(f"a colour tuple has 3 or 4 values, got {c!r}")
        rgba = tuple(v) + ((1.0,) if len(v) == 3 else ())
    if alpha is not None:
        rgba = (*rgba[:3], float(alpha))
    return rgba


def _hex(h):
    h = h.lstrip("#")
    vals = [int(h[i:i + 2], 16) / 255.0 for i in range(0, len(h), 2)]
    return tuple(vals) + ((1.0,) if len(vals) == 3 else ())


def parse_fmt(fmt):
    """matplotlib's '[marker][line][color]' format string: (linestyle, marker, colour)."""
    ls = marker = color = None
    i = 0
    while i < len(fmt):
        two = fmt[i:i + 2]
        if two in ("--", "-."):
            ls, i = two, i + 2
            continue
        ch = fmt[i]
        if ch in "-:":
            ls = ch
        elif ch == "C" and i + 1 < len(fmt) and fmt[i + 1].isdigit():
            j = i + 1
            while j < len(fmt) and fmt[j].isdigit():
                j += 1
            color, i = fmt[i:j], j
            continue
        elif ch in _BASE:
            color = ch
        elif ch in _MARKERS:
            marker = ch
        else:
            raise ValueError(f"unrecognized character {ch!r} in format string {fmt!r}")
        i += 1
    return ls, marker, color


def _pop(kw, *names, default=None):
    """The first of `names` present in kw (all removed), else default."""
    value, found = default, False
    for n in names:
        if n in kw:
            v = kw.pop(n)
            if not found:
                value, found = v, True
    return value


def _drop_ignored(kw):
    for k in list(kw):
        if k in _IGNORED:
            del kw[k]


def _takes_visible(method):
    """matplotlib's visible= on a plotting call: the call, then set_visible(False) on
    what it returns (an artist, or a list or tuple holding them)."""
    @functools.wraps(method)
    def call(self, *args, **kw):
        visible = kw.pop("visible", True)
        out = method(self, *args, **kw)
        if not visible:
            _hide(out)
        return out
    return call


def _counts_only(method):
    # Distinguish an explicit np.mean from matplotlib's default, before binding keywords.
    @functools.wraps(method)
    def call(*args, **kw):
        if "reduce_C_function" in kw:
            raise TypeError("hexbin(): reduce_C_function is not supported; bins hold counts")
        return method(*args, **kw)
    return call


def _hex_range(values):
    """matplotlib's nonsingular interval with expander=0.1, after dropping bad pairs."""
    if not values.size:
        return 0.0, 1.0
    lo, hi = float(values.min()), float(values.max())
    scale = max(abs(lo), abs(hi))
    if scale < 1e21 * np.finfo(float).tiny:
        return -0.1, 0.1
    if hi - lo <= 1e-15 * scale:
        return lo - 0.1 * abs(lo), hi + 0.1 * abs(hi)
    return lo, hi


def _finite_sum(weights):
    """`weights`, scaled by a power of two when their sum would overflow (shares are the same)."""
    with np.errstate(over="ignore"):
        if weights is None or np.isfinite(np.abs(weights).sum()):
            return weights
    return np.ldexp(weights, -len(weights).bit_length())


def _hist(core, data, bins, *, density, cumulative, weights, err=None, **opts):
    """One derived histogram, including the pyplot-only adjustments on every replay."""
    if err is not None:  # hist takes no ErrorBar; check it before adding the bars.
        if not isinstance(err, _sextant.ErrorBar):
            raise TypeError(f"hist(): err must be an ErrorBar, not {type(err).__name__}")
        for end in (err.x_cap_lo, err.x_cap_hi, err.y_cap_lo, err.y_cap_hi,
                    err.x_box_lo, err.x_box_hi, err.y_box_lo, err.y_box_hi):
            if end is not None and len(end) not in (0, bins):
                raise ValueError("hist(): error bars must have one value per bin")
    reverse = cumulative < 0  # only the low-to-high cumulative is native
    native = bool(density and not reverse)
    if density:
        weights = _finite_sum(weights)
    _sextant.hist(core, data, bins, weights=weights, density=native,
                  cumulative=bool(cumulative and not reverse), **opts)
    d = core.bar_data(-1)
    heights = d.height
    # The core gives zero heights for a zero total; matplotlib divides by zero.
    undefined = native and not heights.any()
    if reverse or undefined:
        with np.errstate(all="ignore"):  # the bars are drawn: nothing may raise from here
            if undefined:  # the core's own bin masses, from a figure that is never drawn
                scratch = _sextant.Figure().add_subplot(1, 1, 1)
                _sextant.hist(scratch, data, bins, weights=weights, range=opts.get("range"), edges=opts.get("edges"))
                heights = scratch.bar_data(-1).height / 0.0
            elif density:
                heights = heights / heights.sum()
            if cumulative:
                step = -1 if reverse else 1
                heights = heights[::step].cumsum()[::step]
        core.set_bar_data(-1, d.x, heights)
    if err is not None:
        core.set_bar_errorbar(-1, err)


# sextant's derived layer (<sextant/derived.h>): free functions, bound as module
# functions taking the target first; the record names them like methods.
_DERIVED = {"hist": _hist, "ecdf": _sextant.ecdf, "hist2d": _sextant.hist2d,
            "hist_hex": _sextant.hist_hex, "imshow": _sextant.imshow, "box_whisker": _sextant.box_whisker,
            "violin": _sextant.violin}


def _deferred(method):
    """Deliver diagnostics after publishing the whole operation, including relocated handles."""
    @functools.wraps(method)
    def call(*args, **kw):
        return _sextant._defer_messages(lambda: method(*args, **kw))
    return call

# A pick event's PickKind -> the adapter's kind (the core method's name) where they differ.
_PICK_KINDS = {"poly": "shape_poly", "circle": "shape_circle", "wedge": "shape_wedge", "heatmap_tri": "heatmap_tri",
               "contour": "contour", "quiver3d": "quiver3d"}


def _zorder(default):
    """matplotlib's zorder= on a plotting call, with that artist's default (images 0,
    patches and collections 1, lines 2, texts 3): popped from the call's keywords and given to
    every core object the call makes (a plot() line and its markers), through
    _AxesBase._add. None means the default. A call that raises takes no colour from the cycles."""
    def decorate(method):
        @functools.wraps(method)
        def call(self, *args, **kw):
            z = kw.pop("zorder", None)
            outer = self._z
            # A decorated call made by another one (pcolormesh -> imshow) keeps the outer's.
            self._z = outer if z is None and outer is not None else _finite_zorder(
                default if z is None else z)
            cycles, drawn = (self._line_cycle, self._patch_cycle), self._drawn_cycles
            self._drawn_cycles = None
            try:
                return method(self, *args, **kw)
            except BaseException:  # back to the last object the call did draw
                self._line_cycle, self._patch_cycle = self._drawn_cycles or cycles
                raise
            finally:
                self._z = outer
                self._drawn_cycles = self._drawn_cycles or drawn
        return call
    return decorate


def _finite_zorder(z):
    z = float(z)
    if not math.isfinite(z):
        raise ValueError(f"zorder must be finite, not {z}")
    return z


class _ZorderMap:
    """One cell's float zorders in order, their indices the core's integer ranks.
    Track ids by log entry, not artist: a line and its markers each need updating,
    and a replay replaces their ids before the artist handles are relocated."""

    def __init__(self, computed):
        self.computed = computed
        self._values = []
        self._objects = {}  # id(entry) -> (core axes, object id, entry)

    def rank(self, z):
        return 0 if self.computed else bisect_left(self._values, z)

    def _insert(self, z):
        rank = bisect_left(self._values, z)
        if rank == len(self._values):
            self._values.append(z)
        elif self._values[rank] != z:
            self._values.insert(rank, z)
            if not self.computed:
                for core, oid, entry in self._objects.values():
                    other = entry[2]["zorder"]
                    if other > z:
                        core.set_zorder(oid, self.rank(other))

    def add(self, core, entry, oid=None):
        # Only commit a new rank after the plotting call succeeded.
        self._insert(entry[2]["zorder"])
        self._objects[id(entry)] = core, core.last_object() if oid is None else oid, entry

    def discard(self, entry):
        self._objects.pop(id(entry), None)

    def live(self, core, z):
        """Whether an object of `core` still has the float zorder `z` (remove() keeps its rank)."""
        return any(c is core and e[2]["zorder"] == z for c, _, e in self._objects.values())

    def tracks(self, entries):
        return all(id(entry) in self._objects for entry in entries)

    def matches(self, entry, oid):
        tracked = self._objects.get(id(entry))
        return tracked is not None and tracked[1] == oid

    def object_id(self, entry):
        tracked = self._objects.get(id(entry))
        # Reference lines and spans have a zorder but no pick kind.
        if tracked and tracked[0].zorder(tracked[1]) is not None:
            return tracked[1]

    def location(self, entry):
        tracked = self._objects.get(id(entry))
        return tracked[0].find_object(tracked[1]) if tracked else None

    def set(self, entries, z):
        if not self.tracks(entries):
            raise ValueError("this artist was removed from its axes")
        # Move all parts together. Retire their old rank only if no other artist
        # uses it, without closing any gaps left by remove().
        old = entries[0][2]["zorder"]
        for entry in entries:
            entry[2]["zorder"] = z
        if old != z and not any(e[2]["zorder"] == old for _, _, e in self._objects.values()):
            moved = {id(entry) for entry in entries}
            before = {k: self.rank(old if k in moved else e[2]["zorder"]) for k, (_, _, e) in self._objects.items()}
            self._values = sorted((set(self._values) - {old}) | {z})
            for k, (core, oid, entry) in self._objects.items():
                rank = self.rank(entry[2]["zorder"])
                if rank != before[k]:
                    core.set_zorder(oid, rank)
        else:
            self._insert(z)
            for entry in entries:
                core, oid, _ = self._objects[id(entry)]
                core.set_zorder(oid, self.rank(z))

    def split(self, core):
        """Keep both layers' current ranks, but never update one from the other again."""
        own = _ZorderMap(self.computed)
        own._values = self._values.copy()
        own._objects = {k: obj for k, obj in self._objects.items() if obj[0] is core}
        self.clear(core, keep_gaps=True)
        return own

    def reapply(self):
        for core, oid, entry in self._objects.values():
            core.set_zorder(oid, self.rank(entry[2]["zorder"]))

    def clear(self, core, replay=(), *, keep_gaps=False):
        """Forget the cleared layer's ids. Removal leaves its ranks available;
        an ordinary replay rebuilds the scale from the whole cell's live floats."""
        self._objects = {k: obj for k, obj in self._objects.items() if obj[0] is not core}
        if not keep_gaps:
            values = {entry[2]["zorder"] for _, _, entry in self._objects.values()}
            values.update(kw["zorder"] for _, _, kw in replay if "zorder" in kw)
            self._values = sorted(values)
            self.reapply()  # surviving twins


def _hide(out):
    if isinstance(out, (_Artist, StackLayer)):
        out.set_visible(False)
    elif isinstance(out, (list, tuple)):
        for a in out:
            _hide(a)


def _marker(m):
    if m is None:
        return None
    if m in ("", " ") or str(m).lower() == "none":
        return "none"
    return _MARKERS.get(m, m)  # sextant names ("circle", ...) pass through


def _linestyle(ls):
    if str(ls).lower() == "none":  # sextant's names are case-insensitive
        return None if ls is None else "none"
    return _LINESTYLES.get(ls, ls)


def _drawstyle(ds):
    # sextant takes matplotlib's names ("steps", "steps-mid", ...) as they are.
    return None if ds is None else str(ds)


def _vec(a):
    return np.asarray(a, dtype=float).ravel()


def _auto_limits(data, vmin, vmax):
    finite = np.asarray(data, dtype=float)
    finite = finite[np.isfinite(finite)]
    lo = float(finite.min()) if vmin is None and finite.size else vmin
    hi = float(finite.max()) if vmax is None and finite.size else vmax
    lo = 0.0 if lo is None else lo
    hi = 1.0 if hi is None else hi
    if lo == hi:
        lo, hi = lo - 0.5, hi + 0.5
    return lo, hi


def _is_log(core):
    if isinstance(core, str):
        core = core.lower()
    return core is not None and (core == "log" or getattr(core, "kind", None) == "log")


def _cmap_name(cmap):
    """A matplotlib Colormap's name, so that the record does not follow a later rename; the rest as it is."""
    name = getattr(cmap, "name", None)
    return name if not isinstance(cmap, str) and isinstance(name, str) else cmap


def _known_cmap(cmap):
    """The name to record for a set_cmap(); raises for a map sextant does not have, before the record changes."""
    from ._cmaps import resolve
    return resolve(_cmap_name(cmap))


def _rc_cmap(cmap):
    """The colormap a colormapped call uses: its own, else rcParams['image.cmap'] when a script changed it."""
    if cmap is None and _rc.rcParams.changed("image.cmap"):
        from ._cmaps import resolve
        return resolve(_rc.rcParams["image.cmap"])
    return _cmap_name(cmap)


def _own_err3d(err):
    """An ErrorBar3D holds the caller's arrays; the record needs its own."""
    if not isinstance(err, _sextant.ErrorBar3D):
        return err
    fields = {k: getattr(err, k) for k in (f'{a}_{b}_{side}' for a in 'xyz' for b in ('box', 'cap') for side in ('lo', 'hi'))}
    return _sextant.ErrorBar3D(**{k: np.array(v) for k, v in fields.items() if v is not None})


def _rgba_image(a, alpha):
    """Normalize RGB(A) pixels in image order, applying alpha without changing the input."""
    pixels = a / 255.0 if a.dtype == np.uint8 else a.astype(float)
    if alpha is None:
        return pixels
    al = np.broadcast_to(alpha, a.shape[:2])
    if a.shape[2] == 3:
        return np.concatenate((pixels, al[..., None]), axis=2)
    pixels[..., 3] *= al
    return pixels


def _field_array(values, *, magnitude=False):
    """Own numeric cells in image order, with holes for masked and non-finite values."""
    values = _sample_input(values)
    if isinstance(values, (list, tuple)):
        values = [_sample_input(row) for row in values]
    a = np.ma.asarray(values)
    if np.iscomplexobj(a):
        if not magnitude:
            raise TypeError('expected real cell values')
        a = np.abs(a)
    a = np.asarray(a.astype(float).filled(np.nan))
    a[~np.isfinite(a)] = np.nan
    return np.abs(a) if magnitude else a


def _matrix(values, *, magnitude=False):
    a = _field_array(values, magnitude=magnitude)
    if a.ndim != 2 or not a.size:
        raise ValueError('expected a non-empty two-dimensional scalar matrix')
    return a


def _field_options(kw):
    if kw.pop('colorizer', None) is not None:
        raise TypeError('sextant has no colorizer; use cmap and norm')
    alpha = kw.pop('alpha', None)
    if alpha is not None and (np.ndim(alpha) or float(alpha) != 1):
        raise ValueError('scalar heatmaps support only alpha=1')
    if kw.get('label') is not None:
        kw['label'] = str(kw['label'])
    if 'visible' in kw:
        kw['visible'] = bool(kw['visible'])
    if kw.get('contours') is not None:
        levels = np.asarray(_sample_input(kw['contours']), dtype=float)
        kw['contours'] = float(levels) if not levels.ndim else levels.copy()
    if 'contour_color' in kw:
        kw['contour_color'] = to_rgba(kw['contour_color'])
    for key in ('vmin', 'vmax', 'contour_linewidth', 'contour_fontsize'):
        if kw.get(key) is not None:
            kw[key] = float(kw[key])
    return kw


def _matrix_ticks(n):
    # MaxNLocator with nine intervals, integer steps 1/2/5, clipped to the visible cells.
    if n == 1:  # fewer than two integer ticks: matplotlib relaxes the integer constraint
        return np.arange(-2, 3) / 5
    decade = 10 ** max(0, math.floor(math.log10(n / 9)))
    step = next(i * decade for i in (1, 2, 5, 10) if 9 * i * decade >= n)
    return np.arange(0, n, step)


def _cell_edges(centres):
    if len(centres) < 2:
        raise ValueError('pcolor(): supply explicit edges for a single centre')
    half = np.diff(centres) / 2
    if not ((half > 0).all() or (half < 0).all()):
        raise ValueError('pcolor(): centres must be strictly monotone')
    return np.r_[centres[0] - half[0], centres[:-1] + half, centres[-1] + half[-1]]


def _image_labels(opts, rows, cols):
    """Convert flat row-major labels to core heatmap order."""
    if "hint_labels" not in opts:
        return
    labels = list(opts["hint_labels"])
    # A short prefix needs padding between labelled columns, not after the last label.
    grid = []
    for x in range(min(cols, len(labels))):
        grid.extend([""] * (x * rows - len(grid)))
        grid.extend(labels[x:rows * cols:cols])
    opts["hint_labels"] = grid


def _image_grid(a, opts):
    """Convert a scalar image and its flat row-major labels to core heatmap order."""
    _image_labels(opts, *a.shape)
    return np.ascontiguousarray(a.T)


def _norm_opts(values, vmin, vmax, norm):
    """vmin, vmax and norm options for a colormapped call: matplotlib's norm= (a norm
    object or "log") with its own vmin/vmax unless the call gives them; a log norm reads
    its range from the positive values."""
    core, nvmin, nvmax = resolve_norm(norm)
    vmin = nvmin if vmin is None else vmin
    vmax = nvmax if vmax is None else vmax
    if vmin is not None:
        vmin = float(vmin)
    if vmax is not None:
        vmax = float(vmax)
    if _is_log(core):
        a = np.asarray(values, dtype=float)
        a = a[np.isfinite(a) & (a > 0)]
        if a.size:
            vmin = float(a.min()) if vmin is None else vmin
            vmax = float(a.max()) if vmax is None else vmax
        if vmin is not None and vmin == vmax and vmin > 0:  # one value: half a decade each side, not +-0.5
            vmin, vmax = vmin / math.sqrt(10.0), vmax * math.sqrt(10.0)
    lo, hi = _auto_limits(values, vmin, vmax)
    out = {"vmin": lo, "vmax": hi}
    if core is not None:
        out["norm"] = core
    return out


def _errorbar(err, n, name):
    """matplotlib's xerr/yerr: scalar, (N,) symmetric or (2, N) lower/upper -> (lo, hi)."""
    if err is None:
        return None, None
    e = np.array(err, dtype=float)  # recorded for replay: not the caller's array
    if e.ndim == 0:
        return np.full(n, float(e)), None
    if e.ndim == 1:
        return e, None
    if e.shape[0] == 2:
        return e[0], e[1]
    raise ValueError(f"{name} must be a scalar, shape (N,) or shape (2, N)")


# --- artists ------------------------------------------------------------------------

def _record_value(value):
    """Keep caller-owned data out of the replay log, without redoing conversion."""
    if isinstance(value, np.ndarray):
        return value.copy()
    if type(value) is list:
        return [_record_value(v) for v in value]
    if type(value) is tuple:
        return tuple(_record_value(v) for v in value)
    if type(value) is dict:
        return {k: _record_value(v) for k, v in value.items()}
    return value


def _validation_axes(polar=False):
    # Only the real figure should parse labels and report math diagnostics.
    fig = _sextant.Figure(mathtext=False)
    return fig.add_subplot_polar(1, 1, 1) if polar else fig.add_subplot(1, 1, 1)


class _Artist:
    """A handle on one core plot object: its kind, index and log entry."""

    def __init__(self, axes, kind, index, entry, label=None):
        self.axes = axes
        self._kind = kind
        self._index = index
        self._entry = entry
        self._label = label  # as given: the object is drawn already, so nothing here may raise
        axes._artists[(kind, index)] = self

    @property
    def figure(self):
        return self.axes.figure

    def get_label(self):
        return "" if self._label is None else str(self._label)

    def _handles(self):
        """The handles matplotlib code sees for this artist: itself, or a stack's layers."""
        return [self]

    def _children(self):
        """What ax.get_children() and the artist lists show of it: its handles, and a pie's texts."""
        return self._handles()

    @_deferred
    def set_label(self, label):
        label = None if label is None else str(label)
        self._set_options(name=label or "")
        self._label = label

    def remove(self):
        """Take the artist out of its axes, as matplotlib's Artist.remove(): it is no longer
        drawn, saved or in the legend, and the axes' other artists keep working. A second
        call raises ValueError. The axes replays its recorded calls without it, so every
        other artist's sextant index (not its id) moves; a removed artist is not to be set
        or read again."""
        self.axes._remove_artist(self)

    def _check(self):
        if self._index is None:
            raise ValueError("this artist was removed from its axes")

    def _relocate(self, where):
        """After the axes replayed its log: this artist's objects' new (kind, index)."""
        self._kind, self._index = where[id(self._entry)]

    def _record_options(self, **kw):
        self._check()
        method, args, current = self._entry
        # A replay clears the axes first. Validate changes before recording them.
        if (method in ('line', 'fill', 'bar', 'pie', 'shape_poly', 'heatmap', 'heatmap_rec', 'imshow_rgb')
                or isinstance(self, Line2D)
                or (method == 'text' and isinstance(self.axes, Axes))):
            probe = _validation_axes(isinstance(self.axes, PolarAxes))
            opts = dict(current, **kw)
            if method != 'text':
                opts['zorder'] = 0
            if method in _DERIVED:
                _DERIVED[method](probe, *args, **opts)
            else:
                getattr(probe, method)(*args, **opts)
            self._check()  # a diagnostic can call the user's handler
        current.update(kw)

    def _set_options(self, **kw):
        self._record_options(**kw)
        self.axes._rebuild()

    def _set_args(self, method, *args):
        self._check()
        getattr(self.axes.core, method)(self._index, *args)
        self._entry[1][:len(args)] = args
        self.axes.figure._changed()

    def _parts(self):
        """(kind, index, entry) of each core object this artist draws."""
        return [(self._kind, self._index, self._entry)]

    def get_zorder(self):
        return float(self._entry[2].get("zorder", 0.0))

    def set_zorder(self, z):
        """Set the float paint order of every part of this artist, markers included.
        Higher values draw on top; in 3D this requires computed_zorder=False.
        pyplot may renumber its objects, overwriting direct core.set_zorder calls."""
        z = _finite_zorder(z)
        self._check()
        entries = [entry for _, _, entry in self._parts()]
        if not self.axes._zorders.tracks(entries):  # a failed replay left the axes half-built
            self.axes._rebuild()
        self.axes._zorders.set(entries, z)
        self.axes.figure._changed()

    def get_visible(self):
        return self._entry[2].get("visible", True)

    def set_visible(self, b):
        """Hide or show it: a hidden artist is not drawn or saved, has no legend entry
        or colorbar, is not picked, and leaves the automatic limits (matplotlib's still
        count)."""
        b = bool(b)
        self._check()
        for kind, index, entry in self._parts():
            entry[2]["visible"] = b
            getattr(self.axes.core, f"set_{kind}_visible")(index, b)
        self.axes.figure._changed()


class Line2D(_Artist):
    """ax.plot()'s return: a line, markers (a scatter over it), or both."""

    def __init__(self, axes, kind, index, entry, label, marker=None):
        super().__init__(axes, kind, index, entry, label)
        self._markers = marker  # (index, entry) of the scatter drawing the markers

    def _parts(self):
        parts = super()._parts()
        if self._markers is not None:
            parts.append(("scatter", *self._markers))
        return parts

    def _relocate(self, where):
        super()._relocate(where)
        if self._markers is not None:
            self._markers = (where[id(self._markers[1])][1], self._markers[1])

    def get_data(self):
        core = self.axes.core
        d = core.line_data(self._index) if self._kind == "line" else core.scatter_data(self._index)
        return d.x, d.y

    def get_xdata(self):
        return self.get_data()[0]

    def get_ydata(self):
        return self.get_data()[1]

    def _show_label(self):
        """The core gives a line without a stroke no legend key: its markers carry it then."""
        if self._kind == "line" and self._markers is not None:
            line, marks = self._entry[2], self._markers[1][2]
            on_marks = marks.get("show_legend", True)
            shown = on_marks or line.get("show_legend", True)
            name = (marks if on_marks else line).get("name", "")
            bare = line.get("linestyle") == "none"
            line.update(name=name, show_legend=shown and not bare)
            marks.update(name=name if bare else "", show_legend=shown and bare)

    def set_label(self, label):
        self._check()
        self._label = label = None if label is None else str(label)
        self._entry[2]["name"] = label or ""
        if self._markers is not None and self._entry[2].get("linestyle") == "none":
            self._markers[1][2]["name"] = label or ""
        self.axes._rebuild()

    def _as_line(self):
        # An edited distribution is now a line: replay its points, not the original sample.
        self._entry[0] = "line"
        del self._entry[2]["weights"], self._entry[2]["complementary"]

    def set_data(self, *args):
        x, y = args if len(args) == 2 else args[0]
        x, y = _vec(x).copy(), _vec(y).copy()
        self._check()
        if len(x) != len(y):
            raise ValueError("set_data(): x and y must have the same length")
        recorded = len(self._entry[1][0]) + (self._entry[0] == "ecdf")
        if not len(x) == len(self.get_xdata()) == recorded:  # as the core does; it may have been resized directly
            self._entry[2].pop("hint_labels", None)
            self._entry[2].pop("err", None)
        if self._markers is not None:  # before the line, whose update refreshes the figure
            i, entry = self._markers
            self.axes.core.set_scatter_data(i, x, y)
            entry[1][:2] = [x, y]
        if self._kind == "line":
            self._set_args("set_line_data", x, y)
            if self._entry[0] == "ecdf":
                self._as_line()
        else:
            self._set_args("set_scatter_data", x, y)

    def set_xdata(self, x):
        self.set_data(x, self.get_ydata())

    def set_ydata(self, y):
        self.set_data(self.get_xdata(), y)

    def get_color(self):
        return self._entry[2].get("color")

    def _record_options(self, **kw):
        super()._record_options(**kw)
        if self._markers is not None:
            for key in ('color', 'alpha'):
                if key in kw:
                    self._markers[1][2][key] = kw[key]
            if 'linestyle' in kw:
                self._show_label()

    def set_color(self, c):
        self._set_options(color=to_rgba(c))

    def set_linewidth(self, lw):
        self._set_options(linewidth=lw * PT)

    def set_linestyle(self, ls):
        self._set_options(linestyle=_linestyle(ls))

    def set_alpha(self, a):
        self._set_options(alpha=a)

    def get_drawstyle(self):
        return str(self._entry[2].get("drawstyle", "default")) if self._kind == "line" else "default"

    def set_drawstyle(self, ds):
        """'default', 'steps' / 'steps-pre', 'steps-mid' or 'steps-post'."""
        if self._kind == "line":
            if self._entry[0] == "ecdf":  # ecdf would override the requested drawstyle
                self.set_data(self.get_data())
            self._set_options(drawstyle=_drawstyle(ds))

    set_ds = set_drawstyle


def _mark_array(a):
    # Also handles a sequence of individually masked segments.
    return np.ma.asarray(a, dtype=float).filled(np.nan)


def _mark_scalar(value):
    return np.nan if np.ma.is_masked(value) else float(value)


def _data_value(data, value):
    if isinstance(value, str):
        try:
            value = data[value]
        except (KeyError, IndexError, TypeError):
            pass  # An unmatched string is a literal argument.
    return list(value) if isinstance(value, MappingView) else value


def _data_label(original, value):
    name = getattr(value, "name", None)
    return name if name is not None else original if isinstance(original, str) else None


def _replace_data(method=None, *, names=None, label=None):
    """Look up supplied arguments only, before other adapters consume their keywords."""
    if method is None:
        return functools.partial(_replace_data, names=names, label=label)
    sig = inspect.signature(method)
    params = list(sig.parameters.values())
    variadic = next((p.name for p in params if p.kind == p.VAR_KEYWORD), None)

    @functools.wraps(method)
    def call(self, *args, data=None, **kw):
        if data is None:
            return method(self, *args, **kw)
        bound = sig.bind(self, *args, **kw)
        original = bound.arguments.get(label)
        extra = bound.arguments.get(variadic, {})
        for key, value in tuple(bound.arguments.items()):
            if key == params[0].name:
                continue
            kind = sig.parameters[key].kind
            if kind == inspect.Parameter.VAR_POSITIONAL and names is None:
                bound.arguments[key] = tuple(_data_value(data, a) for a in value)
            elif kind == inspect.Parameter.VAR_KEYWORD:
                for k, v in value.items():
                    if names is None or k in names:
                        value[k] = _data_value(data, v)
            elif names is None or key in names:
                bound.arguments[key] = _data_value(data, value)
        if label is not None and "label" not in bound.arguments and "label" not in extra:
            name = _data_label(original, bound.arguments.get(label))
            if name is not None:
                if "label" in sig.parameters:
                    bound.arguments["label"] = name
                else:
                    bound.arguments.setdefault(variadic, {})["label"] = name
        return method(*bound.args, **bound.kwargs)

    if "data" not in sig.parameters:
        params.insert(len(params) - (variadic is not None), inspect.Parameter(
            "data", inspect.Parameter.KEYWORD_ONLY, default=None))
        call.__signature__ = sig.replace(parameters=params)
    return call


def _mark_keywords(kw):
    _drop_ignored(kw)
    if kw:
        raise TypeError(f"unsupported keyword {next(iter(kw))!r}")


def _mark_fmt(fmt):
    if not isinstance(fmt, str):
        raise TypeError("expected a format string")
    if fmt == " ":
        return "none", "none", None
    # A whole colour takes precedence over format tokens, except for the
    # single digits reserved by matplotlib ('1' is a triangle, not white).
    if fmt not in ('0', '1'):
        color = to_rgba(fmt)
        if not isinstance(color, str):
            return None, None, color
    ls, marker, color = parse_fmt(fmt)
    if ls is not None or marker is not None:
        return ls or "none", marker or "none", color
    return ls, marker, color


def _mark_orientation(orientation):
    if orientation not in ("horizontal", "vertical"):
        raise ValueError("orientation must be 'horizontal' or 'vertical'")
    return orientation == "vertical"


def _mark_colors(colors, default):
    if colors is None or isinstance(colors, str):
        colors = [colors]
    else:
        colors = list(colors)
        if len(colors) in (3, 4) and all(isinstance(c, numbers.Number) for c in colors):
            colors = [colors]
    return [default if c is None else to_rgba(c) for c in colors]


def _mark_style(width, style, alpha, zorder, visible):
    def single(value, name):
        if isinstance(value, str) or not np.iterable(value):
            return value
        values = list(value)
        if len(values) != 1:
            raise ValueError(f"one {name} per collection is supported")
        return values[0]

    width = single(width, "linewidth")
    style = single(style, "linestyle")
    alpha = single(alpha, "alpha")
    return dict(linewidth=(1.5 if width is None else float(width)) * PT,
                linestyle=_linestyle("solid" if style is None else style), drawstyle='default',
                alpha=_mark_alpha(alpha), zorder=zorder, visible=bool(visible))


def _mark_alpha(alpha):
    alpha = 1.0 if alpha is None else float(alpha)
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")
    return alpha


def _segments(vertical, fixed, start, stop):
    points = np.empty((fixed.size, 2, 2))
    points[:, :, 0] = fixed[:, None]
    points[:, 0, 1], points[:, 1, 1] = start, stop
    return points if vertical else points[:, :, ::-1]


def _draws(xy, opts):
    color = opts['color']
    return (opts['visible'] and opts['alpha'] > 0 and (not isinstance(color, tuple) or color[3] > 0)
            and opts.get('linestyle') != 'none' and opts.get('linewidth', 1) > 0 and opts.get('size', 1) > 0
            and np.isfinite(xy).all(axis=1).any())


def _sample_input(values):
    # numpy treats a generator as a scalar. Materialise it once, without
    # unwrapping masked arrays or objects with their own array conversion.
    if hasattr(values, '__iter__') and not hasattr(values, '__array__') and not hasattr(values, '__len__'):
        return list(values)
    return values


def _box_samples(x, method='boxplot', *, finite=True):
    if hasattr(x, '__array__'):
        x = np.asanyarray(x)
    columns = isinstance(x, np.ndarray) and x.ndim == 2
    if columns:
        groups = list(x.T) or [[]]
    elif isinstance(x, np.ndarray) and x.ndim == 1 and x.dtype.kind != 'O':
        groups = [x]
    else:
        groups = list(x)
        if groups:
            first = groups[0] = _sample_input(groups[0])
            if hasattr(first, '__array__'):
                first = groups[0] = np.asanyarray(first)
        if not groups or np.ndim(first) == 0:
            groups = [groups]
    samples = []
    for group in groups:
        a = _mark_array(_sample_input(group))
        if columns:  # np.matrix keeps both dimensions even after filling masks.
            a = np.asarray(a).ravel()
        if a.ndim != 1:
            raise ValueError(f'{method}(): each sample must be one-dimensional')
        samples.append(a[np.isfinite(a)] if finite else a)
    return samples


def _box_vector(values, n, name, method='boxplot'):
    a = _mark_array(_sample_input(values)).copy()
    if not a.ndim and name != 'positions':
        a = np.full(n, float(a))
    if a.shape != (n,) or not np.isfinite(a).all():
        raise ValueError(f'{method}(): {name} must have one finite value per sample')
    return a


def _transparent(color):
    return isinstance(color, tuple) and color[3] == 0


def _box_marker(props, marker, color, *, filled, sym=None):
    props = dict(props or {})
    marker = props.pop('marker', marker)
    size = float(props.pop('markersize', 6)) * PT
    edge = props.pop('markeredgecolor', None)
    face = props.pop('markerfacecolor', None)
    color = props.pop('color', color)
    if props:
        raise TypeError(f'boxplot(): unsupported marker properties {sorted(props)}')
    if sym:
        line, m, c = _mark_fmt(sym)
        if line not in (None, 'none'):
            raise ValueError('boxplot(): sym cannot connect fliers with a line')
        if m not in (None, 'none'):
            marker = m
        if c is not None:
            face = edge = c
    marker = _marker(marker)
    edge = to_rgba(color if edge is None else edge)
    face = to_rgba(face if face is not None else (color if filled else 'none'))
    filled = not _transparent(face)
    # A line marker draws its stroke in the core's fill colour.
    color = face if filled and marker not in _LINE_MARKERS else edge
    return marker, size, face, dict(color=color, filled=filled, edgecolor=edge, edge_linewidth=PT)


def _box_geometry(entry, vertical, pos, width, capwidth):
    # Read the actual plotted offsets. Never repeat the statistics in Python.
    lo = hi = med = q1 = q3 = np.nan
    if entry is not None and len(entry[1][0]):
        err = entry[2]['err']
        axis = 'y' if vertical else 'x'
        center, value = entry[1] if vertical else entry[1][::-1]
        if np.isfinite(center[0]):
            pos = center[0]
        med = value[0]

        def ends(kind):
            lower, upper = (getattr(err, f'{axis}_{kind}_{side}') for side in ('lo', 'hi'))
            if lower is None and upper is None:
                return np.nan, np.nan
            return (med - abs((lower if lower is not None else upper)[0]),
                    med + abs((upper if upper is not None else lower)[0]))

        q1, q3 = ends('box')
        lo, hi = ends('cap')

    def xy(x, y):
        pair = np.asarray(x), np.asarray(y)
        return pair if vertical else pair[::-1]

    a, b = pos - width / 2, pos + width / 2
    # Python floats let us reject overflow consistently under any NumPy errstate.
    half = float(capwidth) / 2
    caps = [float(pos) - half, float(pos) + half]
    if not all(map(math.isfinite, caps)):
        raise ValueError('boxplot(): cap endpoints must be finite')
    return dict(boxes=xy([a, b, b, a, a], [q1, q1, q3, q3, q1]), medians=[xy([a, b], [med, med])],
                whiskers=[xy([pos, pos], [q1, lo]), xy([pos, pos], [q3, hi])],
                caps=[xy(caps, [lo, lo]), xy(caps, [hi, hi])], means=xy([pos], [np.nan]), fliers=xy([], []))


def _box_lines(geometry, showbox, showcaps):
    extra = [] if showbox else geometry['whiskers'].copy()
    if showcaps:
        extra.extend(geometry['caps'])
    return [np.concatenate([np.append(v, np.nan) for v in axis]) for axis in zip(*extra, strict=True)]


class _BoxLimits(list):
    """An unranked scatter shared by the boxes. Its id changes on replay."""

    def __init__(self, bounds, color, batch):
        visible = batch[2]['visible']
        self.shown = sum(bool(len(sample)) for sample in batch[1][0]) if visible else 0
        # An all-empty call has no real box to toggle, but still reserves its positions.
        opts = dict(color=color, show_legend=False, visible=visible or not batch.children)
        super().__init__(['scatter', bounds, opts])

    def toggle_box(self, core, shown):
        self.shown += 1 if shown else -1
        visible = self.shown > 0
        if self[2]['visible'] != visible:
            self[2]['visible'] = visible
            if (loc := core.find_object(self.oid)) is not None:
                core.set_scatter_visible(loc[1], visible)


class _DerivedCall(list):
    """Replay boxes or violins as a unit until an edit needs individual objects.
    Children keep their entry identities (and hence picks and ranks) on expansion."""

    def __init__(self, method, samples, opts, changes, children):
        super().__init__([method, [samples], opts])
        self.changes = changes
        self.children = children
        self.limits = None

    def draw(self, axes, parts):
        core = axes.core
        where = {}
        ids = parts.bodies if self[0] == 'violin' else parts.boxes + parts.outliers + parts.means
        for oid, change, child in zip(ids, self.changes, self.children, strict=True):
            _, i = core.find_object(oid)
            if change:
                core.set_scatter_options(i, **change)
            if isinstance(child, _ViolinEntry):
                child.oid = oid
            if 'zorder' in child[2]:
                axes._zorders.add(core, child, oid)
            where[id(child)] = (child[0], i)
        return where

    def expand(self, axes):
        if self.children:
            i = next(i for i, entry in enumerate(axes._log) if entry is self)
            axes._log[i:i + 1] = self.children
            # The handles still share this batch, but no longer need the raw samples.
            self.clear()
            self.children = self.changes = None


def _box_record(core, i, z):
    d = core.scatter_data(i)
    opts = core.scatter_options(i)
    opts.update(zorder=z, err=core.scatter_errorbar(i))
    return ['scatter', [d.x, d.y], opts]


def _scatter_data_changed(old, new):
    def values(e):
        err = e[2]['err']
        return [*e[1], *(getattr(err, f'{a}_{b}_{side}') for a in 'xy' for b in ('box', 'cap')
                         for side in ('lo', 'hi'))]

    return any(a is not b and (a is None or b is None or not np.array_equal(a, b, equal_nan=True))
               for a, b in zip(values(old), values(new), strict=True))


class _BoxArtist(_Artist):
    """One box (including its strokes), or one group's flier or mean scatter."""

    _file = 'lines'

    def __init__(self, axes, batch, entry, index, role, xy, empty=False, label=None):
        self._batch, self.role, self.xy = batch, role, xy
        self.empty, self.extra, self.strokes = empty, None, []
        self.legend = True
        if index is None:  # matplotlib returns a handle even when there is no object
            entry = ['empty_marks', [], dict(visible=batch[2]['visible'], zorder=batch[2]['zorder'])]
            super().__init__(axes, 'empty_box', id(entry), entry, label)
        else:
            super().__init__(axes, 'scatter', index, entry, entry[2]['name'])

    def _parts(self):
        return super()._parts() + ([self.extra] if self.extra else [])

    def _relocate(self, where):
        if self._kind != 'empty_box':
            super()._relocate(where)
        if self.extra:
            e = self.extra[2]
            self.extra = (*where[id(e)], e)

    def _handles(self):
        return ([self] if self.role else []) + self.strokes

    def _pick(self, kind, index, vertex):
        if kind == 'line':
            # Two vertices and a NaN break per stroke, in _box_lines order.
            segment, local = divmod(vertex, 3)
            return self.strokes[segment + (2 if self.role else 0)], local
        return (self if self.role else self.strokes[-1]), vertex

    def _location(self, *, required=True):
        loc = self.axes._zorders.location(self._entry)
        if required and loc is None:
            raise ValueError('this artist was removed from its axes')
        return loc

    def _sync(self, **changes):
        # Apply an edit by id, then read back once. A handler or a direct core
        # setter can change data as well as style.
        ax, old = self.axes, self._entry
        if (loc := self._location(required=bool(changes))) is None:
            return  # Replay restores a missing object from its record.
        if changes:
            before = ax._replays
            ax.core.set_scatter_options(loc[1], **changes)
            self._check()
            if before != ax._replays:
                raise ValueError('the artist changed during the edit')
        new = _box_record(ax.core, loc[1], old[2]['zorder'])
        visibility_changed = old[2]['visible'] != new[2]['visible']

        changed = _scatter_data_changed(old, new)
        if changed or any(old[2][k] != v for k, v in new[2].items() if k != 'err'):
            self._batch.expand(ax)
            old[:] = new
        if visibility_changed and self.strokes and not self.empty and self._batch.limits is not None:
            self._batch.limits.toggle_box(ax.core, new[2]['visible'])
        if changed and self.strokes:
            geometry = _box_geometry(new, *self.dimensions)
            self.xy = geometry['boxes']
            if self.extra:
                line = self.extra[2]
                line[1] = _box_lines(geometry, bool(self.role), self.showcaps)
                if changes and (loc := ax._zorders.location(line)) is not None:
                    ax.core.set_line_data(loc[1], *line[1])
            for stroke in self.strokes:
                stroke.xy = geometry[stroke.role].pop(0)
        if self.extra and visibility_changed:
            self.extra[2][2]['visible'] = new[2]['visible']
            if changes and (loc := ax._zorders.location(self.extra[2])) is not None:
                ax.core.set_line_visible(loc[1], new[2]['visible'])

    def _owns_label(self, handle):
        return handle is self if self.legend else handle.role == 'medians'

    def get_label(self):
        self._check()
        return super().get_label() if self.legend else ''

    def set_label(self, label):
        self._set_options(name='' if label is None else str(label), show_legend=True)

    def get_data(self):
        self._check()
        if self.role in ('means', 'fliers') and self._kind == 'scatter':
            d = self.axes.core.scatter_data(self._location()[1])
            return d.x, d.y
        return tuple(a.copy() for a in self.xy)

    def get_xdata(self):
        return self.get_data()[0]

    def get_ydata(self):
        return self.get_data()[1]

    @_deferred
    def _set_options(self, **kw):
        self._check()
        if self._kind == 'empty_box':
            self._record_options(**kw)
        else:
            self._sync(**kw)
        if 'name' in kw:
            self._label = kw['name']
        self.axes.figure._changed()

    def set_color(self, c):
        self._set_options(color=to_rgba(c))

    def set_facecolor(self, c):
        color = to_rgba(c)
        if self.role == 'boxes' and _transparent(color):
            self._set_options(errorbar=dict(box_alpha=0))
        else:
            self._set_options(color=color, errorbar=dict(box_alpha=1))

    def get_color(self):
        self._check()
        return self._entry[2].get('color')

    def get_facecolor(self):
        color = self.get_color()
        if self.role == 'boxes' and self._entry[2].get('errorbar', {}).get('box_alpha') == 0:
            return to_rgba('none')
        return color

    def get_visible(self):
        self._check()
        return super().get_visible()

    def set_visible(self, b):
        self._set_options(visible=bool(b))

    def set_zorder(self, z):
        z = _finite_zorder(z)
        self._check()
        if self.empty:
            # A NaN placeholder stays at the batch rank; no new rank for an invisible point.
            self._empty_z = z
        else:
            self._location()
            self._batch.expand(self.axes)
            super().set_zorder(z)

    def get_zorder(self):
        self._check()
        return getattr(self, '_empty_z', super().get_zorder())

    def remove(self):
        self._check()
        if self.role not in ('fliers', 'means'):
            raise NotImplementedError('cannot remove a box separately from its median and whiskers')
        if self._kind == 'empty_box':
            del self.axes._artists[self._kind, self._index]
            self._index = None
        else:
            self._location()
            self._batch.expand(self.axes)
            super().remove()


class _BoxMarker(_BoxArtist):
    """A mean or flier. Its face and edge are independent of the box outline."""

    def get_facecolor(self):
        self._check()
        opts = self._entry[2]
        if not opts['filled']:
            return to_rgba('none')
        return self._face if opts['marker'] in _LINE_MARKERS else opts['color']

    def set_color(self, c):
        color = to_rgba(c)
        opts = self._entry[2]
        if not opts['filled'] or opts['marker'] in _LINE_MARKERS:
            self._set_options(color=color, edgecolor=color)
        else:
            self._set_options(color=color)

    @_deferred
    def set_facecolor(self, c):
        face = to_rgba(c)
        filled = not _transparent(face)
        if filled and self._entry[2]['marker'] not in _LINE_MARKERS:
            self._set_options(filled=True, color=face)
        else:
            self._set_options(filled=filled)
        self._face = face

    get_markerfacecolor = get_facecolor
    set_markerfacecolor = set_facecolor

    def get_markeredgecolor(self):
        self._check()
        return self._entry[2]['edgecolor'] or self.get_color()

    def set_markeredgecolor(self, c):
        edge = to_rgba(c)
        if self._entry[2]['marker'] in _LINE_MARKERS:
            self._set_options(edgecolor=edge, color=edge)
        else:
            self._set_options(edgecolor=edge)


class _BoxStroke:
    """A constituent stroke of a box, not a separate core object."""

    _file = 'lines'

    def __init__(self, owner, role, xy):
        self.owner, self.role, self.xy = owner, role, xy
        self.axes, self.figure = owner.axes, owner.figure
        owner.strokes.append(self)

    def get_data(self):
        self.owner._check()
        return tuple(a.copy() for a in self.xy)

    def get_xdata(self):
        return self.get_data()[0]

    def get_ydata(self):
        return self.get_data()[1]

    def get_label(self):
        self.owner._check()
        return (self.owner._label or '') if self.role == 'medians' and not self.owner.legend else ''

    def get_visible(self):
        return self.owner.get_visible()

    def set_visible(self, b):
        self.owner.set_visible(b)

    def get_zorder(self):
        return self.owner.get_zorder()

    def set_zorder(self, z):
        self.owner.set_zorder(z)

    def _unsupported(self, *args, **kwargs):
        self.owner._check()
        raise NotImplementedError(f'{self.role} cannot be edited or removed separately from the box')

    remove = set_alpha = set_linestyle = set_label = _unsupported
    set = set_facecolor = set_edgecolor = set_marker = _unsupported

    def set_color(self, c):
        if self.role != 'medians':
            self._unsupported()
        self.owner._set_options(errorbar=dict(box_line_color=to_rgba(c)))

    def set_linewidth(self, lw):
        if self.role != 'medians':
            self._unsupported()
        self.owner._set_options(errorbar=dict(box_line=float(lw) * PT))


def _violin_color(rgba):
    if isinstance(rgba, tuple) and not all(0 <= v <= 1 for v in rgba):
        raise ValueError('violinplot(): RGBA values must be in [0, 1]')
    return rgba


def _sample_mean(values):
    n = len(values)
    try:
        return math.fsum(values) / n
    except OverflowError:
        # Float ratios have power-of-two denominators. Sum the scaled integers
        # exactly, so even a subnormal residual survives cancellation.
        return statistics.mean(map(float, values))


def _sample_median(values):
    k = len(values) // 2
    if len(values) % 2:
        return np.partition(values, k)[k]
    return _sample_mean(np.partition(values, (k - 1, k))[k - 1:k + 1])


def _violin_strokes(groups, positions, widths, vertical, colors, style, means, extrema, medians):
    """Build all geometry before drawing. Picks refer to the original group, even across holes."""
    means, extrema, medians = bool(means), bool(extrema), bool(medians)
    if not (means or extrema or medians):
        return {}
    indices = np.flatnonzero([len(g) for g in groups])
    samples = [groups[i] for i in indices]
    centers = positions[indices]
    half = widths[indices] / 4
    with np.errstate(over='ignore'):
        left, right = centers - half, centers + half
    if not (np.isfinite(left).all() and np.isfinite(right).all()):
        raise ValueError('violinplot(): statistic endpoints must be finite')
    # A single colour remains valid when set_segments() changes the count.
    palette = colors[:1] if len(colors) == 1 or not len(indices) else [colors[i % len(colors)] for i in indices]
    strokes = {}

    def add(name, parallel, fixed, start, stop):
        points = _segments(vertical if parallel else not vertical, fixed, start, stop)
        view = LineCollection(points, palette, style)
        view._groups = indices
        strokes[name] = view

    if means:
        add('cmeans', False, np.array([_sample_mean(g) for g in samples]), left, right)
    if extrema:
        lo = np.array([g.min() for g in samples])
        hi = np.array([g.max() for g in samples])
        add('cmaxes', False, hi, left, right)
        add('cmins', False, lo, left, right)
        add('cbars', True, centers, lo, hi)
    if medians:
        add('cmedians', False, np.array([_sample_median(g) for g in samples]), left, right)
    return strokes


class _ViolinEntry(list):
    """One body. A placeholder has an id, but no zorder rank or legend key."""

    def __init__(self, data, style):
        super().__init__(['fill', [data.x, data.y1, data.y2], style])
        self.batch = None
        if not len(data.x):
            del style['zorder']
            style['show_legend'] = False

    def expand(self, axes):
        if self.batch is not None:
            self.batch.expand(axes)

    def location(self, axes):
        loc = axes.core.find_object(self.oid)
        if loc is None:
            raise ValueError('this artist was removed from its axes')
        return loc[1]

    def sync(self, axes):
        core = axes.core
        loc = core.find_object(self.oid)
        if loc is None:
            return  # As for boxes, a replay restores a missing object.
        i = loc[1]
        _, args, opts = self
        d = core.fill_data(i)
        current = [d.x, d.y1, d.y2]
        visible = core.fill_visible(i)
        if (visible == opts['visible'] and np.array_equal(opts.get('exclude'), d.exclude)
                and all(np.array_equal(a, b, equal_nan=True) for a, b in zip(args, current, strict=True))):
            return
        self.expand(axes)
        self[1] = current
        opts.update(visible=visible, exclude=d.exclude)

    def rename(self, axes, name):
        _validation_axes().fill([], [], [], name=name)
        self.expand(axes)
        self[2]['name'] = name


class _ViolinBody(_Artist):
    def __init__(self, axes, entry, where, z):
        self._z = z
        super().__init__(axes, 'fill', where[id(entry)][1], entry)

    def _pick(self, kind, index, vertex):
        return self, 0  # a single polygon

    def _sync(self):
        self._entry.sync(self.axes)

    def _location(self):
        self._check()
        return self._entry.location(self.axes)

    def remove(self):
        self._location()
        self._entry.expand(self.axes)
        super().remove()

    def get_zorder(self):
        self._check()
        return self._z

    def set_zorder(self, z):
        z = _finite_zorder(z)
        self._location()
        if 'zorder' in self._entry[2]:
            self._entry.expand(self.axes)
            self.axes._zorders.set([self._entry], z)
        self._z = z
        self.figure._changed()

    def get_visible(self):
        return self.axes.core.fill_visible(self._location())

    @_deferred
    def set_visible(self, b):
        b = bool(b)
        self.axes.core.set_fill_visible(self._location(), b)
        self._sync()
        self.figure._changed()

    @_deferred
    def set_label(self, label):
        name = '' if label is None else str(label)
        self._location()
        self._entry.rename(self.axes, name)
        self._label = name
        self.axes._rebuild()

    def get_alpha(self):
        self._check()
        return self._entry[2]['alpha']

    def set_alpha(self, alpha):
        self._set_options(alpha=_mark_alpha(alpha))

    def get_color(self):
        self._check()
        return self._entry[2]['color']

    @_deferred
    def _set_options(self, **kw):
        self._location()
        self._record_options(**kw)
        self._entry.expand(self.axes)
        self.axes._rebuild()

    def get_data(self):
        d = self.axes.core.fill_data(self._location())
        return d.x, d.y1, d.y2

    get_facecolor = get_color

    def get_edgecolor(self):
        self._check()
        return self._entry[2].get('edgecolor')

    def _color(self, color):
        return _violin_color(self.axes._c0() if color is None else to_rgba(color))

    def set_facecolor(self, color):
        self._set_options(color=self._color(color))

    def set_color(self, color):
        rgba = self._color(color)
        self._set_options(color=rgba, edgecolor=rgba, linewidth=self._entry[2].get('linewidth', PT))

    def set_edgecolor(self, color):
        rgba = self._color(color)
        self._set_options(edgecolor=rgba, linewidth=self._entry[2].get('linewidth', PT))

    def set_linewidth(self, width):
        self._set_options(linewidth=float(width) * PT, edgecolor=self.get_edgecolor() or to_rgba('none'))


class _MarkBatch(_Artist):
    """A plotting call's log entries. Several public handles can share one stroke,
    and a multicolour collection can span several. Repack on edits so that e.g.
    hiding one event row never hides another row sharing its colour."""

    def __init__(self, axes, views, label, container=None):
        self.axes, self.views, self.container = axes, views, container
        for v in views:
            v._batch = self
        owner = self if container is not None else views[0]
        owner._label = '' if label is None else str(label)
        self.parts = []
        records = self._pack(views)
        # At creation a colour gets exactly one stroke. Later a setter on a
        # single handle can split that stroke (visibility, zorder, style).
        colors = [opts['color'] for (kind, _, opts), _, _ in records if kind == 'line']
        if len(set(colors)) != len(colors):
            raise ValueError("lines of the same colour need the same width, linestyle and alpha")
        self._keys = {}
        for (kind, args, opts), picks, owner in records:
            if kind == 'empty_marks':
                entry = axes._call(kind, **opts)
                index = id(entry)
            else:
                index, entry = axes._add(kind, kind, *args, **opts)
            self.parts.append((kind, index, entry, picks))
            self._keys[id(entry)] = owner
            axes._artists[kind, index] = self
        self._kind, self._index, self._entry, _ = self.parts[0]

    def _parts(self):
        return [(k, i, e) for k, i, e, _ in self.parts]

    def _relocate(self, where):
        self.parts = [(*where[id(e)], e, picks) if k != 'empty_marks' else (k, id(e), e, picks)
                      for k, _, e, picks in self.parts]
        self._kind, self._index, self._entry, _ = self.parts[0]

    def _children(self):
        return self.views

    def _handles(self):
        return [self.container, *self.views] if self.container is not None else self.views

    def set_label(self, label):
        name = '' if label is None else str(label)
        self._repack(self, dict(_label=name))

    def _pack(self, views, edited=None, attrs=None):
        # Build the proposed paths without publishing a half-edited handle to
        # a diagnostic callback. Picks and legend keys always use the real one.
        proposed = {}
        if edited is not None:
            proposed[edited] = copy(edited)
            proposed[edited].__dict__.update(attrs)

        primary = self if self.container is not None else views[0]
        pending = primary
        groups = {}
        for view in views:
            v = proposed.get(view, view)
            key_for_view = view if view is not primary and v._label else pending
            for kind, xy, opts, indices in v._paths():
                owner = None
                draws = _draws(xy, opts)
                if key_for_view is not None and draws:
                    owner, key_for_view = key_for_view, None
                    if owner is primary:
                        pending = None
                key = kind, tuple(opts.items())
                # A shared stroke can carry only one legend key. Unlabelled
                # runs can join it; distinct named runs need separate strokes.
                if key in groups and owner is not None:
                    previous = groups[key][0]
                    if previous is not None and proposed.get(previous, previous)._label:
                        key += (owner,)
                group = groups.setdefault(key, [None, []])
                if owner is not None:
                    group[0] = owner
                group[1].append((view, xy, indices, draws))
        if not groups:  # Keep a place in the log if only triplot's inactive handle remains.
            return [(['empty_marks', [], {}], [], None)]
        records = []
        probe = None
        for key, (owner, runs) in groups.items():
            kind, fields = key[:2]
            name = proposed.get(owner, owner)._label if owner is not None else ''
            opts = dict(fields, name=name, show_legend=owner is not None)
            pieces, picks = [], []
            offset = 0
            for view, xy, indices, draws in runs:
                if pieces and kind == "line":
                    pieces.append(np.full((1, 2), np.nan))
                    offset += 1
                picks.append((offset, view, indices, draws))
                pieces.append(xy)
                offset += len(xy)
            points = np.concatenate(pieces) if len(pieces) > 1 else pieces[0]
            # Check all changed styles before sending even the first edit.
            i = len(records)
            if i >= len(self.parts) or self.parts[i][0] != kind or self.parts[i][2][2] != opts:
                if probe is None:
                    probe = _validation_axes()
                getattr(probe, kind)([], [], **dict(opts, zorder=0))
            records.append(([kind, list(points.T), opts], picks, owner))
        return records

    def _pick(self, kind, index, vertex):
        picks = next(p for k, i, _, p in self.parts if k == kind and i == index)
        for offset, view, indices, _ in reversed(picks):
            if vertex >= offset:
                local = vertex - offset
                if indices is not None and local // 3 < len(indices):
                    local = int(indices[local // 3])
                return view, local
        return self.views[0], vertex

    def _check_parts(self, before):
        # Diagnostics can run user code that removes, relocates or edits this batch.
        self._check()
        parts, replay = before
        if self.parts is not parts or self.axes._replays != replay:
            raise ValueError('the artist changed during the edit')

    def _repack(self, edited=None, attrs=None, *, remove=None):
        self._check()
        views = [v for v in self.views if v is not remove]
        before = self.parts, self.axes._replays
        records = self._pack(views, edited, attrs)
        self._check_parts(before)
        ax = self.axes

        # A queued pick must never find a different handle at an old id.
        def stroke(kind, picks):
            return kind, tuple((offset, view) for offset, view, _, _ in picks)

        def publish():
            self._keys = {id(part[2]): owner for part, (_, _, owner) in zip(self.parts, records, strict=True)}
            self.views = views
            if edited is not None:
                edited.__dict__.update(attrs)
            ax._refresh_legends()
            ax.figure._changed()

        def regroup():
            # A diagnostic handler may have recorded calls between our entries.
            start = next(i for i, e in enumerate(ax._log) if e is self._entry)
            gone = {id(e) for _, _, e, _ in self.parts}
            ax._log[:] = [e for e in ax._log if id(e) not in gone]
            ax._log[start:start] = [e for e, _, _ in records]
            self.parts = [(e[0], None, e, picks) for e, picks, _ in records]
            ax._reindex(dict.fromkeys(ax._artists.values()))
            publish()

        old = [stroke(k, p) for k, _, _, p in self.parts]
        if remove is not None or old != [stroke(e[0], p) for e, p, _ in records]:
            _sextant._defer_messages(regroup)
        else:
            self._update(records)
            publish()

    def _update(self, records):
        # Keep entry identities (and hence core ids and zorder tracking) intact.
        ax = self.axes
        updated = []
        before = self.parts, ax._replays

        def restore(entry, setter, keys=None):
            # A nested edit may have moved this entry, replaced it entirely,
            # or committed new values. Restore only what is still recorded.
            if self._index is None:
                return
            for _, index, live, _ in self.parts:
                if live is entry:
                    if keys is None:
                        setter(index, *live[1])
                    else:
                        setter(index, **{k: live[2][k] for k in keys})
                    break

        # If a later colour fails, undo earlier commands in reverse and keep the old record.
        with ExitStack() as undo:
            for (kind, i, entry, _), ((_, args, opts), picks, _) in zip(self.parts, records, strict=True):
                _, old, current = entry
                if any(not np.array_equal(a, b, equal_nan=True) for a, b in zip(old, args, strict=True)):
                    set_data = getattr(ax.core, f'set_{kind}_data')
                    set_data(i, *args)
                    undo.callback(restore, entry, set_data)
                    self._check_parts(before)
                changes = {k: v for k, v in opts.items() if k != 'zorder' and v != current.get(k)}
                if changes:
                    set_options = getattr(ax.core, f'set_{kind}_options')
                    set_options(i, **changes)
                    undo.callback(restore, entry, set_options, changes)
                    self._check_parts(before)
                if opts.get('zorder') != current.get('zorder'):
                    old_z = current['zorder']
                    ax._zorders.set([entry], opts['zorder'])
                    self._check_parts(before)
                    undo.callback(ax._zorders.set, [entry], old_z)
                updated.append((kind, i, entry, picks))
            undo.pop_all()
        for (_, _, entry, _), (new, _, _) in zip(updated, records, strict=True):
            entry[1:] = new[1:]
        self.parts = updated


class _MarkView:
    """Style and lifetime of a single row, collection, or line in a batch."""

    def __init__(self, points, colors, style):
        self._points, self._colors, self._style = points, colors, style
        self._label = ''

    @property
    def axes(self):
        return self._batch.axes

    @property
    def figure(self):
        return self.axes.figure

    def _check(self):
        self._batch._check()
        if self not in self._batch.views:
            raise ValueError("this artist was removed from its axes")

    def remove(self):
        self._check()
        batch = self._batch
        if len(batch.views) == 1:
            batch.remove()
        else:
            batch._repack(remove=self)

    def _change(self, **attrs):
        self._check()
        self._batch._repack(self, attrs)

    def _set_options(self, **kw):
        self._change(_style={**self._style, **kw})

    def get_label(self):
        return self._label

    def set_label(self, label):
        name = '' if label is None else str(label)
        self._change(_label=name)

    def get_zorder(self):
        return self._style['zorder']

    def set_zorder(self, z):
        self._set_options(zorder=_finite_zorder(z))

    def get_visible(self):
        return self._style['visible']

    def set_visible(self, b):
        self._set_options(visible=bool(b))

    def get_color(self):
        return self._colors[0]

    def set_color(self, c):
        self._change(_colors=[self.axes._c0() if c is None else to_rgba(c)])

    def get_linewidth(self):
        return self._style['linewidth'] / PT

    def set_linewidth(self, lw):
        self._set_options(linewidth=float(lw) * PT)

    def set_linestyle(self, ls):
        self._set_options(linestyle=_linestyle(ls))

    def set_alpha(self, a):
        self._set_options(alpha=_mark_alpha(a))


class LineCollection(_MarkView):
    """A collection of two-endpoint segments, in input order, even across colours."""

    _file = "collections"
    _order = None  # sorted events map back to the positions the caller gave
    _groups = None  # nonempty violin samples map back to the original groups

    def _paths(self):
        if len(self._colors) not in (1, len(self._points)) or not self._colors:
            raise ValueError("colors must be one colour or one per segment")
        if self._groups is not None and not len(self._groups):
            # No real stroke or zorder rank, but the proposed style must still be valid.
            _validation_axes().line([], [], **dict(self._style, color=self._colors[0], zorder=0))
            return
        if len(self._colors) == 1:
            groups = {self._colors[0]: np.arange(len(self._points))}
        else:
            groups = {}
            for i, c in enumerate(self._colors):
                groups.setdefault(c, []).append(i)
        for color, indices in groups.items():
            paths = np.full((len(indices), 3, 2), np.nan)
            paths[:, :2] = self._points[indices]
            paths[~np.isfinite(paths[:, :2]).all(axis=(1, 2))] = np.nan
            if self._order is not None:
                indices = self._order[indices]
            if self._groups is not None:
                indices = self._groups[indices]
            yield 'line', paths.reshape(-1, 2)[:-1], dict(self._style, color=color), indices

    def get_segments(self):
        return list(self._points.copy())

    def set_segments(self, segments):
        points = _mark_array(segments).copy()
        if points.ndim and len(points) == 0:
            points = np.empty((0, 2, 2))
        if points.ndim != 3 or points.shape[1:] != (2, 2):
            raise ValueError("set_segments() needs two (x, y) endpoints per segment")
        self._change(_points=points, _order=None, _groups=None if len(points) else self._groups)

    def get_color(self):
        return np.array(self._colors)

    def set_color(self, c):
        self._change(_colors=_mark_colors(c, self.axes._c0()))

    get_colors = get_color
    set_colors = set_color
    set_linewidths = _MarkView.set_linewidth
    set_linestyles = _MarkView.set_linestyle


class EventCollection(LineCollection):
    """One eventplot row. A horizontal row has vertical strokes."""

    def __init__(self, positions, orientation, offset, length, color, style):
        self._orientation, self._offset, self._length = orientation, float(offset), float(length)
        points, self._order = self._events(positions)
        super().__init__(points, [color], style)

    def _events(self, positions):
        pos = _mark_array(positions).ravel()
        order = np.arange(len(pos))
        valid = order[np.isfinite(pos)]
        order[valid] = valid[np.argsort(pos[valid], kind='stable')]
        return self._strokes(pos[order], self._offset, self._length), order

    def _strokes(self, positions, offset, length):
        return _segments(not _mark_orientation(self._orientation), positions, offset + length / 2, offset - length / 2)

    def get_positions(self):
        return self._points[:, 0, int(self._orientation == 'vertical')].tolist()

    def set_positions(self, positions):
        points, order = self._events(positions)
        self._change(_points=points, _order=order)

    def add_positions(self, positions):
        old = np.asarray(self.get_positions())
        if self._order is not None:
            old = old[np.argsort(self._order)]
        self.set_positions(np.concatenate((old, _mark_array(positions).ravel())))

    def get_orientation(self):
        return self._orientation

    def set_orientation(self, orientation):
        _mark_orientation(orientation)
        self._check()
        if orientation != self._orientation:
            self._change(_orientation=orientation, _points=self._points[:, :, ::-1])

    def get_lineoffset(self):
        return self._offset

    def set_lineoffset(self, offset):
        offset = _mark_scalar(offset)
        points = self._strokes(np.asarray(self.get_positions()), offset, self._length)
        self._change(_offset=offset, _points=points)

    def get_linelength(self):
        return self._length

    def set_linelength(self, length):
        length = _mark_scalar(length)
        points = self._strokes(np.asarray(self.get_positions()), self._offset, length)
        self._change(_length=length, _points=points)

    get_color = _MarkView.get_color


class _MarkLine(_MarkView, Line2D):
    """A Line2D whose stroke can share a core line with a collection (stem)."""

    _file = "lines"

    def __init__(self, x, y, color, style, marker=None, size=6, face=None):
        super().__init__(np.column_stack((x, y)), [color], style)
        self._marker, self._size, self._face = _marker(marker), size, face

    def _paths(self):
        valid = np.isfinite(self._points).all(axis=1)
        if self._style['linestyle'] != 'none':
            # A lone endpoint next to a gap is not a segment and sets no limit.
            linked = np.zeros_like(valid)
            linked[1:] = valid[:-1]
            linked[:-1] |= valid[1:]
            stroke = np.where((valid & linked)[:, None], self._points, np.nan)
            yield 'line', stroke, dict(self._style, color=self.get_color()), None
        if self._marker not in (None, 'none'):
            opts = {k: self._style[k] for k in ('alpha', 'zorder', 'visible')}
            hollow = self._face == to_rgba('none')
            color = self.get_color() if hollow or self._face is None else self._face
            opts.update(color=color, marker=self._marker, size=self._size * PT, filled=not hollow,
                        edge_linewidth=PT if hollow else 0.0)
            yield 'scatter', np.where(valid[:, None], self._points, np.nan), opts, None

    def get_data(self):
        return tuple(self._points.T.copy())

    def set_data(self, *args):
        x, y = args if len(args) == 2 else args[0]
        self._change(_points=np.column_stack((_mark_array(x).ravel(), _mark_array(y).ravel())))

    def get_drawstyle(self):
        return self._style['drawstyle']

    def set_drawstyle(self, ds):
        style = _drawstyle(ds)
        if self._style['linestyle'] == 'none':
            # No stroke for _pack to validate until the line is turned on.
            _validation_axes().line([], [], drawstyle=style)
        self._set_options(drawstyle=style)

    set_ds = set_drawstyle

    def set_marker(self, marker):
        self._change(_marker=_marker(marker))

    def set_markersize(self, size):
        self._change(_size=float(size))

    def set_markerfacecolor(self, color):
        self._change(_face=to_rgba(color))

    set_mfc = set_markerfacecolor


class _SpyLine(_MarkLine):
    def _paths(self):
        for kind, points, opts, picks in super()._paths():
            if len(points):
                yield kind, points, opts, picks
            else:  # Validate edits even when no points need a stroke or a zorder rank.
                getattr(_validation_axes(), kind)([], [], **dict(opts, zorder=0))


class StemContainer(NamedTuple):
    """The three independently editable parts of a stem plot."""

    markerline: Line2D
    stemlines: LineCollection
    baseline: Line2D

    def get_label(self):
        return self.stemlines._batch.get_label()

    def set_label(self, label):
        self.stemlines._batch.set_label(label)

    def remove(self):
        self.stemlines._batch.remove()


def _keep_point_sizes(entry, n):
    """A new point count drops per-point sizes, as sextant's (x, y) setters do."""
    sizes = entry[2].get("sizes")
    if sizes is not None and np.size(sizes) != n:
        del entry[2]["sizes"]


class PathCollection(_Artist):
    """ax.scatter()'s return."""

    def get_offsets(self):
        core = self.axes.core
        d = core.scatter_data(self._index) if self._kind == "scatter" else core.scatter_z_data(self._index)
        return np.column_stack([d.x, d.y])

    def set_offsets(self, xy):
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        _keep_point_sizes(self._entry, len(xy))
        if self._kind == "scatter":
            self._set_args("set_scatter_data", xy[:, 0], xy[:, 1])
        else:
            z = self.axes.core.scatter_z_data(self._index).z
            self._set_args("set_scatter_z_data", xy[:, 0], xy[:, 1], z)

    def get_array(self):
        return self.axes.core.scatter_z_data(self._index).z if self._kind == "scatter_z" else None

    def get_sizes(self):
        """Marker areas in points^2, matplotlib's unit: one per point, or one value."""
        sizes = self._entry[2].get("sizes")
        if sizes is None:
            return np.array([(self._entry[2]["size"] / PT) ** 2])
        return (np.asarray(sizes, dtype=float) / PT) ** 2

    def set_sizes(self, sizes):
        n = len(self.get_offsets())
        self._entry[2].pop("sizes", None)
        self._set_options(**Axes._marker_size(sizes, n))

    def set_array(self, values):
        d = self.axes.core.scatter_z_data(self._index)
        self._set_args("set_scatter_z_data", d.x, d.y, _vec(values))

    def set_clim(self, vmin=None, vmax=None):
        if isinstance(vmin, (tuple, list)):
            vmin, vmax = vmin
        self._set_options(vmin=vmin, vmax=vmax)

    def set_cmap(self, cmap):
        self._set_options(cmap=_known_cmap(cmap))


class AxesImage(_Artist):
    """ax.imshow()/pcolormesh()'s return."""

    def __init__(self, axes, kind, index, entry, label=None, alpha=None):
        super().__init__(axes, kind, index, entry, label)
        self._alpha = alpha

    def _pick_index(self, event):
        # Core indices are x, y. Flatten in pyplot's y, x order using the width
        # as drawn, even if the image was resized before dispatch.
        return event.pick_col * event.pick_rows + event.pick_row

    def get_array(self):
        self._check()
        return self.axes.core.heatmap_data(self._index).data.swapaxes(0, 1)

    @_deferred
    def set_data(self, a):
        self._check()
        if self._entry[0] == "hist2d":
            raise NotImplementedError("set_data(): a hist2d image is counted from its points; call hist2d again")
        arr = _field_array(a) if self._entry[0] == 'heatmap' else np.asarray(a)
        if arr.ndim not in (2, 3) or (arr.ndim == 3 and arr.shape[2] not in (3, 4)):
            raise ValueError("set_data(): data is (rows, cols) or (rows, cols, 3 or 4)")
        # All setters use x slowest; only imshow_rgb takes image order on replay.
        pixels = _rgba_image(arr, self._alpha) if arr.ndim == 3 else arr
        grid = pixels.swapaxes(0, 1)
        self._check()
        d = self.axes.core.heatmap_data(self._index)
        # The labels belong to the recorded grid (image order for imshow_rgb), which a panel
        # edit may have resized in the core without the record knowing.
        rec = np.asarray(self._entry[1][0])
        rec_shape = rec.shape[1::-1] if self._entry[0] == "imshow_rgb" else rec.shape[:2]
        resized = grid.shape[:2] != d.data.shape[:2] or (rec.ndim >= 2 and grid.shape[:2] != rec_shape)
        # Owned: the record must not follow the caller's array (_rgba_image already copied).
        d.data = grid if arr.ndim == 3 else np.array(grid, dtype=float)
        self.axes.core.set_heatmap_data(self._index, d)
        if resized:
            self._entry[2].pop("hint_labels", None)
        if self._entry[0] == "imshow_rgb":  # bytes stay bytes unless alpha was folded in
            self._entry[1][0] = arr.copy() if arr.dtype == np.uint8 and self._alpha is None else pixels
        else:
            self._entry[1][0] = d.data
        self.axes.figure._changed()

    def set_clim(self, vmin=None, vmax=None):
        if isinstance(vmin, (tuple, list)):
            vmin, vmax = vmin
        self._set_options(**{k: float(v) for k, v in [('vmin', vmin), ('vmax', vmax)] if v is not None})

    def set_cmap(self, cmap):
        self._set_options(cmap=_known_cmap(cmap))

    def get_extent(self):
        self._check()
        d = self.axes.core.heatmap_data(self._index)
        return (*d.xrange, *d.yrange)


class PolyQuadMesh(AxesImage):
    """pcolor's collection: scalar values, one per cell of a fixed grid."""

    _file = 'collections'

    def set_array(self, a):
        self._check()
        values = _field_array(a)
        shape = self._entry[1][0].shape[::-1]
        if values.shape == (math.prod(shape),):
            values = values.reshape(shape)
        if values.shape != shape:
            raise ValueError(f'pcolor(): expected one value per cell, shape {shape}')
        super().set_data(values)

    set_data = set_array


class ContourSet(_Artist):
    """ax.contour()/contourf()'s return."""

    @property
    def levels(self):
        return self.axes.core.contour_data(self._index).levels

    @property
    def filled(self):
        return bool(self.axes.core.contour_data(self._index).filled)

    def get_array(self):
        return self.levels

    def set_clim(self, vmin=None, vmax=None):
        if isinstance(vmin, (tuple, list)):
            vmin, vmax = vmin
        self._set_options(vmin=vmin, vmax=vmax)

    def set_cmap(self, cmap):
        self._set_options(cmap=_known_cmap(cmap))


class TriMesh(AxesImage):
    """ax.tripcolor()'s return."""

    def get_array(self):
        return self.axes.core.heatmap_tri_data(self._index).values

    def set_array(self, a):
        d = self.axes.core.heatmap_tri_data(self._index)
        self._set_args("set_heatmap_tri_data", d.x, d.y, np.asarray(a, dtype=float))

    set_data = set_array

    def get_extent(self):
        raise AttributeError("a tripcolor has no extent")


class _HexBin(TriMesh):
    """One scalar and offset per six-vertex cell, not per triangle vertex."""

    _file = "collections"

    def _mesh(self):
        self._check()
        if self._kind == "empty_hexbin":
            return None
        d = self.axes.core.heatmap_tri_data(self._index)
        if len(d.x) % 6 or len(d.tri) != 4 * (len(d.x) // 6):
            raise ValueError("hexbin(): the core mesh no longer has six vertices per hexagon")
        return d

    def get_array(self):
        d = self._mesh()
        return np.empty(0) if d is None else d.values[::6].copy()

    def get_offsets(self):
        d = self._mesh()
        if d is None:
            return np.empty((0, 2))
        # Top and bottom share the centre's x. Halve before adding to avoid overflow.
        return np.column_stack((d.x[2::6], 0.5 * d.y[2::6] + 0.5 * d.y[5::6]))

    def set_array(self, a):
        values = np.ma.asarray(a, dtype=float).filled(np.nan)  # may run the caller's code: read the mesh after it
        d = self._mesh()
        if values.shape != (0 if d is None else len(d.x) // 6,):
            raise ValueError("hexbin(): set_array needs one value per drawn hexagon")
        if d is None:
            return
        d.values = np.repeat(values, 6)
        self.axes.core.set_heatmap_tri_data(self._index, d)
        self._record_mesh()

    set_data = set_array

    def _pick_index(self, e):
        # The core names a triangle; its vertices say the hexagon in any triangle order.
        tri = self.axes.core.heatmap_tri_data(self._index).tri
        return int(tri[e.pick_index][0]) // 6 if e.pick_index < len(tri) else e.pick_index // 4

    def _record_mesh(self):
        # After an edit replay the actual mesh, not the points that were counted.
        # Keep its resolved limits, core-side geometry edits and pyplot's float zorder.
        # Read it here: a message handler can run during the edit and change it.
        self._check()
        d = self.axes.core.heatmap_tri_data(self._index)
        opts = self.axes.core.heatmap_tri_options(self._index)
        opts["zorder"] = self.get_zorder()
        # The panel can leave a norm that does not fit its limits: drawn linear, but refused by a new call.
        try:
            probe = _sextant.Figure().add_subplot(1, 1, 1)
            probe.heatmap_tri([0, 1, 0], [0, 0, 1], [1, 1, 1], [[0, 1, 2]], **dict(opts, name="", zorder=0, hint_labels=[]))
        except ValueError:
            opts["norm"] = "linear"
        self._entry[:] = ["heatmap_tri", [d.x, d.y, d.values, d.tri], opts]
        self.axes.figure._changed()

    def _set_options(self, **kw):
        if "cmap" in kw:
            kw["cmap"] = _cmap_name(kw["cmap"])  # may run the caller's code: read the mesh after it
        d = self._mesh()
        if d is None:
            # No object to validate on. Don't commit a bad option to the replay log.
            scratch = _sextant.Figure().add_subplot(1, 1, 1)
            opts = {**self._entry[2], **kw, "zorder": 0}
            _sextant.hist_hex(scratch, *self._entry[1], **opts)
            self._entry[2].update(kw)
        else:
            self.axes.core.set_heatmap_tri_options(self._index, **kw)
            self._record_mesh()

    def set_clim(self, vmin=None, vmax=None):
        if isinstance(vmin, (tuple, list)):
            vmin, vmax = vmin
        self._set_options(**{k: float(v) for k, v in (("vmin", vmin), ("vmax", vmax)) if v is not None})

    # mincnt can leave a collection in the log with no corresponding core object.
    def _relocate(self, where):
        if self._kind != "empty_hexbin":
            super()._relocate(where)

    def set_visible(self, b):
        if self._kind == "empty_hexbin":
            self._check()
            self._entry[2]["visible"] = bool(b)
        else:
            super().set_visible(b)
            self._record_mesh()

    def set_zorder(self, z):
        if self._kind == "empty_hexbin":
            self._check()
            self._entry[2]["zorder"] = _finite_zorder(z)
        else:
            super().set_zorder(z)
            self._record_mesh()


class Quiver3D(_Artist):
    """Axes3D.quiver()'s return: the arrows' anchors and vectors."""

    def _data(self):
        return self.axes.core.quiver3d_data(self._index)

    def get_segments(self):
        d = self._data()
        amp = self._entry[2].get("amp", 1.0)
        a = np.column_stack([d.x, d.y, d.z])
        b = a + amp * np.column_stack([d.u, d.v, d.w])
        return np.stack([a, b], axis=1)

    def set_UVC(self, U, V, W):
        d = self._data()
        self._set_args("set_quiver3d_data", d.x, d.y, d.z, _vec(U), _vec(V), _vec(W))


def _bar_array(values):
    a = np.array(_mark_array(_sample_input(values)), copy=True)
    a[~np.isfinite(a)] = np.nan
    return a


def _bar_heights(values):
    # The core stores doubles. Keep the input kind for integer-only formats
    # and callables even after the data have been read back from the core.
    values = np.asanyarray(_sample_input(values))
    if values.dtype.kind in 'iu':
        if np.ma.is_masked(values):
            # Keep exact integers alongside NaN gaps; converting to float loses both
            # the integer format and potentially the low bits of large values.
            return values.astype(object).filled(np.nan)
        return np.array(values, copy=True)
    return _bar_array(values)


def _bar_palette(colors, *, edge=False):
    palette = _mark_colors(colors, None)
    if not palette:
        raise ValueError('expected at least one color')
    for c in palette:  # even a trailing color not used by this many bars
        if isinstance(c, str) and not (edge and c == 'face'):
            _validation_axes().line([], [], color=c)
        elif isinstance(c, tuple) and not all(0 <= channel <= 1 for channel in c):
            raise ValueError('color components must be between 0 and 1')
    return palette


def _bar_styles(kw, *, collection=False):
    """One outline per series. Only grouped bars can cycle through outlines."""
    edges = _bar_palette(_pop(kw, 'edgecolor', 'edgecolors', 'ec'), edge=True)
    widths = _pop(kw, 'linewidth', 'linewidths', 'lw')
    widths = [None] if widths is None else _bar_array(widths).ravel().tolist()
    styles = _pop(kw, 'linestyle', 'linestyles', 'ls', default='solid')
    styles = [styles] if isinstance(styles, str) else list(styles)
    if not widths or not styles:
        raise ValueError('expected at least one linewidth and linestyle')
    if collection and (len(edges) != 1 or len(widths) != 1):
        raise ValueError('broken_barh(): one edgecolor and linewidth per collection')
    if any(s not in ('solid', '-') for s in styles):
        raise ValueError('only solid bar outlines are supported')
    return edges, widths


def _bar_outline(edges, widths, i, face):
    edge, width = edges[i % len(edges)], widths[i % len(widths)]
    if edge is None:
        edge = to_rgba('none')
    return dict(edgecolor=face if edge == 'face' else edge, linewidth=(1 if width is None else width) * PT)


class _GroupedBarReturn:
    def __init__(self, bars):
        self.bar_containers = bars

    @_deferred
    def remove(self):
        for bar in self.bar_containers:
            bar._check()
        for bar in self.bar_containers:
            bar.remove()


class BarContainer(_Artist):
    """ax.bar()/barh()/bar3d()/hist()'s bars, or one series of a grouped bar plot."""

    _empty_zorder = None  # empty series take no rank in the axes' zorder map

    def _handles(self):
        return [self] if self._entry[2].get('show_legend', True) else []

    def _children(self):
        return [self]

    def get_zorder(self):
        return super().get_zorder() if self._empty_zorder is None else self._empty_zorder

    def set_zorder(self, z):
        if self._empty_zorder is None:
            return super().set_zorder(z)
        self._check()
        self._empty_zorder = _finite_zorder(z)

    @property
    def orientation(self):
        self._check()
        return self._entry[2].get('orientation', 'vertical')

    def _bar3d_order(self, data):
        # A grid resized through the core no longer has the original input order.
        shape, order = self._grid_order
        return order if data.heights.shape == shape else slice(None)

    @property
    def datavalues(self):
        self._check()
        if self._kind == "bar3d":
            data = self.axes.core.bar3d_data(self._index)
            return data.heights.ravel()[self._bar3d_order(data)]
        return self.axes.core.bar_data(self._index).height

    def set_heights(self, heights):
        """Replace heights without moving the bars. For bar3d use the original dz order."""
        self._check()
        core, opts = self.axes.core, self._entry[2]
        if self._kind == "bar3d":
            data = core.bar3d_data(self._index)
            order = self._bar3d_order(data)
            grid = np.empty(data.heights.shape)
            grid.ravel()[order] = np.broadcast_to(np.asarray(heights, dtype=float), (grid.size,))
            args = [data.orient, data.u, data.v, grid]
            core.set_bar3d_data(self._index, *args, bottoms=data.bottoms)
            self._entry[1] = args
            opts["bottoms"] = data.bottoms
            self._grid_order = grid.shape, order
            self.axes.figure._changed()
            return
        h = _bar_heights(heights).ravel()
        x = core.bar_data(self._index).x
        hist = self._entry[0] == "hist"
        resized = len(x) != (self._entry[1][1] if hist else len(self._entry[1][0]))
        self._set_args("set_bar_data", x, h)
        if hist:  # The edited heights replace the binning call, including its resolved one-bin width.
            self._entry[0] = "bar"
            for key in ("density", "cumulative", "range", "edges", "weights"):
                opts.pop(key, None)
            opts["width"] = core.bar_options(self._index)["width"]
        # set_bar_data() or Data panel edits can resize the series. Record the current bars.
        if resized:
            err = core.bar_errorbar(self._index) if "err" in opts else None
            opts.pop("err", None)
            if err is not None and err.any():
                opts["err"] = err
            opts.pop("hint_labels", None)
            if hasattr(core, "bar_options"):  # (a polar axes reads no options back)
                opts["hint_labels"] = core.bar_options(self._index)["hint_labels"]
        d = core.bar_data(self._index)
        for key in ("bottom", "widths", "colors"):
            v = getattr(d, key)
            if v is None:
                opts.pop(key, None)
            else:
                opts[key] = [tuple(c) for c in v.tolist()] if key == "colors" else v


class PolyCollection(BarContainer):
    """The rectangles of broken_barh, in input order, as one bar series."""

    _file = 'collections'
    _edge_follows_face = False

    def get_facecolors(self):
        self._check()
        opts = self._entry[2]
        return np.array(opts['colors'] or [opts['color']])

    get_facecolor = get_facecolors

    def _recolor(self, color, outline):
        palette = _bar_palette(color)
        n = len(self.datavalues)
        if outline and len(palette) > 1:
            raise ValueError('one edgecolor per collection is supported')
        opts = dict(color=palette[0], colors=[palette[i % len(palette)] for i in range(n)])
        if outline:
            opts['edgecolor'] = palette[0]
        self._set_options(**opts)

    def set_facecolor(self, c):
        self._recolor(c, self._edge_follows_face)

    set_facecolors = set_facecolor

    def set_color(self, c):
        self._recolor(c, True)
        self._edge_follows_face = False

    def set_edgecolor(self, c):
        follows = isinstance(c, str) and c == 'face'
        if follows:
            faces = self.get_facecolors()
            if not np.all(faces == faces[0]):
                raise ValueError('one edgecolor per collection is supported')
            c = faces[0]
        self._set_options(edgecolor=to_rgba(c))
        self._edge_follows_face = follows

    set_edgecolors = set_edgecolor

    def set_linewidth(self, width):
        self._set_options(linewidth=float(width) * PT)

    set_linewidths = set_linewidth

    def set_alpha(self, a):
        self._set_options(alpha=_mark_alpha(a))


class _IndicatorEntry(list):
    """Remember the native id across replays and structural removals."""


class InsetIndicator(_Artist):
    """One outline and its two connectors, owned by the parent axes."""

    def _check(self):
        self.axes._sync_indicators()
        super()._check()

    def _record_options(self, **kw):
        self._check()
        # Validate the stroke before clearing the real axes for replay.
        probe = _validation_axes()
        probe.indicate_inset_zoom(probe.inset_axes((0, 0, 1, 1)), **dict(self._entry[2], **kw))
        super()._record_options(**kw)

    def get_color(self):
        return self._entry[2]['color']

    def set_color(self, c):
        self._set_options(color=to_rgba(c))

    set_edgecolor = set_color

    def set_linewidth(self, lw):
        self._set_options(linewidth=float(lw) * PT)

    def set_linestyle(self, ls):
        self._set_options(linestyle=_linestyle(ls))

    def set_alpha(self, a):
        self._set_options(alpha=1.0 if a is None else float(a))

    def set_label(self, label):
        self._check()
        self._label = label

    def set_zorder(self, z):
        raise NotImplementedError('inset indicators draw above the data')


class RefLine(_Artist):
    """axhline()/axvline()'s return (a Line2D in matplotlib). Along the line its data
    are the ends as fractions of the frame (xmin/xmax or ymin/ymax); across it, the
    value twice."""

    def _horizontal(self):
        return self._entry[2]["orientation"] == "horizontal"

    def _ends(self):
        return [self._entry[2]["from_"], self._entry[2]["to"]]

    def _value(self):
        return self.axes.core.axline_data(self._index).value

    def get_xdata(self):
        return self._ends() if self._horizontal() else [self._value()] * 2

    def get_ydata(self):
        return [self._value()] * 2 if self._horizontal() else self._ends()

    def _set(self, across, data):
        d = np.ravel(np.asarray(data, dtype=float))
        if across:
            self._set_args("set_axline_data", float(d[0]))
        else:
            self._set_options(from_=float(d[0]), to=float(d[-1]))

    def set_xdata(self, x):
        self._set(not self._horizontal(), x)

    def set_ydata(self, y):
        self._set(self._horizontal(), y)

    def get_color(self):
        return self._entry[2].get("color")

    def set_color(self, c):
        self._set_options(color=to_rgba(c))

    def set_linewidth(self, lw):
        self._set_options(linewidth=lw * PT)

    def set_linestyle(self, ls):
        self._set_options(linestyle=_linestyle(ls))

    def set_alpha(self, a):
        self._set_options(alpha=1.0 if a is None else float(a))


class AxLine(RefLine):
    """axline()'s return for a point and a slope or two points (matplotlib's AxLine): get/set_xy1,
    get/set_xy2 (two points) and get/set_slope (a slope), in data coordinates, over RefLine's style
    setters. It has no finite data."""

    def _no_data(self, *args):
        raise NotImplementedError("an axline has no finite data: use get_xy1(), get_xy2() or get_slope()")

    get_xdata = get_ydata = set_xdata = set_ydata = _no_data

    def _data(self):
        return self.axes.core.axline_data(self._index)

    def get_xy1(self):
        d = self._data()
        return d.x, d.y

    def get_xy2(self):
        d = self._data()
        return (d.x2, d.y2) if d.mode == "two_points" else None

    def get_slope(self):
        d = self._data()
        if d.mode == "point_slope":
            return d.slope
        return (d.y2 - d.y) / (d.x2 - d.x) if d.x2 != d.x else math.inf

    def _edit(self, mode, put):
        """Change the recorded call's numbers and replay; `mode` is the only form `put` fits."""
        self._check()
        if self._data().mode != mode:
            other = "slope" if mode == "two_points" else "xy2"
            raise ValueError(f"Cannot set this value while '{other}' is set; they differ but their "
                             "functionalities overlap")
        put(self._entry[1], self._entry[2])
        self.axes._rebuild()

    def set_xy1(self, x, y):
        self._check()
        self._entry[1][:2] = [float(x), float(y)]
        self.axes._rebuild()

    def set_xy2(self, x, y):
        self._edit("two_points", lambda args, kw: args.__setitem__(slice(2, 4), [float(x), float(y)]))

    def set_slope(self, slope):
        self._edit("point_slope", lambda args, kw: kw.update(slope=float(slope)))


class _Painted:
    """The colour setters of the filled artists whose options are a face, an outline and an alpha
    (Span, the patches)."""

    def get_facecolor(self):
        return self._entry[2].get("color")

    def set_facecolor(self, c):
        self._set_options(color=to_rgba(c))

    set_color = set_facecolor

    def set_edgecolor(self, c):
        opts = {"edgecolor": to_rgba(c)}
        if "linewidth" not in self._entry[2]:
            opts["linewidth"] = PT
        self._set_options(**opts)

    def set_linewidth(self, lw):
        self._set_options(linewidth=float(lw) * PT)

    def set_linestyle(self, ls):
        self._set_options(linestyle=_linestyle(ls))

    def set_alpha(self, a):
        self._set_options(alpha=1.0 if a is None else float(a))


class Span(_Painted, _Artist):
    """axhspan()/axvspan()'s return (a Rectangle in matplotlib): its colors, alpha and
    outline; get_span()/set_span() (not matplotlib) read and move its two ends."""

    def get_span(self):
        d = self.axes.core.axspan_data(self._index)
        return d.lo, d.hi

    def set_span(self, lo, hi):
        self._set_args("set_axspan_data", float(lo), float(hi))


class FillBetweenPolyCollection(_Artist):
    """fill_between()/fill_betweenx()'s return: its curves (set_data, as matplotlib
    3.10's), colours, outline and alpha."""

    def __init__(self, axes, kind, index, entry, label, linewidth=PT):
        super().__init__(axes, kind, index, entry, label)
        self._linewidth = linewidth  # the outline's, in px, whenever there is one

    def get_data(self):
        """Not matplotlib: (t, f1, f2), the run coordinate and the two curves."""
        d = self.axes.core.fill_data(self._index)
        return d.x, d.y1, d.y2

    def set_data(self, t, f1, f2, *, where=None):
        t = _vec(t)
        f1 = np.broadcast_to(np.asarray(f1, dtype=float), t.shape).astype(float)
        f2 = np.broadcast_to(np.asarray(f2, dtype=float), t.shape).astype(float)
        exclude = _exclude(where, len(t), "set_data")
        self.axes.core.set_fill_data(self._index, _sextant.FillData(t, f1, f2, exclude))
        self._entry[1][:3] = [t, f1, f2]
        self._entry[2].pop("exclude", None)
        if exclude is not None:
            self._entry[2]["exclude"] = exclude
        self.axes.figure._changed()

    def get_facecolor(self):
        return self._entry[2].get("color")

    def set_facecolor(self, c):
        self._set_options(color=to_rgba(c))

    def set_color(self, c):
        """Face and outline, as matplotlib's."""
        self._set_edge(c, face=True)

    def get_edgecolor(self):
        return self._entry[2].get("edgecolor") if self._entry[2].get("linewidth") else None

    def set_edgecolor(self, c):
        self._set_edge(c, face=False)

    def _set_edge(self, c, face):
        rgba = to_rgba(c)
        kw = {'color': rgba} if face else {}
        if c is None or (isinstance(c, str) and c.lower() == 'none'):
            self._record_options(**kw)
            self._entry[2].pop('edgecolor', None)
            self._entry[2].pop('linewidth', None)
            self.axes._rebuild()
        else:
            self._set_options(**kw, edgecolor=rgba, linewidth=self._linewidth)

    def set_linewidth(self, lw):
        self._linewidth = float(lw) * PT
        if "edgecolor" in self._entry[2]:
            self._set_options(linewidth=self._linewidth)

    def set_linestyle(self, ls):
        self._set_options(linestyle=_linestyle(ls))

    def set_alpha(self, a):
        self._set_options(alpha=1.0 if a is None else float(a))  # the outline fades too


class StairData(NamedTuple):
    values: np.ndarray
    edges: np.ndarray
    baseline: np.ndarray | None


def _stair_data(values, edges, baseline):
    values = _mark_array(values).copy()
    edges = np.arange(values.size + 1, dtype=float) if edges is None else _mark_array(edges).copy()
    if values.ndim != 1 or edges.shape != (len(values) + 1,):
        raise ValueError("stairs(): need one more edge than values")
    if baseline is not None:
        baseline = _mark_array(baseline).copy()
        if baseline.ndim and baseline.shape != values.shape:
            raise ValueError("stairs(): baseline must be scalar or as long as values")
    return StairData(values, edges, baseline)


def _stair_paths(data, vertical, fill):
    values, edges, base = data
    good = np.isfinite(values) & np.isfinite(edges[:-1]) & np.isfinite(edges[1:])
    if base is not None:
        good &= np.isfinite(base)
    if fill:
        if base is None:
            raise ValueError("stairs(): fill=True needs a baseline")
        paths = np.repeat(edges, 2)[1:-1], np.repeat(values, 2), np.repeat(np.broadcast_to(base, values.shape), 2)
        missing = np.repeat(~good, 2)
        for path in paths:
            path[missing] = np.nan
        return paths, np.arange(len(missing)) // 2
    # Return to the baseline at each gap, not just the ends of the full array.
    xs, ys, bins = [], [], []
    for lo, hi in np.flatnonzero(np.diff(good, prepend=False, append=False)).reshape(-1, 2):
        indices = np.repeat(np.arange(lo, hi), 2)
        x, y = np.repeat(edges[lo:hi + 1], 2), values[indices]
        if base is None:
            x = x[1:-1]
        elif base.ndim == 0:
            y = np.r_[base, y, base]
            indices = np.r_[lo, indices, hi - 1]
        else:
            bottom = base[indices[::-1]]
            x, y = np.r_[x, x[-2:0:-1]], np.r_[bottom[-1], y, bottom[0], bottom]
            indices = np.r_[lo, indices, hi - 1, indices[::-1]]
        if xs:
            xs.append([np.nan])
            ys.append([np.nan])
            bins.append([-1])
        xs.append(x)
        ys.append(y)
        bins.append(indices)
    x, y, picks = (np.concatenate(parts) if parts else np.empty(0) for parts in (xs, ys, bins))
    return ((x, y) if vertical else (y, x)), picks


class StepPatch(FillBetweenPolyCollection):
    """A stairs outline (line) or filled band, edited in terms of the original bins."""

    _file = "patches"

    def __init__(self, axes, kind, index, entry, label, data, orientation, picks):
        super().__init__(axes, kind, index, entry, label, entry[2]['linewidth'])
        self._data, self.orientation, self._picks = data, orientation, picks

    def get_data(self):
        return StairData(*(None if a is None else a.copy() for a in self._data))

    def set_data(self, values=None, edges=None, baseline=None):
        self._check()
        if values is None and edges is None and baseline is None:
            raise ValueError("set_data(): give values, edges or baseline")
        data = _stair_data(*(old if new is None else new for old, new in zip(
            self._data, (values, edges, baseline), strict=True)))
        args, picks = _stair_paths(data, _mark_orientation(self.orientation), self._kind == 'fill')
        self._set_args(f'set_{self._kind}_data', *args)
        self._data, self._picks = data, picks

    def get_edgecolor(self):
        return self._entry[2].get('edgecolor' if self._kind == 'fill' else 'color')

    def set_edgecolor(self, c):
        self._set_options(**{'edgecolor' if self._kind == 'fill' else 'color': to_rgba(c)})

    def get_facecolor(self):
        return super().get_facecolor() if self._kind == 'fill' else to_rgba('none')

    def set_facecolor(self, c):
        if self._kind != 'fill':
            raise ValueError("stairs(): a face colour needs fill=True")
        super().set_facecolor(c)

    def set_color(self, c):
        rgba = to_rgba(c)
        if self._kind == 'fill':
            self._set_options(color=rgba, edgecolor=rgba)
        else:
            self._set_options(color=rgba)

    def set_linewidth(self, lw):
        self._set_options(linewidth=float(lw) * PT)


def _polygon_columns(values, method='fill'):
    a = np.asarray(_mark_array(_sample_input(values)))
    if method == 'plot' and a.ndim == 0:
        a = a.reshape(1)
    if a.ndim not in (1, 2):
        raise ValueError(f'{method}(): expected one- or two-dimensional coordinates')
    return a[:, None] if a.ndim == 1 else a


def _polygon_style(kw, *, arrow=False):
    # Convert shared properties before splitting columns or drawing the first polygon.
    color = to_rgba(_pop(kw, 'color', 'c'))
    face = to_rgba(_pop(kw, 'facecolor', 'fc'))
    edge = _pop(kw, 'edgecolor', 'ec')
    if color is not None:
        kw['color'] = edge = color
    elif face is not None:
        kw['facecolor'] = face
    if edge is None and arrow:
        edge = 'k'
    if edge is not None:
        kw['edgecolor'] = to_rgba(edge)
    if kw.get('label') is not None:
        kw['label'] = str(kw['label'])
    if kw.get('alpha') is not None:
        kw['alpha'] = _mark_alpha(kw['alpha'])
    lw = _pop(kw, 'linewidth', 'lw')
    if lw is not None:
        kw['linewidth'] = float(lw)
    if 'visible' in kw:
        kw['visible'] = bool(kw['visible'])
    return kw


def _patch_opts(kw):
    """A patch's keywords as the core shape call's options (the colour unset when none is given:
    add_patch() takes the axes' C0, as matplotlib's patch.facecolor)."""
    transform = kw.pop("transform", None)
    if transform is not None and getattr(transform, "coords", None) != "data":
        raise NotImplementedError("patches are in data coordinates (transform= is not mapped)")
    if not kw.pop("fill", True):
        raise NotImplementedError("fill=False: sextant shapes always fill")
    if kw.pop("hatch", None) is not None:
        raise ValueError("sextant draws no hatching")
    zorder = kw.pop("zorder", None)
    _drop_ignored(kw)
    color = _pop(kw, "color", "c")
    face = _pop(kw, "facecolor", "fc", default=color)
    edge = _pop(kw, "edgecolor", "ec")
    lw = _pop(kw, "linewidth", "lw")
    ls = _linestyle(_pop(kw, "linestyle", "ls"))
    alpha = kw.pop("alpha", None)
    label = kw.pop("label", None)
    opts = dict(kw)
    if face is not None:
        opts["color"] = to_rgba(face)
    if alpha is not None:
        opts["alpha"] = float(alpha)
    # An outline only when one is asked for: matplotlib's default edge is invisible.
    if edge is not None and not (isinstance(edge, str) and edge.lower() in ("none", "face")):
        opts.update(edgecolor=to_rgba(edge), linewidth=(1.0 if lw is None else float(lw)) * PT)
    else:
        if lw is not None:
            opts["linewidth"] = float(lw) * PT
        if color is None or (isinstance(edge, str) and edge.lower() == "none"):
            opts["edgecolor"] = to_rgba("none")  # set_linewidth alone must not reveal an edge.
    if ls is not None:
        opts["linestyle"] = ls
    if zorder is not None:
        opts["zorder"] = _finite_zorder(zorder)
    if label is not None:
        opts["name"] = str(label)
    return opts, label


class _Patch(_Painted, _Artist):
    """Circle, Wedge and Polygon: built with their numbers and style, drawn once ax.add_patch()
    has them. Before that the setters just edit what will be drawn; after, they replay the
    axes' calls like any artist's."""

    def __init__(self, kind, args, kw):
        opts, label = _patch_opts(kw)
        self.axes = self._index = None
        self._kind, self._label = kind, label
        self._entry = [kind, args, opts]

    def _add_to(self, axes):
        method, args, opts = self._entry
        opts.setdefault("color", axes._c0())
        index, self._entry = axes._add(method, method, *args, **opts)
        self.axes, self._index = axes, index
        axes._artists[(method, index)] = self
        return self

    def _set_options(self, **kw):
        if self.axes is None:
            self._entry[2].update(kw)
        else:
            super()._set_options(**kw)

    def get_zorder(self):
        return float(self._entry[2].get("zorder", 1.0))

    def set_zorder(self, z):
        if self.axes is None:
            self._entry[2]["zorder"] = _finite_zorder(z)
        else:
            super().set_zorder(z)

    def set_visible(self, b):
        if self.axes is None:
            self._entry[2]["visible"] = bool(b)
        else:
            super().set_visible(b)


class Circle(_Patch):
    """matplotlib.patches.Circle((x, y), radius): the radius in data units, so an ellipse on
    unequal axes, as in matplotlib. Drawn by ax.add_patch()."""

    def __init__(self, xy, radius, **kw):
        x, y = (float(v) for v in xy)
        super().__init__("shape_circle", [x, y, float(radius)], kw)


class Wedge(_Patch):
    """matplotlib.patches.Wedge(center, r, theta1, theta2, width=None): a sector from theta1 to
    theta2 degrees counter-clockwise from +x; `width` makes it a ring segment (hole radius r - width)."""

    def __init__(self, center, r, theta1, theta2, width=None, **kw):
        x, y = (float(v) for v in center)
        super().__init__("shape_wedge", [x, y, float(r), float(theta1), float(theta2)], kw)
        if width is not None:
            self._entry[2]["inner"] = float(r) - float(width)


class Polygon(_Patch):
    """matplotlib.patches.Polygon(xy, closed=True): xy is (N, 2). Always closed and filled."""

    def __init__(self, xy, *, closed=True, **kw):
        if not closed:
            raise NotImplementedError("Polygon(closed=False): sextant polygons are always closed")
        xy = np.asarray(xy, dtype=float)
        if xy.ndim != 2 or xy.shape[1] != 2:
            raise ValueError(f"Polygon: xy must have shape (N, 2), not {xy.shape}")
        super().__init__("shape_poly", [xy[:, 0].copy(), xy[:, 1].copy()], kw)

    def set_color(self, c):
        color = to_rgba(c)
        self._set_options(color=color, edgecolor=color, linewidth=self._entry[2].get('linewidth', PT))

    def set_alpha(self, a):
        self._set_options(alpha=_mark_alpha(a))

    def get_xy(self):
        """The vertices, including the closing vertex."""
        if self.axes is not None:
            self._check()
        xy = np.column_stack(self._entry[1])
        return xy if not len(xy) or np.array_equal(xy[0], xy[-1]) else np.vstack((xy, xy[0]))

    @_deferred
    def set_xy(self, xy):
        xy = np.asarray(_mark_array(_sample_input(xy)))
        if xy.ndim != 2 or xy.shape[1] != 2:
            raise ValueError('Polygon: xy must have shape (N, 2)')
        x, y = xy.T.copy()
        if self.axes is None:
            self._entry[1][:] = [x, y]
        else:
            self._set_args('set_shape_poly_data', x, y)

    xy = property(get_xy, set_xy)


class _SizedPatch(_Patch):
    """A patch with editable geometry, stored as one core polygon."""

    def __init__(self, xy, width, height, angle, kw):
        self._geometry = self._dimensions(xy, width, height, angle)
        super().__init__("shape_poly", list(self._vertices(*self._geometry)), kw)

    @staticmethod
    def _dimensions(xy, width, height, angle):
        x, y = map(float, xy)
        return (x, y), float(width), float(height), float(angle)

    @_deferred
    def _reshape(self, xy, width, height, angle):
        geometry = self._dimensions(xy, width, height, angle)
        x, y = self._vertices(*geometry)
        if self.axes is None:
            self._entry[1][:] = [x, y]
        else:
            self._set_args("set_shape_poly_data", x, y)
        self._geometry = geometry

    def get_width(self):
        return self._geometry[1]

    def set_width(self, width):
        xy, _, height, angle = self._geometry
        self._reshape(xy, width, height, angle)

    width = property(get_width, set_width)

    def get_height(self):
        return self._geometry[2]

    def set_height(self, height):
        xy, width, _, angle = self._geometry
        self._reshape(xy, width, height, angle)

    height = property(get_height, set_height)

    def get_angle(self):
        return self._geometry[3]

    def set_angle(self, angle):
        self._reshape(*self._geometry[:3], angle)

    angle = property(get_angle, set_angle)

    def set_color(self, c):
        color = to_rgba(c)
        self._set_options(color=color, edgecolor=color, linewidth=self._entry[2].get("linewidth", PT))

    def set_alpha(self, a):
        self._set_options(alpha=_mark_alpha(a))

    @staticmethod
    def _rotate(x, y, pivot, angle):
        px, py = pivot
        theta = math.radians(angle)
        c, s = math.cos(theta), math.sin(theta)
        x, y = x - px, y - py
        return px + x * c - y * s, py + x * s + y * c


class Rectangle(_SizedPatch):
    """Rectangle anchored at xy, with a counterclockwise angle in degrees."""

    def __init__(self, xy, width, height, *, angle=0, rotation_point="xy", **kw):
        if isinstance(rotation_point, str):
            if rotation_point not in ("xy", "center"):
                raise ValueError("Rectangle: rotation_point must be 'xy', 'center' or a coordinate pair")
        else:
            x, y = map(float, rotation_point)
            rotation_point = (x, y)
        self._rotation_point = rotation_point
        super().__init__(xy, width, height, angle, kw)

    def _vertices(self, xy, width, height, angle):
        x, y = xy
        pivot = self._rotation_point
        if pivot == "xy":
            pivot = xy
        elif pivot == "center":
            pivot = x + width / 2, y + height / 2
        return self._rotate(np.array([x, x + width, x + width, x]),
                            np.array([y, y, y + height, y + height]), pivot, angle)

    def get_xy(self):
        return self._geometry[0]

    def set_xy(self, xy):
        self._reshape(xy, *self._geometry[1:])

    xy = property(get_xy, set_xy)

    def set_bounds(self, *args):
        x, y, width, height = args[0] if len(args) == 1 else args
        self._reshape((x, y), width, height, self.get_angle())


_ELLIPSE_THETA = np.linspace(0, math.tau, 128, endpoint=False)


class Ellipse(_SizedPatch):
    """Ellipse centred at xy with full diameters width and height, tessellated in data space."""

    def __init__(self, xy, width, height, *, angle=0, **kw):
        super().__init__(xy, width, height, angle, kw)

    def _vertices(self, xy, width, height, angle):
        x, y = self._rotate(width / 2 * np.cos(_ELLIPSE_THETA), height / 2 * np.sin(_ELLIPSE_THETA),
                            (0, 0), angle)
        return x + xy[0], y + xy[1]

    def get_center(self):
        return self._geometry[0]

    def set_center(self, xy):
        self._reshape(xy, *self._geometry[1:])

    center = property(get_center, set_center)


class FancyArrow(Polygon):
    """A polygon with shaft and head dimensions in data units."""

    def __init__(self, x, y, dx, dy, *, width=.001, length_includes_head=False, head_width=None,
                 head_length=None, shape='full', overhang=0, head_starts_at_zero=False, **kw):
        if shape not in ('left', 'right', 'full'):
            raise ValueError(f'arrow(): unknown shape {shape!r}')
        self._shape, self._overhang = shape, float(overhang)
        self._includes, self._starts = bool(length_includes_head), bool(head_starts_at_zero)
        self._geometry = dict(x=float(x), y=float(y), dx=float(dx), dy=float(dy), width=float(width),
                              head_width=None if head_width is None else float(head_width),
                              head_length=None if head_length is None else float(head_length))
        super().__init__(self._vertices(**self._geometry), **kw)

    def _vertices(self, x, y, dx, dy, width, head_width, head_length):
        # Longitudinal and transverse distances from the tail, then rotate into data space.
        w = 3 * width if head_width is None else head_width
        h = 1.5 * w if head_length is None else head_length
        length = math.hypot(dx, dy)
        ux, uy = (dx / length, dy / length) if length else (0., 1.)
        base = length - h if self._includes else length
        along = [base + h, base, base + h * self._overhang, 0.]
        across = [0., -w / 2, -width / 2, -width / 2]
        if self._shape == 'full':
            along.extend(along[:0:-1])
            across.extend([-s for s in across[:0:-1]])
        else:
            along.append(0.)
            across.append(0.)
        a = np.array(along) + (h / 2 if self._starts else 0.)
        b = np.array(across) * (-1 if self._shape == 'right' else 1)
        return np.column_stack((x + ux * a - uy * b, y + uy * a + ux * b))

    @_deferred
    def set_data(self, *, x=None, y=None, dx=None, dy=None, width=None, head_width=None, head_length=None):
        changes = dict(x=x, y=y, dx=dx, dy=dy, width=width, head_width=head_width, head_length=head_length)
        geometry = {**self._geometry, **{k: float(v) for k, v in changes.items() if v is not None}}
        self.set_xy(self._vertices(**geometry))
        self._geometry = geometry


class Quiver(_Artist):
    """quiver()'s return: the arrows' anchors (X, Y, set_offsets) and vectors (U, V,
    set_UVC), and for a colormapped one its values (get_array, set_clim, set_cmap)."""

    def _data(self):
        return self.axes.core.quiver_data(self._index)

    @property
    def X(self):
        return self._data().x

    @property
    def Y(self):
        return self._data().y

    @property
    def U(self):
        return self._data().u

    @property
    def V(self):
        return self._data().v

    @property
    def N(self):
        return len(self._data().x)

    def get_offsets(self):
        d = self._data()
        return np.column_stack([d.x, d.y])

    def set_offsets(self, xy):
        """New anchors: the same number keeps the vectors and values; another drops the
        values, as the core's setter does."""
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        d = self._data()
        if len(xy) != len(d.x):
            raise ValueError(f"set_offsets(): {len(d.x)} arrows, got {len(xy)} offsets")
        self._set_args("set_quiver_data", xy[:, 0].copy(), xy[:, 1].copy(), d.u, d.v)

    def set_UVC(self, U, V, C=None):
        """New vectors (and values), the anchors and the amp kept."""
        d = self._data()
        u = np.broadcast_to(np.asarray(U, dtype=float).ravel(), d.x.shape).astype(float)
        v = np.broadcast_to(np.asarray(V, dtype=float).ravel(), d.x.shape).astype(float)
        c = d.c if C is None else _vec(C)
        self.axes.core.set_quiver_data(self._index, _sextant.QuiverData(d.x, d.y, u, v, c))
        args = self._entry[1]
        args[2:4] = [u, v]
        if C is not None:
            args[4:] = [c]
        self.axes.figure._changed()

    def get_array(self):
        return self._data().c

    def set_array(self, values):
        d = self._data()
        self.set_UVC(d.u, d.v, values)

    def set_clim(self, vmin=None, vmax=None):
        if isinstance(vmin, (tuple, list)):
            vmin, vmax = vmin
        self._set_options(vmin=vmin, vmax=vmax)

    def set_cmap(self, cmap):
        self._set_options(cmap=_known_cmap(cmap))

    def get_facecolor(self):
        return self._entry[2].get("color")

    def set_color(self, c):
        self._set_options(color=to_rgba(c))

    set_facecolor = set_color

    def set_alpha(self, a):
        self._set_options(alpha=1.0 if a is None else float(a))


class Surface3D(_Artist):
    """plot_surface()/plot_trisurf()/plot_wireframe()'s return."""

    def set_cmap(self, cmap):
        self._set_options(cmap=_known_cmap(cmap))


class Path3D(_Artist):
    """Axes3D.plot()/scatter()'s return."""

    def get_data_3d(self):
        core = self.axes.core
        d = core.line3d_data(self._index) if self._kind == "line3d" else core.scatter3d_data(self._index)
        return d.x, d.y, d.z

    def set_data_3d(self, x, y, z):
        x, y, z = _vec(x).copy(), _vec(y).copy(), _vec(z).copy()
        self._check()
        _, args, opts = self._entry
        resized = len(x) != len(args[0])
        colors = None if resized else opts.get("colors")
        getattr(self.axes.core, f"set_{self._kind}_data")(self._index, x, y, z, colors)
        # Match the core's per-point data only after it accepts the new coordinates.
        if resized:
            for key in ("colors", "sizes", "err", "hint_labels"):
                opts.pop(key, None)
        args[:3] = [x, y, z]
        self.axes.figure._changed()


class _MappedScatter3D(Path3D):
    def set_cmap(self, cmap):
        self._set_options(cmap=_known_cmap(cmap))


class Text(_Artist):
    """ax.text()/annotate()'s return (Axes3D.text()/text2D() too). The position is
    the anchor in the coordinates it was given in; an annotation's arrow and point
    stay where they are."""

    def __init__(self, axes, index, entry, slots):
        super().__init__(axes, "text", index, entry)
        self._slots = slots  # where the string and the position sit in the call's args

    def _args(self):
        return self._entry[1]

    # Only 3D axes have ordered texts. In 2D the value only reads back.
    _zorder_value = 3.0

    def get_zorder(self):
        return super().get_zorder() if isinstance(self.axes, Axes3D) else self._zorder_value

    def set_zorder(self, z):
        self._check()
        if isinstance(self.axes, Axes3D):
            super().set_zorder(z)
        else:
            self._zorder_value = _finite_zorder(z)

    def get_text(self):
        return self._args()[self._slots[0]]

    def get_position(self):
        return tuple(self._args()[i] for i in self._slots[1:])

    @_deferred
    def _set(self, text, pos):
        self._check()
        self.axes.core.set_text_data(self._index, text, *pos)
        args = self._args()
        args[self._slots[0]] = text
        for i, v in zip(self._slots[1:], pos, strict=False):
            args[i] = v
        self.axes.figure._changed()

    def set_text(self, s):
        self._set(str(s), self.get_position())

    def set_position(self, xy):
        self._set(self.get_text(), tuple(float(v) for v in xy))

    def set_color(self, c):
        self._set_options(color=to_rgba(c))

    def set_fontsize(self, size):
        self._set_options(fontsize=_fontsize(size))

    def set_rotation(self, r):
        self._set_options(rotation=_rotation(r))

    def set_alpha(self, a):
        self._set_options(alpha=1.0 if a is None else float(a))

    def get_horizontalalignment(self):
        return self._entry[2].get('ha', 'left')

    def get_verticalalignment(self):
        return self._entry[2].get('va', 'baseline')

    get_ha = get_horizontalalignment
    get_va = get_verticalalignment


class _SharedTitle:
    """One grid label. An empty native string releases its layout band."""

    axes = None

    def __init__(self, figure, y):
        self.figure = figure
        self._y = y
        self._hidden = None

    def _check(self):
        if self.figure._shared_titles.get(self._y) is not self:
            raise ValueError('this title was removed from its figure')

    def _read(self):
        self._check()
        text, opts = self.figure.core._shared_title(self._y)
        if text:  # a native edit or State import replaced a hidden label
            self._hidden = None
        return text, opts

    @_deferred
    def _update(self, text=None, visible=None, **opts):
        current, _ = self._read()
        if visible is None:
            visible = self._hidden is None
        if text is None:
            text = current if self._hidden is None else self._hidden
            replacement = None if visible == (self._hidden is None) else text if visible else ''
        else:
            replacement = text if visible else ''
        self.figure.core._update_shared_title(self._y, replacement, **opts)
        self._hidden = None if visible else text
        self.figure._changed()

    def get_text(self):
        text, _ = self._read()
        return text if self._hidden is None else self._hidden

    def set_text(self, text):
        self._update(str(text))

    def get_visible(self):
        self._read()
        return self._hidden is None

    def set_visible(self, visible):
        self._update(visible=bool(visible))

    def get_color(self):
        return self._read()[1]['color']

    def set_color(self, color):
        self._update(color=to_rgba(color))

    def get_fontsize(self):
        return self._read()[1]['fontsize'] / PT

    def set_fontsize(self, size):
        self._update(fontsize=_fontsize(size))

    def get_rotation(self):
        return 90 if self._y else 0

    @_deferred
    def remove(self):
        self._check()
        self.figure.core._update_shared_title(self._y, '')
        del self.figure._shared_titles[self._y]
        self.figure._changed()


def _figure_image_norm(norm, vmin=None, vmax=None):
    # Keep omitted limits automatic, including for entirely masked log data.
    core, lo, hi = resolve_norm(norm)
    return dict(norm='linear' if core is None else core,
                vmin=lo if vmin is None else float(vmin), vmax=hi if vmax is None else float(vmax))


class _FigureImage:
    """A pixel-aligned image on the figure, independent of axes replay."""

    axes = None

    def __init__(self, figure, oid, z, label):
        self.figure = figure
        self._oid = oid
        self._z = z
        self._rank = self._order_revision = 0
        self._label = label

    def _check(self):
        i = self.figure.core.image_index(self._oid)
        if i is None:
            raise ValueError('this image was removed from its figure')
        return i

    def _options(self):
        return self.figure.core.image_options(self._check())

    @_deferred
    def _set_options(self, **kw):
        self.figure.core.set_image_options(self._check(), **kw)
        self.figure._changed()

    def get_array(self):
        return self.figure.core.image_data(self._check()).data

    @_deferred
    def set_data(self, a):
        a = np.asanyarray(a)
        self.figure.core.set_image_data(self._check(), a)
        self.figure._changed()

    set_array = set_data

    def get_offset(self):
        opts = self._options()
        return opts['xo'], opts['yo']

    def set_offset(self, xy):
        xo, yo = xy
        self._set_options(xo=xo, yo=yo)

    def get_alpha(self):
        return self._options()['alpha']

    def set_alpha(self, value):
        self._set_options(alpha=1. if value is None else float(value))

    def get_cmap(self):
        return self._options()['cmap']

    set_cmap = AxesImage.set_cmap
    set_clim = AxesImage.set_clim

    def get_clim(self):
        opts = self._options()
        return opts['vmin'], opts['vmax']

    def set_norm(self, norm):
        self._set_options(**_figure_image_norm(norm))

    def get_visible(self):
        return self.figure.core.image_visible(self._check())

    @_deferred
    def set_visible(self, visible):
        visible = bool(visible)
        self.figure.core.set_image_visible(self._check(), visible)
        self.figure._changed()

    def get_zorder(self):
        self._check()
        self.figure._sync_image_orders()
        return self._z

    @_deferred
    def set_zorder(self, z):
        z = _finite_zorder(z)
        self._check()
        self.figure._sync_image_orders()
        self._z = z
        self.figure._rank_images(self._layer)
        self.figure._changed()

    def get_label(self):
        return self._label

    def set_label(self, label):
        self._check()
        self._label = None if label is None else str(label)

    @_deferred
    def remove(self):
        self._check()
        self.figure._sync_image_orders()
        if not self.figure.core.remove(self._oid):
            raise ValueError('this image was removed from its figure')
        del self.figure._images[self._oid]
        self.figure._changed()


class _FigureText(Text):
    """Figure text needs no axes replay. Resolve the id after any earlier removal."""

    axes = None

    def __init__(self, figure, oid, z):
        self._figure = figure
        self._oid = oid
        self._rank = 0
        self._order_revision = 0
        self._z = z
        self._label = None

    @property
    def figure(self):
        return self._figure

    def _check(self):
        i = self.figure.core.text_index(self._oid)
        if i is None:
            raise ValueError("this text was removed from its figure")
        return i

    def get_text(self):
        return self.figure.core.text_data(self._check()).text

    def get_position(self):
        d = self.figure.core.text_data(self._check())
        return d.x, d.y

    @_deferred
    def _set(self, text, pos):
        self.figure.core.set_text_data(self._check(), text, *pos)
        self.figure._changed()

    def get_visible(self):
        return self.figure.core.text_visible(self._check())

    @_deferred
    def set_visible(self, b):
        visible = bool(b)
        self.figure.core.set_text_visible(self._check(), visible)
        self.figure._changed()

    def get_zorder(self):
        self._check()
        self.figure._sync_text_orders()
        return self._z

    @_deferred
    def set_zorder(self, z):
        z = _finite_zorder(z)
        self._check()
        self.figure._sync_text_orders()
        self._z = z
        self.figure._rank_texts()
        self.figure._changed()

    @_deferred
    def _set_options(self, **kw):
        self.figure.core.set_text_options(self._check(), **kw)
        self.figure._changed()

    def _options(self):
        return self.figure.core.text_options(self._check())

    def get_color(self):
        return self._options()['color']

    def get_fontsize(self):
        return self._options()['fontsize'] / PT

    def get_rotation(self):
        return self._options()['rotation']

    def get_alpha(self):
        return self._options()['alpha']

    def get_horizontalalignment(self):
        return self._options()['ha']

    def get_verticalalignment(self):
        return self._options()['va']

    get_ha = get_horizontalalignment
    get_va = get_verticalalignment

    def set_label(self, label):
        self._check()
        self._label = None if label is None else str(label)

    def set_horizontalalignment(self, ha):
        self._set_options(ha=ha)

    def set_verticalalignment(self, va):
        self._set_options(va=_TEXT_VA.get(va, va))

    set_ha = set_horizontalalignment
    set_va = set_verticalalignment

    def set_bbox(self, bbox):
        opts = _text_opts(dict(bbox=bbox, fontsize=self.get_fontsize())) if bbox is not None else {
            'background': (0., 0., 0., 0.), 'edge_linewidth': 0.}
        self._set_options(**opts)

    @_deferred
    def remove(self):
        self._check()
        self.figure._sync_text_orders()
        if not self.figure.core.remove(self._oid):
            raise ValueError("this text was removed from its figure")
        self.figure._forget_text(self)
        self.figure._changed()


class _BarLabel(Text):
    xy = property(Text.get_position)

    @property
    def xyann(self):
        return tuple(self._entry[2].get(k, 0.) / PT for k in ('dx', 'dy'))


def _draw_labels(ax, labels, props, cls=Text):
    # Text options are shared, but alignment, offset and rotation can vary.
    # Check all rows (including the last string) before publishing the first.
    z = props.pop('zorder', None)
    z = 3. if z is None else _finite_zorder(z)
    style = _text_opts(props)
    style.setdefault('fontsize', 10 * PT)
    for key in ('background', 'edgecolor'):
        if key in style:
            style[key] = to_rgba(style[key])
    for key in ('dx', 'dy', 'pad', 'edge_linewidth'):
        if key in style:
            style[key] = float(style[key])
    if 'visible' in style:
        style['visible'] = bool(style['visible'])
    probe = _validation_axes()
    rows = []
    for s, x, y, defaults in labels:
        opts = {**defaults, **style}
        args = [str(s), float(x), float(y)]
        probe.text(*args, **opts)
        rows.append((args, opts))
    if not rows:
        probe.text('', 0., 0., **style)
    result = []
    for args, opts in rows:
        i, entry = ax._add('text', 'text', *args, **opts)
        t = cls(ax, i, entry, (0, 1, 2))
        t.set_zorder(z)
        result.append(t)
    return result


def _bar_format(fmt, value):
    if callable(fmt):
        return fmt(value)
    try:
        return fmt % (value,)
    except (ValueError, TypeError):
        return fmt.format(value)


class _Stack(_Artist):
    """One core stack: the artist that log replays and picks track. stackplot() hands
    out a StackLayer per layer as views on it."""

    def __init__(self, axes, index, entry, linewidth):
        super().__init__(axes, "stack", index, entry)
        self._linewidth = linewidth  # the outline's, in px, whenever there is one
        self.layers = []

    def _handles(self):
        return list(self.layers)


class StackLayer:
    """A layer of a stackplot() (matplotlib's FillBetweenPolyCollection): its face colour,
    label and values are its own; the outline, alpha, zorder and visibility are the whole
    stack's, which sextant draws as one object, and remove() takes the whole stack out.
    Editing a layer's values restacks the layers above it."""

    def __init__(self, stack, k):
        self._stack, self._k = stack, k

    @property
    def axes(self):
        return self._stack.axes

    @property
    def figure(self):
        return self._stack.figure

    def _opts(self):
        return self._stack._entry[2]

    def get_label(self):
        return self._opts()["names"][self._k]

    def set_label(self, label):
        names = list(self._opts()["names"])
        names[self._k] = "" if label is None else str(label)
        self._stack._set_options(names=names)

    def get_data(self):
        """Not matplotlib: (x, y), the run coordinate and this layer's own values (not stacked)."""
        d = self.axes.core.stack_data(self._stack._index)
        return d.x, d.ys[self._k]

    def set_data(self, t, f1, f2=None):
        """This layer's values: f1, or the thickness f2 - f1 with matplotlib 3.10's
        (t, f1, f2); t is the whole stack's run coordinate. The stack restacks."""
        s = self._stack
        s._check()
        t = _vec(t)
        y = np.broadcast_to(np.asarray(f1, dtype=float), t.shape).astype(float)
        if f2 is not None:
            y = np.broadcast_to(np.asarray(f2, dtype=float), t.shape) - y
        ys = np.array(s._entry[1][1], dtype=float)
        if ys.shape[1] != len(t):
            raise ValueError(f"set_data(): {len(t)} points, the stack has {ys.shape[1]}")
        ys[self._k] = y
        self.axes.core.set_stack_data(s._index, t, ys)
        s._entry[1][:2] = [t, ys]
        self.figure._changed()

    def get_facecolor(self):
        return self._opts()["colors"][self._k]

    def set_facecolor(self, c):
        colors = list(self._opts()["colors"])
        colors[self._k] = to_rgba(c)
        self._stack._set_options(colors=colors)

    set_color = set_facecolor

    def get_edgecolor(self):
        return self._opts().get("edgecolor") if self._opts().get("linewidth") else None

    def set_edgecolor(self, c):
        """The whole stack's outline."""
        if c is None or (isinstance(c, str) and c.lower() == "none"):
            self._opts().pop("edgecolor", None)
            self._stack._set_options(linewidth=0.0)
        else:
            self._stack._set_options(edgecolor=to_rgba(c), linewidth=self._stack._linewidth)

    def set_linewidth(self, lw):
        """The whole stack's outline."""
        self._stack._linewidth = float(lw) * PT
        if "edgecolor" in self._opts():
            self._stack._set_options(linewidth=self._stack._linewidth)

    def set_linestyle(self, ls):
        self._stack._set_options(linestyle=_linestyle(ls))

    def set_alpha(self, a):
        self._stack._set_options(alpha=1.0 if a is None else float(a))

    def get_zorder(self):
        return self._stack.get_zorder()

    def set_zorder(self, z):
        self._stack.set_zorder(z)

    def get_visible(self):
        return self._stack.get_visible()

    def set_visible(self, b):
        self._stack.set_visible(b)

    def remove(self):
        self._stack.remove()


class _Pie(_Artist):
    """One core pie: the artist that log replays and picks track. pie() hands out views
    on it, a PieWedge per slice and a PieText per label or percent."""

    def __init__(self, axes, index, entry):
        super().__init__(axes, "pie", index, entry)
        self.wedges = []
        self.texts = []  # labels, then percents

    def _handles(self):
        return list(self.wedges)

    def _children(self):
        return self.wedges + self.texts

    def _fractions(self):
        v = np.asarray(self._entry[1][0], dtype=float)
        return v / v.sum() if self._entry[2].get("normalize", True) else v


class PieContainer:
    """A pie, still unpackable as wedges, texts[, autotexts]."""

    def __init__(self, pie, values, texts, autotexts):
        self._pie = pie
        self._values = values
        self._groups = [texts] if autotexts is None else [texts, autotexts]
        self._limits = []

    def __getitem__(self, key):
        return (self.wedges, *self._groups)[key]

    @property
    def wedges(self):
        return self._pie.wedges

    @property
    def texts(self):
        return [group for group in self._groups if group]

    @property
    def values(self):
        self._pie._check()
        values = self._values.copy()  # retain integers for {absval:d}
        values.flags.writeable = False
        return values

    @property
    def fracs(self):
        self._pie._check()
        fracs = self._pie._fractions().copy()
        fracs.flags.writeable = False
        return fracs

    def add_texts(self, texts):
        self._groups.append(texts)

    @_deferred
    def remove(self):
        self._pie._check()
        # Drop the unranked limit points in the same replay as the pie.
        log = self._pie.axes._log
        gone = {id(entry) for entry in self._limits}
        log[:] = [entry for entry in log if id(entry) not in gone]
        self._pie.remove()
        for group in self._groups:
            for text in group:
                if isinstance(text, Text) and text._index is not None:
                    text.remove()


class _PiePart:
    """What a PieWedge and a PieText share: they belong to one sextant pie, so zorder,
    visibility and remove() act on the whole pie."""

    def __init__(self, pie, k):
        self._pie, self._k = pie, k

    @property
    def axes(self):
        return self._pie.axes

    @property
    def figure(self):
        return self._pie.figure

    def _opts(self):
        return self._pie._entry[2]

    def get_zorder(self):
        return self._pie.get_zorder()

    def set_zorder(self, z):
        self._pie.set_zorder(z)

    def get_visible(self):
        return self._pie.get_visible()

    def set_visible(self, b):
        self._pie.set_visible(b)

    def remove(self):
        self._pie.remove()


class PieWedge(_PiePart):
    """A slice of a pie() (matplotlib's Wedge): its face colour and label are its own;
    the outline and alpha are the whole pie's."""

    _file = "patches"

    def _angles(self):
        o = self._opts()
        sign = 1.0 if o.get("counterclock", True) else -1.0
        edges = o.get("startangle", 0.0) + sign * 360.0 * np.concatenate([[0.0], np.cumsum(self._pie._fractions())])
        a, b = float(edges[self._k]), float(edges[self._k + 1])
        return min(a, b), max(a, b)

    @property
    def theta1(self):
        return self._angles()[0]

    @property
    def theta2(self):
        return self._angles()[1]

    @property
    def r(self):
        return self._opts().get("radius", 1.0)

    @property
    def center(self):
        """The slice's centre: the pie's, moved out along its middle by explode."""
        return self._center_at(math.radians(sum(self._angles()) / 2))

    def _center_at(self, mid):
        # pie_label already has the mid-angle; don't sum the whole pie for each label.
        o = self._opts()
        explode = o.get("explode")
        out = float(explode[self._k]) * self.r if explode is not None and len(explode) else 0.0
        return o.get("cx", 0.0) + out * math.cos(mid), o.get("cy", 0.0) + out * math.sin(mid)

    def get_label(self):
        labels = self._opts().get("labels")
        return labels[self._k] if labels else ""

    def set_label(self, label):
        n = len(self._pie.wedges)
        labels = list(self._opts().get("labels") or [""] * n)
        labels[self._k] = "" if label is None else str(label)
        self._pie._set_options(labels=labels)

    def get_facecolor(self):
        return self._opts()["colors"][self._k]

    def set_facecolor(self, c):
        colors = list(self._opts()["colors"])
        colors[self._k] = to_rgba(c)
        self._pie._set_options(colors=colors)

    set_color = set_facecolor

    def set_edgecolor(self, c):
        opts = {"edgecolor": to_rgba(c)}
        if not self._opts().get("linewidth"):
            opts["linewidth"] = PT
        self._pie._set_options(**opts)

    def set_linewidth(self, lw):
        self._pie._set_options(linewidth=float(lw) * PT)

    def set_alpha(self, a):
        self._pie._set_options(alpha=1.0 if a is None else float(a))


class PieText(_PiePart):
    """A pie()'s label or percent (matplotlib's Text): the colour and size are every
    text's of the pie."""

    _file = "texts"

    def __init__(self, pie, k, percent):
        super().__init__(pie, k)
        self._percent = percent

    def get_text(self):
        if self._percent:
            return self._opts()["autopct"] % (100.0 * self._pie._fractions()[self._k])
        o = self._opts()
        labels = o.get("labels")
        # legend(names) after an unlabelled pie: legend names only, its label texts stay empty.
        return labels[self._k] if labels and o.get("labeldistance") is not None else ""

    def set_color(self, c):
        self._pie._set_options(textcolor=to_rgba(c))

    def set_fontsize(self, size):
        self._pie._set_options(fontsize=_fontsize(size))


class _Transform:
    """ax.transData / ax.transAxes: only which coordinates a text is in."""

    def __init__(self, coords):
        self.coords = coords


# matplotlib's named font sizes, relative to its default 10 pt.
_FONT_SCALE = {"xx-small": 0.579, "x-small": 0.694, "small": 0.833, "medium": 1.0, "large": 1.2,
               "x-large": 1.44, "xx-large": 1.728, "larger": 1.2, "smaller": 0.833}
_TEXT_VA = {"top": "top", "center": "center", "center_baseline": "center", "baseline": "baseline",
            "bottom": "bottom"}
_TEXT_COORDS = {"data": "data", "axes fraction": "fraction"}
# arrowstyle -> (head, tail): the head is at the point, the tail at the text.
_ARROWSTYLES = {"-": ("none", "none"), "->": ("open", "none"), "-|>": ("filled", "none"),
                "<-": ("none", "open"), "<|-": ("none", "filled"), "<->": ("open", "open"),
                "<|-|>": ("filled", "filled"), "|-|": ("bar", "bar"), "-[": ("bar", "none"),
                "]-": ("none", "bar"), "]-[": ("bar", "bar"), "fancy": ("filled", "none"),
                "simple": ("filled", "none"), "wedge": ("filled", "none")}
_ARROW_IGNORED = {"mutation_scale", "mutation_aspect", "patchA", "patchB", "relpos", "shrink",
                  "joinstyle", "capstyle", "antialiased", "zorder"}


def _fontsize(size):
    if isinstance(size, str):
        if size not in _FONT_SCALE:
            try:
                return float(size) * PT
            except ValueError:
                raise ValueError(f"unknown font size {size!r}; use a number of points or one of {sorted(_FONT_SCALE)}") from None
        return 10.0 * _FONT_SCALE[size] * PT
    return float(size) * PT


def _rotation(r):
    return float({"horizontal": 0.0, "vertical": 90.0}.get(r, r))


def _check_tick_options(axis, kw):
    if kw.pop('minor', False):
        raise NotImplementedError(f'set_{axis}ticks(): sextant has no explicit minor tick positions')
    if kw:
        raise TypeError(f'set_{axis}ticks(): unsupported keyword(s) {sorted(kw)}')


def _tick_rotation(value):
    if value is None:  # horizontal, as in matplotlib
        return 0.0
    if isinstance(value, str) and value in ("auto", "default"):
        value = (value, 0.0)
    if isinstance(value, (tuple, list)):
        mode, value = value
        if mode == "auto":
            raise NotImplementedError("tick_params(): sextant has no 'auto' label rotation")
        if mode != "default":
            raise ValueError(f"tick_params(): unknown label rotation mode {mode!r}")
    angle = _rotation(value)
    # Reject before recording the style: the core stores the angle as a float.
    if not math.isfinite(angle) or abs(angle) > float(np.finfo(np.float32).max):
        raise ValueError("tick rotation must be finite")
    return angle


def _style_params(style):
    """'round,pad=0.5' -> ('round', {'pad': 0.5})."""
    name, *params = [part.strip() for part in style.split(",")]
    return name, {k.strip(): float(v) for k, v in (p.split("=") for p in params)}


def _math_kw(kw, where):
    """matplotlib's usetex and parse_math: usetex=True raises (sextant draws its own mathtext
    subset); returns parse_math, True unless False was given."""
    if kw.pop("usetex", None):
        raise ValueError(f"{where}: usetex=True is not supported; sextant draws $...$ math itself")
    parse_math = kw.pop("parse_math", None)
    return True if parse_math is None else bool(parse_math)


def _text_opts(kw, fontdict=None):
    """matplotlib Text keywords -> TextOptions fields. sextant's own names pass through."""
    if fontdict:
        kw = {**fontdict, **kw}
    parse_math = _math_kw(kw, "text")
    clip = kw.pop("clip_on", None)
    _drop_ignored(kw)
    o = {}
    size = _pop(kw, "fontsize", "size")
    if size is not None:
        o["fontsize"] = _fontsize(size)
    font_px = o.get("fontsize", 10.0 * PT)
    color = _pop(kw, "color", "c")
    if color is not None:
        o["color"] = to_rgba(color)
    alpha = _pop(kw, "alpha")
    if alpha is not None:
        o["alpha"] = float(alpha)
    ha = _pop(kw, "ha", "horizontalalignment")
    if ha is not None:
        o["ha"] = ha
    va = _pop(kw, "va", "verticalalignment")
    if va is not None:
        o["va"] = _TEXT_VA.get(va, va)
    rotation = _pop(kw, "rotation")
    if rotation is not None:
        o["rotation"] = _rotation(rotation)
    linespacing = _pop(kw, "linespacing")
    if linespacing is not None:
        o["linespacing"] = float(linespacing)
    if clip:
        o["clip_to_frame"] = True
    if not parse_math:
        o["parse_math"] = False
    bbox = _pop(kw, "bbox")
    if bbox is not None:
        # matplotlib's FancyBboxPatch defaults: face C0, black edge 1 pt, pad 0.3 x the font size.
        b = dict(bbox)
        _, params = _style_params(b.pop("boxstyle", "square"))
        pad = b.pop("pad", params.get("pad", 0.3))
        balpha = b.pop("alpha", None)
        face = to_rgba(_pop(b, "facecolor", "fc", default=TAB10[0]), balpha)
        edge = to_rgba(_pop(b, "edgecolor", "ec", default="black"), balpha)
        lw = _pop(b, "linewidth", "lw", default=1.0)
        if not b.pop("fill", True):
            face = (0., 0., 0., 0.)
        if b:
            raise TypeError(f"bbox: unsupported key(s) {sorted(b)}")
        o.update(background=face, edgecolor=edge, edge_linewidth=float(lw) * PT, pad=float(pad) * font_px)
    o.update(kw)
    return o


def _no_parse_math(kw, where):
    """Titles and labels follow the figure's switch only: parse_math=False is per text."""
    if not _math_kw(kw, where):
        raise ValueError(f"{where}: parse_math=False works on text() and annotate() only; "
                         "turn math off for a whole figure with figure(mathtext=False)")


def _arrow_opts(arrowprops):
    """matplotlib's arrowprops -> ArrowOptions fields."""
    ap = dict(arrowprops)
    a = {}
    style = ap.pop("arrowstyle", None)
    if style is None:
        # No arrowstyle: matplotlib's YAArrow, a filled arrow drawn in points.
        a["head"] = "filled"
        a["linewidth"] = float(ap.pop("width", 4.0)) * PT
        a["head_width"] = float(ap.pop("headwidth", 12.0)) * PT
        a["head_length"] = float(ap.pop("headlength", 12.0)) * PT
    else:
        name, params = _style_params(style.replace(" ", ""))
        if name not in _ARROWSTYLES:
            raise ValueError(f"arrowstyle {name!r} is not one sextant draws; use one of {sorted(_ARROWSTYLES)}")
        a["head"], a["tail"] = _ARROWSTYLES[name]
        # Head sizes are in units of the mutation scale, the text's size (10 pt by default).
        if "head_length" in params:
            a["head_length"] = params["head_length"] * 10.0 * PT
        if "head_width" in params:
            a["head_width"] = 2.0 * params["head_width"] * 10.0 * PT
    color = _pop(ap, "color", "facecolor", "fc", "edgecolor", "ec")
    if color is not None:
        a["color"] = to_rgba(color)
    lw = _pop(ap, "linewidth", "lw")
    if lw is not None:
        a["linewidth"] = float(lw) * PT
    ls = _pop(ap, "linestyle", "ls")
    if ls is not None:
        a["linestyle"] = _linestyle(ls)
    a["gap_text"] = float(ap.pop("shrinkA", 2.0)) * PT
    a["gap_point"] = float(ap.pop("shrinkB", 2.0)) * PT
    conn = ap.pop("connectionstyle", None)
    if conn is not None:
        name, params = _style_params(conn.replace(" ", ""))
        if name != "arc3":
            raise ValueError(f"connectionstyle {name!r}: sextant draws arc3 only (straight, or arc3,rad=...)")
        a["arc"] = params.get("rad", 0.0)
    for k in _ARROW_IGNORED:
        ap.pop(k, None)
    a.update(ap)
    return a


class Colorbar:
    """fig.colorbar()'s return. sextant draws a colorbar as part of the object that
    asked for it; this only renames or moves it."""

    def __init__(self, mappable, label, orientation):
        self.mappable = mappable
        self.ax = mappable.axes
        self._orientation = orientation

    def set_label(self, label):
        self.mappable._set_options(name=label or "")


# --- axes -----------------------------------------------------------------------------

# set_axes_style() on a sextant twin keeps its own axis' fields and gives the shared
# axis' and the cell's to the host; these are the host's (`{a}` = the shared axis).
# A twin's `spines` holds only its own edge (_Spine routes the others to the host).
_CELL_STYLE = frozenset({"background", "spine_color", "spine_linewidth", "frame_margin", "title_color",
                         "title_fontsize"})
_RESET_STYLE = object()  # None is a valid style value.
_AXIS_STYLE = ("show_{a}ticks", "show_{a}tick_labels", "minor_{a}ticks", "{a}tick_color", "{a}tick_length",
               "{a}tick_linewidth", "minor_{a}tick_length", "{a}label_color", "{a}label_fontsize",
               "{a}tick_rotation", "{a}title_color", "{a}title_fontsize")
# Each title call's size field (the call sets it, its default size included).
_TITLE_SIZE = {"set_title": "title_fontsize", "set_xtitle": "xtitle_fontsize",
               "set_ytitle": "ytitle_fontsize", "set_ztitle": "ztitle_fontsize"}


def _host_style(field, shared):
    """Whether a twin sharing `shared` hands `field` to its host."""
    return field in _CELL_STYLE or field in {f.format(a=shared) for f in _AXIS_STYLE}


class _StaticText:
    """A string standing in for matplotlib's Text where sextant keeps only the string
    (tick labels, legend entries)."""

    def __init__(self, text):
        self._text = str(text)

    def get_text(self):
        return self._text

    def get_visible(self):
        return True

    def __str__(self):
        return self._text

    def __repr__(self):
        return f"Text({self._text!r})"


def _marker_key_fallback(handle):
    if not isinstance(handle, Line2D) or not getattr(handle, '_markers', None):
        return False
    opts = handle._entry[2]
    color = opts.get('color')
    return opts.get('linewidth', 1) <= 0 or (isinstance(color, tuple) and len(color) == 4 and color[3] <= 0)


def _legend_sources(ax, explicit=False, *, rebind=False):
    """Public handle, current core call, component, eligible for labels-only selection."""
    for artist in dict.fromkeys(ax._artists.values()):
        if isinstance(artist, _MarkBatch):
            # The batch key can move to a different row. Explicit views follow
            # only their own drawable runs, not the batch's fallback key.
            owned = {}
            for kind, _, entry, picks in artist.parts:
                if kind == 'empty_marks':
                    continue
                owner = artist._keys.get(id(entry))
                if rebind and artist.container is not None and any(p[-1] for p in picks):
                    # A named child may own the automatic key on every drawable run.
                    h = artist.container
                    owned.setdefault(id(h), (h, entry, None, True))
                if owner is not None and ((owner is artist and artist.container is not None) or not explicit):
                    h = artist.container if owner is artist else owner
                    owned[id(h)] = (h, entry, None, True)
                for _, view, _, draws in picks:
                    if not explicit or draws:
                        owned.setdefault(id(view), (view, entry, None, False))
            yield from owned.values()
            continue
        entry = artist._entry
        if entry[0] not in ax._SERIES:
            continue
        if isinstance(artist, Line2D) and artist._markers and (
                entry[2].get('linestyle') == 'none' or (rebind and _marker_key_fallback(artist))):
            entry = artist._markers[1]
        eligible = entry[2].get('show_legend', True)
        if isinstance(artist, (_Stack, _Pie)):
            for i, h in enumerate(artist._handles()):
                yield h, entry, i, eligible
        elif isinstance(artist, _BoxArtist):
            for h in artist._handles():
                yield h, entry, None, eligible and artist._owns_label(h)
        else:
            yield artist, entry, None, eligible


class _Legend:
    """Keep public handles rather than ids: replay and regrouping replace core objects."""

    def __init__(self, owner, opts, args, handles, labels, reverse):
        self.owner, self.opts = owner, opts
        self.axes = None if isinstance(owner, Figure) else owner
        self.selection = None
        if len(args) > 2 or (len(args) == 2 and (handles is not None or labels is not None)):
            raise TypeError('legend(): expected handles and labels only once')
        if len(args) == 2:
            handles, labels = args
        elif args:
            values = list(args[0])
            if handles is not None and labels is not None:
                raise TypeError('legend(): duplicate arguments')
            if handles is not None or (labels is None and all(isinstance(v, (str, numbers.Number)) for v in values)):
                labels = values
            else:
                handles = values
        self.reverse = reverse
        if handles is None and labels is None:
            return  # leave fully automatic collection to the core
        # Validate even hidden views before restricting explicit keys to drawable runs.
        self._explicit_handles = handles is not None
        batch_members = set()
        sources = self._sources(batch_members)
        if handles is None:
            handles = [h for h, _, eligible in sources.values() if eligible]
        handles = list(handles)
        if any(id(h) not in sources and id(h) not in batch_members for h in handles):
            raise ValueError('legend(): expected live, supported handles from this cell or figure')
        names = [None] * len(handles) if labels is None else [str(s) for s in labels]
        self.selection = list(zip(handles, names, strict=False))
        if reverse:
            self.selection.reverse()

    def _sources(self, batch_members=None):
        fig = self.owner if self.axes is None else self.axes.figure
        # sca() reorders fig.axes. Match the core: cell creation order, then
        # object id across the host and twins, preserving component order.
        sources = []
        for ax in fig.axes:
            host = ax._owner()
            if (self.axes is not None and host is not self.axes) or not ax.core._attached():
                continue
            # Membership survives a disabled marker or a batch without drawable runs.
            # Labels-only rows follow batch keys; explicit views follow their own ink.
            if batch_members is not None:
                for artist in dict.fromkeys(ax._artists.values()):
                    if isinstance(artist, _MarkBatch):
                        batch_members.update(map(id, artist._handles()))
            rebind = batch_members is None
            for handle, entry, component, eligible in _legend_sources(
                    ax, rebind and self._explicit_handles, rebind=rebind):
                oid = ax._zorders.object_id(entry)
                if oid is not None:
                    sources.append((host._creation, oid, handle, component, eligible))
        sources.sort(key=lambda item: item[:2])
        return {id(h): (h, dict(id=oid, component=component), eligible) for _, oid, h, component, eligible in sources}

    def apply(self, *, rebind=False):
        if self.selection is None:
            self.owner.core.legend(**self.opts)
            if self.reverse:
                self.owner.core._reverse_legend()
        else:
            sources = self._sources()
            entries = []
            for h, name in self.selection:
                if id(h) not in sources:
                    continue
                if _marker_key_fallback(h):
                    # The marker record can be unnamed when the line owns the automatic key.
                    name = name or h.get_label()
                if isinstance(h, (_MarkView, StemContainer)):
                    # An empty override would inherit a different row's core name.
                    name = name or h.get_label()
                    if not name:
                        continue
                if not name and isinstance(h, (_BoxArtist, _BoxStroke)):
                    # Only the primary handle may inherit the shared scatter's live name.
                    box = h.owner if isinstance(h, _BoxStroke) else h
                    if not box._owns_label(h):
                        continue
                entries.append(dict(sources[id(h)][1], label=name))
            if rebind:
                self.owner.core._rebind_legend(entries=entries)
            else:
                self.owner.core.legend(entries=entries, **self.opts)

    def get_texts(self):
        if self.owner._legend is not self:
            return []
        # As in get_legend_handles_labels(), omit private automatic labels.
        return [_StaticText(name) for name in self.owner.core._legend_labels()
                if self.selection is not None or not name.startswith('_')]

    def get_frame_on(self):
        if self.owner._legend is not self:
            return self.opts.get('frameon', True)
        return self.owner.core._legend_flags()[1]

    def get_visible(self):
        return self.owner._legend is self and self.owner.core._legend_flags()[0]

    def remove(self):
        if self.owner._legend is self:
            self.owner.remove_legend()


_DEFAULT_MARGIN = 0.05
_DEFAULT_TICK_COUNT = 7


class _AxisGroup:
    """The core shares margins and tick counts, including on twins, but has no getters."""

    def __init__(self, axes):
        self.members = {axes}
        self.margin = _DEFAULT_MARGIN
        self.tick_count = _DEFAULT_TICK_COUNT
        self.scale = self.limits = None
        # Matrix plots and inverted autoscale use fixed core limits without a user freeze.
        self.implicit_limits = None

    def limits_frozen(self):
        return (self.limits is not None and self.limits is not self.implicit_limits
                and not self.limits[0].endswith('_auto'))

    def leave(self, ax, axis):
        if len(self.members) == 1:
            return
        self.members.remove(ax)
        own = ax._axis_groups[axis] = _AxisGroup(ax)
        own.margin, own.tick_count = self.margin, self.tick_count
        own.scale, own.limits = self.scale, self.limits
        own.implicit_limits = self.implicit_limits
        own._restore_log(ax, axis)
        if len(self.members) == 1:
            self._restore_log(next(iter(self.members)), axis)

    def _restore_log(self, ax, axis):
        # When a singleton replays, cla() no longer has a sibling to copy.
        # Keep the group's last settings, not this layer's pre-share calls.
        shared = {f"set_{axis}{s}" for s in ("lim", "lim_auto", "scale", "margin", "tick_count")}
        ax._log[:] = [entry for entry in ax._log if entry[0] not in shared]
        ax._log.extend(e for e in (self.scale, self.limits) if e is not None)
        ax._log.append([f"set_{axis}margin", [self.margin], {}])
        ax._log.append([f"set_{axis}tick_count", [self.tick_count], {}])

    def join(self, other, axis):
        if self is other:
            return
        for ax in self.members:
            ax._axis_groups[axis] = other
        other.members.update(self.members)


class _AxesBase:
    _GRID_ON = False  # a new axes' grid
    _LINE = "line"  # the core's line call

    def __init__(self, figure, core):
        self.figure = figure
        self._creation = figure._next_axes
        figure._next_axes += 1
        self._legend = None
        self.core = core
        self._log = []  # [core method, args, kwargs]: everything this axes was told
        self._replays = 0  # a plain replay replaces core objects without relocating handles
        axes = "xyz" if isinstance(self, Axes3D) else "xy"
        self._axis_groups = {axis: _AxisGroup(self) for axis in axes}
        self._zorders = _ZorderMap(computed=isinstance(self, Axes3D))
        self._artists = {}  # (kind, index) -> artist, for pick events
        self._line_cycle = 0
        self._patch_cycle = 0
        self._drawn_cycles = None  # the two at the running call's last drawn object, see _zorder()
        self._cycle = None  # set_prop_cycle()'s colours; None is tab10
        self._grid_on = self._GRID_ON
        self._grid_minor = {}  # grid(which='minor'): minor / minor_color, kept across grid() calls
        self._xticks = self._yticks = self._zticks = None
        self._xticklabels = self._yticklabels = None
        self._style = {}  # AxesStyle fields set through this adapter (set_axes_style takes the whole struct)
        self.transData = _Transform("data")
        self.transAxes = _Transform("fraction")
        _adapters[id(core)] = self

    def cell_id(self):
        """Stable id within this figure, shared by a host and its twins."""
        return self.core.cell_id()

    def cell_zorder(self):
        """Whole-cell paint order, independent of artist zorders."""
        return self.core.cell_zorder()

    def set_cell_zorder(self, zorder):
        """Stack the cell and its twins by integer order, lowest first."""
        self.core.set_cell_zorder(zorder)
        self.figure._changed()

    def inset_axes(self, bounds, *, projection=None, polar=False, **kw):
        """Create an inset of any projection in this axes' data frame.

        ``bounds`` gives (left, bottom, width, height) in frame fractions, after
        aspect adjustment. Unlike matplotlib, the box includes decorations.
        Insets can nest, stay above their parent and survive cla(). Removing
        the parent detaches its entire subtree.
        """
        if self not in self.figure.axes:
            raise ValueError("inset_axes(): parent is not attached to this figure")
        return self.figure._add_cell("inset_axes", (bounds,), projection, polar, kw, parent=self)

    def position(self):
        """Return the whole cell rectangle in figure or parent data frame fractions."""
        return self.core.position()

    def set_position(self, rect):
        """Move the whole cell in bottom-left figure or parent frame fractions. Grid axes raise."""
        self.core.set_position(rect)
        self.figure._changed()

    def remove(self):
        """Detach this axes from its figure without deleting its data."""
        self.figure.delaxes(self)

    def _detach(self):
        _adapters.pop(id(self.core), None)
        for axis, group in self._axis_groups.items():
            group.leave(self, axis)
        if getattr(self, "_host", None) is not None:
            del self._host._twins[self._shared]
            self._host = self._shared = None
            self._zorders = self._zorders.split(self.core)

    def _coords(self, transform, method):
        if transform is None:
            return None
        if isinstance(transform, _Transform):
            return transform.coords
        raise ValueError(f"{method}(): sextant places text in ax.transData or ax.transAxes only")

    # --- the record ---

    def _invoke(self, entry):
        """One recorded call on the core: sextant's derived layer is module functions
        taking the core axes first, everything else a method."""
        method, args, kw = entry
        if method == 'empty_marks':
            return
        if "zorder" in kw:
            kw = {**kw, "zorder": self._zorders.rank(kw["zorder"])}
        fn = _DERIVED.get(method)
        if isinstance(entry, _DerivedCall):
            return entry.draw(self, fn(self.core, *args, **kw))
        if fn is not None:
            if method == "hist_hex":
                before = self.core.heatmap_tri_count()
            fn(self.core, *args, **kw)
            if method == "hist_hex" and self.core.heatmap_tri_count() == before:
                return  # all filtered: last_object() does not belong to this call
        else:
            getattr(self.core, method)(*args, **kw)
            if isinstance(entry, (_BoxLimits, _ViolinEntry, _IndicatorEntry)):
                entry.oid = self.core.last_object()
        if "zorder" in kw:
            self._zorders.add(self.core, entry)

    def _record_limit_scale(self, axis, group):
        # A panel edit can make these limits legal under a different scale.
        # Record the transition here, before the limits, including on detach.
        previous = group.scale[1][0] if group.scale else "linear"
        if isinstance(self, Axes):
            _, scale, base, threshold, factor = self.core._sampling_view(axis == "x", False)
            opts = dict(base=base, linthresh=threshold, linscale=factor)
            recorded = dict(base=10.0, linthresh=1.0, linscale=1.0)
            if group.scale:
                recorded.update(group.scale[2])
            if scale == previous and opts == recorded:
                return
        else:  # 3D exposes only the scale kind.
            scale = getattr(self.core, f"{axis}scale")()
            if scale == previous:
                return
            opts = {}
        group.scale = [f"set_{axis}scale", [scale.value], opts]
        self._log.append(group.scale)

    def _call(self, method, *args, **kw):
        entry = [method, list(args), kw]
        if method in ('indicate_inset', 'indicate_inset_zoom'):
            entry = _IndicatorEntry(entry)
        self._invoke(entry)
        if method == "set_aspect" and isinstance(self, Axes):
            self._log[:] = [e for e in self._log if e[0] != method]
        if isinstance(self, (Axes, Axes3D)) and method.startswith(("set_x", "set_y", "set_z")):
            axis, field = method[4], method[5:]
            if field in ("lim", "lim_auto"):
                group = self._axis_groups[axis]
                if field == "lim":
                    self._record_limit_scale(axis, group)
                group.limits = entry
            elif field == "scale":
                group = self._axis_groups[axis]
                group.scale = entry
                # The core drops incompatible fixed limits on switching to log.
                # Even switching back to linear must not resurrect them on detach.
                if args[0] == "log" and group.limits and any(v <= 0 for v in group.limits[1]):
                    group.limits = None
        self._log.append(entry)
        self.figure._changed()
        return entry

    def _owner(self, axis=None):
        """The adapter that holds `axis`'s calls ("x"/"y"; None = the cell's title,
        frame and background): a twin's host for its shared axis and the cell, as
        sextant forwards them, else this one."""
        host = getattr(self, "_host", None)
        if host is None or (axis is not None and axis != self._shared):
            return self
        return host

    def _set_style(self, **fields):
        """Fields of the axes style, merged into what this adapter already set (sextant's
        set_axes_style() replaces the whole struct). On a twin, the host's fields go
        through the host's record; the twin's call then rewrites the host's fields, so
        the host's are sent again after it."""
        host = getattr(self, "_host", None)
        if host is not None:
            to_host = {k: v for k, v in fields.items() if _host_style(k, self._shared)}
            fields = {k: v for k, v in fields.items() if k not in to_host}
            if to_host:
                host._set_style(**to_host)
            if not fields:
                return
        style = self._style.copy()
        for key, value in fields.items():
            if value is _RESET_STYLE:
                style.pop(key, None)
            else:
                style[key] = value
        self._call("set_axes_style", **style)
        self._style = style
        if host is not None:
            host._restyle()

    def _restyle(self):
        """Send this adapter's style again, unrecorded (a twin's style call reset it)."""
        self.core.set_axes_style(**self._style)
        self.figure._changed()

    _z = None  # the running plotting call's zorder (_zorder)

    def _add(self, kind, method, *args, **kw):
        """A plotting call; returns (index, entry)."""
        if self._z is not None and (kind != "text" or isinstance(self, Axes3D)):
            kw.setdefault("zorder", self._z)
        index = getattr(self.core, f"{kind}_count")()
        entry = self._call(method, *map(_record_value, args), **_record_value(kw))
        self._drawn_cycles = self._line_cycle, self._patch_cycle
        return index, entry

    @_deferred
    def _rebuild(self, locate=False):
        """Clear the core and replay the log. With `locate`, also return {id(entry): (kind,
        index)} for each entry that made an object (the replay's indices)."""
        for artist in dict.fromkeys(self._artists.values()):
            if isinstance(artist, _ViolinBody) or (isinstance(artist, _BoxArtist) and artist._kind == 'scatter'):
                artist._sync()
        skip = set()
        if isinstance(self, Axes):
            self._sync_indicators()  # prune detached references before clearing the real axes
            self._sync_aspect(skip)
        self._replays += 1
        self.core._replay_clear()
        # cla() keeps shared limits and scales, but resets the group's margin and tick count.
        # Restore them once; this member's log can predate a change on another member.
        for axis, group in self._axis_groups.items():
            if len(group.members) > 1:
                getattr(self.core, f"set_{axis}margin")(group.margin)
                getattr(self.core, f"set_{axis}tick_count")(group.tick_count)
                skip.update(f"set_{axis}{field}" for field in ("lim", "lim_auto", "scale", "margin", "tick_count"))
        drawn = [e for e in self._log if ("empty_hexbin", id(e)) not in self._artists]
        self._zorders.clear(self.core, drawn, keep_gaps=locate)
        where = {}
        if locate:
            kinds = [n[:-6] for n in dir(self.core)
                     if n.endswith("_count") and not n.startswith("set_") and n != "plane_count"]
            seen = dict.fromkeys(kinds, 0)
        for entry in self._log:
            if entry[0] in skip:
                continue
            children = self._invoke(entry)
            if locate:
                if children:
                    where.update(children)
                for k in kinds:
                    n = getattr(self.core, f"{k}_count")()
                    if n != seen[k]:
                        where[id(entry)] = (k, seen[k])
                        seen[k] = n
        if not locate and isinstance(self, Axes):
            self._sync_indicators()
        host = getattr(self, "_host", None)
        if host is not None:  # a twin's replayed style calls reset the host's fields
            host._restyle()
        if not locate:
            self._refresh_legends()
            self.figure._changed()
        return where

    def _refresh_legends(self):
        if self not in self.figure.axes:
            return
        cell = self._owner()._legend
        if cell is not None and cell.selection is not None:
            cell.apply(rebind=True)
        legend = self.figure._legend
        if legend is not None and legend.selection is not None:
            legend.apply(rebind=True)

    @_deferred
    def _remove_artist(self, artist):
        if isinstance(artist, InsetIndicator):
            artist._check()
        parts = artist._parts()
        gone = {id(e) for _, _, e in parts}
        if artist._index is None or not all(any(e is x for x in self._log) for _, _, e in parts):
            raise ValueError("remove(): the artist is not in its axes (removed already, or cleared)")
        live = {id(a): a for a in self._artists.values() if a is not artist}
        self._log[:] = [e for e in self._log if id(e) not in gone]
        self._reindex(live.values())
        artist._index = None
        self._refresh_legends()
        self.figure._changed()
        if self.figure._mappable is artist:
            self.figure._mappable = None

    def _pick_artist(self, kind, index, oid):
        artist = self._artists.get((kind, index))
        if kind not in ('line', 'scatter', 'fill') or not isinstance(self, Axes):
            return artist, index

        # Direct core removal shifts indices without relocating pyplot handles.
        # Decode packed vertices only against the part that owns this id.
        def match(owner):
            for k, i, entry in owner._parts():
                if k == kind and self._zorders.matches(entry, oid):
                    return owner, i

        if artist is not None and (part := match(artist)):
            return part
        for owner in dict.fromkeys(a for (k, _), a in self._artists.items() if k == kind):
            if part := match(owner):
                return part
        return None, index

    def _reindex(self, live):
        """Relocate handles after removing or regrouping objects in the log."""
        where = self._rebuild(locate=True)
        self._artists.clear()
        for a in live:
            if isinstance(a, InsetIndicator) and a._index is None:
                continue  # its inset was removed directly on the core
            a._relocate(where)
            for kind, index, _ in a._parts():
                self._artists[(kind, index)] = a

    def _next_color(self, patches=False):
        # matplotlib's rule, not sextant's single per-axes cycle: lines and
        # patches count separately, so every call passes its colour explicitly.
        if patches:
            i, self._patch_cycle = self._patch_cycle, self._patch_cycle + 1
        else:
            i, self._line_cycle = self._line_cycle, self._line_cycle + 1
        return self._cycle_color(i)

    def _cycle_color(self, i):
        if self._cycle is not None:
            return self._cycle[i % len(self._cycle)]
        return _hex(TAB10[i % 10])

    def set_prop_cycle(self, *args, **kw):
        """set_prop_cycle(color=[...]), set_prop_cycle(cycler(color=[...])) or
        set_prop_cycle(None) (back to tab10). Colours only: sextant cycles nothing else.
        Restarts the cycle, as matplotlib does."""
        if len(args) == 1 and args[0] is None and not kw:
            colors = None
        else:
            if len(args) == 1 and hasattr(args[0], "by_key"):  # a cycler
                kw = {**args[0].by_key(), **kw}
            elif len(args) == 2:
                kw = {args[0]: args[1], **kw}
            elif args:
                raise TypeError("set_prop_cycle(): a cycler, None, or color=[...]")
            colors = _pop(kw, "color", "c")
            if kw:
                raise TypeError(f"set_prop_cycle(): sextant cycles colors only, not {sorted(kw)}")
            if colors is None or not len(colors):
                raise ValueError("set_prop_cycle(): color= needs at least one colour")
            colors = [to_rgba(c) for c in colors]
        self._cycle = colors
        self._line_cycle = self._patch_cycle = 0

    def _apply_rc(self):
        """What a new (or cleared) axes takes from rcParams, for the keys a script changed."""
        rc = _rc.rcParams
        if rc.changed("axes.prop_cycle"):
            self._cycle = [to_rgba(c) for c in rc["axes.prop_cycle"].colors]
        if rc.changed("axes.facecolor"):
            self._set_style(background=to_rgba(rc["axes.facecolor"]))
        if rc.changed("axes.grid") and rc["axes.grid"] and type(self) is Axes:
            self.grid(True)

    def cla(self):
        self.core.cla()
        self._legend = None
        for group in self._axis_groups.values():
            group.margin = _DEFAULT_MARGIN
            group.tick_count = _DEFAULT_TICK_COUNT
            if len(group.members) == 1:
                group.scale = group.limits = None
        self._zorders.clear(self.core)
        self._log.clear()
        for artist in self._artists.values():
            artist._index = None  # a kept handle must not reach a later object at its index
        self._artists.clear()
        if getattr(self.figure._mappable, "axes", None) is self:
            self.figure._mappable = None
        self._line_cycle = self._patch_cycle = 0
        self._cycle = None
        self._grid_on = self._GRID_ON
        self._xticks = self._yticks = self._zticks = None
        self._xticklabels = self._yticklabels = None
        self._grid_minor = {}
        self._style.clear()
        self._apply_rc()
        self.figure._changed()

    clear = cla

    # --- decoration ---

    def _title(self, method, label, fontsize, kw):
        if isinstance(fontsize, dict):  # matplotlib's positional fontdict
            kw = {**fontsize, **kw}
            fontsize = None
        _drop_ignored(kw)
        _no_parse_math(kw, method)
        for k in ("fontdict", "loc", "pad", "labelpad", "fontweight", "weight", "y"):
            kw.pop(k, None)
        size = _pop(kw, "fontsize", "size", default=fontsize)
        color = _pop(kw, "color", "c")
        if kw:
            raise TypeError(f"{method}(): unsupported keyword(s) {sorted(kw)}")
        args = (label,) if size is None else (label, float(size) * PT)
        # A twin's title and its shared axis' title are the host's (sextant forwards them).
        owner = self._owner({"set_title": None, "set_xtitle": "x", "set_ytitle": "y"}.get(method, "z"))
        # The size lives in the axes style, so keep it in the record that set_axes_style()
        # resends whole (else a later tick_params() reset it); the call sets it either way.
        if size is None:
            owner._style.pop(_TITLE_SIZE[method], None)
        else:
            owner._style[_TITLE_SIZE[method]] = float(size) * PT
        owner._call(method, *args)
        if color is not None:  # the colour is a style field, which the title call leaves alone
            self._set_style(**{_TITLE_SIZE[method].replace("fontsize", "color"): to_rgba(color)})

    def set_title(self, label, fontsize=None, **kw):
        self._title("set_title", label, fontsize, kw)

    def get_title(self):
        return self.core.title()

    def set_xlabel(self, xlabel, fontsize=None, **kw):
        self._title("set_xtitle", xlabel, fontsize, kw)

    def get_xlabel(self):
        return self.core.xtitle()

    def set_ylabel(self, ylabel, fontsize=None, **kw):
        self._title("set_ytitle", ylabel, fontsize, kw)

    def get_ylabel(self):
        return self.core.ytitle()

    def _lim(self, axis, left, right, kw):
        left = _pop(kw, "left", "bottom", "zmin", "xmin", "ymin", default=left)
        right = _pop(kw, "right", "top", "zmax", "xmax", "ymax", default=right)
        kw.pop("emit", None), kw.pop("auto", None)
        if kw:
            raise TypeError(f"set_{axis}lim(): unsupported keyword(s) {sorted(kw)}")
        if left is not None and right is None and np.ndim(left) == 1:
            left, right = left
        lo, hi = getattr(self.core, f"{axis}lim")()
        lo = lo if left is None else float(left)
        hi = hi if right is None else float(right)
        self._call(f"set_{axis}lim", lo, hi)
        return lo, hi

    def set_xlim(self, left=None, right=None, **kw):
        return self._lim("x", left, right, kw)

    def get_xlim(self):
        return self.core.xlim()

    def set_ylim(self, bottom=None, top=None, **kw):
        return self._lim("y", bottom, top, kw)

    def get_ylim(self):
        return self.core.ylim()

    def _set_implicit_limits(self, axis, lo, hi):
        entry = self._call(f"set_{axis}lim", lo, hi)
        if isinstance(self, Axes):
            self._axis_groups[axis].implicit_limits = entry

    def autoscale(self, enable=True, axis="both", tight=None):
        """Follow the data (True), freeze today's limits (False), or keep the mode
        (None). tight=True removes the padding of the 2D axes set to follow, or of
        both with None. An inverted axis stays inverted: it takes the data's limits
        once and does not follow data added later."""
        axes = ("x", "y", "z") if isinstance(self, Axes3D) else ("x", "y")
        if axis != "both" and axis not in axes:
            raise ValueError(f"autoscale(): axis must be one of {(*axes, 'both')}, not {axis!r}")
        selected = axes if axis == "both" else (axis,)
        if tight and isinstance(self, Axes) and (enable is None or enable):
            for name in axes if enable is None else selected:
                self._set_margin(name, 0.0)
        if enable is None:
            return
        for name in selected:
            if isinstance(self, PolarAxes):
                if name == "x":  # theta is a sector, not an automatic range
                    continue
                name = "r"
            lo, hi = getattr(self.core, f"{name}lim")()
            if enable:
                self._call(f"set_{name}lim_auto")
                if lo > hi:  # the core's automatic limits always ascend
                    self._set_implicit_limits(name, *reversed(getattr(self.core, f"{name}lim")()))
            else:
                self._call(f"set_{name}lim", lo, hi)

    def margins(self, *margins, x=None, y=None, tight=True):
        """Get (xmargin, ymargin), or set one or both without changing fixed limits.
        sextant pads the data range directly, without rounding it to ticks."""
        if margins:
            if x is not None or y is not None:
                raise TypeError("margins(): give positional margins or x=/y=, not both")
            if len(margins) > 2:
                raise TypeError("margins(): expected at most two positional margins")
            x, y = margins[0], margins[-1]
        if x is None and y is None:
            if tight is not True:
                warnings.warn(f"margins(): ignoring tight={tight!r} when reading them", stacklevel=2)
            return self.get_xmargin(), self.get_ymargin()
        if x is not None:
            self.set_xmargin(x)
        if y is not None:
            self.set_ymargin(y)

    def _margin_group(self, axis):
        if not isinstance(self, Axes):
            raise NotImplementedError("sextant has margins on 2D Cartesian axes only")
        return self._axis_groups[axis]

    def _set_margin(self, axis, value):
        group = self._margin_group(axis)
        value = float(value)
        self._call(f"set_{axis}margin", value)
        group.margin = value

    def set_xmargin(self, m):
        self._set_margin("x", m)

    def set_ymargin(self, m):
        self._set_margin("y", m)

    def get_xmargin(self):
        return self._margin_group("x").margin

    def get_ymargin(self):
        return self._margin_group("y").margin

    def invert_yaxis(self):
        lo, hi = self.core.ylim()
        if isinstance(self, Axes) and not self._axis_groups["y"].limits_frozen():
            self._set_implicit_limits("y", hi, lo)
        else:
            self._call("set_ylim", hi, lo)

    def invert_xaxis(self):
        lo, hi = self.core.xlim()
        self._call("set_xlim", hi, lo)

    def get_xbound(self):
        lo, hi = self.core.xlim()
        return (lo, hi) if lo <= hi else (hi, lo)

    def get_ybound(self):
        lo, hi = self.core.ylim()
        return (lo, hi) if lo <= hi else (hi, lo)

    def set_xbound(self, lower=None, upper=None):
        """Like set_xlim(), but the axis keeps its direction (an inverted axis stays inverted)."""
        self._bound("x", lower, upper)

    def set_ybound(self, lower=None, upper=None):
        self._bound("y", lower, upper)

    def _bound(self, axis, lower, upper):
        if upper is None and lower is not None and np.ndim(lower) == 1:
            lower, upper = lower
        cur = self.get_xbound() if axis == "x" else self.get_ybound()
        inverted = self.xaxis_inverted() if axis == "x" else self.yaxis_inverted()
        lo = cur[0] if lower is None else float(lower)
        hi = cur[1] if upper is None else float(upper)
        lo, hi = min(lo, hi), max(lo, hi)
        self._lim(axis, *((hi, lo) if inverted else (lo, hi)), {})

    def xaxis_inverted(self):
        lo, hi = self.core.xlim()
        return lo > hi

    def yaxis_inverted(self):
        lo, hi = self.core.ylim()
        return lo > hi

    def _tick_values(self, axis):
        owner = self._owner(axis)
        ticks = getattr(owner, f"_{axis}ticks")
        if ticks is None:
            raise RuntimeError(f"get_{axis}ticks(): the ticks are automatic -- sextant chooses them when "
                               f"it draws, so there are none to read; set_{axis}ticks() first")
        return owner, ticks

    def get_xticks(self, minor=False):
        return self._tick_values("x")[1].copy() if not minor else np.empty(0)

    def get_yticks(self, minor=False):
        return self._tick_values("y")[1].copy() if not minor else np.empty(0)

    def _tick_labels(self, axis, minor):
        owner, ticks = self._tick_values(axis)
        if minor:
            return []
        given = getattr(owner, f"_{axis}ticklabels", None)
        texts = given if given else [f"{t:g}" for t in ticks]
        return [_StaticText(s) for s in texts]

    def get_xticklabels(self, minor=False, which=None):
        return self._tick_labels("x", minor)

    def get_yticklabels(self, minor=False, which=None):
        return self._tick_labels("y", minor)

    # --- what is on the axes ---

    # Artist kind -> the list matplotlib files it under. A bar's container stands for its rectangles.
    _FILES = {
        "line": "lines", "axline": "lines", "path3d": "lines",
        "text": "texts",
        "bar": "patches", "axspan": "patches", "pie": "patches", "shape_circle": "patches",
        "shape_wedge": "patches", "shape_poly": "patches",
        "heatmap": "images", "heatmap_tri": "images",
    }

    def _filed(self, name):
        return tuple(
            h for a in dict.fromkeys(self._artists.values()) for h in a._children()
            if (getattr(h, "_file", None) or self._FILES.get(a._kind, "collections")) == name
        )

    lines = property(lambda self: self._filed("lines"))
    texts = property(lambda self: self._filed("texts"))
    patches = property(lambda self: self._filed("patches"))
    collections = property(lambda self: self._filed("collections"))
    images = property(lambda self: self._filed("images"))

    def get_lines(self):
        return list(self.lines)

    def get_children(self):
        if isinstance(self, Axes):
            self._sync_indicators()
        out = [h for a in dict.fromkeys(self._artists.values()) for h in a._children()]
        out += [a for a in (getattr(self, "xaxis", None), getattr(self, "yaxis", None)) if a is not None]
        return out

    def get_legend_handles_labels(self):
        # A line with markers is filed twice, once per core object.
        # Heatmaps use a colorbar, not a legend key.
        handles = [h for a in dict.fromkeys(self._artists.values()) if not isinstance(a, (AxesImage, InsetIndicator))
                   for h in a._handles()]
        handles = [h for h in handles if h.get_label() and not h.get_label().startswith("_")]
        return handles, [a.get_label() for a in handles]

    def get_legend(self):
        return self._owner()._legend

    def remove_legend(self):
        owner = self._owner()
        owner.core.remove_legend()
        owner._legend = None
        owner.figure._changed()

    def get_facecolor(self):
        return self._style.get("background", (1.0, 1.0, 1.0, 1.0))

    def get_visible(self):
        return True

    def locator_params(self, axis="both", tight=None, **kw):
        """Set the target interval count for automatic ticks. Like autoscale_view,
        tight keeps margins and fixed limits; sextant never rounds limits to ticks."""
        if not isinstance(self, Axes):
            raise NotImplementedError("locator_params(): sextant supports 2D Cartesian axes only")
        if axis not in ("x", "y", "both"):
            raise ValueError(f"locator_params(): axis must be 'x', 'y' or 'both', not {axis!r}")
        unsupported = kw.keys() - {"nbins"}
        if unsupported:
            raise TypeError(f"locator_params(): unsupported keyword(s) {sorted(unsupported)}")
        if not kw:
            return
        bins = kw["nbins"]
        count = _DEFAULT_TICK_COUNT if bins == "auto" else operator.index(bins)
        for name in ("x", "y") if axis == "both" else (axis,):
            self._call(f"set_{name}tick_count", count)
            self._axis_groups[name].tick_count = count

    def tick_params(self, axis="both", which="major", reset=False, **kw):
        raise TypeError(f"tick_params(): unsupported on {type(self).__name__} (2D Cartesian only); keywords {sorted(kw)}")

    def _ticks(self, axis, ticks, labels, kw):
        owner = self._owner(axis)
        if owner is not self:  # a twin's shared axis is its host's
            return owner._ticks(axis, ticks, labels, kw)
        _check_tick_options(axis, kw)
        ticks = _vec(ticks).copy()  # recorded: not the caller's array
        labels = [str(s) for s in labels] if labels is not None else None
        if labels == []:  # no labels, as in matplotlib; the core would write the numbers
            labels = [""] * len(ticks)
        if labels and len(labels) != len(ticks):
            raise ValueError(f"set_{axis}ticks(): {len(labels)} labels for {len(ticks)} ticks")
        setattr(self, f"_{axis}ticks", ticks)
        setattr(self, f"_{axis}ticklabels", labels)
        self._call(f"set_{axis}ticks", ticks, labels or [])
        # An empty list means "no ticks" here as in matplotlib (sextant's own set_xticks([]) means
        # "automatic", which is why this goes through the style's show_{axis}ticks).
        show = bool(len(ticks))
        if self._style.get(f"show_{axis}ticks", True) != show:
            self._set_style(**{f"show_{axis}ticks": show})

    def set_xticks(self, ticks, labels=None, **kw):
        self._ticks("x", ticks, labels, kw)

    def set_yticks(self, ticks, labels=None, **kw):
        self._ticks("y", ticks, labels, kw)

    def set_facecolor(self, color):
        self._set_style(background=to_rgba(color))

    set_axis_bgcolor = set_facecolor

    def _set_ticklabels(self, axis, labels, kw):
        if kw.pop("minor", False):
            raise NotImplementedError(f"set_{axis}ticklabels(): sextant's minor ticks have no labels")
        ticks = getattr(self._owner(axis), f"_{axis}ticks")
        if ticks is None:
            raise ValueError(f"set_{axis}ticklabels(): set_{axis}ticks() first -- sextant labels explicit ticks")
        fontdict = kw.pop("fontdict", None)
        text = {**kw, **(fontdict or {})}  # fontdict wins, as in matplotlib
        if unsupported := text.keys() - {"rotation"}:
            raise TypeError(f"set_{axis}ticklabels(): unsupported keyword(s) {sorted(unsupported)}")
        rotation = text.get("rotation", 0.0)
        if "rotation" in text:
            if isinstance(self, Axes):
                rotation = _tick_rotation(rotation)  # a bad angle must not leave the new labels behind
            else:
                self.tick_params(axis=axis, rotation=rotation)  # raises
        self._ticks(axis, ticks, labels, {})
        if "rotation" in text:
            self.tick_params(axis=axis, rotation=rotation)

    def set_xticklabels(self, labels, **kw):
        self._set_ticklabels("x", labels, kw)

    def set_yticklabels(self, labels, **kw):
        self._set_ticklabels("y", labels, kw)

    def grid(self, visible=None, which="major", axis="both", **kw):
        _drop_ignored(kw)
        color = _pop(kw, "color", "c")
        alpha = kw.pop("alpha", None)
        opts = {}
        if color is not None or alpha is not None:
            opts["color"] = to_rgba(color if color is not None else (0.8, 0.8, 0.8), alpha)
        ls = _linestyle(_pop(kw, "linestyle", "ls"))
        if ls is not None:
            opts["linestyle"] = ls
        lw = _pop(kw, "linewidth", "lw")
        if lw is not None:
            opts["linewidth"] = float(lw) * PT
        if kw:
            raise TypeError(f"grid(): unsupported keyword(s) {sorted(kw)}")
        if which not in ("major", "minor", "both"):
            raise ValueError(f"grid(): which must be 'major', 'minor' or 'both', not {which!r}")
        if which == "minor":
            # sextant's minor lines take the major lines' style and width, and come
            # with the major grid: which='minor' sets their visibility and colour.
            if visible is None:
                visible = True if opts else not self._grid_minor.get("minor", False)
            self._grid_minor["minor"] = bool(visible)
            if "color" in opts:
                self._grid_minor["minor_color"] = opts.pop("color")
            on = self._grid_on or self._grid_minor["minor"]
        else:
            if visible is None:
                visible = True if opts else not self._grid_on
            self._grid_on = bool(visible)
            if which == "both":
                self._grid_minor["minor"] = self._grid_on
                if "color" in opts:
                    self._grid_minor["minor_color"] = opts["color"]
            on = self._grid_on
        self._call("grid", on, **opts, **self._grid_minor)

    @_deferred
    def legend(self, *args, handles=None, labels=None, reverse=False, loc=None, fontsize=None, frameon=None,
               ncols=None, ncol=None, title=None, title_fontsize=None, title_color=None, bbox_to_anchor=None,
               borderaxespad=None, **kw):
        """Replace this legend. Select live handles, labels in plot order, or both; never rename artists."""
        for k in ("shadow", "fancybox", "framealpha", "handlelength", "markerscale", "numpoints", "scatterpoints"):
            kw.pop(k, None)
        opts = {k: kw.pop(k) for k in ("margin", "offset_x", "offset_y") if k in kw}
        if kw:
            raise TypeError(f"legend(): unsupported keyword(s) {sorted(kw)}")
        if loc is None:
            loc = "best"
        if isinstance(loc, (int, np.integer)):
            if not 0 <= loc < len(_LOC_CODES):
                raise ValueError("legend(): loc code must be between 0 and 10")
            loc = _LOC_CODES[loc]
        if fontsize is not None:
            opts["fontsize"] = _fontsize(fontsize)
        if borderaxespad is not None:
            opts["margin"] = float(borderaxespad) * opts.get("fontsize", 10.0)
        if not isinstance(loc, str):
            # A pair as loc denotes the lower-left corner itself, without padding.
            if bbox_to_anchor is not None:
                raise ValueError("legend(): use either a point loc or bbox_to_anchor")
            bbox_to_anchor, loc = loc, "lower left"
            opts["margin"] = 0.0
        opts["anchor"] = _LOC.get(loc, loc)
        if bbox_to_anchor is not None:
            try:
                x, y = bbox_to_anchor
                x, y = float(x), float(y)
            except (TypeError, ValueError) as exc:
                raise ValueError("legend(): expected an (x, y) point, not an anchor rectangle") from exc
            if not math.isfinite(x) or not math.isfinite(y):
                raise ValueError("legend(): anchor coordinates must be finite")
            opts.update(anchor_x=x, anchor_y=y)
        if ncols is not None or ncol is not None:
            opts["ncols"] = operator.index(ncols if ncols is not None else ncol)
            if opts["ncols"] < 0:
                raise ValueError("legend(): ncols must be non-negative")
        if title is not None:
            opts["title"] = str(title)
        if title_fontsize is not None:
            opts["title_fontsize"] = _fontsize(title_fontsize)
        if title_color is not None:
            opts["title_color"] = to_rgba(title_color)
        if frameon is not None:
            opts["frameon"] = bool(frameon)
        owner = self._owner()
        legend = _Legend(owner, opts, args, handles, labels, reverse)
        legend.apply()
        owner._legend = legend
        owner.figure._changed()
        return legend

    def set(self, **kw):
        """ax.set(title=..., xlabel=..., xlim=..., ...)."""
        for key, value in kw.items():
            setter = getattr(self, f"set_{key}", None)
            if setter is None:
                raise AttributeError(f"set(): no set_{key}")
            setter(*value) if key.endswith("lim") and np.ndim(value) == 1 else setter(value)


class SecondaryAxis:
    """A converted edge, not a plotting axes. Use .core for native styling."""

    def __init__(self, parent, core):
        self._parent = parent
        self.core = core

    def _edit(self, method, *args, **kw):
        if not self.core.attached():
            raise ValueError("secondary axis is detached")
        getattr(self.core, method)(*args, **kw)
        self._parent.figure._changed()

    def remove(self):
        self._edit("remove")

    def set_visible(self, visible):
        self._edit("set_visible", bool(visible))

    def get_visible(self):
        return self.core.visible()

    def _label(self, label):
        self._edit("set_title", str(label))

    def _get_label(self):
        return self.core.title()

    def _ticks(self, ticks, labels=None):
        self._edit("set_ticks", ticks, [] if labels is None else list(map(str, labels)))

    def _scale(self, value, **kw):
        self._edit("set_scale", value, **kw)


class _SecondaryX(SecondaryAxis):
    set_xlabel = SecondaryAxis._label
    get_xlabel = SecondaryAxis._get_label
    set_xticks = SecondaryAxis._ticks
    set_xscale = SecondaryAxis._scale


class _SecondaryY(SecondaryAxis):
    set_ylabel = SecondaryAxis._label
    get_ylabel = SecondaryAxis._get_label
    set_yticks = SecondaryAxis._ticks
    set_yscale = SecondaryAxis._scale


class Axes(_AxesBase):
    """A 2D axes, matplotlib style, over a core sextant.Axes (``.core``)."""

    _SERIES = {"line", "ecdf", "scatter", "scatter_z", "bar", "hist", "fill", "stack", "quiver",
               "axline", "axspan", "pie", "shape_circle", "shape_poly", "shape_wedge"}

    def __init__(self, figure, core):
        super().__init__(figure, core)
        self._span = None  # ((rows, cols), first cell, last cell) on the figure's grid
        # The core owns attached edges. Never keep a removed sampled table alive.
        self._secondary = weakref.WeakValueDictionary()
        self._twins = {}  # "x"/"y" -> the twinx()/twiny() adapter, in the order made
        self._host = None  # on a twin: the axes it twins
        self._shared = None  # on a twin: the axis it shares with its host, "x" or "y"
        self._apply_rc()

    # --- plot --------------------------------------------------------------------

    @_zorder(2)
    @_takes_visible
    def line(self, *args, **kw):
        """line([x], y, [fmt], [x2], y2, [fmt2], ..., **kwargs): matplotlib's plot(),
        named after sextant's line(); plot is an alias. Returns a list of Line2D."""
        _drop_ignored(kw)
        scalex = kw.pop("scalex", True)
        scaley = kw.pop("scaley", True)
        del scalex, scaley
        args = _plot_data(args, kw.pop("data", None), kw)
        lines = []
        for x, y, fmt in _plot_groups(args):
            ys = _polygon_columns(y, 'plot')
            xs = np.arange(len(ys), dtype=float)[:, None] if x is None else _polygon_columns(x, 'plot')
            nx, ny = xs.shape[1], ys.shape[1]
            if len(xs) != len(ys) or (nx != ny and min(nx, ny) != 1):
                raise ValueError("plot(): x and y need matching rows and compatible column counts")
            if nx and ny:
                lines.extend(self._line(xs[:, j % nx], ys[:, j % ny], fmt, dict(kw)) for j in range(max(nx, ny)))
        return lines

    plot = line

    def step(self, x, y, *args, where="pre", data=None, **kw):
        """matplotlib's step(): plot() with drawstyle 'steps-<where>' ('pre', 'mid' or
        'post'). Returns a list of Line2D."""
        if where not in ("pre", "mid", "post"):
            raise ValueError(f"step(): where must be 'pre', 'mid' or 'post', not {where!r}")
        kw["drawstyle"] = "steps-" + where
        return self.line(x, y, *args, data=data, **kw)

    @_replace_data(names=("y", "xmin", "xmax", "colors"), label="y")
    @_zorder(2)
    def hlines(self, y, xmin, xmax, colors=None, linestyles="solid", *, label="", **kwargs):
        """Horizontal segments as one LineCollection. Endpoints may be scalar."""
        return self._segments(False, y, xmin, xmax, colors, linestyles, label, kwargs)

    @_replace_data(names=("x", "ymin", "ymax", "colors"), label="x")
    @_zorder(2)
    def vlines(self, x, ymin, ymax, colors=None, linestyles="solid", *, label="", **kwargs):
        """Vertical segments as one LineCollection. Endpoints may be scalar."""
        return self._segments(True, x, ymin, ymax, colors, linestyles, label, kwargs)

    def _segments(self, vertical, fixed, start, stop, colors, linestyles, label, kw):
        colors = _mark_colors(_pop(kw, 'color', 'edgecolor', 'edgecolors', default=colors), self._c0())
        style = _mark_style(_pop(kw, 'linewidths', 'linewidth', 'lw'), _pop(kw, 'linestyle', 'ls', default=linestyles),
                            kw.pop('alpha', None), self._z, kw.pop('visible', True))
        _mark_keywords(kw)
        points = _segments(vertical, *(_mark_array(a).ravel() for a in (fixed, start, stop)))
        collection = LineCollection(points, colors, style)
        _MarkBatch(self, [collection], label)
        return collection

    @_replace_data(names=("positions", "lineoffsets", "linelengths", "linewidths", "colors", "linestyles"))
    @_zorder(2)
    def eventplot(self, positions, *, orientation="horizontal", lineoffsets=1, linelengths=1, linewidths=None,
                  colors=None, alpha=None, linestyles="solid", data=None, **kwargs):
        """A list of EventCollections. A scalar offset spaces multiple rows from zero."""
        if hasattr(positions, '__array__'):
            # Object arrays can hold rows of different lengths. Convert each row separately.
            positions = np.asanyarray(positions)
        elif np.iterable(positions):
            positions = list(positions)
        if not np.iterable(positions) or not any(np.iterable(p) for p in positions):
            positions = [positions]
        n = len(positions)

        def rows(value, name):
            items = [value] if isinstance(value, str) or not np.iterable(value) else list(value)
            if len(items) == 1:
                if name == 'lineoffsets' and n > 1:
                    return np.arange(n) * float(items[0])
                return items * n
            if len(items) != n:
                raise ValueError(f"eventplot(): {name} must be scalar or one per row")
            return items

        offsets = rows(_mark_array(lineoffsets), 'lineoffsets')
        lengths = rows(_mark_array(linelengths), 'linelengths')
        colors = rows(_mark_colors(kwargs.pop('color', colors), self._c0()), 'colors')
        widths = rows(_pop(kwargs, 'linewidth', 'lw', default=linewidths), 'linewidths')
        styles = rows(_pop(kwargs, 'linestyle', 'ls', default=linestyles), 'linestyles')
        alphas = rows(alpha, 'alpha')
        label, visible = kwargs.pop('label', None), bool(kwargs.pop('visible', True))
        _mark_keywords(kwargs)
        views = []
        for i, pos in enumerate(positions):
            style = _mark_style(widths[i], styles[i], alphas[i], self._z, visible)
            views.append(EventCollection(pos, orientation, offsets[i], lengths[i], colors[i], style))
        _MarkBatch(self, views.copy(), label)
        return views

    @_replace_data
    @_zorder(2)
    def stem(self, *args, linefmt=None, markerfmt=None, basefmt=None, bottom=0, label=None, orientation="vertical",
             data=None, zorder=None, visible=True):
        """stem([locs,] heads[, linefmt]) -> StemContainer(markerline, stemlines, baseline)."""
        vertical = _mark_orientation(orientation)
        args = list(args)
        if len(args) > 1 and isinstance(args[-1], str):
            if linefmt is not None:
                raise TypeError("stem(): linefmt given twice")
            linefmt = args.pop()
        if len(args) not in (1, 2):
            raise TypeError("stem(): expected [locs,] heads[, linefmt]")
        heads = _mark_array(args[-1]).ravel()
        locs = _mark_array(args[0]).ravel() if len(args) == 2 else np.arange(len(heads), dtype=float)
        if len(heads) != len(locs) or not len(heads):
            raise ValueError("stem(): locs and heads must have the same nonzero length")
        bottom = _mark_scalar(bottom)
        ls, _, color = ('-', None, self._c0()) if linefmt is None else _mark_fmt(linefmt)
        ms, marker, mc = _mark_fmt('o' if markerfmt is None else markerfmt or ' ')
        bs, bm, bc = ('-', None, self._cycle_color(3)) if basefmt is None else _mark_fmt(basefmt)

        visible = bool(visible)

        def style(stroke):
            return _mark_style(None, stroke, None, self._z, visible)

        stems = LineCollection(_segments(vertical, locs, bottom, heads), [to_rgba(color) or self._c0()], style(ls))
        xy = (locs, heads) if vertical else (heads, locs)
        marks = _MarkLine(*xy, to_rgba(mc or color) or self._next_color(), style(ms or 'none'), marker or 'o')
        valid = locs[np.isfinite(locs) & np.isfinite(heads)]
        ends = [valid.min(), valid.max()] if valid.size else [np.nan, np.nan]
        xy = (ends, [bottom, bottom])
        base = _MarkLine(*(xy if vertical else xy[::-1]), to_rgba(bc) or self._next_color(),
                         style(bs or ('none' if bm else 'solid')), bm)
        result = StemContainer(marks, stems, base)
        _MarkBatch(self, [stems, marks, base], label, result)
        return result

    @_replace_data
    @_zorder(1)
    def stairs(self, values, edges=None, *, orientation="vertical", baseline=0, fill=False, data=None, **kwargs):
        """StepPatch for bin values, with an optional scalar or stepped baseline."""
        vertical = _mark_orientation(orientation)
        bins = _stair_data(values, edges, baseline)
        args, picks = _stair_paths(bins, vertical, fill)
        label = kwargs.pop('label', None)
        color = to_rgba(kwargs.pop('color', None)) or self._next_color()
        edge = _pop(kwargs, 'edgecolor', 'ec', default='none' if fill else color)
        face = _pop(kwargs, 'facecolor', 'fc')
        if not fill and face is not None:
            raise ValueError("stairs(): a face colour needs fill=True")
        lw = _pop(kwargs, 'linewidth', 'lw', default=0 if fill else 1)
        ls = _pop(kwargs, 'linestyle', 'ls', default='solid')
        alpha = kwargs.pop('alpha', None)
        visible = bool(kwargs.pop('visible', True))
        _mark_keywords(kwargs)
        opts = dict(linewidth=float(lw) * PT, linestyle=_linestyle(ls), alpha=_mark_alpha(alpha), visible=visible)
        if label is not None:
            opts['name'] = label = str(label)
        kind = 'fill' if fill else 'line'
        if fill:
            opts.update(color=to_rgba(face) or color, edgecolor=to_rgba(edge),
                        orientation='horizontal' if vertical else 'vertical')
        else:
            opts['color'] = to_rgba(edge)
        i, entry = self._add(kind, kind, *args, **opts)
        return StepPatch(self, kind, i, entry, label, bins, orientation, picks)

    def triplot(self, *args, **kwargs):
        """triplot(x, y[, triangles][, fmt]) or triplot(triangulation[, fmt]).
        Return one Line2D for unique edges and one for the vertex markers."""
        z = kwargs.pop('zorder', None)
        return self._triplot(args, kwargs, 2.0 if z is None else _finite_zorder(z), zorder=z)

    @_zorder(1)
    def _triplot(self, args, kw, marker_z):
        fmt = ''
        if args and isinstance(args[-1], str):
            args, fmt = args[:-1], args[-1]
        if len(args) == 1 and ('mask' in kw or 'triangles' in kw):
            raise TypeError('triplot(): cannot override mask or triangles on a triangulation')
        triangles, mask = kw.pop('triangles', None), kw.pop('mask', None)
        if len(args) == 1 and hasattr(args[0], 'triangles'):
            tri = args[0]
            x, y, triangles, mask = tri.x, tri.y, tri.triangles, getattr(tri, 'mask', None)
        elif len(args) == 2:
            x, y = args
        elif len(args) == 3 and triangles is None:
            x, y, triangles = args
        else:
            raise TypeError("triplot(): expected x, y[, triangles] or a triangulation")
        x, y = _mark_array(x).ravel(), _mark_array(y).ravel()
        if len(x) != len(y):
            raise ValueError("triplot(): x and y must have the same length")
        # The core needs finite vertices. Triangulate only present points, or
        # validate explicit indices against the original count, gaps included.
        probe = _sextant.Figure().add_subplot(1, 1, 1)
        valid = np.isfinite(x) & np.isfinite(y)
        if triangles is None and not valid.all():
            indices = np.flatnonzero(valid)
            tri = np.empty((0, 3), dtype=int)
            if len(indices) >= 3:
                probe.heatmap_tri(x[valid], y[valid], np.zeros(len(indices)))
                tri = indices[probe.heatmap_tri_data(0).tri]
        else:
            probe.heatmap_tri(np.where(valid, x, 0), np.where(valid, y, 0), np.zeros(len(x)), triangles)
            tri = probe.heatmap_tri_data(0).tri
        if mask is not None:
            mask = np.asarray(mask, dtype=bool)
            if mask.shape != (len(tri),):
                raise ValueError("triplot(): mask must have one entry per triangle")
            tri = tri[~mask]
        pairs = np.concatenate((tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]))
        edges = np.unique(np.sort(pairs, axis=1)[:, ::-1], axis=0)
        ls, marker, color = _mark_fmt(fmt)
        color = to_rgba(_pop(kw, 'color', 'c', default=color))
        marker = kw.pop('marker', marker)
        size = float(_pop(kw, 'markersize', 'ms', default=6))
        face = to_rgba(_pop(kw, 'markerfacecolor', 'mfc'))
        ls = _pop(kw, 'linestyle', 'ls', default=ls or 'solid')
        style = _mark_style(_pop(kw, 'linewidth', 'lw'), ls, kw.pop('alpha', None), self._z, kw.pop('visible', True))
        label = kw.pop('label', None)
        _mark_keywords(kw)
        if style['linestyle'] == 'none':
            edges = edges[:0]
        xy = [np.column_stack((a[edges], np.full(len(edges), np.nan))).ravel() for a in (x, y)]
        lines = _MarkLine(*xy, color or self._next_color(), style)
        if _marker(marker) in (None, 'none'):
            x, y = [], []
        marks = _MarkLine(x, y, color or self._next_color(), dict(style, linestyle='none', zorder=marker_z), marker, size, face)
        _MarkBatch(self, [lines, marks], label)
        return [lines, marks]

    @_replace_data(names=("x", "weights"), label="x")
    @_zorder(2)
    @_takes_visible
    def ecdf(self, x, weights=None, *, complementary=False, orientation="vertical", compress=False, **kw):
        """A stepped empirical distribution (or its complement), returned as a Line2D."""
        _drop_ignored(kw)
        if orientation != "vertical":
            raise ValueError("ecdf(): only orientation='vertical' is supported")
        if "drawstyle" in kw or "ds" in kw:
            raise TypeError("ecdf(): cannot pass 'drawstyle' or 'ds'")
        if np.ma.is_masked(x):
            raise ValueError("ecdf() does not support masked entries")
        x = _vec(x).copy()
        if not len(x) or not np.isfinite(x).all():
            raise ValueError("ecdf() needs a nonempty sample without NaNs or infinities")
        if weights is not None:
            weights = _vec(weights).copy()
            if len(weights) != len(x) or not np.isfinite(weights).all():
                raise ValueError("ecdf(): weights must be finite and as long as x")
        if compress:
            weights = _finite_sum(weights)
            x, inverse = np.unique(x, return_inverse=True)
            weights = np.bincount(inverse, weights=weights)
        kw["drawstyle"] = "steps-pre" if complementary else "steps-post"
        return self._line(x, None, "", kw, ecdf=dict(weights=weights, complementary=bool(complementary)))

    def _line(self, x, y, fmt, kw, *, ecdf=None):
        ls, mk, fc = parse_fmt(fmt)
        color = to_rgba(_pop(kw, "color", "c", default=fc))
        alpha = kw.pop("alpha", None)
        label = kw.pop("label", None)
        lw = _pop(kw, "linewidth", "lw")
        ls = _pop(kw, "linestyle", "ls", default=ls)
        mk = kw.pop("marker", mk)
        ms = _pop(kw, "markersize", "ms")
        mfc = to_rgba(_pop(kw, "markerfacecolor", "mfc"))
        ds = _drawstyle(_pop(kw, "drawstyle", "ds"))
        if ds is not None:
            kw["drawstyle"] = ds
        if ls is None:
            ls = "-" if mk is None or ecdf is not None else "none"
        ls = _linestyle(ls)
        if color is None:
            color = self._next_color()
        if x is None:
            x = np.arange(len(y), dtype=float)
        if ecdf is None:
            x, y = _vec(x), _vec(y)
        common = {"alpha": alpha} if alpha is not None else {}
        handle = None
        marker = _marker(mk)
        bare = ls == "none"  # the markers carry the legend key
        mopts = {}
        if marker not in (None, "none"):
            size = (ms if ms is not None else (2.0 if mk in ".," else 6.0)) * PT
            mopts = {"color": mfc or color, "marker": marker, "size": size, "alpha": 1.0 if alpha is None else alpha}
        if ls != "none" or ecdf is not None:
            opts = dict(kw, color=color, linestyle=ls, linewidth=(lw if lw is not None else 1.5) * PT, **common)
            if bare and mopts:
                opts["show_legend"] = False
            if label is not None:
                opts["name"] = str(label)
            if opts.get("hint_labels") is not None:
                opts["hint_labels"] = list(opts["hint_labels"])
            if mopts:  # a bad marker raises here, before the line is drawn
                mopts["show_legend"] = bare and kw.get("show_legend", True)
                if bare and "name" in opts:
                    mopts["name"] = opts["name"]
                _sextant.Figure().add_subplot(1, 1, 1).scatter([0.0], [0.0], **mopts)
            if ecdf is None:
                i, entry = self._add("line", self._LINE, x, y, **opts)
            else:
                i, entry = self._add("line", "ecdf", x, **ecdf, **opts)
            handle = Line2D(self, "line", i, entry, label)
        if mopts:
            if ecdf is not None:
                x, y = handle.get_data()
            if handle is None and label is not None:
                mopts["name"] = str(label)
            j, mentry = self._add("scatter", "scatter", x, y, **mopts)
            if handle is None:
                handle = Line2D(self, "scatter", j, mentry, label)
            else:
                handle._markers = (j, mentry)
                self._artists[("scatter", j)] = handle
        if handle is None:
            raise ValueError("plot(): linestyle and marker are both 'none': nothing to draw")
        return handle

    @_replace_data(names=("x", "y", "s", "linewidths", "edgecolors", "c", "facecolor", "facecolors", "color"),
                   label="y")
    @_zorder(1)
    @_takes_visible
    def scatter(self, x, y, s=None, c=None, marker=None, cmap=None, vmin=None, vmax=None,
                alpha=None, label=None, colorbar=False, *, norm=None, linewidths=None, edgecolors=None, **kw):
        _drop_ignored(kw)
        kw.pop("plotnonfinite", None)
        edgecolors = _pop(kw, "edgecolor", "ec", default=edgecolors)
        linewidths = _pop(kw, "linewidth", "lw", default=linewidths)
        if linewidths is not None:
            widths = np.asarray(linewidths, dtype=float)
            if widths.size != 1:
                raise ValueError("scatter(): only one linewidth is supported, not per-point linewidths")
            linewidths = float(widths.item())
        if edgecolors is not None and not isinstance(edgecolors, str):
            edges = np.asarray(edgecolors)
            if edges.shape == (1,) and isinstance(edges[0], str):
                edgecolors = edges[0]
            else:
                if edges.ndim == 2 and edges.shape[0] == 1:
                    edges = edges[0]
                if edges.ndim != 1 or edges.size not in (3, 4) or edges.dtype.kind in 'USO':
                    raise ValueError("scatter(): only one edgecolor is supported, not per-point edgecolors")
                edgecolors = tuple(edges)
        facecolors = _pop(kw, "facecolors", "facecolor", "fc")
        color = _pop(kw, "color", default=None)
        x, y = _vec(x), _vec(y)
        opts = dict(kw, **self._marker_size(s, len(x)), alpha=1.0 if alpha is None else alpha)
        # An outline only when asked for (matplotlib's default 'face' outline is invisible here).
        if isinstance(edgecolors, str) and edgecolors.lower() == "none":
            edgecolors, linewidths = None, None
        elif edgecolors is not None or linewidths is not None:
            if edgecolors is not None and not (isinstance(edgecolors, str) and edgecolors.lower() == "face"):
                opts["edgecolor"] = to_rgba(edgecolors)
            opts["edge_linewidth"] = (1.5 if linewidths is None else linewidths) * PT
        if isinstance(facecolors, str) and facecolors.lower() == "none":
            opts["filled"] = False  # hollow: only the outline
            facecolors = None
        if marker is not None:
            opts["marker"] = _marker(marker)
        if label is not None:
            opts["name"] = str(label)
        values = _values(c, len(x))
        if values is not None:
            if norm is not None and not isinstance(norm, str) and (vmin is not None or vmax is not None):
                raise ValueError("scatter(): pass vmin and vmax to the norm object, not alongside it")
            opts.update(_norm_opts(values, vmin, vmax, norm), colorbar=bool(colorbar))
            cmap = _rc_cmap(cmap)
            if cmap is not None:
                opts["cmap"] = cmap
            i, entry = self._add("scatter_z", "scatter_z", x, y, values, **opts)
            handle = PathCollection(self, "scatter_z", i, entry, label)
            self.figure._mappable = handle
            return handle
        c = c if c is not None else (facecolors if facecolors is not None else color)
        opts["color"] = to_rgba(c) if c is not None else self._next_color(patches=True)
        i, entry = self._add("scatter", "scatter", x, y, **opts)
        return PathCollection(self, "scatter", i, entry, label)

    @staticmethod
    def _marker_size(s, n):
        """scatter()'s s, an area in points^2 (one, or one per point), as sextant's
        diameters in px: {"size": d}, or {"sizes": [d, ...]} per point (an area of 0
        draws nothing, as in matplotlib)."""
        a = np.ravel(np.asarray(36.0 if s is None else s, dtype=float))  # 36: lines.markersize ** 2
        if a.size == 1:
            return {"size": math.sqrt(max(float(a[0]), 0.0)) * PT}
        if a.size != n:
            raise ValueError(f"scatter(): s must be a scalar or one value per point ({n}), not {a.size}")
        return {"sizes": np.sqrt(np.clip(a, 0.0, None)) * PT}

    @_replace_data
    @_zorder(1)
    @_takes_visible
    def bar(self, x, height, width=0.8, bottom=None, *, align="center", **kw):
        return self._bar_series("bar", x, height, width, bottom, align, "vertical", **kw)

    @_replace_data
    @_zorder(1)
    @_takes_visible
    def barh(self, y, width, height=0.8, left=None, *, align="center", **kw):
        """matplotlib's barh(): bars along x from `left`, `height` thick along y; xerr is
        the error on the lengths."""
        return self._bar_series("barh", y, width, height, left, align, "horizontal", **kw)

    def _bar_series(self, method, x, height, width, bottom, align, orientation, **kw):
        x, h, opts, ticks = self._bar_entry(method, x, height, width, bottom, align, orientation, **kw)
        if method == "hist":
            if ticks is not None:
                ticks = [str(s) for s in ticks]
                probe = _validation_axes()
                (probe.set_xticks if orientation == "vertical" else probe.set_yticks)(x, ticks)
            i, entry = self._add("bar", "hist", h, len(x), **opts)
        else:
            i, entry = self._add("bar", "bar", x, h, **opts)
        if entry[2].get("err") is not None:
            entry[2]["err"] = self.core.bar_errorbar(i)
        if ticks is not None:
            (self.set_xticks if orientation == "vertical" else self.set_yticks)(x, ticks)
        return BarContainer(self, "bar", i, entry, opts.get("name"))

    def _bar_entry(self, method, x, height, width, bottom, align, orientation, color=None, edgecolor=None,
                   linewidth=None, label=None, alpha=None, yerr=None, xerr=None, ecolor=None, capsize=None,
                   error_kw=None, tick_label=None, **kw):
        """bar(), barh() and hist(): `x` the positions, `height` the lengths, `width` the
        thickness and `bottom` the bases, whichever way the bars lie. For hist(), `height`
        holds the unbinned sample and `width` is already a fraction of each bin."""
        _drop_ignored(kw)
        x, h = _bar_array(x).ravel(), _bar_heights(height).ravel()
        if tick_label is not None:  # checked before the bars are added
            tick_label = [tick_label] if isinstance(tick_label, str) else list(tick_label)
            if len(tick_label) == 1:
                tick_label *= len(x)
            if len(tick_label) != len(x):
                raise ValueError(f"{method}(): {len(tick_label)} tick_label for {len(x)} bars")
        opts = dict(kw)
        side = width  # half of it is what align="edge" moves a bar by, signed
        widths = opts.pop("widths", None)
        if widths is not None and np.size(widths):
            side = opts["widths"] = np.array(widths, dtype=float)
        if opts.get("hint_labels") is not None:
            opts["hint_labels"] = list(opts["hint_labels"])
        if opts.get("colors") is not None:
            opts["colors"] = [to_rgba(c) for c in opts["colors"]]
        if method == "hist":
            opts["width"] = width
        elif np.ndim(width) > 0:
            side = width = np.array(width, dtype=float)
            if width.shape != x.shape:
                name = "height" if method == "barh" else "width"
                raise ValueError(f"{method}(): {name} must be a scalar or one value per bar ({len(x)})")
            opts["widths"] = np.abs(width)  # a negative one only sets the side `align="edge"` takes
        else:
            spacing = abs(float(x[1] - x[0])) if len(x) > 1 else 1.0  # what the core multiplies by
            if spacing > 0 and math.isfinite(spacing):
                opts["width"] = float(width) / spacing
            else:
                opts.setdefault("widths", np.full(len(x), abs(float(width))))
        if align == "edge":
            x = x + side / 2
        if color is None:
            opts["color"] = opts["colors"][0] if opts.get("colors") else self._next_color(patches=True)
        elif method == "hist" or isinstance(color, str):
            opts["color"] = to_rgba(color)
        else:
            colors = list(color)
            if len(colors) in (3, 4) and all(isinstance(c, numbers.Number) for c in colors):
                opts["color"] = to_rgba(colors)  # one RGB(A) colour
            else:
                if not colors:
                    raise ValueError(f"{method}(): color must contain at least one colour")
                palette = [to_rgba(c) for c in colors]
                opts["colors"] = [palette[i % len(palette)] for i in range(len(x))]
                opts["color"] = palette[0]  # default outline
        if orientation != "vertical":
            opts["orientation"] = orientation
        if bottom is not None:
            opts["bottom"] = _bar_array(bottom).ravel()
        opts["edgecolor"] = to_rgba(edgecolor) if edgecolor is not None else opts["color"]
        opts["linewidth"] = float(linewidth) * PT if linewidth is not None else (0.0 if edgecolor is None else PT)
        if alpha is not None:
            opts["alpha"] = alpha
        if label is not None:
            opts["name"] = str(label)
        err = self._err(len(x), xerr, yerr, ecolor, capsize, error_kw, opts)
        if err is not None:  # (a polar bar takes none)
            opts["err"] = err
        return x, h, opts, tick_label

    def _draw_bars(self, entries, cls):
        # Use the same core bar call as bar()/barh(), once per dataset.
        # Validate every dataset first, without parsing legend text twice.
        probe = _validation_axes()
        for x, h, opts in entries:
            probe.bar(x, h, **opts)
        bars = []
        for x, h, opts in entries:
            if len(x):
                index, entry = self._add('bar', 'bar', x, h, **opts)
                if entry[2].get('err') is not None:
                    entry[2]['err'] = self.core.bar_errorbar(index)
            else:
                index = self.core.bar_count()
                entry = self._call('bar', x, h, show_legend=False, **opts)
            artist = cls(self, 'bar', index, entry, opts.get('name'))
            if not len(x):
                artist._empty_zorder = self._z
            bars.append(artist)
        return bars

    @_deferred
    @_replace_data
    @_zorder(1)
    def broken_barh(self, xranges, yrange, align='bottom', *, data=None, **kwargs):
        """Draw (left, width) ranges in one horizontal strip. Face colors cycle by range."""
        if align not in ('bottom', 'center', 'top'):
            raise ValueError("broken_barh(): align must be 'bottom', 'center' or 'top'")
        if not hasattr(xranges, '__array__'):
            xranges = [_sample_input(pair) for pair in xranges]
        ranges = _bar_array(xranges)
        if ranges.shape == (0,):
            ranges = ranges.reshape(0, 2)
        if ranges.ndim != 2 or ranges.shape[1] != 2:
            raise ValueError('broken_barh(): expected (start, width) pairs')
        y, height = _bar_array(yrange).ravel()
        y -= height * {'bottom': 0, 'center': .5, 'top': 1}[align]
        start, widths = ranges.T
        n = len(start)
        x = start + widths / 2
        h, bottom = np.full(n, height), np.full(n, y)
        bad = ~(np.isfinite(x) & np.isfinite(y) & np.isfinite(height))
        x[bad] = h[bad] = widths[bad] = bottom[bad] = np.nan
        color = kwargs.pop('color', None)
        face = _pop(kwargs, 'facecolors', 'facecolor', 'fc', default=color)
        palette = _bar_palette(self._c0() if face is None else face)
        if color is not None and not any(k in kwargs for k in ('edgecolor', 'edgecolors', 'ec')):
            if len(palette) > 1 and any(k in kwargs for k in ('lw', 'linewidth', 'linewidths')):
                raise ValueError('broken_barh(): give one edgecolor for a visible outline')
            if len(palette) == 1:
                kwargs['edgecolor'] = palette[0]
        edges, lines = _bar_styles(kwargs, collection=True)
        if edges[0] == 'face' and len(palette) > 1:
            raise ValueError('broken_barh(): one edgecolor per collection')
        label = kwargs.pop('label', None)
        opts = dict(widths=np.abs(widths), bottom=bottom, color=palette[0],
                    colors=[palette[i % len(palette)] for i in range(n)],
                    alpha=_mark_alpha(kwargs.pop('alpha', None)), visible=bool(kwargs.pop('visible', True)),
                    name='' if label is None else str(label), **_bar_outline(edges, lines, 0, palette[0]))
        _mark_keywords(kwargs)
        strip = self._draw_bars([(x, h, opts)], PolyCollection)[0]
        strip._edge_follows_face = edges[0] == 'face'
        return strip

    @_deferred
    @_zorder(1)
    def grouped_bar(self, heights, *, positions=None, group_spacing=1.5, bar_spacing=0, tick_labels=None,
                    labels=None, orientation='vertical', colors=None, **kwargs):
        """Side-by-side bars. Lists and mappings hold datasets; arrays and data frames hold columns.

        The result's bar_containers has one BarContainer per dataset. remove() drops them all.
        """
        vertical = _mark_orientation(orientation)
        if hasattr(heights, 'columns') and hasattr(heights, 'to_numpy'):
            labels = heights.columns if labels is None else labels
            tick_labels = heights.index if tick_labels is None else tick_labels
            heights = heights.to_numpy()
        if hasattr(heights, 'keys'):
            if labels is not None:
                raise ValueError('grouped_bar(): cannot give labels with a mapping')
            labels, heights = heights.keys(), heights.values()
        if hasattr(heights, '__array__'):
            matrix = _bar_heights(heights)
            if matrix.ndim != 2:
                raise ValueError('grouped_bar(): expected a 2D array')
            series = list(matrix.T)
        else:
            series = [_bar_heights(row).ravel() for row in heights]
        count = len(series)
        if not count or any(len(row) != len(series[0]) for row in series):
            raise ValueError('grouped_bar(): expected datasets of equal length')
        n = len(series[0])
        labels = [None] * count if labels is None else [None if s is None else str(s) for s in labels]
        if len(labels) != count:
            raise ValueError('grouped_bar(): expected one label per dataset')
        if tick_labels is not None:
            tick_labels = [str(s) for s in tick_labels]
            if tick_labels and len(tick_labels) != n:
                raise ValueError('grouped_bar(): expected one tick label per group')
        pos = np.arange(n, dtype=float) if positions is None else _bar_array(positions).ravel()
        if len(pos) != n or not np.isfinite(pos).all():
            raise ValueError('grouped_bar(): expected one finite position per group')
        step = pos[1] - pos[0] if n > 1 else 1.
        if not step or not np.allclose(np.diff(pos), step):
            raise ValueError('grouped_bar(): positions must be equidistant')
        gap, inner = float(group_spacing), float(bar_spacing)
        units = count + (count - 1) * inner + gap
        if not math.isfinite(units) or units <= 0:
            raise ValueError('grouped_bar(): invalid bar or group spacing')
        width = step / units
        faces = _bar_palette(_pop(kwargs, 'facecolor', 'fc', default=colors))
        edges, lines = _bar_styles(kwargs)
        base = kwargs.pop('bottom' if vertical else 'left', None)
        opts = dict(visible=bool(kwargs.pop('visible', True)), alpha=_mark_alpha(kwargs.pop('alpha', None)),
                    orientation=orientation, widths=np.full(n, abs(width)))
        if base is not None:
            opts['bottom'] = _bar_array(base).ravel()
        err_kw = dict(kwargs.pop('error_kw', None) or {})
        if err_kw.keys() - {'ecolor', 'elinewidth', 'lw', 'linewidth', 'capsize'}:
            raise TypeError('grouped_bar(): unsupported error_kw; use ecolor, elinewidth and capsize')
        xerr, yerr = kwargs.pop('xerr', None), kwargs.pop('yerr', None)
        err = self._err(n, None if xerr is None else _bar_array(xerr), None if yerr is None else _bar_array(yerr),
                        kwargs.pop('ecolor', 'black'), kwargs.pop('capsize', None), err_kw, opts)
        if err is not None:
            opts['err'] = err
        _mark_keywords(kwargs)
        entries = []
        for i, (row, label) in enumerate(zip(series, labels, strict=True)):
            face = faces[i % len(faces)]
            if face is None:
                face = self._next_color(patches=True)
            x = pos + (i - (count - 1) / 2) * width * (1 + inner)
            style = dict(opts, color=face, name=label or '', **_bar_outline(edges, lines, i, face))
            entries.append((x, row, style))
        if tick_labels is not None:
            probe = _validation_axes()
            (probe.set_xticks if vertical else probe.set_yticks)(pos, tick_labels)
        bars = self._draw_bars(entries, BarContainer)
        if tick_labels is not None:
            (self.set_xticks if vertical else self.set_yticks)(pos, tick_labels)
        return _GroupedBarReturn(bars)

    @_deferred
    def bar_label(self, container, labels=None, *, fmt='%g', label_type='edge', padding=0, **kwargs):
        """Label a bar series with its signed lengths, at the ends or centers. Padding is in points."""
        if not isinstance(container, BarContainer) or container.axes is not self:
            raise ValueError('bar_label(): expected a bar container from these axes')
        if label_type not in ('edge', 'center'):
            raise ValueError("bar_label(): label_type must be 'edge' or 'center'")
        if kwargs.keys() & {'ha', 'va', 'horizontalalignment', 'verticalalignment'}:
            raise ValueError('bar_label(): alignment is automatic')
        if not callable(fmt) and not isinstance(fmt, str):
            raise TypeError('bar_label(): fmt must be a string or callable')
        container._check()
        i = container._index
        d, err = self.core.bar_data(i), self.core.bar_errorbar(i)
        method, args, opts = container._entry
        heights = args[1] if method == 'bar' else d.height
        vertical = container.orientation == 'vertical'
        inverted = self.yaxis_inverted() if vertical else self.xaxis_inverted()
        low, high = (err.y_cap_lo, err.y_cap_hi) if vertical else (err.x_cap_lo, err.x_cap_hi)
        n = len(d.x)
        given = [] if labels is None else list(labels)
        if len(given) > n:
            raise ValueError('bar_label(): more labels than bars')
        given.extend([None] * (n - len(given)))
        pads = _bar_array(padding)
        if pads.ndim == 0:
            pads = np.full(n, pads)
        if pads.shape != (n,) or not np.isfinite(pads).all():
            raise ValueError(f'bar_label(): padding must be a number or have length {n}')
        rows = []
        center = label_type == 'center'
        bottom, widths = d.bottom, d.widths
        for k, (pos, value) in enumerate(zip(d.x, d.height, strict=True)):
            base = 0 if bottom is None else bottom[k]
            end = base + value * (.5 if center else 1.)
            sign = -1 if value < 0 else 1
            # The core mirrors a missing end and uses the magnitude of each offset.
            cap, other = (low, high) if sign < 0 else (high, low)
            if cap is None or not len(cap):
                cap = other
            if not center and cap is not None and k < len(cap) and math.isfinite(cap[k]):
                end += sign * abs(cap[k])
            text = given[k]
            width = opts.get('width', 1.) if widths is None else widths[k]
            if not all(map(math.isfinite, (value, end, pos, width))):
                # Even an empty core text needs a finite anchor.
                text = ''
                pos = pos if math.isfinite(pos) else 0.
                end = base if math.isfinite(base) else 0.
            elif text is None:
                number = int(heights[k]) if isinstance(heights[k], numbers.Integral) else float(value)
                text = _bar_format(fmt, number)
            delta = sign * (-1 if inverted else 1) * pads[k] * PT
            before = value > 0 if inverted else value < 0
            if vertical:
                style = dict(ha='center', va='center' if center else ('top' if before else 'bottom'), dy=delta)
                rows.append((text, pos, end, style))
            else:
                style = dict(ha='center' if center else ('right' if before else 'left'), va='center', dx=delta)
                rows.append((text, end, pos, style))
        return _draw_labels(self, rows, kwargs, _BarLabel)

    @_replace_data(names=("x", "weights"), label="x")
    @_deferred
    @_zorder(1)
    @_takes_visible
    def hist(self, x, bins=10, range=None, density=False, weights=None, cumulative=False, bottom=None,
             histtype="bar", orientation="vertical", color=None, label=None, alpha=None, rwidth=None,
             edgecolor=None, linewidth=None, *, align="mid", log=False, stacked=False, **kw):
        _drop_ignored(kw)
        if histtype not in ("bar", "barstacked", "stepfilled"):
            raise ValueError(f"hist(): histtype={histtype!r} is not supported (use 'bar' or 'barstacked')")
        if "edges" in kw:
            raise TypeError("hist(): pass the edges as bins=")
        if orientation not in ("vertical", "horizontal"):
            raise ValueError(f"hist(): orientation must be 'vertical' or 'horizontal', not {orientation!r}")
        if align not in ("left", "mid", "right"):
            raise ValueError(f"hist(): align must be 'left', 'mid' or 'right', not {align!r}")
        stacked = bool(stacked) or histtype == "barstacked"
        log = bool(log)
        def samples(value):
            if np.isscalar(value) or (isinstance(value, np.ndarray) and value.ndim == 0):
                return [_mark_array(value).reshape(1)]
            return _box_samples(value, "hist", finite=False)

        groups = samples(x)
        count = len(groups)
        ws = [None] * count if weights is None else samples(weights)
        if len(ws) != count or any(w is not None and len(w) != len(a) for a, w in zip(groups, ws, strict=True)):
            raise ValueError("hist(): weights must have the same shape as x")
        for k, (a, w) in enumerate(zip(groups, ws, strict=True)):
            valid = np.isfinite(a)
            if w is not None:
                if np.isinf(w).any():
                    raise ValueError("hist(): infinite weight")
                valid &= ~np.isnan(w)
                ws[k] = w[valid]
            groups[k] = a[valid]
        # The core counts the samples. NumPy only resolves the common bin edges.
        edges = np.histogram_bin_edges(np.concatenate(groups), bins=bins, range=range,
                                       weights=None if weights is None else np.concatenate(ws)).astype(float)
        if len(edges) < 2:
            raise ValueError("hist(): at least two edges are required")
        widths = np.diff(edges)
        if not np.isfinite(edges).all() or not np.isfinite(widths).all() or (widths <= 0).any():
            raise ValueError("hist(): bin edges must be finite and strictly increasing")
        if color is None:
            palette = [self._cycle_color(self._line_cycle + k) for k, _ in enumerate(groups)]
        else:
            color = color if isinstance(color, str) else list(color)
            palette = _bar_palette(color)
            if isinstance(color, str) or (len(color) in (3, 4) and all(isinstance(c, numbers.Number) for c in color)):
                palette *= count
        if len(palette) != count:
            raise ValueError("hist(): expected one color per dataset")
        labels = list(label) if not isinstance(label, str) and np.iterable(label) else [label]
        labels = (labels + [None] * count)[:count]
        width = (0.8 if count > 1 and not stacked else 1.0) if rwidth is None else float(np.clip(rwidth, 0, 1))
        if count == 1 and not stacked and align == "mid":
            if isinstance(bins, str) or np.ndim(bins) > 0:
                kw["edges"] = edges.copy()
            else:
                kw["range"] = (float(edges[0]), float(edges[-1]))
            data, w = groups[0], ws[0]
            if not len(data):  # Keep a real, editable bar series for a zero-mass sample.
                data, w = np.array([edges[0]]), np.zeros(1)
            bars = self._bar_series("hist", edges[:-1] + widths / 2, data, width, bottom, "center", orientation,
                                    color=palette[0], label=labels[0], alpha=alpha, edgecolor=edgecolor,
                                    linewidth=linewidth, weights=w, density=density, cumulative=cumulative, **kw)
            n = bars.datavalues
        else:
            n, bars = self._hist_bars(groups, ws, edges, widths, width, density, cumulative, bottom, stacked,
                                      align, orientation, palette, labels, alpha, edgecolor, linewidth, kw)
        if color is None:
            self._line_cycle += count
        if log:
            (self.set_yscale if orientation == "vertical" else self.set_xscale)("log")
        return n, edges, bars

    def _hist_bars(self, groups, weights, edges, widths, width, density, cumulative, bottom, stacked,
                   align, orientation, palette, labels, alpha, edgecolor, linewidth, kw):
        scratch = _validation_axes()
        # Scale weights together before binning; density is independent of a common factor.
        if density and any(w is not None for w in weights):
            combined = np.concatenate(weights)
            if _finite_sum(combined) is not combined:
                weights = [np.ldexp(w, -len(combined).bit_length()) for w in weights]
        masses = []
        for a, w in zip(groups, weights, strict=True):
            if not len(a):
                masses.append(np.zeros(len(widths)))
            else:
                _sextant.hist(scratch, a, len(widths), edges=edges, weights=w)
                masses.append(scratch.bar_data(-1).height)
        tops = np.asarray(masses)
        with np.errstate(divide="ignore", invalid="ignore"):
            if stacked:
                tops = tops.cumsum(axis=0)
            if density:
                total = tops[-1].sum() if stacked else tops.sum(axis=1, keepdims=True)
                tops = tops / total
            if cumulative:
                step = -1 if cumulative < 0 else 1
                tops = tops[:, ::step].cumsum(axis=1)[:, ::step]
            elif density:
                tops = tops / widths
        count = len(tops)
        thickness = width * widths / (1 if stacked else count)
        centers = edges[:-1] + widths * {"left": 0, "mid": 0.5, "right": 1}[align]
        base = None if bottom is None else _bar_array(bottom).ravel()
        ticks = kw.pop("tick_label", None)
        if ticks is not None and count != 1:
            raise ValueError("hist(): tick_label is supported for a single dataset only")
        entries = []
        for k, top in enumerate(tops):
            x = centers if stacked else centers + (k - (count - 1) / 2) * thickness
            height = top - base if stacked and base is not None else top
            x, h, opts, tick_labels = self._bar_entry(
                "bar", x, height, thickness, base, "center", orientation, color=palette[k], label=labels[k],
                alpha=alpha, edgecolor=edgecolor, linewidth=linewidth, tick_label=ticks, **kw)
            entries.append((x, h, opts))
            if stacked:
                base = top
        if tick_labels is not None:
            tick_labels = [str(s) for s in tick_labels]
            tick = self.set_xticks if orientation == "vertical" else self.set_yticks
            # Preflight tick values and labels before any series is on the real axes.
            (scratch.set_xticks if orientation == "vertical" else scratch.set_yticks)(x, tick_labels)
        bars = self._draw_bars(entries, BarContainer)
        if tick_labels is not None:
            tick(x, tick_labels)
        if count == 1:
            return tops[0], bars[0]
        return tops, bars

    @_deferred
    @_replace_data(names=("dataset",))
    def violinplot(self, dataset, positions=None, *, vert=None, orientation='vertical', widths=0.5,
                   showmeans=False, showextrema=True, showmedians=False, quantiles=None, points=100,
                   bw_method=None, side='both', facecolor=None, linecolor=None, data=None, visible=True, zorder=None):
        """Gaussian densities of samples (columns for a matrix); ignore masked and non-finite values.

        Each body and each collection of statistic lines can be edited separately.
        Empty samples have no strokes; constant samples have strokes but no body.
        Ticks remain automatic.
        """
        if quantiles is not None:
            raise TypeError('violinplot(): quantiles are not supported')
        if side != 'both':
            raise ValueError("violinplot(): only side='both' is supported")
        if vert is not None:
            warnings.warn('vert is deprecated; use orientation instead', DeprecationWarning, stacklevel=2)
            orientation = 'vertical' if vert else 'horizontal'
        vertical = _mark_orientation(orientation)
        orientation = 'vertical' if vertical else 'horizontal'
        points = operator.index(points)
        groups = _box_samples(dataset, 'violinplot')
        n = len(groups)
        pos = (np.arange(1, n + 1, dtype=float) if positions is None
               else _box_vector(positions, n, 'positions', 'violinplot'))
        widths = _box_vector(widths, n, 'widths', 'violinplot')
        bandwidth = None
        if isinstance(bw_method, numbers.Real):
            bandwidth = float(bw_method)
        elif bw_method == 'silverman':
            factors = {(.75 * len(g)) ** -.2 for g in groups if len(g)}
            if len(factors) > 1:
                raise ValueError("violinplot(): 'silverman' requires equal sample counts")
            bandwidth = next(iter(factors), None)
        elif bw_method not in (None, 'scott'):
            raise TypeError("violinplot(): bw_method must be None, 'scott', 'silverman' or a number")
        cycle = facecolor is None or linecolor is None
        default = self._cycle_color(self._line_cycle)
        probe = _validation_axes()

        def colors(value):
            palette = _mark_colors(value, default) or [to_rgba('none')]
            for color in palette:  # validate even trailing colours before adding anything
                probe.line([], [], color=_violin_color(color))
            return palette

        faces, strokes = colors(facecolor), colors(linecolor)
        faces = [faces[k % len(faces)] for k in range(n)]
        visible = bool(visible)
        z = 1. if zorder is None else _finite_zorder(zorder)
        line_style = _mark_style(None, None, None, 2. if zorder is None else z, visible)
        opts = dict(positions=pos, widths=widths, orientation=orientation, points=points, bandwidth=bandwidth,
                    lines=False, medians=False, colors=faces, body_alpha=.3 if facecolor is None else 1., visible=visible)
        _sextant.violin(probe, groups, **opts)
        children = []
        for i in range(n):
            style = dict(color=faces[i], alpha=opts['body_alpha'], orientation=orientation,
                         visible=probe.fill_visible(i), zorder=z)
            children.append(_ViolinEntry(probe.fill_data(i), style))
        if any('zorder' in e[2] for e in children):
            opts['zorder'] = z
        batch = _DerivedCall('violin', groups, opts, [None] * n, children)
        for e in children:
            e.batch = batch
        collections = _violin_strokes(groups, pos, widths, vertical, strokes, line_style,
                                      showmeans, showextrema, showmedians)
        where = self._invoke(batch)
        self._log.append(batch)
        result = {'bodies': [_ViolinBody(self, e, where, z) for e in children]}
        for key, view in collections.items():
            _MarkBatch(self, [view], None)
            result[key] = view
        if cycle:
            self._next_color()
        self.figure._changed()
        return result

    @_deferred
    @_replace_data
    def boxplot(self, x, *, notch=None, sym=None, vert=None, orientation='vertical', whis=None, positions=None,
                widths=None, patch_artist=None, bootstrap=None, usermedians=None, conf_intervals=None, meanline=None,
                showmeans=None, showcaps=None, showbox=None, showfliers=None, boxprops=None, tick_labels=None,
                flierprops=None, medianprops=None, meanprops=None, capprops=None, whiskerprops=None, manage_ticks=True,
                autorange=False, zorder=None, capwidths=None, label=None, data=None, visible=True):
        """Plot samples (columns for a matrix), skipping masked and non-finite observations."""
        for key, value in dict(boxprops=boxprops, whiskerprops=whiskerprops, capprops=capprops, bootstrap=bootstrap,
                               usermedians=usermedians, conf_intervals=conf_intervals).items():
            if value is not None:
                raise TypeError(f'boxplot(): {key} is not supported')
        for key, value in dict(notch=notch, autorange=autorange, meanline=meanline).items():
            if value:
                raise ValueError(f'boxplot(): {key}=True is not supported')
        if vert is not None:
            warnings.warn('vert is deprecated; use orientation instead', DeprecationWarning, stacklevel=2)
            if not vert:
                orientation = 'horizontal'
        vertical = _mark_orientation(orientation)
        manage_ticks = bool(manage_ticks)
        samples = _box_samples(x)
        n = len(samples)
        pos = np.arange(1, n + 1, dtype=float) if positions is None else _box_vector(positions, n, 'positions')
        if widths is None:
            widths = min(.5, max(.15, .15 * (float(max(pos)) - float(min(pos)))))
        widths = _box_vector(widths, n, 'widths')
        caps = widths / 2 if capwidths is None else _box_vector(capwidths, n, 'capwidths')
        if np.any(caps < 0):
            raise ValueError('boxplot(): capwidths cannot be negative')
        ticks = ([str(int(p)) if p.is_integer() else str(float(p)) for p in pos]
                 if tick_labels is None else [str(s) for s in tick_labels])
        if label is None or isinstance(label, str) or not np.iterable(label):
            names = ['' if label is None else str(label)] + [''] * (n - 1)
        else:
            names = [str(s) for s in label]
        if len(ticks) != n or len(names) != n:
            raise ValueError('boxplot(): expected one tick label and legend label per sample')
        showbox = showbox is None or bool(showbox)
        showcaps = showcaps is None or bool(showcaps)
        if sym is not None and not isinstance(sym, str):
            raise TypeError('boxplot(): sym must be a format string')
        showfliers = (showfliers is None or bool(showfliers)) and sym != ''
        median = dict(medianprops or {})
        mc = to_rgba(median.pop('color', self._cycle_color(1)))
        mw = float(median.pop('linewidth', 1)) * PT
        if median:
            raise TypeError(f'boxplot(): unsupported medianprops {sorted(median)}')
        fm, fs, flier_face, flier = _box_marker(flierprops, 'o', 'black', filled=False, sym=sym)
        mm, ms, mean_face, mean = _box_marker(meanprops, '^', self._cycle_color(2), filled=True)
        z = _finite_zorder(2 if zorder is None else zorder)
        patch = bool(patch_artist) and showbox
        opts = dict(positions=pos, widths=widths, orientation=orientation, colors=[self._c0() if patch else to_rgba('k')] * n,
                    outliers=showfliers, outlier_marker=fm, outlier_size=fs, outlier_color=flier['color'],
                    means=bool(showmeans), mean_marker=mm, mean_size=ms, mean_color=mean['color'],
                    median_color=mc, median_linewidth=mw, linewidth=PT if showbox else 0, box_alpha=float(patch),
                    capsize=0, visible=bool(visible), zorder=z)
        if whis is not None:
            if np.ndim(whis) == 0:
                opts['whis'] = float(whis)
            else:
                opts['whis_percentiles'] = tuple(map(float, whis))

        # Validate at the real positions before drawing even the first cap.
        probe = _validation_axes()
        parts = _sextant.box_whisker(probe, samples, **dict(opts, zorder=0))
        getattr(probe, 'set_xticks' if vertical else 'set_yticks')(pos, ticks)
        changes = [dict(name=name) for name in names] if parts.boxes else []
        slots = {'boxes': dict(enumerate(range(len(parts.boxes)))), 'means': {}, 'fliers': {}}
        # Only duplicate positions need a second drawing to identify sparse marker ids.
        markers, groups = probe, {p: k for k, p in enumerate(pos)}
        if len(groups) < n and (parts.outliers or parts.means):
            markers = _validation_axes()
            parts = _sextant.box_whisker(markers, samples, **dict(opts, positions=None, zorder=0))
            groups = {k + 1: k for k in range(n)}
        for role, ids, style in [('fliers', parts.outliers, flier), ('means', parts.means, mean)]:
            probe.scatter([], [], **style)
            for oid in ids:
                d = markers.scatter_data(markers.find_object(oid)[1])
                slots[role][groups[(d.x if vertical else d.y)[0]]] = len(changes)
                changes.append(dict(style, show_legend=False))
        for i, change in enumerate(changes):
            probe.set_scatter_options(i, **change)
        children = [_box_record(probe, i, z) for i in range(len(changes))]
        batch = _DerivedCall('box_whisker', samples, opts, changes, children)
        # Data-width caps and bare whiskers go below the median, even for
        # a flat box. Keep that paint order in the log as well as on screen.
        drawings = []
        for k, p in enumerate(pos):
            dimensions = vertical, p, widths[k], caps[k] if showcaps else 0
            geometry = _box_geometry(batch.children[k] if parts.boxes else None, *dimensions)
            xy = _box_lines(geometry, showbox, showcaps) if (not showbox or showcaps) and len(samples[k]) else None
            drawings.append((dimensions, geometry, xy))
        # Finish all geometry before committing even the first auxiliary line.
        extras = {}
        for k, (_, _, xy) in enumerate(drawings):
            if xy is not None:
                j, entry = self._add('line', 'line', *xy, color=to_rgba('k'), linewidth=PT, show_legend=False,
                                     zorder=z, visible=opts['visible'])
                extras[k] = ('line', j, entry)
        where = self._invoke(batch)
        if where:
            self._log.append(batch)
        result = {key: [] for key in ('whiskers', 'caps', 'boxes', 'medians', 'fliers', 'means')}
        for k, (dimensions, geometry, _) in enumerate(drawings):
            def artist(role, k=k, geometry=geometry):
                slot = slots[role].get(k)
                child = None if slot is None else batch.children[slot]
                index = None if child is None else where[id(child)][1]
                empty = index is None or not len(samples[k])
                if role == 'boxes':
                    return _BoxArtist(self, batch, child, index, role, geometry[role], empty, names[k])
                handle = _BoxMarker(self, batch, child, index, role, geometry[role], empty)
                marker, handle._face, style = (fm, flier_face, flier) if role == 'fliers' else (mm, mean_face, mean)
                if child is None:
                    handle._entry[2].update(marker=marker, **style)
                return handle

            box = artist('boxes')
            box.legend, box.dimensions, box.showcaps = patch, dimensions, showcaps
            if patch:
                box._file = 'patches'
            if showbox:
                result['boxes'].append(box)
            else:
                box.role = None
            for role in ('whiskers', 'caps', 'medians'):
                if role != 'caps' or showcaps:
                    result[role].extend(_BoxStroke(box, role, xy) for xy in geometry[role])
            if showfliers:
                result['fliers'].append(artist('fliers'))
            if opts['means']:
                result['means'].append(artist('means'))
            if k in extras:
                box.extra = extras[k]
                self._artists[box.extra[:2]] = box
        if manage_ticks:
            self._box_ticks('x' if vertical else 'y', pos, ticks, batch)
        self.figure._changed()
        return result

    def _box_ticks(self, axis, pos, labels, batch):
        # Only the finite coordinate contributes to limits. No drawable point,
        # artist, colour-cycle step or zorder rank, even for all-empty samples.
        bounds = [min(pos) - .5, max(pos) + .5], [np.nan, np.nan]
        batch.limits = _BoxLimits(bounds if axis == 'x' else bounds[::-1], self._c0(), batch)
        self._invoke(batch.limits)
        self._log.append(batch.limits)
        owner = self._owner(axis)
        previous = getattr(owner, f'_{axis}ticks')
        if previous is not None:
            labels = [t.get_text() for t in owner._tick_labels(axis, False)] + labels
            pos = np.concatenate([previous, pos])
        owner._ticks(axis, pos, labels, {})

    def _c0(self):
        """matplotlib's 'C0': the cycle's first colour, which axhline() and axhspan()
        take without moving the cycle on."""
        return self._cycle_color(0)

    def indicate_inset(self, bounds, inset_ax, **kw):
        """Connect a fixed (left, bottom, width, height) data box to a Cartesian inset."""
        return self._indicator('indicate_inset', inset_ax, (tuple(bounds),), kw)

    def indicate_inset_zoom(self, inset_ax, **kw):
        """Connect the inset's live limits to its fitted frame."""
        return self._indicator('indicate_inset_zoom', inset_ax, (), kw)

    def _indicator(self, method, inset_ax, args, kw):
        if not isinstance(inset_ax, Axes):
            raise ValueError(f'{method}(): expected a Cartesian inset')
        color = _pop(kw, 'color', 'c', 'edgecolor', 'ec')
        kw['color'] = to_rgba(color) or to_rgba('gray')
        lw = _pop(kw, 'linewidth', 'lw')
        kw['linewidth'] = (1.0 if lw is None else float(lw)) * PT
        ls = _linestyle(_pop(kw, 'linestyle', 'ls'))
        if ls is not None:
            kw['linestyle'] = ls
        if kw.get('alpha') is None:
            kw.pop('alpha', None)
        label = kw.pop('label', None)
        if 'visible' in kw:
            kw['visible'] = bool(kw['visible'])
        self._sync_indicators()
        i, entry = self._add('inset_indicator', method, *args, inset_ax.core, **kw)
        return InsetIndicator(self, 'inset_indicator', i, entry, label)

    def _sync_indicators(self):
        # Native detach already erased these. Compact just this kind, without
        # replaying the parent (which would reset navigation and change ids).
        gone = set()
        entries = [(k, a) for k, a in self._artists.items() if isinstance(a, InsetIndicator)]
        if not entries:
            return
        # Native-only indicators also occupy slots, but disappear on replay.
        indices = {oid: i for i, oid in enumerate(self.core._indicator_ids())}
        for _, artist in entries:
            index = indices.get(artist._entry.oid)
            if index is None:
                gone.add(id(artist._entry))
                artist._index = None
            else:
                artist._index = index
        self._artists = {(a._kind, a._index) if isinstance(a, InsetIndicator) else key: a
                         for key, a in self._artists.items()
                         if not isinstance(a, InsetIndicator) or a._index is not None}
        if gone:
            self._log[:] = [e for e in self._log if id(e) not in gone]

    @_zorder(2)
    @_takes_visible
    def axhline(self, y=0, xmin=0, xmax=1, **kw):
        """A line across the axes at y, from xmin to xmax (fractions of the frame)."""
        return self._axline(y, xmin, xmax, "horizontal", kw)

    @_zorder(2)
    @_takes_visible
    def axvline(self, x=0, ymin=0, ymax=1, **kw):
        """A line across the axes at x, from ymin to ymax (fractions of the frame)."""
        return self._axline(x, ymin, ymax, "vertical", kw)

    def _axline(self, value, lo, hi, orientation, kw):
        opts, label = self._axline_style(kw)
        opts.update(orientation=orientation, from_=float(lo), to=float(hi))
        i, entry = self._add("axline", "axline", float(value), **opts)
        return RefLine(self, "axline", i, entry, label)

    def _axline_style(self, kw):
        _drop_ignored(kw)
        color = to_rgba(_pop(kw, "color", "c")) or self._c0()
        lw = _pop(kw, "linewidth", "lw")
        ls = _linestyle(_pop(kw, "linestyle", "ls"))
        alpha = kw.pop("alpha", None)
        label = kw.pop("label", None)
        opts = dict(kw, color=color, linewidth=(1.5 if lw is None else float(lw)) * PT)
        if ls is not None:
            opts["linestyle"] = ls
        if alpha is not None:
            opts["alpha"] = float(alpha)
        if label is not None:
            opts["name"] = str(label)
        return opts, label

    @_zorder(2)
    @_takes_visible
    def axline(self, xy1, xy2=None, *, slope=None, **kw):
        """The infinite line through xy1 and xy2, or through xy1 with `slope`, as matplotlib's;
        points in data coordinates (a log axis draws the curve). transform= is not mapped."""
        if kw.pop("transform", None) not in (None, self.transData):
            raise NotImplementedError("axline(): sextant draws it in data coordinates (transform= is not mapped)")
        if xy2 is not None and slope is not None:
            raise TypeError("Cannot specify both 'xy2' and 'slope'")
        if xy2 is None and slope is None:
            raise TypeError("Must specify either 'xy2' or 'slope'")
        opts, label = self._axline_style(kw)
        x1, y1 = (float(v) for v in xy1)
        if xy2 is None:
            args, opts["slope"] = [x1, y1], float(slope)
        else:
            args = [x1, y1, *(float(v) for v in xy2)]
        i, entry = self._add("axline", "axline", *args, **opts)
        return AxLine(self, "axline", i, entry, label)

    @_zorder(1)
    @_takes_visible
    def axhspan(self, ymin, ymax, xmin=0, xmax=1, **kw):
        """A band over y in [ymin, ymax], from xmin to xmax (fractions of the frame).
        Opaque C0 by default, as in matplotlib; pass alpha= to see through it."""
        return self._axspan(ymin, ymax, xmin, xmax, "horizontal", kw)

    @_zorder(1)
    @_takes_visible
    def axvspan(self, xmin, xmax, ymin=0, ymax=1, **kw):
        """A band over x in [xmin, xmax], from ymin to ymax (fractions of the frame)."""
        return self._axspan(xmin, xmax, ymin, ymax, "vertical", kw)

    def _axspan(self, lo, hi, flo, fhi, orientation, kw):
        _drop_ignored(kw)
        color = _pop(kw, "color", "c")
        face = _pop(kw, "facecolor", "fc", default=color)
        edge = _pop(kw, "edgecolor", "ec")
        lw = _pop(kw, "linewidth", "lw")
        alpha = kw.pop("alpha", None)
        label = kw.pop("label", None)
        opts = dict(kw, orientation=orientation, color=to_rgba(face) if face is not None else self._c0(),
                    alpha=1.0 if alpha is None else float(alpha), from_=float(flo), to=float(fhi))
        # An outline only when one is asked for: matplotlib's default edge is invisible.
        if edge is not None and not (isinstance(edge, str) and edge.lower() == "none"):
            opts.update(edgecolor=to_rgba(edge), linewidth=(1.0 if lw is None else float(lw)) * PT)
        elif color is not None and lw is not None:  # color= is the edge's too
            opts["linewidth"] = float(lw) * PT
        if label is not None:
            opts["name"] = str(label)
        i, entry = self._add("axspan", "axspan", float(lo), float(hi), **opts)
        return Span(self, "axspan", i, entry, label)

    @_deferred
    @_zorder(1)
    def fill(self, *args, data=None, **kwargs):
        """fill([x], y, [color], ...): one closed Polygon per group or column."""
        groups = _plot_groups(_plot_data(args, data, kwargs))
        labels = kwargs.get('label')
        if not isinstance(labels, str) and np.iterable(labels):
            if len(groups) != 1:
                raise ValueError('fill(): multiple labels require one group of columns')
            labels = [str(s) for s in kwargs.pop('label')]
        else:
            labels = None
        kw = _polygon_style(kwargs)
        patches = []
        for x, y, fmt in groups:
            y = _polygon_columns(y)
            x = np.arange(len(y))[:, None] if x is None else _polygon_columns(x)
            nx, ny = x.shape[1], y.shape[1]
            if len(x) != len(y) or (nx != ny and min(nx, ny) != 1):
                raise ValueError('fill(): x and y need matching rows and compatible column counts')
            face = to_rgba(_mark_fmt(fmt)[2]) if fmt else None
            count = max(nx, ny) if nx and ny else 0
            if labels is not None and len(labels) != count:
                raise ValueError('fill(): expected one label per column')
            for j in range(count):
                style = kw.copy()
                if labels is not None:
                    style['label'] = labels[j]
                if 'color' not in style:
                    style.setdefault('facecolor', face or self._next_color(patches=True))
                xy = np.column_stack((x[:, j % nx], y[:, j % ny]))
                patches.append(Polygon(xy, **style))
        # A bad vertex or colour in the last group must not leave earlier ones drawn.
        if len(patches) > 1:
            probe = _validation_axes()
            for patch in patches:
                _, args, opts = patch._entry
                probe.shape_poly(*args, **opts)
        return [p._add_to(self) for p in patches]

    @_deferred
    @_zorder(1)
    def arrow(self, x, y, dx, dy, **kwargs):
        """Draw a FancyArrow from (x, y) along (dx, dy); the head extends beyond it by default."""
        return FancyArrow(x, y, dx, dy, **_polygon_style(kwargs, arrow=True))._add_to(self)

    @_deferred
    @_zorder(1)
    def add_patch(self, p):
        """Draw a patch from sextant.patches in this axes and return it."""
        if not isinstance(p, _Patch):
            raise TypeError(f"add_patch(): expected a sextant.patches artist, not {type(p).__name__}")
        if p.axes is not None:
            raise ValueError("Can not reset the Axes. You are probably trying to re-use an artist in more "
                             "than one Axes which is not supported")
        return p._add_to(self)

    @_replace_data(names=("x", "explode", "labels", "colors"))
    @_zorder(1)
    def pie(self, x, explode=None, labels=None, colors=None, autopct=None, pctdistance=0.6, shadow=False,
            labeldistance=1.1, startangle=0, radius=1, counterclock=True, wedgeprops=None, textprops=None,
            center=(0, 0), frame=False, rotatelabels=False, *, normalize=True, hatch=None, data=None, zorder=None):
        """matplotlib's pie(): (wedges, texts), and autotexts with autopct -- a PieWedge
        per slice, a PieText per label and per percent. One sextant pie draws them all.
        Turns the axis off unless frame=True; the aspect becomes 1. wedgeprops takes
        width, edgecolor, linewidth and alpha; textprops color and fontsize."""
        if callable(autopct):
            raise TypeError("pie(): sextant formats the percents itself; give autopct as a format string "
                            "such as '%1.1f%%'")
        if autopct is not None and not isinstance(autopct, str):
            raise TypeError("pie(): autopct must be a format string")
        if shadow:
            raise ValueError("pie(): sextant draws no shadow")
        if hatch is not None:
            raise ValueError("pie(): sextant draws no hatching")
        if rotatelabels:
            raise ValueError("pie(): sextant draws the labels horizontal (rotatelabels=False)")
        values = _bar_heights(x).ravel()
        n = len(values)
        radius = float(radius)
        opts = {"radius": radius, "pctdistance": float(pctdistance), "startangle": float(startangle),
                "counterclock": bool(counterclock), "normalize": bool(normalize),
                "labeldistance": None if labeldistance is None else float(labeldistance),
                "cx": float(center[0]), "cy": float(center[1])}
        if labels is not None:
            opts["labels"] = [str(s) for s in labels]
        if explode is not None:
            # matplotlib's explode is in data units, sextant's a fraction of the radius.
            opts["explode"] = _vec(explode) / radius if radius > 0 else _vec(explode)
        if autopct is not None:
            opts["autopct"] = autopct
        # The slices take the patch cycle in turn, as matplotlib's; colors= repeats.
        if colors is None:
            opts["colors"] = [self._next_color(patches=True) for _ in range(n)]
        else:
            colors = list(colors)
            opts["colors"] = [to_rgba(colors[k % len(colors)]) for k in range(n)] if colors else []
        w = dict(wedgeprops or {})
        _drop_ignored(w)
        width = w.pop("width", None)
        if width is not None:
            opts["inner"] = radius - float(width)
        edge = _pop(w, "edgecolor", "ec")
        lw = _pop(w, "linewidth", "lw")
        if edge is not None and not (isinstance(edge, str) and edge.lower() in ("none", "face")):
            opts.update(edgecolor=to_rgba(edge), linewidth=(1.0 if lw is None else float(lw)) * PT)
        alpha = w.pop("alpha", None)
        if alpha is not None:
            opts["alpha"] = float(alpha)
        if w:
            raise TypeError(f"pie(): unsupported wedgeprops key(s) {sorted(w)} (width, edgecolor, linewidth, alpha)")
        t = dict(textprops or {})
        _drop_ignored(t)
        color = _pop(t, "color", "c")
        if color is not None:
            opts["textcolor"] = to_rgba(color)
        size = _pop(t, "fontsize", "size")
        if size is not None:
            opts["fontsize"] = _fontsize(size)
        if t:
            raise TypeError(f"pie(): unsupported textprops key(s) {sorted(t)} (color, fontsize)")
        i, entry = self._add("pie", "pie", values.astype(float), **opts)
        if frame:
            self._call("set_axis_visible", True)
        pie = _Pie(self, i, entry)
        pie.wedges = [PieWedge(pie, k) for k in range(n)]
        texts = [PieText(pie, k, False) for k in range(n)] if labeldistance is not None else []
        autotexts = [PieText(pie, k, True) for k in range(n)] if autopct is not None else []
        pie.texts = texts + autotexts
        return PieContainer(pie, values, texts, autotexts if autopct is not None else None)

    @_deferred
    def pie_label(self, container, /, labels, *, distance=.6, textprops=None, rotate=False, alignment='auto'):
        """Add independent texts to a pie. A format string takes {absval} and {frac}."""
        if not isinstance(container, PieContainer) or container._pie.axes is not self:
            raise ValueError('pie_label(): expected a pie container from these axes')
        if alignment not in ('auto', 'center', 'outer'):
            raise ValueError("pie_label(): alignment must be 'auto', 'center' or 'outer'")
        distance = float(distance)
        if not math.isfinite(distance):
            raise ValueError('pie_label(): distance must be finite')
        outer = alignment == 'outer' or (alignment == 'auto' and distance > 1)
        pie = container._pie
        values, fracs = container.values, container.fracs
        if isinstance(labels, str):
            labels = [labels.format(absval=v, frac=f) for v, f in zip(values, fracs, strict=True)]
        else:
            labels = list(labels)
        if len(labels) != len(values) or len(values) != len(container.wedges):
            raise ValueError('pie_label(): expected one label per wedge')
        opts = pie._entry[2]
        angle = opts['startangle']
        rows = []
        for wedge, label, frac in zip(container.wedges, labels, fracs, strict=True):
            sweep = (360 if opts['counterclock'] else -360) * frac
            mid = angle + sweep / 2
            angle += sweep
            radians = math.radians(mid)
            cx, cy = wedge._center_at(radians)
            x = cx + wedge.r * distance * math.cos(radians)
            y = cy + wedge.r * distance * math.sin(radians)
            ha = ('left' if x > 0 else 'right') if outer else 'center'
            va = ('bottom' if y > 0 else 'top') if rotate and outer else 'center'
            rotation = mid + (0 if x > 0 else 180) if rotate else 0
            rows.append((label, x, y, dict(ha=ha, va=va, rotation=rotation)))
        texts = _draw_labels(self, rows, dict(textprops or {}))
        # Like the pie's own labels, include the anchors in automatic limits.
        # As for box ticks, split x and y so no point can be drawn or picked.
        anchors = [t.get_position() for t in texts if t.get_text() and t.get_visible()]
        if anchors:
            xs, ys = zip(*anchors, strict=True)
            bounds = [min(xs), max(xs), np.nan, np.nan], [np.nan, np.nan, min(ys), max(ys)]
            container._limits.append(self._call('scatter', *bounds, color=self._c0(), show_legend=False))
        container.add_texts(texts)
        return texts

    # --- filled areas --------------------------------------------------------------

    @_replace_data(names=("x", "y1", "y2", "where"))
    @_zorder(1)
    @_takes_visible
    def fill_between(self, x, y1, y2=0, where=None, interpolate=False, step=None, *, data=None, **kw):
        """The area between y1(x) and y2(x), as matplotlib's. Returns a
        FillBetweenPolyCollection."""
        return self._fill_between("fill_between", x, y1, y2, where, interpolate, step, "horizontal", kw)

    @_replace_data(names=("y", "x1", "x2", "where"))
    @_zorder(1)
    @_takes_visible
    def fill_betweenx(self, y, x1, x2=0, where=None, step=None, interpolate=False, *, data=None, **kw):
        """The area between x1(y) and x2(y), as matplotlib's."""
        return self._fill_between("fill_betweenx", y, x1, x2, where, interpolate, step, "vertical", kw)

    def _fill_between(self, method, t, f1, f2, where, interpolate, step, orientation, kw):
        t = _vec(t)
        f1 = np.broadcast_to(np.asarray(f1, dtype=float), t.shape).astype(float)
        f2 = float(f2) if np.ndim(f2) == 0 else _vec(f2)
        color = kw.pop("color", None)
        face = _pop(kw, "facecolor", "facecolors", "fc", default=color)
        edge = _pop(kw, "edgecolor", "edgecolors", "ec", default=color)  # color= is the outline's too
        label = kw.pop("label", None)
        face = to_rgba(face) if face is not None else self._next_color(patches=True)
        if isinstance(edge, str) and edge == "face":
            edge = face
        opts = _area_style(method, kw, edge, step)
        opts["color"] = face
        if orientation != "horizontal":
            opts["orientation"] = orientation
        exclude = _exclude(where, len(t), method)
        if exclude is not None:
            opts["exclude"] = exclude
        if interpolate:
            opts["interpolate"] = True
        if label is not None:
            opts["name"] = str(label)
        lw = opts.pop("_linewidth")
        i, entry = self._add("fill", "fill", t, f1, f2, **opts)
        return FillBetweenPolyCollection(self, "fill", i, entry, label, lw)

    @_replace_data
    @_zorder(1)
    @_takes_visible
    def stackplot(self, x, *args, labels=(), colors=None, hatch=None, baseline="zero", data=None, **kw):
        """Stacked areas, as matplotlib's: a list with a StackLayer per layer, views on one
        sextant stack (picked per layer, restacked on edit). Layers past `labels` are
        unnamed; `colors` repeats as needed (unset: the line colour cycle, one per layer)."""
        if hatch is not None:
            raise ValueError("stackplot(): sextant draws no hatching")
        if not args:
            raise TypeError("stackplot(x, y): no layers given")
        x = _vec(x)
        ys = np.vstack([np.asarray(a, dtype=float) for a in args])
        n = len(ys)
        edge = _pop(kw, "edgecolor", "edgecolors", "ec")
        opts = _area_style("stackplot", kw, edge, kw.pop("step", None))
        lw = opts.pop("_linewidth")
        if colors is not None:
            colors = list(colors)
            fill_colors = [to_rgba(colors[k % len(colors)]) for k in range(n)]
        else:
            fill_colors = [self._next_color() for _ in range(n)]
        labels = [str(s) for s in labels][:n]
        names = labels + [""] * (n - len(labels))
        i, entry = self._add("stack", "stack", x, ys, baseline=baseline, colors=fill_colors, names=names, **opts)
        stack = _Stack(self, i, entry, lw)
        stack.layers = [StackLayer(stack, k) for k in range(n)]
        return list(stack.layers)

    # --- arrow fields ---------------------------------------------------------------

    @_replace_data
    @_zorder(1)
    @_takes_visible
    def quiver(self, *args, scale=None, scale_units=None, units="width", angles="uv", width=None, headwidth=3,
               headlength=5, pivot="tail", color=None, cmap=None, norm=None, clim=None, alpha=None, label=None,
               colorbar=False, data=None, **kw):
        """quiver([X, Y], U, V, [C], **kwargs), as matplotlib's, drawn in data units: an
        arrow runs from (x, y) by (u, v) / scale (angles='uv' draws as 'xy', which is the
        same at equal aspect). Unset scale picks matplotlib's mean arrow length; a scale
        is read in scale_units 'xy', 'x', 'y', 'width' or 'height'. Returns a Quiver."""
        _drop_ignored(kw)
        for k in ("headaxislength", "minshaft", "minlength"):  # shape details sextant has no knob for
            kw.pop(k, None)
        x, y, u, v, c = _quiver_args(args)
        if not (isinstance(angles, str) and angles in ("uv", "xy")):
            raise ValueError("quiver(): sextant draws angles='xy' (and 'uv' as 'xy'), not per-arrow angles")
        lw = _pop(kw, "linewidths", "linewidth", "lw")
        edge = _pop(kw, "edgecolors", "edgecolor", "ec")
        if lw is not None and np.any(np.asarray(lw, dtype=float) > 0):
            raise ValueError("quiver(): sextant draws arrows without an outline")
        del edge
        face = _pop(kw, "facecolors", "facecolor", "fc", default=color)
        w_px, h_px = self._frame_px()
        if width is None:
            shaft = 0.06 / min(max(math.sqrt(len(x)), 8.0), 25.0) * w_px
        else:
            per = {"width": w_px, "height": h_px, "dots": 100.0 / self.figure._dpi, "inches": 100.0}.get(units)
            if per is None:
                raise ValueError(f"quiver(): sextant sizes arrows in pixels; width= in units {units!r} needs "
                                 "'width', 'height', 'dots' or 'inches'")
            shaft = float(width) * per
        opts = dict(kw, amp=_quiver_amp(x, y, u, v, scale, scale_units or units), pivot=pivot, width=shaft,
                    head_width=float(headwidth) * shaft, head_length=float(headlength) * shaft)
        if alpha is not None:
            opts["alpha"] = float(alpha)
        if label is not None:
            opts["name"] = str(label)
        if c is not None:
            cv = clim if clim is not None else (None, None)
            opts.update(_norm_opts(c, cv[0], cv[1], norm), colorbar=bool(colorbar))
            cmap = _rc_cmap(cmap)
            if cmap is not None:
                opts["cmap"] = cmap
            i, entry = self._add("quiver", "quiver", x, y, u, v, c, **opts)
        else:
            opts["color"] = to_rgba(face) if face is not None else (0.0, 0.0, 0.0, 1.0)  # matplotlib's black
            i, entry = self._add("quiver", "quiver", x, y, u, v, **opts)
        handle = Quiver(self, "quiver", i, entry, label)
        if c is not None:
            self.figure._mappable = handle
        return handle

    def _frame_px(self):
        """The frame's (width, height) in px at matplotlib's default subplot layout
        (left .125, right .9, bottom .11, top .88, wspace = hspace = .2): what quiver's
        'width'/'height' units are measured against."""
        return self._nominal_frame_px(self._host or self, {})

    @staticmethod
    def _nominal_frame_px(ax, frames):
        # Walk mixed-projection ancestors iteratively. Cache each nominal box
        # once when detaching a subtree, independent of current-axes order.
        path = []
        while ax not in frames and getattr(ax, '_inset_parent', None) is not None:
            path.append(ax)
            ax = ax._inset_parent
        if ax in frames:
            W, H = frames[ax]
        else:
            W, H = getattr(ax, '_detached_ref', ax.figure._size)
            span = getattr(ax, '_span', None)
            if span is not None:
                W, H = frames[ax] = Axes._grid_frame_px(W, H, span)
            else:
                path.append(ax)
        for item in reversed(path):
            try:
                _, _, w, h = item.position()
            except ValueError:  # an adapter constructed over a grid axes directly
                w, h = 0.775, 0.77
            W, H = frames[item] = min(w * W, 2**40), min(h * H, 2**40)
        return W, H

    @staticmethod
    def _grid_frame_px(W, H, span):
        (R, C), first, last = span
        r0, c0 = divmod(first - 1, C)
        r1, c1 = divmod(last - 1, C)
        cw = 0.775 * W / (C + 0.2 * (C - 1))
        ch = 0.77 * H / (R + 0.2 * (R - 1))
        k, m = c1 - c0 + 1, r1 - r0 + 1
        return k * cw + (k - 1) * 0.2 * cw, m * ch + (m - 1) * 0.2 * ch

    @_replace_data(names=("x", "y", "xerr", "yerr"), label="y")
    @_deferred
    @_zorder(2)
    @_takes_visible
    def errorbar(self, x, y, yerr=None, xerr=None, fmt="", ecolor=None, elinewidth=None, capsize=None,
                 label=None, *, errorevery=1, **kw):
        _drop_ignored(kw)
        for k in ("capthick", "barsabove", "lolims", "uplims", "xlolims", "xuplims"):
            kw.pop(k, None)
        x, y = _vec(x), _vec(y)
        if isinstance(errorevery, numbers.Integral):
            errorevery = (0, errorevery)
        if not (isinstance(errorevery, tuple) and len(errorevery) == 2
                and all(isinstance(k, numbers.Integral) for k in errorevery)):
            raise ValueError("errorbar(): errorevery must be an integer or a pair of integers")
        keep = np.zeros(len(x), dtype=bool)
        keep[slice(errorevery[0], None, errorevery[1])] = True
        if fmt == "none":  # error bars alone
            fmt, kw["linestyle"] = "", "none"
        ls, mk, fc = parse_fmt(fmt)
        mk = kw.pop("marker", mk)
        if mk in ("", " ", "none", "None"):
            mk = None
        color = to_rgba(_pop(kw, "color", "c", default=fc)) or self._next_color()
        ls = _linestyle(_pop(kw, "linestyle", "ls", default=ls if ls is not None else ("-" if mk is None else "none")))
        lw = _pop(kw, "linewidth", "lw")
        alpha = kw.pop("alpha", None)
        kw.pop("markersize", None), kw.pop("ms", None)
        eopts = {}
        err = self._err(len(x), xerr, yerr, ecolor, capsize, {"elinewidth": elinewidth}, eopts, keep=keep)
        marker = None if mk is None else _marker(mk)
        common = dict(kw)
        if alpha is not None:
            common["alpha"] = alpha
        if label is not None:
            common["name"] = str(label)
        if mk is None or ls != "none":
            if mk is not None:
                mopts = dict(color=color, marker=marker, size=6.0 * PT, alpha=1.0, show_legend=False)
                _validation_axes().scatter([0.0], [0.0], **mopts)
            opts = dict(common, color=color, linestyle=ls, linewidth=(lw if lw is not None else 1.5) * PT, **eopts)
            i, entry = self._add("line", "line", x, y, err=err, **opts)
            handle = Line2D(self, "line", i, entry, label)
            if mk is not None:
                j, mentry = self._add("scatter", "scatter", x, y, **mopts)
                handle._markers = (j, mentry)
                self._artists[("scatter", j)] = handle
            return handle
        opts = dict(common, color=color, marker=marker, size=6.0 * PT, **eopts)
        opts.setdefault("alpha", 1.0)
        i, entry = self._add("scatter", "scatter", x, y, err=err, **opts)
        return Line2D(self, "scatter", i, entry, label)

    @staticmethod
    def _err(n, xerr, yerr, ecolor, capsize, error_kw, opts, *, keep=None):
        """ErrorBar from matplotlib's xerr/yerr, and its style into opts['errorbar']."""
        xlo, xhi = _errorbar(xerr, n, "xerr")
        ylo, yhi = _errorbar(yerr, n, "yerr")
        if all(v is None for v in (xlo, xhi, ylo, yhi)):
            return None
        style = {"capsize": float(capsize) * PT if capsize is not None else 0.0}
        error_kw = dict(error_kw or {})
        ecolor = error_kw.pop("ecolor", ecolor)
        if ecolor is not None:
            style["color"] = to_rgba(ecolor)
        elw = _pop(error_kw, "elinewidth", "lw", "linewidth")
        if elw is not None:
            style["linewidth"] = float(elw) * PT
        if "capsize" in error_kw:
            style["capsize"] = float(error_kw["capsize"]) * PT
        opts["errorbar"] = style

        def selected(a):
            if a is None or keep is None or a.shape == (0,):
                return a
            if np.any(a < 0):
                raise ValueError("errorbar(): xerr and yerr must not contain negative values")
            try:
                a = np.broadcast_to(a, (n,))
            except ValueError as exc:
                raise ValueError("errorbar(): xerr and yerr must broadcast to the number of samples") from exc
            return np.where(keep, a, 0.0)

        return _sextant.ErrorBar(x_cap_lo=selected(xlo), x_cap_hi=selected(xhi),
                                 y_cap_lo=selected(ylo), y_cap_hi=selected(yhi))

    @_replace_data
    @_zorder(0)
    @_takes_visible
    def imshow(self, X, cmap=None, vmin=None, vmax=None, origin=None, extent=None, alpha=None,
               label=None, colorbar=False, aspect=None, **kw):
        """matplotlib's imshow() for 2-D scalar data or (rows, cols, 3 or 4) RGB(A) (alpha= multiplies
        the alpha channel of RGB(A) data only). Unlike matplotlib, the frame keeps
        its shape unless aspect= is given ('equal', 'auto' or a number; see set_aspect())."""
        _drop_ignored(kw)
        norm = kw.pop("norm", None)
        a = np.asarray(X)
        a = a.copy() if a.dtype == np.uint8 else a.astype(float)  # the record owns its pixels
        if a.ndim not in (2, 3) or (a.ndim == 3 and a.shape[2] not in (3, 4)):
            raise ValueError("imshow(): data is (rows, cols) or (rows, cols, 3 or 4)")
        rgb = a.ndim == 3
        rows, cols = a.shape[:2]
        origin = origin or "upper"
        if rgb:
            opts = dict(kw)
            if alpha is not None:  # multiplies the alpha channel
                alpha = np.array(alpha, dtype=float)
                a = _rgba_image(a, alpha)
        else:
            opts = dict(kw, colorbar=bool(colorbar), **_norm_opts(a, vmin, vmax, norm))
            cmap = _rc_cmap(cmap)
            if cmap is not None:
                opts["cmap"] = cmap
        if label is not None:
            opts["name"] = str(label)
        if extent is None:
            # matplotlib's: pixel centres on integers; 'upper' puts row 0 at the
            # top with the y axis pointing down.
            xr, yr = (-0.5, cols - 0.5), (-0.5, rows - 0.5)
            i, entry = self._place_image(rgb, a, xr, yr, "lower", opts)
            if origin == "upper" and not self._axis_groups["y"].limits_frozen():
                self._set_implicit_limits("y", rows - 0.5, -0.5)
        else:
            left, right, bottom, top = extent
            i, entry = self._place_image(rgb, a, (left, right), (bottom, top), origin, opts)
        if alpha is not None and not rgb:
            warnings.warn("imshow(): alpha is not supported by sextant scalar heatmaps; ignored", stacklevel=2)
        if aspect is not None:
            self.set_aspect(aspect)
        handle = AxesImage(self, "heatmap", i, entry, label, alpha=alpha if rgb else None)
        self.figure._mappable = handle
        return handle

    @_zorder(1)
    @_takes_visible
    def tripcolor(self, *args, triangles=None, cmap=None, norm=None, vmin=None, vmax=None, shading="gouraud",
                  label=None, colorbar=False, **kw):
        """tripcolor(x, y, [triangles,] C) or tripcolor(triang, C): one value per vertex,
        interpolated across each triangle (shading='gouraud'; without triangles, the Delaunay
        triangulation). Returns a TriMesh."""
        _drop_ignored(kw)
        for k in ("alpha", "edgecolors", "facecolors", "linewidth", "linewidths", "antialiased"):
            kw.pop(k, None)
        if shading != "gouraud":
            raise ValueError("tripcolor(): sextant draws shading='gouraud' only")
        if len(args) == 2 and hasattr(args[0], "triangles"):
            tri, C = args
            x, y, triangles = tri.x, tri.y, tri.triangles
        elif len(args) == 3:
            x, y, C = args
        elif len(args) == 4:
            x, y, triangles, C = args
        else:
            raise TypeError("tripcolor(x, y, [triangles,] C) or tripcolor(triangulation, C)")
        x, y, C = _vec(x), _vec(y), _vec(C)
        if len(C) != len(x):
            raise ValueError("tripcolor(): one value per vertex is drawn; C must be as long as x")
        opts = dict(kw, colorbar=bool(colorbar), **_norm_opts(C, vmin, vmax, norm))
        cmap = _rc_cmap(cmap)
        if cmap is not None:
            opts["cmap"] = cmap
        if label is not None:
            opts["name"] = str(label)
        tri = None if triangles is None else np.asarray(triangles)
        i, entry = self._add("heatmap_tri", "heatmap_tri", x, y, C, tri, **opts)
        handle = TriMesh(self, "heatmap_tri", i, entry, label)
        self.figure._mappable = handle
        return handle

    @_replace_data(names=("x", "y", "C"), label="y")
    @_zorder(1)
    @_counts_only
    def hexbin(self, x, y, C=None, *, gridsize=100, bins=None, xscale="linear", yscale="linear",
               extent=None, cmap=None, norm=None, vmin=None, vmax=None, alpha=None, linewidths=None,
               edgecolors="face", reduce_C_function=np.mean, mincnt=None, marginals=False,
               colorizer=None, data=None, **kwargs):
        """Count points in a hexagonal grid. Returns a TriMesh with one value and offset
        per retained cell. bins='log' colours the counts logarithmically. No C reduction,
        logarithmic axes, marginal histograms, transparency or separate outlines."""
        if C is not None:
            raise TypeError("hexbin(): C is not supported; bins hold counts")
        if str(xscale).lower() != "linear" or str(yscale).lower() != "linear":
            raise ValueError("hexbin(): only linear xscale and yscale are supported")
        if marginals or colorizer is not None:
            raise TypeError("hexbin(): marginals and colorizer are not supported")
        if alpha is not None and np.any(np.asarray(alpha) != 1):
            raise ValueError("hexbin(): only opaque hexagons (alpha=1) are supported")
        linewidths = _pop(kwargs, "lw", "linewidth", default=linewidths)
        edgecolors = _pop(kwargs, "ec", "edgecolor", default=edgecolors)
        if (linewidths is None or np.any(np.asarray(linewidths) != 0)) and edgecolors is not None:
            if str(edgecolors).lower() != "face" and to_rgba(edgecolors)[-1] != 0:
                raise ValueError("hexbin(): visible outlines are not supported; use edgecolors='none'")
        if bins is not None:
            if not isinstance(bins, str) or bins.lower() != "log":
                raise ValueError("hexbin(): bins must be None or 'log'")
            if norm is None:
                norm = "log"
            else:
                warnings.warn("hexbin(): ignoring bins='log' because norm is set", stacklevel=2)

        if np.ndim(gridsize) == 0:
            nx = operator.index(gridsize)
            ny = int(nx / math.sqrt(3))
        else:
            nx, ny = map(operator.index, gridsize)
        if nx < 1 or ny < 1:
            raise ValueError("hexbin(): gridsize must give at least one column and one row")
        x, y = (np.ma.asarray(a, dtype=float).filled(np.nan).ravel() for a in (x, y))
        if len(x) != len(y):
            raise ValueError("hexbin(): x and y must be the same length")
        good = np.isfinite(x) & np.isfinite(y)
        x, y = x[good], y[good]  # owned by the replay record
        if extent is None:
            xr, yr = _hex_range(x), _hex_range(y)
        else:
            left, right, bottom, top = map(float, extent)
            xr, yr = (left, right), (bottom, top)

        _drop_ignored(kwargs)
        label = kwargs.pop("label", None)
        if label is not None:
            kwargs["name"] = str(label)
        for key, own in (("xbins", "gridsize"), ("ybins", "gridsize"), ("xrange", "extent"), ("yrange", "extent")):
            if key in kwargs:
                raise TypeError(f"hexbin(): give {own}= instead of {key}=")
        if mincnt is not None and "cmin" in kwargs:
            raise TypeError("hexbin(): give mincnt= or cmin=, not both")
        opts = dict(kwargs, xbins=nx, ybins=ny, xrange=xr, yrange=yr)
        if mincnt is None:
            mincnt = opts.pop("cmin", None)
        if mincnt is not None:
            opts["cmin"] = float(mincnt)
        cmap = _rc_cmap(cmap)
        if cmap is not None:
            opts["cmap"] = cmap
        core, lo, hi = resolve_norm(norm)
        if core is not None:
            opts["norm"] = core
        for key, value in (("vmin", lo if vmin is None else vmin), ("vmax", hi if vmax is None else vmax)):
            if value is not None:
                opts[key] = float(value)
        i, entry = self._add("heatmap_tri", "hist_hex", x, y, **opts)
        if i == self.core.heatmap_tri_count():
            handle = _HexBin(self, "empty_hexbin", id(entry), entry, label)
        else:
            handle = _HexBin(self, "heatmap_tri", i, entry, label)
        self.figure._mappable = handle
        return handle

    @_replace_data(names=("x", "y", "weights"))
    @_zorder(1)
    @_takes_visible
    def hist2d(self, x, y, bins=10, range=None, density=False, weights=None, cmin=None, cmax=None,
               cmap=None, norm=None, vmin=None, vmax=None, label=None, colorbar=False, **kw):
        """matplotlib's hist2d(): the counts (or density) of each bin as a heatmap. Returns
        (counts, xedges, yedges, image) with the counts shaped (nx, ny) as matplotlib's.
        weights= sums them per bin here and draws the sums."""
        _drop_ignored(kw)
        x, y = _vec(x), _vec(y)
        ok = np.isfinite(x) & np.isfinite(y)
        if weights is not None:  # sextant counts points: bin here and draw the sums
            w = _vec(weights)
            if len(w) != len(x):
                raise ValueError("hist2d(): weights must be as long as x")
            ok &= np.isfinite(w)
            counts, xe, ye = np.histogram2d(x[ok], y[ok], bins=bins, range=range, weights=w[ok],
                                            density=bool(density))
            if cmin is not None:
                counts = np.where(counts < cmin, np.nan, counts)
            if cmax is not None:
                counts = np.where(counts > cmax, np.nan, counts)
            opts = dict(kw, colorbar=bool(colorbar), **_norm_opts(counts, vmin, vmax, norm))
            cmap = _rc_cmap(cmap)
            if cmap is not None:
                opts["cmap"] = cmap
            if label is not None:
                opts["name"] = str(label)
            _image_labels(opts, rows=counts.shape[1], cols=counts.shape[0])
            # The caller can mutate the returned counts without changing a later replay.
            i, entry = self._add("heatmap", "heatmap_rec", counts.copy(order="C"), xe, ye, **opts)
            handle = AxesImage(self, "heatmap", i, entry, label)
            self.figure._mappable = handle
            return counts, xe, ye, handle
        opts = dict(kw, density=bool(density), colorbar=bool(colorbar))
        if range is not None:
            (opts["xrange"], opts["yrange"]) = (tuple(float(v) for v in r) for r in range)
        if np.ndim(bins) == 0:
            opts["xbins"] = opts["ybins"] = int(bins)
        elif len(bins) == 2:
            for ax_, b in zip("xy", bins, strict=True):
                if np.ndim(b) == 0:
                    opts[ax_ + "bins"] = int(b)
                else:
                    opts[ax_ + "_edges"] = _vec(b)
        else:
            raise ValueError("hist2d(): bins is an int, (nx, ny) or (xedges, yedges)")
        if cmin is not None:
            opts["cmin"] = float(cmin)
        if cmax is not None:
            opts["cmax"] = float(cmax)
        cmap = _rc_cmap(cmap)
        if cmap is not None:
            opts["cmap"] = cmap
        core, nvmin, nvmax = resolve_norm(norm)
        if core is not None:
            opts["norm"] = core
        for key, v in (("vmin", nvmin if vmin is None else vmin), ("vmax", nvmax if vmax is None else vmax)):
            if v is not None:
                opts[key] = float(v)
        if label is not None:
            opts["name"] = str(label)
        i, entry = self._add("heatmap", "hist2d", x, y, **opts)
        handle = AxesImage(self, "heatmap", i, entry, label)
        self.figure._mappable = handle
        hist_bins = [opts.get("x_edges", opts.get("xbins", 10)), opts.get("y_edges", opts.get("ybins", 10))]
        counts, xe, ye = np.histogram2d(x[ok], y[ok], bins=hist_bins, range=range, density=bool(density))
        if cmin is not None:
            counts = np.where(counts < cmin, np.nan, counts)
        if cmax is not None:
            counts = np.where(counts > cmax, np.nan, counts)
        return counts, xe, ye, handle

    @staticmethod
    def _grid_axes(X, Y, name):
        """The 1-D x and y of a meshgrid pair (or of 1-D inputs); raises for a curvilinear grid."""
        if X.ndim == 2 and Y.ndim == 2:
            if not (np.array_equal(X, np.broadcast_to(X[0], X.shape))
                    and np.array_equal(Y, np.broadcast_to(Y[:, :1], Y.shape))):
                raise ValueError(f"{name}(): X and Y must form a rectilinear meshgrid (sextant has no curvilinear grids)")
            return X[0], Y[:, 0]
        if X.ndim == 1 and Y.ndim == 1:
            return X, Y
        raise ValueError(f"{name}(): X and Y are both 1-D or both 2-D")

    @staticmethod
    def _contour_args(args, name):
        """contour([X, Y], Z, [levels]) as 1-D x, 1-D y, Z and the levels (or None)."""
        args = list(args)
        if len(args) in (2, 4):
            levels = args.pop()
        else:
            levels = None
        if len(args) == 1:
            Z = np.asarray(args[0], dtype=float)
            if Z.ndim != 2:
                raise ValueError(f"{name}(): Z must be (rows, cols)")
            x, y = np.arange(Z.shape[1], dtype=float), np.arange(Z.shape[0], dtype=float)
        elif len(args) == 3:
            X, Y, Z = (np.asarray(a, dtype=float) for a in args)
            x, y = Axes._grid_axes(X, Y, name)
        else:
            raise TypeError(f"{name}(Z, [levels]) or {name}(X, Y, Z, [levels])")
        if Z.shape != (len(y), len(x)):
            raise ValueError(f"{name}(): Z must be (len(y), len(x)) = ({len(y)}, {len(x)}), got {Z.shape}")
        return np.asarray(x, dtype=float), np.asarray(y, dtype=float), Z, levels

    def _contour(self, filled, args, levels, colors, cmap, norm, vmin, vmax, linewidths, alpha, label, colorbar,
                 fontsize, kw):
        _drop_ignored(kw)
        name = "contourf" if filled else "contour"
        origin, extent = kw.pop("origin", None), kw.pop("extent", None)
        for k, ok_ in (("linestyles", ("solid", None)), ("negative_linestyles", ("solid", None)),
                       ("extend", ("neither", None)), ("hatches", (None,))):
            v = kw.pop(k, None)
            if v not in ok_ if isinstance(v, (str, type(None))) else True:
                raise ValueError(f"{name}(): {k}={v!r} is not supported (sextant draws solid lines, no extension or hatching)")
        for k in ("antialiased", "locator", "corner_mask"):
            kw.pop(k, None)
        x, y, Z, plevels = self._contour_args(args, name)
        if origin is not None or extent is not None:
            if len(args) not in (1, 2):
                raise ValueError(f"{name}(): origin/extent apply to {name}(Z, [levels]) only")
            rows, cols = Z.shape
            if origin not in (None, "upper", "lower", "image"):
                raise ValueError(f"{name}(): origin is 'upper' or 'lower'")
            if extent is None:
                x, y = np.arange(cols, dtype=float), np.arange(rows, dtype=float)
            else:
                x0, x1, y0, y1 = (float(v) for v in extent)
                if origin is None:  # corners are the positions of Z[0, 0] and Z[-1, -1]
                    x, y = np.linspace(x0, x1, cols), np.linspace(y0, y1, rows)
                else:  # pixel boundaries, as imshow's
                    x = x0 + (np.arange(cols) + 0.5) * (x1 - x0) / cols
                    y = y0 + (np.arange(rows) + 0.5) * (y1 - y0) / rows
            if origin in ("upper", "image"):  # row 0 at the top
                y = y[::-1]
            if y[0] > y[-1]:  # the core wants ascending axes
                y, Z = y[::-1], Z[::-1]
            if x[0] > x[-1]:
                x, Z = x[::-1], Z[:, ::-1]
        levels = plevels if plevels is not None else levels
        opts = dict(kw, colorbar=bool(colorbar))
        if filled:
            opts["filled"] = True
        if levels is not None:
            if np.ndim(levels) == 0:
                opts["nlevels"] = int(levels)
            else:
                opts["levels"] = _vec(levels).copy()
        if colors is not None:
            if filled:
                raise ValueError("contourf(): colors= is not supported; use cmap=")
            cs = [colors] if isinstance(colors, str) or (np.ndim(colors) == 1 and np.asarray(colors).dtype.kind in "fiu")                 else list(colors)
            if len(cs) != 1:
                raise ValueError(f"{name}(): one line colour is drawn; colors= is a single colour")
            opts["line_color"] = to_rgba(cs[0])
        else:
            cmap = _rc_cmap(cmap)
        if linewidths is not None and not filled:
            opts["linewidth"] = float(np.asarray(linewidths).flat[0]) * PT
        if cmap is not None:
            opts["cmap"] = cmap
        core, nvmin, nvmax = resolve_norm(norm)
        if core is not None:
            opts["norm"] = core
        for key, v in (("vmin", nvmin if vmin is None else vmin), ("vmax", nvmax if vmax is None else vmax)):
            if v is not None:
                opts[key] = float(v)
        if fontsize is not None:
            opts["fontsize"] = float(fontsize) * PT
        if alpha is not None:
            warnings.warn("contour(): alpha is not supported by sextant contours; ignored", stacklevel=3)
        if label is not None:
            opts["name"] = str(label)
        i, entry = self._add("contour", "contour", x.copy(), y.copy(), Z.T.copy(), **opts)
        handle = ContourSet(self, "contour", i, entry, label)
        if filled or colors is None:
            self.figure._mappable = handle
        return handle

    @_replace_data
    @_zorder(2)
    @_takes_visible
    def contour(self, *args, levels=None, colors=None, cmap=None, norm=None, vmin=None, vmax=None,
                linewidths=None, alpha=None, label=None, colorbar=False, **kw):
        """matplotlib's contour([X, Y], Z, [levels]): lines at the levels over a grid (X and
        Y 1-D, or the meshgrid). Returns a ContourSet; ax.clabel(cs) labels the lines."""
        return self._contour(False, args, levels, colors, cmap, norm, vmin, vmax, linewidths, alpha, label,
                             colorbar, None, kw)

    @_replace_data
    @_zorder(1)
    @_takes_visible
    def contourf(self, *args, levels=None, colors=None, cmap=None, norm=None, vmin=None, vmax=None, alpha=None,
                 label=None, colorbar=False, **kw):
        """matplotlib's contourf([X, Y], Z, [levels]): bands between the levels."""
        return self._contour(True, args, levels, colors, cmap, norm, vmin, vmax, None, alpha, label,
                             colorbar, None, kw)

    def clabel(self, cs, levels=None, *, fontsize=None, inline=True, **kw):
        """Label a contour's lines inline with their levels (the levels argument, inline=False
        and formatting keywords are not offered)."""
        if levels is not None or not inline:
            raise ValueError("clabel(): sextant labels every line inline; levels= and inline=False are not offered")
        _drop_ignored(kw)
        extra = {} if fontsize is None else {"fontsize": float(fontsize) * PT}
        cs._set_options(labels=True, **extra)
        return []

    def _place_image(self, rgb, a, xr, yr, origin, opts):
        if rgb:
            return self._add("heatmap", "imshow_rgb", a, xrange=xr, yrange=yr, origin=origin, **opts)
        return self._add("heatmap", "heatmap", _image_grid(a, opts), xr, yr, origin=origin, **opts)

    @_replace_data
    @_deferred
    @_zorder(1)
    def pcolor(self, *args, shading=None, alpha=None, norm=None, cmap=None, vmin=None, vmax=None,
               colorizer=None, data=None, **kwargs):
        """pcolor([X, Y,] C): scalar cells on a rectilinear grid, as a PolyQuadMesh.
        Give edges for flat shading or centres for nearest; auto infers which from C."""
        if len(args) not in (1, 3):
            raise TypeError('pcolor(C) or pcolor(X, Y, C)')
        if shading not in (None, 'auto', 'flat', 'nearest'):
            raise ValueError('pcolor(): shading must be flat, nearest or auto')
        *coords, values = args
        a = _matrix(values)
        rows, cols = a.shape
        if coords:
            x, y = (_field_array(v) for v in coords)
            if not x.size or not y.size:
                raise ValueError('pcolor(): empty coordinates')
            if x.ndim == 2 or y.ndim == 2:
                # Matplotlib also takes one row of x or one column of y.
                x, y = np.broadcast_arrays(x, y[:, None] if y.ndim == 1 else y)
            x, y = self._grid_axes(x, y, 'pcolor')
            centres = (len(y), len(x)) == a.shape
            if centres and shading != 'flat':
                x, y = _cell_edges(x), _cell_edges(y)
            elif shading == 'nearest' or (len(y), len(x)) != (rows + 1, cols + 1):
                raise ValueError('pcolor(): use cell edges for flat shading or centres for nearest')
        else:
            offset = -.5 if shading == 'nearest' else 0.
            x, y = np.arange(cols + 1) + offset, np.arange(rows + 1) + offset
        edge = _pop(kwargs, 'edgecolors', 'edgecolor', 'ec')
        width = _pop(kwargs, 'linewidths', 'linewidth', 'lw')
        if (edge is not None and str(edge).lower() != 'face' and not _transparent(to_rgba(edge))
                and (width is None or np.any(np.asarray(width) != 0))):
            raise ValueError('pcolor(): visible outlines are not supported')
        _drop_ignored(kwargs)
        opts = _field_options(dict(kwargs, alpha=alpha, colorizer=colorizer, vmin=vmin, vmax=vmax))
        label = opts.pop('label', None)
        if label is not None:
            opts['name'] = label
        opts.update(_norm_opts(a, opts.pop('vmin'), opts.pop('vmax'), norm))
        cmap = _rc_cmap(cmap)
        if cmap is not None:
            opts['cmap'] = cmap
        i, entry = self._add('heatmap', 'heatmap_rec', _image_grid(a, opts), x, y, **opts)
        handle = PolyQuadMesh(self, 'heatmap', i, entry, label)
        self.figure._mappable = handle
        return handle

    def matshow(self, Z, **kwargs):
        """Show a scalar matrix with row zero at the top and column ticks above."""
        return self._matrix_image(_matrix(Z), kwargs, spy=False)

    @_deferred
    def spy(self, Z, *, precision=0, marker=None, markersize=None, aspect='equal', origin='upper', **kwargs):
        """Show the sparsity pattern as an image or, for sparse input or a marker style, a Line2D."""
        if 'interpolation' in kwargs:
            raise TypeError('spy(): interpolation is fixed at nearest')
        if hasattr(Z, 'tocoo'):
            coo = Z.tocoo()
            rows, cols = coo.shape
            x, y = np.asarray(coo.col), np.asarray(coo.row)
            if precision != 'present':
                nz = _field_array(coo.data, magnitude=True) > float(precision)
                x, y = x[nz], y[nz]
        else:
            if precision == 'present':
                raise ValueError("spy(): precision='present' requires sparse input")
            mask = _matrix(Z, magnitude=True) > float(precision)
            if marker is None and markersize is None:
                kwargs.update(aspect=aspect, origin=origin)
                if 'cmap' not in kwargs:
                    kwargs['cmap'] = 'gray_r'
                if kwargs.get('norm') is None:
                    kwargs.setdefault('vmin', 0.)
                    kwargs.setdefault('vmax', 1.)
                return self._matrix_image(mask, kwargs, spy=True)
            rows, cols = mask.shape
            y, x = np.nonzero(mask)
        return self._spy_marks(x, y, rows, cols, marker, markersize, aspect, origin, **kwargs)

    @_zorder(2)
    def _spy_marks(self, x, y, rows, cols, marker, markersize, aspect, origin, **kw):
        top = origin == 'upper'
        aspect = self._matrix_aspect(aspect, origin, top, markers=True)
        if rows <= 0 or cols <= 0:
            raise ValueError('spy(): expected a non-empty matrix')
        color = to_rgba(_pop(kw, 'color', 'c')) or self._c0()
        face = to_rgba(_pop(kw, 'markerfacecolor', 'mfc'))
        label = kw.pop('label', None)
        style = _mark_style(_pop(kw, 'linewidth', 'lw'), 'none', kw.pop('alpha', None), self._z,
                            kw.pop('visible', True))
        _mark_keywords(kw)
        marker = 's' if marker is None else marker
        size = 10. if markersize is None else float(markersize)
        marks = _SpyLine(x, y, color, style, marker, size, face)
        _MarkBatch(self, [marks], label)
        self.set_xlim(-.5, cols - .5)
        self._set_implicit_limits('y', *((rows - .5, -.5) if top else (-.5, rows - .5)))
        self.set_aspect(aspect)
        self._matrix_axes(rows, cols, top)
        return marks

    def _matrix_aspect(self, aspect, origin, top, *, markers=False):
        if origin not in ('upper', 'lower'):
            raise ValueError("matrix origin must be 'upper' or 'lower'")
        if top and 'y' in self._twins:
            raise ValueError('matrix ticks cannot go above the plot: twiny() owns the top axis')
        if aspect is None:
            aspect = 'equal'
        elif aspect not in ('auto', 'equal'):
            aspect = float(aspect)
            if not math.isfinite(aspect) or aspect <= 0:
                raise ValueError('matrix aspect must be finite and positive')
        # Check the limits and aspect before imshow or the marker batch adds anything.
        # Markers set both limits; an image sets only y, when flipping the rows.
        if markers and self.get_xscale() == 'log':
            raise ValueError('set_xlim: a log axis needs limits above 0')
        if self.get_yscale() == 'log' and (markers or origin == 'upper' or self.yaxis_inverted()):
            raise ValueError('set_ylim: a log axis needs limits above 0')
        if self._host is not None:
            raise ValueError("set_aspect: a twin uses its host's aspect")
        if (aspect != 'auto' and self.get_adjustable() == 'datalim'
                and all(len(group.members) > 1 for group in self._axis_groups.values())):
            raise ValueError('set_aspect: datalim needs an unshared axis')
        return aspect

    @_deferred
    def _matrix_image(self, a, kw, *, spy):
        if kw.pop('interpolation', 'nearest') not in (None, 'nearest', 'none'):
            raise ValueError('matshow(): only nearest interpolation is supported')
        if kw.pop('extent', None) is not None:
            raise ValueError('matrix ticks require the default extent')
        origin = kw.setdefault('origin', 'upper')
        top = not spy or origin == 'upper'
        kw['aspect'] = self._matrix_aspect(kw.get('aspect'), origin, top)
        handle = self.imshow(a, **_field_options(kw))
        if origin == 'lower' and self.yaxis_inverted():
            self._set_implicit_limits('y', -.5, a.shape[0] - .5)
        self._matrix_axes(*a.shape, top)
        return handle

    def _matrix_axes(self, rows, cols, top):
        self._set_style(xaxis_y='high' if top else 'low', origin_y=None)
        self.set_xticks(_matrix_ticks(cols))
        self.set_yticks(_matrix_ticks(rows))

    @_replace_data
    @_zorder(1)
    @_takes_visible
    def pcolormesh(self, *args, cmap=None, vmin=None, vmax=None, shading=None, **kw):
        _drop_ignored(kw)
        if len(args) == 1:
            C = np.asarray(args[0], dtype=float)
            if C.ndim != 2:
                raise ValueError("pcolormesh(): C must be (rows, cols)")
            x = np.arange(C.shape[1] + 1, dtype=float)
            y = np.arange(C.shape[0] + 1, dtype=float)
        elif len(args) == 3:
            x, y, C = (np.asarray(a, dtype=float) for a in args)
            x, y = Axes._grid_axes(x, y, "pcolormesh")
            if C.ndim != 2 or len(x) not in (C.shape[1], C.shape[1] + 1) or len(y) not in (C.shape[0], C.shape[0] + 1):
                raise ValueError("pcolormesh(): C must be (rows, cols) with one x per column and y per row, "
                                 "or one more of each for edges")
        else:
            raise TypeError("pcolormesh(C) or pcolormesh(X, Y, C)")
        rows, cols = C.shape
        if len(x) == cols:  # centres, as shading='nearest'/'auto' reads them
            dx = np.diff(x)
            x = np.concatenate([[x[0] - dx[0] / 2], x[:-1] + dx / 2, [x[-1] + dx[-1] / 2]])
        if len(y) == rows:
            dy = np.diff(y)
            y = np.concatenate([[y[0] - dy[0] / 2], y[:-1] + dy / 2, [y[-1] + dy[-1] / 2]])
        if any(not np.allclose(np.diff(e), np.diff(e)[0]) for e in (x, y)):
            norm = kw.pop("norm", None)
            if kw.pop("alpha", None) is not None:
                warnings.warn("pcolormesh(): alpha is not supported by sextant heatmaps; ignored", stacklevel=2)
            for k in ("edgecolors", "linewidth", "linewidths", "antialiased", "snap", "rasterized"):
                kw.pop(k, None)
            colorbar, label = kw.pop("colorbar", False), kw.pop("label", None)
            opts = dict(kw, colorbar=bool(colorbar), **_norm_opts(C, vmin, vmax, norm))
            if label is not None:
                opts["name"] = str(label)
            cmap = _rc_cmap(cmap)
            if cmap is not None:
                opts["cmap"] = cmap
            i, entry = self._add("heatmap", "heatmap_rec", _image_grid(C, opts), x, y, **opts)
            handle = AxesImage(self, "heatmap", i, entry, label)
            self.figure._mappable = handle
            return handle
        return self.imshow(C, cmap=cmap, vmin=vmin, vmax=vmax, origin="lower",
                           extent=(x[0], x[-1], y[0], y[-1]), **kw)

    # --- text ----------------------------------------------------------------------

    @_takes_visible
    def text(self, x, y, s, fontdict=None, *, transform=None, **kw):
        """Text at (x, y) in data coordinates, or in the axes' fraction with
        transform=ax.transAxes. Returns a Text."""
        coords = self._coords(transform, "text") or "data"
        opts = _text_opts(kw, fontdict)
        i, entry = self._add("text", "text", str(s), float(x), float(y), coords=coords, **opts)
        return Text(self, i, entry, (0, 1, 2))

    @_takes_visible
    def annotate(self, text, xy, xytext=None, xycoords="data", textcoords=None, arrowprops=None,
                 annotation_clip=None, **kw):
        """matplotlib's annotate(). xycoords 'data' (or 'axes fraction' without an
        arrow); textcoords 'data', 'axes fraction', 'offset points' or 'offset pixels'.
        The arrow is drawn when arrowprops is given. Returns a Text."""
        del annotation_clip
        if xycoords not in _TEXT_COORDS:
            raise ValueError(f"annotate(): xycoords {xycoords!r} is not one sextant has; use 'data' or 'axes fraction'")
        if arrowprops is not None and xycoords != "data":
            raise ValueError("annotate(): sextant's arrow points at a data point; use xycoords='data'")
        textcoords = textcoords or xycoords
        opts = _text_opts(kw)
        px, py = (float(v) for v in xy)
        if xytext is None:
            tx, ty, coords = px, py, _TEXT_COORDS[xycoords]
        elif textcoords in ("offset points", "offset pixels"):
            scale = PT if textcoords == "offset points" else 1.0
            tx, ty, coords = px, py, _TEXT_COORDS[xycoords]
            opts["dx"] = opts.get("dx", 0.0) + float(xytext[0]) * scale
            opts["dy"] = opts.get("dy", 0.0) + float(xytext[1]) * scale
        elif textcoords in _TEXT_COORDS:
            tx, ty, coords = float(xytext[0]), float(xytext[1]), _TEXT_COORDS[textcoords]
        else:
            raise ValueError(f"annotate(): textcoords {textcoords!r} is not one sextant has; use 'data', "
                             "'axes fraction', 'offset points' or 'offset pixels'")
        if arrowprops is None:
            i, entry = self._add("text", "text", str(text), tx, ty, coords=coords, **opts)
            return Text(self, i, entry, (0, 1, 2))
        i, entry = self._add("text", "annotate", px, py, str(text), tx, ty, coords=coords,
                             arrow=_arrow_opts(arrowprops), **opts)
        return Text(self, i, entry, (2, 3, 4))

    # --- scales and tick labels ------------------------------------------------------

    def _scale(self, axis, value, kw):
        for k in ("subs", "nonpositive", "nonposx", "nonposy"):  # log clips v <= 0 by itself
            kw.pop(k, None)
        opts = {k: float(kw.pop(k)) for k in ("base", "linthresh", "linscale") if k in kw}
        if kw:
            raise TypeError(f"set_{axis}scale(): unsupported keyword(s) {sorted(kw)}")
        if not isinstance(value, str) or value not in ("linear", "log", "symlog"):
            raise ValueError(f"set_{axis}scale(): sextant draws 'linear', 'log' and 'symlog' axes, not {value!r}")
        self._call(f"set_{axis}scale", value, **opts)

    def set_xscale(self, value, **kw):
        self._scale("x", value, kw)

    def set_yscale(self, value, **kw):
        self._scale("y", value, kw)

    def get_xscale(self):
        return self.core.xscale().value

    def get_yscale(self):
        return self.core.yscale().value

    @_deferred
    def _log_plot(self, axes, args, kw):
        scale = {k: kw.pop(k) for k in ("base", "subs", "nonpositive") if k in kw}
        if "base" in scale:
            scale["base"] = float(scale["base"])
            if not math.isfinite(scale["base"]) or scale["base"] <= 1:
                raise ValueError("log scale base must be finite and > 1")
        lines = self.line(*args, **kw)
        for axis in axes:
            self._scale(axis, "log", dict(scale))
        return lines

    def semilogx(self, *args, **kw):
        """plot() on a log x axis: base=, subs= and nonpositive= go to the scale."""
        return self._log_plot("x", args, kw)

    def semilogy(self, *args, **kw):
        return self._log_plot("y", args, kw)

    def loglog(self, *args, **kw):
        return self._log_plot("xy", args, kw)

    @property
    def xaxis(self):
        return _Axis(self, "x")

    @property
    def yaxis(self):
        return _Axis(self, "y")

    @property
    def spines(self):
        return _Spines(self)

    def minorticks_on(self):
        self._set_style(minor_xticks=True, minor_yticks=True)

    def minorticks_off(self):
        self._set_style(minor_xticks=False, minor_yticks=False)

    def tick_params(self, axis="both", which="major", reset=False, **kw):
        """Per axis: labelbottom/labeltop (x) and labelleft/labelright (y) show or hide
        the tick labels (sextant draws each axis' labels on one side); colors (marks and
        labels), color (marks), labelcolor, labelsize, labelrotation (rotation),
        length and width style them.
        which='minor' sets the minor marks' length (their color and width are the
        axis'); 'both' sets both lengths. reset=True restores defaults before applying
        the supplied options. Either tick group resets the shared mark color and width;
        only major resets label styles. Tick positions and minor tick visibility stay
        unchanged. Directions, padding and per-side marks are not in sextant."""
        if axis not in ("x", "y", "both"):
            raise ValueError(f"tick_params(): axis must be 'x', 'y' or 'both', not {axis!r}")
        if which not in ("major", "minor", "both"):
            raise ValueError(f"tick_params(): which must be 'major', 'minor' or 'both', not {which!r}")
        axes = ("x", "y") if axis == "both" else (axis,)
        fields = {}
        if reset:
            for a in axes:
                fields[f"{a}tick_color"] = fields[f"{a}tick_linewidth"] = _RESET_STYLE
                if which != "minor":
                    fields[f"show_{a}tick_labels"] = _RESET_STYLE
                    fields[f"{a}label_color"] = fields[f"{a}label_fontsize"] = _RESET_STYLE
                    fields[f"{a}tick_length"] = fields[f"{a}tick_rotation"] = _RESET_STYLE
                if which != "major":
                    fields[f"minor_{a}tick_length"] = _RESET_STYLE
        for keys, field, own in ((("labelbottom", "labeltop"), "show_xtick_labels", "x"),
                                 (("labelleft", "labelright"), "show_ytick_labels", "y")):
            for k in keys:
                if k in kw:
                    value = kw.pop(k)
                    if own in axes:
                        fields[field] = bool(value)
        colors = kw.pop("colors", None)
        mark = _pop(kw, "color", default=colors)
        label = _pop(kw, "labelcolor", default=colors)
        size = kw.pop("labelsize", None)
        length = kw.pop("length", None)
        width = kw.pop("width", None)
        rotated = "labelrotation" in kw or "rotation" in kw
        rotation = _pop(kw, "labelrotation", "rotation")
        if kw:
            raise TypeError(f"tick_params(): unsupported keyword(s) {sorted(kw)}; sextant takes "
                            "labelbottom, labeltop, labelleft, labelright, colors, color, labelcolor, "
                            "labelsize, labelrotation, rotation, length, width")
        if rotated:
            angle = _tick_rotation(rotation)
            if which != "minor":  # minor ticks have no labels
                fields.update({f"{a}tick_rotation": angle for a in axes})
        # Both owners of a twin must receive the same converted colors.
        mark = to_rgba(mark)
        label = to_rgba(label)
        for a in axes:
            if mark is not None:
                fields[f"{a}tick_color"] = mark
            if label is not None:
                fields[f"{a}label_color"] = label
            if size is not None:
                fields[f"{a}label_fontsize"] = _fontsize(size)
            if width is not None:
                fields[f"{a}tick_linewidth"] = float(width) * PT
            if length is not None:
                if which in ("major", "both"):
                    fields[f"{a}tick_length"] = float(length) * PT
                if which in ("minor", "both"):
                    fields[f"minor_{a}tick_length"] = float(length) * PT
        if fields:
            self._set_style(**fields)

    def label_outer(self, remove_inner_ticks=False):
        """Hide the x tick labels unless this axes is in the grid's bottom row, and the
        y tick labels unless it is in the first column."""
        del remove_inner_ticks
        if self._span is None:
            return
        (rows, cols), first, last = self._span
        fields = {}
        if (last - 1) // cols != rows - 1:
            fields["show_xtick_labels"] = False
        if (first - 1) % cols != 0:
            fields["show_ytick_labels"] = False
        if fields:
            self._set_style(**fields)

    # --- shared axes and twins ---------------------------------------------------------

    def sharex(self, other):
        """Share the x axis with `other` (matplotlib 3.3+): one set of limits and one
        scale, panned and zoomed together; inner tick labels hide by themselves."""
        self.core.sharex(other.core)  # not in the record: cla() keeps membership
        self._axis_groups["x"].join(other._axis_groups["x"], "x")
        self.figure._changed()

    def sharey(self, other):
        self.core.sharey(other.core)
        self._axis_groups["y"].join(other._axis_groups["y"], "y")
        self.figure._changed()

    def _secondary_axis(self, axis, location, functions, domain, count):
        x = axis == "x"
        edge = "top" if x else "right"
        if location != edge:
            raise ValueError(f"secondary_{axis}axis(): only {edge!r} is supported")
        if self._host is not None or self not in self.figure.axes or not self.core._attached():
            raise ValueError("secondary axes require an attached host")
        if ("y" if x else "x") in self._twins:
            raise ValueError(f"a twin already occupies the {edge} edge")
        forward, inverse = functions
        limits, scale, base, linthresh, linscale = self.core._sampling_view(x, domain is None)
        conversion = _sextant.AxisTransform.sample(
            forward, inverse, limits if domain is None else domain, count=count, scale=scale,
            base=base, linthresh=linthresh, linscale=linscale)
        if self not in self.figure.axes or not self.core._attached():  # callbacks can edit the figure
            raise ValueError("secondary axes require an attached host")
        core = getattr(self.core, f"secondary_{axis}axis")(conversion)
        handle = self._secondary.get(axis)
        if handle is None or not handle.core.attached():
            self._secondary[axis] = handle = (_SecondaryX if x else _SecondaryY)(self, core)
        self.figure._changed()
        return handle

    def secondary_xaxis(self, location="top", *, functions, domain=None, count=1025):
        """Sample (forward, inverse) once on a vector over domain (default visible x range).

        Return a top edge with set_xlabel, set_xticks, set_xscale and visibility.
        The conversion stays fixed through pan, zoom and replay; call again to replace it.
        """
        return self._secondary_axis("x", location, functions, domain, count)

    def secondary_yaxis(self, location="right", *, functions, domain=None, count=1025):
        """Like secondary_xaxis, on the right over the visible y range, with y setters."""
        return self._secondary_axis("y", location, functions, domain, count)

    def _twin(self, which):
        if self not in self.figure.axes:
            raise ValueError("cannot twin a detached axes")
        core = getattr(self.core, f"twin{which}")()
        ax = axes_for(core)
        if ax is None:
            ax = Axes(self.figure, core)
            ax._host, ax._shared, ax._span = self, which, self._span
            ax._axis_groups[which].join(self._axis_groups[which], which)
            ax._zorders = self._zorders
            self._twins[which] = ax
            self.figure.axes.append(ax)
        return ax

    def twinx(self):
        """A second axes over this one's frame, sharing the x axis, its y axis on the
        right. sextant gives one twinx per axes: a second call returns the same one.
        The cell has one title and one legend, which lists both axes' series."""
        return self._twin("x")

    def twiny(self):
        return self._twin("y")

    # --- aspect ---------------------------------------------------------------------------

    def _sync_aspect(self, skip):
        # A panel edit can supersede datalim before sharing makes it illegal.
        for i, entry in enumerate(self._log):
            if entry[0] != "set_aspect":
                continue
            live = [self.core.aspect(), self.core.adjustable().value]
            if live == entry[1]:
                return
            if live == [1.0, "box"] and self.core.pie_count():
                # A pie masks the preceding aspect. Keep it for removal even
                # when sharing temporarily makes that aspect illegal.
                if any(e[0] == "pie" for e in self._log[i + 1:]):
                    skip.add("set_aspect")
                    return
                if not (entry[1][0] and entry[1][1] == "datalim"
                        and all(len(group.members) > 1 for group in self._axis_groups.values())):
                    return
            entry[1] = live
            self._log.append(self._log.pop(i))
            return

    def set_aspect(self, aspect, adjustable=None, anchor=None, share=False):
        """'auto', 'equal' or a number (y unit over x unit on screen). adjustable is
        'box' (shrink the frame; the default) or 'datalim' (widen the limits)."""
        del share
        if anchor not in (None, "C"):
            raise ValueError("set_aspect(): sextant centres the frame; anchor must be 'C'")
        if isinstance(aspect, str):
            if aspect not in ("auto", "equal"):
                raise ValueError(f"set_aspect(): 'auto', 'equal' or a number, not {aspect!r}")
            ratio = 0.0 if aspect == "auto" else 1.0
        else:
            ratio = float(aspect)
        if adjustable is None:
            adjustable = self.core.adjustable().value
        if adjustable not in ("box", "datalim"):
            raise ValueError(f"set_aspect(): adjustable must be 'box' or 'datalim', not {adjustable!r}")
        self._call("set_aspect", ratio, adjustable)

    def get_aspect(self):
        ratio = self.core.aspect()
        return "auto" if ratio == 0 else ratio

    def set_adjustable(self, adjustable, share=False):
        del share
        self.set_aspect(self.core.aspect() or "auto", adjustable)

    def get_adjustable(self):
        return self.core.adjustable().value

    def axis(self, arg=None, /, *, emit=True, **kw):
        """axis('equal' | 'scaled' | 'square' | 'image' | 'auto' | 'on' | 'off'),
        axis([xmin, xmax, ymin, ymax]) or axis(xmin=..., ...). Returns the limits."""
        del emit
        if isinstance(arg, bool):
            arg = "on" if arg else "off"
        if isinstance(arg, str):
            if arg == "equal":
                self.set_aspect("equal", "datalim")
            elif arg in ("scaled", "image"):
                self.set_aspect("equal", "box")
            elif arg == "square":
                self.set_aspect("equal", "box")
                (x0, x1), (y0, y1) = self.core.xlim(), self.core.ylim()
                edge = max(abs(x1 - x0), abs(y1 - y0))
                self._call("set_xlim", x0, x0 + math.copysign(edge, x1 - x0))
                self._call("set_ylim", y0, y0 + math.copysign(edge, y1 - y0))
            elif arg == "auto":
                self.set_aspect("auto")
            elif arg in ("on", "off"):
                self._call("set_axis_visible", arg == "on")  # on a twin, its own axis only
            else:
                raise ValueError(f"axis(): {arg!r} is not one sextant has ('equal', 'scaled', 'square', "
                                 "'image', 'auto', 'on', 'off')")
        elif arg is not None:
            xmin, xmax, ymin, ymax = arg
            kw = dict(xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax, **kw)
        lims = {k: kw.pop(k) for k in ("xmin", "xmax", "ymin", "ymax") if k in kw}
        if kw:
            raise TypeError(f"axis(): unsupported keyword(s) {sorted(kw)}")
        if "xmin" in lims or "xmax" in lims:
            self.set_xlim(lims.get("xmin"), lims.get("xmax"))
        if "ymin" in lims or "ymax" in lims:
            self.set_ylim(lims.get("ymin"), lims.get("ymax"))
        return (*self.core.xlim(), *self.core.ylim())

    def set_axis_off(self):
        """Hide the axis -- spines, ticks, tick labels, axis titles, grid and background;
        the data, title and legend stay."""
        self._call("set_axis_visible", False)

    def set_axis_on(self):
        self._call("set_axis_visible", True)

    @property
    def axison(self):
        return self.core.axis_visible()


def _printf_format(fmt):
    """A tick-label format sextant takes (printf, one double) from matplotlib's: a
    FormatStrFormatter's '%.1f', or a StrMethodFormatter's '{x:.1f}' (also as a str)."""
    if "{" not in fmt:
        return fmt  # already printf
    out, conversions = [], 0
    for literal, field, spec, _ in string.Formatter().parse(fmt):
        out.append(literal.replace("%", "%%"))
        if field is None:
            continue
        if field != "x":
            raise ValueError(f"tick format {fmt!r}: sextant formats the value {{x}} only, not {{{field}}}")
        m = re.fullmatch(r"([+\- ]?)(#?)(0?)(\d*)(\.\d+)?([eEfFgGd]?)", spec or "")
        if not m:
            raise ValueError(f"tick format {fmt!r}: {spec!r} has no printf equivalent")
        sign, alt, zero, width, prec, kind = m.groups()
        if kind == "d":
            kind, prec = "f", ".0"
        out.append("%" + sign + alt + zero + width + (prec or "") + (kind or "g"))
        conversions += 1
    if conversions != 1:
        raise ValueError(f"tick format {fmt!r}: exactly one {{x}} field")
    return "".join(out)


_SPINE_DEFAULT = (0.3, 0.3, 0.3, 1.0)  # AxesStyle::spine_color
_EDGES = ("left", "right", "bottom", "top")


class _Spine:
    """ax.spines[edge]: the edge's own AxesStyle.spines entry. On a twin its own edge
    (right on a twinx, top on a twiny) is the twin's, drawn only while the host's is on
    too; its other edges are the host's. The line width is the cell's one width."""

    def __init__(self, axes, edge):
        self.axes = axes
        self.edge = edge

    def _cell(self):
        return self.axes._host or self.axes

    def _owner(self):
        """The adapter whose spines hold this edge."""
        a = self.axes
        if a._host is None:
            return a
        return a if self.edge == ("right" if a._shared == "x" else "top") else a._host

    def _get(self, key, default):
        return self._owner()._style.get("spines", {}).get(self.edge, {}).get(key, default)

    def _set(self, **fields):
        owner = self._owner()
        spines = {e: dict(f) for e, f in owner._style.get("spines", {}).items()}
        spines.setdefault(self.edge, {}).update(fields)
        owner._set_style(spines=spines)

    def set_visible(self, b):
        self._set(on=bool(b))

    def get_visible(self):
        return self._get("on", True)

    def set_linewidth(self, w):
        self._cell()._set_style(spine_linewidth=float(w) * PT)

    def get_linewidth(self):
        return self._cell()._style.get("spine_linewidth", 1.0) / PT

    def set_color(self, color):
        self._set(color=to_rgba(color))

    set_edgecolor = set_color

    def get_edgecolor(self):
        return self._get("color", None) or self._cell()._style.get("spine_color", _SPINE_DEFAULT)

    get_color = get_edgecolor

    def set_alpha(self, alpha):
        r, g, b, _ = self.get_edgecolor()
        self.set_color((r, g, b, float(alpha)))


class _SpineGroup:
    """ax.spines[:] / ax.spines[[...]]: a call goes to every spine in it."""

    def __init__(self, spines):
        self._spines = spines

    def __getattr__(self, name):
        if not name.startswith(("set_", "get_")):
            raise AttributeError(name)
        if name.startswith("get_"):
            return getattr(self._spines[0], name)

        def call(*args, **kw):
            for s in self._spines:
                getattr(s, name)(*args, **kw)
        return call

    def __iter__(self):
        return iter(self._spines)

    def __len__(self):
        return len(self._spines)


class _Spines:
    """ax.spines: a mapping 'left' | 'right' | 'bottom' | 'top' -> _Spine."""

    def __init__(self, axes):
        self._axes = axes

    def __getitem__(self, key):
        if isinstance(key, slice):
            if key != slice(None):
                raise ValueError("spines: only the full slice [:] is a selection")
            return _SpineGroup([self[e] for e in _EDGES])
        if isinstance(key, (list, tuple)):
            return _SpineGroup([self[e] for e in key])
        if key not in _EDGES:
            raise KeyError(f"{key!r}: a spine is one of {_EDGES}")
        return _Spine(self._axes, key)

    def __getattr__(self, name):
        if name in _EDGES:
            return self[name]
        raise AttributeError(name)

    def __iter__(self):
        return iter(_EDGES)

    def __len__(self):
        return 4

    def __contains__(self, key):
        return key in _EDGES

    def keys(self):
        return list(_EDGES)

    def values(self):
        return [self[e] for e in _EDGES]

    def items(self):
        return [(e, self[e]) for e in _EDGES]


class _AxisLabel:
    """ax.xaxis.label: the axis title's colour and size (its text is set_xlabel's)."""

    def __init__(self, axis):
        self._axis = axis

    def _field(self, what):
        return f"{self._axis._axis}title_{what}"

    def set_color(self, color):
        self._axis.axes._set_style(**{self._field("color"): to_rgba(color)})

    def get_color(self):
        ax = self._axis.axes
        return ax._owner(self._axis._axis)._style.get(self._field("color"), (0.15, 0.15, 0.15, 1.0))

    def set_fontsize(self, size):
        self._axis.axes._set_style(**{self._field("fontsize"): _fontsize(size)})

    set_size = set_fontsize

    def get_fontsize(self):
        ax = self._axis.axes
        return ax._owner(self._axis._axis)._style.get(self._field("fontsize"), 16.5) / PT

    get_size = get_fontsize

    def get_text(self):
        return getattr(self._axis.axes.core, self._field("")[:-1])()


class _Axis:
    """ax.xaxis / ax.yaxis: the tick-label formatter, the scale, the title's colour
    and size (`.label`) and the tick parameters."""

    def __init__(self, axes, axis):
        self.axes = axes
        self._axis = axis

    @property
    def label(self):
        if self._axis not in ("x", "y"):
            raise AttributeError("label: sextant has the x and y axis titles only")
        return _AxisLabel(self)

    def set_tick_params(self, which="major", reset=False, **kw):
        self.axes.tick_params(axis=self._axis, which=which, reset=reset, **kw)

    def set_major_formatter(self, formatter):
        """A format string ('{x:.1f}', '%.1f'), a FormatStrFormatter or a
        StrMethodFormatter; the default ScalarFormatter/LogFormatter restore sextant's.
        A FuncFormatter has no equivalent: sextant formats labels in C++."""
        name = type(formatter).__name__
        if isinstance(formatter, str):
            fmt = _printf_format(formatter)
        elif name in ("FormatStrFormatter", "StrMethodFormatter"):
            fmt = _printf_format(formatter.fmt)
        elif name in ("ScalarFormatter", "LogFormatter", "LogFormatterSciNotation", "LogFormatterMathtext"):
            fmt = ""
        else:
            raise TypeError(f"set_major_formatter(): sextant takes a format string, FormatStrFormatter or "
                            f"StrMethodFormatter, not {name}")
        self.axes._owner(self._axis)._call(f"set_{self._axis}tick_format", fmt)

    def get_scale(self):
        return getattr(self.axes, f"get_{self._axis}scale")()

    def _check_visible(self):
        if self._axis not in ("x", "y", "z"):
            raise ValueError(f"set_visible(): sextant hides the x, y and (3D) z axes, not the {self._axis} axis")

    def set_visible(self, b):
        """Hide or show this axis: its line, ticks, tick labels, title and grid lines."""
        self._check_visible()
        self.axes._owner(self._axis)._call(f"set_{self._axis}axis_visible", bool(b))

    def get_visible(self):
        self._check_visible()
        return getattr(self.axes._owner(self._axis).core, f"{self._axis}axis_visible")()


def _values(c, n):
    """scatter's c: per-point values to colormap, or None for a colour."""
    if c is None or isinstance(c, str):
        return None
    a = np.asarray(c)
    if a.dtype.kind in "fiu" and a.ndim == 1 and a.size == n and not (isinstance(c, tuple) and n not in (3, 4)):
        return a.astype(float)
    return None


def _area_style(method, kw, edge, step):
    """fill_between()'s and stackplot()'s shared keywords as FillOptions fields, plus
    "_linewidth" (the outline's px) for the handle, which the caller pops. matplotlib
    draws no outline unless edgecolor (or color=) is given; alpha fades it, in both.
    edge 'face' is each fill's own colour."""
    _drop_ignored(kw)
    alpha = kw.pop("alpha", None)
    lw = _pop(kw, "linewidth", "linewidths", "lw")
    ls = _pop(kw, "linestyle", "linestyles", "ls")
    opts = dict(kw)
    linewidth = (1.0 if lw is None else float(np.ravel(lw)[0])) * PT
    if alpha is not None:
        opts["alpha"] = float(alpha)
    if edge is not None and not (isinstance(edge, str) and edge.lower() == "none") and linewidth > 0:
        if not (isinstance(edge, str) and edge == "face"):
            opts["edgecolor"] = to_rgba(edge)
        opts["linewidth"] = linewidth
    if ls is not None:
        opts["linestyle"] = _linestyle(ls)
    if step is not None:
        if step not in ("pre", "post", "mid"):
            raise ValueError(f"{method}(): step must be 'pre', 'post' or 'mid', not {step!r}")
        opts["drawstyle"] = "steps-" + step
    opts["_linewidth"] = linewidth
    return opts


def _exclude(where, n, method):
    """matplotlib's `where` as sextant's exclude mask (its inverse); None for none."""
    if where is None:
        return None
    w = np.asarray(where, dtype=bool).ravel()
    if w.size != n:
        raise ValueError(f"{method}(): where has {w.size} values, x has {n}")
    return ~w if not w.all() else None


def _quiver_args(args):
    """quiver([X, Y], U, V, [C]) as flat x, y, u, v and c (None without C), as
    matplotlib reads them: no X, Y is U's index grid; 1-D X, Y spanning a 2-D U's
    columns and rows are a meshgrid."""
    if len(args) not in (2, 3, 4, 5):
        raise TypeError(f"quiver(): quiver([X, Y], U, V, [C]) takes 2 to 5 arrays, got {len(args)}")
    xy, rest = (args[:2], args[2:]) if len(args) >= 4 else (None, args)
    U = np.asarray(rest[0], dtype=float)
    V = np.asarray(rest[1], dtype=float)
    nr, nc = (1, U.size) if U.ndim < 2 else U.shape[:2]
    if xy is None:
        X, Y = np.meshgrid(np.arange(nc, dtype=float), np.arange(nr, dtype=float))
    else:
        X, Y = (np.asarray(a, dtype=float).ravel() for a in xy)
        if len(X) == nc and len(Y) == nr:
            X, Y = np.meshgrid(X, Y)
    x, y = X.ravel(), Y.ravel()
    u = np.broadcast_to(U.ravel(), x.shape).astype(float) if U.size == 1 else U.ravel()
    v = np.broadcast_to(V.ravel(), x.shape).astype(float) if V.size == 1 else V.ravel()
    c = None if len(rest) < 3 or rest[2] is None else _vec(rest[2])
    return x, y, u, v, c


def _quiver_amp(x, y, u, v, scale, units):
    """sextant's amp (data units of arrow per unit of vector) for matplotlib's scale in
    `units`. Unset scale: sextant's own rule, matplotlib's mean arrow length with the
    anchors' extent standing for the view's, computed here so that a replay after
    set_UVC() keeps it."""
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(u) & np.isfinite(v)
    xe = float(np.ptp(x[ok])) if ok.any() else 0.0
    ye = float(np.ptp(y[ok])) if ok.any() else 0.0
    wide = xe if xe > 0 else ye if ye > 0 else 1.0
    high = ye if ye > 0 else xe if xe > 0 else 1.0
    if scale is None:
        lengths = np.hypot(u[ok], v[ok])
        lengths = lengths[(lengths > 0) & np.isfinite(lengths)]
        if not lengths.size:
            return 1.0
        return wide / (1.8 * max(10.0, math.sqrt(int(ok.sum()))) * float(lengths.mean()))
    per = {"xy": 1.0, "x": 1.0, "y": 1.0, "width": wide, "height": high}.get(units)
    if per is None:
        raise ValueError(f"quiver(): sextant draws arrows in data units; a scale in units {units!r} needs "
                         "scale_units 'xy', 'x', 'y', 'width' or 'height'")
    scale = float(scale)
    if not (math.isfinite(scale) and scale > 0):
        raise ValueError(f"quiver(): scale must be finite and > 0, not {scale!r}")
    return per / scale


def _plot_data(args, data, kw):
    if data is None or not args:
        return args
    if len(args) > 3:
        raise ValueError("plot() and fill(): with data=, use one group per call")
    values = [_data_value(data, a) for a in args]
    y = min(len(args) - 1, 1)
    if len(args) == 2 and isinstance(args[1], str):
        try:
            parse_fmt(args[1])
        except ValueError:
            pass
        else:
            if values[1] is args[1]:
                y = 0
            else:
                warnings.warn(f"{args[1]!r} is both a data key and a format string; using data. "
                              "Pass an explicit third argument to disambiguate.", RuntimeWarning, stacklevel=4)
    if y == 1 and isinstance(values[1], str):
        raise ValueError(f"plot() and fill(): expected y data, got {values[1]!r}")
    if len(args) == 3 and not isinstance(values[2], str):
        raise ValueError("plot() and fill(): the third argument must be a format string")
    if kw.get("label") is None:
        name = _data_label(args[y], values[y])
        if name is not None:
            kw["label"] = name
    return values


def _plot_groups(args):
    """plot([x], y, [fmt], [x2], y2, [fmt2], ...) -> [(x, y, fmt)]."""
    args = list(args)
    out = []
    while args:
        first = args.pop(0)
        if isinstance(first, str):
            raise ValueError(f"plot(): format string {first!r} without data")
        if args and not isinstance(args[0], str):
            x, y = first, args.pop(0)
        else:
            x, y = None, first
        fmt = args.pop(0) if args and isinstance(args[0], str) else ""
        out.append((x, y, fmt))
    return out


class Axes3D(_AxesBase):
    """A 3D axes, matplotlib's mplot3d style, over a core sextant.Axes3D (``.core``)."""

    _SERIES = {"line3d", "scatter3d", "surface", "surface_tri", "bar3d", "quiver3d"}
    _GRID_ON = True

    @property
    def computed_zorder(self):
        """True (default): depth decides, ignoring artists' zorders. False: higher
        zorders draw over lower ones, with depth still deciding within a group.
        Texts use the same order in a separate overlay above the scene."""
        return self._zorders.computed

    @computed_zorder.setter
    def computed_zorder(self, value):
        self._zorders.computed = bool(value)
        self._zorders.reapply()
        self.figure._changed()

    @_zorder(2)
    @_takes_visible
    def line(self, xs, ys, zs=0, *args, zdir="z", **kw):
        """line(xs, ys, zs=0, [fmt], **kwargs): mplot3d's plot(), named after sextant's
        line3d(); plot is an alias. Returns a list of one Path3D."""
        _drop_ignored(kw)
        if zdir != "z":
            raise ValueError("Axes3D.plot(): only zdir='z'")
        norm = kw.pop("norm", None)
        if norm is not None:  # matplotlib's Line3D has no norm; sextant's colors= per point takes one
            if kw.get("colors") is None:
                raise TypeError("Axes3D.plot(): a line has one colour; norm= needs sextant's colors= per point "
                                "(or use scatter, plot_surface, plot_trisurf)")
            kw.update(_norm_opts(kw["colors"], kw.pop("vmin", None), kw.pop("vmax", None), norm))
        fmt = args[0] if args and isinstance(args[0], str) else _pop(kw, "fmt", default="")
        ls, mk, fc = parse_fmt(fmt)
        xs = _vec(xs)
        ys = _vec(ys)
        zs = np.broadcast_to(np.asarray(zs, dtype=float), xs.shape).astype(float)
        color = to_rgba(_pop(kw, "color", "c", default=fc)) or self._next_color()
        label = kw.pop("label", None)
        lw = _pop(kw, "linewidth", "lw")
        opts = dict(kw, color=color, linewidth=(lw if lw is not None else 1.5) * PT)
        if opts.get("colors") is not None:  # set_data_3d() sends them again
            opts["colors"] = np.array(opts["colors"], dtype=float)
        if "err" in opts:
            opts["err"] = _own_err3d(opts["err"])
        kw.pop("linestyle", None), opts.pop("linestyle", None), opts.pop("ls", None)
        if label is not None:
            opts["name"] = str(label)
        if mk is not None and ls is None:
            opts.pop("linewidth")
            opts.update(marker=_marker(mk), size=6.0 * PT)
            i, entry = self._add("scatter3d", "scatter3d", xs, ys, zs, **opts)
            return [Path3D(self, "scatter3d", i, entry, label)]
        i, entry = self._add("line3d", "line3d", xs, ys, zs, **opts)
        return [Path3D(self, "line3d", i, entry, label)]

    plot = line

    @_replace_data(names=("xs", "ys", "zs", "s", "edgecolors", "c", "facecolor", "facecolors", "color"))
    @_zorder(1)
    @_takes_visible
    def scatter(self, xs, ys, zs=0, zdir="z", s=None, c=None, depthshade=True, marker=None, cmap=None,
                vmin=None, vmax=None, alpha=None, label=None, colorbar=False, norm=None, **kw):
        _drop_ignored(kw)
        for k in ("linewidths", "edgecolors"):
            kw.pop(k, None)
        if c is None and kw.get("colors") is not None:  # sextant's name for c's values
            c = kw.pop("colors")
        xs, ys = _vec(xs).copy(), _vec(ys).copy()
        zs = np.broadcast_to(np.asarray(zs, dtype=float), xs.shape).astype(float)
        if kw.get("sizes") is not None:  # core keyword, not the array computed from s
            kw["sizes"] = np.array(kw["sizes"], dtype=float)
        opts = dict(kw, **Axes._marker_size(s, len(xs)), depthshade=0.4 if depthshade else 0.0)
        if "edgecolor" in opts:
            opts["edgecolor"] = to_rgba(opts["edgecolor"])
        if "errorbar" in opts:
            opts["errorbar"] = deepcopy(opts["errorbar"])
        if "err" in opts:
            opts["err"] = _own_err3d(opts["err"])
        if "edge_linewidth" in opts:
            opts["edge_linewidth"] = float(opts["edge_linewidth"])
        if opts.get("hint_labels") is not None:
            opts["hint_labels"] = list(opts["hint_labels"])
        if alpha is not None:
            opts["alpha"] = float(alpha)
        if marker is not None:
            opts["marker"] = _marker(marker)
        if label is not None:
            opts["name"] = str(label)
        color = _pop(opts, "color")
        values = _values(c, len(xs))
        if values is not None:
            opts.update(_norm_opts(values, vmin, vmax, norm), colorbar=bool(colorbar))
            cmap = _rc_cmap(cmap)
            if cmap is not None:
                opts["cmap"] = cmap
            i, entry = self._add("scatter3d", "scatter3d", xs, ys, zs, colors=values, **opts)
        else:
            c = c if c is not None else color
            opts["color"] = to_rgba(c) if c is not None else self._next_color(patches=True)
            i, entry = self._add("scatter3d", "scatter3d", xs, ys, zs, **opts)
        if values is None:
            return Path3D(self, "scatter3d", i, entry, label)
        handle = _MappedScatter3D(self, "scatter3d", i, entry, label)
        self.figure._mappable = handle
        return handle

    def _surface_opts(self, values, cmap, color, alpha, edgecolor, linewidth, label, vmin, vmax, kw):
        """values: what the colormap maps (the heights), for norm=."""
        _drop_ignored(kw)
        kw.pop("shade", None), kw.pop("facecolors", None)
        norm = kw.pop("norm", None)  # as matplotlib, unused without a cmap
        opts = dict(kw)
        if alpha is not None:
            opts["alpha"] = alpha
        if edgecolor is not None and to_rgba(edgecolor) != (0.0, 0.0, 0.0, 0.0):
            opts.update(edges=True, edgecolor=to_rgba(edgecolor))
        if linewidth is not None:
            opts["edge_linewidth"] = float(linewidth) * PT
        if label is not None:
            opts["name"] = str(label)
        if cmap is None:
            opts["color"] = to_rgba(color) if color is not None else self._next_color(patches=True)
        else:
            opts["cmap"] = cmap
            if norm is not None:
                opts.update(_norm_opts(values, vmin, vmax, norm))
            elif vmin is not None and vmax is not None:  # else the surface's own range
                opts.update(vmin=vmin, vmax=vmax)
        return opts

    @_zorder(1)
    @_takes_visible
    def plot_surface(self, X, Y, Z, cmap=None, color=None, alpha=None, edgecolor=None, linewidth=None,
                     label=None, vmin=None, vmax=None, **kw):
        X, Y, Z = (np.asarray(a, dtype=float) for a in (X, Y, Z))
        opts = self._surface_opts(Z, cmap, color, alpha, edgecolor, linewidth, label, vmin, vmax, kw)
        grid = _rectilinear(X, Y, Z)
        if grid is not None:
            u, v, heights = grid
            if cmap is not None:
                opts["colormap"] = True
            i, entry = self._add("surface", "surface", "xy", u, v, heights, **opts)
            handle = Surface3D(self, "surface", i, entry, label)
        else:
            # A parametric surface (a sphere, a torus): its quad mesh as triangles.
            r, c = Z.shape
            idx = np.arange(r * c).reshape(r, c)
            a, b, d, e = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
            tri = np.concatenate([np.stack([a, b, e], -1).reshape(-1, 3), np.stack([a, e, d], -1).reshape(-1, 3)])
            colors = Z.ravel() if cmap is not None else None
            i, entry = self._add("surface_tri", "surface_tri", X.ravel(), Y.ravel(), Z.ravel(), tri,
                                 colors=colors, **opts)
            handle = Surface3D(self, "surface_tri", i, entry, label)
        if cmap is not None:
            self.figure._mappable = handle
        return handle

    @_zorder(2)
    @_takes_visible
    def plot_wireframe(self, X, Y, Z, color=None, linewidth=None, label=None, **kw):
        color = to_rgba(_pop(kw, "colors", default=color)) or self._next_color()
        # The faces invisible (their colour's alpha 0; `alpha` would hide the wires too).
        return self.plot_surface(X, Y, Z, color=(*color[:3], 0.0), edgecolor=color,
                                 linewidth=linewidth if linewidth is not None else 1.0, label=label, **kw)

    @_zorder(1)
    @_takes_visible
    def plot_trisurf(self, x, y, z, triangles=None, cmap=None, color=None, alpha=None, edgecolor=None,
                     linewidth=None, label=None, vmin=None, vmax=None, **kw):
        x, y, z = _vec(x), _vec(y), _vec(z)
        opts = self._surface_opts(z, cmap, color, alpha, edgecolor, linewidth, label, vmin, vmax, kw)
        colors = z if cmap is not None else None
        if triangles is None:
            i, entry = self._add("surface_tri", "surface_tri", x, y, z, orient="xy", colors=colors, **opts)
        else:
            i, entry = self._add("surface_tri", "surface_tri", x, y, z, np.asarray(triangles), colors=colors, **opts)
        handle = Surface3D(self, "surface_tri", i, entry, label)
        if cmap is not None:
            self.figure._mappable = handle
        return handle

    @_replace_data
    @_zorder(2)
    @_takes_visible
    def quiver(self, X, Y, Z, U, V, W, *, length=1.0, arrow_length_ratio=None, pivot="tail", normalize=False,
               color=None, colors=None, alpha=None, label=None, **kw):
        """mplot3d's quiver(X, Y, Z, U, V, W): an arrow at (x, y, z) along (u, v, w) times
        length (normalize=True: unit vectors first). arrow_length_ratio sizes the heads (in pixels,
        approximated from the mean arrow's on-screen length). Returns a Quiver3D."""
        _drop_ignored(kw)
        x, y, z, u, v, w = (_vec(a) for a in (X, Y, Z, U, V, W))
        if normalize:
            n = np.sqrt(u * u + v * v + w * w)
            n[n == 0] = 1.0
            u, v, w = u / n, v / n, w / n
        c = color if color is not None else colors
        opts = dict(kw, amp=float(length), pivot=pivot,
                    color=to_rgba(c) if c is not None else self._next_color(patches=True))
        if alpha is not None:
            opts["alpha"] = float(alpha)
        if arrow_length_ratio is not None:
            # sextant sizes heads in pixels: ratio times the mean arrow's length on screen, which
            # is taken as the arrow's share of the longest side of the scene in ~55% of the frame.
            mean = float(np.mean(np.sqrt(u * u + v * v + w * w))) * float(length)
            ends = [np.concatenate([p, p + float(length) * d]) for p, d in ((x, u), (y, v), (z, w))]
            span = max(float(np.ptp(e)) for e in ends) if len(x) else 0.0
            if span > 0 and mean > 0:
                W, H = self.figure._size
                head = max(2.0, float(arrow_length_ratio) * mean / span * 0.55 * min(W, H))
                opts["head_length"], opts["head_width"] = head, head * 0.9
        if label is not None:
            opts["name"] = str(label)
        i, entry = self._add("quiver3d", "quiver3d", x, y, z, u, v, w, **opts)
        return Quiver3D(self, "quiver3d", i, entry, label)

    @_replace_data
    @_zorder(1)
    @_takes_visible
    def bar3d(self, x, y, z, dx, dy, dz, color=None, alpha=None, shade=True, edgecolor=None, label=None, **kw):
        _drop_ignored(kw)
        n = len(np.atleast_1d(x))
        x, y, z, dx, dy, dz = (np.broadcast_to(np.asarray(a, dtype=float), (n,)) for a in (x, y, z, dx, dy, dz))
        cx, cy = x + dx / 2, y + dy / 2
        u, v = np.unique(cx), np.unique(cy)
        if len(u) * len(v) != n:
            raise ValueError("bar3d(): sextant draws bars on a grid; these positions do not form one "
                             "(every x with every y, once)")
        iu, iv = np.searchsorted(u, cx), np.searchsorted(v, cy)
        heights = np.full((len(u), len(v)), np.nan)
        bottoms = np.zeros_like(heights)
        heights[iu, iv], bottoms[iu, iv] = dz, z
        if np.isnan(heights).any():
            raise ValueError("bar3d(): a grid position appears twice")
        su = float(np.min(np.diff(u))) if len(u) > 1 else float(dx[0])
        sv = float(np.min(np.diff(v))) if len(v) > 1 else float(dy[0])
        opts = dict(kw, width=float(np.mean(dx)) / su, depth=float(np.mean(dy)) / sv,
                    shading=0.45 if shade else 0.0,
                    color=to_rgba(color) if color is not None else self._next_color(patches=True))
        if alpha is not None:
            opts["alpha"] = alpha
        if edgecolor is not None:
            opts.update(edges=True, edgecolor=to_rgba(edgecolor))
        if label is not None:
            opts["name"] = str(label)
        bottoms_arg = bottoms if np.any(bottoms != 0) else None
        i, entry = self._add("bar3d", "bar3d", "xy", u, v, heights, bottoms=bottoms_arg, **opts)
        bars = BarContainer(self, "bar3d", i, entry, label)
        bars._grid_order = heights.shape, iu * len(v) + iv
        return bars

    # --- text ---

    @_zorder(3)
    @_takes_visible
    def text(self, x, y, z, s, zdir=None, **kw):
        """Text at the data point (x, y, z), at a fixed pixel size. zdir is not
        offered (sextant's 3D text always faces the viewer)."""
        if zdir is not None:
            raise ValueError("text(): sextant's 3D text always faces the viewer; zdir is not offered")
        opts = _text_opts(kw, kw.pop("fontdict", None))
        i, entry = self._add("text", "text", str(s), float(x), float(y), float(z), **opts)
        return Text(self, i, entry, (0, 1, 2, 3))

    @_zorder(3)
    @_takes_visible
    def text2D(self, x, y, s, fontdict=None, *, transform=None, **kw):
        """Text at (x, y), fractions of the axes, whatever the camera does."""
        if self._coords(transform, "text2D") not in (None, "fraction"):
            raise ValueError("text2D(): sextant places 2D text in ax.transAxes only")
        opts = _text_opts(kw, fontdict)
        i, entry = self._add("text", "text2d", str(s), float(x), float(y), **opts)
        return Text(self, i, entry, (0, 1, 2))

    # --- decoration ---

    def set_zlabel(self, zlabel, fontsize=None, **kw):
        self._title("set_ztitle", zlabel, fontsize, kw)

    def get_zlabel(self):
        return self.core.ztitle()

    def set_zlim(self, bottom=None, top=None, **kw):
        return self._lim("z", bottom, top, kw)

    def get_zlim(self):
        return self.core.zlim()

    def set_zticks(self, ticks, labels=None, **kw):
        self._ticks("z", ticks, labels, kw)

    # 2D's rules: 'linear', 'log' or 'symlog', with base/linthresh/linscale.
    _scale = Axes._scale
    set_xscale, set_yscale = Axes.set_xscale, Axes.set_yscale
    get_xscale, get_yscale = Axes.get_xscale, Axes.get_yscale

    def set_zscale(self, value, **kw):
        self._scale("z", value, kw)

    def get_zscale(self):
        return self.core.zscale().value

    @property
    def xaxis(self):
        return _Axis(self, "x")

    @property
    def yaxis(self):
        return _Axis(self, "y")

    @property
    def zaxis(self):
        return _Axis(self, "z")

    def minorticks_on(self):
        self._set_style(minor_xticks=True, minor_yticks=True, minor_zticks=True)

    def minorticks_off(self):
        self._set_style(minor_xticks=False, minor_yticks=False, minor_zticks=False)

    def set_aspect(self, aspect, adjustable=None, anchor=None, share=False):
        """'auto', 'equal' (one data unit as long on every axis), 'equalxy', 'equalxz' or
        'equalyz' (on those two). sextant fits the box to the limits; adjustable is
        accepted and not used."""
        del adjustable, share
        if anchor not in (None, "C"):
            raise ValueError("set_aspect(): sextant centres the box; anchor must be 'C'")
        if not isinstance(aspect, str) or aspect not in ("auto", "equal", "equalxy", "equalxz", "equalyz"):
            raise ValueError(f"set_aspect(): 'auto', 'equal', 'equalxy', 'equalxz' or 'equalyz', not {aspect!r}")
        self._call("set_aspect", aspect)

    def get_aspect(self):
        return self.core.aspect().value

    # Hides the axis lines, ticks, labels, grid and panes; the data, title and legend stay.
    set_axis_off, set_axis_on, axison = Axes.set_axis_off, Axes.set_axis_on, Axes.axison

    def view_init(self, elev=None, azim=None, roll=None, vertical_axis="z"):
        if roll not in (None, 0) or vertical_axis != "z":
            raise ValueError("view_init(): sextant's camera has no roll and z is up")
        cam = self.core.camera()
        self._call("set_view", cam["azimuth"] if azim is None else float(azim),
                   cam["elevation"] if elev is None else float(elev))

    def set_proj_type(self, proj_type, focal_length=None):
        mode = {"persp": "perspective", "ortho": "orthographic"}.get(proj_type)
        if mode is None:
            raise ValueError("set_proj_type(): 'persp' or 'ortho'")
        self._call("set_projection", mode)
        if focal_length is not None:
            self._call("set_fov", math.degrees(2 * math.atan(1 / float(focal_length))))

    def set_box_aspect(self, aspect, zoom=1):
        if aspect is None:
            aspect = (4, 4, 3)  # matplotlib's default box
        self._call("set_box_aspect", tuple(float(a) for a in aspect))


def _rectilinear(X, Y, Z):
    """plot_surface's X, Y, Z as sextant's (u, v, heights (len(u), len(v))) when they
    are a grid -- meshgrid with 'xy' or 'ij' indexing, or 1-D axes -- else None."""
    if X.ndim == 1 and Y.ndim == 1 and Z.shape == (len(Y), len(X)):
        return X, Y, Z.T
    if X.shape != Z.shape or Y.shape != Z.shape or Z.ndim != 2 or min(Z.shape) < 2:
        return None
    if np.all(X == X[0:1, :]) and np.all(Y == Y[:, 0:1]):  # 'xy': x along columns
        u, v, h = X[0], Y[:, 0], Z.T
    elif np.all(X == X[:, 0:1]) and np.all(Y == Y[0:1, :]):  # 'ij': x along rows
        u, v, h = X[:, 0], Y[0], Z
    else:
        return None
    if np.all(np.diff(u) > 0) and np.all(np.diff(v) > 0):
        return u, v, h
    return None


_THETA_DIRECTION = {"counterclockwise": 1, "anticlockwise": 1, "clockwise": -1}


class PolarAxes(_AxesBase):
    """A polar axes, matplotlib's projection='polar', over a core sextant.PolarAxes
    (``.core``). theta is in radians where matplotlib's is (the data, set_xlim(),
    set_xticks(), set_theta_offset()) and in degrees where its is (set_thetagrids(),
    set_thetamin(), set_rlabel_position(), the zero location's offset)."""

    _SERIES = {"plot", "scatter", "scatter_z", "bar", "fill", "shape_poly"}
    _GRID_ON = True
    _LINE = "plot"

    # The 2D plotting calls, as Axes's: the core's take (theta, r) where Axes's take (x, y).
    line = plot = Axes.line
    step = Axes.step
    _line = Axes._line
    scatter = Axes.scatter
    _marker_size = staticmethod(Axes._marker_size)
    _bar_series = Axes._bar_series
    _bar_entry = Axes._bar_entry
    _err = staticmethod(Axes._err)
    fill_between = Axes.fill_between
    _fill_between = Axes._fill_between
    text = Axes.text
    annotate = Axes.annotate
    _c0 = Axes._c0

    @_replace_data
    @_zorder(1)
    @_takes_visible
    def bar(self, x, height, width=0.8, bottom=None, *, align="center", **kw):
        """Ring sectors at the angles x (radians), `width` radians wide, from `bottom`
        out by `height`. No error bars."""
        if kw.get("yerr") is not None or kw.get("xerr") is not None:
            raise ValueError("bar(): sextant draws no error bars on polar bars")
        return self._bar_series("bar", x, height, width, bottom, align, "vertical", **kw)

    @_zorder(1)
    @_takes_visible
    def fill(self, *args, data=None, **kw):
        """matplotlib's fill(theta, r, [color], ...): a filled polygon per group, its edges
        straight in (theta, r). Returns a list of Polygon."""
        out = []
        for t, r, fmt in _plot_groups(_plot_data(args, data, kw)):
            if t is None:
                raise ValueError("fill(): give both theta and r")
            pkw = dict(kw)
            if fmt:
                pkw.setdefault("color", fmt)
            if not any(k in pkw for k in ("color", "c", "facecolor", "fc")):
                pkw["facecolor"] = self._next_color(patches=True)
            out.append(Polygon(np.column_stack([_vec(t), _vec(r)]), **pkw)._add_to(self))
        return out

    def errorbar(self, *args, **kw):
        raise ValueError("errorbar(): sextant draws no error bars on a polar axes")

    # --- titles ---

    def set_xlabel(self, *args, **kw):
        raise ValueError("set_xlabel(): sextant's polar axes have no axis titles")

    set_ylabel = set_xlabel

    # --- r ---

    def set_rlim(self, bottom=None, top=None, **kw):
        """The r limits (bottom at the centre); rmin=/rmax= too, as matplotlib's."""
        bottom = _pop(kw, "rmin", default=bottom)
        top = _pop(kw, "rmax", default=top)
        return self._lim("r", bottom, top, kw)

    set_ylim = set_rlim

    def get_ylim(self):
        return self.core.rlim()

    def set_rmin(self, rmin):
        # Both ends: a replay would pair one end with whatever the data gives then.
        self._call("set_rlim", float(rmin), self.core.rlim()[1])

    def set_rmax(self, rmax):
        self._call("set_rlim", self.core.rlim()[0], float(rmax))

    def get_rmin(self):
        return self.core.rlim()[0]

    def get_rmax(self):
        return self.core.rlim()[1]

    def invert_yaxis(self):
        lo, hi = self.core.rlim()
        self._call("set_rlim", hi, lo)

    def set_rorigin(self, rorigin):
        raise ValueError("set_rorigin(): sextant draws r from the centre")

    def set_rscale(self, value, **kw):
        if value != "linear":
            raise ValueError(f"set_rscale(): sextant's polar r axis is linear, not {value!r}")

    set_yscale = set_rscale

    def get_rscale(self):
        return "linear"

    get_yscale = get_rscale

    @property
    def yaxis(self):
        return _Axis(self, "r")

    def set_rlabel_position(self, value):
        """The angle (degrees) the r labels sit along."""
        self._call("set_rlabel_position", float(value))

    def get_rlabel_position(self):
        return self.core.rlabel_position()

    def _ticks(self, axis, ticks, labels, kw):
        _check_tick_options(axis, kw)
        ticks = _vec(ticks).copy()  # recorded: not the caller's array
        labels = [str(s) for s in labels] if labels is not None else None
        if labels == []:  # no labels, as in matplotlib; the core would write the numbers
            labels = [""] * len(ticks)
        if labels and len(labels) != len(ticks):
            raise ValueError(f"set_{axis}ticks(): {len(labels)} labels for {len(ticks)} ticks")
        setattr(self, f"_{axis}ticks", ticks)
        setattr(self, f"_{axis}ticklabels", labels)
        labels = labels or []
        if axis == "x":  # theta: radians here, degrees in the core
            self._call("set_thetagrids", np.degrees(ticks), labels)
        else:
            self._call("set_rticks", ticks, labels)
        # An empty list hides the labels, as matplotlib's (sextant's [] means automatic).
        show = bool(len(ticks))
        if self._style.get(f"show_{axis}ticks", True) != show:
            self._set_style(**{f"show_{axis}ticks": show})

    set_rticks = _AxesBase.set_yticks

    def set_rgrids(self, radii, labels=None, angle=None, fmt=None, **kw):
        """Rings at `radii` labelled `labels`, the labels along `angle` (degrees), `fmt`
        formatting them."""
        self.set_yticks(radii, labels, **kw)
        if angle is not None:
            self.set_rlabel_position(angle)
        if fmt is not None:
            self.yaxis.set_major_formatter(fmt)

    def set_thetagrids(self, angles, labels=None, fmt=None, **kw):
        """Spokes at `angles` (degrees) labelled `labels`, or each angle through `fmt`
        ('%d°')."""
        angles = _vec(angles)
        if labels is None and fmt is not None:
            labels = [fmt % a for a in angles]
        self.set_xticks(np.radians(angles), labels, **kw)

    # --- theta ---

    def set_thetalim(self, *args, **kw):
        """set_thetalim(min, max) in radians, or thetamin=/thetamax= in degrees, as
        matplotlib's. Returns the span in radians."""
        lo, hi = self.core.thetalim()
        if len(args) == 1:
            args = tuple(args[0])
        if len(args) == 2:
            lo = lo if args[0] is None else math.degrees(float(args[0]))
            hi = hi if args[1] is None else math.degrees(float(args[1]))
        elif args:
            raise TypeError("set_thetalim(): (min, max) in radians")
        lo = float(kw.pop("thetamin", lo))
        hi = float(kw.pop("thetamax", hi))
        if kw:
            raise TypeError(f"set_thetalim(): unsupported keyword(s) {sorted(kw)}")
        self._call("set_thetalim", lo, hi)
        return math.radians(lo), math.radians(hi)

    def set_xlim(self, left=None, right=None, **kw):
        left = _pop(kw, "left", "xmin", default=left)
        right = _pop(kw, "right", "xmax", default=right)
        kw.pop("emit", None), kw.pop("auto", None)
        if left is not None and right is None and np.ndim(left) == 1:
            left, right = left
        return self.set_thetalim(left, right, **kw)

    def get_xlim(self):
        return tuple(math.radians(v) for v in self.core.thetalim())

    def set_thetamin(self, thetamin):
        self._call("set_thetamin", float(thetamin))

    def set_thetamax(self, thetamax):
        self._call("set_thetamax", float(thetamax))

    def get_thetamin(self):
        return self.core.thetalim()[0]

    def get_thetamax(self):
        return self.core.thetalim()[1]

    def set_theta_zero_location(self, loc, offset=0.0):
        """theta = 0 at 'N', 'NW', 'W', 'SW', 'S', 'SE', 'E' or 'NE', turned a further
        `offset` degrees counterclockwise."""
        self._call("set_theta_zero_location", str(loc), float(offset))

    def set_theta_offset(self, offset):
        """The screen angle of theta = 0, radians counterclockwise from east."""
        self._call("set_theta_offset", math.degrees(float(offset)))

    def get_theta_offset(self):
        return math.radians(self.core.theta_offset())

    def set_theta_direction(self, direction):
        """1 or 'counterclockwise', -1 or 'clockwise'."""
        if isinstance(direction, str):
            if direction.lower() not in _THETA_DIRECTION:
                raise ValueError(f"set_theta_direction(): {direction!r} is not 'clockwise' or 'counterclockwise'")
            direction = _THETA_DIRECTION[direction.lower()]
        self._call("set_theta_direction", int(direction))

    def get_theta_direction(self):
        return self.core.theta_direction()


# --- figure ---------------------------------------------------------------------------

class MplEvent:
    """A sextant Event in matplotlib's shape, as fig.canvas.mpl_connect() delivers it.
    The sextant event is ``.sextant_event``."""

    def __init__(self, figure, name, e):
        self.name = name
        self.canvas = figure.canvas
        self.guiEvent = None
        self.sextant_event = e
        self.x = e.x
        self.y = figure._size[1] - e.y  # matplotlib counts from the bottom
        # Native inaxes resolves the original cell id, not the current occupant
        # of e.axes. A detached or unknown cell has no adapter to route to.
        host = axes_for(e.inaxes)
        self.cell_id = getattr(e, "cell_id", 0)
        self.inaxes = host
        self.xdata = e.xdata if e.has_data else None
        self.ydata = e.ydata if e.has_data else None
        twins = getattr(host, "_twins", None)
        if twins and hasattr(e, "_has_twin"):
            # A side may have been removed and reused since this frame.
            twins = {side: ax for side, ax in twins.items() if e._has_twin(ax.core)}
        if twins:
            # matplotlib reports the topmost axes, the last twin made, in its own
            # coordinates; sextant reports the cell's host, with the twins' as x2/y2.
            which, self.inaxes = list(twins.items())[-1]
            if e.has_data:
                if which == "x":
                    self.ydata = e.y2data
                else:
                    self.xdata = e.x2data
        self.key = e.key or None
        self.dblclick = e.double_click
        self.button = MOUSE_BUTTONS.get(e.button) if e.kind in ("mouse_down", "mouse_up", "pick") else None
        self.step = 0.0
        if e.kind == "scroll":
            self.step = e.scroll_y
            self.button = "up" if e.scroll_y > 0 else "down"
        if e.kind == "resize":
            self.width, self.height = e.width, e.height
        if e.kind == "pick":
            # The object's own axes: a twin's objects are its own. The event names it by id;
            # the artists are keyed by (kind, index), which survives a log replay (new ids).
            layer = getattr(e, "pick_twin", 0)
            ax = (twins or {}).get({1: "x", 2: "y"}.get(layer)) if layer else host
            loc = ax.core.find_object(e.pick_object) if ax and e.pick_plane == 0 else None
            self.artist = None
            if loc:
                kind = _PICK_KINDS.get(str(loc[0]), str(loc[0]))
                self.artist, part = ax._pick_artist(kind, loc[1], e.pick_object)
            if isinstance(self.artist, _Pie):  # a press picks one slice
                self.artist = self.artist.wedges[e.pick_index]
            elif isinstance(self.artist, _Stack):  # and one layer
                self.artist = self.artist.layers[e.pick_index]
            index = e.pick_index
            if isinstance(self.artist, (_MarkBatch, _BoxArtist, _ViolinBody)):
                self.artist, index = self.artist._pick(kind, part, index)
            elif isinstance(self.artist, StepPatch) and index < len(self.artist._picks):
                index = self.artist._picks[index]
            elif isinstance(self.artist, AxesImage) and self.artist._kind == "heatmap":
                index = self.artist._pick_index(e)
            elif isinstance(self.artist, _HexBin):
                index = self.artist._pick_index(e)
            self.ind = np.array([index])
            self.mouseevent = self


class Canvas:
    """fig.canvas: redraw, event delivery and mpl_connect()."""

    def __init__(self, figure):
        self.figure = figure

    def draw(self):
        self.figure._refresh()

    draw_idle = draw

    def flush_events(self):
        self.figure._refresh()
        try:
            _sextant.poll_events()
        except RuntimeError:  # macOS, off the main thread
            self.figure.core.dispatch_events()

    def mpl_connect(self, name, fn):
        fig = self.figure
        return fig.core.connect(name, lambda e: fn(MplEvent(fig, name, e)))

    def mpl_disconnect(self, cid):
        self.figure.core.disconnect(cid)

    def get_width_height(self):
        return self.figure._size


def _check_raster_dpi(dpi):
    """The core's raster_res dpi check, for a rule that a later one on the same group replaces."""
    if isinstance(dpi, bool) or not isinstance(dpi, numbers.Real):
        raise TypeError("savefig(): raster_res dpi must be a real number")
    if not (math.isfinite(float(dpi)) and dpi > 0):
        raise ValueError("savefig(): raster_res dpi must be a finite positive number")


def _core_dpi(dpi):
    """A pyplot dpi (100 per inch) as the core's (96); anything else goes through for the core to reject."""
    if isinstance(dpi, bool) or not isinstance(dpi, numbers.Real):
        return dpi
    return 96.0 * float(dpi) / 100.0


def _svg_target(target):
    if isinstance(target, Axes3D):
        return target.core
    if isinstance(target, tuple) and len(target) == 2 and isinstance(target[0], Axes3D):
        ax, z = target
        if not ax.computed_zorder and not ax._zorders.live(ax.core, z):
            raise ValueError(f"no artist on this axes has zorder {z!r}")
        return ax.core, ax._zorders.rank(z)
    return target


class Figure:
    """A figure, matplotlib style, over a core sextant.Figure (``.core``)."""

    def __init__(self, figsize=None, dpi=None, num=None, **kw):
        rc = _rc.rcParams
        w, h = figsize if figsize is not None else rc["figure.figsize"]
        self._dpi = float(dpi) if dpi is not None else float(rc["figure.dpi"])
        self._size = (int(round(w * 100)), int(round(h * 100)))
        title = kw.pop("title", f"Figure {num}" if num is not None else "sextant")
        facecolor = kw.pop("facecolor", None)
        if facecolor is None and rc.changed("figure.facecolor"):
            facecolor = rc["figure.facecolor"]
        if rc.changed("mathtext.fontset"):
            kw.setdefault("math_fontset", rc["mathtext.fontset"])
        if facecolor is not None:
            kw["background"] = to_rgba(facecolor)
        self.core = _sextant.Figure(width=self._size[0], height=self._size[1], dpi=96.0 * self._dpi / 100.0,
                                    title=str(title), **kw)
        self.number = num
        self._next_axes = 0
        self.transFigure = object()
        self._texts = {}
        self._images = {}
        self._shared_titles = {}
        self._legend = None
        self.axes = []
        self.canvas = Canvas(self)
        self._grid = None
        self._shown = False
        self._background = to_rgba(facecolor) if facecolor is not None else (0.93, 0.93, 0.93, 1.0)
        self._last_mappable = None  # the last colormapped artist: colorbar()'s default
        self._interactive = lambda: False  # set by pyplot

    @property
    def _mappable(self):
        return self._last_mappable

    @_mappable.setter
    def _mappable(self, artist):
        # A retained, detached handle is still drawable, but never current.
        if artist is None or artist.axes in self.axes:
            self._last_mappable = artist

    # --- subplots ---

    def add_axes(self, rect, *, projection=None, polar=False, **kw):
        """Create a free cell; rect is (left, bottom, width, height) in figure fractions.

        Unlike matplotlib, the rectangle includes the entire cell with its titles,
        ticks and legends, not just the data frame. It ignores grid margins and
        the suptitle band. Parts outside the figure are clipped, and repeated
        rectangles create distinct cells. Cartesian sharing does not align frames.
        """
        return self._add_cell("add_axes", (rect,), projection, polar, kw)

    def add_gridspec(self, nrows=1, ncols=1, **kw):
        """Describe a grid for this figure; the first subplot fixes its shape."""
        grid = GridSpec(nrows, ncols, figure=self, **kw)
        self._grid_shape(grid.nrows, grid.ncols)
        return grid

    def add_subplot(self, *args, projection=None, polar=False, **kw):
        """Add a numbered subplot, a (first, last) span or a GridSpec selection."""
        if len(args) == 1 and isinstance(args[0], _SubplotSpec):
            grid = args[0].grid
            if grid.figure is not None and grid.figure is not self:
                raise ValueError("GridSpec belongs to another figure")
            # User-owned grids can have changed since construction. Snapshot
            # and validate the current options before reserving a slot.
            grid = self.add_gridspec(grid.nrows, grid.ncols, width_ratios=grid.width_ratios,
                                     height_ratios=grid.height_ratios, wspace=grid.wspace, hspace=grid.hspace)
            options = self._cell_options(self.axes, 'add_subplot', projection, polar, **kw)
            return self._grid_batch(grid, {0: args[0]}, {0: options}, False, False)[0]
        return self._add_cell("add_subplot", args, projection, polar, kw)

    def _apply_grid(self, grid):
        rows, cols = self._grid
        if grid.width_ratios is not None:
            self.core.set_col_ratios([w for w in grid.width_ratios for _ in range(cols // grid.ncols)])
        if grid.height_ratios is not None:
            self.core.set_row_ratios([h for h in grid.height_ratios for _ in range(rows // grid.nrows)])
        if grid.wspace is not None or grid.hspace is not None:
            self.core._set_spacing(grid.wspace, grid.hspace)
        self._changed()

    def _grid_batch(self, grid, specs, options, sharex, sharey):
        # Check every rectangle (including projection conflicts with native cells)
        # before allocating the first axes or changing any figure-wide options.
        requests = {}
        # A Datalim axes must retain one unshared direction. Union all new
        # links at *both* endpoints, including per-panel sharing targets.
        links = {}
        for key, (_, first, last) in specs.items():
            args = (grid.nrows, grid.ncols, (first, last))
            cls, suffix, _, x, y, _ = options[key]
            if cls is not Axes and (sharex or sharey):
                raise ValueError('sextant shares 2D axes only')
            shape, slot = self._subplot_slot(args)
            a, b = (slot, slot) if isinstance(slot, int) else slot
            core = self.core._check_subplot(*shape, a, b, suffix)
            for i, (group, other) in enumerate(((sharex, x), (sharey, y))):
                explicit = other is not None and other.core is not core
                if explicit:
                    links.setdefault(other.core, [False, False])[i] = True
                if core is not None and (explicit or (group and len(specs) > 1)):
                    links.setdefault(core, [False, False])[i] = True
            requests[key] = args
        for core, flags in links.items():
            self.core._check_sharing(core, *flags)
        axes = {key: self._create_cell('add_subplot', args, options[key]) for key, args in requests.items()}
        if axes:
            self._apply_grid(grid)
        return axes

    def subplot_mosaic(self, mosaic, *, sharex=False, sharey=False, width_ratios=None, height_ratios=None,
                       subplot_kw=None, per_subplot_kw=None, gridspec_kw=None, empty_sentinel='.'):
        """Create labelled rectangles on one grid. Nested arrays subdivide a cell."""
        opts = _grid_options(width_ratios, height_ratios, gridspec_kw)
        plan = _mosaic(mosaic, empty_sentinel, opts, subplot_kw, per_subplot_kw)
        return self._add_mosaic(*self._prepare_mosaic(self.axes, plan, bool(sharex), bool(sharey)))

    @staticmethod
    def _prepare_mosaic(attached, plan, sharex, sharey):
        grid, specs, options = plan
        prepared = {key: Figure._cell_options(attached, 'add_subplot', **kw) for key, kw in options.items()}
        if (sharex or sharey) and any(opt[0] is not Axes for opt in prepared.values()):
            raise ValueError('sextant shares 2D axes only')
        return grid, specs, prepared, sharex, sharey

    def _add_mosaic(self, grid, specs, options, sharex, sharey):
        self._grid_shape(grid.nrows, grid.ncols)
        axes = self._grid_batch(grid, specs, options, sharex, sharey)
        cells = iter(axes.values())
        first = next(cells, None)
        for ax in cells:
            if sharex:
                ax.sharex(first)
            if sharey:
                ax.sharey(first)
        return axes

    @staticmethod
    def _cell_options(attached, method, projection=None, polar=False, **kw):
        _drop_ignored(kw)
        kw.pop("label", None)
        facecolor = kw.pop("facecolor", None)
        sharex, sharey = kw.pop("sharex", None), kw.pop("sharey", None)
        computed = kw.pop("computed_zorder", None) if projection == "3d" else None
        if kw:
            raise TypeError(f"{method}(): unsupported keyword(s) {sorted(kw)}")
        if polar:
            if projection not in (None, "polar"):
                raise ValueError(f"{method}(): polar=True and projection={projection!r}")
            projection = "polar"
        kinds = {None: (Axes, ""), "rectilinear": (Axes, ""),
                 "3d": (Axes3D, "3d"), "polar": (PolarAxes, "_polar")}
        if projection not in kinds:
            raise ValueError(f"{method}(): projection={projection!r} is not supported (None, '3d' or 'polar')")
        cls, suffix = kinds[projection]
        if cls is not Axes and (sharex is not None or sharey is not None):
            raise ValueError(f"{method}(): sextant shares 2D axes only")
        for other in (sharex, sharey):
            if other is not None and (not isinstance(other, Axes) or other not in attached
                                      or not other.core._attached()):
                raise ValueError(f"{method}(): sharing needs a 2D axes attached to this figure")
        # Removing a provisional first cell would not restore a pristine figure.
        if facecolor is not None and cls is not Axes3D:
            facecolor = to_rgba(facecolor)
            if not _sextant._valid_color(facecolor):
                raise ValueError(f"{method}(): invalid facecolor {facecolor!r}")
        if computed is not None:
            computed = bool(computed)
        return cls, suffix, facecolor, sharex, sharey, computed

    def _add_cell(self, method, args, projection, polar, kw, *, parent=None):
        options = self._cell_options(self.axes, method, projection, polar, **kw)
        return self._create_cell(method, args, options, parent=parent)

    def _create_cell(self, method, args, options, *, parent=None):
        cls, suffix, facecolor, sharex, sharey, computed = options
        free = method != 'add_subplot'
        slot = None
        if not free:
            shape, slot = self._subplot_slot(args)
            args = (*shape, slot)
        owner = self if parent is None else parent
        core = getattr(owner.core, method + suffix)(*args)
        if not free:
            self._grid = shape
        ax = axes_for(core)
        try:
            if ax is None:
                ax = cls(self, core)
                if parent is not None:
                    ax._inset_parent = getattr(parent, '_host', None) or parent
                if not free:
                    self.axes.append(ax)
            if computed is not None:
                ax.computed_zorder = computed
            if free and facecolor is not None and cls is not Axes3D:
                ax._set_style(background=facecolor)
            if slot is not None:
                first, last = (slot, slot) if isinstance(slot, int) else slot
                ax._span = (self._grid, first, last)
            if cls is Axes:
                if free and sharex is not None and sharey is not None:
                    # Only the core knows about links made directly via .core.
                    _sextant._share_cell(core, sharex.core, sharey.core)
                    ax._axis_groups["x"].join(sharex._axis_groups["x"], "x")
                    ax._axis_groups["y"].join(sharey._axis_groups["y"], "y")
                else:
                    if sharex is not None:
                        ax.sharex(sharex)
                    if sharey is not None:
                        ax.sharey(sharey)
            if not free and facecolor is not None and cls is not Axes3D:
                ax.set_facecolor(facecolor)
        except Exception:
            if free:
                self.core.remove_axes(core)
                if ax is not None:
                    ax._detach()
                self._changed()
            raise
        if free:
            self.axes.append(ax)
            self._changed()
        return ax

    def _subplot_slot(self, args):
        if not args:
            args = (1, 1, 1)
        elif len(args) == 1:
            pos = args[0]
            if isinstance(pos, int) and 111 <= pos <= 999:
                args = (pos // 100, pos // 10 % 10, pos % 10)
            else:
                raise TypeError("add_subplot(): a three-digit int, or (nrows, ncols, index)")
        nrows, ncols, index = args
        nrows, ncols = int(nrows), int(ncols)
        R, C = self._grid_shape(nrows, ncols)
        first, last = (index, index) if isinstance(index, numbers.Integral) else tuple(index)
        fr, fc = R // nrows, C // ncols
        r0, c0 = divmod(first - 1, ncols)
        r1, c1 = divmod(last - 1, ncols)
        a = r0 * fr * C + c0 * fc + 1
        b = ((r1 + 1) * fr - 1) * C + (c1 + 1) * fc
        return (R, C), (a if a == b else (a, b))

    def _grid_shape(self, nrows, ncols):
        # A coarser grid dividing the fixed grid maps to spans, never a regrid.
        if nrows <= 0 or ncols <= 0:
            raise ValueError('grid dimensions must be positive')
        R, C = self._grid or (nrows, ncols)
        if R % nrows or C % ncols:
            raise ValueError(f"this figure's subplot grid is {R}x{C} (fixed by its first subplot); "
                             f"a {nrows}x{ncols} position does not fit it")
        return R, C

    def subplots(self, nrows=1, ncols=1, *, sharex=False, sharey=False, squeeze=True, subplot_kw=None,
                 width_ratios=None, height_ratios=None, gridspec_kw=None):
        plan = self._subplots_plan(self.axes, nrows, ncols, sharex=sharex, sharey=sharey, squeeze=squeeze,
                                   subplot_kw=subplot_kw, width_ratios=width_ratios,
                                   height_ratios=height_ratios, gridspec_kw=gridspec_kw)
        return self._add_subplots(*plan)

    @staticmethod
    def _subplots_plan(attached, nrows, ncols, *, sharex=False, sharey=False, squeeze=True, subplot_kw=None,
                       width_ratios=None, height_ratios=None, gridspec_kw=None):
        grid = GridSpec(nrows, ncols, figure=None, **_grid_options(width_ratios, height_ratios, gridspec_kw))

        def sharing(axis, how):
            if how in (False, None, 'none'):
                return None
            if how in (True, 'all'):
                return 'all'
            if how == 'row':
                return 'row'
            if how == 'col':
                return 'col'
            raise ValueError(f"subplots(): share{axis} must be True, False, 'all', 'col', 'row' or 'none', "
                             f"not {how!r}")

        options = Figure._cell_options(attached, 'add_subplot', **(subplot_kw or {}))
        sharex, sharey = sharing('x', sharex), sharing('y', sharey)
        if (sharex or sharey) and options[0] is not Axes:
            raise ValueError('sextant shares 2D axes only')
        return grid, options, sharex, sharey, bool(squeeze)

    def _add_subplots(self, grid, options, sharex, sharey, squeeze):
        nrows, ncols = grid.nrows, grid.ncols
        self._grid_shape(nrows, ncols)
        specs = {i: grid[i] for i in range(nrows * ncols)}

        def linked(how):
            return {'all': len(specs), 'row': ncols, 'col': nrows, None: 0}[how] > 1

        axes = self._grid_batch(grid, specs, dict.fromkeys(specs, options),
                                linked(sharex), linked(sharey))
        axs = np.array(list(axes.values()), dtype=object).reshape((nrows, ncols))
        # matplotlib's groups; the inner tick labels hide by themselves, as there.
        for axis, how in (("x", sharex), ("y", sharey)):
            if how is None:
                continue
            ref = {"all": lambda r, c: axs[0, 0], "col": lambda r, c: axs[0, c],
                   "row": lambda r, c: axs[r, 0]}[how]
            for r in range(nrows):
                for c in range(ncols):
                    if ref(r, c) is not axs[r, c]:
                        getattr(axs[r, c], f"share{axis}")(ref(r, c))
        if squeeze:
            return axs.item() if axs.size == 1 else axs.squeeze()
        return axs

    def gca(self):
        return self.axes[-1] if self.axes else self.add_subplot(1, 1, 1)

    def get_children(self):
        return [*self.axes, *self.images, *self.texts]

    # --- decoration and output ---

    def _sync_text_orders(self):
        self._sync_orders(self._texts, self.core._text_orders())

    def _sync_image_orders(self):
        orders = self.core._image_orders()
        for oid in self._images.keys() - {entry[0] for entry in orders}:
            del self._images[oid]
        groups = {}
        for oid, rank, revision, layer in orders:
            if oid in self._images:
                self._images[oid]._layer = layer
                groups.setdefault(layer, []).append((oid, rank, revision))
        for group in groups.values():
            self._sync_orders({oid: self._images[oid] for oid, _, _ in group}, group)

    def _rank_images(self, layer):
        self._rank_artists({oid: a for oid, a in self._images.items() if a._layer == layer})

    @staticmethod
    def _sync_orders(handles, native):
        # Imports replace the float even if its integer rank didn't change.
        orders = {oid: (rank, revision) for oid, rank, revision in native}
        for oid in handles.keys() - orders.keys():
            del handles[oid]
        artists = handles.values()
        for a in artists:
            rank, revision = orders[a._oid]
            if a._rank != rank or a._order_revision != revision:
                a._order_revision = revision
                a._rank = rank
                a._z = float(rank)
        # A partial import can mix ranks and floats that no longer sort
        # alike. In that case use the native ordering for the whole layer.
        ordered = sorted(artists, key=lambda a: a._rank)
        if any(a._z > b._z or (a._z == b._z) != (a._rank == b._rank)
               for a, b in itertools.pairwise(ordered)):
            for a in artists:
                a._z = float(a._rank)

    def _rank_texts(self):
        self._rank_artists(self._texts)

    def _rank_artists(self, handles):
        # Write ranks only after a successful creation or zorder setter.
        values = sorted({a._z for a in handles.values()})
        for a in handles.values():
            rank = bisect_left(values, a._z)
            if rank != a._rank:
                self.core.set_zorder(a._oid, rank)
                a._rank = rank

    @property
    def images(self):
        self._sync_image_orders()
        return list(self._images.values())

    @_deferred
    def figimage(self, X, xo=0, yo=0, alpha=None, norm=None, cmap=None, vmin=None, vmax=None,
                 origin=None, resize=False, *, layer='background', **kw):
        """Place an unscaled image at a lower-left pixel offset, behind or above the axes."""
        if resize:
            raise NotImplementedError('figimage(): resize=True is not supported')
        a = np.asanyarray(X)
        z = kw.pop('zorder', None)
        z = 0. if z is None else _finite_zorder(z)
        label = kw.pop('label', None)
        _drop_ignored(kw)
        if a.ndim == 2:
            kw.update(_figure_image_norm(norm, vmin, vmax))
            cmap = _rc_cmap(cmap)
            if cmap is not None:
                kw['cmap'] = cmap
        if alpha is not None:
            kw['alpha'] = float(alpha)
        if 'visible' in kw:
            kw['visible'] = bool(kw['visible'])
        self._sync_image_orders()
        self.core.figimage(a, xo, yo, origin='upper' if origin is None else origin, layer=layer, zorder=0, **kw)
        oid = self.core.last_object()
        artist = self._images[oid] = _FigureImage(self, oid, z, label)
        artist._layer = self.core.image_options(-1)['layer']
        self._rank_images(artist._layer)
        self._changed()
        return artist

    def _forget_text(self, artist):
        self._texts.pop(artist._oid, None)

    @property
    def texts(self):
        self._sync_text_orders()
        return list(self._texts.values())

    @_deferred
    def text(self, x, y, s, fontdict=None, *, transform=None, **kw):
        """Add mutable text in bottom-left figure fractions, without creating axes."""
        if transform is not None and transform is not self.transFigure:
            raise ValueError('figure text only supports figure fractions (fig.transFigure)')
        kw = {**(fontdict or {}), **kw}
        z = kw.pop('zorder', None)
        z = 3. if z is None else _finite_zorder(z)
        opts = _text_opts(kw)
        opts.setdefault('fontsize', 10 * PT)
        if 'visible' in opts:
            opts['visible'] = bool(opts['visible'])
        args = (float(x), float(y), str(s))
        self._sync_text_orders()
        self.core.text(*args, **opts, zorder=0)
        oid = self.core.last_object()
        artist = self._texts[oid] = _FigureText(self, oid, z)
        self._rank_texts()
        self._changed()
        return artist

    def _owner(self):
        return self

    @property
    def figure(self):
        return self

    legend = _AxesBase.legend
    get_legend = _AxesBase.get_legend
    remove_legend = _AxesBase.remove_legend

    @_deferred
    def _shared_label(self, y, t, kw):
        _drop_ignored(kw)
        _no_parse_math(kw, 'supylabel' if y else 'supxlabel')
        visible = bool(kw.pop('visible', True))
        size = _pop(kw, 'fontsize', 'size')
        if size is not None:
            kw['fontsize'] = _fontsize(size)
        color = _pop(kw, 'color', 'c')
        if color is not None:
            kw['color'] = to_rgba(color)
        align = _pop(kw, 'ha', 'horizontalalignment')
        if align is not None:
            kw['align'] = align
        text = str(t)
        self.core._update_shared_title(y, text if visible else '', **kw)
        if y not in self._shared_titles:
            self._shared_titles[y] = _SharedTitle(self, y)
        handle = self._shared_titles[y]
        handle._hidden = None if visible else text
        self._changed()
        return handle

    def supxlabel(self, t, **kw):
        """Label the grid below its bottom row, returning the mutable label."""
        return self._shared_label(False, t, kw)

    def supylabel(self, t, **kw):
        """Label the grid along its left edge, returning the mutable label."""
        return self._shared_label(True, t, kw)

    def suptitle(self, t, fontsize=None, **kw):
        _drop_ignored(kw)
        _no_parse_math(kw, "suptitle")
        if fontsize is None:
            self.core.suptitle(t)
        else:
            self.core.suptitle(t, float(fontsize) * PT)
        self._changed()

    def colorbar(self, mappable=None, ax=None, label="", orientation="vertical", **kw):
        mappable = mappable if mappable is not None else self._mappable
        if mappable is None:
            raise RuntimeError("colorbar(): no colormapped object (imshow, scatter with c=, a surface with cmap)")
        mappable._entry[2]["colorbar"] = True
        if label:
            mappable._entry[2]["name"] = str(label)
        axes = mappable.axes
        axes._log.append(["set_colorbar_style", [], {"anchor": "bottom" if orientation == "horizontal" else "right"}])
        axes._rebuild()
        return Colorbar(mappable, label, orientation)

    def set_facecolor(self, color):
        self._background = to_rgba(color)
        self.core.set_background(self._background)
        self._changed()

    def get_facecolor(self):
        return self._background

    def savefig(self, fname, dpi=None, format=None, **kw):
        """Save a PNG or SVG to a path or file object. For a stream, format defaults to PNG.

        SVG embeds each 3D group as an image at twice the figure dpi by default.
        Use dpi='figure' for 1x or a number for a specific resolution. Explicit
        SVG rules override dpi. For vectors, pass True, a 3D axes, (ax, zorder)
        or a list of these to vectorize. For images, raster_res takes a dpi
        or a dict mapping axes or groups to dpi, in the same units as dpi. Groups override
        axes, axes override the figure, and the last keyword wins ties.
        With computed_zorder=True all zorders select the same group.
        plane_image='warped' or 'affine' controls perspective images in vector groups.
        """
        for k in ("bbox_inches", "pad_inches", "edgecolor", "metadata", "pil_kwargs", "backend",
                  "orientation", "papertype"):
            kw.pop(k, None)
        # facecolor= / transparent= recolor the figure background for this file only.
        facecolor, transparent = kw.pop("facecolor", "auto"), kw.pop("transparent", None)
        if transparent:
            self.core.set_background((0.0, 0.0, 0.0, 0.0))
        elif facecolor not in (None, "auto"):
            self.core.set_background(to_rgba(facecolor))
        try:
            return self._savefig(fname, dpi, format, kw)
        finally:
            if transparent or facecolor not in (None, "auto"):
                self.core.set_background(self._background)

    def _savefig(self, fname, dpi, format, kw):
        if dpi == "figure":
            dpi = self._dpi
        fmt = format
        if fmt is None and not hasattr(fname, "write"):
            fname = os.fspath(fname)
            if isinstance(fname, str) and "." in fname:
                fmt = fname.rsplit(".", 1)[-1]  # as in the core, even for a file named .svg
        fmt = (fmt or "png").lower().removeprefix(".")
        if fmt == "png":  # a file object without format: PNG
            kw["dpi"] = 96.0 * (float(dpi) if dpi is not None else self._dpi) / 100.0
        elif fmt == "svg":
            # Replace values in place: keyword order breaks ties between rules.
            if "vectorize" in kw:
                v = kw["vectorize"]
                kw["vectorize"] = [_svg_target(t) for t in v] if isinstance(v, list) else _svg_target(v)
            if isinstance(kw.get("raster_res"), dict):
                rules = {}
                for t, res in kw["raster_res"].items():
                    key = _svg_target(t)
                    if key in rules:  # targets that meet in one core group: the core never sees the earlier dpi
                        _check_raster_dpi(rules[key])
                    rules[key] = _core_dpi(res)
                kw["raster_res"] = rules
            elif "raster_res" in kw:
                kw["raster_res"] = _core_dpi(kw["raster_res"])
            if dpi is not None:
                return self.core._savefig_svg(fname, 96.0 * float(dpi) / 100.0, **kw)
        return self.core.savefig(fname, format=format, **kw)

    def show(self, block=None):
        self._shown = True
        self.core.show(block=block)

    def set_size_inches(self, w, h=None):
        if h is None:
            w, h = w
        self._size = (int(round(w * 100)), int(round(h * 100)))
        self.core.resize(*self._size)
        self._changed()

    def get_size_inches(self):
        return np.array(self._size, dtype=float) / 100.0

    def get_figwidth(self):
        return self._size[0] / 100.0

    def get_figheight(self):
        return self._size[1] / 100.0

    def set_figwidth(self, w):
        self.set_size_inches(w, self.get_figheight())

    def set_figheight(self, h):
        self.set_size_inches(self.get_figwidth(), h)

    def get_dpi(self):
        return self._dpi

    def set_dpi(self, dpi):
        raise NotImplementedError("set_dpi(): sextant fixes the dpi when the figure is made (figure(dpi=...))")

    def get_edgecolor(self):
        return (1.0, 1.0, 1.0, 1.0)

    def get_visible(self):
        return True

    @property
    def dpi(self):
        return self._dpi

    # Automatic decoration layout; subplot gaps are independent of it.
    def tight_layout(self, *args, **kw):
        """Accepted, no effect: sextant sizes decorations itself."""

    def subplots_adjust(self, left=None, bottom=None, right=None, top=None, wspace=None, hspace=None):
        """Gaps as fractions of mean cell width/height. Outer margin arguments are ignored."""
        if wspace is not None or hspace is not None:
            self.core._set_spacing(wspace, hspace)
            self._changed()

    def align_labels(self, axs=None):
        """Accepted, no effect."""

    align_xlabels = align_ylabels = align_titles = align_labels

    def set_tight_layout(self, tight):
        """Accepted, no effect."""

    set_constrained_layout = set_tight_layout

    def get_tight_layout(self):
        return False

    get_constrained_layout = get_tight_layout

    def sca(self, ax):
        """Make `ax` this figure's current axes (what gca() returns)."""
        if ax not in self.axes:
            raise ValueError("sca(): the axes is not in this figure")
        self.axes.remove(ax)
        self.axes.append(ax)
        return ax

    def _forget(self, removed):
        for ax in self.axes:
            if isinstance(ax, Axes):
                ax._sync_indicators()
        if getattr(self._mappable, "axes", None) in removed:
            self._mappable = None
        self.axes[:] = [ax for ax in self.axes if ax not in removed]
        frames = {}
        for ax in removed:
            host = getattr(ax, '_host', None) or ax
            parent = getattr(host, '_inset_parent', None)
            if parent is not None:
                ax._detached_ref = Axes._nominal_frame_px(parent, frames)
        for ax in removed:
            ax._inset_parent = None
            ax._detach()
        self._changed()

    @_deferred
    def delaxes(self, ax):
        """Remove one axes, including its insets and twins if it is a host. Keep the grid."""
        if ax not in self.axes:
            raise ValueError("delaxes(): the axes is not in this figure")
        self.core.remove_axes(ax.core)
        self._forget({item for item in self.axes if not item.core._attached()})

    @_deferred
    def clear(self):
        """Detach all axes and reset the grid, keeping the same figure and canvas."""
        self.core.clear()
        self._texts.clear()
        self._images.clear()
        self._shared_titles.clear()
        self._legend = None
        self._grid = None
        self._forget(set(self.axes))

    clf = clear

    # --- keeping an open window current ---

    def _changed(self):
        if self._shown and self._interactive():
            self._refresh()

    def _refresh(self):
        if self.core.is_open():
            self.core.refresh()

    def _repr_png_(self):
        return self.core._repr_png_()

    def _repr_svg_(self):
        return self.core._repr_svg_()


def pause_loop(interval):
    """Deliver events and keep windows pumped for `interval` seconds."""
    end = time.monotonic() + max(float(interval), 0.0)
    while True:
        try:
            _sextant.poll_events()
        except RuntimeError:  # macOS off the main thread: nothing to pump here
            pass
        left = end - time.monotonic()
        if left <= 0:
            return
        time.sleep(min(left, 0.01))


def interactive_session():
    return hasattr(sys, "ps1") or bool(sys.flags.interactive)
