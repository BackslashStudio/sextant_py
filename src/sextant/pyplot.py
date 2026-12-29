"""matplotlib.pyplot over sextant: ``import sextant.pyplot as plt``.

The implicit current figure and axes, and the functions that act on them,
over matplotlib-shaped adapters (sextant/_mpl.py): ``plt.plot(x, y, 'r--')``,
``fig, ax = plt.subplots()``, ``ax.set_xlabel(...)``, ``plt.show()``. The
sextant objects underneath are ``fig.core`` / ``ax.core``.

A subset: what sextant can draw. Figures created here stay registered until
closed -- by plt.close(), or by the user closing a window plt.show() opened.
In a Jupyter kernel, figures are displayed inline (PNG) after each cell and
then closed, as matplotlib-inline does.
"""

import inspect
import operator
import warnings as _warnings

import numpy as np

from . import _cmaps, _interactive, _rc, _sextant
from ._mpl import (
    Axes,
    Axes3D,
    Ellipse,
    Figure,
    PolarAxes,
    Rectangle,
    _matrix,
    axes_for,
    interactive_session,
    pause_loop,
)
from .gridspec import GridSpec, _grid_options, _mosaic

_warnings.warn(
    "sextant.pyplot is deprecated since 1.5.0 and will be removed in 2.0.0. "
    "See https://github.com/BackslashStudio/sextant_py/blob/v1.5.0/doc/pyplot_migration.md",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = [
    "Axes", "Axes3D", "Ellipse", "Figure", "GridSpec", "PolarAxes", "Rectangle", "annotate", "autoscale", "axes", "axes_for", "axhline", "axhspan", "axis", "axline", "axvline", "axvspan",
    "bar", "barh", "cla", "clabel", "clf", "close", "colorbar", "contour", "contourf", "connect", "delaxes", "disconnect", "draw", "ecdf", "errorbar", "figure", "gci", "sci", "set_cmap", "clim", "get_cmap", "colormaps", "cm", "rcParams", "rcParamsDefault", "rc", "rcdefaults", "rc_context", "setp", "getp", "findobj", "fignum_exists", "figaspect", "get_figlabels", "subplots_adjust", "tight_layout",
    "bar_label", "broken_barh", "grouped_bar", "pie_label",
    "arrow", "fill", "matshow", "pcolor", "spy",
    "autumn", "bone", "cool", "copper", "flag", "gray", "hot", "hsv", "jet", "pink", "prism", "spring", "summer",
    "winter", "magma", "inferno", "plasma", "viridis", "nipy_spectral",
    "eventplot", "hlines", "stairs", "stem", "triplot", "violinplot", "vlines",
    "fill_between", "fill_betweenx", "gca", "gcf", "get_fignums", "grid", "hexbin", "hist", "hist2d", "imshow", "ioff", "ion",
    "figimage", "figlegend", "figtext", "isinteractive", "legend", "line", "locator_params", "loglog", "margins", "minorticks_off", "minorticks_on", "pause", "pcolormesh", "pie", "plot", "polar",
    "quiver", "rgrids", "savefig", "sca", "scatter", "semilogx", "semilogy", "show", "stackplot", "step", "subplot",
    "indicate_inset", "indicate_inset_zoom", "inset_axes", "subplot2grid", "subplot_mosaic", "subplots", "suptitle", "text", "thetagrids", "tick_params", "title", "tripcolor", "twinx",
    "twiny", "xlabel", "xlim", "xscale", "xticks", "ylabel", "ylim", "yscale", "yticks",
]

_figs = {}  # number -> Figure, in creation order
_current = None
_ion = False


# --- interactive mode ---------------------------------------------------------------

def isinteractive():
    """True with ion(), at a prompt (REPL, ``python -i``) or in IPython/Jupyter:
    show() does not block and changes reach an open window at once."""
    return _ion or interactive_session() or _interactive._ipython() is not None


def ion():
    global _ion
    _ion = True


def ioff():
    global _ion
    _ion = False


# --- figures --------------------------------------------------------------------------

def _prune():
    """Forget figures whose window the user closed, as matplotlib does."""
    global _current
    for num, fig in list(_figs.items()):
        if fig._shown and not fig.core.is_open():
            del _figs[num]
            if fig is _current:
                _current = None


def figure(num=None, figsize=None, dpi=None, clear=False, **kw):
    """Make figure `num` (an int, or a str label) current, creating it if needed."""
    global _current
    _prune()
    if isinstance(num, Figure):
        if clear:
            num.clear()
        _current = num
        return num
    key = num
    if key is not None and key in _figs:
        fig = _figs[key]
    else:
        if key is None:
            key = max((k for k in _figs if isinstance(k, int)), default=0) + 1
        title = kw.pop("title", key if isinstance(key, str) else f"Figure {key}")
        fig = Figure(figsize=figsize, dpi=dpi, num=key, title=title, **kw)
        fig._interactive = isinteractive
        _figs[key] = fig
    if clear:
        fig.clear()
    _current = fig
    return fig


def gcf():
    _prune()
    return _current if _current is not None else figure()


def gca():
    return gcf().gca()


def sca(ax):
    """Make `ax` (and its figure) current."""
    global _current
    ax.figure.sca(ax)
    _current = ax.figure


def subplot(*args, **kw):
    ax = gcf().add_subplot(*args, **kw)
    sca(ax)
    return ax


def indicate_inset(bounds, inset_ax, **kw):
    """Connect a data rectangle on the current axes to a Cartesian inset."""
    return gca().indicate_inset(bounds, inset_ax, **kw)


def indicate_inset_zoom(inset_ax, **kw):
    """Show a Cartesian inset's live limits on the current axes."""
    return gca().indicate_inset_zoom(inset_ax, **kw)


def inset_axes(bounds, *, projection=None, polar=False, **kw):
    """Add an inset to the current axes in parent data frame fractions and make it current."""
    return gca().inset_axes(bounds, projection=projection, polar=polar, **kw)


def axes(projection=None, polar=False):
    return subplot(1, 1, 1, projection=projection, polar=polar)


def subplot2grid(shape, loc, rowspan=1, colspan=1, fig=None, **kw):
    """Select a zero-based row and column with optional positive spans."""
    rows, cols = shape
    grid = GridSpec(rows, cols)
    row, col = map(operator.index, loc)
    rowspan, colspan = operator.index(rowspan), operator.index(colspan)
    if (min(row, col) < 0 or min(rowspan, colspan) < 1 or
            row + rowspan > grid.nrows or col + colspan > grid.ncols):
        raise ValueError('subplot2grid(): rectangle outside the grid')
    spec = grid[row:row + rowspan, col:col + colspan]
    ax = (gcf() if fig is None else fig).add_subplot(spec, **kw)
    sca(ax)
    return ax


_SUBPLOTS_KW = ("sharex", "sharey", "squeeze", "subplot_kw", "width_ratios", "height_ratios", "gridspec_kw")


def subplot_mosaic(mosaic, *, sharex=False, sharey=False, width_ratios=None, height_ratios=None,
                   subplot_kw=None, per_subplot_kw=None, gridspec_kw=None, empty_sentinel='.', **kw):
    """Return a figure and a label-to-axes dictionary for a string or nested array."""
    # Compile before figure() can register a new figure or clear an existing one.
    opts = _grid_options(width_ratios, height_ratios, gridspec_kw)
    plan = _mosaic(mosaic, empty_sentinel, opts, subplot_kw, per_subplot_kw)
    sharex, sharey = bool(sharex), bool(sharey)
    # An incompatible existing grid must not change the current figure either.
    _prune()
    num = kw.get('num')
    target = num if isinstance(num, Figure) else _figs.get(num)
    reuse = target is not None and not kw.get('clear')
    prepared = Figure._prepare_mosaic(target.axes if reuse else (), plan, sharex, sharey)
    if reuse:
        axes = target._add_mosaic(*prepared)
        return figure(target), axes
    fig = figure(**kw)
    return fig, fig._add_mosaic(*prepared)


def subplots(nrows=1, ncols=1, *, figsize=None, dpi=None, num=None, **kw):
    """As matplotlib: what `subplots` does not own (facecolor=, ...) goes to `figure()`,
    and is ignored when `num` names a figure that exists."""
    own = {k: kw.pop(k) for k in _SUBPLOTS_KW if k in kw}
    _prune()
    target = num if isinstance(num, Figure) else _figs.get(num)
    reuse = target is not None and not kw.get('clear')
    plan = Figure._subplots_plan(target.axes if reuse else (), nrows, ncols, **own)
    if reuse:
        axes = target._add_subplots(*plan)
        return figure(target), axes
    fig = figure(num=num, figsize=figsize, dpi=dpi, **kw)
    return fig, fig._add_subplots(*plan)


def close(fig=None):
    """Close the current figure, `fig` (a Figure, number or label) or "all"."""
    global _current
    if fig == "all":
        targets = list(_figs.values())
    elif fig is None:
        targets = [_current] if _current is not None else []
    elif isinstance(fig, Figure):
        targets = [fig]
    else:
        targets = [_figs[fig]] if fig in _figs else []
    for f in targets:
        f.core.close()
        for k, v in list(_figs.items()):
            if v is f:
                del _figs[k]
        if f is _current:
            _current = None


def delaxes(ax=None):
    """Detach an axes (the current one by default) from the current figure."""
    _prune()
    fig = _current  # gcf() and gca() would create a figure or a subplot.
    if ax is None:
        if fig is None or not fig.axes:
            return
        ax = fig.axes[-1]
    if fig is None:
        raise ValueError("delaxes(): no current figure")
    fig.delaxes(ax)


def clf():
    """Clear the current figure, including its grid, without closing it."""
    gcf().clear()


def cla():
    gca().cla()


def get_fignums():
    return sorted(k for k in _figs if isinstance(k, int))


# --- plotting on the current axes ------------------------------------------------------

def line(*args, **kw):
    """matplotlib's plot(), named after sextant's line(); plot is an alias."""
    return gca().line(*args, **kw)


plot = line


def scatter(*args, **kw):
    return gca().scatter(*args, **kw)


def bar(*args, **kw):
    return gca().bar(*args, **kw)


def broken_barh(*args, **kw):
    return gca().broken_barh(*args, **kw)


def grouped_bar(*args, **kw):
    return gca().grouped_bar(*args, **kw)


def bar_label(*args, **kw):
    return gca().bar_label(*args, **kw)


def pie_label(*args, **kw):
    return gca().pie_label(*args, **kw)


def pie(*args, **kw):
    return gca().pie(*args, **kw)


def polar(*args, **kw):
    """plot() on the current axes, a polar one made first if the figure has none."""
    fig = gcf()
    if not fig.axes:
        axes(projection="polar")
    ax = gca()
    if not isinstance(ax, PolarAxes):
        raise ValueError("polar(): the current axes is not polar")
    return ax.plot(*args, **kw)


def _polar_gca(name):
    ax = gca()
    if not isinstance(ax, PolarAxes):
        raise RuntimeError(f"{name}() is only defined for polar axes")
    return ax


def thetagrids(angles, labels=None, fmt=None, **kw):
    """The current polar axes' spokes at `angles` (degrees)."""
    _polar_gca("thetagrids").set_thetagrids(angles, labels, fmt, **kw)


def rgrids(radii, labels=None, angle=None, fmt=None, **kw):
    """The current polar axes' rings at `radii`, the labels along `angle` (degrees)."""
    _polar_gca("rgrids").set_rgrids(radii, labels, angle, fmt, **kw)


def barh(*args, **kw):
    return gca().barh(*args, **kw)


def boxplot(x, **kwargs):
    """Box-and-whisker plots on the current axes; see Axes.boxplot."""
    return gca().boxplot(x, **kwargs)


# As for @_takes_visible, keep the adapter's extra visible= out of the
# matplotlib signature. Here it goes into the derived call before drawing.
_box_sig = inspect.signature(Axes.boxplot)
_box_params = [p for p in _box_sig.parameters.values() if p.name != 'visible']
Axes.boxplot.__signature__ = _box_sig.replace(parameters=_box_params)
boxplot.__signature__ = _box_sig.replace(parameters=_box_params[1:])


def violinplot(dataset, *args, **kwargs):
    """Violin plots on the current axes; see Axes.violinplot."""
    return gca().violinplot(dataset, *args, **kwargs)


_violin_sig = inspect.signature(Axes.violinplot)
_violin_params = [p for p in _violin_sig.parameters.values() if p.name not in ('visible', 'zorder')]
Axes.violinplot.__signature__ = _violin_sig.replace(parameters=_violin_params)
violinplot.__signature__ = _violin_sig.replace(parameters=_violin_params[1:])


def hist(*args, **kw):
    return gca().hist(*args, **kw)


def ecdf(x, weights=None, *, complementary=False, orientation="vertical", compress=False, **kw):
    return gca().ecdf(x, weights, complementary=complementary, orientation=orientation, compress=compress, **kw)


def step(*args, **kw):
    return gca().step(*args, **kw)


def hlines(*args, **kwargs):
    return gca().hlines(*args, **kwargs)


def vlines(*args, **kwargs):
    return gca().vlines(*args, **kwargs)


def stem(*args, **kwargs):
    return gca().stem(*args, **kwargs)


def stairs(*args, **kwargs):
    return gca().stairs(*args, **kwargs)


def eventplot(*args, **kwargs):
    return gca().eventplot(*args, **kwargs)


# Forward only supplied arguments so that data= never resolves a default.
for _plot in (hlines, vlines, stem, stairs, eventplot):
    _sig = inspect.signature(getattr(Axes, _plot.__name__))
    _plot.__signature__ = _sig.replace(parameters=list(_sig.parameters.values())[1:])


def triplot(*args, **kwargs):
    return gca().triplot(*args, **kwargs)


def axhline(*args, **kw):
    return gca().axhline(*args, **kw)


def axline(*args, **kw):
    return gca().axline(*args, **kw)


def axvline(*args, **kw):
    return gca().axvline(*args, **kw)


def axhspan(*args, **kw):
    return gca().axhspan(*args, **kw)


def axvspan(*args, **kw):
    return gca().axvspan(*args, **kw)


def fill(*args, data=None, **kwargs):
    return gca().fill(*args, data=data, **kwargs)


def arrow(x, y, dx, dy, **kwargs):
    return gca().arrow(x, y, dx, dy, **kwargs)


def fill_between(*args, **kw):
    return gca().fill_between(*args, **kw)


def fill_betweenx(*args, **kw):
    return gca().fill_betweenx(*args, **kw)


def stackplot(*args, **kw):
    return gca().stackplot(*args, **kw)


def quiver(*args, **kw):
    return gca().quiver(*args, **kw)


def errorbar(*args, **kw):
    return gca().errorbar(*args, **kw)


def imshow(*args, **kw):
    return gca().imshow(*args, **kw)


def matshow(A, fignum=None, **kwargs):
    """Show a matrix in a new, proportioned figure; 0 uses the current axes."""
    global _current
    if fignum == 0:
        return gca().matshow(A, **kwargs)
    a = _matrix(A)
    exists = isinstance(fignum, Figure) or fignum_exists(fignum)
    previous = _current
    fig = figure(fignum, figsize=None if exists else figaspect(a))
    try:
        return fig.gca()._matrix_image(a, kwargs, spy=False)
    except Exception:
        if not exists:
            close(fig)
        _current = previous
        raise


def spy(Z, *, precision=0, marker=None, markersize=None, aspect='equal', origin='upper', **kwargs):
    return gca().spy(Z, precision=precision, marker=marker, markersize=markersize, aspect=aspect,
                     origin=origin, **kwargs)


def pcolor(*args, shading=None, alpha=None, norm=None, cmap=None, vmin=None, vmax=None,
           colorizer=None, data=None, **kwargs):
    return gca().pcolor(*args, shading=shading, alpha=alpha, norm=norm, cmap=cmap, vmin=vmin, vmax=vmax,
                        colorizer=colorizer, data=data, **kwargs)


def pcolormesh(*args, **kw):
    return gca().pcolormesh(*args, **kw)


def tripcolor(*args, **kw):
    return gca().tripcolor(*args, **kw)


def hexbin(*args, **kwargs):
    """Count points in hexagons on the current axes; see Axes.hexbin."""
    return gca().hexbin(*args, **kwargs)


# Forward only supplied keywords (an explicit reduce_C_function is unsupported).
_hex_sig = inspect.signature(Axes.hexbin)
hexbin.__signature__ = _hex_sig.replace(parameters=list(_hex_sig.parameters.values())[1:])


def hist2d(*args, **kw):
    return gca().hist2d(*args, **kw)


def contour(*args, **kw):
    return gca().contour(*args, **kw)


def contourf(*args, **kw):
    return gca().contourf(*args, **kw)


def clabel(*args, **kw):
    return gca().clabel(*args, **kw)


def text(x, y, s, *args, **kw):
    return gca().text(x, y, s, *args, **kw)


def annotate(text, xy, *args, **kw):
    return gca().annotate(text, xy, *args, **kw)


def title(label, **kw):
    return gca().set_title(label, **kw)


def xlabel(label, **kw):
    return gca().set_xlabel(label, **kw)


def ylabel(label, **kw):
    return gca().set_ylabel(label, **kw)


def xlim(*args, **kw):
    ax = gca()
    return ax.get_xlim() if not args and not kw else ax.set_xlim(*args, **kw)


def ylim(*args, **kw):
    ax = gca()
    return ax.get_ylim() if not args and not kw else ax.set_ylim(*args, **kw)


def autoscale(enable=True, axis="both", tight=None):
    return gca().autoscale(enable, axis, tight)


def margins(*margins, x=None, y=None, tight=True):
    return gca().margins(*margins, x=x, y=y, tight=tight)


def locator_params(axis="both", tight=None, **kw):
    return gca().locator_params(axis, tight=tight, **kw)


def xticks(ticks=None, labels=None, **kw):
    ax = gca()
    if ticks is None and labels is None:
        if "rotation" in kw:
            ax.tick_params(axis="x", which="minor" if kw.get("minor") else "major", rotation=kw["rotation"])
        ticks = ax._owner("x")._xticks  # a twin's shared axis is its host's
        return None if ticks is None else ticks.copy()
    if ticks is None:
        raise TypeError("xticks(): labels need ticks")
    ax.set_xticks(ticks, labels, **kw)


def yticks(ticks=None, labels=None, **kw):
    ax = gca()
    if ticks is None and labels is None:
        if "rotation" in kw:
            ax.tick_params(axis="y", which="minor" if kw.get("minor") else "major", rotation=kw["rotation"])
        ticks = ax._owner("y")._yticks  # a twin's shared axis is its host's
        return None if ticks is None else ticks.copy()
    if ticks is None:
        raise TypeError("yticks(): labels need ticks")
    ax.set_yticks(ticks, labels, **kw)


def xscale(value, **kw):
    gca().set_xscale(value, **kw)


def yscale(value, **kw):
    gca().set_yscale(value, **kw)


def semilogx(*args, **kw):
    return gca().semilogx(*args, **kw)


def semilogy(*args, **kw):
    return gca().semilogy(*args, **kw)


def loglog(*args, **kw):
    return gca().loglog(*args, **kw)


def minorticks_on():
    gca().minorticks_on()


def minorticks_off():
    gca().minorticks_off()


def tick_params(axis="both", **kw):
    gca().tick_params(axis, **kw)


def axis(arg=None, /, **kw):
    return gca().axis(arg, **kw)


def twinx(ax=None):
    """A twin of `ax` (default: the current axes) sharing its x axis; it becomes current."""
    twin = (ax if ax is not None else gca()).twinx()
    sca(twin)
    return twin


def twiny(ax=None):
    twin = (ax if ax is not None else gca()).twiny()
    sca(twin)
    return twin


def grid(visible=None, **kw):
    gca().grid(visible, **kw)


def legend(*args, **kw):
    return gca().legend(*args, **kw)


def figimage(X, xo=0, yo=0, alpha=None, norm=None, cmap=None, vmin=None, vmax=None,
             origin=None, resize=False, **kw):
    """Place an unscaled pixel image on the current figure without creating axes."""
    return gcf().figimage(X, xo, yo, alpha, norm, cmap, vmin, vmax, origin, resize, **kw)


def figtext(x, y, s, fontdict=None, **kw):
    """Add text to the current figure in bottom-left figure fractions."""
    return gcf().text(x, y, s, fontdict, **kw)


def figlegend(*args, **kw):
    """Replace the independent legend for the current figure."""
    return gcf().legend(*args, **kw)


def colorbar(mappable=None, ax=None, **kw):
    fig = mappable.figure if mappable is not None else gcf()
    return fig.colorbar(mappable, ax=ax, **kw)


def suptitle(t, **kw):
    gcf().suptitle(t, **kw)


def savefig(*args, **kw):
    """Save the current figure. See Figure.savefig for PNG and SVG options."""
    return gcf().savefig(*args, **kw)


def connect(name, fn):
    return gcf().canvas.mpl_connect(name, fn)


def disconnect(cid):
    gcf().canvas.mpl_disconnect(cid)


# --- showing ------------------------------------------------------------------------

def _kernel_shell():
    ip = _interactive._ipython()
    return ip if ip is not None and type(ip).__name__ != "TerminalInteractiveShell" else None


def show(block=None):
    """Show every figure. Blocks until all their windows are closed, unless the
    session is interactive (then returns at once). In a Jupyter kernel: display
    the figures inline and close them."""
    if _kernel_shell() is not None:
        _flush_inline()
        return
    _prune()
    if block is None:
        block = not isinteractive()
    for fig in list(_figs.values()):
        if fig.core.is_open():
            fig._refresh()
        else:
            fig.show(block=False)
    if block:
        _sextant.run()
        _prune()


def pause(interval):
    """Show the figures without blocking, bring open windows up to date and run
    their events for `interval` seconds -- the animation loop's step."""
    for fig in list(_figs.values()):
        if not fig.core.is_open() and not fig._shown:
            fig.show(block=False)
        fig._refresh()
    pause_loop(interval)


def draw():
    gcf()._refresh()


# --- Jupyter -----------------------------------------------------------------------

_inline_registered = False


def _flush_inline(*_):
    """After a cell (or at show()): display every figure with something on it, as
    PNG, and close them all."""
    if not _figs:
        return
    from IPython.display import display

    for fig in list(_figs.values()):
        if fig.axes or fig.core.text_count() or fig.core.image_count():
            display(fig.core)
    close("all")


def _install_inline():
    global _inline_registered
    ip = _kernel_shell()
    if ip is not None and not _inline_registered:
        ip.events.register("post_execute", _flush_inline)
        _inline_registered = True


_install_inline()


# --- figure registry and layout calls ---------------------------------------------------

def fignum_exists(num):
    """Whether a figure with this number or label is open."""
    _prune()
    return num in _figs


def get_figlabels():
    """The labels of the open figures (the string ones), in creation order."""
    _prune()
    return [k for k in _figs if isinstance(k, str)]


def tight_layout(*args, **kw):
    """Accepted, no effect: sextant sizes decorations itself."""
    gcf().tight_layout(*args, **kw)


def subplots_adjust(*args, **kw):
    """Set relative wspace/hspace; outer margin arguments are ignored."""
    gcf().subplots_adjust(*args, **kw)


def figaspect(arg):
    """matplotlib's: (width, height) in inches for a height/width ratio or an array's shape,
    within 4x2 and 16x16 inches, on its default 4.8 inch height."""
    ratio = arg.shape[0] / arg.shape[1] if hasattr(arg, "shape") and not np.isscalar(arg) else arg
    if ratio <= 0:
        raise ValueError("figaspect(): the aspect ratio must be positive")
    lo, hi = np.array((4.0, 2.0)), np.array((16.0, 16.0))
    size = np.array((4.8 / ratio, 4.8))
    size /= min(1.0, *(size / lo))
    size /= max(1.0, *(size / hi))
    return np.clip(size, lo, hi)


# --- colormaps and the current image -------------------------------------------------------

colormaps = _cmaps.colormaps
cm = _cmaps.colormaps
get_cmap = _cmaps.get_cmap


def gci():
    """The current colormapped artist (the last imshow, scatter(c=), contourf, ... of the current figure)."""
    return gcf()._mappable


def sci(im):
    """Make `im` the current colormapped artist."""
    if im.axes not in im.figure.axes:
        raise ValueError("sci(): the axes was removed")
    im.figure._mappable = im


def set_cmap(cmap):
    """Use `cmap` (a name sextant has) for the current image and for colormapped calls from now on."""
    name = _cmaps.resolve(cmap)
    im = gci()
    if im is not None and hasattr(im, "set_cmap"):
        im.set_cmap(name)
    rcParams["image.cmap"] = str(name)


def clim(vmin=None, vmax=None):
    """Set the colour limits of the current image."""
    im = gci()
    if im is None or not hasattr(im, "set_clim"):
        raise RuntimeError("You must first define an image, e.g., with imshow")
    im.set_clim(vmin, vmax)


def _cmap_setter(name):
    def setter():
        set_cmap(name)
    setter.__name__ = setter.__qualname__ = name
    setter.__doc__ = f"Set the current image and default colormap to {name!r}, if registered."
    return setter


# Keep these discoverable even when the map itself hasn't been registered.
autumn = _cmap_setter('autumn')
bone = _cmap_setter('bone')
cool = _cmap_setter('cool')
copper = _cmap_setter('copper')
flag = _cmap_setter('flag')
gray = _cmap_setter('gray')
hot = _cmap_setter('hot')
hsv = _cmap_setter('hsv')
jet = _cmap_setter('jet')
pink = _cmap_setter('pink')
prism = _cmap_setter('prism')
spring = _cmap_setter('spring')
summer = _cmap_setter('summer')
winter = _cmap_setter('winter')
magma = _cmap_setter('magma')
inferno = _cmap_setter('inferno')
plasma = _cmap_setter('plasma')
viridis = _cmap_setter('viridis')
nipy_spectral = _cmap_setter('nipy_spectral')


def __getattr__(name):
    # Additional maps in the registry also work by name.
    if not name.startswith("_") and name in _cmaps.colormaps and not name.endswith("_r"):
        return _cmap_setter(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# --- rcParams --------------------------------------------------------------------------------

rcParams = _rc.rcParams
rcParamsDefault = _rc.rcParamsDefault
rc = _rc.rc
rcdefaults = _rc.rcdefaults
rc_context = _rc.rc_context


# --- setp, getp, findobj -----------------------------------------------------------------

def _objs(obj):
    return list(obj) if isinstance(obj, (list, tuple, np.ndarray)) else [obj]


def setp(obj, *args, **kw):
    """setp(obj, color='r'), setp(obj, 'color', 'r') or setp(obj, {'color': 'r'}): set_<name> on `obj`
    (an artist or a list of them). Returns what the setters returned."""
    if len(args) == 1 and isinstance(args[0], dict):
        kw = {**args[0], **kw}
    elif args:
        if len(args) % 2:
            raise TypeError("setp(): name/value pairs")
        kw = {**dict(zip(args[::2], args[1::2], strict=True)), **kw}
    if not kw:
        raise TypeError("setp(): nothing to set (sextant does not list the properties)")
    out = []
    for o in _objs(obj):
        for name, value in kw.items():
            setter = getattr(o, f"set_{name}", None)
            if setter is None:
                raise AttributeError(f"setp(): {type(o).__name__} has no set_{name}")
            out.append(setter(value))
    return out


def getp(obj, property=None):
    """getp(obj, 'color') is obj.get_color(); without a name, a dict of every get_* that takes no argument."""
    if property is not None:
        getter = getattr(obj, f"get_{property}", None)
        if getter is None:
            raise AttributeError(f"getp(): {type(obj).__name__} has no get_{property}")
        return getter()
    out = {}
    for name in dir(obj):
        if name.startswith("get_") and callable(getattr(obj, name)):
            try:
                out[name[4:]] = getattr(obj, name)()
            except (TypeError, RuntimeError, NotImplementedError):
                pass
    return out


def findobj(o=None, match=None, include_self=True):
    """The artists under `o` (default the current figure), `o` first: all of them, those that are an
    instance of the class `match`, or those for which the callable `match(artist)` is true."""
    if o is None:
        o = gcf()
    if match is None:
        def test(a):
            return True
    elif isinstance(match, type):
        def test(a):
            return isinstance(a, match)
    elif callable(match):
        test = match
    else:
        raise TypeError("findobj(): match is a class or a callable")
    out, seen = [], set()

    def walk(a, top):
        if id(a) in seen:
            return
        seen.add(id(a))
        if (include_self or not top) and test(a):
            out.append(a)
        for child in a.get_children() if hasattr(a, "get_children") else ():
            walk(child, False)

    walk(o, True)
    return out
