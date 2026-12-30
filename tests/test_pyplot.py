"""sextant.pyplot and the matplotlib-shaped adapters (sextant/_mpl.py)."""

import base64
import inspect
import io
import math
import re
import struct
import sys
import textwrap
import types
import warnings
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import sextant
import sextant.pyplot as plt
from _subproc import run_python
from sextant import _mpl

window = pytest.mark.window


@pytest.fixture(autouse=True)
def fresh_state():
    plt.close("all")
    plt.ioff()
    yield
    plt.close("all")
    plt.ioff()


def test_migration_page_covers_public_functions():
    root = Path(__file__).resolve().parents[1]
    if not (root / "doc").is_dir():
        pytest.skip("needs a sextant_py checkout")
    page = (root / "doc/pyplot_migration.md").read_text(encoding="utf-8")
    rows = set(re.findall(r"^\| `plt\.(\w+)\([^`]*\)` \|", page, re.MULTILINE))
    # Include aliases and functions accessible by name but not by star import.
    public = {name for name, obj in vars(plt).items() if not name.startswith("_") and inspect.isfunction(obj)}
    assert not public - rows


def png_size(data):
    return struct.unpack(">II", data[16:24])


def color_of(entry):
    return tuple(round(c, 3) for c in entry[2]["color"])


def hexrgba(h):
    return tuple(round(c, 3) for c in _mpl._hex(h))


# --- colours and format strings ------------------------------------------------------

@pytest.mark.parametrize("spec, want", [
    ("C1", "#ff7f0e"), ("C13", "#d62728"), ("tab:red", "#d62728"), ("r", "#ff0000"),
    ("#abc", "#aabbcc"), ("#11223344", "#11223344"),
])
def test_to_rgba(spec, want):
    assert tuple(round(c, 3) for c in _mpl.to_rgba(spec)) == hexrgba(want)


def test_to_rgba_other_forms():
    assert _mpl.to_rgba("0.5") == (0.5, 0.5, 0.5, 1.0)
    assert _mpl.to_rgba((1, 0, 0)) == (1.0, 0.0, 0.0, 1.0)
    assert _mpl.to_rgba("r", alpha=0.3) == (1.0, 0.0, 0.0, 0.3)
    assert _mpl.to_rgba("none")[3] == 0.0
    assert tuple(round(c, 3) for c in _mpl.to_rgba("Green")) == hexrgba("#008000")  # matplotlib's green
    assert _mpl.to_rgba("gray", alpha=0.5)[3] == 0.5
    with pytest.raises(ValueError):
        _mpl.to_rgba((1, 0))


def test_unlisted_names_reach_sextant():
    if "matplotlib" in sys.modules or _has_matplotlib():
        pytest.skip("matplotlib resolves every name")
    assert _mpl.to_rgba("rebeccapurple") == "rebeccapurple"  # through, for sextant to refuse
    with pytest.raises(TypeError, match="expected a color"):
        plt.plot([0, 1], color="rebeccapurple")


def _has_matplotlib():
    try:
        import matplotlib  # noqa: F401
        return True
    except ImportError:
        return False


@pytest.mark.parametrize("fmt, want", [
    ("r--o", ("--", "o", "r")), ("C3:", (":", None, "C3")), (".", (None, ".", None)),
    ("-.k", ("-.", None, "k")), ("", (None, None, None)),
])
def test_parse_fmt(fmt, want):
    assert _mpl.parse_fmt(fmt) == want


def test_parse_fmt_rejects_unknown():
    with pytest.raises(ValueError, match="unrecognized character 'q'"):
        _mpl.parse_fmt("rq")


# --- plot ------------------------------------------------------------------------------

def test_plot_forms():
    lines = plt.plot([3.0, 4.0, 5.0])
    ax = plt.gca()
    assert len(lines) == 1 and isinstance(lines[0], _mpl.Line2D)
    np.testing.assert_array_equal(ax.core.line_data(0).x, [0, 1, 2])
    plt.plot([0, 1], [0, 1], "r", [0, 1], [1, 0], "g--")
    y2 = np.arange(6.0).reshape(3, 2)
    assert len(plt.plot([0, 1, 2], y2)) == 2
    assert ax.core.line_count() == 5


def test_plot_is_an_alias_of_line():
    assert plt.plot is plt.line
    assert _mpl.Axes.plot is _mpl.Axes.line and _mpl.Axes3D.plot is _mpl.Axes3D.line
    plt.line([0, 1], [1, 0], "r--")
    plt.gca().line([0, 1])
    assert plt.gca().core.line_count() == 2
    a3 = plt.figure().add_subplot(projection="3d")
    a3.line([0, 1], [0, 1], [0, 1])
    assert a3.core.line3d_count() == 1


def test_markers_only_and_line_with_markers():
    ax = plt.gca()
    h = ax.plot([0, 1, 2], [1, 2, 3], "ro")[0]
    assert ax.core.line_count() == 0 and ax.core.scatter_count() == 1 and h._kind == "scatter"
    h2 = ax.plot([0, 1, 2], [1, 2, 3], "b-s", markersize=4)[0]
    assert ax.core.line_count() == 1 and ax.core.scatter_count() == 2
    assert ax._log[-1][2]["size"] == pytest.approx(4 * _mpl.PT)
    h2.set_ydata([5, 6, 7])
    np.testing.assert_array_equal(ax.core.line_data(0).y, [5, 6, 7])
    np.testing.assert_array_equal(ax.core.scatter_data(1).y, [5, 6, 7])  # the markers follow


def test_color_cycles():
    ax = plt.gca()
    a = ax.plot([0, 1])[0]
    b = ax.plot([0, 1])[0]
    s = ax.scatter([0], [0])
    assert color_of(a._entry) == hexrgba("#1f77b4") and color_of(b._entry) == hexrgba("#ff7f0e")
    assert color_of(s._entry) == hexrgba("#1f77b4")  # patches cycle on their own


def test_kwarg_aliases_and_passthrough():
    ax = plt.gca()
    h = ax.plot([0, 1], [0, 1], c="k", lw=3, ls=":", label="x", zorder=5, loop=True)[0]
    kw = h._entry[2]
    assert kw["linestyle"] == "dotted" and kw["linewidth"] == pytest.approx(3 * _mpl.PT)
    assert kw["name"] == "x" and kw["loop"] is True  # sextant's own options pass through
    with pytest.raises(TypeError, match="drawstyle"):
        ax.plot([0, 1], drawstyle="wavy")


def test_line_setters_rebuild_everything():
    ax = plt.gca()
    h = ax.plot([0, 1, 2], [0, 1, 0])[0]
    ax.set_title("kept")
    ax.set_xlim(-1, 3)
    h.set_ydata([2, 2, 2])
    h.set_color("red")
    assert ax.core.title() == "kept" and ax.core.xlim() == (-1.0, 3.0)
    np.testing.assert_array_equal(ax.core.line_data(0).y, [2, 2, 2])  # the update survived the replay
    assert color_of(h._entry) == (1.0, 0.0, 0.0, 1.0)


def test_legend():
    ax = plt.gca()
    ax.plot([0, 1], label="a")
    ax.plot([1, 0])
    ax.legend(loc="upper left")
    assert ax.get_legend().opts == {"anchor": "inside_tl"}
    ax.legend(["first", "second"])
    names = [e[2].get("name") for e in ax._log if e[0] == "line"]
    assert names[0] == 'a' and not names[1]
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ['first', 'second']
    ax.legend(loc=3)
    assert ax.get_legend().opts['anchor'] == 'inside_bl'


# --- scatter, bar, hist, errorbar -------------------------------------------------------

def test_scatter_colormapped():
    ax = plt.gca()
    sc = ax.scatter([0, 1, 2], [0, 1, 2], c=[5.0, 7.0, 9.0], cmap="plasma", s=36)
    assert ax.core.scatter_z_count() == 1
    kw = sc._entry[2]
    assert (kw["vmin"], kw["vmax"]) == (5.0, 9.0) and kw["cmap"] == "plasma"
    assert kw["size"] == pytest.approx(6 * _mpl.PT)  # s is points^2
    sc.set_offsets([[1, 1], [2, 2], [3, 3]])
    np.testing.assert_array_equal(ax.core.scatter_z_data(0).x, [1, 2, 3])
    with pytest.raises(ValueError, match="one value per point"):
        ax.scatter([0, 1], [0, 1], s=[10, 20, 30])


def test_bar_width_errors_and_tick_labels():
    ax = plt.gca()
    b = ax.bar([0, 2, 4], [1, 2, 3], width=1.6, yerr=[0.1, 0.2, 0.3], capsize=4, tick_label=["a", "b", "c"])
    kw = b._entry[2]
    assert kw["width"] == pytest.approx(0.8)  # data units -> fraction of the spacing
    assert kw["errorbar"]["capsize"] == pytest.approx(4 * _mpl.PT)
    assert b._entry[2]["linewidth"] == 0.0  # no edge by default, as matplotlib
    assert ax._log[-1][0] == "set_xticks"
    np.testing.assert_array_equal(b.datavalues, [1, 2, 3])
    n = len(ax._log)
    with pytest.raises(ValueError, match="2 tick_label for 3"):
        ax.bar([0, 1, 2], [1, 2, 3], tick_label=["a", "b"])
    assert len(ax._log) == n  # no bars left behind
    ax.bar([0, 1, 2], [1, 2, 3], tick_label=["a"])
    assert [t.get_text() for t in ax.get_xticklabels()] == ["a", "a", "a"]


def test_hist_returns_numpys_counts():
    data = np.random.default_rng(0).normal(size=300)
    n, bins, bars = plt.hist(data, bins=12, density=True)
    n2, bins2 = np.histogram(data, bins=12, density=True)
    np.testing.assert_allclose(n, n2)
    np.testing.assert_allclose(bins, bins2)
    np.testing.assert_allclose(plt.gca().core.bar_data(0).height, n)
    n, _, _ = plt.hist(data, bins=5, cumulative=True)
    assert n[-1] == len(data)


@pytest.mark.parametrize("cumulative, expected", [(False, [0.25, 0.25, 0.25]), (True, [0.25, 0.75, 1])])
def test_hist_unequal_weighted_density_and_replay(cumulative, expected):
    # matplotlib 3.11.2; the weight paired with NaN must be skipped too.
    ax = plt.gca()
    x, w = np.array([0, 1, 2, np.nan, 4, 5]), np.array([2., 3, 1, 40, 2, 9])
    bins = np.array([0., 1, 3, 4])
    n, edges, b = ax.hist(x, bins, weights=w, density=True, cumulative=cumulative, rwidth=0.5,
                          bottom=[1, 2, 3], yerr=[0.1, 0.2, 0.3], edgecolor="k", label="test")
    assert b._entry[0] == "hist" and b.get_label() == "test"
    np.testing.assert_array_equal(n, expected)
    np.testing.assert_array_equal(edges, [0, 1, 3, 4])
    np.testing.assert_array_equal(b.datavalues, n)
    x[:] = w[:] = bins[:] = n[:] = edges[:] = 42
    b.set_label("renamed")
    np.testing.assert_array_equal(b.datavalues, expected)
    h = np.array([5., 6, 7])
    b.set_heights(h)
    h[:] = -1
    b.set_label("edited")
    d = ax.core.bar_data(0)
    np.testing.assert_array_equal(d.height, [5, 6, 7])
    np.testing.assert_array_equal(d.x, [0.5, 2, 3.5])
    np.testing.assert_array_equal(d.widths, [0.5, 1, 0.5])
    np.testing.assert_array_equal(d.bottom, [1, 2, 3])
    np.testing.assert_array_equal(ax.core.bar_errorbar(0).y_cap_lo, [0.1, 0.2, 0.3])


@pytest.mark.parametrize("x, kw, expected, bounds", [
    ([], {"bins": 2}, [0, 0], [0, 0.5, 1]),
    ([2, np.nan, 2], {"bins": 2}, [0, 2], [1.5, 2, 2.5]),
    ([0, 1, 1, 2, 3, 4], {"bins": "auto"}, [1, 2, 1, 2], [0, 1, 2, 3, 4]),
    ([1, 2, 2, 3], {"bins": 2, "range": (0, 4), "cumulative": -1}, [4, 3], [0, 2, 4]),
])
def test_hist_bin_rules_and_empty_bars(x, kw, expected, bounds):
    ax = plt.gca()
    n, edges, bars = plt.hist(x, **kw)
    assert bars._entry[0] == "hist"
    np.testing.assert_array_equal(n, expected)
    np.testing.assert_array_equal(edges, bounds)
    bars.set_label("replay")
    assert ax.core.bar_count() == 1
    d = ax.core.bar_data(0)
    np.testing.assert_array_equal(d.height, n)
    assert (d.widths is None) == isinstance(kw["bins"], int)


@pytest.mark.parametrize("data, weights, cumulative, expected", [
    ([], None, False, [np.nan, np.nan]),
    ([5], None, True, [np.nan, np.nan]),
    ([0, 1], [1, -1], False, [np.inf, -np.inf]),
    ([0, 1], [1, -1], True, [np.inf, np.nan]),
    ([0, 1], [1, 3], -1, [1, 0.75]),
])
def test_hist_density_zero_mass_and_reverse(data, weights, cumulative, expected):
    n, _, b = plt.hist(data, bins=[0, 0.5, 2], weights=weights, cumulative=cumulative, density=True)
    np.testing.assert_array_equal(n, expected)
    b.set_label("replay")
    np.testing.assert_array_equal(b.datavalues, expected)


def test_hist_one_bin_edit_retains_absolute_thickness():
    ax = plt.gca()
    _, _, b = ax.hist([1, 2], 1, range=(0, 6), rwidth=0.5)
    assert ax.core.bar_options(0)["width"] == 3
    b.set_heights([4])
    b.set_label("edited")
    assert ax.core.bar_options(0)["width"] == 3
    np.testing.assert_array_equal(b.datavalues, [4])


def test_hist_bad_inputs_do_not_add_bars():
    ax = plt.gca()
    for kw in (dict(weights=[1]), dict(yerr=[1, 2, 3]), dict(bins=[0, 1, 1]), dict(bins=0)):
        with pytest.raises(ValueError):
            ax.hist([1, 2], **kw)
    assert ax.core.bar_count() == 0


def test_hist_zero_mass_after_binning_divides_by_zero():
    _, ax = plt.subplots()
    n, _, _ = ax.hist([0, 4, 2], bins=3, range=(0, 6), weights=[-1, .9, .1], density=True)
    np.testing.assert_array_equal(n, [-np.inf, np.inf, np.inf])
    # The core adds these to 0 in the sample's order.
    n, _, _ = ax.hist([.1, .3, .2], bins=[0, 1], weights=[1e16, 1, -1e16], density=True)
    np.testing.assert_array_equal(n, [np.nan])


def test_reverse_density_survives_weights_whose_sum_overflows():
    n, _, _ = plt.hist([.25, 1.25], bins=[0, 1, 2], weights=[1e308, 1e308], density=True, cumulative=-1)
    np.testing.assert_allclose(n, [1, .5])


def test_hist_rejects_edges_and_other_error_bars_before_drawing():
    _, ax = plt.subplots()
    with pytest.raises(TypeError, match="bins="):
        ax.hist([1, 2], bins=2, edges=[0, 3])
    with pytest.raises(TypeError, match="ErrorBar"):
        ax.hist([1, 2], bins=2, err=sextant.ErrorBar3D(z_cap_lo=[1, 1]))
    assert ax.core.bar_count() == 0


def test_marked_line_is_one_handle_and_markers_alone_keep_the_legend():
    _, ax = plt.subplots()
    line = ax.ecdf([1, 2], marker="o", linestyle="none", label="p")
    assert ax.get_legend_handles_labels() == ([line], ["p"])
    assert ax.get_children().count(line) == 1

    def key():
        o = ax.core.scatter_options(0)
        return o["show_legend"], o["name"]
    assert key() == (True, "p")
    line.set_label("q")
    assert key() == (True, "q")
    line.set_linestyle("-")
    assert key() == (False, "")
    line.set_linestyle("none")
    assert key() == (True, "q")


def test_markers_alone_take_one_legend_label_and_keep_other_objects():
    _, ax = plt.subplots()
    ax.core.line([1, 2])
    line = ax.ecdf([1, 2], marker="o", linestyle="none")
    assert ax.core.line_count() == 2 and len(line.get_xdata()) == 3
    ax.plot([1, 2])
    ax.legend(["CDF", "line"])
    assert not ax.core.scatter_options(0)['name'] and not ax.core.line_options(-1)['name']
    assert '>CDF<' in ax.figure.core.render_svg()[0]
    line.set_linestyle('-')
    assert not ax.core.line_options(0)['name'] and ax.core.line_options(0)['show_legend']
    assert '>CDF<' in ax.figure.core.render_svg()[0]
    ax.ecdf([1, 2], marker="o", linestyle="none", label="p", show_legend=False)
    assert not ax.core.scatter_options(-1)["show_legend"] and not ax.core.line_options(-1)["show_legend"]


def test_ecdf_names_and_failed_calls():
    _, ax = plt.subplots()
    for kw in (dict(marker="invalid"), dict(weights=[1, -1])):
        with pytest.raises((TypeError, ValueError)):
            ax.ecdf([1, 2], **kw)
    with pytest.raises(TypeError, match="marker"):
        ax.plot([1, 2], marker="invalid", linestyle="-")
    assert ax.core.line_count() == ax.core.scatter_count() == 0
    line = ax.ecdf([1, 2], marker="o", linestyle="none", name="CDF")  # the failed calls took no colour
    assert line.get_color() == plt.subplots()[1].plot([1, 2])[0].get_color()
    assert ax.core.scatter_options(0)["name"] == "CDF"
    line.set_linestyle("-")
    assert ax.core.line_options(0)["name"] == "CDF"


def test_ecdf_compress_survives_weights_whose_sum_overflows():
    line = plt.ecdf([1, 1, 2], weights=[1e308] * 3, compress=True)
    np.testing.assert_allclose(line.get_ydata(), [0, 2 / 3, 1])


def test_hist_takes_an_error_bar_with_empty_ends():
    _, ax = plt.subplots()
    ax.hist([1, 2], bins=2, err=sextant.ErrorBar(x_cap_lo=[], y_cap_lo=[.1, .2]))
    np.testing.assert_array_equal(ax.core.bar_errorbar(0).y_cap_lo, [.1, .2])


def test_line_set_data_after_the_core_was_resized():
    _, ax = plt.subplots()
    line = ax.errorbar([0, 1], [1, 2], yerr=[.1, .2])
    ax.core.set_line_data(0, [0, 1, 2], [1, 2, 3])
    line.set_data([0, 1, 2], [3, 2, 1])
    line.set_color("red")
    np.testing.assert_array_equal(line.get_ydata(), [3, 2, 1])


def test_reverse_density_under_raising_numpy_errors_keeps_its_record():
    _, ax = plt.subplots()
    with np.errstate(all="raise"):
        ax.hist([0, 1], bins=[0, .5, 2], weights=[1e-300, 1e100], density=True, cumulative=-1)
    ax.set_title("t")
    ax._rebuild()
    assert ax.core.bar_count() == 1


def test_a_failed_series_keeps_the_colours_of_the_drawn_ones():
    _, ax = plt.subplots()
    with pytest.raises(ValueError):
        ax.plot([0, 1], [1, 2], [0], [2, 3])
    assert ax.core.line_count() == 1
    line, = ax.plot([3, 4])
    assert _mpl.to_rgba(line.get_color()) == _mpl.to_rgba("C1")


def test_hist_ticks_sit_on_the_bars_of_small_integer_edges():
    _, ax = plt.subplots()
    ax.hist([0], bins=np.array([-100, 100], dtype=np.int8), tick_label=["middle"])
    np.testing.assert_array_equal(ax.get_xticks(), [0])


def test_ecdf_drawstyle_moves_the_markers_with_the_line():
    _, ax = plt.subplots()
    line = ax.ecdf([1, 2], marker="o", hint_labels=["a", "b", "c"])
    ax.core.set_line_data(0, [10, 20], [0, 1])
    line.set_drawstyle("steps-mid")
    np.testing.assert_array_equal(ax.core.line_data(0).x, [10, 20])
    np.testing.assert_array_equal(ax.core.scatter_data(0).x, [10, 20])


def test_no_stroke_in_capitals_gives_the_markers_the_legend_key():
    _, ax = plt.subplots()
    line = ax.ecdf([1, 2], marker="o", linestyle="NONE", label="CDF")
    assert ax.core.scatter_options(0)["name"] == "CDF" and ax.core.scatter_options(0)["show_legend"]
    line.set_linestyle("-")
    line.set_linestyle("None")
    assert ax.core.scatter_options(0)["show_legend"]


def test_a_marked_line_is_filed_once():
    _, ax = plt.subplots()
    line = ax.ecdf([1, 2], marker="o")
    dots, = ax.plot([1, 2], "o")
    assert ax.lines == (line,) and ax.collections == (dots,)


def test_errorbar_set_data_drops_the_errors_on_a_new_length():
    _, ax = plt.subplots()
    line = ax.errorbar([0, 1], [1, 2], yerr=[.1, .2], marker="o", linestyle="-")
    line.set_data([0, 1, 2], [1, 2, 3])
    line.set_color("red")
    np.testing.assert_array_equal(line.get_xdata(), [0, 1, 2])


def test_line_set_data_updates_the_markers_before_the_refresh(monkeypatch):
    _, ax = plt.subplots()
    line = ax.ecdf([1, 2], marker="o")
    seen = []
    monkeypatch.setattr(ax.figure, "_changed", lambda: seen.append(ax.core.scatter_data(0).y.tolist()))
    line.set_data([1, 2], [0, 5])
    assert seen == [[0, 5]]


def test_line_set_data_drops_hint_labels_on_a_new_length():
    _, ax = plt.subplots()
    labels = ["a", "b", "c"]
    line = ax.ecdf([1, 2], hint_labels=labels)
    labels[0] = "changed"
    with pytest.raises(ValueError, match="same length"):
        line.set_data([1, 2], [1])
    line.set_data([1, 2, 3], [0, 1, 1])
    line.set_color("red")
    assert ax.core.line_options(0)["hint_labels"] == ["a", "b", "c"]
    line.set_data([1, 2], [0, 1])
    line.set_color("blue")
    assert ax.core.line_options(0)["hint_labels"] == []


def test_polar_pyplot_does_not_offer_a_wrapping_histogram():
    ax = plt.subplot(projection="polar")
    with pytest.raises(AttributeError, match="hist"):
        plt.hist([0, 2 * np.pi])
    assert ax.core.bar_count() == 0


@pytest.mark.parametrize("complementary, xs, ys, style", [
    (False, [1, 1, 2, 3, 3], [0, 0.25, 0.5, 0.625, 1], "steps-post"),
    (True, [1, 2, 3, 3, 3], [1, 0.75, 0.5, 0.375, 0], "steps-pre"),
])
def test_ecdf_line_and_replay(complementary, xs, ys, style):
    ax = plt.gca()
    x, w = np.array([3., 1, 3, 2]), np.array([1., 2, 3, 2])
    line = plt.ecdf(x, w, complementary=complementary, label="p", marker="o", lw=2, ls="--")
    assert isinstance(line, _mpl.Line2D) and line._entry[0] == "ecdf"
    assert line.get_drawstyle() == style and line.get_label() == "p"
    np.testing.assert_array_equal(line.get_data(), [xs, ys])
    np.testing.assert_array_equal(ax.core.scatter_data(0).y, ys)
    x[:] = w[:] = 0
    line.set_color("red")
    np.testing.assert_array_equal(line.get_data(), [xs, ys])
    y = np.array([0., 1])
    line.set_data([1, 4], y)
    y[:] = 5
    line.set_linewidth(3)
    np.testing.assert_array_equal(line.get_data(), [[1, 4], [0, 1]])
    np.testing.assert_array_equal(ax.core.scatter_data(0).y, [0, 1])
    assert ax.core.line_options(0)["drawstyle"] == style.replace("-", "_")


def test_ecdf_compress_sums_mass_at_ties():
    ax = plt.gca()
    line = ax.ecdf([3, 1, 3, 2], [1, 2, 3, 2], compress=True)
    np.testing.assert_array_equal(line.get_data(), [[1, 1, 2, 3], [0, 0.25, 0.5, 1]])
    line.set_drawstyle("steps-mid")
    assert ax.core.line_options(0)["drawstyle"] == "steps_mid"
    other = ax.ecdf([2, 1, 1, 1], compress=True, complementary=True)
    np.testing.assert_array_equal(other.get_data(), [[1, 2, 2], [1, 0.25, 0]])


def test_ecdf_rejects_bad_samples_and_unsupported_keywords():
    ax = plt.gca()
    for x in ([1, np.nan], np.ma.array([1, 2], mask=[False, True]), []):
        with pytest.raises(ValueError):
            ax.ecdf(x)
    with pytest.raises(ValueError, match="weights"):
        ax.ecdf([1, 2], [1], compress=True)
    with pytest.raises(ValueError, match="orientation"):
        ax.ecdf([1, 2], orientation="horizontal")
    for key in ("drawstyle", "ds", "bogus"):
        with pytest.raises(TypeError, match=key):
            ax.ecdf([1, 2], **{key: "steps-mid"})
    assert ax.core.line_count() == 0


def test_errorbar_forms():
    ax = plt.gca()
    ax.errorbar([0, 1, 2], [1, 2, 3], yerr=0.5)
    assert ax.core.line_count() == 1
    ax.errorbar([0, 1, 2], [1, 2, 3], yerr=[[0.1, 0.1, 0.1], [0.3, 0.3, 0.3]], fmt="o")
    assert ax.core.scatter_count() == 1
    h = ax.errorbar([0, 1, 2], [1, 2, 3], xerr=0.2, fmt="none")
    assert h._entry[2]["linestyle"] == "none"
    assert ax._log[0][2]["errorbar"]["capsize"] == 0.0  # matplotlib's default


# --- images --------------------------------------------------------------------------

def test_imshow_like_matplotlib():
    ax = plt.gca()
    im = ax.imshow(np.arange(12.0).reshape(3, 4))
    assert ax.core.ylim() == (2.5, -0.5)  # row 0 at the top, y pointing down
    assert ax.core.xlim() == (-0.5, 3.5)
    kw = im._entry[2]
    assert (kw["vmin"], kw["vmax"]) == (0.0, 11.0)
    im.set_data(np.zeros((3, 4)))
    assert ax.core.heatmap_data(0).data.sum() == 0
    with pytest.raises(ValueError, match="rows, cols"):
        ax.imshow(np.zeros((2, 2, 5)))


@pytest.mark.parametrize("shape", [(3, 4), (3, 4, 3)])
def test_imshow_respects_frozen_limits_and_replay(shape):
    ax = plt.gca()
    line, = ax.plot([0, 10], [-1, 8])
    ax.autoscale(False)
    frozen = ax.get_xlim(), ax.get_ylim()
    ax.imshow(np.zeros(shape))
    assert (ax.get_xlim(), ax.get_ylim()) == frozen
    line.remove()
    assert (ax.get_xlim(), ax.get_ylim()) == frozen
    ax.autoscale(axis="y")
    ax.imshow(np.zeros(shape))
    assert ax.get_xlim() == frozen[0]
    assert ax.get_ylim() == (2.5, -0.5)


def test_imshow_after_inversion_preserves_the_freeze_mode():
    ax = plt.gca()
    ax.invert_yaxis()
    ax.imshow(np.zeros((10, 10)))
    assert ax.get_ylim() == (9.5, -0.5)
    ax.autoscale(False, axis="y")
    ax.invert_yaxis()
    ax.imshow(np.zeros((3, 3)))
    assert ax.get_ylim() == (-0.5, 9.5)


def test_imshow_shared_y_distinguishes_image_limits_from_user_limits():
    _, (a, b) = plt.subplots(1, 2, sharey=True)
    a.imshow(np.zeros((2, 3)))
    b.imshow(np.zeros((4, 3)))
    assert a.get_ylim() == (3.5, -0.5)
    a.autoscale(False, axis="y")
    b.imshow(np.zeros((6, 3)))
    assert b.get_ylim() == (3.5, -0.5)
    a.set_ylim(10, 1)
    b.imshow(np.zeros((2, 3)))
    assert a.get_ylim() == (10, 1)
    b.autoscale(axis="y")
    a.imshow(np.zeros((3, 3)))
    assert b.get_ylim() == (2.5, -0.5)


def test_imshow_rgb():
    ax = plt.gca()
    im = ax.imshow(np.full((3, 4, 3), 255, dtype=np.uint8))
    assert ax.core.heatmap_data(0).data.shape == (4, 3, 3)
    assert ax.core.heatmap_data(0).data.max() == 1.0
    im.set_data(np.zeros((3, 4, 3)))
    assert ax.core.heatmap_data(0).data.sum() == 0
    ax.imshow(np.random.rand(2, 2, 4))  # RGBA


@pytest.mark.parametrize("kind", ["scalar", "rgb", "even", "uneven"])
def test_image_layout_on_read_update_and_replay(kind):
    ax = plt.gca()
    z = np.arange(6.0).reshape(2, 3)
    if kind == "rgb":
        z = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
    if kind == "uneven":
        im = ax.pcolormesh([0, 1, 4, 6], [0, 1, 3], z)
    elif kind == "even":
        im = ax.pcolormesh(z)
    else:
        im = ax.imshow(z)
    expected = z / 255 if kind == "rgb" else z
    np.testing.assert_allclose(im.get_array(), expected)
    np.testing.assert_allclose(ax.core.heatmap_data(0).data, expected.swapaxes(0, 1))
    im.set_data(z[::-1])
    np.testing.assert_allclose(im.get_array(), expected[::-1])
    ax.plot([1, 2])[0].remove()  # replay the image's original core call with the new data
    np.testing.assert_allclose(im.get_array(), expected[::-1])
    np.testing.assert_allclose(ax.core.heatmap_data(0).data, expected[::-1].swapaxes(0, 1))


def test_image_hints_follow_pixels():
    ax = plt.gca()
    z = np.arange(6.0).reshape(2, 3)
    ax.imshow(z, hint_labels=list("abcdef"))
    ax.pcolormesh([0, 1, 2, 4], [0, 1, 2], z, hint_labels=list("abcdef"))
    for i in (0, 1):
        assert ax.core.heatmap_options(i)["hint_labels"] == list("adbecf")
    ax.imshow(z, hint_labels=["a", "b"])
    assert ax.core.heatmap_options(2)["hint_labels"] == ["a", "", "b"]


def test_image_resize_drops_hints_on_replay():
    ax = plt.gca()
    im = ax.imshow(np.zeros((2, 3)), hint_labels=list("abcdef"))
    im.set_data(np.ones((2, 3)))
    im.set_cmap("plasma")
    assert ax.core.heatmap_options(0)["hint_labels"] == list("adbecf")
    im.set_data(np.ones((3, 2)))  # same cell count, different grid
    assert ax.core.heatmap_options(0)["hint_labels"] == []
    im.set_cmap("viridis")
    assert ax.core.heatmap_options(0)["hint_labels"] == []


@pytest.mark.parametrize("channels", [3, 4])
def test_imshow_set_data_reapplies_alpha(channels):
    ax = plt.gca()
    im = ax.imshow(np.zeros((2, 3, channels)), alpha=0.5)
    pixels = np.full((2, 3, channels), 255, dtype=np.uint8)
    if channels == 4:
        pixels[1, 0, 3] = 102
    im.set_data(pixels)
    expected = np.ones((2, 3, 4))
    expected[..., 3] = 0.5
    if channels == 4:
        expected[1, 0, 3] = 0.2
    np.testing.assert_allclose(im.get_array(), expected)
    ax.plot([1, 2])[0].remove()  # replay must not multiply alpha again
    np.testing.assert_allclose(im.get_array(), expected)


def test_imshow_set_data_rejects_incompatible_alpha_shape():
    im = plt.imshow(np.ones((2, 3, 4)), alpha=np.full((2, 3), 0.5))
    with pytest.raises(ValueError):
        im.set_data(np.ones((3, 2, 4)))
    np.testing.assert_array_equal(im.get_array()[..., 3], np.full((2, 3), 0.5))


def test_image_set_data_after_core_resize_drops_hints():
    ax = plt.gca()
    im = ax.imshow(np.zeros((2, 3)), hint_labels=list("abcdef"))
    d = ax.core.heatmap_data(0)  # a resize the record does not see, as a Data panel edit
    d.data = np.zeros((3, 3))
    ax.core.set_heatmap_data(0, d)
    im.set_data(np.ones((3, 3)))  # matches the core grid, not the labelled one
    im.set_cmap("plasma")
    assert ax.core.heatmap_options(0)["hint_labels"] == []


def test_image_set_data_record_owns_its_data():
    ax = plt.gca()
    im = ax.imshow(np.zeros((2, 3)))
    a = np.ones((2, 3))
    im.set_data(a)
    a[:] = 7.0
    im.set_cmap("plasma")  # replays the record
    np.testing.assert_array_equal(im.get_array(), np.ones((2, 3)))


def test_imshow_rgb_bytes_stay_bytes_in_the_record():
    ax = plt.gca()
    pixels = np.full((2, 3, 3), 255, dtype=np.uint8)
    im = ax.imshow(pixels)
    im.set_data(pixels)
    assert im._entry[1][0].dtype == np.uint8
    np.testing.assert_allclose(im.get_array(), np.ones((2, 3, 3)))


def test_imshow_rgb_record_owns_its_pixels():
    ax = plt.gca()
    pixels = np.full((2, 3, 3), 255, dtype=np.uint8)
    im = ax.imshow(pixels)
    pixels[:] = 0
    ax.plot([1, 2])[0].remove()  # replays the record
    np.testing.assert_allclose(im.get_array(), np.ones((2, 3, 3)))


def test_pyplot_grid_errors_name_the_image_layout():
    ax = plt.gca()
    z = np.arange(6.0).reshape(3, 2)
    with pytest.raises(ValueError, match=r"len\(y\).*len\(x\)"):
        ax.contour(range(3), range(2), z)
    with pytest.raises(ValueError, match="rows, cols"):
        ax.pcolormesh([0, 1, 2, 4], [0, 1, 2], z)


def test_imshow_extent_and_lower_origin():
    ax = plt.gca()
    im = ax.imshow(np.ones((2, 2)), origin="lower", extent=(0, 4, 10, 20))
    assert im.get_extent() == (0.0, 4.0, 10.0, 20.0)
    assert ax.core.ylim()[0] < ax.core.ylim()[1]


def test_imshow_draws_y_ticks():
    """The inverted axis once had no tick labels (sextant generate_ticks, lo > hi)."""
    fig = plt.figure(figsize=(3, 3))
    plt.imshow(np.arange(100.0).reshape(10, 10))
    img = fig.core.render_rgba()
    left = img[:, :35, :3]
    assert int((left.max(axis=2) < 100).sum()) > 40


def test_heatmaps_keep_labels_but_have_no_legend_key():
    _, ax = plt.subplots()
    image = ax.imshow([[0, 1]], label='image')
    mesh = ax.pcolor([[0, 1]], label='mesh')
    bins = ax.hexbin([1, 2], [3, 4], gridsize=2, label='bins')
    line, = ax.plot([0, 1], label='line')
    ax.legend(['series'])
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ['series']
    assert ax.get_legend_handles_labels() == ([line], ['line'])
    assert ax.core.line_options(0)['name'] == 'line'
    assert [a.get_label() for a in (image, mesh, bins)] == ['image', 'mesh', 'bins']
    assert ax.images == (image,) and ax.collections == (mesh, bins)
    assert ax.get_children()[:4] == [image, mesh, bins, line]


def test_pcolor_owns_norm_limits():
    from sextant.colors import Normalize

    _, ax = plt.subplots()
    lo, hi = np.array(-1.), np.array(4.)
    mesh = ax.pcolor([[0, 1]], norm=Normalize(lo, hi))
    lo[...] = -6
    hi[...] = 9
    mesh.set_cmap('hot')
    opts = ax.core.heatmap_options(0)
    assert (opts['vmin'], opts['vmax']) == (-1, 4)


def test_pcolor_mesh_replay_pick_and_removal():
    fig, ax = plt.subplots()
    x = np.array([0., 1., 3., 6.])
    z = np.ma.array([[1., 2., np.inf], [4., 5., 6.]], mask=[[0, 1, 0], [0, 0, 0]])
    mesh = plt.pcolor(x, iter([4, 5, 6]), z, cmap='plasma', label='cells', zorder=1.5)
    assert ax.collections == (mesh,) and not ax.images and plt.gci() is mesh
    x[:] = z[:] = -1
    mesh.set_cmap('hot')
    d = ax.core.heatmap_data(0)
    np.testing.assert_equal(d.x_edges, [0, 1, 3, 6])
    np.testing.assert_equal(d.data.T, [[1, np.nan, np.nan], [4, 5, 6]])
    pick = twin_event(fig, ax, pick_kind=sextant.PickKind.HEATMAP, pick_object=ax.core.last_object(),
                      pick_row=1, pick_col=1, pick_rows=3, pick_cols=2, pick_index=3)
    assert pick.artist is mesh and list(pick.ind) == [4]
    mesh.set_array(np.arange(6))
    mesh.set_visible(False)
    mesh.set_zorder(3)
    mesh.set_label('new')
    assert not ax.core.heatmap_visible(0) and mesh.get_zorder() == 3
    np.testing.assert_equal(mesh.get_array(), np.arange(6).reshape(2, 3))
    mesh.remove()
    assert plt.gci() is None and not ax.collections
    with pytest.raises(ValueError):
        mesh.set_cmap('gray')


def test_pcolor_nearest_and_data():
    _, ax = plt.subplots()
    im = ax.pcolor('x', 'y', 'z', data=dict(x=[0, 2, 6], y=[1, 3], z=np.ones((2, 3))), shading='nearest')
    assert im.get_extent() == (-1, 8, 0, 4)
    np.testing.assert_equal(ax.core.heatmap_data(0).x_edges, [-1, 1, 4, 8])
    assert ax.pcolor([[1, 2], [3, 4]], shading='nearest').get_extent() == (-.5, 1.5, -.5, 1.5)


def test_field_inputs_converted_once_and_detached():
    class Once:
        def __init__(self):
            self.a = np.array([[0., 1], [1, 0]])
            self.called = False

        def __array__(self, dtype=None, copy=None):
            assert not self.called
            self.called = True
            return self.a

    for show in (plt.matshow, plt.spy, plt.pcolor):
        data = Once()
        image = show(data)
        data.a[:] = 3
        image.axes._rebuild()
        np.testing.assert_equal(image.get_array(), [[0, 1], [1, 0]])


def test_pcolor_broadcast_grid_and_masked_edges():
    _, ax = plt.subplots()
    z = [[0, 1], [1, 0]]
    im = ax.pcolor([[0, 1, 4]], [[0], [2], [3]], z)
    assert im.get_extent() == (0, 4, 0, 3)
    with pytest.raises(ValueError):
        ax.pcolor([0, 1, 2], np.ma.array([0, 1, 2], mask=[0, 1, 0]), z)
    assert ax.core.heatmap_count() == 1 and plt.gci() is im


def test_matrix_limits_do_not_freeze_later_images():
    ax = plt.gca()
    ax.spy([[1]], marker='o', origin='lower')
    ax.matshow(np.ones((4, 2)))
    assert ax.get_ylim() == (3.5, -0.5)
    ax.matshow(np.ones((2, 2)), origin='lower')
    assert ax.get_ylim() == (-0.5, 1.5)
    ax.imshow(np.ones((3, 2)))
    assert ax.get_ylim() == (2.5, -0.5)


def test_matshow_figures_ticks_and_replay():
    old, ax = plt.subplots()
    z = np.arange(40.).reshape(2, 20)
    im = plt.matshow(z, fignum=0)
    assert im.axes is ax and im is plt.gci() and ax.images == (im,)
    assert ax.get_ylim() == (1.5, -.5) and ax.get_aspect() == 1
    np.testing.assert_equal(ax.get_xticks(), [0, 5, 10, 15])
    np.testing.assert_equal(ax.get_yticks(), [0, 1])
    assert ax._style['xaxis_y'] == 'high'
    z[:] = 0
    im.set_clim(0, 45)
    np.testing.assert_equal(ax.core.heatmap_data(0).data.T, np.arange(40.).reshape(2, 20))
    im2 = plt.matshow(iter([[1, 2, 3], [4, 5, 6]]))
    assert im2.figure is not old and im2.figure is plt.gcf() and im2 is plt.gci()
    np.testing.assert_allclose(im2.figure.get_size_inches(), [7.2, 4.8])
    assert plt.matshow([[1]], 12).figure is plt.figure(12)
    assert plt.matshow([[1]], 12).figure is plt.figure(12)
    before = plt.get_fignums()
    with pytest.raises((TypeError, ValueError)):
        plt.matshow([[1]], cmap='bad_map')
    assert plt.get_fignums() == before and plt.gcf() is plt.figure(12)


@pytest.mark.parametrize('mode', ['matshow', 'spy', 'markers'])
@pytest.mark.parametrize('case', ['log', 'twin', 'shared'])
def test_matrix_refusal_leaves_axes_untouched(case, mode):
    _, ax = plt.subplots()
    if case == 'twin':
        ax = ax.twinx()
    elif case == 'shared':
        ax.set_adjustable('datalim')
        ax.twinx()
        ax.twiny()
    else:
        ax.set_yscale('log')
    old = ax.scatter([1, 2], [3, 4], c=[0, 1])
    ax.set_xlim(1, 5)
    ax.set_ylim(2, 6)
    ax.set_xticks([2, 4])
    ax.set_yticks([3, 5])
    before = (len(ax._log), ax._line_cycle, ax._patch_cycle, ax.core.last_object())
    with pytest.raises(ValueError):
        if mode == 'markers':
            ax.spy([[1, 0]], marker='s')
        else:
            getattr(ax, mode)([[1, 0]])
    assert not ax.core.heatmap_count() and not ax.core.scatter_count()
    assert ax.get_xlim() == (1, 5) and ax.get_ylim() == (2, 6)
    np.testing.assert_equal(ax.get_xticks(), [2, 4])
    np.testing.assert_equal(ax.get_yticks(), [3, 5])
    assert ax.get_aspect() == 'auto' and plt.gci() is old
    assert (len(ax._log), ax._line_cycle, ax._patch_cycle, ax.core.last_object()) == before


@pytest.mark.parametrize('name, kw', [('matshow', {}), ('matshow', {'origin': 'lower'}),
                                    ('spy', {}), ('spy', {'marker': 's'})])
def test_matrix_top_labels_refuse_twiny_before_drawing(name, kw):
    _, ax = plt.subplots()
    ax.twiny()
    before = len(ax._log)
    with pytest.raises(ValueError, match='twiny'):
        getattr(ax, name)([[1, 0]], **kw)
    assert len(ax._log) == before and plt.gci() is None
    assert not ax.core.heatmap_count() and not ax.core.scatter_count()
    ax.spy([[1, 0]], origin='lower')  # labels at the bottom still work
    assert ax.core.heatmap_count() == 1


def test_spy_marker_refuses_log_x_before_drawing():
    _, ax = plt.subplots()
    ax.set_xscale('log')
    with pytest.raises(ValueError):
        ax.spy([[1]], marker='o', origin='lower')
    assert not ax.core.scatter_count() and not ax.lines


def test_matshow_failure_keeps_supplied_figure():
    target, ax = plt.subplots(num=8)
    old = ax.plot([1, 2])[0]
    current = plt.figure()
    with pytest.raises(ValueError):
        plt.matshow([[1]], fignum=target, interpolation='bicubic')
    assert plt.gcf() is current and plt.fignum_exists(8)
    assert plt.figure(8) is target and target.gca().lines == (old,)


@pytest.mark.parametrize('name', ['matshow', 'spy', 'pcolor'])
def test_field_contour_sizes_are_owned(name):
    _, ax = plt.subplots()
    width, size = np.array(2.), np.array(12.)
    im = getattr(ax, name)([[0, 1]], contours=[.5], contour_linewidth=width, contour_fontsize=size)
    width[...] = size[...] = 9
    im.set_cmap('gray')
    opts = ax.core.heatmap_options(0)
    assert opts['contour_linewidth'] == 2 and opts['contour_fontsize'] == 12


def test_spy_image_and_markers():
    fig, ax = plt.subplots()
    a = np.array([[0., -1, .1], [0, 0, 2]])
    im = plt.spy(a, precision=.1)
    assert im is plt.gci() and ax.core.heatmap_options(0)['cmap'] == 'gray_r'
    np.testing.assert_equal(ax.core.heatmap_data(0).data.T, [[0, 1, 0], [0, 0, 1]])
    assert ax.get_ylim() == (1.5, -.5) and ax.get_aspect() == 1
    marks = plt.spy(a, precision=.1, marker='s', markersize=8, aspect='auto', origin='lower',
                    label='dots', zorder=3.25)
    assert ax.lines == (marks,) and plt.gci() is im and ax.get_aspect() == 'auto'
    assert ax.get_ylim() == (-.5, 1.5) and ax._style['xaxis_y'] == 'low'
    a[:] = 0
    im.remove()
    np.testing.assert_equal(marks.get_data(), [[1, 2], [0, 1]])
    np.testing.assert_equal(ax.core.scatter_data(0).x, [1, 2])
    assert ax.core.scatter_options(0)['size'] == pytest.approx(8 * _mpl.PT)
    assert not ax._line_cycle and marks.get_zorder() == 3.25
    pick = twin_event(fig, ax, pick_kind=sextant.PickKind.SCATTER, pick_object=ax.core.last_object(), pick_index=1)
    assert pick.artist is marks and list(pick.ind) == [1]
    marks.set_data([2], [0])
    marks.set_visible(False)
    ax._rebuild()
    assert not ax.core.scatter_visible(0)
    ax.cla()
    with pytest.raises(ValueError):
        marks.set_color('red')


@pytest.mark.parametrize('name', ['spy', 'matshow'])
def test_matrix_origin_and_owned_updates(name):
    _, ax = plt.subplots()
    show = getattr(ax, name)
    show([[1, 0], [1, 2]])
    im = show([[0, 2], [3, 4]], origin='lower', visible=False)
    assert ax.get_ylim() == (-.5, 1.5) and not im.get_visible()
    im.set_visible(True)
    a = np.ma.array([[1, 0], [1, 1]], mask=[[0, 0], [1, 0]])
    im.set_data(a)
    a[:] = 2
    ax._rebuild()
    np.testing.assert_equal(im.get_array(), [[1, 0], [np.nan, 1]])


def test_spy_signature_and_complex_magnitudes():
    _, ax = plt.subplots()
    for spy in (plt.spy, ax.spy):
        with pytest.raises(TypeError):
            spy([[1]], 0)
    im = plt.spy([[1j, 3+4j], [np.nan, np.inf]], precision=4)
    np.testing.assert_equal(im.get_array(), [[0, 1], [0, 0]])


def test_spy_sparse_and_empty():
    _, ax = plt.subplots()
    coo = types.SimpleNamespace(row=np.array([1, 0]), col=np.array([0, 2]), data=np.array([0, 2]), shape=(2, 3))
    obj = types.SimpleNamespace(tocoo=lambda: coo, shape=coo.shape)
    m = ax.spy(obj, precision='present')
    np.testing.assert_equal(m.get_data(), [[0, 2], [1, 0]])
    m.remove()
    ranks = ax._zorders._values.copy()  # remove keeps the previous rank as a gap
    empty = ax.spy(obj, precision=2, zorder=42)
    assert ax._zorders._values == ranks and not ax.core.scatter_count()
    with pytest.raises((ValueError, TypeError)):
        empty.set_color('bad_color')
    empty.set_data([0], [1])
    assert ax.core.scatter_count() == 1


@pytest.mark.parametrize('call', [
    lambda a: a.pcolor([[1]], edgecolors='red'), lambda a: a.pcolor([[1]], shading='gouraud'),
    lambda a: a.pcolor([0, 1], [0, 1], [[1]], shading='nearest'),
    lambda a: a.matshow([[1]], aspect=-1), lambda a: a.matshow([[1]], interpolation='bicubic'),
    lambda a: a.spy([[1]], marker='s', linestyle='--'), lambda a: a.spy([[1]], interpolation='nearest'),
    lambda a: a.fill([1, 2, 3], [1, 2, 3], [1, 2], [1, 2]),
    lambda a: a.fill([1, 2, 3], [1, 2, 3], [1, 2, 3], [1, 2, 3], 'badcolor'),
    lambda a: a.fill([1, 2, 3], hatch='/'), lambda a: a.arrow(0, 0, 1, 2, hatch='/'),
    lambda a: a.fill([1, 2, 3], [1, 2, 0], [1, 2, 3], np.ma.array([0, 2, 0], mask=[0, 1, 0])),
    lambda a: a.pcolor([[1]], alpha=.5), lambda a: a.pcolor([[1]], colorizer=object()),
    lambda a: a.spy([[1]], origin='side'), lambda a: a.matshow([[1]], extent=(0, 4, 0, 2)),
    lambda a: a.arrow(0, 0, 1, 2, shape='unknown'),
])
def test_field_and_polygon_errors_are_atomic(call):
    _, ax = plt.subplots()
    with pytest.raises((TypeError, ValueError, NotImplementedError)):
        call(ax)
    assert not ax._log and not ax._artists and not ax._zorders._values
    assert not ax._patch_cycle and not ax._line_cycle and plt.gci() is None
    assert not ax.core.shape_poly_count() and not ax.core.heatmap_count() and not ax.core.scatter_count()


@pytest.mark.parametrize('name', ['matshow', 'spy', 'pcolor'])
def test_field_setter_validation_and_stale_handles(name):
    _, ax = plt.subplots()
    im = getattr(ax, name)([[1, 0], [0, 1]])
    oid = ax.core.last_object()
    with pytest.raises((TypeError, ValueError)):
        im.set_cmap('bad_map')
    assert ax.core.last_object() == oid
    ax._rebuild()
    np.testing.assert_equal(im.get_array(), np.eye(2))
    ax.cla()
    with pytest.raises(ValueError):
        im.set_data(np.eye(2))


def test_pcolormesh():
    ax = plt.gca()
    ax.pcolormesh(np.ones((2, 3)))
    assert ax.core.heatmap_data(0).xrange == (0.0, 3.0)
    ax.pcolormesh([0, 1, 2], [0, 10], np.ones((2, 3)))  # centres
    assert ax.core.heatmap_data(1).xrange == (-0.5, 2.5)
    ax.pcolormesh([0, 1, 5, 6], [0, 1], np.ones((1, 3)))  # uneven: a rectilinear mesh
    d = ax.core.heatmap_data(2)
    assert list(d.x_edges) == [0, 1, 5, 6]


def test_norm_on_colormapped_calls():
    from sextant import colors
    ax = plt.gca()
    z = np.linspace(1, 100, 20).reshape(4, 5)
    ax.imshow(z, norm=colors.LogNorm())
    assert ax.core.heatmap_data(0) is not None
    ax.scatter([1, 2, 3], [1, 2, 3], c=[1, 10, 100], norm=colors.LogNorm(1, 100))
    ax.quiver([0, 1], [0, 1], [1, 1], [1, 1], [1, 5], norm="log")
    ax.imshow(z, norm=colors.TwoSlopeNorm(50, 1, 100))
    ax.imshow(z, norm=colors.BoundaryNorm([1, 10, 50, 100], 3))
    assert colors.resolve_norm("log")[0] is not None


def test_hexbin_lattices_and_replay():
    fig, ax = plt.subplots()
    x = np.array([0, 0, 0.5, 1, 1.5, 2, 2, 2])
    y = np.array([0, 0, 0.5, 1, 0.5, 0, 1, 0])
    extent = np.array([0, 2, 0, 1])
    h = plt.hexbin(x, y, gridsize=(2, 1), extent=extent, bins="LOG", label="N", visible=False)
    assert isinstance(h, _mpl.TriMesh) and plt.gci() is h
    assert ax.collections == (h,) and not ax.images and not h.get_visible()
    assert ax.core.heatmap_tri_options(0)["norm"].kind == "log"
    x[:] = y[:] = extent[:] = 99
    h.set_visible(True)
    fig.colorbar(h)
    # matplotlib 3.11.2: both lattices, including the empty bins and x padding.
    np.testing.assert_array_equal(h.get_array(), [2, 0, 0, 1, 2, 1, 1, 1])
    np.testing.assert_allclose(h.get_offsets(), [[-2e-9, 0], [-2e-9, 1], [1, 0], [1, 1],
                                                 [2.000000002, 0], [2.000000002, 1],
                                                 [0.499999999, 0.5], [1.500000001, 0.5]], rtol=1e-14)
    assert ax.core.heatmap_tri_options(0)["colorbar"]


def test_hexbin_masks_and_singular_ranges():
    _, ax = plt.subplots()
    x = np.ma.array([7, 7, 7, 9, 10, 11], mask=[0, 0, 0, 1, 0, 0])
    y = np.ma.array([0, 0, 0, 5, np.nan, 6], mask=[0, 0, 0, 0, 0, 1])
    h = ax.hexbin("x", "y", data={"x": x, "y": y}, gridsize=3, mincnt=1)
    np.testing.assert_array_equal(h.get_array(), [3])
    np.testing.assert_allclose(h.get_offsets(), [[7, 0]], atol=1e-15)
    d = ax.core.heatmap_tri_data(0)
    assert d.x[0] == pytest.approx(7 + 0.7 / 3)
    assert d.y[2] == pytest.approx(0.2 / 3)
    a = np.array([-120, 0, 120], dtype=np.int8)
    h = ax.hexbin(a, a, gridsize=4, mincnt=1, edgecolors="NONE", linewidths=3)
    np.testing.assert_allclose(h.get_offsets(), [[-120.00000024, -120], [0, 0], [120.00000024, 120]], atol=1e-13)
    np.testing.assert_array_equal(h.get_array(), [1, 1, 1])


def test_hexbin_set_array_keeps_current_mesh_and_colour_limits():
    from sextant.colors import TwoSlopeNorm

    fig, ax = plt.subplots()
    h = ax.hexbin([0, 1], [0, 1], gridsize=2, mincnt=1, norm=TwoSlopeNorm(5), vmax=3,
                  edgecolors="red", linewidths=0, zorder=1.25)
    d = ax.core.heatmap_tri_data(0)
    d.x += 10
    ax.core.set_heatmap_tri_data(0, d)
    h.set_cmap("gray")  # a style setter must not undo the core edit
    a = np.array([3.5, 4.5])
    h.set_array(a)
    a[:] = 50
    with pytest.raises(ValueError):
        h.set_array([0])
    h.set_cmap("MaGmA")
    opts = ax.core.heatmap_tri_options(0)
    assert (opts["vmin"], opts["vmax"], opts["cmap"]) == (7, 3, "magma")
    h.set_clim((0, 8))
    fig.colorbar(h)
    assert ax.core.heatmap_tri_options(0)["vmax"] == 8
    assert h.get_zorder() == 1.25
    np.testing.assert_allclose(h.get_offsets(), [[10, 0], [11, 1]], atol=1e-14)
    np.testing.assert_array_equal(h.get_array(), [3.5, 4.5])
    mesh = ax.core.heatmap_tri_data(0)
    np.testing.assert_array_equal(mesh.values, np.repeat([3.5, 4.5], 6))
    np.testing.assert_array_equal(mesh.tri, d.tri)
    ax.core.set_heatmap_tri_data(0, [0, 1, 0], [0, 0, 1], [1, 2, 3])
    with pytest.raises(ValueError):
        h.set_data([1, 2])
    assert len(ax.core.heatmap_tri_data(0).values) == 3


@pytest.mark.parametrize("threshold", [1, 2])
def test_hexbin_owns_core_threshold_and_rejected_setters_keep_replay_valid(threshold):
    fig, ax = plt.subplots()
    cmin = np.array(float(threshold))
    h = ax.hexbin([1], [1], gridsize=2, cmin=cmin, bins="log")
    cmin[...] = 3 - threshold
    with pytest.raises(ValueError):
        h.set_clim(-1, 2)
    with pytest.raises((TypeError, ValueError)):
        h.set_cmap("not-a-map")
    fig.colorbar(h)
    assert ax.core.heatmap_tri_count() == int(threshold == 1)
    np.testing.assert_array_equal(h.get_array(), [1] if threshold == 1 else [])


def test_hexbin_all_filtered_is_an_empty_collection_not_another_artists_mesh():
    fig, ax = plt.subplots()
    first = ax.hexbin([1], [1], mincnt=1, gridsize=2)
    empty = ax.hexbin([], [], mincnt=1, gridsize=2, visible=False)
    last = ax.hexbin([2, 2], [3, 3], mincnt=2, gridsize=2)
    assert ax.core.heatmap_tri_count() == 2 and ax.collections == (first, empty, last)
    empty.set_zorder(9)
    empty.set_array([])
    assert first.get_visible() and not empty.get_visible()
    assert empty.get_array().shape == (0,) and empty.get_offsets().shape == (0, 2)
    fig.colorbar(last)
    first.remove()
    assert ax.collections == (empty, last)
    empty.remove()
    assert ax.collections == (last,) and ax.core.heatmap_tri_count() == 1
    np.testing.assert_array_equal(last.get_array(), [2])


@pytest.mark.parametrize("kw", [dict(C=[1]), dict(reduce_C_function=np.mean), dict(reduce_C_function=sum),
                                dict(bins=4), dict(bins=[1, 2]), dict(xscale="log"), dict(yscale="LOG"),
                                dict(gridsize=1), dict(gridsize=(2, 0)), dict(marginals=True), dict(edgecolors="k"),
                                dict(xbins=2), dict(ybins=0), dict(xrange=(0, 1)), dict(yrange=(0, 1)),
                                dict(mincnt=1, cmin=1), dict(alpha=0.5), dict(colorizer=object()), dict(extent=(1, 0, 0, 1)), dict(bogus=1)])
def test_hexbin_refusals_leave_no_artist_or_colour(kw):
    _, ax = plt.subplots()
    with pytest.raises((TypeError, ValueError)):
        plt.hexbin([0], [1], **kw)
    with pytest.raises(ValueError):
        ax.hexbin([0], [0, 1])
    assert not ax.collections and ax.core.heatmap_tri_count() == 0 and plt.gci() is None
    assert color_of(ax.plot([1])[0]._entry) == hexrgba(_mpl.TAB10[0])
    assert color_of(ax.bar([0], [1])._entry) == hexrgba(_mpl.TAB10[0])


@pytest.mark.parametrize("mincnt", [1, 2])
def test_hexbin_record_does_not_follow_a_renamed_colormap(mincnt):
    fig, ax = plt.subplots()
    cmap = types.SimpleNamespace(name="magma")
    h = ax.hexbin([1], [1], gridsize=2, mincnt=mincnt, cmap=cmap)
    cmap.name = "invalid"
    fig.colorbar(h)
    cmap.name = "plasma"
    h.set_cmap(cmap)
    cmap.name = "invalid"
    ax.plot([0, 1])[0].set_color("r")
    assert ax.core.heatmap_tri_count() == int(mincnt == 1)


def test_clearing_or_removing_the_current_mappable_forgets_it():
    _, (ax, other) = plt.subplots(1, 2)
    for draw in (lambda a: a.imshow([[1]]), lambda a: a.hexbin([1], [1], gridsize=2)):
        draw(ax)
        ax.cla()
        assert plt.gci() is None
        draw(ax).remove()
        assert plt.gci() is None
        kept = draw(other)
        ax.cla()
        assert plt.gci() is kept


def test_hexbin_record_replaces_a_norm_its_limits_do_not_fit(monkeypatch):
    fig, ax = plt.subplots()
    h = ax.hexbin([1, 1], [1, 1], gridsize=2, mincnt=1, bins="log")
    real = type(ax.core).heatmap_tri_options
    # What a panel edit of vmin leaves; the core's setter refuses it.
    with monkeypatch.context() as m:
        m.setattr(type(ax.core), "heatmap_tri_options", lambda core, i: dict(real(core, i), vmin=0.0))
        h.set_array([3])
    fig.colorbar(h)
    assert str(ax.core.heatmap_tri_options(0)["norm"]) == str(sextant.ColorNorm.linear())
    np.testing.assert_array_equal(h.get_array(), [3])


def test_hexbin_set_array_reads_the_mesh_after_converting_the_values():
    _, ax = plt.subplots()
    h = ax.hexbin([1], [1], gridsize=2, mincnt=1)

    class Value:
        def __float__(self):
            d = ax.core.heatmap_tri_data(0)
            d.x = moved
            ax.core.set_heatmap_tri_data(0, d)
            return 7.0

    moved = np.asarray(ax.core.heatmap_tri_data(0).x) + 5
    expected = h.get_offsets() + np.array([5, 0])
    h.set_array([Value()])
    np.testing.assert_allclose(h.get_offsets(), expected)
    np.testing.assert_array_equal(h.get_array(), [7])


def test_hexbin_set_cmap_reads_the_mesh_after_the_colormaps_name():
    fig, ax = plt.subplots()
    h = ax.hexbin([1], [1], gridsize=2, mincnt=1)

    class Map:
        @property
        def name(self):
            h.set_array([7])
            return "magma"

    h.set_cmap(Map())
    fig.colorbar(h)
    np.testing.assert_array_equal(h.get_array(), [7])


@pytest.mark.parametrize("edit", [lambda h: h.set_zorder(2.5), lambda h: h.set_visible(False)])
def test_hexbin_visibility_and_zorder_keep_core_side_geometry(edit):
    fig, ax = plt.subplots()
    h = ax.hexbin([1], [1], gridsize=2, mincnt=1)
    d = ax.core.heatmap_tri_data(0)
    d.x = np.asarray(d.x) + 5
    ax.core.set_heatmap_tri_data(0, d)
    moved = h.get_offsets()
    edit(h)
    state = h.get_zorder(), h.get_visible()
    fig.colorbar(h)
    np.testing.assert_array_equal(h.get_offsets(), moved)
    assert (h.get_zorder(), h.get_visible()) == state


def test_hexbin_setters_do_not_parse_the_label_again():
    fig = plt.figure(mathtext=False)
    h = fig.add_subplot().hexbin([1], [1], gridsize=2, label=r"$\alp$")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        h.set_array(h.get_array())
    assert not caught


def test_labels_are_strings():
    _, ax = plt.subplots()
    h, (line,) = ax.hexbin([1], [1], gridsize=2, label=42), ax.plot([1], label=0)
    assert h.get_label() == "42" and line.get_label() == "0"
    assert "0" in ax.get_legend_handles_labels()[1]
    h.set_label(7)
    line.set_label(8)
    assert ax.get_legend_handles_labels()[1][-1] == "8" and h.get_label() == "7"
    line.set_label(None)
    assert line.get_label() == ""

    class Once:
        calls = 0

        def __str__(self):
            self.calls += 1
            if self.calls > 1:
                raise RuntimeError("asked twice")
            return "n"

    ax.hexbin([1], [1], gridsize=2, label=Once())  # drawn and recorded: must not raise
    assert ax.collections[-1] is not h


def test_violinplot_signature_data_and_parts():
    import inspect

    _, ax = plt.subplots()
    expected = ("(dataset, positions=None, *, vert=None, orientation='vertical', widths=0.5, showmeans=False, "
                "showextrema=True, showmedians=False, quantiles=None, points=100, bw_method=None, side='both', "
                "facecolor=None, linecolor=None, data=None)")
    for fn in (plt.violinplot, ax.violinplot):
        assert str(inspect.signature(fn)) == expected
    data = dict(x=np.array([[1, 4], [2, 6], [6, 8]]), vertical='horizontal')
    out = plt.violinplot('x', [3, 5], widths=[1, 2], orientation='vertical',
                         data=data, showmedians=True, showmeans=True)
    assert list(out) == ['bodies', 'cmeans', 'cmaxes', 'cmins', 'cbars', 'cmedians']
    assert len(out['bodies']) == ax.core.fill_count() == 2
    assert ax.core.scatter_count() == 0 and ax.core.line_count() == 5
    assert ax._log[0][0] == 'violin'
    assert not ax._log[0][2]['lines'] and not ax._log[0][2]['medians']
    assert ax._xticks is None and ax._yticks is None
    for k in range(2):
        x, lo, hi = out['bodies'][k].get_data()
        assert len(x) == 100 and max(hi - lo) == pytest.approx(k + 1)
        np.testing.assert_allclose((hi + lo) / 2, 3 + 2 * k)
    np.testing.assert_equal(out['cbars'].get_segments(), [[[3, 1], [3, 6]], [[5, 4], [5, 8]]])
    np.testing.assert_equal(out['cmeans'].get_segments(), [[[2.75, 3], [3.25, 3]], [[4.5, 6], [5.5, 6]]])
    assert ax.plot([1])[0].get_color() == _mpl.to_rgba('C1')


@pytest.mark.parametrize('method,radius', [
    (None, [1, .95583312595, .68437367394, .49462841558, .41119160217]),
    ('scott', [1, .95583312595, .68437367394, .49462841558, .41119160217]),
    ('silverman', [1, .97054836710, .72869579896, .53259518651, .42481045117]),
    (.6, [1, .89077907743, .49060956974, .35511187546, .38594339088]),
])
def test_violinplot_density_and_masked_horizontal(method, radius):
    # Peak-normalised cbook.violin_stats, matplotlib 3.11.2.
    _, ax = plt.subplots()
    values = np.ma.array([1, 1, 2, 5, np.inf, 9], mask=[0, 0, 0, 0, 0, 1])
    with pytest.warns(DeprecationWarning):
        out = ax.violinplot(values, vert=False, points=5, bw_method=method, showextrema=False, showmeans=True)
    assert set(out) == {'bodies', 'cmeans'}
    np.testing.assert_allclose((ax.core.fill_data(0).y2 - 1) * 4, radius, rtol=1e-6)
    np.testing.assert_equal(out['cmeans'].get_segments(), [[[2.25, .875], [2.25, 1.125]]])


@pytest.mark.parametrize('kw', [dict(points=1), dict(points=65537), dict(widths=[1, 0]), dict(positions=[1]),
                                dict(linecolor=['blue', 'no such color']), dict(zorder=np.inf),
                                dict(facecolor=[(0, 0, 1), (0, 0, np.nan)]), dict(side='low'), dict(side='high'),
                                dict(quantiles=[]), dict(bw_method=lambda x: 1), dict(bw_method='silverman'),
                                dict(bw_method=-1), dict(orientation='other')])
def test_violinplot_late_errors_are_atomic(kw):
    _, ax = plt.subplots()
    old, = ax.plot([0, 1])
    before = len(ax._log), ax.get_xlim(), ax.get_ylim(), ax.core.last_object()
    with pytest.raises((ValueError, TypeError)):
        ax.violinplot([[1, 2], [4, 5, 8]], showmeans=True, **kw)
    assert before == (len(ax._log), ax.get_xlim(), ax.get_ylim(), ax.core.last_object())
    assert ax.core.fill_count() == ax.core.scatter_count() == 0
    assert ax.plot([1])[0].get_color() == _mpl.to_rgba('C1')


@pytest.mark.parametrize('orientation,position', [('vertical', 1.6e308), ('horizontal', -1.6e308)])
@pytest.mark.parametrize('over', ['warn', 'raise'])
def test_violinplot_overflowing_strokes_are_atomic(orientation, position, over):
    _, ax = plt.subplots()
    ax.plot([0, 1])
    before = len(ax._log), ax.core.last_object(), ax.get_xlim(), ax.get_ylim()
    with np.errstate(over=over), pytest.raises(ValueError, match='endpoints'):
        ax.violinplot([[1, 2], [4, 4]], positions=[1, position], widths=[.5, 1.2e308], orientation=orientation)
    assert (len(ax._log), ax.core.last_object(), ax.get_xlim(), ax.get_ylim()) == before
    assert ax.core.fill_count() == 0 and ax.core.line_count() == 1
    assert ax.plot([1])[0].get_color() == _mpl.to_rgba('C1')


def test_violinplot_owned_replay_setters_removal_and_picks():
    fig, ax = plt.subplots()
    earlier = ax.fill_between([1, 2], [4, 5])
    a, pos, widths, colors = np.array([1., 2., 6.]), [2, 2], [1, .5], ['red', 'blue']
    out = ax.violinplot([a, [3, 4]], pos, widths=widths, facecolor=colors, linecolor=['k', 'r'], showmedians=True)
    first, second = out['bodies']
    a[:] = 0
    pos.clear()
    widths.clear()
    colors.clear()
    earlier.remove()
    assert ax._log[0][0] == 'violin'
    assert first.get_facecolor() == _mpl.to_rgba('red')
    assert max(first.get_data()[2]) == pytest.approx(2.5)
    assert max(first.get_data()[0]) == 6
    assert ax.core.line_options(1)['color'] == pytest.approx(_mpl.to_rgba('r'))
    event = twin_event(fig, ax, pick_object=ax.core.last_object(), pick_index=0)
    assert event.artist is out['cmedians'] and event.ind.tolist() == [1]
    first.set_color('green')
    first.set_edgecolor('black')
    first.set_alpha(.7)
    second.set_facecolor('yellow')
    with pytest.raises((ValueError, TypeError)):
        first.set_color('no such colour')
    with pytest.raises(ValueError):
        first.set_edgecolor((1, -1, 0))
    with pytest.raises(ValueError):
        first.set_alpha(3)
    assert first.get_facecolor() == _mpl.to_rgba('green')
    assert first.get_edgecolor() == _mpl.to_rgba('black')
    assert first.get_alpha() == .7
    oid = next(oid for _, oid, _ in ax._zorders._objects.values()
               if ax.core.find_object(oid) == (sextant.PickKind.FILL, 1))
    event = twin_event(fig, ax, pick_object=oid, pick_index=22)
    assert event.artist is second and event.ind.tolist() == [0]
    first.remove()
    with pytest.raises(ValueError):
        first.set_alpha(.1)
    assert ax.core.fill_count() == 1 and second.get_facecolor() == _mpl.to_rgba('yellow')
    out['cmins'].set_color('purple')
    ax.cla()
    with pytest.raises(ValueError):
        second.set_facecolor('black')
    with pytest.raises(ValueError):
        out['cbars'].set_visible(False)


def test_violinplot_live_edits_and_handler(messages):
    _, ax = plt.subplots()
    out = ax.violinplot([[1, 2], [3, 4]], showmeans=True)
    body, other = out['bodies']
    ax.core.set_fill_data(1, [2, 3], [0, 1], [3, 4])
    body.set_color('black')
    np.testing.assert_equal(other.get_data()[0], [2, 3])

    def change(message):
        sextant.set_message_handler(messages.append)
        ax.core.set_fill_visible(0, False)
        other.set_color('red')

    sextant.set_message_handler(change)
    body.set_label(r'$\alp$')
    assert not ax.core.fill_visible(0)
    assert other.get_facecolor() == _mpl.to_rgba('red')


def test_violinplot_string_samples_and_columns():
    _, ax = plt.subplots()
    out = ax.violinplot(['1', '2', '3'], points=5)
    np.testing.assert_equal(out['bodies'][0].get_data()[0], np.linspace(1, 3, 5))
    assert len(ax.boxplot(['1', '2', '3'])['boxes']) == 1

    class Table:
        calls = 0

        def __array__(self, dtype=None, copy=None):
            self.calls += 1
            return np.array([[1., 2.], [4., 9.]])

    table = Table()
    with pytest.warns(PendingDeprecationWarning):
        matrix = np.matrix([[1., 2.], [4., 9.]])
    for x in (matrix, table):
        out = ax.violinplot(x, showmeans=True, showextrema=False, positions=iter([1, 3]), widths=iter([1, 2]))
        np.testing.assert_equal(out['cmeans'].get_segments(), [[[.75, 2.5], [1.25, 2.5]], [[2.5, 5.5], [3.5, 5.5]]])
    assert table.calls == 1


def test_violinplot_labels_once_and_mean_removal():
    _, ax = plt.subplots()
    out = ax.violinplot([1, 2, 3], showmeans=True)

    class Label:
        calls = 0

        def __str__(self):
            self.calls += 1
            return 'average'

    label = Label()
    out['cmeans'].set_label(label)
    out['bodies'][0].set_alpha(.4)
    assert label.calls == 1
    assert ax.core.line_options(0)['name'] == 'average'
    assert ax.core.line_options(0)['show_legend']
    out['cmeans'].remove()
    with pytest.raises(ValueError):
        out['cmeans'].set_color('k')
    assert ax.core.line_count() == 3


def test_violinplot_points_are_owned():
    _, ax = plt.subplots()
    before, = ax.plot([1])
    points = np.array(5)
    out = ax.violinplot([1, 2, 3], points=points)
    points[...] = 1
    before.remove()
    assert len(out['bodies'][0].get_data()[0]) == 5


def test_violinplot_failed_label_and_stroke_zorder_replay():
    _, ax = plt.subplots()
    out = ax.violinplot([1, 2, 3])
    body, = out['bodies']
    with pytest.raises(TypeError):
        body.set_label('\ud800')
    assert body.get_label() == ''
    assert ax.core.fill_count() == 1 and ax.core.line_count() == 3
    out['cbars'].set_zorder(5)
    body.set_facecolor('black')
    assert ax.core.line_options(2)['zorder'] == 2


def test_violinplot_body_replays_handle_zorder_after_direct_core_edit():
    _, ax = plt.subplots()
    body, = ax.violinplot([1, 2, 3], showextrema=False)['bodies']
    ax.core.set_zorder(ax.core.last_object(), 23)
    body.set_zorder(1.5)
    body.set_alpha(.6)  # replay, as for fill_between
    assert body.get_zorder() == 1.5
    assert ax.core.zorder(ax.core.last_object()) == 0


def test_violinplot_empty_ranks_and_iterators():
    _, ax = plt.subplots()
    ax.plot([1, 2])
    out = ax.violinplot(iter([iter([]), iter([np.nan, np.inf])]), showmeans=True)
    out['bodies'][0].set_zorder(-1)
    out['cbars'].set_zorder(0)
    out['bodies'][0].set_color('red')
    assert ax.core.line_options(0)['zorder'] == 0
    out = ax.violinplot([[1], [2, 2], iter([3, 4])], showextrema=False, showmedians=True)
    assert set(out) == {'bodies', 'cmedians'}
    assert [b.get_visible() for b in out['bodies']] == [False, False, True]
    assert ax.core.scatter_count() == 0 and ax.core.line_count() == 2
    np.testing.assert_equal(out['cmedians'].get_segments()[0], [[.875, 1], [1.125, 1]])


@pytest.mark.parametrize('color', [None, 'red', ['red']])
def test_violinplot_single_stroke_color_allows_resizing(color):
    _, ax = plt.subplots()
    bars = ax.violinplot([[1, 3], [2, 4]], linecolor=color)['cbars']
    bars.set_segments([])
    assert not bars.get_segments()
    bars.set_segments([[[5, 6], [5, 7]]])
    np.testing.assert_equal(ax.core.line_data(2).y, [6, 7])
    np.testing.assert_equal(bars.get_colors(), [_mpl.to_rgba('C0' if color is None else 'red')])


def test_violinplot_empty_collection_rejects_bad_style_without_taking_rank():
    _, ax = plt.subplots()
    ax.plot([1, 2], zorder=3)
    bars = ax.violinplot([[], []])['cbars']
    with pytest.raises(TypeError, match='linestyle'):
        bars.set_linestyle('bogus')
    assert ax.core.line_count() == 1 and ax.core.line_options(0)['zorder'] == 0
    bars.set_segments([[[2, 3], [2, 5]]])
    assert ax.core.line_options(1)['linestyle'] == 'solid'


def test_violinplot_empty_collection_can_acquire_segments():
    _, ax = plt.subplots()
    bars = ax.violinplot([[], []], linecolor='red')['cbars']
    assert not bars.get_segments() and not ax.core.line_count()
    bars.set_segments([[[2, 3], [2, 5]]])
    assert ax.core.line_options(0)['color'] == _mpl.to_rgba('red')
    np.testing.assert_equal(ax.core.line_data(0).y, [3, 5])


@pytest.mark.parametrize('horizontal', [False, True])
def test_violinplot_strokes_geometry_colors_and_picks(horizontal):
    fig, ax = plt.subplots()
    colors = ['red', 'green', 'blue', 'red']
    out = ax.violinplot([[1, 3, 5, 11], [], [4, 4], [7]], positions=[1, 2, 4, 6], widths=[2, 1, 4, 2],
                        showmedians=True, showmeans=True, linecolor=colors,
                        orientation='horizontal' if horizontal else 'vertical')
    colors.clear()
    assert tuple(out['bodies']) + tuple(list(out.values())[1:]) == ax.collections
    for i, (key, value) in enumerate([('cmeans', 5), ('cmaxes', 11), ('cmins', 1), ('cbars', None), ('cmedians', 4)]):
        part = out[key]
        assert isinstance(part, _mpl.LineCollection)
        expected = np.array([[[.5, value], [1.5, value]], [[3, 4], [5, 4]], [[5.5, 7], [6.5, 7]]]
                            if value is not None else [[[1, 1], [1, 11]], [[4, 4], [4, 4]], [[6, 7], [6, 7]]])
        np.testing.assert_equal(part.get_segments(), expected[..., ::-1] if horizontal else expected)
        np.testing.assert_equal(part.get_colors(), [_mpl.to_rgba(c) for c in ('red', 'blue', 'red')])
        oid = next(oid for _, oid, _ in ax._zorders._objects.values()
                   if ax.core.find_object(oid) == (sextant.PickKind.LINE, 2 * i))
        event = twin_event(fig, ax, pick_object=oid, pick_index=3)
        assert event.artist is part and event.ind.tolist() == [3]
    out['cmeans'].set_visible(False)
    out['cmaxes'].set_color('k')
    out['cmins'].set_label('low')
    out['cbars'].set_linewidth(4)
    out['cmedians'].remove()
    assert ax.core.line_count() == 7 and not ax.core.line_visible(0)
    assert ax.core.line_visible(2) and ax.core.line_options(2)['color'] == pytest.approx(_mpl.to_rgba('k'))
    assert ax.core.line_options(3)['name'] == 'low'
    assert ax.core.line_options(5)['linewidth'] == pytest.approx(4 * _mpl.PT)
    assert out['cmins'].get_linewidth() == pytest.approx(1.5)


@pytest.mark.parametrize('module', [False, True])
def test_violinplot_visibility_and_order(module):
    _, ax = plt.subplots()
    ax.plot([1, 2])
    out = (plt if module else ax).violinplot([[1, 2], [3]], showmeans=True, visible=False, zorder=-.25)
    for handle in [*out['bodies'], *list(out.values())[1:]]:
        assert not handle.get_visible() and handle.get_zorder() == -.25
    out['bodies'][0].set_visible(True)
    out['cmeans'].set_visible(True)
    out['bodies'][0].set_alpha(.5)
    assert ax.core.fill_visible(0) and not ax.core.fill_visible(1)
    assert ax.core.line_visible(1) and not ax.core.line_visible(2)
    assert ax.core.line_options(0)['zorder'] == 1 and ax.core.line_options(1)['zorder'] == 0


@pytest.mark.parametrize('horizontal', [False, True])
def test_violinplot_precise_and_overflowing_means(horizontal):
    _, ax = plt.subplots()
    out = ax.violinplot([[1e16, -9999999999999998.], [1e308] * 3], showmeans=True, showmedians=True,
                        orientation='horizontal' if horizontal else 'vertical')
    for name in ('cmeans', 'cmedians'):
        values = np.array(out[name].get_segments())[:, :, 0 if horizontal else 1]
        np.testing.assert_equal(values, [[1, 1], [1e308, 1e308]])


def test_violinplot_overflow_cancellation_preserves_small_residual():
    _, ax = plt.subplots()
    values = [6e307] * 3 + [-6e307] * 3 + [1e-322]
    line = ax.violinplot(values, showmeans=True)['cmeans']
    assert line.get_segments()[0][0, 1] == 1e-322 / 7


def test_violinplot_legend_can_restore_original_stroke_name():
    _, ax = plt.subplots()
    mean = ax.violinplot([1, 1], showmeans=True)['cmeans']
    mean.set_label('mean')
    for name in ('override', 'mean'):
        ax.legend([name])
        assert ax.core.line_options(0)['name'] == mean.get_label() == 'mean'
        assert f'>{name}<' in ax.figure.core.render_svg()[0]


def test_violinplot_placeholders_leave_legend_labels_for_drawn_objects():
    _, ax = plt.subplots()
    out = ax.violinplot([[], [1], [3, 4]], showextrema=False)
    ax.plot([1, 2])
    ax.legend(['density', 'line'])
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ['density', 'line']
    assert not out['bodies'][2]._entry[2].get('name')
    out['bodies'][2].set_edgecolor('red')
    ax.legend(['again', 'next'])
    assert '>next<' in ax.figure.core.render_svg()[0]


@pytest.mark.parametrize('setter', ['set_facecolor', 'set_color', 'set_edgecolor'])
def test_violinplot_none_color_is_resolved_before_replay(setter):
    _, ax = plt.subplots()
    ax.set_prop_cycle(color=['red', 'blue'])
    lead, = ax.plot([1, 2])
    body, = ax.violinplot([1, 2, 3])['bodies']
    getattr(body, setter)(None)
    ax.set_prop_cycle(color=['green'])
    lead.remove()
    if setter != 'set_edgecolor':
        assert body.get_facecolor() == _mpl.to_rgba('red')
    if setter != 'set_facecolor':
        assert body.get_edgecolor() == _mpl.to_rgba('red')


@pytest.mark.parametrize('horizontal', [False, True])
def test_violinplot_reaches_pixels(horizontal):
    fig, ax = plt.subplots()
    ax.axis('off')
    out = ax.violinplot([1, 1, 2, 5], orientation='horizontal' if horizontal else 'vertical',
                        showmeans=True, showmedians=True, facecolor='blue', linecolor='red')
    out['cmeans'].set_color('lime')
    rgb = fig.core.render_rgba(width=400, height=300)[..., :3]
    for channel, count in enumerate([40, 5, 1000]):
        assert np.count_nonzero((rgb[..., channel] > 200) & (np.delete(rgb, channel, axis=2).max(axis=2) < 100)) > count


def test_boxplot_signatures_and_percentile_whiskers():
    import inspect

    _, ax = plt.subplots()
    expected = ("(x, *, notch=None, sym=None, vert=None, orientation='vertical', whis=None, positions=None, "
                "widths=None, patch_artist=None, bootstrap=None, usermedians=None, conf_intervals=None, "
                "meanline=None, showmeans=None, showcaps=None, showbox=None, showfliers=None, boxprops=None, "
                "tick_labels=None, flierprops=None, medianprops=None, meanprops=None, capprops=None, "
                "whiskerprops=None, manage_ticks=True, autorange=False, zorder=None, capwidths=None, label=None, data=None)")
    for fn in (plt.boxplot, ax.boxplot):
        assert str(inspect.signature(fn)) == expected
    out = ax.boxplot([1, 4, 5, 6, 7, 9, 10], whis=(20, 80))
    np.testing.assert_equal(out['boxes'][0].get_ydata(), [4.5, 4.5, 8, 8, 4.5])
    np.testing.assert_equal(out['medians'][0].get_ydata(), [6, 6])
    np.testing.assert_equal(out['whiskers'][0].get_ydata(), [4.5, 4.5])
    np.testing.assert_equal(out['whiskers'][1].get_ydata(), [8, 8])
    np.testing.assert_equal(out['fliers'][0].get_ydata(), [1, 4, 9, 10])


def test_boxplot_statistics_and_parts():
    _, ax = plt.subplots()
    boxes = plt.boxplot([[1, 2, 3, 4, 100], []], showmeans=True, label=['a', 'b'])
    assert {k: len(v) for k, v in boxes.items()} == dict(boxes=2, medians=2, whiskers=4, caps=4, means=2, fliers=2)
    np.testing.assert_allclose(boxes['boxes'][0].get_xdata(), [.925, 1.075, 1.075, .925, .925])
    np.testing.assert_equal(boxes['boxes'][0].get_ydata(), [2, 2, 4, 4, 2])
    np.testing.assert_equal(boxes['whiskers'][0].get_ydata(), [2, 1])
    np.testing.assert_equal(boxes['whiskers'][1].get_ydata(), [4, 4])
    np.testing.assert_equal(boxes['medians'][0].get_ydata(), [3, 3])
    np.testing.assert_equal(boxes['means'][0].get_ydata(), [22])
    np.testing.assert_equal(boxes['fliers'][0].get_ydata(), [100])
    assert np.isnan(boxes['medians'][1].get_ydata()).all() and not len(boxes['fliers'][1].get_ydata())
    assert ax.get_xlim() == pytest.approx((.4, 2.6))
    assert [t.get_text() for t in ax.get_xticklabels()] == ['1', '2']
    assert ax.core.scatter_options(0)['errorbar']['box_alpha'] == 0
    assert ax.core.scatter_options(0)['errorbar']['box_line_color'] == pytest.approx(_mpl.to_rgba('C1'))
    assert not ax.core.scatter_options(2)['filled']
    assert ax.get_legend_handles_labels() == (boxes['medians'], ['a', 'b'])
    boxes['boxes'][1].set_zorder(99)
    ax.plot([2, 3], zorder=100)
    assert ax.core.line_options(-1)['zorder'] == 1


@pytest.mark.parametrize('packed', ['boxplot', 'eventplot'])
def test_packed_picks_after_core_line_removal(packed):
    fig, ax = plt.subplots()
    ax.plot([0, 1])
    first = ax.core.last_object()
    if packed == 'boxplot':
        target = ax.boxplot([1, 2, 3])['caps'][1]
    else:
        _, target = ax.eventplot([[1], [2]])
    packed_id = next(oid for _, oid, _ in ax._zorders._objects.values()
                     if ax.core.find_object(oid) == (sextant.PickKind.LINE, 1))
    last, = ax.plot(range(12))
    last_id = ax.core.last_object()
    ax.core.remove(first)
    picked = twin_event(fig, ax, pick_object=last_id, pick_index=11)
    assert picked.artist is last and picked.ind.tolist() == [11]
    picked = twin_event(fig, ax, pick_object=packed_id, pick_index=3)
    assert picked.artist is target and picked.ind.tolist() == [0]


def test_mark_pick_after_shift_within_batch():
    fig, ax = plt.subplots()
    ax.plot([0, 1])
    first = ax.core.last_object()
    _, second = ax.eventplot([[1], [2]], colors=['r', 'b'])
    oid = ax.core.last_object()
    ax.core.remove(first)
    assert twin_event(fig, ax, pick_object=oid).artist is second


@pytest.mark.parametrize('earlier', [True, False])
def test_boxplot_marker_reads_by_id(earlier):
    _, ax = plt.subplots()
    ax.scatter([0], [0])
    first = ax.core.last_object()
    out = ax.boxplot([1, 2, 3, 4, 100], showmeans=True, manage_ticks=False)
    if earlier:
        ax.core.remove(first)
        np.testing.assert_equal(out['fliers'][0].get_ydata(), [100])
        np.testing.assert_equal(out['means'][0].get_ydata(), [22])
    else:
        ax.core.remove(ax.core.last_object())
        with pytest.raises(ValueError, match='removed'):
            out['means'][0].get_data()


@pytest.mark.parametrize('horizontal', [False, True])
def test_boxplot_data_resolves_only_supplied_arguments(horizontal):
    _, ax = plt.subplots()
    data = dict(values=[1, 2, 3], at=[4], ws=.4, vertical='horizontal', title='named',
                styles=dict(color='r'), ticks=['row'], enabled=True, limits=(0, 100))
    kw = dict(orientation='vertical') if horizontal else {}
    plot = plt.boxplot if horizontal else ax.boxplot
    out = plot('values', data=data, positions='at', widths='ws', tick_labels='ticks', label='title',
               medianprops='styles', showmeans='enabled', whis='limits', **kw)
    median, = out['medians']
    x, y = median.get_data()
    np.testing.assert_allclose(y if horizontal else x, [3.8, 4.2])
    np.testing.assert_equal(x if horizontal else y, [2, 2])
    assert median.get_label() == 'named' and len(out['means']) == 1
    assert ax.core.scatter_options(0)['errorbar']['box_line_color'] == pytest.approx(_mpl.to_rgba('r'))
    ticks = ax.get_yticklabels() if horizontal else ax.get_xticklabels()
    assert [t.get_text() for t in ticks] == ['row']


def test_boxplot_clear_face_keeps_strokes_on_replay():
    _, ax = plt.subplots()
    line, = ax.plot([0, 1])
    box, = ax.boxplot([1, 2, 3, 4], patch_artist=True)['boxes']
    stroke = box.get_color()
    box.set_facecolor('none')
    line.remove()
    opts = ax.core.scatter_options(0)
    assert opts['color'] == stroke and opts['errorbar']['box_alpha'] == 0
    assert box.get_facecolor() == _mpl.to_rgba('none') and box.get_color() == stroke
    box.set_facecolor('red')
    assert box.get_facecolor() == pytest.approx(_mpl.to_rgba('red'))
    assert ax.core.scatter_options(0)['errorbar']['box_alpha'] == 1


def test_boxplot_strokes_control_whole_box():
    _, ax = plt.subplots()
    out = ax.boxplot([[1, 2, 3], [4, 5]], showbox=False)
    median, other = out['medians']
    out['whiskers'][0].set_visible(False)
    assert not median.get_visible() and other.get_visible()
    assert not ax.core.scatter_visible(0) and not ax.core.line_visible(0)
    out['caps'][0].set_zorder(9)
    assert median.get_zorder() == 9 and other.get_zorder() == 2
    assert ax.core.line_options(0)['zorder'] == ax.core.scatter_options(0)['zorder'] == 1
    median.set_visible(True)
    assert ax.core.scatter_visible(0) and ax.core.line_visible(0)
    with pytest.raises(NotImplementedError):
        out['caps'][0].remove()


@pytest.mark.parametrize('role, marker, filled', [('fliers', 's', False), ('means', 'o', True)])
def test_boxplot_marker_fill_by_role(role, marker, filled):
    _, ax = plt.subplots()
    ax.boxplot([1, 2, 3, 4, 100], showmeans=True, flierprops=dict(marker=marker), meanprops=dict(marker=marker))
    assert ax.core.scatter_options(1 if role == 'fliers' else 2)['filled'] is filled


@pytest.mark.parametrize('face', [(0, 0, 0, 0), '#ff000000'])
def test_boxplot_transparent_marker_face_keeps_outline(face):
    _, ax = plt.subplots()
    ax.boxplot([1, 2, 3, 4, 100], flierprops=dict(markerfacecolor=face))
    opts = ax.core.scatter_options(1)
    assert not opts['filled'] and opts['edge_linewidth'] > 0
    assert (opts['edgecolor'] or opts['color']) == _mpl.to_rgba('black')


def test_boxplot_flier_facecolor_fills_marker():
    _, ax = plt.subplots()
    flier, = ax.boxplot([1, 2, 3, 4, 100])['fliers']
    before = ax.core.scatter_options(1)['errorbar']
    flier.set_facecolor('red')
    opts = ax.core.scatter_options(1)
    assert opts['filled'] and opts['color'] == _mpl.to_rgba('red')
    assert opts['errorbar'] == before and opts['edgecolor'] == _mpl.to_rgba('black')
    assert flier.get_facecolor() == flier.get_markerfacecolor() == _mpl.to_rgba('red')


@pytest.mark.parametrize('role, i', [('fliers', 1), ('means', 2)])
def test_boxplot_marker_colours_replay(role, i):
    _, ax = plt.subplots()
    line, = ax.plot([0, 1])
    handle, = ax.boxplot([1, 2, 3, 4, 100], showmeans=True)[role]
    face = _mpl.to_rgba('none' if role == 'fliers' else 'C2')
    assert handle.get_facecolor() == pytest.approx(face)
    handle.set_markeredgecolor('blue')
    handle.set_markerfacecolor((1, 0, 0, 0))
    line.remove()
    opts = ax.core.scatter_options(i)
    assert not opts['filled'] and opts['edge_linewidth'] > 0
    assert opts['edgecolor'] == handle.get_markeredgecolor() == _mpl.to_rgba('blue')
    assert handle.get_facecolor() == handle.get_markerfacecolor() == _mpl.to_rgba('none')
    handle.set_markerfacecolor('red')
    assert ax.core.scatter_options(i)['filled'] and handle.get_facecolor() == _mpl.to_rgba('red')
    assert handle.get_markeredgecolor() == _mpl.to_rgba('blue')


def test_boxplot_hollow_marker_colour_and_stroke_only_edits():
    _, ax = plt.subplots()
    out = ax.boxplot([1, 2, 3, 4, 100], showmeans=True, meanprops=dict(marker='x'))
    flier, mean = out['fliers'][0], out['means'][0]
    flier.set_color('red')
    assert flier.get_markeredgecolor() == _mpl.to_rgba('red')
    assert flier.get_markerfacecolor() == _mpl.to_rgba('none')
    mean.set_markeredgecolor('blue')
    mean.set_facecolor('red')
    assert ax.core.scatter_options(2)['color'] == mean.get_markeredgecolor() == _mpl.to_rgba('blue')
    assert mean.get_markerfacecolor() == _mpl.to_rgba('red')


def test_boxplot_marker_edits_preserve_other_live_colour():
    _, ax = plt.subplots()
    flier, = ax.boxplot([1, 2, 3, 4, 100])['fliers']
    ax.core.set_scatter_options(1, edgecolor=_mpl.to_rgba('blue'))
    flier.set_markerfacecolor('red')
    assert flier.get_markeredgecolor() == _mpl.to_rgba('blue')
    ax.core.set_scatter_options(1, color=_mpl.to_rgba('white'))
    flier.set_markeredgecolor('red')
    assert flier.get_markerfacecolor() == _mpl.to_rgba('white')


def test_boxplot_sym_sets_face_and_edge():
    _, ax = plt.subplots()
    ax.boxplot([1, 2, 3, 4, 100], sym='ro', flierprops=dict(markerfacecolor='blue'))
    opts = ax.core.scatter_options(1)
    assert opts['filled'] and opts['color'] == opts['edgecolor'] == pytest.approx(_mpl.to_rgba('r'))


@pytest.mark.parametrize('patch, role', [(False, 'medians'), (True, 'boxes')])
def test_boxplot_all_empty_labels(patch, role):
    _, ax = plt.subplots()
    out = ax.boxplot([[]], label='missing', patch_artist=patch, manage_ticks=False)
    assert out[role][0].get_label() == 'missing'
    assert not ax.core.scatter_count()


def test_boxplot_columns_masks_and_horizontal_coordinates():
    _, ax = plt.subplots()
    x = np.ma.array([[1, 50], [2, 5], [4, 7], [6, 9]], mask=[[0, 1], [0, 0], [0, 0], [0, 0]])
    out = ax.boxplot('x', data={'x': x}, orientation='horizontal', positions=[4, 10], widths=[1, 2],
                     tick_labels=['a', 'b'], whis=(0, 100), showmeans=True, sym='', showcaps=False)
    np.testing.assert_equal(out['boxes'][0].get_ydata(), [3.5, 4.5, 4.5, 3.5, 3.5])
    np.testing.assert_equal(out['boxes'][0].get_xdata(), [1.75, 1.75, 4.5, 4.5, 1.75])
    np.testing.assert_equal(out['medians'][1].get_xdata(), [7, 7])
    assert not out['fliers'] and not out['caps']
    # The second box extends to 11; the axes pad both ends of 3.5..11.
    assert ax.get_ylim() == pytest.approx((3.125, 11.375))
    assert [t.get_text() for t in ax.get_yticklabels()] == ['a', 'b']
    assert ax.core.scatter_options(0)['errorbar']['capsize'] == 0


def test_boxplot_owned_replay_and_individual_ids():
    fig, ax = plt.subplots()
    old = ax.scatter([0], [0], zorder=4)
    x = [[0, 1, np.nan, 2, 3, 80], [1, 2, 3]]
    pos, labels = [2, 8], ['left', 'right']
    out = ax.boxplot(x, positions=pos, label=labels, patch_artist=True, zorder=3.25, showmeans=True,
                     medianprops={'color': 'red', 'linewidth': 3}, sym='g+', meanprops={'marker': 's', 'markersize': 7})
    x[1][0] = pos[1] = 100
    labels.clear()
    ax.plot([1, 2], zorder=1)
    assert [ax.core.scatter_options(i)['zorder'] for i in range(6)] == [2, 1, 1, 1, 1, 1]
    assert ax.core.scatter_options(1)['errorbar']['box_line'] == pytest.approx(3 * _mpl.PT)
    assert ax.core.scatter_options(3)['color'] == pytest.approx(_mpl.to_rgba('g'))
    assert ax.core.scatter_options(4)['size'] == pytest.approx(7 * _mpl.PT)
    old.remove()
    assert ax.get_legend_handles_labels() == (out['boxes'], ['left', 'right'])
    np.testing.assert_equal(ax.core.scatter_data(1).x, [8])
    np.testing.assert_equal(ax.core.scatter_data(1).y, [2])
    box = out['boxes'][1]
    box.set_facecolor('red')
    box.set_zorder(7)
    assert ax.core.scatter_options(1)['zorder'] > ax.core.scatter_options(0)['zorder']
    oid = next(oid for _, oid, _ in ax._zorders._objects.values()
               if ax.core.find_object(oid) == (sextant.PickKind.SCATTER, 4))
    assert twin_event(fig, ax, pick_object=oid).artist is out['means'][1]
    out['means'][0].remove()
    out['fliers'][0].remove()
    assert ax.core.scatter_count() == 4 and ax.core.find_object(oid) is None
    assert ax.core.scatter_options(1)['color'] == pytest.approx(_mpl.to_rgba('red'))
    for key in ['whiskers', 'caps']:
        with pytest.raises(NotImplementedError):
            out[key][0].set_color('green')
    with pytest.raises(NotImplementedError):
        out['medians'][0].remove()
    ax.cla()
    with pytest.raises(ValueError, match='removed'):
        box.set_color('blue')


@pytest.mark.parametrize('kw', [dict(notch=True), dict(boxprops={}), dict(whiskerprops={}), dict(capprops={}),
                                dict(bootstrap=2), dict(usermedians=[]), dict(conf_intervals=[]), dict(autorange=True),
                                dict(meanline=True), dict(medianprops={'ls': '--'}), dict(meanprops={'alpha': 1}),
                                dict(flierprops={'marker': 'bad'}), dict(positions=[1]), dict(whis=(90, 10)),
                                dict(tick_labels=['a']), dict(label=['a']), dict(widths=[1, -1]),
                                dict(manage_ticks=np.array([1, 2]))])
def test_boxplot_late_errors_are_atomic(kw):
    _, ax = plt.subplots()
    ax.set_xticks([9], ['old'])
    before = list(ax._log)
    with pytest.raises((TypeError, ValueError, NotImplementedError)):
        ax.boxplot([[1, 2], [3]], **kw)
    assert ax.core.scatter_count() == 0 and ax._log == before
    assert ax.get_xticklabels()[0].get_text() == 'old'
    assert ax._line_cycle == ax._patch_cycle == 0


@pytest.mark.parametrize('over', ['raise', 'ignore'])
def test_boxplot_cap_overflow_is_atomic(over):
    _, ax = plt.subplots()
    with np.errstate(over=over), pytest.raises(ValueError, match='cap'):
        ax.boxplot([[1, 2], [3, 4]], positions=[1, 1.2e308], capwidths=[.5, 1.6e308])
    assert ax.core.line_count() == ax.core.scatter_count() == 0
    assert not ax._log and not ax._artists and not ax._zorders._objects
    assert ax._line_cycle == ax._patch_cycle == 0


def test_boxplot_default_colours_visibility_and_empty_ranks():
    _, ax = plt.subplots()
    ax.set_prop_cycle(color=['red', 'green'])
    line, = ax.plot([1, 2], zorder=4)
    empty = plt.boxplot([[], [np.nan]], visible=False, zorder=1, manage_ticks=False)
    assert not empty['boxes'][0].get_visible() and not ax.core.scatter_count()
    empty['boxes'][0].set_zorder(2)
    line.set_color('green')
    assert ax.core.line_options(0)['zorder'] == 0
    result = ax.boxplot(np.array([120, 121, 122, 123, 124], dtype=np.int8), visible=False,
                        patch_artist=True, manage_ticks=False, showmeans=True)
    assert not any(ax.core.scatter_visible(i) for i in range(ax.core.scatter_count()))
    assert ax.core.scatter_options(0)['errorbar']['box_line_color'] == pytest.approx(_mpl.to_rgba('green'))
    assert result['means'][0].get_ydata()[0] == 122
    assert ax._line_cycle == 1 and ax._patch_cycle == 0


def test_boxplot_label_handler_can_replay_and_edit(messages):
    _, ax = plt.subplots()
    line, = ax.plot([1, 2])

    def replay(message):
        sextant.set_message_handler(messages.append)
        line.remove()
        ax.set_title('ok')

    sextant.set_message_handler(replay)
    out = ax.boxplot([[1, 2], [2, 3]], label=r'$\alp$', showmeans=True)
    assert ax.get_title() == 'ok' and ax.core.scatter_count() == 5
    box = out['boxes'][0]
    ax.core.set_scatter_options(0, alpha=.3)
    ax.core.set_scatter_data(0, [7], [8])
    box.set_color('red')
    out['means'][1].remove()
    assert ax.core.scatter_options(0)['alpha'] == pytest.approx(.3)
    assert ax.core.scatter_data(0).x[0] == 7
    np.testing.assert_equal(out['medians'][0].get_ydata(), [8, 8])
    np.testing.assert_allclose(out['medians'][0].get_xdata(), [6.925, 7.075])


def test_boxplot_limits_follow_line_edits_and_margins():
    _, ax = plt.subplots()
    line, = ax.plot([1, 1.2], [0, 1])
    ax.boxplot([1, 2])
    line.set_xdata([10, 20])
    assert ax.get_xlim()[1] > 20
    ax.set_xmargin(0)
    assert ax.get_xlim() == (.5, 20)
    line.remove()
    assert ax.get_xlim() == (.5, 1.5)


def test_boxplot_limits_include_shared_data():
    _, (a, b) = plt.subplots(2, sharex=True)
    a.boxplot([1, 2])
    b.plot([10, 20], [2, 3])
    assert a.get_xlim()[1] > 20


def test_boxplot_respects_sibling_limits():
    _, (a, b) = plt.subplots(2, sharex=True)
    a.set_xlim(0, 100)
    b.boxplot([1, 2])
    assert b.get_xlim() == (0, 100)


def test_boxplot_log_position():
    _, ax = plt.subplots()
    ax.set_xscale('log')
    ax.boxplot([1, 2], positions=[.25])
    lo, hi = ax.get_xlim()
    assert 0 < lo < .25 < hi


def test_boxplot_limit_points_do_not_take_labels_or_ranks():
    _, ax = plt.subplots()
    ax.boxplot([[]], zorder=-1)
    assert ax.core.scatter_count() == 1
    assert not ax.core.scatter_options(0)['show_legend']
    assert not ax._zorders._objects
    line, = ax.plot([1, 2], zorder=7)
    ax.legend(['line'])
    assert '>line<' in ax.figure.core.render_svg()[0]
    assert ax.core.line_options(0)['zorder'] == 0
    assert ax.lines[-1] is line and not ax.collections


@pytest.mark.parametrize('remove', [False, True])
def test_boxplot_replays_after_core_removal(remove):
    _, ax = plt.subplots()
    line, = ax.plot([0, 1])
    box, = ax.boxplot([1, 2, 3], manage_ticks=False)['boxes']
    oid = next(oid for _, oid, _ in ax._zorders._objects.values()
               if ax.core.find_object(oid) == (sextant.PickKind.SCATTER, 0))
    ax.core.remove(oid)
    with pytest.raises(ValueError, match='removed'):
        box.set_color('blue')
    with pytest.raises(ValueError, match='removed'):
        box.set_zorder(5)
    if remove:
        line.remove()
    else:
        line.set_color('red')
    assert ax.core.line_count() == (1 if remove else 2)
    np.testing.assert_equal(ax.core.scatter_data(0).y, [2])
    box.set_color('green')
    assert ax.core.scatter_options(0)['color'] == pytest.approx(_mpl.to_rgba('green'))


def test_boxplot_missing_marker_does_not_remove_record():
    _, ax = plt.subplots()
    line, = ax.plot([1, 2])
    mean, = ax.boxplot([1, 2, 3], showmeans=True, manage_ticks=False)['means']
    ax.core.remove(ax.core.last_object())
    with pytest.raises(ValueError, match='removed'):
        mean.remove()
    line.remove()
    np.testing.assert_equal(mean.get_ydata(), [2])


@pytest.mark.parametrize('showbox, showcaps', [(True, True), (False, True), (False, False)])
def test_boxplot_stroke_picks(showbox, showcaps):
    fig, ax = plt.subplots()
    old, = ax.plot([0, 1])
    out = ax.boxplot([1, 2, 3, 4], showbox=showbox, showcaps=showcaps)
    old.remove()
    oid = next(oid for _, oid, _ in ax._zorders._objects.values()
               if ax.core.find_object(oid) == (sextant.PickKind.LINE, 0))
    strokes = ([] if showbox else out['whiskers']) + out['caps']
    for i, stroke in enumerate(strokes):
        for j in (0, 1):
            pick = twin_event(fig, ax, pick_object=oid, pick_index=3*i+j)
            assert pick.artist is stroke and pick.ind.tolist() == [j]


@pytest.mark.parametrize('visible', [False, True])
def test_boxplot_limit_points_follow_visible_boxes(visible):
    _, ax = plt.subplots()
    old = ax.scatter([0, 1], [0, 1])
    line, = ax.plot([0, 1], [0, 1])
    initial = ax.get_xlim()
    left, right = ax.boxplot([[1, 2], [3, 4]], positions=[10, 20], visible=visible)['boxes']
    if not visible:
        assert ax.get_xlim() == initial
        left.set_visible(True)
        right.set_visible(True)
    left.set_visible(False)
    assert ax.core.scatter_visible(-1)
    old.remove()
    right.set_visible(False)
    assert ax.get_xlim() == initial
    line.set_color('red')
    assert ax.get_xlim() == initial
    left.set_visible(True)
    assert ax.get_xlim()[1] > 20.5
    ax.boxplot([[]], positions=[100], visible=False)
    assert ax.get_xlim()[1] > 100


def test_boxplot_median_drawn_over_caps():
    fig, ax = plt.subplots()
    ax.set_axis_off()
    box, = ax.boxplot([5, 5, 5], medianprops={'linewidth': .2, 'color': 'red'})['boxes']

    def check():
        svg = saved_svg(fig)
        assert 0 < svg.rfind('<polyline') < svg.index('stroke="rgb(255,0,0)"')

    check()
    old, = ax.plot([1, 2])
    box.set_zorder(5)
    old.remove()
    check()


def test_boxplot_numpy_matrix_columns():
    _, ax = plt.subplots()
    matrix = np.array([[1, 10], [3, 30]]).view(np.matrix)
    a, b = ax.boxplot(matrix)['medians']
    np.testing.assert_equal(a.get_ydata(), [2, 2])
    np.testing.assert_equal(b.get_ydata(), [20, 20])
    with pytest.raises(ValueError, match='one-dimensional'):
        ax.boxplot([matrix])


def test_boxplot_array_protocol_matrix_columns():
    class Frame:
        def __iter__(self):
            return iter(['first', 'second'])

        def __array__(self, dtype=None, copy=None):
            return np.array([[1, 10], [2, 20], [3, 30]], dtype=dtype)

    _, ax = plt.subplots()
    a, b = ax.boxplot(Frame())['medians']
    np.testing.assert_equal(a.get_ydata(), [2, 2])
    np.testing.assert_equal(b.get_ydata(), [20, 20])


def test_boxplot_recovers_from_failed_replay():
    _, ax = plt.subplots()
    image = ax.imshow([[0, 1], [2, 3]])
    out = ax.boxplot([1, 2, 3, 4, 100])
    with pytest.raises(ValueError, match='invalid-map'):
        image.set_cmap('invalid-map')
    image.set_cmap('plasma')
    out['boxes'][0].set_color('green')
    assert ax.core.scatter_options(0)['color'] == pytest.approx(_mpl.to_rgba('green'))
    np.testing.assert_equal(out['fliers'][0].get_ydata(), [100])


@pytest.mark.parametrize('marker', ['x', '+', '_', '|', 'thin_cross'])
def test_boxplot_stroke_marker_edge_colour(marker):
    _, ax = plt.subplots()
    props = dict(marker=marker, markeredgecolor='red', markerfacecolor='blue')
    ax.boxplot([1, 2, 3, 4, 100], flierprops=props, meanprops=props, showmeans=True)
    for i in (1, 2):
        assert ax.core.scatter_options(i)['color'] == pytest.approx(_mpl.to_rgba('red'))


@pytest.mark.parametrize('orientation', ['vertical', 'horizontal'])
def test_boxplot_default_caps_draw_reported_coordinates(orientation):
    _, ax = plt.subplots()
    out = ax.boxplot([[1, 2, 3, 4], [5, 5]], widths=[.6, .2], orientation=orientation)
    for i in range(2):
        assert ax.core.scatter_options(i)['errorbar']['capsize'] == 0
        line = ax.core.line_data(i)
        for j, cap in enumerate(out['caps'][2*i:2*i+2]):
            np.testing.assert_equal(line.x[3*j:3*j+2], cap.get_xdata())
            np.testing.assert_equal(line.y[3*j:3*j+2], cap.get_ydata())


@pytest.mark.parametrize('patch', [False, True])
def test_boxplot_artist_lists(patch):
    _, ax = plt.subplots()
    out = ax.boxplot([[1, 2, 3, 4, 100], []], showmeans=True, patch_artist=patch)
    assert ax.patches == (tuple(out['boxes']) if patch else ())
    assert set(ax.lines) == {h for role, group in out.items() if not patch or role != 'boxes' for h in group}
    assert not ax.collections


def test_boxplot_exact_position_labels():
    _, ax = plt.subplots()
    ax.boxplot([[1], [2]], positions=[1234567, 1.23456789012345])
    assert [t.get_text() for t in ax.get_xticklabels()] == ['1234567', '1.23456789012345']


def test_boxplot_empty_and_widely_spaced_positions():
    _, ax = plt.subplots()
    ax.boxplot([[], []], positions=[4, 10])
    assert ax.get_xlim() == pytest.approx((3.15, 10.85))
    ax.cla()
    ax.boxplot([[1, 2], [3, 4]], positions=[4, 10])
    assert ax.get_xlim() == pytest.approx((3.15, 10.85))


def test_boxplot_ticks_preserve_automatic_limits():
    _, ax = plt.subplots()
    ax.boxplot([2, 5], positions=[3])
    assert ax.get_xlim() == pytest.approx((2.45, 3.55))
    ax.boxplot([1, 4], positions=[7])
    assert ax.get_xlim() == pytest.approx((2.25, 7.75))
    np.testing.assert_equal(ax.get_xticks(), [3, 7])
    line, = ax.plot([1, 10], [1, 10])
    assert ax.get_xlim()[0] <= 1 and ax.get_xlim()[1] >= 10
    line.remove()
    assert ax.get_xlim() == pytest.approx((2.25, 7.75))
    ax.set_xlim(0, 2)
    ax.boxplot([1, 4], positions=[4])
    assert ax.get_xlim() == (0, 2)


def test_boxplot_hidden_boxes_explicit_caps_and_legend_replay():
    _, ax = plt.subplots()
    old, = ax.plot([1, 2])
    with pytest.warns(DeprecationWarning):
        out = ax.boxplot([1, 2, 3, 5], vert=False, capwidths=.8, showbox=False, label='old')
    assert not out['boxes']
    old.remove()
    np.testing.assert_allclose(out['caps'][0].get_ydata(), [.6, 1.4])
    assert ax.core.line_count() == 1 and ax.core.scatter_options(0)['errorbar']['linewidth'] == 0
    assert ax.get_legend_handles_labels() == (out['medians'], ['old'])
    ax.legend(['new'])
    assert ax.core.scatter_options(0)['name'] == 'old'
    assert '>new<' in ax.figure.core.render_svg()[0]
    assert ax.get_legend_handles_labels() == (out['medians'], ['old'])


def test_boxplot_callback_during_setter_can_hide_and_replay(messages):
    _, ax = plt.subplots()
    old, = ax.plot([1, 2])
    out = ax.boxplot([1, 2, 3], patch_artist=True, capwidths=.1)
    box, = out['boxes']

    def nested_edit(message):
        sextant.set_message_handler(messages.append)
        ax.core.set_scatter_data(0, [2], [22])
        box.set_visible(False)
        old.remove()
        box.set_color('red')

    sextant.set_message_handler(nested_edit)
    box.set_label(r'$\alp$')
    assert not ax.core.scatter_visible(0) and not ax.core.line_visible(0)
    assert ax.core.scatter_options(0)['color'] == pytest.approx(_mpl.to_rgba('red'))
    np.testing.assert_equal(out['medians'][0].get_ydata(), [22, 22])
    np.testing.assert_allclose(ax.core.line_data(0).x[:2], [1.95, 2.05])


def test_boxplot_setter_records_concurrent_core_change(monkeypatch):
    _, ax = plt.subplots()
    old, = ax.plot([0, 1])
    out = ax.boxplot([1, 2, 3, 4, 100], patch_artist=True)
    original = type(ax.core).set_scatter_options

    def change(core, i, **kw):
        original(core, i, **kw)
        original(core, i, alpha=.25, errorbar={'box_line': 5})
        core.set_scatter_data(i, [2], [8])

    with monkeypatch.context() as m:
        m.setattr(type(ax.core), 'set_scatter_options', change)
        out['boxes'][0].set_facecolor('green')
    old.remove()
    assert ax.core.scatter_options(0)['alpha'] == .25
    assert ax.core.scatter_options(0)['errorbar']['box_line'] == 5
    np.testing.assert_equal(out['medians'][0].get_ydata(), [8, 8])
    np.testing.assert_equal(ax.core.scatter_data(0).x, [2])


def test_boxplot_scalar_label_once_and_duplicate_position_picks():
    fig, ax = plt.subplots()

    class Label:
        calls = 0

        def __str__(self):
            self.calls += 1
            return 'hello'

    label = Label()
    out = ax.boxplot([[1, 2], [1, 1, 2, 2, 100]], positions=[2, 2], label=label)
    assert len(out['fliers'][0].get_xdata()) == 0
    # Neither the cap lines nor the final limit-only scatter own the flier pick.
    assert twin_event(fig, ax, pick_object=ax.core.last_object()).artist is None
    oid = next(oid for _, oid, _ in ax._zorders._objects.values()
               if ax.core.find_object(oid) == (sextant.PickKind.SCATTER, 2))
    assert twin_event(fig, ax, pick_object=oid).artist is out['fliers'][1]
    out['fliers'][0].remove()
    ax.legend()
    assert label.calls == 1


def test_hexbin_pick_names_the_hexagon():
    fig, ax = plt.subplots()
    h = ax.hexbin([0, 1, 1], [0, 1, 1], gridsize=2, mincnt=1)
    assert len(h.get_array()) == 2
    for k in range(8):
        picked = twin_event(fig, ax, pick_kind=sextant.PickKind.HEATMAP_TRI, pick_object=ax.core.last_object(), pick_index=k)
        assert picked.artist is h and list(picked.ind) == [k // 4] and picked.sextant_event.pick_index == k
    d = ax.core.heatmap_tri_data(0)
    d.tri = np.asarray(d.tri)[::-1].copy()
    ax.core.set_heatmap_tri_data(0, d)
    picked = twin_event(fig, ax, pick_kind=sextant.PickKind.HEATMAP_TRI, pick_object=ax.core.last_object(), pick_index=0)
    assert list(picked.ind) == [1]


def test_hexbin_records_the_mesh_a_message_handler_left(monkeypatch):
    fig, ax = plt.subplots()
    h = ax.hexbin([1], [1], gridsize=2, mincnt=1)
    real = type(ax.core).set_heatmap_tri_options

    def noisy(core, i, **kw):  # as a handler called for a diagnostic of this command
        real(core, i, **kw)
        d = core.heatmap_tri_data(i)
        d.values = np.full(6, 7.0)
        core.set_heatmap_tri_data(i, d)

    with monkeypatch.context() as m:
        m.setattr(type(ax.core), "set_heatmap_tri_options", noisy)
        h.set_label("n")
    fig.colorbar(h)
    np.testing.assert_array_equal(h.get_array(), [7])


def test_an_empty_hexbin_takes_no_zorder_rank():
    _, ax = plt.subplots()
    (line,) = ax.plot([0, 1], zorder=2)
    empty = ax.hexbin([], [], gridsize=2, mincnt=1, zorder=1)
    line.set_color("red")
    assert ax.core.line_options(0)["zorder"] == 0 and empty.get_zorder() == 1


def test_cla_detaches_kept_handles():
    _, ax = plt.subplots()
    h, (line,) = ax.hexbin([1], [1], gridsize=2, mincnt=1), ax.plot([1, 2])
    ax.cla()
    new, (new_line,) = ax.hexbin([1], [1], gridsize=2, mincnt=1), ax.plot([1, 2])
    with pytest.raises(ValueError):
        h.set_array([99])
    with pytest.raises(ValueError):
        line.set_data([1, 2], [3, 4])
    np.testing.assert_array_equal(new.get_array(), [1])
    np.testing.assert_array_equal(new_line.get_ydata(), [1, 2])


def test_contour_replay_owns_grid_and_levels():
    _, ax = plt.subplots()
    x, y = np.arange(3.), np.arange(2.)
    z = np.arange(6.).reshape(3, 2).T  # the transpose passed to the core is already contiguous
    levels = np.array([1., 3.])
    cs = ax.contourf(x, y, z, levels)
    x += 1
    y += 2
    z += 3
    levels += 1
    cs.set_cmap('hot')
    data = ax.core.contour_data(0)
    np.testing.assert_array_equal(data.x, [0, 1, 2])
    np.testing.assert_array_equal(data.y, [0, 1])
    np.testing.assert_array_equal(data.z, [[0, 1], [2, 3], [4, 5]])
    np.testing.assert_array_equal(data.levels, [1, 3])


def test_tripcolor_hist2d_contour():
    rng = np.random.default_rng(1)
    ax = plt.gca()
    x, y = rng.random(30), rng.random(30)
    tc = ax.tripcolor(x, y, x + y)
    assert len(tc.get_array()) == 30
    counts, xe, ye, im = ax.hist2d(rng.normal(size=300), rng.normal(size=300), bins=6)
    assert counts.shape == (6, 6) and len(xe) == 7 and counts.sum() == 300
    g = np.linspace(-1, 1, 15)
    X, Y = np.meshgrid(g, g)
    cs = ax.contour(X, Y, X * X + Y * Y, 4)
    ax.clabel(cs)
    assert len(cs.levels) >= 3
    cf = ax.contourf(X * X + Y * Y, levels=[0, 0.5, 1, 2])
    assert cf.filled and not cs.filled
    cf.remove()
    assert ax.core.contour_count() == 1
    plt.close("all")
    plt.tripcolor(x, y, x)
    plt.hist2d(x, y)
    plt.contour(np.eye(4))
    ax = plt.figure().add_subplot(projection="3d")
    q = ax.quiver(*rng.random((6, 5)), length=0.5)
    assert q.get_segments().shape == (5, 2, 3)


def test_colorbar_replays_the_axes():
    ax = plt.gca()
    im = plt.imshow(np.eye(3))
    ax.set_title("t")
    im.set_data(np.full((3, 3), 0.5))
    cb = plt.colorbar(label="level")
    assert im._entry[2]["colorbar"] is True and im._entry[2]["name"] == "level"
    assert ax.core.heatmap_count() == 1 and ax.core.title() == "t"
    assert float(ax.core.heatmap_data(0).data.mean()) == pytest.approx(0.5)
    cb.set_label("renamed")
    assert im._entry[2]["name"] == "renamed"
    im.set_data(np.zeros((3, 3)))  # still addresses the replayed object
    assert ax.core.heatmap_data(0).data.sum() == 0


def test_colorbar_needs_a_mappable():
    plt.plot([0, 1])
    with pytest.raises(RuntimeError, match="colormapped"):
        plt.colorbar()


# --- axes decoration and state functions -----------------------------------------------

def test_state_functions():
    plt.plot([0, 10], [0, 5])
    plt.title("T", fontsize=12)
    plt.xlabel("X")
    plt.ylabel("Y")
    ax = plt.gca()
    assert (ax.get_title(), ax.get_xlabel(), ax.get_ylabel()) == ("T", "X", "Y")
    assert plt.xlim(0, 20) == (0.0, 20.0) and plt.xlim() == (0.0, 20.0)
    assert plt.ylim(bottom=-1)[0] == -1.0
    plt.xticks([0, 10, 20], ["a", "b", "c"])
    assert list(plt.xticks()) == [0, 10, 20]
    plt.grid(True, color="gray", alpha=0.5)
    ax.set(title="via set", xlim=(1, 2))
    assert ax.core.title() == "via set" and ax.core.xlim() == (1.0, 2.0)


def test_title_fontdict():
    plt.gca().set_title("x", {"fontsize": 20})
    assert plt.gca()._log[-1][1][1] == pytest.approx(20 * _mpl.PT)


# --- figures and subplots ---------------------------------------------------------------

def test_subplots_shapes():
    fig, ax = plt.subplots()
    assert isinstance(ax, _mpl.Axes)
    _, axs = plt.subplots(1, 2)
    assert axs.shape == (2,)
    _, axs = plt.subplots(2, 3, squeeze=False)
    assert axs.shape == (2, 3)
    _, a3 = plt.subplots(subplot_kw={"projection": "3d"})
    assert isinstance(a3, _mpl.Axes3D)


def test_add_subplot_positions():
    fig = plt.figure()
    a = fig.add_subplot(221)
    assert fig.add_subplot(2, 2, 1) is a
    wide = fig.add_subplot(2, 1, 2)  # half the grid: cells 3-4 of the 2x2
    assert fig.core.add_subplot((3, 4)) is wide.core
    with pytest.raises(ValueError, match="grid is 2x2"):
        fig.add_subplot(3, 3, 1)
    assert plt.gca() is not None


def test_figure_numbers_and_close():
    f1 = plt.figure()
    f2 = plt.figure("named")
    assert plt.figure(1) is f1 and plt.figure("named") is f2
    assert plt.get_fignums() == [1]
    plt.close(f2)
    plt.close(1)
    assert plt.get_fignums() == []


def test_figsize_and_dpi():
    fig = plt.figure()
    fig.gca().plot([0, 1])
    b = io.BytesIO()
    fig.savefig(b)
    assert png_size(b.getvalue()) == (640, 480)  # matplotlib's 6.4x4.8 at 100 dpi
    b = io.BytesIO()
    fig.savefig(b, dpi=50)
    assert png_size(b.getvalue()) == (320, 240)
    big = plt.figure(figsize=(2, 1), dpi=200)
    b = io.BytesIO()
    big.savefig(b)
    assert png_size(b.getvalue()) == (400, 200)
    assert big.get_size_inches().tolist() == [2.0, 1.0]


def test_savefig_svg(tmp_path):
    plt.plot([0, 1])
    plt.savefig(tmp_path / "a.svg", bbox_inches="tight")
    assert "<svg" in (tmp_path / "a.svg").read_text(encoding="utf-8")


@pytest.fixture
def svg_axes():
    fig = plt.figure(figsize=(1.6, 1.2), dpi=125, margins=dict.fromkeys(("left", "right", "top", "bottom"), 0))
    ax = fig.add_subplot(projection="3d", computed_zorder=False)
    ax.set_axis_off()
    ax.plot([0, 1], [0, 1], [0, 1], color="red", zorder=-2.5)
    ax.plot([0, 1], [1, 0], [1, 0], color="blue", zorder=3.5)
    return ax


def saved_svg(fig, **kw):
    buf = io.StringIO()
    fig.savefig(buf, format="svg", **kw)
    return buf.getvalue()


def svg_sizes(svg):
    # The embedded PNGs change resolution, not their placement in the SVG.
    return [png_size(base64.b64decode(data)) for data in re.findall(r'data:image/png;base64,([^"]+)', svg)]


def test_savefig_svg_dpi(svg_axes, tmp_path):
    fig = svg_axes.figure
    assert svg_sizes(saved_svg(fig)) == [(400, 300)] * 2  # default: twice the figure dpi
    assert svg_sizes(saved_svg(fig, dpi="figure")) == [(200, 150)] * 2
    path = tmp_path / "plot.SVG"
    report = plt.savefig(path, dpi=75)
    assert not report.raster_fallback
    assert svg_sizes(path.read_text(encoding="utf-8")) == [(120, 90)] * 2
    fig.savefig(tmp_path / ".svg", dpi=75)
    assert svg_sizes((tmp_path / ".svg").read_text(encoding="utf-8")) == [(120, 90)] * 2


def test_savefig_svg_vectorize(svg_axes):
    ax = svg_axes
    for target in (ax, [(ax, -2.5), (ax, 3.5)], [ax], ax.core):
        assert "<image" not in saved_svg(ax.figure, vectorize=target)
    svg = saved_svg(ax.figure, vectorize=(ax, 3.5), plane_image="warped")
    assert svg_sizes(svg) == [(400, 300)] and "rgb(0,0,255)" in svg
    ax.computed_zorder = True
    assert "<image" not in saved_svg(ax.figure, vectorize=(ax, 3.5))


def test_savefig_svg_raster_rules(svg_axes):
    ax, fig = svg_axes, svg_axes.figure
    # raster_res is in pyplot's dpi, as dpi= is: 100 is the core's 96.
    assert svg_sizes(saved_svg(fig, raster_res={ax: 100})) == [(160, 120)] * 2
    assert svg_sizes(saved_svg(fig, dpi=75, raster_res={(ax, 3.5): 150})) == [(120, 90), (240, 180)]
    assert "<image" not in saved_svg(fig, dpi=75, vectorize=True)
    assert svg_sizes(saved_svg(fig, dpi=75, vectorize=True, raster_res={ax: 100})) == [(160, 120)] * 2
    assert "<image" not in saved_svg(fig, dpi=75, raster_res={ax: 100}, vectorize=ax)
    assert svg_sizes(saved_svg(fig, dpi=75, vectorize=True, raster_res=150)) == [(240, 180)] * 2
    assert svg_sizes(saved_svg(fig, dpi=75, vectorize=True, raster_res=np.float32(75))) == [(120, 90)] * 2
    assert "<image" not in saved_svg(fig, dpi=75, raster_res=150, vectorize=True)


def test_savefig_svg_rule_errors(svg_axes):
    fig = svg_axes.figure
    with pytest.raises(ValueError, match="dpi"):
        saved_svg(fig, dpi=0)
    with pytest.raises(ValueError, match="Axes3D"):
        saved_svg(fig, vectorize=plt.figure().add_subplot(projection="3d"))
    with pytest.raises(TypeError, match="Axes3D"):
        saved_svg(fig, raster_res={plt.subplots()[1]: 96})
    with pytest.raises(TypeError, match="plane_image"):
        saved_svg(fig, plane_image="flat")
    with pytest.raises(ValueError, match=r"zorder 1\.5"):  # no artist there: not the next value's group
        saved_svg(fig, vectorize=[(svg_axes, 1.5)])
    with pytest.raises(ValueError, match=r"zorder 1\.5"):
        saved_svg(fig, raster_res={(svg_axes, 1.5): 96})
    svg_axes.computed_zorder = True  # both groups are now group 0: the earlier dpi is still checked
    with pytest.raises(ValueError, match="dpi"):
        saved_svg(fig, raster_res={(svg_axes, -2.5): 0, (svg_axes, 3.5): 150})
    assert svg_sizes(saved_svg(fig, raster_res={(svg_axes, -2.5): 100, (svg_axes, 3.5): 150})) == [(240, 180)]
    for bad, err in ((0, ValueError), (float("nan"), ValueError), (True, TypeError), ("96", TypeError)):
        with pytest.raises(err):
            saved_svg(fig, raster_res=bad)
    svg_axes.computed_zorder = False
    (gone,) = svg_axes.plot([0, 1], [0, 0], [0, 0], zorder=7.0)
    gone.remove()  # its rank stays, but no artist has 7.0 any more
    with pytest.raises(ValueError, match=r"zorder 7\.0"):
        saved_svg(fig, vectorize=(svg_axes, 7.0))
    with pytest.raises(TypeError, match="vectorize"):
        fig.savefig(io.BytesIO(), vectorize=svg_axes)  # PNG


def test_sca_and_layout_noops():
    fig, (a, b) = plt.subplots(1, 2)
    plt.sca(a)
    assert plt.gca() is a
    fig.tight_layout()
    fig.subplots_adjust(wspace=0.3)


# --- 3D ----------------------------------------------------------------------------------

@pytest.mark.parametrize('update', [False, True])
def test_scatter3d_replay_owns_coordinates(update):
    ax = plt.figure().add_subplot(projection='3d')
    xyz = np.arange(6.).reshape(3, 2)
    labels = ['a', 'b']
    points = ax.scatter(*xyz, c=xyz[0], hint_labels=labels)
    if update:
        xyz = xyz + 10
        points.set_data_3d(*xyz)
    expected = xyz.copy()
    xyz[:] = -1
    labels.reverse()
    points.set_cmap('hot')
    np.testing.assert_array_equal(points.get_data_3d(), expected)
    np.testing.assert_array_equal(ax.core.scatter3d_data(0).colors, [0, 1])
    assert ax.core.scatter3d_options(0)['hint_labels'] == ['a', 'b']


def test_scatter3d_owns_size_and_width_options():
    ax = plt.figure().add_subplot(projection='3d')
    sizes, width = np.array([4., 5.]), np.array(3.)
    points = ax.scatter([1, 2], [3, 4], c=[0, 1], sizes=sizes, edge_linewidth=width)
    sizes[:] = width[...] = 0
    points.set_cmap('hot')
    opts = ax.core.scatter3d_options(0)
    assert opts['sizes'] == [4, 5] and opts['edge_linewidth'] == 3


def test_path3d_resize_drops_per_point_options_on_replay():
    ax = plt.figure().add_subplot(projection='3d')
    x = np.arange(2.)
    opts = dict(err=sextant.ErrorBar3D(z_cap_lo=[.1, .2]), hint_labels=['a', 'b'], colors=x)
    points = ax.scatter(x, x, x, s=[4, 9], **opts)
    line, = ax.plot(x, x, x, **opts)
    y = np.arange(3.)
    points.set_data_3d(y, y, y)
    line.set_data_3d(y, y, y)
    points.set_cmap('hot')
    assert not ax.core.scatter3d_errorbar(0).any() and not ax.core.line3d_errorbar(0).any()
    assert not ax.core.scatter3d_options(0)['hint_labels'] and not ax.core.line3d_options(0)['hint_labels']
    assert ax.core.scatter3d_data(0).colors is None and ax.core.line3d_data(0).colors is None
    assert not ax.core.scatter3d_options(0)['sizes']


def test_path3d_rejected_resize_keeps_per_point_options():
    ax = plt.figure().add_subplot(projection='3d')
    points = ax.scatter([0, 1], [2, 3], [4, 5], c=[6, 7], s=[4, 9])
    with pytest.raises(ValueError, match='same length'):
        points.set_data_3d([1], [2, 3], [4])
    points.set_cmap('hot')
    np.testing.assert_array_equal(ax.core.scatter3d_data(0).colors, [6, 7])
    np.testing.assert_allclose(ax.core.scatter3d_options(0)['sizes'], np.array([2, 3]) * _mpl.PT)


def test_scatter3d_replay_owns_edge_and_errorbar_style():
    ax = plt.figure().add_subplot(projection='3d')
    edge = [1, 0, 0]
    style = {'linewidth': 2, 'color': [0, 0, 1]}
    points = ax.scatter([0, 1], [2, 3], c=[4, 5], edgecolor=edge, errorbar=style)
    edge[1] = 1
    style['linewidth'] = 7
    style['color'][0] = 1
    points.set_cmap('hot')
    opts = ax.core.scatter3d_options(0)
    assert opts['edgecolor'] == (1, 0, 0, 1)
    assert opts['errorbar']['linewidth'] == 2 and opts['errorbar']['color'] == (0, 0, 1, 1)


def test_scatter3d_set_data_3d_keeps_colours():
    ax = plt.figure().add_subplot(projection="3d")
    t = np.linspace(0, 1, 5)
    s = ax.scatter(t, t, t, c=t)
    s.set_data_3d(t + 1, t, t)  # same count: the colours stay, live and in the replay
    np.testing.assert_array_equal(ax.core.scatter3d_data(0).colors, t)
    np.testing.assert_array_equal(s.get_data_3d()[0], t + 1)
    ax._rebuild()
    np.testing.assert_array_equal(ax.core.scatter3d_data(0).colors, t)
    u = np.linspace(0, 1, 3)
    s.set_data_3d(u, u, u)  # another count: dropped from the core and the record
    assert ax.core.scatter3d_data(0).colors is None
    ax._rebuild()
    assert ax.core.scatter3d_data(0).colors is None


def test_3d_kinds():
    ax = plt.figure().add_subplot(projection="3d")
    t = np.linspace(0, 1, 10)
    ax.plot(t, t, t, label="path")
    ax.scatter(t, t, t, c=t, cmap="plasma")
    X, Y = np.meshgrid(np.arange(4.0), np.arange(3.0))  # 'xy'
    s = ax.plot_surface(X, Y, X + Y, cmap="viridis")
    Xi, Yi = np.meshgrid(np.arange(4.0), np.arange(3.0), indexing="ij")
    ax.plot_surface(Xi, Yi, Xi * Yi)
    assert ax.core.line3d_count() == 1 and ax.core.scatter3d_count() == 1 and ax.core.surface_count() == 2
    np.testing.assert_array_equal(ax.core.surface_data(0).heights, (X + Y).T)
    assert s._entry[2]["colormap"] is True
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 8), np.linspace(0, np.pi, 5))
    ax.plot_surface(np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v))  # not a grid
    assert ax.core.surface_tri_count() == 1
    assert ax.core.surface_tri_data(0).tri.shape == (2 * 7 * 4, 3)
    ax.plot_trisurf([0, 1, 0, 1], [0, 0, 1, 1], [0, 1, 1, 0], cmap="magma")
    assert ax.core.surface_tri_count() == 2


def test_bar3d_heights_in_input_order_and_replay():
    ax = plt.figure().add_subplot(projection="3d")
    first = ax.bar3d(0, 0, 0, 1, 1, 1)
    bars = ax.bar3d([2, 0, 1, 2, 1, 0], [1, 1, 0, 0, 1, 0], np.arange(6), 1, 1, np.arange(6) + 10)
    np.testing.assert_array_equal(bars.datavalues, np.arange(6) + 10)
    values = np.arange(6.) - 3
    bars.set_heights(values)
    values[:] = 0
    first.remove()
    data = ax.core.bar3d_data(0)
    np.testing.assert_array_equal(data.heights, [[2, -2], [-1, 1], [0, -3]])
    np.testing.assert_array_equal(data.bottoms, [[5, 1], [2, 4], [3, 0]])
    np.testing.assert_array_equal(bars.datavalues, np.arange(6) - 3)


def test_bar3d_set_heights_uses_live_grid():
    ax = plt.figure().add_subplot(projection="3d")
    bars = ax.bar3d([1, 0], 0, 0, 1, 1, 2)
    ax.core.set_bar3d_data(0, "xy", [3, 4], [5], [[6], [7]])
    with pytest.raises(ValueError):
        bars.set_heights([1, 2, 3])
    np.testing.assert_array_equal(bars.datavalues, [7, 6])
    bars.set_heights([9, 8])
    bars.set_label("edited")
    data = ax.core.bar3d_data(0)
    np.testing.assert_array_equal(data.u, [3, 4])
    np.testing.assert_array_equal(data.v, [5])
    np.testing.assert_array_equal(data.heights, [[8], [9]])
    assert data.bottoms is None

    ax.core.set_bar3d_data(0, "xy", [0], [1, 2, 3], [[4, 5, 6]])
    np.testing.assert_array_equal(bars.datavalues, [4, 5, 6])
    bars.set_heights([7, 8, 9])
    np.testing.assert_array_equal(ax.core.bar3d_data(0).heights, [[7, 8, 9]])
    bars.set_heights(2)
    np.testing.assert_array_equal(bars.datavalues, [2, 2, 2])


def test_bar3d_on_a_grid():
    ax = plt.figure().add_subplot(projection="3d")
    xs, ys = np.meshgrid([0.0, 1.0, 2.0], [0.0, 1.0], indexing="ij")
    x, y = xs.ravel(), ys.ravel()
    dz = np.arange(6.0) + 1
    ax.bar3d(x, y, np.full(6, 0.5), 0.8, 0.8, dz)
    d = ax.core.bar3d_data(0)
    np.testing.assert_array_equal(d.heights, dz.reshape(3, 2))
    np.testing.assert_array_equal(d.bottoms, np.full((3, 2), 0.5))
    np.testing.assert_allclose(d.u, [0.4, 1.4, 2.4])
    with pytest.raises(ValueError, match="grid"):
        ax.bar3d([0, 1, 5], [0, 3, 1], 0, 1, 1, [1, 2, 3])


def test_3d_view_and_labels():
    ax = plt.figure().add_subplot(111, projection="3d")
    ax.scatter([0, 1], [0, 1], [0, 1])
    ax.view_init(elev=20, azim=10)
    ax.set_proj_type("persp")
    ax.set_zlabel("Z")
    ax.set_zlim(-1, 1)
    cam = ax.core.camera()
    assert (cam["elevation"], cam["azimuth"]) == (20, 10) and cam["projection"] == "perspective"
    assert ax.get_zlabel() == "Z" and ax.get_zlim() == (-1.0, 1.0)
    with pytest.raises(ValueError, match="roll"):
        ax.view_init(roll=30)


def test_3d_colorbar():
    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")
    X, Y = np.meshgrid(np.arange(3.0), np.arange(3.0))
    s = ax.plot_surface(X, Y, X * Y, cmap="viridis")
    ax.view_init(10, 20)
    fig.colorbar(s)
    assert s._entry[2]["colorbar"] is True and ax.core.surface_count() == 1
    assert ax.core.camera()["elevation"] == 10  # the replay kept the view


def test_3d_scales():
    ax = plt.figure().add_subplot(projection="3d")
    ax.scatter([1, 10, 100], [1, 2, 3], [0.1, 1, 10])
    ax.set_xscale("log")
    ax.set_zscale("symlog", linthresh=2)
    assert (ax.get_xscale(), ax.get_yscale(), ax.get_zscale()) == ("log", "linear", "symlog")
    assert ax.core.xscale().value == "log" and ax.core.zscale().value == "symlog"
    assert ax.zaxis.get_scale() == "symlog"
    with pytest.raises(ValueError, match="'linear', 'log' and 'symlog'"):
        ax.set_yscale("logit")
    with pytest.raises(TypeError, match="unsupported"):
        ax.set_zscale("log", bogus=1)


def test_3d_aspect():
    ax = plt.figure().add_subplot(projection="3d")
    for name in ("equal", "equalxy", "equalxz", "equalyz", "auto"):
        ax.set_aspect(name)
        assert ax.get_aspect() == name and ax.core.aspect().value == name
    with pytest.raises(ValueError, match="'equalyz'"):
        ax.set_aspect(2.0)
    with pytest.raises(ValueError, match="'equalyz'"):
        ax.set_aspect("square")


def test_3d_axis_off_and_axis_visibility():
    ax = plt.figure().add_subplot(projection="3d")
    ax.scatter([0, 1], [0, 1], [0, 1])
    assert ax.axison
    ax.set_axis_off()
    assert not ax.axison and not ax.core.axis_visible() and not ax.core.box_visible("xy")
    ax.set_axis_on()
    assert ax.axison
    ax.zaxis.set_visible(False)
    assert not ax.zaxis.get_visible() and not ax.core.zaxis_visible()
    assert ax.xaxis.get_visible() and ax.yaxis.get_visible() and not ax.axison
    ax.zaxis.set_visible(True)
    ax.xaxis.set_visible(False)
    assert not ax.core.xaxis_visible() and ax.core.zaxis_visible()
    ax._rebuild()  # a replay (remove(), colorbar()) keeps it
    assert not ax.core.xaxis_visible()


def test_2d_axis_visibility():
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    ax.xaxis.set_visible(False)
    assert not ax.xaxis.get_visible() and not ax.core.xaxis_visible() and ax.core.yaxis_visible()
    ax.yaxis.set_visible(False)
    assert not ax.core.yaxis_visible()
    tw = ax.twinx()
    tw.yaxis.set_visible(False)  # the twin's own y axis
    assert not tw.core.yaxis_visible()
    assert not tw.xaxis.get_visible()  # its shared x axis is the host's
    pax = plt.figure().add_subplot(projection="polar")
    with pytest.raises(ValueError, match="r axis"):
        pax.yaxis.set_visible(False)


def test_3d_zaxis_formatter():
    ax = plt.figure().add_subplot(projection="3d")
    ax.scatter([0, 1], [0, 1], [0, 1])
    ax.zaxis.set_major_formatter("{x:.2f}")
    ax.xaxis.set_major_formatter("%.1f")
    calls = {e[0]: e[1] for e in ax._log}
    assert calls["set_ztick_format"] == ["%.2f"] and calls["set_xtick_format"] == ["%.1f"]


def test_3d_minorticks():
    ax = plt.figure().add_subplot(projection="3d")
    ax.minorticks_on()
    assert ax._style["minor_xticks"] and ax._style["minor_yticks"] and ax._style["minor_zticks"]
    ax.minorticks_off()
    assert not ax._style["minor_zticks"]


def test_3d_norm():
    from sextant.colors import LogNorm
    ax = plt.figure().add_subplot(projection="3d")
    v = np.array([-1.0, 0.0, 1.0, 10.0, 100.0])
    s = ax.scatter(v, v, v, c=v, norm=LogNorm())
    o = s._entry[2]
    assert _mpl._is_log(o["norm"]) and (o["vmin"], o["vmax"]) == (1.0, 100.0)  # no value <= 0
    X, Y = np.meshgrid(np.arange(1.0, 4.0), np.arange(1.0, 4.0))
    surf = ax.plot_surface(X, Y, X * Y, cmap="viridis", norm="log")
    o = surf._entry[2]
    assert _mpl._is_log(o["norm"]) and (o["vmin"], o["vmax"]) == (1.0, 9.0)
    tri = ax.plot_trisurf([0, 1, 0, 1], [0, 0, 1, 1], [0.5, 1, 2, 4], cmap="magma", norm=LogNorm(vmax=8))
    o = tri._entry[2]
    assert _mpl._is_log(o["norm"]) and (o["vmin"], o["vmax"]) == (0.5, 8.0)
    plain = ax.plot_surface(X, Y, X, color="r", norm="log")  # no cmap: unused, as matplotlib
    assert "norm" not in plain._entry[2]
    with pytest.raises(TypeError, match="norm"):
        ax.plot([0, 1], [0, 1], [0, 1], norm="log")
    p = ax.plot([0, 1, 2], [0, 1, 2], [0, 1, 2], colors=[1.0, 10.0, 100.0], norm="log")[0]
    assert _mpl._is_log(p._entry[2]["norm"]) and (p._entry[2]["vmin"], p._entry[2]["vmax"]) == (1.0, 100.0)
    s = ax.scatter([0, 1, 2], [0, 1, 2], [0, 1, 2], colors=[1.0, 10.0, 100.0], norm="log")  # sextant's c
    assert _mpl._is_log(s._entry[2]["norm"]) and s._entry[2]["vmin"] == 1.0
    s = ax.scatter([0, 1], [0, 1], [0, 1], c=[-1.0, 0.1], norm=LogNorm())  # one positive value
    lo, hi = s._entry[2]["vmin"], s._entry[2]["vmax"]
    assert 0 < lo < 0.1 < hi and math.isclose(lo * hi, 0.01)
    assert _mpl._is_log(ax.core.scatter3d_options(0)["norm"])  # what the core took
    ax.figure.savefig(io.BytesIO(), format="png")  # draws


def _scatter3d_png(c, norm):
    fig = plt.figure(figsize=(3, 3))
    ax = fig.add_subplot(projection="3d")
    ax.scatter([0.0, 1.0, 2.0][:len(c)], [0.0, 1.0, 2.0][:len(c)], [0.0, 1.0, 2.0][:len(c)], c=c, norm=norm,
               vmin=1.0, vmax=10.0, s=200)
    ax.set_xlim(-1, 3), ax.set_ylim(-1, 3), ax.set_zlim(-1, 3)
    ax.view_init(20, 30)
    return fig.core.render_rgba()


def test_3d_log_norm_hides_nonpositive_values():
    # The marker coloured -1 is not drawn under a log norm: the frame equals one without it. Within 1 per
    # channel: CI's arm64 macOS renderer gives two renders of one scene a few pixels off by 1.
    def diff(a, b):
        return int(np.abs(a.astype(int) - b.astype(int)).max())

    assert diff(_scatter3d_png([2.0, 5.0, -1.0], "log"), _scatter3d_png([2.0, 5.0], "log")) <= 1
    assert diff(_scatter3d_png([2.0, 5.0, 8.0], "log"), _scatter3d_png([2.0, 5.0], "log")) > 1


# --- events -------------------------------------------------------------------------------

def test_mpl_event_translation():
    fig, ax = plt.subplots()
    h = ax.plot([0, 1, 2], [0, 1, 0])[0]
    e = types.SimpleNamespace(
        kind=sextant.EventKind.PICK, x=10.0, y=100.0, inaxes=ax.core, has_data=True, xdata=1.0,
        ydata=1.0, key="", double_click=False, button=1, scroll_y=0.0, width=0, height=0,
        pick_kind=sextant.PickKind.LINE, pick_object=ax.core.last_object(), pick_index=1,
        pick_plane=0)
    m = _mpl.MplEvent(fig, "pick_event", e)
    assert m.inaxes is ax and m.artist is h and list(m.ind) == [1]
    assert m.button == 3  # sextant's right button is matplotlib's 3
    assert m.y == 480 - 100  # from the bottom
    e.kind, e.scroll_y = sextant.EventKind.SCROLL, -2.0
    m = _mpl.MplEvent(fig, "scroll_event", e)
    assert m.button == "down" and m.step == -2.0


@pytest.mark.parametrize("kind", ["scalar", "rgb", "mesh", "hist2d"])
def test_image_pick_indexes_the_pyplot_array(kind):
    fig, ax = plt.subplots()
    if kind == "hist2d":
        im = ax.hist2d([0.1, 0.5], [0.3, 0.9], bins=(3, 2))[3]
    elif kind == "mesh":
        im = ax.pcolormesh([0, 1, 2, 4], [0, 1, 2], np.ones((2, 3)))
    else:
        im = ax.imshow(np.ones((2, 3, 3) if kind == "rgb" else (2, 3)))
    picked = twin_event(fig, ax, pick_kind=sextant.PickKind.HEATMAP, pick_object=ax.core.last_object(),
                        pick_row=1, pick_col=1, pick_rows=3, pick_cols=2, pick_index=3)
    assert picked.artist is im and list(picked.ind) == [4]
    assert picked.sextant_event.pick_index == 3


def test_image_pick_uses_drawn_width_after_core_resize():
    fig, ax = plt.subplots()
    im = ax.imshow(np.zeros((2, 3)))
    # A panel edit leaves the replay width at 3. Pick (x=3, y=1) at width 5,
    # then resize again before dispatching the queued pick.
    ax.core.set_heatmap_data(0, np.zeros((5, 2)), (0, 5), (0, 2))
    event = dict(pick_kind=sextant.PickKind.HEATMAP, pick_object=ax.core.last_object(),
                 pick_row=3, pick_col=1, pick_rows=5, pick_cols=2, pick_index=7)
    ax.core.set_heatmap_data(0, np.zeros((7, 2)), (0, 7), (0, 2))
    picked = twin_event(fig, ax, **event)
    assert picked.artist is im and list(picked.ind) == [8]
    assert picked.sextant_event.pick_index == 7


def test_pick_finds_fills_and_stack_layers():
    # A press inside a fill is a pick of kind "fill" with the segment as its index;
    # inside a stack, of kind "stack" with the layer.
    fig, ax = plt.subplots()
    band = ax.fill_between([0, 1, 2], [0, 1, 0], [2, 3, 2])
    layers = ax.stackplot([0, 1, 2], [1, 1, 1], [2, 2, 2])
    stack_id = ax.core.last_object()
    picked = twin_event(fig, ax, pick_kind=sextant.PickKind.FILL, pick_object=stack_id - 1, pick_index=1)
    assert picked.artist is band and list(picked.ind) == [1]
    for k in range(2):
        m = twin_event(fig, ax, pick_kind=sextant.PickKind.STACK, pick_object=stack_id, pick_index=k)
        assert m.artist is layers[k] and list(m.ind) == [k]


@window
def test_canvas_mpl_connect():
    fig, ax = plt.subplots()
    got = []
    cid = fig.canvas.mpl_connect("close_event", got.append)
    fig.show(block=False)
    fig.core.close()
    fig.canvas.flush_events()
    assert len(got) == 1 and got[0].name == "close_event" and got[0].canvas is fig.canvas
    fig.canvas.mpl_disconnect(cid)
    with pytest.raises(TypeError):
        fig.canvas.mpl_connect("draw_event", print)


def twin_event(fig, host, **fields):
    e = dict(kind=sextant.EventKind.PICK, x=10.0, y=100.0, inaxes=host.core, has_data=True, xdata=1.0,
             ydata=2.0, x2data=math.nan, y2data=math.nan, key="", double_click=False, button=0,
             scroll_y=0.0, width=0, height=0, pick_kind=sextant.PickKind.LINE, pick_object=0,
             pick_index=0, pick_plane=0, pick_twin=0, cell_id=host.cell_id())
    e.update(fields)
    return _mpl.MplEvent(fig, "pick_event", types.SimpleNamespace(**e))


def test_pick_routes_to_the_original_cell_and_layer():
    fig, hosts = plt.subplots(1, 2)
    for i, host in enumerate(hosts):
        own, = host.plot([0, 1])
        oid = host.core.last_object()
        assert twin_event(fig, host, pick_twin=1, pick_object=oid).artist is None
        layers = (host, host.twinx(), host.twiny())
        for layer, ax in enumerate(layers):
            artist = ax.plot([1, 0])[0] if layer else own
            # Even an inconsistent legacy position must not redirect a pick.
            event = twin_event(fig, host, axes=2 - i, pick_twin=layer, pick_object=ax.core.last_object())
            assert event.cell_id == ax.cell_id() == host.cell_id()
            assert event.inaxes is layers[-1] and event.artist is artist
        missing = twin_event(fig, host, axes=i + 1, inaxes=None, cell_id=99999, pick_object=oid)
        assert missing.inaxes is None and missing.artist is None


def test_events_over_a_twin_report_the_twin():
    fig, ax = plt.subplots()
    own = ax.plot([0, 1], [0, 1])[0]
    own_id = ax.core.last_object()
    tw = ax.twinx()
    theirs = tw.plot([0, 1], [5, 6])[0]
    their_id = tw.core.last_object()
    # matplotlib's inaxes is the topmost axes, with ydata in its coordinates.
    m = twin_event(fig, ax, y2data=5.5, pick_object=own_id)
    assert m.inaxes is tw and m.xdata == 1.0 and m.ydata == 5.5
    # A pick on the twin's object (pick_twin=1) finds the twin's artist, not the host's.
    assert m.artist is own
    assert twin_event(fig, ax, pick_twin=1, pick_object=their_id).artist is theirs
    # An id the axes no longer has (or a plane's object) finds no artist.
    assert twin_event(fig, ax, pick_object=their_id).artist is None
    assert twin_event(fig, ax, pick_object=own_id, pick_plane=7).artist is None
    ty = ax.twiny()
    m = twin_event(fig, ax, x2data=7.0, y2data=5.5)
    assert m.inaxes is ty and m.xdata == 7.0 and m.ydata == 2.0  # the last twin made is on top


# --- scales, ticks, sharing, twins, aspect (sextant 1.2) -------------------------------------

def test_scales_like_matplotlib():
    fig, ax = plt.subplots()
    ax.set_xscale("log", base=2, nonpositive="clip", subs=[2])
    assert ax.get_xscale() == "log" and ax.xaxis.get_scale() == "log"
    plt.yscale("symlog", linthresh=0.1)
    assert ax.get_yscale() == "symlog" and ax.core.yscale() == "symlog"
    with pytest.raises(ValueError, match="'linear', 'log' and 'symlog'"):
        ax.set_xscale("logit")
    with pytest.raises(TypeError):
        ax.set_xscale("log", basex=2)


@pytest.mark.parametrize("fn, scales", [("semilogx", ("log", "linear")), ("semilogy", ("linear", "log")),
                                        ("loglog", ("log", "log"))])
def test_semilog_and_loglog(fn, scales):
    lines = getattr(plt, fn)([1, 10, 100], [1, 10, 100], "r--", base=10)
    ax = plt.gca()
    assert (ax.get_xscale(), ax.get_yscale()) == scales and ax.core.line_count() == 1
    assert len(lines) == 1


@pytest.mark.parametrize("fmt, printf", [("{x:.1f}", "%.1f"), ("{x:+.2e} V", "%+.2e V"), ("{x}%", "%g%%"),
                                         ("{x:d}", "%.0f"), ("%.3g", "%.3g"), ("{{{x:g}}}", "{%g}")])
def test_tick_formats_become_printf(fmt, printf):
    assert _mpl._printf_format(fmt) == printf


def test_major_formatter():
    fig, ax = plt.subplots()
    class FormatStrFormatter:  # matplotlib's, by name and .fmt
        fmt = "%.1f"

    ax.xaxis.set_major_formatter("{x:.2f}")
    ax.yaxis.set_major_formatter(FormatStrFormatter())
    calls = [e for e in ax._log if e[0].endswith("tick_format")]
    assert calls == [["set_xtick_format", ["%.2f"], {}], ["set_ytick_format", ["%.1f"], {}]]

    class FuncFormatter:
        pass

    with pytest.raises(TypeError, match="FuncFormatter"):
        ax.xaxis.set_major_formatter(FuncFormatter())
    with pytest.raises(ValueError):
        ax.xaxis.set_major_formatter("{pos}")
    with pytest.raises(ValueError):
        ax.xaxis.set_major_formatter("{x:,}")


def test_minorticks_and_minor_grid():
    fig, ax = plt.subplots()
    plt.minorticks_on()
    assert ax._style["minor_xticks"] is True and ax._style["minor_yticks"] is True
    ax.grid(True)
    ax.grid(which="minor", color="red")
    assert ax._log[-1] == ["grid", [True], {"minor": True, "minor_color": (1.0, 0.0, 0.0, 1.0)}]
    ax.grid(color="0.5")  # a later major grid() keeps the minor lines
    assert ax._log[-1][2]["minor"] is True and ax._log[-1][2]["color"] == (0.5, 0.5, 0.5, 1.0)
    ax.grid(False, which="both")
    assert ax._log[-1][1] == [False] and ax._log[-1][2]["minor"] is False
    plt.minorticks_off()
    assert ax._style["minor_xticks"] is False
    with pytest.raises(ValueError):
        ax.grid(which="sub")


@pytest.mark.parametrize("how, x_groups", [
    (True, [[(0, 0), (0, 1), (1, 0), (1, 1)]]), ("all", [[(0, 0), (0, 1), (1, 0), (1, 1)]]),
    ("col", [[(0, 0), (1, 0)], [(0, 1), (1, 1)]]), ("row", [[(0, 0), (0, 1)], [(1, 0), (1, 1)]])])
def test_subplots_share(how, x_groups, recwarn):
    fig, axs = plt.subplots(2, 2, sharex=how)
    for i, (r, c) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        axs[r, c].set_xlim(i, i + 10)
        for group in x_groups:
            if (r, c) in group:
                assert all(axs[g].get_xlim() == (i, i + 10) for g in group)
            else:
                assert all(axs[g].get_xlim() != (i, i + 10) for g in group)
    assert not recwarn.list  # no more "not supported" warning


def test_margins_and_fixed_limits():
    _, ax = plt.subplots()
    ax.plot([0, 10], [10, 30])
    assert plt.margins() == (0.05, 0.05)
    assert plt.margins(0.1) is None
    assert ax.margins() == (0.1, 0.1)
    assert ax.margins(0.2, 0.3, tight=False) is None
    assert ax.get_xlim() == (-2, 12) and ax.get_ylim() == (4, 36)
    ax.set_xlim(2, 5)
    ax.margins(x=0)
    plt.margins(y=0.1)
    assert (ax.get_xmargin(), ax.get_ymargin()) == (0, 0.1)
    assert ax.get_xlim() == (2, 5) and ax.get_ylim() == (8, 32)
    assert ax.set_xmargin(0.4) is None and ax.set_ymargin(0.5) is None
    assert ax.margins() == (0.4, 0.5)
    ax.cla()
    assert ax.margins() == (0.05, 0.05)


def test_margins_reject_bad_arguments():
    _, ax = plt.subplots()
    with pytest.warns(UserWarning, match="tight"):
        ax.margins(tight=False)
    with pytest.raises(TypeError):
        ax.margins(0.1, x=0.2)
    with pytest.raises(TypeError):
        plt.margins(0.1, 0.2, y=0.3)
    with pytest.raises(TypeError):
        ax.margins(0, 0, 0)
    with pytest.raises(ValueError):
        ax.margins(x=-0.1)
    with pytest.raises(ValueError):
        ax.set_ymargin(np.nan)
    assert ax.margins() == (0.05, 0.05)


@pytest.mark.parametrize('axis', ['x', 'y', 'z'])
def test_replay_freezes_limits_under_the_live_scale(axis):
    if axis == 'z':
        ax = plt.figure().add_subplot(111, projection='3d')
        line, = ax.plot([1, 2], [1, 2], [-2, 3])
    else:
        _, ax = plt.subplots()
        line, = ax.plot([-2, 3], [-2, 3])
    getattr(ax, f'set_{axis}scale')('log')
    getattr(ax.core, f'set_{axis}scale')('linear')  # panel change, outside pyplot
    ax.autoscale(False, axis)
    limits = getattr(ax, f'get_{axis}lim')
    frozen = limits()
    assert frozen[0] < 0
    line.set_label('updated')
    assert getattr(ax, f'get_{axis}scale')() == 'linear'
    assert limits() == frozen


def test_replay_keeps_external_scale_options_after_unsharing():
    _, (a, b) = plt.subplots(1, 2, sharex=True)
    line, = a.plot([1, 2])
    a.set_xscale('log')
    b.core.set_xscale('symlog', base=2, linthresh=3, linscale=4)
    b.set_xlim(-5, 5)
    b.remove()
    line.set_color('red')
    assert a.get_xlim() == (-5, 5)
    assert a.get_xscale() == 'symlog'
    assert a.core._sampling_view(True, False)[2:] == (2, 3, 4)


@pytest.mark.parametrize('external', [False, True])
def test_replay_after_sharing_skips_superseded_datalim(external):
    _, (a, b) = plt.subplots(1, 2)
    line, = a.plot([1, 2])
    a.set_aspect('equal', 'datalim')
    (a.core if external else a).set_aspect(2, 'box')
    a.sharex(b)
    a.sharey(b)
    line.set_color('red')
    assert (a.get_aspect(), a.get_adjustable()) == (2, 'box')
    line.remove()
    assert (a.get_aspect(), a.get_adjustable()) == (2, 'box')


def test_autoscale_freeze_tight_and_replay():
    _, ax = plt.subplots()
    line, = ax.plot([0, 10], [0, 20])
    assert plt.autoscale(False) is None
    ax.plot([10, 20], [20, 40])
    assert ax.autoscale(None) is None
    assert ax.get_xlim() == (-0.5, 10.5) and ax.get_ylim() == (-1, 21)
    ax.autoscale(axis="x", tight=True)
    assert plt.margins() == (0, 0.05)
    line.set_color("red")  # replay must not freeze at the new bounds
    assert ax.get_xlim() == (0, 20) and ax.get_ylim() == (-1, 21)
    plt.autoscale(axis="y", tight=False)
    assert ax.get_ylim() == (-2, 42)
    ax.autoscale(False, "y", tight=True)
    assert ax.get_ylim() == (-2, 42) and ax.get_ymargin() == 0.05  # nothing follows, so no change
    ax.set_xmargin(0.1)
    ax.autoscale(None, "y", tight=True)  # None takes both axes, whatever `axis` says
    assert ax.margins() == (0, 0)
    plt.autoscale()
    assert ax.get_ylim() == (0, 40)
    with pytest.raises(ValueError, match="axis"):
        ax.autoscale(axis="z")


def test_autoscale_keeps_an_inverted_axis():
    _, ax = plt.subplots()
    ax.imshow([[1, 2], [3, 4]])
    ax.autoscale()
    assert ax.get_xlim() == (-0.5, 1.5) and ax.get_ylim() == (1.5, -0.5)
    ax.cla()
    line, = ax.plot([0, 10], [0, 20])
    ax.set_xlim(5, 1)
    ax.autoscale(axis="x", tight=True)
    assert ax.get_xlim() == (10, 0) and ax.get_ylim() == (-1, 21)
    line.set_color("red")
    assert ax.get_xlim() == (10, 0)
    polar = plt.figure().add_subplot(projection="polar")
    polar.plot([0, 1], [2, 5])
    polar.set_ylim(3, 1)
    polar.autoscale()
    assert polar.get_ylim() == (5, 0)


def test_one_polar_limit_survives_a_replay_without_data():
    ax = plt.figure().add_subplot(projection="polar")
    line, = ax.plot([0, 1], [0, 5])
    ax.set_rmin(1)
    assert ax.get_ylim() == (1, 5)
    ax.set_rmax(4)
    ax.autoscale()
    line.remove()
    assert ax.get_ylim() == (0, 1)


def test_margins_own_values_on_replay():
    _, ax = plt.subplots()
    line, = ax.plot([0, 10], [0, 20])
    amount = np.array(0.3)
    ax.margins(amount)
    amount[...] = 0.8
    ax.autoscale(axis="y", tight=True)
    line.set_color("red")
    assert ax.margins() == (0.3, 0) and ax.get_xlim() == (-3, 13) and ax.get_ylim() == (0, 20)


def test_margins_share_groups_merge_and_replay():
    _, (a, b, c, d) = plt.subplots(1, 4)
    line, = a.plot([0, 10], [0, 20])
    a.sharex(b)
    c.sharex(d)
    a.margins(0.1, 0.2)
    a.set_xlim(1, 2)
    d.set_xmargin(0.3)
    b.sharex(c)  # both members of the first group take the second's settings
    assert a.margins() == (0.3, 0.2)
    amount = np.array(0.4)
    b.set_xmargin(amount)
    amount[...] = 0.8
    line.set_color("red")
    assert d.get_xmargin() == 0.4 and d.get_xlim() == (-4, 14)
    assert b.get_ymargin() == 0.05 and a.get_ylim() == (-4, 24)
    a.autoscale(axis="x")
    b.autoscale(False, "x")
    line.set_color("green")
    c.plot([0, 20], [0, 10])
    assert d.get_xlim() == (-4, 14)
    c.autoscale(axis="x")
    c.cla()
    line.set_color("blue")
    a.plot([10, 20], [0, 10])
    assert a.margins() == (0.05, 0.2) and d.get_xlim() == (-1, 21)


def test_margins_twins_and_shared_autoscale():
    _, (a, b) = plt.subplots(1, 2, sharey=True)
    a.margins(0.1, 0.2)
    right, top = a.twinx(), b.twiny()
    assert right.margins() == (0.1, 0.05) and top.margins() == (0.05, 0.2)
    line, = top.plot([0, 10], [0, 20])
    top.set_ylim(1, 2)
    right.set_xmargin(0.3)
    a.autoscale(axis="y", tight=True)
    line.set_color("red")
    assert a.margins() == (0.3, 0) and b.get_ylim() == (0, 20)
    top.set_ymargin(0.4)
    assert a.get_ylim() == (-8, 28)
    b.clear()
    line.set_color("blue")
    assert top.get_ymargin() == 0.05 and a.get_ylim() == (-1, 21)


def test_autoscale_3d():
    ax = plt.figure().add_subplot(111, projection="3d")
    ax.plot([0, 10], [0, 20], [0, 30])
    plt.autoscale(False)
    ax.plot([10, 20], [20, 40], [30, 60])
    assert ax.get_zlim() == (-1.5, 31.5)
    ax.autoscale(axis="z", tight=True)
    assert ax.get_xlim() == (-0.5, 10.5) and ax.get_ylim() == (-1, 21) and ax.get_zlim() == (-3, 63)
    ax.set_zlim(1, 2)
    plt.autoscale()
    assert ax.get_xlim() == (-1, 21) and ax.get_ylim() == (-2, 42) and ax.get_zlim() == (-3, 63)
    with pytest.raises(ValueError, match="axis"):
        ax.autoscale(axis="r")


def test_autoscale_polar_only_changes_radius():
    ax = plt.figure().add_subplot(111, projection="polar")
    ax.set_xlim(0, math.pi)
    ax.plot([0, 1], [0, 5])
    plt.autoscale(False)
    ax.plot([0, 1], [5, 10])
    ax.autoscale(axis="x")
    assert ax.get_ylim() == (0, 5)
    ax.autoscale(axis="y", tight=True)
    assert ax.get_ylim() == (0, 10) and ax.get_xlim() == pytest.approx((0, math.pi))
    with pytest.raises(ValueError, match="axis"):
        ax.autoscale(axis="z")


@pytest.mark.parametrize("projection", ["3d", "polar"])
def test_margins_only_in_2d(projection):
    ax = plt.figure().add_subplot(111, projection=projection)
    with pytest.raises(NotImplementedError, match="2D"):
        ax.margins()
    with pytest.raises(NotImplementedError, match="2D"):
        plt.margins(0.1)
    with pytest.raises(NotImplementedError, match="2D"):
        ax.set_ymargin(0.2)


def test_subplots_share_y_and_bad_value():
    fig, axs = plt.subplots(1, 3, sharey=True)
    axs[2].set_ylim(-1, 1)
    assert axs[0].get_ylim() == (-1, 1)
    with pytest.raises(ValueError, match="sharex"):
        plt.subplots(2, 2, sharex="diagonal")


def test_add_subplot_and_axes_share():
    fig = plt.figure()
    a = fig.add_subplot(211)
    b = fig.add_subplot(212, sharex=a)
    c = plt.figure().add_subplot(111)
    a.set_xlim(3, 4)
    assert b.get_xlim() == (3, 4)
    b.sharey(a)
    a.set_ylim(5, 6)
    assert b.get_ylim() == (5, 6)
    with pytest.raises(ValueError):
        c.sharex(a)
    with pytest.raises(ValueError, match="2D axes only"):
        plt.figure().add_subplot(111, projection="3d", sharex=a)




def test_tick_rotation_aliases_and_replay():
    fig, ax = plt.subplots()
    plt.tick_params(rotation="vertical")
    assert ax._style["xtick_rotation"] == ax._style["ytick_rotation"] == 90
    ax.tick_params(axis="x", which="both", labelrotation=("default", -35))
    ax.tick_params(which="minor", rotation=12)
    ax.plot([1, 2])[0].remove()
    svg = fig.core.render_svg()[0]
    assert "rotate(35)" in svg and "rotate(-90)" in svg
    ax.yaxis.set_tick_params(rotation=15, labelrotation="horizontal")
    assert ax._style["ytick_rotation"] == 0
    with pytest.raises(NotImplementedError, match="auto"):
        ax.tick_params(labelrotation=("auto", 45))
    with pytest.raises(ValueError, match="mode"):
        ax.tick_params(labelrotation=("other", 45))
    with pytest.raises(ValueError):
        ax.tick_params(rotation=np.inf)
    ax.tick_params(length=3)  # a rejected angle must not poison the style
    assert ax._style["xtick_rotation"] == -35
    ax.cla()
    assert "rotate(35)" not in fig.core.render_svg()[0]


def test_tick_rotation_labels_and_pyplot():
    fig, ax = plt.subplots()
    assert plt.xticks(rotation=45) is None  # automatic ticks
    assert "rotate(-45)" in fig.core.render_svg()[0]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["one", "two"], rotation="vertical")
    ax.set_yticklabels(["low", "high"], rotation=-30)
    svg = fig.core.render_svg()[0]
    assert "rotate(-90)" in svg and "rotate(30)" in svg
    assert list(plt.yticks(rotation="horizontal")) == [0, 1]
    assert "rotate(30)" not in fig.core.render_svg()[0]
    with pytest.raises(TypeError, match="rotation"):
        ax.set_xticks([0, 1], rotation=30)


def test_tick_rotation_modes():
    _, ax = plt.subplots()
    ax.tick_params(labelrotation=["default", 30])
    assert ax._style["xtick_rotation"] == 30
    ax.tick_params(labelrotation="default")
    assert ax._style["xtick_rotation"] == 0
    with pytest.raises(NotImplementedError, match="auto"):
        ax.tick_params(labelrotation="auto")


def test_tick_labels_change_together_or_not_at_all():
    _, ax = plt.subplots()
    ax.set_xticks([0, 1], ["a", "b"])
    with pytest.raises(TypeError):
        ax.set_xticklabels(123, rotation=45)
    assert "xtick_rotation" not in ax._style
    with pytest.raises(ValueError):
        ax.set_xticklabels(["c", "d"], rotation=np.nan)
    assert [t.get_text() for t in ax.get_xticklabels()] == ["a", "b"]
    with pytest.raises(ValueError, match="1 labels for 2"):
        ax.set_xticklabels(["c"], rotation=45)
    right = ax.twinx()
    for a in (ax, right):
        with pytest.raises(NotImplementedError, match="minor"):
            a.set_xticklabels(["c", "d"], minor=True, rotation=45)
    with pytest.raises(NotImplementedError, match="auto"):
        ax.tick_params(which="minor", labelrotation="auto")
    assert [t.get_text() for t in ax.get_xticklabels()] == ["a", "b"]
    plt.xticks(minor=True, rotation=45)
    plt.yticks(minor=True, rotation=45)
    assert not any(a._style.get(f"{k}tick_rotation") for a in (ax, right) for k in "xy")


@pytest.mark.parametrize('axis', ['x', 'y'])
def test_unsupported_tick_text_leaves_labels_and_rotation_alone(axis):
    _, ax = plt.subplots()
    ticks = getattr(plt, f'{axis}ticks')
    ticks([0, 1], ['a', 'b'])
    set_labels = getattr(ax, f'set_{axis}ticklabels')
    for options in (dict(ha='right'), dict(fontdict={'ha': 'right'})):
        with pytest.raises(TypeError, match='ha'):
            set_labels(['c', 'd'], rotation=45, **options)
    with pytest.raises(TypeError, match='ha'):
        ticks(rotation=45, ha='right')
    assert [t.get_text() for t in getattr(ax, f'get_{axis}ticklabels')()] == ['a', 'b']
    assert f'{axis}tick_rotation' not in ax._style


@pytest.mark.parametrize('projection, axis', [(None, 'x'), ('polar', 'y'), ('3d', 'z')])
def test_minor_tick_positions_never_replace_major_ticks(projection, axis):
    ax = plt.figure().add_subplot(projection=projection)
    setter = getattr(ax, f'set_{axis}ticks')
    setter([1, 2], ['a', 'b'], minor=False)
    before = len(ax._log)
    with pytest.raises(NotImplementedError, match='minor'):
        setter([], minor=True)
    if projection is None:
        ax.twinx()
        with pytest.raises(NotImplementedError, match='minor'):
            plt.xticks([3], ['c'], minor=True)
    assert len(ax._log) == before
    assert list(getattr(ax, f'_{axis}ticks')) == [1, 2]
    assert getattr(ax, f'_{axis}ticklabels') == ['a', 'b']


def test_tick_label_rotation_in_fontdict():
    _, ax = plt.subplots()
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["a", "b"], fontdict={"rotation": 45})
    assert ax._style["xtick_rotation"] == 45
    ax.set_xticklabels(["a", "b"], fontdict={"rotation": 45}, rotation=30)
    assert ax._style["xtick_rotation"] == 45  # fontdict wins, as in matplotlib


def test_tick_rotation_none_is_horizontal():
    _, ax = plt.subplots()
    ax.set_xticks([0, 1])
    for level in (lambda: plt.xticks(rotation=None), lambda: ax.tick_params(labelrotation=None),
                  lambda: ax.set_xticklabels(["a", "b"], rotation=None)):
        plt.xticks(rotation=45)
        level()
        assert ax._style["xtick_rotation"] == 0


def test_tick_labels_need_ticks():
    _, ax = plt.subplots()
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    for setter, read in ((plt.xticks, plt.xticks), (plt.yticks, plt.yticks)):
        with pytest.raises(TypeError, match="need ticks"):
            setter(labels=["only"])
        assert list(read()) == [0, 1]


@pytest.mark.parametrize("projection", [None, "polar"])
def test_empty_tick_labels_hide_the_numbers(projection):
    fig = plt.figure()
    ax = fig.add_subplot(projection=projection)
    ax.set_yticks([0.123, 0.877])
    assert "0.877" in fig.core.render_svg()[0]
    ax.set_yticklabels([])
    assert "0.877" not in fig.core.render_svg()[0]
    assert ax._style.get("show_yticks", True)


@pytest.mark.parametrize("projection", [None, "polar"])
def test_ticks_own_their_arrays_and_labels(projection):
    fig = plt.figure()
    ax = fig.add_subplot(projection=projection)
    at = np.array([0.5, 1.0])
    ax.set_yticks(at)
    ax.set_yticklabels(iter(["low", "high"]))
    svg = fig.core.render_svg()[0]
    assert "low" in svg and "high" in svg
    at[1] = 10
    plt.yticks()[1] = 10
    assert list(plt.yticks()) == [0.5, 1]
    ax.plot([0, 1], [0, 1])[0].remove()
    assert fig.core.render_svg()[0] == svg


def test_a_twin_reads_the_shared_ticks():
    plt.subplots()
    plt.xticks([0, 1])
    plt.twinx()
    assert list(plt.xticks(rotation=45)) == [0, 1]


def test_tick_rotation_twin():
    fig, ax = plt.subplots()
    ax.tick_params(axis="y", rotation=20)
    right = ax.twinx()
    right.tick_params(rotation=40)
    right.tick_params(axis="y", rotation=60)
    right.plot([1, 2])[0].remove()
    svg = fig.core.render_svg()[0]
    assert all(f"rotate(-{a})" in svg for a in (20, 40, 60))
    right.set_xticks([0.5])
    right.set_xticklabels(["middle"], rotation=15)
    assert ax._style["xtick_rotation"] == 15 and "xtick_rotation" not in right._style


def test_locator_params_counts_auto_and_explicit_ticks():
    fig, ax = plt.subplots()
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    default = fig.core.render_svg()[0]
    assert plt.locator_params(nbins=2) is None
    assert fig.core.render_svg()[0].count("<text ") == 6  # 0, 5, 10 on both axes
    ax.locator_params(axis="y", nbins=4)
    ax.locator_params(tight=False)  # without nbins, leave the targets alone
    assert fig.core.render_svg()[0].count("<text ") == 8
    ax.plot([1, 2])[0].remove()
    assert fig.core.render_svg()[0].count("<text ") == 8
    ax.locator_params(nbins="auto")
    assert fig.core.render_svg()[0] == default
    ax.set_xticks([3], ["fixed"])
    ax.locator_params(axis="x", nbins=2)
    assert "fixed" in fig.core.render_svg()[0]


def test_locator_params_tight_and_errors():
    _, ax = plt.subplots()
    ax.plot([0, 10], [0, 10])
    ax.margins(0.2)
    ax.set_ylim(2, 3)
    ax.locator_params(tight=True, nbins=3)
    assert ax.margins() == (0.2, 0.2)
    assert ax.get_xlim() == (-2, 12) and ax.get_ylim() == (2, 3)
    with pytest.raises(ValueError, match="axis"):
        ax.locator_params(axis="z")
    with pytest.raises(ValueError):
        ax.locator_params(nbins=0)
    for key in ("integer", "steps", "prune"):
        with pytest.raises(TypeError, match=key):
            plt.locator_params(**{key: True})


def test_locator_params_share_twin_replay_and_clear():
    fig, (a, b) = plt.subplots(2, sharex=True)
    a.set_xlim(0, 10)
    twin = a.twinx()
    default = fig.core.render_svg()[0]
    a.locator_params(axis="x", nbins=4)
    twin.locator_params(axis="x", nbins=2)
    sparse = fig.core.render_svg()[0]
    assert sparse.count("<text ") < default.count("<text ")
    a.plot([1, 2])[0].remove()  # a's own count is stale
    assert fig.core.render_svg()[0] == sparse
    b.cla()
    twin.plot([1, 2])[0].remove()
    assert fig.core.render_svg()[0] == default


@pytest.mark.parametrize("projection", ["3d", "polar"])
def test_tick_rotation_and_locator_params_are_2d_only(projection):
    ax = plt.figure().add_subplot(projection=projection)
    with pytest.raises(NotImplementedError, match="2D"):
        plt.locator_params(nbins=2)
    with pytest.raises(TypeError, match="rotation"):
        ax.tick_params(rotation=45)
    with pytest.raises(TypeError, match="labelrotation"):
        plt.tick_params(labelrotation=45)
    with pytest.raises(TypeError, match="rotation"):
        plt.xticks(rotation=45)
    ax.set_yticks([1])
    with pytest.raises(TypeError, match="rotation"):
        ax.set_yticklabels(["one"], rotation=45)


def test_tick_params_and_label_outer():
    fig, axs = plt.subplots(2, 2)
    axs[0, 1].label_outer()
    assert axs[0, 1]._style == {"show_xtick_labels": False, "show_ytick_labels": False}
    axs[1, 0].label_outer()
    assert axs[1, 0]._style == {}
    axs[1, 1].tick_params(axis="x", labelbottom=False, labelleft=False)
    assert axs[1, 1]._style == {"show_xtick_labels": False}
    plt.sca(axs[0, 0])
    plt.tick_params(labelleft=False, labelright=True)  # one y side in sextant: the last wins
    assert axs[0, 0]._style == {"show_ytick_labels": True}
    with pytest.raises(TypeError, match="direction"):
        axs[0, 0].tick_params(direction="in")
    with pytest.raises(ValueError, match="which"):
        axs[0, 0].tick_params(which="all")


def test_tick_params_reset_restores_defaults_and_replays():
    fig, ax = plt.subplots()
    line, = ax.plot([0, 1])
    ax.set_xlabel('x', fontsize=15, color='blue')
    ax.set_xticks([])
    ax.minorticks_on()
    ax.tick_params(axis='y', colors='green', length=5)
    before = ax._style.copy()
    ax.tick_params(axis='x', which='both', colors='red', labelsize=20, rotation=40,
                   labelbottom=False, length=8, width=3)
    ax.xaxis.set_tick_params(reset=True, length=4)
    assert ax._style == before | {'xtick_length': 4 * _mpl.PT, 'minor_xtick_length': 8 * _mpl.PT}
    plt.tick_params(axis='x', which='both', reset=True)
    assert ax._style == before
    ax.tick_params(axis='x', colors='red')
    assert ax._style['show_xticks'] is False
    ax.set_xticks([0, 1])
    assert 'rgb(255,0,0)' in fig.core.render_svg()[0]
    ax.tick_params(axis='x', reset=True)
    assert 'rgb(255,0,0)' not in fig.core.render_svg()[0]
    line.set_label('replay')
    assert 'rgb(255,0,0)' not in fig.core.render_svg()[0]


def test_tick_params_reset_minor_and_invalid_options():
    _, ax = plt.subplots()
    ax.tick_params(which='both', length=7, width=2, rotation=35, labelsize=12)
    before = ax._style.copy()
    with pytest.raises(TypeError, match='direction'):
        ax.tick_params(reset=True, direction='in')
    with pytest.raises(ValueError):
        ax.tick_params(reset=True, rotation=np.inf)
    with pytest.raises(TypeError):
        ax.tick_params(axis='x', reset=True, color='notacolour')
    assert ax._style == before
    ax.tick_params(which='minor', reset=True)
    assert ax._style == {k: v for k, v in before.items()
                         if not k.startswith('minor_') and not k.endswith('linewidth')}
    ax.tick_params(reset=True)
    assert ax._style == {}


def test_tick_params_reset_routes_twin_fields_to_their_owner():
    _, ax = plt.subplots()
    right = ax.twinx()
    ax.tick_params(colors='green')
    right.tick_params(which='both', rotation=45, length=8)
    before = ax._style.copy(), right._style.copy()
    with pytest.raises(TypeError):
        right.tick_params(which='both', reset=True, color='notacolour')
    assert (ax._style, right._style) == before
    right.tick_params(which='both', reset=True, labelsize=14)
    assert ax._style == {'ytick_color': _mpl.to_rgba('green'), 'ylabel_color': _mpl.to_rgba('green'),
                         'xlabel_fontsize': 14 * _mpl.PT}
    assert right._style == {'ylabel_fontsize': 14 * _mpl.PT}


def test_tick_params_styles_each_axis():
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    ax.tick_params(axis="y", colors="red", labelsize=14, length=6, width=2)
    st = ax._style
    assert st["ytick_color"] == st["ylabel_color"] == _mpl.to_rgba("red")
    assert st["ylabel_fontsize"] == pytest.approx(14 * _mpl.PT)
    assert st["ytick_length"] == pytest.approx(6 * _mpl.PT)
    assert st["ytick_linewidth"] == pytest.approx(2 * _mpl.PT)
    assert not any(k.startswith("x") for k in st)
    ax.tick_params(axis="both", which="minor", length=2)
    assert "minor_xtick_length" in ax._style and "minor_ytick_length" in ax._style
    assert "xtick_length" not in ax._style
    ax.tick_params(axis="x", color="blue", labelcolor="green")
    assert ax._style["xtick_color"] == _mpl.to_rgba("blue")
    assert ax._style["xlabel_color"] == _mpl.to_rgba("green")
    svg = fig.core.render_svg()[0]
    assert 'fill="rgb(255,0,0)"' in svg and 'fill="rgb(0,128,0)"' in svg


def test_style_calls_keep_title_sizes():
    # The sizes live in sextant's axes style, which a later style call sends whole.
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    ax.set_xlabel("XLAB", fontsize=30)
    ax.set_title("TITLE", fontsize=20)
    ax.tick_params(labelbottom=False)
    ax.set_facecolor("white")
    svg = fig.core.render_svg()[0]
    assert re.search(r'font-size="41\.6667"[^>]*>XLAB<', svg)
    assert re.search(r'font-size="27\.7778"[^>]*>TITLE<', svg)
    ax.set_xlabel("XLAB")  # the default size again, as matplotlib's rcParams
    assert "xtitle_fontsize" not in ax._style


def test_twinx_like_matplotlib():
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    tw = plt.twinx()
    assert plt.gca() is tw and tw in fig.axes and tw is ax.twinx()
    assert tw.core is ax.core.twinx()
    # A matplotlib twin restarts the colour cycle at C0.
    tw.plot([0, 1], [3, 2])
    assert color_of(tw._log[-1]) == hexrgba(_mpl.TAB10[0])
    with pytest.raises(ValueError):
        tw.twinx()


def test_twin_calls_reach_the_host():
    # sextant forwards a twin's shared-axis and cell calls to its host; the adapters
    # keep each record where the library keeps the value.
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    ax.set_xticks([0.5], ["MID"])
    ax.set_xlabel("XL", fontsize=20)
    tw = ax.twinx()
    tw.plot([0, 1], [3, 2])
    # Style on the twin: the frame, background and x axis are the host's, its y its own.
    tw.set_facecolor("white")
    tw.tick_params(axis="both", colors="red")
    assert "background" in ax._style and "background" not in tw._style
    assert "xtick_color" in ax._style and "xtick_color" not in tw._style
    assert "ytick_color" in tw._style and "ytick_color" not in ax._style
    svg = fig.core.render_svg()[0]
    # The host's x axis is still drawn, its label keeps its size, and it is drawn once.
    assert ">MID<" in svg and svg.count(">XL<") == 1
    assert re.search(r'font-size="27\.7778"[^>]*>XL<', svg)
    # The twin's x label, ticks and title are the host's.
    tw.set_xlabel("XT")
    tw.set_xticks([0.25], ["Q"])
    tw.set_title("T2")
    assert ax.get_xlabel() == tw.get_xlabel() == "XT" and ax.get_title() == "T2"
    assert ax._xticks is not None and tw._xticks is None
    svg = fig.core.render_svg()[0]
    assert svg.count(">XT<") == 1 and ">XL<" not in svg and ">Q<" in svg and ">MID<" not in svg
    # axis('off') on the twin hides its own axis only.
    tw.axis("off")
    assert not tw.axison and ax.axison and "show_xticks" not in ax._style
    # cla() on the twin keeps the host's.
    tw.cla()
    assert tw._style == {}
    svg = fig.core.render_svg()[0]
    assert ">Q<" in svg and svg.count(">XT<") == 1
    # A twiny's y calls likewise.
    ty = ax.twiny()
    ty.set_yticks([])
    assert ax._style["show_yticks"] is False and "show_yticks" not in ty._style


def test_twin_rebuild_keeps_the_host_style():
    # A rebuild replays the twin's style calls, which reset the host's fields.
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    tw = ax.twinx()
    tw.plot([0, 1], [3, 2])
    tw.tick_params(axis="y", colors="red")
    ax.set_facecolor((0.0, 0.0, 1.0))
    tw._rebuild()
    assert 'fill="#0000ff"' in fig.core.render_svg()[0]


def test_set_aspect_like_matplotlib():
    fig, ax = plt.subplots()
    assert ax.get_aspect() == "auto" and ax.get_adjustable() == "box"
    ax.set_aspect("equal")
    assert ax.get_aspect() == 1.0 and ax.core.aspect() == 1.0
    ax.set_aspect(2.5, adjustable="datalim")
    assert ax.get_aspect() == 2.5 and ax.get_adjustable() == "datalim"
    ax.set_aspect("equal")  # keeps the adjustable, as matplotlib does
    assert ax.get_adjustable() == "datalim"
    ax.set_adjustable("box")
    assert ax.get_adjustable() == "box" and ax.get_aspect() == 1.0
    ax.set_aspect("auto")
    assert ax.get_aspect() == "auto"
    with pytest.raises(ValueError):
        ax.set_aspect("square")
    with pytest.raises(ValueError):
        ax.set_aspect(1, anchor="SW")
    with pytest.raises(ValueError):
        ax.twinx().set_aspect("equal")


def test_axis_modes():
    fig, ax = plt.subplots()
    ax.plot([0, 4], [0, 1])
    plt.axis("equal")
    assert (ax.get_aspect(), ax.get_adjustable()) == (1.0, "datalim")
    plt.axis("scaled")
    assert (ax.get_aspect(), ax.get_adjustable()) == (1.0, "box")
    lims = plt.axis("square")
    assert lims[1] - lims[0] == pytest.approx(lims[3] - lims[2])
    plt.axis("auto")
    assert ax.get_aspect() == "auto"
    assert plt.axis([0, 2, -1, 1]) == (0, 2, -1, 1)
    assert ax.axis(xmax=3) == (0, 3, -1, 1)
    plt.axis("off")
    assert not ax.axison and "show_xticks" not in ax._style  # the axis switch, not the style
    plt.axis(True)
    assert ax.axison
    ax.set_axis_off()
    assert not ax.core.axis_visible()
    ax.set_axis_on()
    assert ax.axison
    with pytest.raises(ValueError):
        plt.axis("tight")


def test_imshow_keeps_the_frame_unless_aspect_is_given():
    fig, ax = plt.subplots()
    ax.imshow(np.ones((2, 8)))
    assert ax.get_aspect() == "auto"
    fig, ax = plt.subplots()
    ax.imshow(np.ones((2, 8)), aspect="equal")
    assert ax.get_aspect() == 1.0
    fig, ax = plt.subplots()
    ax.imshow(np.ones((2, 8)), aspect=0.5)
    assert ax.get_aspect() == 0.5


def test_set_prop_cycle():
    fig, ax = plt.subplots()
    ax.set_prop_cycle(color=["red", "k"])
    ax.plot([0, 1])
    ax.bar([0], [1])
    ax.plot([0, 1])
    ax.plot([0, 1])
    lines = [color_of(e) for e in ax._log if e[0] == "line"]
    assert lines == [(1, 0, 0, 1), (0, 0, 0, 1), (1, 0, 0, 1)]
    assert color_of(next(e for e in ax._log if e[0] == "bar")) == (1, 0, 0, 1)

    class Cycler:
        def by_key(self):
            return {"color": ["#00ff00"]}

    ax.set_prop_cycle(Cycler())
    ax.plot([0, 1])
    assert color_of(ax._log[-1]) == (0, 1, 0, 1)
    ax.set_prop_cycle(None)
    ax.plot([0, 1])
    assert color_of(ax._log[-1]) == hexrgba(_mpl.TAB10[0])
    with pytest.raises(TypeError, match="colors only"):
        ax.set_prop_cycle(linestyle=["-", "--"])
    ax.set_prop_cycle(color=["red"])
    ax.cla()
    ax.plot([0, 1])
    assert color_of(ax._log[-1]) == hexrgba(_mpl.TAB10[0])


# --- markers, steps, sizes, bar bases, barh, reference lines ------------------------------

@pytest.mark.parametrize("code, shape", [
    ("v", "triangle_down"), ("<", "triangle_left"), (">", "triangle_right"), ("*", "star"),
    ("p", "pentagon"), ("h", "hexagon"), ("x", "thin_cross"), ("+", "thin_plus"), ("X", "cross"),
    ("P", "plus"), ("|", "vline"), ("_", "hline"), ("1", "triangle_down"), ("o", "circle"),
])
def test_matplotlib_markers(code, shape):
    ax = plt.gca()
    ax.plot([0, 1], [0, 1], code)
    ax.scatter([0], [0], marker=code)
    assert ax._log[-2][2]["marker"] == shape and ax._log[-1][2]["marker"] == shape
    ax.figure.core.render_rgba()


@pytest.mark.parametrize('name', ['hlines', 'vlines'])
def test_segment_collection_groups_by_colour_and_replays(name):
    fig, ax = plt.subplots()
    locs = np.array([1., 2., 3.])
    c = getattr(plt, name)(locs, 0, [4, 5, 6], colors=['r', 'b', 'r'], label='set')
    locs[:] = 42
    assert ax.collections == (c,) and ax.core.line_count() == 2
    assert ax.get_legend_handles_labels() == ([c], ['set'])
    assert not ax.core.line_options(1)['show_legend']
    d = ax.core.line_data(0)
    run, fixed = (d.x, d.y) if name == 'hlines' else (d.y, d.x)
    np.testing.assert_equal(run, [0, 4, np.nan, 0, 6])
    np.testing.assert_equal(fixed, [1, 1, np.nan, 3, 3])
    pick = twin_event(fig, ax, pick_object=ax.core.last_object(), pick_index=1)
    assert pick.artist is c and pick.ind.tolist() == [1]
    tail, = ax.plot([7, 8])
    assert tail.get_color() == _mpl.to_rgba('C0')
    c.set_color('g')
    assert ax.core.line_count() == 2
    c.set_segments([[[2, 5], [3, 6]]])
    c.set_linewidth(3)
    c.set_zorder(4.5)
    c.set_visible(False)
    fig.colorbar(ax.imshow([[1, 2], [3, 4]]))
    assert not ax.core.line_visible(0) and c.get_zorder() == 4.5
    np.testing.assert_equal(ax.core.line_data(0).y, [5, 6])
    assert ax.core.line_options(0)['linewidth'] == pytest.approx(3 * _mpl.PT)
    c.remove()
    np.testing.assert_equal(tail.get_ydata(), [7, 8])
    with pytest.raises(ValueError):
        c.remove()


def test_stem_parts_orientation_and_cycle():
    fig, ax = plt.subplots()
    heads = np.array([2., 5.])
    s = plt.stem([4, 1], heads, 'g--', bottom=-1, orientation='horizontal', label='heads')
    heads[:] = 0
    assert tuple(s) == (s.markerline, s.stemlines, s.baseline)
    assert ax.get_legend_handles_labels() == ([s], ['heads'])
    assert ax.lines == (s.markerline, s.baseline) and ax.collections == (s.stemlines,)
    np.testing.assert_equal(ax.core.line_data(0).x, [-1, 2, np.nan, -1, 5])
    np.testing.assert_equal(ax.core.scatter_data(0).x, [2, 5])
    np.testing.assert_equal(ax.core.line_data(1).y, [1, 4])
    assert ax.core.line_options(0)['linestyle'] == 'dashed'
    assert s.baseline.get_color() == _mpl.to_rgba('C3')
    s.markerline.set_ydata([2, 3])
    s.stemlines.set_color('b')
    s.baseline.set_visible(False)
    fig.colorbar(ax.imshow([[1, 2], [3, 4]]))
    np.testing.assert_equal(ax.core.scatter_data(0).y, [2, 3])
    assert not ax.core.line_visible(1)
    s.remove()
    assert ax.core.scatter_count() == ax.core.line_count() == 0
    same = ax.stem([3, 4], linefmt='r-', basefmt='r-', markerfmt=' ')
    assert ax.core.line_count() == 1 and ax.core.scatter_count() == 0
    same.baseline.set_color('k')
    assert ax.core.line_count() == 2
    assert ax.plot([1])[0].get_color() == _mpl.to_rgba('C0')


def test_stairs_patch_edits_and_fill():
    fig, ax = plt.subplots()
    values = np.array([3., 4.])
    p = plt.stairs(values, [1, 3, 7], label='steps')
    values[:] = 99
    assert p in ax.patches and p.get_zorder() == 1
    np.testing.assert_equal(p.get_data().values, [3, 4])
    np.testing.assert_equal(ax.core.line_data(0).x, [1, 1, 3, 3, 7, 7])
    np.testing.assert_equal(ax.core.line_data(0).y, [0, 3, 3, 4, 4, 0])
    p.set_data(values=[2, 5], baseline=-1)
    p.set_edgecolor('r')
    f = ax.stairs([4, 6], baseline=[1, 2], orientation='horizontal', fill=True, color='g')
    f.set_data(edges=[1, 5, 8])
    fig.colorbar(ax.imshow([[1, 2], [3, 4]]))
    np.testing.assert_equal(ax.core.line_data(0).y, [-1, 2, 2, 5, 5, -1])
    d = ax.core.fill_data(0)
    np.testing.assert_equal(d.x, [1, 5, 5, 8])
    np.testing.assert_equal(d.y1, [4, 4, 6, 6])
    np.testing.assert_equal(d.y2, [1, 1, 2, 2])
    assert f._entry[2]['orientation'] == 'vertical'
    assert ax.plot([1])[0].get_color() == _mpl.to_rgba('C1')
    p.remove()
    with pytest.raises(ValueError):
        p.set_data(values=[1, 2])


def test_eventplot_shares_lines_but_collections_edit_and_pick_independently():
    fig, ax = plt.subplots()
    a, b = plt.eventplot([[3, 2], [5]], lineoffsets=2, linelengths=[2, 4], label='times')
    assert ax.core.line_count() == 1 and ax.collections == (a, b)
    assert ax.get_legend_handles_labels() == ([a], ['times'])
    np.testing.assert_equal(ax.core.line_data(0).x, [2, 2, np.nan, 3, 3, np.nan, 5, 5])
    np.testing.assert_equal(ax.core.line_data(0).y, [1, -1, np.nan, 1, -1, np.nan, 4, 0])
    picked = twin_event(fig, ax, pick_object=ax.core.last_object(), pick_index=7)
    assert picked.artist is b and picked.ind.tolist() == [0]
    b.set_positions([9])
    b.set_orientation('vertical')
    b.set_color('r')
    a.set_visible(False)
    assert ax.core.line_count() == 2 and not ax.core.line_visible(0)
    a.remove()
    b.set_lineoffset(3)
    np.testing.assert_equal(ax.core.line_data(0).x, [5, 1])
    np.testing.assert_equal(ax.core.line_data(0).y, [9, 9])
    ax.cla()
    with pytest.raises(ValueError):
        b.set_positions([1])


def test_triplot_unique_edges_and_markers():
    fig, ax = plt.subplots()
    x = np.array([0., 1., 2., 3.])
    lines, marks = plt.triplot(x, [1, 0, 3, 2], [[0, 1, 2], [1, 2, 3]], 'ro-', label='mesh')
    x[:] = 0
    assert ax.core.line_count() == ax.core.scatter_count() == 1
    assert (lines.get_zorder(), marks.get_zorder()) == (1, 2)
    assert ax.get_legend_handles_labels() == ([lines], ['mesh'])
    edges = ax.core.line_data(0).x.reshape(-1, 3)
    assert np.isnan(edges[:, 2]).all()
    assert edges[:, :2].tolist() == [[1, 0], [2, 0], [2, 1], [3, 1], [3, 2]]
    lines.set_color('green')
    np.testing.assert_equal(ax.core.scatter_data(0).x, [0, 1, 2, 3])
    marks.remove()
    assert ax.core.scatter_count() == 0
    mesh, empty = ax.triplot([0, 1, 2], [0, 2, 0])
    assert len(mesh.get_xdata()) == 9 and len(empty.get_xdata()) == 0
    assert ax.plot([1])[0].get_color() == _mpl.to_rgba('C2')
    mesh.remove()
    assert ax.core.line_count() == 2  # the inactive marker handle has no stroke
    empty.set_data([1], [2])
    empty.set_marker('o')
    np.testing.assert_equal(ax.core.scatter_data(0).y, [2])
    empty.remove()
    assert not ax.core.scatter_count()


def test_marks_data_stair_gaps_and_default_styles():
    fig, ax = plt.subplots()
    data = dict(y=[1, 3], right=[2, 4], c=['g', 'r'])
    lines = ax.hlines('y', 0, 'right', colors='c', data=data)
    np.testing.assert_equal(lines.get_segments()[1], [[0, 3], [4, 3]])
    ax.stairs([2, np.nan, 4], baseline=-3)
    np.testing.assert_equal(ax.core.line_data(2).y, [-3, 2, 2, -3, np.nan, -3, 4, 4, -3])
    stems = ax.stem('y', data=data)
    np.testing.assert_equal(stems.markerline.get_data(), ([0, 1], [1, 3]))
    assert stems.markerline.get_color() == _mpl.to_rgba('C0')
    assert ax.plot([1])[0].get_color() == _mpl.to_rgba('C1')


@pytest.mark.parametrize('name,args,kw', [
    ('hlines', ([1, 2], 0, 1), dict(linestyles=['--', ':'])),
    ('vlines', ([1, 2], 0, 1), dict(linewidths=[1, 2])),
    ('stem', ([1, 2],), dict(use_line_collection=True)),
    ('stairs', ([1, 2],), dict(hatch='/')),
    ('stairs', ([1, 2],), dict(visible=np.array([1, 0]))),
    ('eventplot', ([[1], [2]],), dict(colors=['r', 'no_such_colour'])),
    ('eventplot', ([[1], [2]],), dict(linestyles=['-', '--'])),
    ('eventplot', ([[1], [2]],), dict(dashes=[1, 2])),
    ('stairs', ([1, 2],), dict(fill=True, baseline=None)),
    ('hlines', ([1, 2], 0, 1), dict(alpha=2)),
    ('stem', ([1, 2],), dict(linefmt='b-', basefmt='b--')),
    ('triplot', ([0, 1, 2], [0, 1, 0]), dict(dashes=[1, 2])),
    ('hlines', ([1, 2], 0, 1), dict(colors=['r', 'g', 'b'])),
    ('vlines', ([1, 2], 0, [1, 2, 3]), {}),
    ('stem', ([1, 2], [1]), {}),
    ('stairs', ([1, 2], [0, 1]), {}),
    ('eventplot', ([[1], [2]],), dict(lineoffsets=[1, 2, 3])),
    ('triplot', ([0, 1, 2], [0, 1]), {}),
])
def test_marks_reject_before_drawing(name, args, kw):
    ax = plt.gca()
    assert name in plt.__all__
    with pytest.raises((TypeError, ValueError)):
        getattr(ax, name)(*args, **kw)
    assert ax.core.line_count() == ax.core.scatter_count() == ax.core.fill_count() == 0
    assert ax.plot([0])[0].get_color() == _mpl.to_rgba('C0')


def test_mark_inputs_converted_once_and_detached():
    class Once:
        def __init__(self, a):
            self.a = np.array(a, dtype=float)
            self.calls = 0

        def __array__(self, dtype=None, copy=None):
            self.calls += 1
            assert self.calls == 1
            return self.a

    fig, ax = plt.subplots()
    x, y = Once([1, 2, 3]), Once([2, 4, 2])
    line, points = ax.triplot(x, y, marker='o')
    events = Once([[3, 1], [8, 9]])
    row, other = ax.eventplot(events)
    np.testing.assert_equal(other.get_positions(), [8, 9])
    vals = Once([1, 4])
    h = ax.stairs(vals, baseline=None)
    vals.a[:] = events.a[:] = x.a[:] = y.a[:] = 0
    fig.colorbar(ax.imshow([[0, 1], [2, 3]]))
    np.testing.assert_equal(points.get_xdata(), [1, 2, 3])
    np.testing.assert_equal(row.get_positions(), [1, 3])
    np.testing.assert_equal(h.get_data().values, [1, 4])
    np.testing.assert_equal(ax.core.line_data(-1).y, [1, 1, 4, 4])
    assert len(line.get_xdata()) == 9


def test_marks_masks_cycles_and_relocation():
    fig, ax = plt.subplots()
    ax.set_prop_cycle(color=['red', 'green', 'blue'])
    head, = ax.plot([1])
    mesh, dots = ax.triplot([0, 1, 2, 3], [0, 2, 1, 0], triangles=[[0, 1, 2], [1, 2, 3]],
                            mask=[True, False], marker='o', zorder=3.25)
    head.remove()
    assert mesh.get_color() == _mpl.to_rgba('green') and dots.get_color() == _mpl.to_rgba('blue')
    assert mesh.get_zorder() == dots.get_zorder() == 3.25
    assert not np.any(mesh.get_xdata() == 0)
    picked = twin_event(fig, ax, pick_kind=sextant.PickKind.SCATTER, pick_object=ax.core.last_object(), pick_index=2)
    assert picked.artist is dots and picked.ind.tolist() == [2]
    mesh.remove()
    dots.set_data([3], [4])
    assert ax.core.line_count() == 0
    np.testing.assert_equal(ax.core.scatter_data(0).x, [3])
    ax.cla()
    with pytest.raises(ValueError):
        dots.set_visible(True)


@pytest.mark.parametrize('name', ['hlines', 'vlines'])
def test_masked_segment_keeps_pick_slot_without_limits(name):
    fig, ax = plt.subplots()
    h = getattr(ax, name)(np.ma.array([1, 1000, 3], mask=[0, 1, 0]), [0, -999, 0], 2)
    assert np.isnan(ax.core.line_data(0).x[3:5]).all() and np.isnan(ax.core.line_data(0).y[3:5]).all()
    assert ax.get_xlim()[0] > -1 and ax.get_ylim()[1] < 4
    points = np.ma.array([[[0, 0], [1, 1]], [[999, 999], [2, 2]], [[3, 3], [4, 4]]])
    points[1, 1, 0] = np.ma.masked
    h.set_segments(points)
    assert ax.get_xlim()[1] < 5 and ax.get_ylim()[1] < 5
    assert twin_event(fig, ax, pick_object=ax.core.last_object(), pick_index=7).ind.tolist() == [2]
    h.set_segments([[[0, 0], [1, 1]], [[999, 999], [2, np.nan]]])
    assert ax.get_xlim()[1] < 2
    h.set_segments([points[0], points[1]])
    assert ax.get_xlim()[1] < 2


def test_masked_events_and_stems():
    fig, ax = plt.subplots()
    masked = np.ma.array([3, 999, 1], mask=[0, 1, 0])
    row, = ax.eventplot(masked)
    assert ax.get_xlim()[1] < 4
    row.set_positions(masked)
    assert np.isnan(ax.core.line_data(0).x[3:5]).all()
    assert twin_event(fig, ax, pick_object=ax.core.last_object(), pick_index=0).ind.tolist() == [2]
    row.add_positions(np.ma.array([500], mask=True))
    assert ax.get_xlim()[1] < 4
    s = ax.stem([1, 1000, 2], masked)
    np.testing.assert_equal(ax.core.line_data(2).x, [1, 2])
    assert np.isnan(ax.core.line_data(1).x[3:5]).all()
    s.markerline.set_ydata(masked)
    assert np.isnan(ax.core.scatter_data(0).x[1])
    assert ax.get_xlim()[1] < 4 and ax.get_ylim()[1] < 4


@pytest.mark.parametrize('fill', [False, True])
def test_masked_stair_bins(fill):
    fig, ax = plt.subplots()
    p = ax.stairs(np.ma.array([2, 999, 3], mask=[0, 1, 0]), fill=fill)
    assert ax.get_ylim()[1] < 4
    pick = twin_event(fig, ax, pick_object=ax.core.last_object(), pick_index=4 if fill else 6)
    assert pick.artist is p and pick.ind.tolist() == [2]
    p.set_data(values=[2, 3, 999], edges=np.ma.array([0, 1, 2, 1000], mask=[0, 0, 0, 1]))
    assert ax.get_xlim()[1] < 3 and ax.get_ylim()[1] < 4
    p.set_data(edges=[0, 1, 2, 1000], baseline=np.ma.array([1, 0, -999], mask=[0, 0, 1]))
    assert ax.get_xlim()[1] < 3 and ax.get_ylim()[0] > -1


@pytest.mark.parametrize('triangles', [None, [[0, 1, 2], [1, 2, 3]]])
def test_masked_triplot_edges_and_vertices(triangles):
    fig, ax = plt.subplots()
    x = np.ma.array([1000, 1, 2, 3], mask=[1, 0, 0, 0])
    lines, marks = ax.triplot(x, [999, 2, 0, 1], 'o-', triangles=triangles)
    assert ax.get_xlim()[1] < 4 and ax.get_ylim()[1] < 3
    if triangles is not None:
        assert np.isnan(ax.core.line_data(0).x[:6]).all()
    assert np.isnan(ax.core.scatter_data(0).y[0])
    marks.set_data(x, [999, 1, 0, 2])
    lines.set_data(np.ma.array([999, 1, np.nan, 2, 3], mask=[0, 1, 0, 0, 0]), [999, 2, np.nan, 1, 2])
    assert ax.get_xlim()[1] < 4 and ax.get_ylim()[1] < 3


def test_replay_checks_plain_line_and_fill_options_before_clearing():
    _, ax = plt.subplots()
    line, = ax.plot([1, 2])
    band = ax.fill_between([1, 2], [2, 3])
    oid = ax.core.last_object()
    with pytest.raises((TypeError, ValueError)):
        line.set_drawstyle('invalid')
    with pytest.raises((TypeError, ValueError)):
        band.set_facecolor('no_such_colour')
    assert ax.core.find_object(oid) is not None
    ax.legend(['line', 'band'])


@pytest.mark.parametrize('fill', [False, True])
def test_stairs_failed_style_is_atomic(fill):
    fig, ax = plt.subplots()
    p = ax.stairs([1, 2], fill=fill, color='g')
    tail, = ax.plot([3, 4])
    oid = ax.core.last_object()
    before = p.get_facecolor(), p.get_edgecolor(), p._entry[2].copy()
    for setter in (p.set_edgecolor, p.set_color, p.set_linestyle):
        with pytest.raises((ValueError, TypeError)):
            setter('no_such_colour')
        assert (p.get_facecolor(), p.get_edgecolor(), p._entry[2]) == before
        assert ax.core.find_object(oid) is not None
    p.set_linewidth(4)
    p.set_color('r')
    assert p._entry[2]['linewidth'] == pytest.approx(4 * _mpl.PT)
    fig.colorbar(ax.imshow([[1, 2], [3, 4]]))
    np.testing.assert_equal(tail.get_ydata(), [3, 4])


def test_mark_edits_keep_ids_ranks_and_pick_offsets():
    fig, ax = plt.subplots()
    ax.plot([1, 2], zorder=3)
    head = ax.core.last_object()
    a, b = ax.eventplot([[1], [2]])
    row = ax.core.last_object()
    _, marks = ax.triplot([0, 1, 2], [1, 3, 0], 'ro-')
    scatter = ax.core.last_object()
    a.set_positions([4])
    b.set_positions([3, 2])  # no change of owner at any surviving vertex
    marks.set_data([4, 5], [6, 7])
    marks.set_markersize(8)
    marks.set_color('b')
    assert ax.core.find_object(row) is not None
    assert twin_event(fig, ax, pick_object=row, pick_index=4).artist is b
    np.testing.assert_equal(ax.core.scatter_data(0).x, [4, 5])
    assert ax.core.scatter_options(0)['size'] == pytest.approx(8 * _mpl.PT)
    c = ax.hlines([1, 2], 0, 1, colors=['g', 'k'])
    c.set_linewidth(7)
    c.set_visible(False)
    c.set_zorder(4.5)
    for i in (3, 4):
        assert ax.core.line_options(i)['zorder'] > ax.core.line_options(0)['zorder']
        assert not ax.core.line_visible(i)
    assert all(ax.core.find_object(oid) is not None for oid in (head, row, scatter))
    fig.colorbar(ax.imshow([[1, 2], [3, 4]]))
    np.testing.assert_equal(ax.core.scatter_data(0).y, [6, 7])
    assert ax.core.line_options(4)['linewidth'] == pytest.approx(7 * _mpl.PT)


def test_mark_legend_follows_drawable_after_regroup():
    _, ax = plt.subplots()
    a, b = ax.eventplot([[1], [2]], label='events')
    ax.legend(['renamed'])
    a.set_visible(False)
    assert not ax.core.line_options(0)['show_legend']
    assert ax.core.line_options(1)['name'] == 'events' and ax.core.line_options(1)['show_legend']
    assert '>renamed<' in ax.figure.core.render_svg()[0]
    a.set_visible(True)
    b.set_color('g')
    a.set_linestyle('none')
    assert ax.core.line_options(1)['name'] == 'events'
    assert '>renamed<' in ax.figure.core.render_svg()[0]
    assert a.get_label() == 'events'
    s = ax.stem([1, 2], linefmt=' ', label='stem')
    assert ax.core.scatter_options(0)['name'] == 'stem'
    s.markerline.set_visible(False)
    assert ax.core.line_options(-1)['name'] == 'stem'


def test_mark_labels_belong_to_individual_handles():
    _, ax = plt.subplots()
    a, b = ax.eventplot([[1], [2]], label='first')
    b.set_label('second')
    assert ax.get_legend_handles_labels() == ([a, b], ['first', 'second'])
    assert ax.core.line_count() == 2
    ax.legend(['A', 'B'])
    b.set_color('r')
    assert [ax.core.line_options(i)['name'] for i in range(2)] == ['first', 'second']
    b.set_label(None)
    b.set_color('C0')
    assert ax.core.line_count() == 1 and ax.core.line_options(0)['name'] == 'first'
    assert '>B<' in ax.figure.core.render_svg()[0]
    s = ax.stem([1, 2], label='group')
    s.baseline.set_label('zero')
    s.set_label('container')
    assert s.get_label() == 'container' and s.stemlines.get_label() == '' and s.baseline.get_label() == 'zero'
    assert ax.get_legend_handles_labels() == ([a, s, s.baseline], ['first', 'container', 'zero'])


def test_hollow_markers_follow_line_colour():
    _, ax = plt.subplots()
    _, dots = ax.triplot([0, 1, 0], [0, 0, 1], 'ro', markerfacecolor='none')
    assert not ax.core.scatter_options(0)['filled']
    assert ax.core.scatter_options(0)['edge_linewidth'] > 0
    assert ax.core.scatter_options(0)['color'] == _mpl.to_rgba('r')
    dots.set_color('b')
    assert ax.core.scatter_options(0)['color'] == _mpl.to_rgba('b')
    s = ax.stem([1, 2])
    s.markerline.set_markerfacecolor('none')
    assert not ax.core.scatter_options(1)['filled']
    s.markerline.set_markerfacecolor('r')
    assert ax.core.scatter_options(1)['filled']
    assert ax.core.scatter_options(1)['edge_linewidth'] == 0


@pytest.mark.parametrize('kw', [dict(mask=[True]), dict(triangles=[[0, 2, 1]]), dict(mask=None)])
def test_triplot_rejects_triangulation_overrides(kw):
    _, ax = plt.subplots()
    tri = types.SimpleNamespace(x=[0, 1, 0], y=[0, 0, 1], triangles=[[0, 1, 2]])
    with pytest.raises(TypeError, match=r'mask|triangles'):
        ax.triplot(tri, **kw)
    assert ax.core.line_count() == 0 and ax.plot([1])[0].get_color() == _mpl.to_rgba('C0')


def test_mark_failed_second_colour_does_not_commit_first(monkeypatch):
    _, ax = plt.subplots()
    c = ax.hlines([1, 2], 0, 1, colors=['r', 'b'])
    oid = ax.core.last_object()
    real = type(ax.core).set_line_options

    def refuse_second(core, i, **kw):
        if i == 1:
            raise ValueError('refused')
        real(core, i, **kw)

    with monkeypatch.context() as m:
        m.setattr(type(ax.core), 'set_line_options', refuse_second)
        with pytest.raises(ValueError, match='refused'):
            c.set_linewidth(4)
    assert c.get_linewidth() == pytest.approx(1.5) and ax.core.find_object(oid) is not None
    assert ax.core.line_options(0)['linewidth'] == pytest.approx(1.5 * _mpl.PT)
    ax.legend(['lines'])
    assert ax.core.line_options(0)['linewidth'] == pytest.approx(1.5 * _mpl.PT)


def test_mark_legend_skips_transparent_and_empty_paths():
    _, ax = plt.subplots()
    c = ax.hlines([1, 2], 0, 1, colors=['none', 'r'], label='visible')
    assert ax.core.line_options(1)['name'] == 'visible'
    c.set_color(['g', 'r'])
    assert ax.core.line_options(0)['name'] == 'visible'
    c.set_segments([[[1, 2], [np.nan, 2]], [[2, 3], [3, 3]]])
    assert ax.core.line_options(1)['name'] == 'visible'


def test_event_failure_keeps_edit_from_diagnostic(monkeypatch):
    _, ax = plt.subplots()
    row, = ax.eventplot([1, 2])
    real = type(ax.core).line
    seen = []

    def noisy(probe, *args, **opts):
        if opts.get('color') == 'no_such_colour':
            seen.append(row.get_color())
            row.set_lineoffset(4)
        return real(probe, *args, **opts)

    with monkeypatch.context() as m:
        m.setattr(type(ax.core), 'line', noisy)
        with pytest.raises((TypeError, ValueError)):
            row.set_color('no_such_colour')
    assert seen == [_mpl.to_rgba('C0')] and row.get_lineoffset() == 4
    ax.legend(['events'])
    np.testing.assert_equal(ax.core.line_data(0).y, [4.5, 3.5, np.nan, 4.5, 3.5])


def test_event_setters_publish_only_after_validation(monkeypatch):
    _, ax = plt.subplots()
    row, = ax.eventplot([1, 2])
    oid = ax.core.last_object()
    old = row.get_lineoffset(), row.get_linelength(), row.get_color()
    seen = []

    def fail(*args, **kw):  # a diagnostic can call the user's handler before returning
        seen.append((row.get_lineoffset(), row.get_linelength(), row.get_color()))
        raise ValueError('refused')

    with monkeypatch.context() as m:
        m.setattr(type(ax.core), 'set_line_data', fail)
        for setter in (row.set_lineoffset, row.set_linelength):
            with pytest.raises(ValueError, match='refused'):
                setter(8)
    assert seen == [old, old]
    for setter in (row.set_lineoffset, row.set_linelength):
        with pytest.raises(TypeError):
            setter(None)
    for setter in (row.set_lineoffset, row.set_linelength, row.set_color, row.set_linestyle):
        with pytest.raises((ValueError, TypeError)):
            setter('no_such_colour')
    assert (row.get_lineoffset(), row.get_linelength(), row.get_color()) == old
    assert ax.core.find_object(oid) is not None
    ax.legend(['times'])
    np.testing.assert_equal(ax.core.line_data(0).y, [1.5, .5, np.nan, 1.5, .5])


@pytest.mark.parametrize('colors', [['r', 'b'], ['none', 'b']])
def test_mark_diagnostic_removal_stops_writes_and_undo(messages, colors):
    _, ax = plt.subplots()
    c = ax.hlines([1, 2], 0, 1, colors=colors, label=r'$\alp$')
    ax.plot([3, 4], lw=5)
    ax.plot([5, 6], lw=6)

    def remove(message):
        if 'set_line_options' in message:
            c.remove()

    sextant.set_message_handler(remove)
    with pytest.raises(ValueError, match='removed'):
        c.set_linewidth(10)
    assert ax.core.line_count() == 2
    assert [ax.core.line_options(i)['linewidth'] for i in range(2)] == pytest.approx([5 * _mpl.PT, 6 * _mpl.PT])


@pytest.mark.parametrize('method', ['hlines', 'vlines'])
def test_infinite_segment_is_a_gap(method):
    fig, ax = plt.subplots()
    c = getattr(ax, method)([1, 2, 3], 0, [1, np.inf, 2])
    assert np.isnan(ax.core.line_data(0).x[3:5]).all()
    c.set_segments([[[0, 0], [1, 1]], [[999, 999], [-np.inf, 1]], [[1, 1], [2, 2]]])
    assert ax.get_xlim()[0] > -1 and ax.get_ylim()[1] < 3
    assert twin_event(fig, ax, pick_object=ax.core.last_object(), pick_index=6).ind.tolist() == [2]


def test_infinite_event_and_stem_coordinates():
    fig, ax = plt.subplots()
    row, = ax.eventplot([2, -np.inf, 1])
    assert np.isnan(ax.core.line_data(0).x[3:5]).all()
    row.set_positions([1, np.inf, 2])
    assert twin_event(fig, ax, pick_object=ax.core.last_object(), pick_index=6).ind.tolist() == [2]
    row.set_lineoffset(np.inf)
    assert np.isnan(ax.core.line_data(0).x).all()
    s = ax.stem([1, 999, 2], [1, np.inf, 2])
    np.testing.assert_equal(ax.core.line_data(2).x, [1, 2])
    assert np.isnan(ax.core.scatter_data(0).x[1])
    s.markerline.set_ydata([1, -np.inf, 2])
    s.baseline.set_xdata([999, np.inf])
    assert ax.get_xlim()[1] < 3 and ax.get_ylim()[0] > -1


@pytest.mark.parametrize('fill', [False, True])
def test_infinite_stair_bins(fill):
    _, ax = plt.subplots()
    p = ax.stairs([2, np.inf, 3], fill=fill)
    assert ax.get_ylim()[1] < 4
    p.set_data(values=[2, 3, 999], edges=[0, 1, 2, -np.inf])
    assert ax.get_xlim()[0] > -1 and ax.get_ylim()[1] < 4
    p.set_data(edges=[0, 1, 2, 999], baseline=[0, 0, np.inf])
    assert ax.get_xlim()[1] < 3 and ax.get_ylim()[1] < 4


@pytest.mark.parametrize('triangles', [None, [[0, 1, 2], [1, 2, 3]]])
def test_infinite_triplot_vertices(triangles):
    _, ax = plt.subplots()
    lines, dots = ax.triplot([np.inf, 1, 2, 3], [999, 1, 0, 1], 'o-', triangles=triangles)
    assert np.isnan(ax.core.scatter_data(0).y[0])
    dots.set_data([1, -np.inf], [1, 999])
    lines.set_data([1, 2, np.nan, np.inf, 999], [1, 2, np.nan, 999, 999])
    assert ax.get_xlim()[0] > 0 and ax.get_xlim()[1] < 4 and ax.get_ylim()[1] < 3


def test_removing_shared_row_invalidates_queued_pick():
    fig, ax = plt.subplots()
    a, b = ax.eventplot([[1], [2]])
    old = ax.core.last_object()
    a.remove()
    assert twin_event(fig, ax, pick_object=old).artist is None
    assert twin_event(fig, ax, pick_object=ax.core.last_object()).artist is b


def test_regrouped_stems_refresh_ids_and_keep_drawstyles():
    _, ax = plt.subplots()
    s = ax.stem([1, 2], linefmt='r-', markerfmt='g-', basefmt='b-')
    s.markerline.set_drawstyle('steps-post')
    assert ax.core.line_options(1)['drawstyle'] == 'steps_post'
    oid = ax.core.last_object()
    s.stemlines.set_color(['r', 'b'])  # second stem now shares the baseline's stroke
    assert ax.core.find_object(oid) is None
    assert ax.core.line_options(1)['drawstyle'] == 'default'
    assert ax.core.line_options(2)['drawstyle'] == 'steps_post'


@pytest.mark.parametrize('mathtext', [False, True])
@pytest.mark.parametrize('kind', ['hlines', 'stairs', 'fill'])
def test_mark_validation_does_not_parse_labels(messages, mathtext, kind):
    ax = plt.figure(mathtext=mathtext).add_subplot()
    label = r'$\alp$'
    if kind == 'hlines':
        artist = ax.hlines([1, 2], 0, 1, label=label)
    else:
        artist = ax.stairs([1, 2], fill=kind == 'fill', label=label)
    assert len(messages) == int(mathtext)
    messages.clear()
    artist.set_linewidth(3)
    assert len(messages) == int(mathtext)


def test_eventplot_ragged_object_array():
    _, ax = plt.subplots()
    rows = np.array([[1, 2], [3]], dtype=object)
    first, second = ax.eventplot(rows)
    rows[0][0] = 9
    assert first.get_positions() == [1, 2] and second.get_positions() == [3]
    np.testing.assert_equal(ax.core.line_data(0).x, [1, 1, np.nan, 2, 2, np.nan, 3, 3])


@pytest.mark.parametrize('bad', [[[]], [[[], []]]])
def test_set_segments_rejects_empty_inner_sequences(bad):
    _, ax = plt.subplots()
    c = ax.hlines(1, 0, 2)
    with pytest.raises(ValueError):
        c.set_segments(bad)
    np.testing.assert_equal(ax.core.line_data(0).x, [0, 2])
    c.set_segments([])
    assert not c.get_segments() and ax.core.line_data(0).x.size == 0


@pytest.mark.parametrize(('mode', 'remaining'), [('style', 2), ('remove', 1), ('regroup', 4)])
def test_replay_handler_adds_artist_once(messages, mode, remaining):
    _, ax = plt.subplots()
    ax.plot([0, 1], label=r'$\alp$')  # malformed math emits a diagnostic on replay
    line, = ax.plot([2, 3])
    if mode == 'regroup':
        first, _ = ax.eventplot([[1], [2]])
    added, seen = [], []

    def plot_once(message):
        sextant.set_message_handler(messages.append)
        seen.append(ax.core.line_count())
        added.extend(ax.plot([4, 5]))

    sextant.set_message_handler(plot_once)
    if mode == 'style':
        line.set_color('r')
    elif mode == 'remove':
        line.remove()
    else:
        first.set_linewidth(3)

    assert seen == [remaining] and ax.core.line_count() == remaining + 1
    assert ax.lines[-1] is added[0]
    added[0].remove()
    assert ax.core.line_count() == remaining


def test_regroup_handler_edits_published_rows(messages):
    _, ax = plt.subplots()
    old, = ax.plot([0, 1], label=r'$\alp$')
    a, b = ax.eventplot([[1], [2]])
    seen = []

    def edit_second(message):
        sextant.set_message_handler(messages.append)
        seen.append(a.get_linewidth())
        b.set_lineoffset(8)

    sextant.set_message_handler(edit_second)
    a.set_linewidth(3)
    assert seen == pytest.approx([3]) and b.get_lineoffset() == 8
    old.remove()
    assert ax.core.line_count() == 2
    assert ax.core.line_options(0)['linewidth'] == pytest.approx(3 * _mpl.PT)
    assert ax.core.line_data(1).y[0] == 8.5


def test_regroup_preserves_interleaved_title(messages):
    _, ax = plt.subplots()

    def title_once(message):
        sextant.set_message_handler(messages.append)
        ax.set_title('title')

    sextant.set_message_handler(title_once)
    c = ax.hlines([1, 2], 0, 1, colors=['none', 'r'], label=r'$\alp$')
    c.set_color('blue')
    assert ax.core.title() == 'title' and ax.core.line_count() == 1
    c.remove()
    assert ax.core.title() == 'title' and ax.core.line_count() == 0


@pytest.mark.parametrize('nested', ['offset', 'width'])
def test_mark_interrupted_edit_restores_committed_options(messages, nested):
    _, ax = plt.subplots()
    row, = ax.eventplot([1, 2], label=r'$\alp$')

    def edit_once(message):
        sextant.set_message_handler(messages.append)
        if nested == 'offset':
            row.set_lineoffset(4)
        else:
            row.set_linewidth(5)

    sextant.set_message_handler(edit_once)
    with pytest.raises(ValueError, match='changed'):
        row.set_linewidth(10)
    width = 1.5 if nested == 'offset' else 5
    offset = 4 if nested == 'offset' else 1
    assert row.get_linewidth() == pytest.approx(width) and row.get_lineoffset() == offset

    def check():
        assert ax.core.line_options(0)['linewidth'] == pytest.approx(width * _mpl.PT)
        assert ax.core.line_data(0).y[0] == offset + .5

    check()
    ax.legend(['events'])
    check()


def test_mark_interrupted_by_plain_replay(messages):
    _, ax = plt.subplots()
    row, = ax.eventplot([1, 2], label=r'$\alp$')
    line, = ax.plot([0, 1])

    def replay_once(message):
        sextant.set_message_handler(messages.append)
        line.set_color('g')

    sextant.set_message_handler(replay_once)
    with pytest.raises(ValueError, match='changed'):
        row.set_linewidth(10)
    assert row.get_linewidth() == pytest.approx(1.5)
    assert ax.core.line_options(0)['linewidth'] == pytest.approx(1.5 * _mpl.PT)
    assert ax.core.line_options(1)['color'] == pytest.approx(_mpl.to_rgba('g'))
    ax.legend(['events', 'line'])
    assert ax.core.line_options(0)['linewidth'] == pytest.approx(1.5 * _mpl.PT)


def test_eventplot_resize_invalidates_pick_when_boundary_moves():
    fig, ax = plt.subplots()
    a, b = ax.eventplot([[1], [2]])
    old = ax.core.last_object()
    assert twin_event(fig, ax, pick_object=old, pick_index=3).artist is b
    a.set_positions([1, 3])
    assert twin_event(fig, ax, pick_object=old, pick_index=3).artist is None
    new = ax.core.last_object()
    assert twin_event(fig, ax, pick_object=new, pick_index=3).artist is a
    assert twin_event(fig, ax, pick_object=new, pick_index=6).artist is b


@pytest.mark.parametrize('module', [False, True])
@pytest.mark.parametrize('name,args', [
    ('hlines', ([1, 2], 0, 1)), ('vlines', ([1, 2], 0, 1)), ('stem', ([1, 2],)),
    ('stairs', ([1, 2],)), ('eventplot', ([[1], [2]],)), ('triplot', ([0, 1, 2], [0, 1, 0], 'o-')),
])
def test_marks_visible_and_zorder(module, name, args):
    _, ax = plt.subplots()
    ax.plot([0, 1], zorder=3)
    result = getattr(plt if module else ax, name)(*args, zorder=3.5, visible=False)
    handles = result if isinstance(result, (list, tuple)) else [result]
    assert all(not h.get_visible() and h.get_zorder() == 3.5 for h in handles)
    rank = ax.core.line_options(0)['zorder']
    for i in range(1, ax.core.line_count()):
        assert not ax.core.line_visible(i) and ax.core.line_options(i)['zorder'] > rank
    for i in range(ax.core.scatter_count()):
        assert not ax.core.scatter_visible(i) and ax.core.scatter_options(i)['zorder'] > rank


def test_mark_line_color_none_uses_cycle_start_before_and_after_replay():
    _, ax = plt.subplots()
    ax.set_prop_cycle(color=['cyan', 'k'])
    edges, dots = ax.triplot([0, 1, 2], [0, 1, 0], 'ro-')
    edges.set_color(None)
    dots.set_color(None)
    expected = _mpl.to_rgba('cyan')
    assert edges.get_color() == dots.get_color() == expected
    assert ax.core.line_options(0)['color'] == ax.core.scatter_options(0)['color'] == expected
    ax.legend(['edges'])
    assert ax.core.line_options(0)['color'] == ax.core.scatter_options(0)['color'] == expected
    assert ax.plot([1])[0].get_color() == expected


@pytest.mark.parametrize('setter', ['set_drawstyle', 'set_linestyle'])
def test_marker_only_line_rejects_invalid_style(setter):
    _, ax = plt.subplots()
    marks = ax.stem([1, 2]).markerline
    oid = ax.core.last_object()
    with pytest.raises((TypeError, ValueError)):
        getattr(marks, setter)('invalid')
    assert marks.get_drawstyle() == 'default'
    assert ax.core.find_object(oid) is not None
    marks.set_linestyle('--')
    assert ax.core.line_count() == 3


def test_eventplot_regroup_invalidates_previous_owners_pick():
    fig, ax = plt.subplots()
    a, b, c = ax.eventplot([[1], [2], [3]], colors=['r', 'b', 'r'])
    old = ax.core.last_object()
    assert twin_event(fig, ax, pick_object=old).artist is b
    a.set_color('b')
    assert twin_event(fig, ax, pick_object=old).artist is None
    new = ax.core.last_object()
    c.set_color('g')
    assert twin_event(fig, ax, pick_object=new).artist is c


@pytest.mark.parametrize('method', ['hlines', 'vlines', 'eventplot', 'stem'])
def test_mark_defaults_use_configured_cycle_without_advancing(method):
    _, ax = plt.subplots()
    ax.set_prop_cycle(color=['cyan', 'k', 'yellow', 'magenta'])
    ax.plot([1])
    if method == 'stem':
        m, lines, base = ax.stem([1, 2])
        assert m.get_color() == _mpl.to_rgba('cyan')
        assert base.get_color() == _mpl.to_rgba('magenta')
    elif method == 'eventplot':
        lines, = ax.eventplot([1, 2])
    else:
        lines = getattr(ax, method)([1, 2], 0, 1)
    assert ax.core.line_options(1)['color'] == pytest.approx(_mpl.to_rgba('cyan'))
    lines.set_color('r')
    lines.set_color(None)
    assert ax.core.line_options(1)['color'] == pytest.approx(_mpl.to_rgba('cyan'))
    assert ax.plot([2])[0].get_color() == _mpl.to_rgba('k')


@pytest.mark.parametrize('fmt, expected', [('tab:green', 'tab:green'), ('0.5', '0.5'), ('1.0', 'white')])
def test_stem_accepts_whole_colour_formats(fmt, expected):
    _, ax = plt.subplots()
    m, lines, base = ax.stem([1, 2], linefmt=fmt, basefmt=fmt, markerfmt='1')
    assert m.get_color() == base.get_color() == _mpl.to_rgba(expected)
    np.testing.assert_allclose(lines.get_color(), [_mpl.to_rgba(expected)])
    assert ax.core.scatter_options(0)['marker'] == 'triangle_down'


@pytest.mark.parametrize('kind, setter, bad', [
    ('line', 'set_color', 'no_such_colour'), ('line', 'set_alpha', 'bad'), ('line', 'set_linestyle', 'bad'),
    ('dots', 'set_color', 'no_such_colour'), ('ecdf', 'set_color', 'no_such_colour'),
    ('fill', 'set_color', 'no_such_colour'), ('fill', 'set_edgecolor', 'no_such_colour'),
])
def test_invalid_style_preserves_line_markers_and_fill(kind, setter, bad):
    _, ax = plt.subplots()
    if kind == 'fill':
        artist = ax.fill_between([0, 1], [1, 2], color='g', edgecolor='b')
    elif kind == 'ecdf':
        artist = ax.ecdf([1, 2], marker='o')
    else:
        artist, = ax.plot([1, 2], 'go-' if kind == 'line' else 'go')
    ax.plot([3, 4])
    tail = ax.core.last_object()
    before = [entry[2].copy() for _, _, entry in artist._parts()]
    with pytest.raises((TypeError, ValueError)):
        getattr(artist, setter)(bad)
    assert [entry[2] for _, _, entry in artist._parts()] == before
    assert ax.core.find_object(tail) is not None
    ax.legend(['first', 'second'])
    np.testing.assert_equal(ax.core.line_data(-1).y, [3, 4])


def test_drawstyle_and_step():
    ax = plt.gca()
    h = ax.plot([0, 1, 2], [0, 1, 0], ds="steps-post")[0]
    assert h._entry[2]["drawstyle"] == "steps-post" and h.get_drawstyle() == "steps-post"
    h.set_drawstyle("default")
    assert h._entry[2]["drawstyle"] == "default"
    s = ax.step([0, 1, 2], [0, 1, 0], "r--", where="mid", label="s")[0]
    kw = s._entry[2]
    assert kw["drawstyle"] == "steps-mid" and kw["linestyle"] == "dashed" and kw["name"] == "s"
    assert ax.step([0, 1], [1, 0])[0]._entry[2]["drawstyle"] == "steps-pre"  # matplotlib's default
    plt.step([0, 1], [0, 1], where="post")
    assert ax._log[-1][2]["drawstyle"] == "steps-post"
    with pytest.raises(ValueError, match="where"):
        ax.step([0, 1], [0, 1], where="center")
    ax.figure.core.render_rgba()


def test_scatter_sizes_per_point():
    ax = plt.gca()
    sc = ax.scatter([0, 1, 2], [0, 1, 2], s=[4, 16, 64])
    np.testing.assert_allclose(sc._entry[2]["sizes"], np.array([2, 4, 8]) * _mpl.PT)  # s: points^2
    np.testing.assert_allclose(ax.core.scatter_data(0).sizes, np.array([2, 4, 8]) * _mpl.PT)
    np.testing.assert_allclose(sc.get_sizes(), [4, 16, 64])
    assert "sizes" not in ax.scatter([0, 1], [0, 1], s=[25])._entry[2]  # one value: uniform
    sc.set_sizes([1, 1, 1])
    np.testing.assert_allclose(ax.core.scatter_data(0).sizes, np.full(3, _mpl.PT))
    sc.set_sizes(9)
    assert ax.core.scatter_data(0).sizes is None and sc.get_sizes() == pytest.approx([9])
    sc.set_sizes([4, 16, 64])
    sc.set_offsets([[0, 0], [1, 1]])  # a new count drops the per-point sizes, as sextant does
    sc.set_label("x")  # a rebuild must not resend three sizes for two points
    assert ax.core.scatter_data(0).sizes is None and len(ax.core.scatter_data(0).x) == 2
    z = ax.scatter([0, 1], [0, 1], c=[1, 2], s=[9, 36])
    np.testing.assert_allclose(ax.core.scatter_z_data(0).sizes, np.array([3, 6]) * _mpl.PT)
    np.testing.assert_allclose(z.get_sizes(), [9, 36])

    a3 = plt.figure().add_subplot(projection="3d")
    a3.scatter([0, 1], [0, 1], [0, 1], s=[4, 16])
    np.testing.assert_allclose(a3.core.scatter3d_data(0).sizes, np.array([2, 4]) * _mpl.PT)


@pytest.mark.parametrize('align, base', [('bottom', 5), ('center', 4), ('top', 3)])
def test_broken_barh_ranges_colors_and_pick(align, base):
    fig, ax = plt.subplots()
    x = np.array([[1, 2], [7, -3], [9, 1]])
    bars = plt.broken_barh('ranges', (5, 2), align, data={'ranges': x}, facecolors=['r', 'b'], label='runs')
    x[:] = 0
    assert ax.collections == (bars,) and ax.get_legend_handles_labels() == ([bars], ['runs'])
    bars.set_zorder(2.5)
    bars.set_visible(False)
    ax._rebuild()
    assert not ax.core.bar_visible(0) and bars.get_zorder() == 2.5
    bars.set_visible(True)
    d = ax.core.bar_data(0)
    np.testing.assert_equal(d.x, [2, 5.5, 9.5])
    np.testing.assert_equal(d.widths, [2, 3, 1])
    np.testing.assert_equal(d.bottom, [base] * 3)
    np.testing.assert_equal(d.height, [2] * 3)
    np.testing.assert_equal(d.colors, [[1, 0, 0, 1], [0, 0, 1, 1], [1, 0, 0, 1]])
    event = twin_event(fig, ax, pick_object=ax.core.last_object(), pick_index=2)
    assert event.artist is bars and list(event.ind) == [2]
    bars.set_facecolor('k')
    bars.set_edgecolor('r')
    assert ax.core.bar_options(0)['linewidth'] == pytest.approx(_mpl.PT)
    assert bars.get_facecolors()[0].tolist() == [0, 0, 0, 1]
    bars.remove()
    with pytest.raises(ValueError):
        bars.set_color('r')
    assert ax.core.bar_count() == 0


def test_broken_barh_uses_first_axes_color_without_advancing_cycle():
    ax = plt.gca()
    ax.set_prop_cycle(color=['red', 'blue'])
    ax.bar([0], [1])
    strip = ax.broken_barh([(1, 2)], (1, 2))
    np.testing.assert_equal(strip.get_facecolors(), [[1, 0, 0, 1]])
    assert color_of(ax.bar([1], [2])._entry) == (0, 0, 1, 1)


def test_broken_barh_invalid_ranges_leave_limits_alone():
    ax = plt.gca()
    ax.plot([1, 2], [3, 4])
    limits = ax.get_xlim(), ax.get_ylim()
    ax.broken_barh([(np.nan, 5), (np.inf, 1), (50, np.nan)], (100, 2))
    assert (ax.get_xlim(), ax.get_ylim()) == limits
    d = ax.core.bar_data(0)
    assert np.isnan(d.widths).all() and np.isnan(d.bottom).all()


def test_broken_barh_outline_follows_face_until_explicit_edge():
    ax = plt.gca()
    strip = ax.broken_barh([(0, 1), (2, 1)], (1, 2), facecolor='red', edgecolor='face')
    strip.set_facecolor('blue')
    ax._rebuild()
    assert ax.core.bar_options(0)['edgecolor'] == (0, 0, 1, 1)
    with pytest.raises(ValueError, match='edgecolor'):
        strip.set_facecolors(['red', 'blue'])
    np.testing.assert_equal(strip.get_facecolors(), [[0, 0, 1, 1]] * 2)
    strip.set_edgecolor('black')
    strip.set_facecolors(['red', 'blue'])
    assert ax.core.bar_options(0)['edgecolor'] == (0, 0, 0, 1)
    with pytest.raises(ValueError, match='edgecolor'):
        strip.set_edgecolor('face')
    strip.set_facecolor('blue')
    strip.set_edgecolor('face')
    strip.set_facecolor('red')
    assert ax.core.bar_options(0)['edgecolor'] == (1, 0, 0, 1)


def test_broken_barh_data_does_not_replace_default_alignment():
    data = {'ranges': [(1, 3)], 'strip': (4, 2), 'bottom': 'top'}
    plt.broken_barh('ranges', 'strip', data=data)
    np.testing.assert_equal(plt.gca().core.bar_data(0).bottom, [4])


def test_grouped_bar_categories_styles_and_replay():
    ax = plt.gca()
    values = np.array([[3, 7], [4, 8], [5, 9]])
    positions = np.array([2, 6, 10])
    group = plt.grouped_bar(values, positions=positions, labels=iter(['a', 'b']), tick_labels=['x', 'y', 'z'],
                            group_spacing=1, bar_spacing=1, colors=['r'], edgecolor=['k', 'b'], linewidth=[1, 2],
                            orientation='horizontal', left=1, xerr=.5)
    values[:] = positions[:] = 0
    a, b = group.bar_containers
    assert ax.get_legend_handles_labels() == ([a, b], ['a', 'b'])
    assert b.orientation == 'horizontal'
    assert [t.get_text() for t in ax.get_yticklabels()] == ['x', 'y', 'z']
    a.set_heights([5, 6, 7])
    b.set_label('second')
    ax.legend()
    ax._rebuild()
    assert ax.core.bar_count() == 2 and ax.core.bar_options(1)['name'] == 'second'
    assert ax.core.bar_options(1)['linewidth'] == pytest.approx(2 * _mpl.PT)
    assert ax.core.bar_options(1)['edgecolor'] == (0, 0, 1, 1)
    np.testing.assert_equal(ax.core.bar_data(0).x, [1, 5, 9])
    np.testing.assert_equal(ax.core.bar_data(1).x, [3, 7, 11])
    np.testing.assert_equal(ax.core.bar_data(1).widths, [1, 1, 1])
    np.testing.assert_equal(b.datavalues, [7, 8, 9])
    assert ax.bar_label(a)[0].get_position() == (6.5, 1)
    group.remove()
    assert not ax.core.bar_count() and len(ax.texts) == 3
    with pytest.raises(ValueError):
        ax.bar_label(b)


def test_empty_grouped_bar_stays_out_of_legend():
    ax = plt.gca()
    empty, = ax.grouped_bar({'empty': []}).bar_containers
    full, = ax.grouped_bar({'full': [1]}).bar_containers
    ax.legend()
    assert ax.get_legend_handles_labels() == ([full], ['full'])
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ['full']
    ax.legend(['renamed'])
    assert empty.get_label() == 'empty' and not ax.core.bar_options(0)['show_legend']
    assert ax.core.bar_options(1)['name'] == 'full'
    assert '>renamed<' in ax.figure.core.render_svg()[0]
    assert ax.get_legend_handles_labels() == ([full], ['full'])


def test_grouped_bar_legend_and_pick_after_removal():
    fig, ax = plt.subplots()
    first = ax.bar([0], [1])
    a, b = ax.grouped_bar({'a': [1, 2], 'b': [2, 3]}).bar_containers
    first.remove()
    ax.legend(['one', 'two'])
    assert [ax.core.bar_options(i)['name'] for i in range(2)] == ['a', 'b']
    assert [a.get_label(), b.get_label()] == ['a', 'b']
    event = twin_event(fig, ax, pick_object=ax.core.last_object(), pick_index=1)
    assert event.artist is b and list(event.ind) == [1]


def test_grouped_bar_default_spacing_masks_and_colors():
    ax = plt.gca()
    result = ax.grouped_bar({'up': iter([1, 2]), 'down': np.ma.array([-2, 3], mask=[0, 1])},
                            bottom=3, yerr=[[.1, .2], [.3, .4]])
    a, b = result.bar_containers
    np.testing.assert_allclose(ax.core.bar_data(0).x, [-1/7, 6/7])
    assert ax.core.bar_options(1)['color'] == pytest.approx(_mpl.to_rgba('C1'))
    assert ax.core.bar_options(1)['errorbar']['color'] == (0, 0, 0, 1)
    assert ax.get_legend_handles_labels() == ([a, b], ['up', 'down'])
    labels = plt.bar_label(b, fmt='%.1f', padding=[2, 3])
    assert [t.get_text() for t in labels] == ['-2.0', '']
    assert labels[0].get_position() == pytest.approx((1/7, .9))
    assert labels[0]._entry[2]['dy'] == pytest.approx(-2 * _mpl.PT)
    assert ax.core.text_data(1).text == ''
    assert color_of(ax.bar([0], [1])._entry) == hexrgba(_mpl.TAB10[2])


def test_bar_label_masked_integer_heights_and_edits():
    ax = plt.gca()
    values = np.ma.array([3, 4], mask=[False, True])
    bars = ax.bar([0, 1], values)
    assert [t.get_text() for t in ax.bar_label(bars, fmt='{:d}')] == ['3', '']
    values[:] = [1, 2**53 + 1]
    values[0] = np.ma.masked
    bars.set_heights(values)
    values[:] = 0
    ax._rebuild()
    assert [t.get_text() for t in ax.bar_label(bars, fmt='{:d}')] == ['', '9007199254740993']


def test_grouped_bar_masked_integer_columns():
    ax = plt.gca()
    values = np.ma.array([[1, 2], [3, 4]], mask=[[0, 1], [1, 0]])
    a, b = ax.grouped_bar(values).bar_containers
    values[:] = 0
    ax._rebuild()
    assert [t.get_text() for t in ax.bar_label(a, fmt='{:d}')] == ['1', '']
    assert [t.get_text() for t in ax.bar_label(b, fmt='{:d}')] == ['', '4']


def test_bar_label_formats_exact_recorded_integer():
    ax = plt.gca()
    n = 2**53 + 1
    bars = ax.bar([0], [n])
    assert ax.bar_label(bars, fmt='{:d}')[0].get_text() == '9007199254740993'
    bars.set_heights([-n])
    ax._rebuild()
    assert ax.bar_label(bars, fmt=lambda v: f'{v:d}')[0].get_text() == '-9007199254740993'


def test_bar_label_integer_formats_and_offsets():
    ax = plt.gca()
    plain = ax.bar([1, 2], [3, -4])
    grouped, = ax.grouped_bar([[3, -4]]).bar_containers
    for bars in (plain, grouped):
        a, b = ax.bar_label(bars, fmt='{:03d}', padding=2)
        assert [a.get_text(), b.get_text()] == ['003', '-04']
        assert b.xyann == (0, -2) and b.xy[1] == -4
        assert b.get_verticalalignment() == 'top' and b.get_horizontalalignment() == 'center'
        ax._rebuild()
        assert ax.bar_label(bars, fmt=lambda x: f'{x:d}')[0].get_text() == '3'


def test_grouped_bar_tabular_inputs_and_one_conversion():
    ax = plt.gca()

    class Table:
        columns = ['a', 'b']
        index = ['x', 'y', 'z']
        calls = 0

        def to_numpy(self):
            self.calls += 1
            return np.array([[1, 2], [3, 4], [5, 6]])

    class Once:
        calls = 0

        def __str__(self):
            self.calls += 1
            return 'one'

    table, label = Table(), Once()
    with pytest.warns(PendingDeprecationWarning):
        matrix = np.matrix(table.to_numpy())
    table.calls = 0
    for data in [matrix, table]:
        first, second = ax.grouped_bar(data).bar_containers
        assert first.datavalues.tolist() == [1, 3, 5] and second.datavalues.tolist() == [2, 4, 6]
    assert ax.get_legend_handles_labels()[1] == ['a', 'b']
    assert [t.get_text() for t in ax.get_xticklabels()] == ['x', 'y', 'z']
    ax.bar_label(first, iter([label]))
    ax._rebuild()
    assert table.calls == label.calls == 1


def test_bar_label_skips_nonfinite_and_masked_data():
    ax = plt.gca()
    b = ax.bar(range(4), np.ma.array([1, 2, np.inf, np.nan], mask=[0, 1, 0, 0]))
    assert [t.get_text() for t in ax.bar_label(b, ['a', 'b', 'c', 'd'])] == ['a', '', '', '']
    assert np.isfinite(ax.get_ylim()).all()


def test_bar_label_matches_core_error_magnitudes_and_missing_ends():
    ax = plt.gca()
    up = ax.bar([0], [3], yerr=-.5)
    down = ax.bar([1], [-3], err=sextant.ErrorBar(y_cap_hi=[.5]))
    across = ax.barh([2], [-2], err=sextant.ErrorBar(x_cap_hi=[-.75]))
    assert ax.bar_label(up)[0].xy == (0, 3.5)
    assert ax.bar_label(down)[0].xy == (1, -3.5)
    assert ax.bar_label(across)[0].xy == (-2.75, 2)


@pytest.mark.parametrize('width', [np.nan, [.5, np.nan]])
def test_bar_label_skips_nan_width(width):
    ax = plt.gca()
    bars = ax.bar([0, 1], [2, 3], width=width)
    labels = ax.bar_label(bars, ['a', 'b'])
    assert [t.get_text() for t in labels] == (['', ''] if np.isscalar(width) else ['a', ''])
    assert ax.core.text_data(1).text == ''


def test_labels_recover_after_failed_replay():
    ax = plt.gca()
    pie = ax.pie([1, 3], labeldistance=None)
    opts = ax._log[-1][2]
    t, u = ax.pie_label(pie, '{frac:.0%}')
    b, = ax.grouped_bar([[3]]).bar_containers
    label, = ax.bar_label(b, padding=2)
    opts['radius'] = 0  # fail before the texts are drawn
    with pytest.raises(ValueError, match='radius'):
        ax._rebuild()
    assert ax.core.text_count() == 0
    opts['radius'] = 1
    ax._rebuild()
    assert [ax.core.text_data(i).text for i in range(3)] == ['25%', '75%', '3']
    assert label.xyann == (0, 2) and label.xy[1] == 3
    t.remove()
    u.set_text('three quarters')
    assert ax.core.text_data(0).text == 'three quarters'


def test_empty_bars_no_rank_and_failed_setter_keeps_style():
    ax = plt.gca()
    empty = ax.broken_barh([], (0, 1), zorder=-1)
    empty.set_zorder(-2)
    group = ax.grouped_bar([[], []], zorder=-3)
    assert not ax.bar_label(group.bar_containers[0])
    full = ax.broken_barh([(1, 2)], (1, 2), facecolors='red')
    with pytest.raises((ValueError, TypeError)):
        full.set_facecolor('not-a-color')
    ax._rebuild()
    assert ax.core.bar_options(3)['zorder'] == 0
    np.testing.assert_equal(full.get_facecolors(), [[1, 0, 0, 1]])
    ax.cla()
    with pytest.raises(ValueError):
        empty.set_zorder(3)


def test_bar_label_stacked_errors_and_center():
    ax = plt.gca()
    b = ax.bar([1, 3], [2, -4], bottom=[5, 6], yerr=[[.1, .2], [.3, .4]])
    texts = ax.bar_label(b, fmt='{:g} kg', padding=3)
    assert [(t.get_text(), t.get_position()) for t in texts] == [('2 kg', (1, 7.3)), ('-4 kg', (3, 1.8))]
    assert (ax.core.text_data(0).text, ax.core.text_data(1).y) == ('2 kg', 1.8)
    ax.invert_yaxis()
    middle = ax.bar_label(b, ['a'], fmt=lambda x: f'{x:+g}', label_type='center', padding=1)
    assert [t.get_text() for t in middle] == ['a', '-4']
    assert [t.get_position() for t in middle] == [(1, 6), (3, 4)]
    assert middle[0]._entry[2]['dy'] == pytest.approx(-_mpl.PT)
    assert middle[1]._entry[2]['va'] == 'center'
    labels = ax.bar_label(ax.hist([1, 3, 3], bins=[0, 2, 6], bottom=2)[2])
    assert [t.get_position() for t in labels] == [(1, 3), (4, 4)]
    assert [t.get_text() for t in labels] == ['1', '2']


def test_bar_label_text_edits_survive():
    ax = plt.gca()
    bars = ax.barh([4], [2], left=3, xerr=.5)
    bars.set_heights([6])
    ax.invert_xaxis()
    t, = ax.bar_label(bars, padding=3, zorder=7)
    assert t.get_position() == (9.5, 4) and t.get_zorder() == 7
    assert t._entry[2]['ha'] == 'right' and t._entry[2]['dx'] == pytest.approx(-3 * _mpl.PT)
    t.set_text('six')
    t.set_visible(False)
    t.set_color('r')
    assert not ax.core.text_visible(0) and ax.core.text_data(0).text == 'six'
    np.testing.assert_equal(bars.datavalues, [6])
    with pytest.raises((ValueError, TypeError)):
        t.set_color('not-a-color')
    ax._rebuild()
    assert ax.core.text_data(0).text == 'six'
    ax.cla()
    with pytest.raises(ValueError):
        t.set_text('gone')


def test_pie_label_anchors_extend_automatic_limits_and_render():
    fig, ax = plt.subplots()
    pie = ax.pie([1, 1], labeldistance=None)
    limits = ax.get_xlim(), ax.get_ylim()
    ranks = list(ax._zorders._values)
    ax.pie_label(pie, ['inside', 'inside'])
    assert (ax.get_xlim(), ax.get_ylim()) == limits
    ax.pie_label(pie, ['A', 'B'], distance=1.2, textprops={'color': 'r', 'fontsize': 14})
    ax._rebuild()
    pixels = fig.core.render_rgba(width=400, height=400)
    red = (pixels[..., 0] > 210) & (pixels[..., 1] < 80) & (pixels[..., 2] < 80)
    assert red[:100].sum() > 20 and red[-100:].sum() > 20
    lo, hi = ax.get_ylim()
    assert lo < -1.2 and hi > 1.2
    assert ax._zorders._values == ranks and not ax.collections
    assert ax.core.scatter_count() == 2
    for i in range(2):
        assert not ax.core.scatter_options(i)['show_legend']
        data = ax.core.scatter_data(i)
        assert not (np.isfinite(data.x) & np.isfinite(data.y)).any()
    other = ax.scatter([0], [0], label='other')
    pie.remove()
    assert ax.core.scatter_count() == 1 and ax.core.text_count() == 0
    assert ax.get_legend_handles_labels() == ([other], ['other'])
    other.set_visible(False)
    assert not ax.core.scatter_visible(0)


def test_unnormalized_pie_fractions_do_not_alias_record():
    ax = plt.gca()
    pie = ax.pie([.25, .5], normalize=False)
    fractions = pie.fracs
    assert not fractions.flags.writeable
    fractions.flags.writeable = True
    fractions[:] = 0
    np.testing.assert_equal(pie.fracs, [.25, .5])
    ax._rebuild()
    np.testing.assert_equal(ax.core.pie_data(0).values, [.25, .5])


def test_pie_label_large_integer_fractions_and_override_style():
    ax = plt.gca()
    p = ax.pie([2**62, 2**62], explode=[.2, 0], labeldistance=None)
    np.testing.assert_equal(p.fracs, [.5, .5])
    t, u = ax.pie_label(p, '{absval:d}: {frac:.0%}', textprops={'ha': 'left', 'visible': False}, distance=.5)
    assert t.get_position() == pytest.approx((0, .7))
    assert t.get_text() == '4611686018427387904: 50%' and not ax.core.text_visible(0)
    assert t._entry[2]['ha'] == 'left'
    assert p[-1] == [t, u]
    with pytest.raises((ValueError, TypeError)):
        p.wedges[0].set_facecolor('not-a-color')
    ax._rebuild()
    assert ax.core.text_count() == 2


def test_pie_label_empty_explode_uses_wedge_centers():
    ax = plt.gca()
    p = ax.pie([1, 1], center=(1, 2), radius=2, explode=[])
    a, b = ax.pie_label(p, ['a', 'b'], distance=.5)
    assert a.get_position() == pytest.approx((1, 3))
    assert b.get_position() == pytest.approx((1, 1))


def test_pie_container_sequence_tracks_added_groups():
    ax = plt.gca()
    pie = ax.pie([1, 2], labeldistance=None, autopct='%g%%')
    assert not isinstance(pie, tuple)
    wedges, empty, percents = pie
    labels = ax.pie_label(pie, ['a', 'b'])
    assert pie[:] == tuple(pie) == (wedges, empty, percents, labels)
    assert pie[-1] is labels and pie.texts == [percents, labels]
    with pytest.raises(TypeError):  # Matplotlib 3.11.2 implements indexing, not __len__.
        len(pie)


def test_pie_label_geometry_formats_and_removal():
    ax = plt.gca()
    data = np.array([1, 3])
    p = ax.pie(data, explode=[.2, 0], radius=2, center=(1, -1), startangle=45, counterclock=False,
               labeldistance=None)
    data[:] = 0
    wedges, empty = p
    assert p.wedges is wedges and not empty
    labels = plt.pie_label(p, '{absval:d} ({frac:.0%})', distance=1.2, rotate=True, textprops={'color': 'k'})
    assert p.texts == [labels] and ax.texts == tuple(labels)
    assert [t.get_text() for t in labels] == ['1 (25%)', '3 (75%)']
    assert labels[0].get_position() == pytest.approx((3.6, -1))
    assert labels[1].get_position() == pytest.approx((-1.4, -1))
    assert labels[1]._entry[2]['ha'] == 'right'
    labels[0].set_position((1, 1))
    labels[1].remove()
    ax._rebuild()
    assert ax.core.text_count() == 1 and ax.core.text_data(0).x == 1
    assert ax.core.text_data(0).text == '1 (25%)'
    np.testing.assert_equal(ax.core.pie_data(0).values, [1, 3])
    p.remove()
    assert ax.core.pie_count() == ax.core.text_count() == 0
    with pytest.raises(ValueError):
        ax.pie_label(p, ['a', 'b'])


@pytest.mark.parametrize('draw', [
    lambda ax: ax.broken_barh([(1, 2)], (0, 1), hatch='/'),
    lambda ax: ax.broken_barh([(1, 2), (3,)], (0, 1)),
    lambda ax: ax.grouped_bar([[1], [2]], hatch='x'),
    lambda ax: ax.grouped_bar([[1], [2]], colors=['r', 'not-a-color']),
    lambda ax: ax.grouped_bar([[1], [2]], tick_labels=['a', 'b']),
    lambda ax: ax.grouped_bar([[1]], tick_labels=['\ud800']),
    lambda ax: ax.broken_barh([(0, 1)], (0, 1), facecolors=['r', 'not-a-color']),
    lambda ax: ax.grouped_bar([[1, 2, 3]], positions=[0, 1, 5]),
    lambda ax: ax.bar_label(ax.patches[0], ha='left'),
    lambda ax: ax.bar_label(ax.patches[0], fmt=lambda n: 1 / (2-n)),
    lambda ax: ax.pie_label(ax.p, ['a', 'b'], textprops={'fontweight': 'bold'}),
    lambda ax: ax.pie_label(ax.p, ['a'], alignment='outer'),
])
def test_bar_and_label_failures_leave_no_trace(draw):
    ax = plt.gca()
    ax.bar([0, 1], [1, 2])
    ax.p = ax.pie([1, 2])
    before = len(ax._log), ax.get_xlim(), ax.get_ylim(), ax._patch_cycle, ax.core.bar_count(), ax.core.text_count()
    with pytest.raises((TypeError, ValueError, ZeroDivisionError)):
        draw(ax)
    assert before == (len(ax._log), ax.get_xlim(), ax.get_ylim(), ax._patch_cycle,
                      ax.core.bar_count(), ax.core.text_count())


@pytest.mark.parametrize('kind', ['broken_barh', 'grouped_bar', 'bar_label', 'pie_label'])
def test_bar_and_label_ink(kind):
    fig, ax = plt.subplots()
    if kind == 'bar_label':
        ax.bar_label(ax.bar([0, 1], [2, 3]), label_type='center', color='r', fontsize=18)
    elif kind == 'pie_label':
        ax.pie_label(ax.pie([1, 3]), ['one', 'two'], textprops={'color': 'r', 'fontsize': 18})
    elif kind == 'grouped_bar':
        ax.grouped_bar([[2, 1], [1, 2]], colors=['r', 'b'])
    else:
        ax.broken_barh([(1, 2), (5, 1)], (2, 1), facecolors=['r', 'b'])
    pixels = fig.core.render_rgba(width=400, height=300)
    assert ((pixels[..., 0] > 210) & (pixels[..., 1] < 80) & (pixels[..., 2] < 80)).sum() > 30
    if kind in ('grouped_bar', 'broken_barh'):
        assert ((pixels[..., 2] > 210) & (pixels[..., 1] < 80) & (pixels[..., 0] < 80)).sum() > 100


def test_bar_bottom_barh_and_hist_orientation():
    ax = plt.gca()
    b = ax.bar([0, 1, 2], [1, 2, 3], bottom=[3, 2, 1])
    np.testing.assert_array_equal(ax.core.bar_data(0).bottom, [3, 2, 1])
    ax.bar([0, 1, 2], [1, 1, 1], bottom=4)
    np.testing.assert_array_equal(ax.core.bar_data(1).bottom, [4, 4, 4])
    b.set_heights([2, 2, 2])
    np.testing.assert_array_equal(ax.core.bar_data(0).bottom, [3, 2, 1])  # same count: bases kept

    h = ax.barh([1, 2, 3], [10, 20, 30], height=0.5, left=1, xerr=[1, 2, 3], tick_label=["a", "b", "c"])
    kw = h._entry[2]
    assert kw["orientation"] == "horizontal" and kw["width"] == pytest.approx(0.5)
    np.testing.assert_array_equal(ax.core.bar_data(2).bottom, [1, 1, 1])
    assert ax._log[-1][0] == "set_yticks" and ax._log[-1][1][1] == ["a", "b", "c"]
    np.testing.assert_array_equal(h.datavalues, [10, 20, 30])
    plt.barh([0], [5])
    assert ax._log[-1][2]["orientation"] == "horizontal"
    with pytest.raises(ValueError, match="height"):
        ax.barh([0, 1], [1, 1], height=[0.5])

    n, _, hb = ax.hist([1, 2, 2, 3, 3, 3], bins=3, orientation="horizontal", bottom=1)
    assert hb._entry[2]["orientation"] == "horizontal"
    np.testing.assert_array_equal(ax.core.bar_data(4).bottom, [1, 1, 1])
    with pytest.raises(ValueError, match="orientation"):
        ax.hist([1, 2], orientation="sideways")
    ax.figure.core.render_rgba()


def test_per_bar_widths_and_colors():
    ax = plt.gca()
    widths = np.array([1.0, 2.0, 0.5])
    bars = plt.bar([0, 4, 8], [1, 2, 3], width=widths, align="edge", color=["r", (0, 0, 1, 0.5)])
    widths[:] = 0
    bars.set_heights([3, 2, 1])
    ax._rebuild()
    d = ax.core.bar_data(0)
    np.testing.assert_array_equal(d.x, [0.5, 5, 8.25])
    np.testing.assert_array_equal(d.widths, [1, 2, 0.5])
    np.testing.assert_array_equal(d.colors, [(1, 0, 0, 1), (0, 0, 1, 0.5), (1, 0, 0, 1)])
    plt.barh([1, 3], [5, 6], height=[0.25, 0.75], color=["#00f"])
    d = ax.core.bar_data(1)
    np.testing.assert_array_equal(d.widths, [0.25, 0.75])
    np.testing.assert_array_equal(d.colors, [(0, 0, 1, 1)] * 2)
    ax.bar([0, 1], [1, 2], color=[1, 0, 0])  # one RGB colour
    assert ax.core.bar_data(2).colors is None
    assert color_of(ax.bar([0], [1])._entry) == hexrgba(_mpl.TAB10[0])


def test_bar_widths_signed_and_uneven():
    ax = plt.gca()
    ax.bar([1, 2], [3, 4], width=[-0.5, -0.25], align="edge")  # right edges on x
    d = ax.core.bar_data(0)
    np.testing.assert_array_equal(d.x, [0.75, 1.875])
    np.testing.assert_array_equal(d.widths, [0.5, 0.25])
    ax.barh([0, 4], [1, 2], widths=[1, 2], align="edge", color=(Fraction(1, 2), 0, 0))
    np.testing.assert_array_equal(ax.core.bar_data(1).x, [0.5, 5])
    assert ax.core.bar_data(1).colors is None
    ax.bar([0, 4, 5], [1, 2, 3], width=1)
    assert ax.core.bar_options(2)["width"] * 4 == 1  # a fraction of the first pair's spacing
    ax.bar([2, 2, 5], [1, 2, 3], width=1)  # no spacing to be a fraction of
    np.testing.assert_array_equal(ax.core.bar_data(3).widths, [1, 1, 1])


def test_bar_core_keywords_are_owned_and_take_no_cycle_color():
    ax = plt.gca()
    w = np.array([1.0, 2.0])
    bars = ax.bar([0, 4], [1, 2], widths=w, colors=["r", "b"])
    w[:] = 0
    ax._rebuild()
    np.testing.assert_array_equal(ax.core.bar_data(0).widths, [1, 2])
    assert color_of(ax.bar([8], [3])._entry) == hexrgba(_mpl.TAB10[0])
    bars.set_heights([5, 6])
    ax._rebuild()
    np.testing.assert_array_equal(ax.core.bar_data(0).colors, [(1, 0, 0, 1), (0, 0, 1, 1)])


def test_bar_heights_after_the_bar_count_changed():
    ax = plt.gca()
    bars = ax.bar([0, 4], [1, 2], width=[1, 2], color=["r", "b"], bottom=[1, 2], yerr=[0.1, 0.2])
    ax.core.set_bar_data(0, [0, 4, 8], [1, 2, 3])  # as the window's Data panel can
    h = np.array([3.0, 2, 1])
    bars.set_heights(h)
    h[:] = 0
    ax._rebuild()
    d = ax.core.bar_data(0)
    np.testing.assert_array_equal(d.height, [3, 2, 1])
    assert d.widths is None and d.colors is None and d.bottom is None


def test_bar_edge_alignment_side():
    ax = plt.gca()
    ax.bar([2, 2, 5], [1, 2, 3], width=-1, align="edge")
    np.testing.assert_array_equal(ax.core.bar_data(0).x, [1.5, 1.5, 4.5])
    ax.bar([0, 2], [1, 2], width=1, widths=[], align="edge")
    np.testing.assert_array_equal(ax.core.bar_data(1).x, [0.5, 2.5])


def test_bar_widths_none_is_not_given():
    ax = plt.gca()
    ax.bar([2, 2, 5], [1, 2, 3], width=1, widths=None)
    np.testing.assert_array_equal(ax.core.bar_data(0).widths, [1, 1, 1])


def test_polar_bar_heights_after_the_bar_count_changed():
    ax = plt.subplot(projection="polar")
    bars = ax.bar([0, 1], [1, 2], width=[0.5, 0.25])
    ax.core.set_bar_data(0, [0, 1, 2], [1, 2, 3])
    bars.set_heights([3, 2, 1])
    ax._rebuild()
    np.testing.assert_array_equal(ax.core.bar_data(0).height, [3, 2, 1])


def test_bar_error_object_is_owned():
    ax = plt.gca()
    e = np.array([0.1, 0.2])
    ax.bar([0, 1], [1, 2], err=sextant.ErrorBar(y_cap_lo=e))
    e[:] = 9
    ax._rebuild()
    np.testing.assert_array_equal(ax.core.bar_errorbar(0).y_cap_lo, [0.1, 0.2])


def test_bar_errors_and_labels_on_replay():
    ax = plt.gca()
    err, labels = np.array([0.1, 0.2]), ["a", "b"]
    bars = ax.bar([0, 4], [1, 2], yerr=err, hint_labels=labels)
    err[:], labels[0] = 9, "z"
    ax._rebuild()
    np.testing.assert_array_equal(ax.core.bar_errorbar(0).y_cap_lo, [0.1, 0.2])
    assert ax.core.bar_options(0)["hint_labels"] == ["a", "b"]
    # A bar more, with its error; the core drops the labels of another bar count.
    ax.core.set_bar_data(0, [0, 4, 8], [1, 2, 3])
    ax.core.set_bar_errorbar(0, sextant.ErrorBar(y_cap_lo=[0.1, 0.2, 0.3]))
    bars.set_heights([3, 2, 1])
    ax._rebuild()
    np.testing.assert_array_equal(ax.core.bar_errorbar(0).y_cap_lo, [0.1, 0.2, 0.3])
    assert ax.core.bar_options(0)["hint_labels"] == []


@pytest.mark.parametrize("width", [[], [1], [1, 1, 1]])
def test_per_bar_width_length(width):
    with pytest.raises(ValueError, match="width"):
        plt.bar([0, 1], [1, 2], width=width)
    assert plt.gca().core.bar_count() == 0


def test_axhline_axvline():
    ax = plt.gca()
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    h = ax.axhline(5, xmin=0.25, xmax=0.75, ls="--", label="limit")
    kw = h._entry[2]
    assert ax.core.axline_count() == 1 and ax.core.axline_data(0).value == 5
    assert kw["orientation"] == "horizontal" and (kw["from_"], kw["to"]) == (0.25, 0.75)
    assert kw["linestyle"] == "dashed" and kw["name"] == "limit"
    assert kw["linewidth"] == pytest.approx(1.5 * _mpl.PT)
    assert color_of(h._entry) == hexrgba(_mpl.TAB10[0])  # 'C0', as matplotlib ...
    assert color_of(ax.plot([0, 1])[0]._entry) == hexrgba(_mpl.TAB10[0])  # ... without moving the cycle
    assert h.get_ydata() == [5, 5] and h.get_xdata() == [0.25, 0.75]
    h.set_ydata(6)
    assert ax.core.axline_data(0).value == 6
    h.set_xdata([0, 1])
    assert (h._entry[2]["from_"], h._entry[2]["to"]) == (0, 1)
    h.set_color("red")  # a rebuild replays the move
    assert ax.core.axline_data(0).value == 6 and color_of(h._entry) == (1, 0, 0, 1)

    v = plt.axvline(2, color="k", lw=3, alpha=0.5)
    kw = v._entry[2]
    assert kw["orientation"] == "vertical" and kw["alpha"] == 0.5 and kw["linewidth"] == pytest.approx(3 * _mpl.PT)
    assert v.get_xdata() == [2, 2]
    ax.set_prop_cycle(color=["#00ff00"])
    assert color_of(ax.axhline(1)._entry) == (0, 1, 0, 1)  # C0 is the cycle's first
    ax.figure.core.render_rgba()


def test_axhspan_axvspan():
    ax = plt.gca()
    s = ax.axhspan(1, 2, xmin=0.1, label="band")
    kw = s._entry[2]
    assert ax.core.axspan_count() == 1 and s.get_span() == (1, 2)
    assert kw["orientation"] == "horizontal" and kw["from_"] == 0.1 and kw["name"] == "band"
    assert kw["alpha"] == 1.0 and "linewidth" not in kw  # opaque, no outline, as matplotlib
    assert color_of(s._entry) == hexrgba(_mpl.TAB10[0])
    assert color_of(ax.bar([0], [1])._entry) == hexrgba(_mpl.TAB10[0])  # the patch cycle did not move
    s.set_span(3, 4)
    assert (ax.core.axspan_data(0).lo, ax.core.axspan_data(0).hi) == (3, 4)

    v = plt.axvspan(5, 4, fc="red", ec="k", alpha=0.3)
    kw = v._entry[2]
    assert kw["orientation"] == "vertical" and kw["alpha"] == 0.3
    assert color_of(v._entry) == (1, 0, 0, 1) and kw["linewidth"] == pytest.approx(_mpl.PT)
    assert (ax.core.axspan_data(1).lo, ax.core.axspan_data(1).hi) == (4, 5)
    assert "linewidth" not in ax.axvspan(0, 1, ec="none")._entry[2]
    v.set_alpha(None)
    v.set_facecolor("blue")
    assert v._entry[2]["alpha"] == 1.0 and ax.core.axspan_data(0).lo == 3  # replay kept the move
    ax.legend()
    svg, _ = ax.figure.core.render_svg()
    assert "band" in svg


def test_fill_between():
    ax = plt.gca()
    x = np.arange(5.0)
    f = ax.fill_between(x, x, label="area")
    kw = f._entry[2]
    assert f._entry[0] == "fill" and f._entry[1][2] == 0.0  # y2 = 0, a number
    assert color_of(f._entry) == hexrgba(_mpl.TAB10[0]) and kw["name"] == "area"
    assert "linewidth" not in kw and "edgecolor" not in kw and "exclude" not in kw  # no outline, as matplotlib
    # The patch cycle moved, the line cycle did not (matplotlib 3.10).
    assert color_of(ax.bar([0], [1])._entry) == hexrgba(_mpl.TAB10[1])
    assert color_of(ax.plot([0, 1])[0]._entry) == hexrgba(_mpl.TAB10[0])

    g = ax.fill_between(x, x, x + 1, where=x != 2, step="mid", interpolate=True, color="r", alpha=0.5)
    kw = g._entry[2]
    assert kw["exclude"].tolist() == [False, False, True, False, False]  # the inverse of where
    assert kw["drawstyle"] == "steps-mid" and kw["interpolate"] is True and kw["alpha"] == 0.5
    assert color_of(g._entry) == (1, 0, 0, 1)
    # color= is the outline's too, at 1 pt; sextant's alpha fades it, as matplotlib's.
    assert kw["edgecolor"] == (1, 0, 0, 1) and kw["linewidth"] == pytest.approx(_mpl.PT)
    assert "exclude" not in ax.fill_between(x, x, where=np.ones(5, bool))._entry[2]
    e = ax.fill_between(x, x, fc="b", ec="k", lw=2, ls="--")
    kw = e._entry[2]
    assert kw["edgecolor"] == (0, 0, 0, 1) and kw["linewidth"] == pytest.approx(2 * _mpl.PT)
    assert kw["linestyle"] == "dashed"
    assert ax.core.fill_count() == 4
    for bad in (lambda: ax.fill_between(x, x, step="side"), lambda: ax.fill_between(x, x, where=[True])):
        with pytest.raises(ValueError):
            bad()

    # Handles: set_data as matplotlib 3.10's (where included); a rebuild replays it.
    g.set_data(x, 2 * x, 0, where=x < 3)
    d = ax.core.fill_data(1)
    np.testing.assert_array_equal(d.y1, 2 * x)
    assert d.exclude.tolist() == [False, False, False, True, True]
    g.set_alpha(0.25)
    assert g._entry[2]["alpha"] == 0.25 and g._entry[2]["edgecolor"] == (1, 0, 0, 1)  # alpha fades both
    g.set_facecolor("g")
    d = ax.core.fill_data(1)
    np.testing.assert_array_equal(d.y1, 2 * x)
    assert d.exclude.tolist() == [False, False, False, True, True]
    g.set_data(x, x, 1)
    assert ax.core.fill_data(1).exclude is None and "exclude" not in g._entry[2]
    g.set_edgecolor("none")
    assert "linewidth" not in g._entry[2]
    np.testing.assert_array_equal(g.get_data()[2], np.ones(5))
    ax.legend()
    svg, _ = ax.figure.core.render_svg()
    assert "area" in svg


def test_fill_betweenx():
    ax = plt.gca()
    y = np.arange(4.0)
    f = ax.fill_betweenx(y, y, 3, where=[True, True, False, True])
    kw = f._entry[2]
    assert kw["orientation"] == "vertical" and kw["exclude"].tolist() == [False, False, True, False]
    d = ax.core.fill_data(0)  # the core's arrays read y, x1, x2
    np.testing.assert_array_equal(d.x, y)
    np.testing.assert_array_equal(d.y2, np.full(4, 3.0))
    ax.figure.core.render_rgba()


def test_stackplot():
    ax = plt.gca()
    x = np.arange(4.0)
    ys = np.array([[1.0, 2, 3, 4], [1, 1, 1, 1], [2, 0, 2, 0]])
    layers = ax.stackplot(x, *ys, labels=["a", "b"])
    assert len(layers) == 3 and ax.core.stack_count() == 1 and ax.core.fill_count() == 0
    assert all(isinstance(h, _mpl.StackLayer) for h in layers)
    # One line-cycle colour per layer; the patch cycle untouched (matplotlib 3.10).
    assert [tuple(round(c, 3) for c in h.get_facecolor()) for h in layers] == [hexrgba(c) for c in _mpl.TAB10[:3]]
    assert color_of(ax.plot([0, 1])[0]._entry) == hexrgba(_mpl.TAB10[3])
    assert color_of(ax.bar([0], [1])._entry) == hexrgba(_mpl.TAB10[0])
    # Labels past the given ones are unnamed.
    assert [h.get_label() for h in layers] == ["a", "b", ""]
    np.testing.assert_array_equal(ax.core.stack_data(0).ys, ys)
    # A layer's values and colour are its own; the stack restacks, and a replay keeps them.
    layers[0].set_data(x, 0, 9)
    layers[2].set_color("k")
    layers[1].set_label("B")
    np.testing.assert_array_equal(layers[0].get_data()[1], np.full(4, 9.0))
    np.testing.assert_array_equal(layers[1].get_data()[1], ys[1])
    assert layers[2].get_facecolor() == (0, 0, 0, 1) and layers[1].get_label() == "B"
    ax._rebuild()
    np.testing.assert_array_equal(ax.core.stack_data(0).ys[0], np.full(4, 9.0))
    ax.legend()
    svg, _ = ax.figure.core.render_svg()
    assert ">a<" in svg and ">B<" in svg

    ax.cla()
    sym = ax.stackplot(x, ys[:2], colors=["r"], baseline="sym", alpha=0.5, ec="k", step="post")
    assert [h.get_facecolor() for h in sym] == [(1, 0, 0, 1)] * 2  # colors repeat
    kw = sym[0]._opts()
    assert kw["alpha"] == 0.5 and kw["edgecolor"] == (0, 0, 0, 1) and kw["drawstyle"] == "steps-post"
    assert kw["baseline"] == "sym" and sym[1].get_edgecolor() == (0, 0, 0, 1)
    with pytest.raises(ValueError, match="hatch"):
        ax.stackplot(x, ys, hatch="//")
    with pytest.raises(TypeError):
        ax.stackplot(x)
    ax.figure.core.render_rgba()


def test_stackplot_layers_as_artists():
    # The stack is one sextant object, but matplotlib code sees a handle per layer.
    ax = plt.gca()
    x = np.arange(3.0)
    layers = ax.stackplot(x, [1, 1, 1], [2, 2, 2], labels=["a", "b"])
    line = ax.plot(x, x, label="l")[0]
    assert list(ax.collections) == layers and ax.get_children()[:2] == layers
    assert [c.get_facecolor() for c in ax.collections] == [h.get_facecolor() for h in layers]
    assert plt.findobj(ax, _mpl.StackLayer) == layers
    assert ax.get_legend_handles_labels() == ([*layers, line], ["a", "b", "l"])
    # legend(labels) names each layer in turn, then the series after it.
    ax.legend(["s1", "s2", "L"])
    assert [h.get_label() for h in layers] == ['a', 'b']
    svg, _ = ax.figure.core.render_svg()
    assert all(f">{t}<" in svg for t in ("s1", "s2", "L"))


# Every pyplot call that draws a labelled artist: the handles it returns are what matplotlib code sees in the
# legend and the artist lists. A private wrapper there (as `_Stack` was in 1.4.0) breaks this contract.
def _handles(ret):
    if isinstance(ret, _mpl.PieContainer):
        return ret.wedges
    if isinstance(ret, tuple):  # hist -> (n, bins, patches)
        ret = ret[-1]
    if isinstance(ret, list):
        return ret
    if hasattr(ret, "patches"):  # BarContainer
        return list(ret.patches)
    return [ret]


_x = np.arange(3.0)
_DRAW = {
    "plot": lambda ax: ax.plot(_x, _x, label="t"),
    "step": lambda ax: ax.step(_x, _x, label="t"),
    "scatter": lambda ax: ax.scatter(_x, _x, label="t"),
    "bar": lambda ax: ax.bar(_x, _x + 1, label="t"),
    "barh": lambda ax: ax.barh(_x, _x + 1, label="t"),
    "hist": lambda ax: ax.hist([1.0, 2, 2, 3], label="t"),
    "fill_between": lambda ax: ax.fill_between(_x, _x, label="t"),
    "fill_betweenx": lambda ax: ax.fill_betweenx(_x, _x, label="t"),
    "stackplot": lambda ax: ax.stackplot(_x, [1, 1, 1], labels=["t"]),
    "errorbar": lambda ax: ax.errorbar(_x, _x, yerr=0.1, label="t"),
    "axhline": lambda ax: ax.axhline(1, label="t"),
    "axvspan": lambda ax: ax.axvspan(0, 1, label="t"),
    "pie": lambda ax: ax.pie([1, 2], labels=["t", "u"]),
}


@pytest.mark.parametrize("draw", _DRAW.values(), ids=_DRAW.keys())
def test_handles_contract(draw):
    ax = plt.gca()
    ret = draw(ax)
    handles = [h for h in _handles(ret) if hasattr(h, "get_label")]
    assert handles
    labelled = [h for h in handles if h.get_label() == "t"]
    assert labelled, "the label= / labels= reached no returned handle"
    got, labels = ax.get_legend_handles_labels()
    assert any(h is labelled[0] for h in got) and "t" in labels
    children = ax.get_children()
    assert all(any(c is h for c in children) for h in handles), "a returned handle is missing from get_children()"
    for c in [*ax.lines, *ax.collections, *ax.patches]:  # a private wrapper there lacks the artist API
        c.get_label(), c.get_visible()
    ax.figure.core.render_rgba()


def test_3d_records_own_error_bars_and_line_colours():
    ax = plt.figure().add_subplot(projection='3d')
    e, colors = np.array([.1, .2]), np.array([0., 1.])
    points = ax.scatter([0, 1], [2, 3], [4, 5], c=[6, 7], err=sextant.ErrorBar3D(z_cap_lo=e))
    line, = ax.plot([0, 1], [2, 3], [4, 5], colors=colors, err=sextant.ErrorBar3D(z_cap_lo=e))
    e[:], colors[:] = 5, np.nan
    points.set_cmap('hot')
    line.set_data_3d([1, 2], [3, 4], [5, 6])
    ax._rebuild()
    for err in (ax.core.scatter3d_errorbar(0), ax.core.line3d_errorbar(0)):
        np.testing.assert_array_equal(err.z_cap_lo, [.1, .2])
    np.testing.assert_array_equal(ax.core.line3d_data(0).colors, [0, 1])


def test_legend_labels_mixed_patches_in_order():
    from sextant.patches import Circle, Wedge

    _, ax = plt.subplots()
    ax.add_patch(Circle((0, 0), 1))
    ax.fill([0, 1, 0])
    ax.add_patch(Wedge((0, 0), 1, 0, 90))
    ax.legend(['disc', 'triangle', 'slice'])
    svg = ax.figure.core.render_svg()[0]
    assert svg.index('>disc<') < svg.index('>triangle<') < svg.index('>slice<')


@pytest.mark.parametrize('draw', [
    lambda a: a.contourf([[0, 1], [2, 3]]), lambda a: a.hist2d([0, 1], [2, 3], bins=2)[3],
    lambda a: a.tripcolor([0, 1, 0], [0, 0, 1], [1, 2, 3]), lambda a: a.scatter([0, 1], [2, 3], c=[4, 5])])
def test_unknown_colormap_leaves_the_axes_drawn(draw):
    _, ax = plt.subplots()
    mapped = draw(ax)
    line, = ax.plot([0, 1])
    with pytest.raises(ValueError, match='missing_map'):
        mapped.set_cmap('missing_map')
    ax._rebuild()
    np.testing.assert_array_equal(line.get_ydata(), [0, 1])


def test_polar_fill_takes_a_legend_label():
    ax = plt.figure().add_subplot(projection='polar')
    ax.fill([0, 1, 2], [1, 2, 1])
    ax.legend(['sector'])
    assert '>sector<' in ax.figure.core.render_svg()[0]


def test_legend_labels_name_the_legend_not_the_handles():
    # As matplotlib 3.11: legend(labels) names the legend's entries, the artists keep their labels.
    ax = plt.gca()
    line = ax.plot([0, 1])[0]
    ax.legend(["L"])
    assert line.get_label() == "" and ax.get_legend_handles_labels() == ([], [])
    assert not ax._log[0][2].get('name') and '>L<' in ax.figure.core.render_svg()[0]


def test_quiver():
    ax = plt.gca()
    x, y = np.array([0.0, 1.0]), np.array([0.0, 1.0])
    u, v = np.array([1.0, 1.0]), np.array([1.0, 0.0])
    q = ax.quiver(x, y, u, v, label="flow")
    kw = q._entry[2]
    assert q._entry[0] == "quiver" and len(q._entry[1]) == 4
    assert color_of(q._entry) == (0, 0, 0, 1)  # matplotlib's black ...
    assert color_of(ax.plot([0, 1])[0]._entry) == hexrgba(_mpl.TAB10[0])  # ... taking no cycle colour
    # The amp: sextant's rule (matplotlib's mean arrow), computed here and passed.
    mean = (math.sqrt(2) + 1) / 2
    assert kw["amp"] == pytest.approx(1.0 / (1.8 * 10 * mean))
    # Shape: matplotlib's default shaft, 0.06 / clip(sqrt(N), 8, 25) of the frame
    # (0.0075 of 496 px for a lone 6.4 in axes), a head 3 wide and 5 long.
    assert kw["width"] == pytest.approx(0.0075 * 496)
    assert kw["head_width"] == pytest.approx(3 * kw["width"]) and kw["head_length"] == pytest.approx(5 * kw["width"])
    assert kw["pivot"] == "tail" and kw["name"] == "flow"
    assert ax._artists[("quiver", 0)] is q  # pick events find it
    np.testing.assert_array_equal(q.U, u)
    assert q.N == 2 and q.get_array() is None

    # set_UVC keeps the anchors and the amp; a rebuild replays the new vectors.
    q.set_UVC([2, 2], [0, 0])
    q.set_color("r")
    d = ax.core.quiver_data(0)
    np.testing.assert_array_equal(d.u, [2, 2])
    assert q._entry[2]["amp"] == kw["amp"] and color_of(q._entry) == (1, 0, 0, 1)
    q.set_offsets([[5, 5], [6, 6]])
    np.testing.assert_array_equal(ax.core.quiver_data(0).x, [5, 6])

    # scale in its units; width in its units.
    assert ax.quiver(x, y, u, v, scale=4, scale_units="xy")._entry[2]["amp"] == 0.25
    assert ax.quiver(x, y, u, v, scale=4)._entry[2]["amp"] == 0.25  # the anchors span 1 in x
    assert ax.quiver(x * 3, y, u, v, scale=4, scale_units="height")._entry[2]["amp"] == 0.25
    assert ax.quiver(x, y, u, v, width=0.01)._entry[2]["width"] == pytest.approx(4.96)
    assert ax.quiver(x, y, u, v, units="dots", width=2, headwidth=4)._entry[2]["head_width"] == pytest.approx(8)
    assert ax.quiver(x, y, u, v, pivot="mid")._entry[2]["pivot"] == "mid"
    for bad in (lambda: ax.quiver(x, y, u, v, scale=4, scale_units="inches"),
                lambda: ax.quiver(x, y, u, v, units="xy", width=0.1),
                lambda: ax.quiver(x, y, u, v, angles=[0, 90]),
                lambda: ax.quiver(x, y, u, v, linewidth=1)):
        with pytest.raises(ValueError):
            bad()
    with pytest.raises(TypeError):
        ax.quiver(u)
    ax.legend()
    svg, _ = ax.figure.core.render_svg()
    assert "flow" in svg


def test_quiver_grids_and_colors():
    fig, ax = plt.subplots()
    U = np.ones((3, 4))
    q = ax.quiver(U, U)  # anchors on U's index grid
    np.testing.assert_array_equal(q.X, np.tile(np.arange(4.0), 3))
    np.testing.assert_array_equal(q.Y, np.repeat(np.arange(3.0), 4))
    m = ax.quiver(np.arange(4.0) * 2, np.arange(3.0), U, U * 2, np.arange(12.0), cmap="plasma")  # a meshgrid
    np.testing.assert_array_equal(m.X, np.tile(np.arange(4.0) * 2, 3))
    kw = m._entry[2]
    assert len(m._entry[1]) == 5 and (kw["vmin"], kw["vmax"]) == (0, 11) and kw["cmap"] == "plasma"
    assert "color" not in kw
    np.testing.assert_array_equal(m.get_array(), np.arange(12.0))
    assert ax.quiver(U, U, np.arange(12.0), clim=(2, 4))._entry[2]["vmin"] == 2
    cb = fig.colorbar(m, label="speed")
    assert m._entry[2]["colorbar"] is True and m._entry[2]["name"] == "speed" and cb.mappable is m
    m.set_UVC(U, U, np.zeros(12))  # C replaced; a replay keeps it
    m.set_clim(0, 1)
    np.testing.assert_array_equal(ax.core.quiver_data(1).c, np.zeros(12))
    assert ax.core.quiver_data(1).c is not None and m._entry[2]["vmax"] == 1
    svg, _ = fig.core.render_svg()
    assert "speed" in svg


def test_quiver_frame_units_follow_the_grid():
    # matplotlib's axes in a 2x2 grid of a 6.4 x 4.8 in figure: 225.45 x 168 px; one
    # spanning a row: 496 px wide.
    fig, axs = plt.subplots(2, 2)
    kw = axs[0, 0].quiver([0, 1], [0, 1], [1, 1], [1, 0], width=0.01)._entry[2]
    assert kw["width"] == pytest.approx(2.2545, abs=1e-3)
    kw = axs[1, 1].quiver([0, 1], [0, 1], [1, 1], [1, 0], units="height", width=0.01)._entry[2]
    assert kw["width"] == pytest.approx(1.68, abs=1e-3)
    wide = plt.figure().add_subplot(2, 2, (1, 2))
    assert wide.quiver([0], [0], [1], [0], width=0.01)._entry[2]["width"] == pytest.approx(4.96)


# --- showing ------------------------------------------------------------------------------

@window
def test_show_blocks_until_closed_in_a_script():
    code = textwrap.dedent("""
        import threading, sextant.pyplot as plt
        plt.plot([0, 1])
        fig2 = plt.figure()
        plt.plot([1, 0])
        threading.Timer(0.4, lambda: [f.core.close() for f in list(plt._figs.values())]).start()
        plt.show()
        print("returned", plt.get_fignums())
    """)
    p = run_python(["-c", code])
    assert p.returncode == 0, p.stderr
    assert p.stdout.strip() == "returned []"


@window
def test_pause_shows_and_returns():
    plt.plot([0, 1])
    import time
    t0 = time.monotonic()
    plt.pause(0.2)
    assert time.monotonic() - t0 >= 0.19
    assert plt.gcf().core.is_open()


@window
def test_ion_does_not_block():
    plt.ion()
    plt.plot([0, 1])
    plt.show()
    fig = plt.gcf()
    assert fig.core.is_open()
    plt.plot([1, 0])  # reaches the open window at once (refresh)
    assert fig.gca().core.line_count() == 2


# --- Jupyter ------------------------------------------------------------------------------

def test_inline_display_in_a_kernel(monkeypatch):
    displayed, hooks = [], {}

    class ZMQInteractiveShell:
        events = types.SimpleNamespace(register=lambda name, fn: hooks.setdefault(name, fn))

    ipython = types.ModuleType("IPython")
    ipython.get_ipython = lambda: ZMQInteractiveShell()
    display_mod = types.ModuleType("IPython.display")
    display_mod.display = displayed.append
    monkeypatch.setitem(sys.modules, "IPython", ipython)
    monkeypatch.setitem(sys.modules, "IPython.display", display_mod)
    monkeypatch.setattr(plt, "_inline_registered", False)

    plt._install_inline()
    assert "post_execute" in hooks
    plt.plot([0, 1])
    plt.figure()  # empty: not displayed
    hooks["post_execute"]()
    assert len(displayed) == 1 and isinstance(displayed[0], sextant.Figure)
    assert plt.get_fignums() == []
    plt.plot([1, 2])
    plt.show()  # in a kernel: display now
    assert len(displayed) == 2


# --- sextant 1.1: backgrounds, hidden ticks, marker outlines ----------------------


def rgba_of(fig):
    return fig.core.render_rgba()


def test_figure_and_axes_facecolor():
    fig = plt.figure(figsize=(2, 1.5), facecolor="#0000ff")
    ax = fig.add_subplot(111, facecolor="#00ff00")
    ax.plot([0, 1], [0, 1])
    img = rgba_of(fig)
    assert tuple(img[1, 1]) == (0, 0, 255, 255)
    assert ((img[..., 1] == 255) & (img[..., 0] == 0) & (img[..., 2] == 0)).sum() > 1000  # the plot area
    fig.set_facecolor("#ff0000")
    assert tuple(rgba_of(fig)[1, 1]) == (255, 0, 0, 255)
    assert fig.get_facecolor() == (1.0, 0.0, 0.0, 1.0)
    ax.set_facecolor("#ffff00")
    assert (rgba_of(fig)[..., 2] == 0).sum() > 1000


def test_savefig_facecolor_and_transparent_are_for_that_file_only(tmp_path):
    fig, ax = plt.subplots(figsize=(2, 1.5))
    ax.plot([0, 1], [0, 1])
    before = tuple(rgba_of(fig)[1, 1])
    fig.savefig(tmp_path / "t.svg", transparent=True)
    assert "<rect width=" not in (tmp_path / "t.svg").read_text()
    fig.savefig(tmp_path / "f.svg", facecolor="#0000ff")
    assert 'fill="#0000ff"' in (tmp_path / "f.svg").read_text()
    assert tuple(rgba_of(fig)[1, 1]) == before   # restored


def text_count(fig):
    return fig.core.render_svg()[0].count("<text")


def test_set_xticks_empty_hides_the_ticks_as_in_matplotlib():
    fig, ax = plt.subplots(figsize=(3, 2))
    ax.plot([0, 1, 2], [0, 3, 1])
    full = text_count(fig)
    ax.set_xticks([])
    hidden = text_count(fig)
    assert 0 < hidden < full
    ax.set_xticks([0, 1, 2])             # explicit ticks show again
    assert text_count(fig) > hidden
    ax.set_xticks([])
    ax.set_yticks([])
    assert text_count(fig) == 0
    ax.cla()                             # clearing the axes brings the ticks back
    ax.plot([0, 1, 2], [0, 3, 1])
    assert text_count(fig) == full


def ink(fig, rgb, tol=60):
    d = np.abs(rgba_of(fig)[..., :3].astype(int) - np.array(rgb)).max(axis=2)
    return int((d <= tol).sum())


def test_scatter_edgecolors_linewidths_and_facecolors():
    def fig_with(**kw):
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.scatter([5], [5], s=900, color="#0000ff", **kw)   # 30 pt across
        return fig

    filled = ink(fig_with(), (0, 0, 255))
    ring = ink(fig_with(facecolors="none", edgecolors="#ff0000", linewidths=3), (255, 0, 0))
    assert filled > 1000 and 150 < ring < filled
    assert ink(fig_with(facecolors="none", edgecolors="#ff0000", linewidths=3), (0, 0, 255)) == 0
    # no outline unless asked for: edgecolors='none' and the default draw the same picture
    assert ink(fig_with(edgecolors="none"), (0, 0, 255)) == filled
    # edgecolors='face' with a width outlines in the marker's own color
    assert ink(fig_with(facecolors="none", edgecolors="face", linewidths=3), (0, 0, 255)) > 150


# --- text and annotate (sextant 1.1) ------------------------------------------------


def test_text_matplotlib_signature_and_transforms():
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.plot([0, 10], [0, 10])
    t = ax.text(2, 3, "a", fontsize=12, color="r", ha="center", va="center_baseline", rotation="vertical")
    assert isinstance(t, _mpl.Text)
    d = ax.core.text_data(0)
    assert (d.text, d.x, d.y, d.xcoords) == ("a", 2.0, 3.0, "data")
    ax.text(0.05, 0.95, "corner", transform=ax.transAxes, va="top",
            bbox=dict(boxstyle="round,pad=0.5", fc="white", ec="k", alpha=0.8))
    assert ax.core.text_data(1).xcoords == "fraction"
    plt.text(1, 1, "via pyplot")
    assert ax.core.text_count() == 3
    with pytest.raises(ValueError, match=r"transData or ax.transAxes"):
        ax.text(0, 0, "x", transform=object())
    with pytest.raises(TypeError, match="bbox"):
        ax.text(0, 0, "x", bbox=dict(shadow=True))


def test_text_artist_setters_survive_a_replay():
    fig, ax = plt.subplots(figsize=(4, 3))
    t = ax.text(1, 2, "old")
    t.set_text("new")
    t.set_position((3, 4))
    assert t.get_text() == "new" and t.get_position() == (3.0, 4.0)
    t.set_color("blue")  # an option change replays the record
    d = ax.core.text_data(0)
    assert (d.text, d.x, d.y) == ("new", 3.0, 4.0)


def test_annotate_text_coordinates_and_arrowprops():
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.plot([0, 10], [0, 10])
    a = ax.annotate("peak", xy=(5, 6), xytext=(0.6, 0.8), textcoords="axes fraction",
                    arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0.2", color="red", lw=1.5))
    d = ax.core.text_data(0)
    assert d.arrow and (d.px, d.py) == (5.0, 6.0) and (d.x, d.y, d.xcoords) == (0.6, 0.8, "fraction")
    assert a.get_text() == "peak"

    # 'offset points': the text sits at the point, moved by the offset.
    ax.annotate("off", xy=(2, 2), xytext=(10, 5), textcoords="offset points", arrowprops={})
    d = ax.core.text_data(1)
    assert d.arrow and (d.x, d.y) == (2.0, 2.0)

    # No arrowprops: just the text.
    ax.annotate("plain", (1, 1))
    assert not ax.core.text_data(2).arrow

    svg = fig.core.render_svg()[0]
    assert ">peak</text>" in svg and ">off</text>" in svg

    with pytest.raises(ValueError, match="arrowstyle"):
        ax.annotate("x", (1, 1), xytext=(2, 2), arrowprops=dict(arrowstyle="curve"))
    with pytest.raises(ValueError, match="arc3"):
        ax.annotate("x", (1, 1), xytext=(2, 2), arrowprops=dict(connectionstyle="angle3"))
    with pytest.raises(ValueError, match="xycoords"):
        ax.annotate("x", (0.5, 0.5), xytext=(2, 2), xycoords="axes fraction", arrowprops={})
    with pytest.raises(ValueError, match="textcoords"):
        ax.annotate("x", (1, 1), xytext=(2, 2), textcoords="figure pixels")


def test_3d_text_and_text2D():
    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")
    ax.scatter([0, 1], [0, 1], [0, 1])
    t = ax.text(0.5, 0.5, 0.5, "p", color="k")
    c = ax.text2D(0.05, 0.95, "caption", transform=ax.transAxes)
    assert ax.core.text_count() == 2
    assert ax.core.text_data(1).in_frame
    t.set_position((1, 1, 1))
    assert (ax.core.text_data(0).x, ax.core.text_data(0).z) == (1.0, 1.0)
    c.set_text("moved")
    assert ax.core.text_data(1).text == "moved" and ax.core.text_data(1).in_frame
    with pytest.raises(ValueError, match="zdir"):
        ax.text(0, 0, 0, "x", zdir="x")


# --- math in text (sextant 1.1) ---------------------------------------------------


def test_matplotlib_math_labels_draw_as_math():
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.plot([0, 1], [0, 1], label=r"$\sin(\omega t)$")
    ax.set_xlabel(r"$\theta$ [rad]")
    ax.set_ylabel(r"$\sigma^2$ (m$^2$)")
    ax.legend()
    svg = fig.core.render_svg()[0]
    # Math letters are italic, so a letter and the upright text after it are two runs.
    assert '<tspan font-style="italic">\u03b8</tspan><tspan> [rad]</tspan>' in svg
    assert '<tspan font-style="italic">\u03c3</tspan>' in svg and "<tspan>sin(</tspan>" in svg
    assert "font-size=" in svg


def test_parse_math_and_usetex():
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.text(0.1, 0.1, r"$x^2$", parse_math=False)
    assert ax.core.text_count() == 1
    ax.annotate(r"$y^2$", (0.5, 0.5), xytext=(0.2, 0.8), parse_math=True)
    svg = fig.core.render_svg()[0]
    assert ">$x^2$</text>" in svg and '<tspan font-style="italic">y</tspan>' in svg
    with pytest.raises(ValueError, match="usetex"):
        ax.text(0, 0, "x", usetex=True)
    with pytest.raises(ValueError, match="figure\\(mathtext=False\\)"):
        ax.set_title(r"$x$", parse_math=False)
    ax.set_title(r"$x$", parse_math=True)
    off = plt.figure(mathtext=False)
    off.add_subplot().set_title(r"$x^2$")
    assert ">$x^2$</text>" in off.core.render_svg()[0]


# --- Artist.remove() (sextant 1.3) --------------------------------------------------------

def test_artist_remove_drops_it_and_relocates_the_rest():
    fig, ax = plt.subplots()
    a = ax.plot([0, 1, 2], [0, 1, 0], label="a")[0]
    b = ax.plot([0, 1, 2], [5, 6, 5], label="b")[0]
    c = ax.plot([0, 1, 2], [9, 8, 9], label="c")[0]
    a.remove()
    assert ax.core.line_count() == 2
    assert list(b.get_ydata()) == [5, 6, 5] and list(c.get_ydata()) == [9, 8, 9]
    b.set_ydata([7, 7, 7])  # lands on b's own object after the indices moved
    assert list(ax.core.line_data(0).y) == [7, 7, 7] and list(ax.core.line_data(1).y) == [9, 8, 9]
    # Picks still find the artists: by the (new) id, through find_object.
    assert twin_event(fig, ax, pick_object=ax.core.last_object()).artist is c
    with pytest.raises(ValueError, match="not in its axes"):
        a.remove()
    with pytest.raises(ValueError, match="removed"):
        a.set_label("x")


def test_artist_remove_takes_markers_and_stack_layers_whole():
    fig, ax = plt.subplots()
    ln = ax.plot([0, 1, 2], [0, 1, 0], "-o")[0]
    other = ax.plot([0, 1, 2], [3, 3, 3])[0]
    assert ax.core.line_count() == 2 and ax.core.scatter_count() == 1
    ln.remove()
    assert ax.core.line_count() == 1 and ax.core.scatter_count() == 0
    assert list(other.get_ydata()) == [3, 3, 3]

    ax.fill_between([0, 1, 2], [0, 0, 0], [1, 1, 1])
    layers = ax.stackplot([0, 1, 2], [1, 1, 1], [2, 2, 2], [3, 3, 3])
    after = ax.fill_between([0, 1, 2], [5, 5, 5], [6, 6, 6])
    layers[2].set_visible(False)  # a layer's visibility is the whole stack's
    assert ax.core.stack_visible(0) is False and layers[0].get_visible() is False
    layers[1].remove()  # and remove() takes the whole stack out
    assert ax.core.stack_count() == 0 and ax.core.fill_count() == 2
    after.set_visible(False)  # the others still address their own objects
    assert ax.core.fill_visible(1) is False and ax.core.fill_visible(0) is True
    with pytest.raises(ValueError):
        layers[0].remove()


def test_artist_remove_on_a_twin_and_after_cla():
    fig, ax = plt.subplots()
    own = ax.plot([0, 1], [0, 1])[0]
    tw = ax.twinx()
    t1 = tw.plot([0, 1], [5, 6])[0]
    t2 = tw.plot([0, 1], [7, 8])[0]
    t1.remove()
    assert tw.core.line_count() == 1 and ax.core.line_count() == 1
    assert list(t2.get_ydata()) == [7, 8] and list(own.get_ydata()) == [0, 1]
    ax.cla()
    with pytest.raises(ValueError):
        own.remove()


# --- axline with a slope or two points, and the patches ----------------------------------

def test_axline_point_slope_and_two_points():
    fig, ax = plt.subplots()
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 4)
    a = ax.axline((1, 0), slope=1, color="r", lw=3, ls="--", alpha=0.5, label="s")
    b = ax.axline((0, 1), (2, 1))
    d = ax.core.axline_data(0)
    assert (d.mode, d.x, d.y, d.slope) == ("point_slope", 1.0, 0.0, 1.0)
    d = ax.core.axline_data(1)
    assert (d.mode, d.x2, d.y2) == ("two_points", 2.0, 1.0)
    kw = a._entry[2]
    assert kw["linestyle"] == "dashed" and kw["alpha"] == 0.5 and kw["name"] == "s"
    assert kw["linewidth"] == pytest.approx(3 * _mpl.PT) and "orientation" not in kw and "from_" not in kw
    assert color_of(b._entry) == hexrgba(_mpl.TAB10[0]) and b.get_zorder() == 2.0  # C0, a line's zorder
    assert a.get_slope() == 1.0 and a.get_xy1() == (1.0, 0.0) and a.get_xy2() is None
    assert b.get_slope() == 0.0 and b.get_xy2() == (2.0, 1.0)
    a.set_slope(2)
    a.set_xy1(0, 0)
    b.set_xy2(3, 2)
    assert (ax.core.axline_data(0).slope, ax.core.axline_data(0).x) == (2.0, 0.0)
    assert ax.core.axline_data(1).y2 == 2.0 and b.get_slope() == pytest.approx(1 / 3)
    with pytest.raises(ValueError, match="'xy2' is set"):
        b.set_slope(1)
    with pytest.raises(ValueError, match="'slope' is set"):
        a.set_xy2(1, 1)
    with pytest.raises(NotImplementedError):
        a.get_xdata()
    a.set_color("blue")  # replays with the move kept
    assert ax.core.axline_data(0).slope == 2.0 and color_of(a._entry) == (0, 0, 1, 1)
    a.remove()
    assert ax.core.axline_count() == 1 and b.get_xy1() == (0.0, 1.0)
    fig.core.render_rgba()


def test_axline_follows_matplotlibs_argument_rules():
    ax = plt.gca()
    with pytest.raises(TypeError, match="Must specify either"):
        ax.axline((0, 0))
    with pytest.raises(TypeError, match="Cannot specify both"):
        ax.axline((0, 0), (1, 1), slope=1)
    with pytest.raises(NotImplementedError):
        ax.axline((0, 0), slope=1, transform=ax.transAxes)
    with pytest.raises(ValueError):
        ax.axline((1, 1), (1, 1))  # the core refuses two equal points
    assert ax.core.axline_count() == 0 and not ax._log
    ax.axline((0, 0), slope=1, transform=ax.transData)
    assert plt.axline((0, 1), slope=2).get_slope() == 2.0  # the pyplot function
    hidden = ax.axline((0, 0), (1, 1), visible=False)
    assert hidden.get_visible() is False and ax.core.axline_visible(2) is False
    assert ax.axline((0, 0), (1, 1), zorder=7).get_zorder() == 7.0


def test_fill_groups_setters_replay_and_pick():
    fig, ax = plt.subplots()
    x = np.array([0., 1, 2])
    a, b = plt.fill(x, iter([1, 3, 1]), x, [1, 0, 1], 'r', label='triangles', zorder=2.5)
    x[:] = 8
    assert ax.patches == (a, b) and ax._patch_cycle == 1 and a.get_zorder() == 2.5
    assert color_of(a._entry) == hexrgba(_mpl.TAB10[0]) and color_of(b._entry) == (1, 0, 0, 1)
    a.set_facecolor('green')
    np.testing.assert_equal(ax.core.shape_poly_data(0).x, [0, 1, 2])
    ax.legend(['first', 'second'])
    assert 'second' in fig.core.render_svg()[0]
    a.remove()
    xy = np.array([[0, 0], [0, 3], [1, 1]])
    b.set_xy(xy)
    xy[:] = 5
    b.set_label('new')
    np.testing.assert_equal(ax.core.shape_poly_data(0).y, [0, 3, 1])
    assert b.get_xy().shape == (4, 2)
    pick = twin_event(fig, ax, pick_kind=sextant.PickKind.POLY, pick_object=ax.core.last_object(), pick_index=0)
    assert pick.artist is b
    with pytest.raises(ValueError):
        a.set_xy(xy)
    with pytest.raises((ValueError, TypeError)):
        b.set_facecolor('bad_color')
    b.set_visible(False)
    ax._rebuild()
    assert not ax.core.shape_poly_visible(0)


def test_fill_columns_and_data():
    _, ax = plt.subplots()
    a, b = ax.fill('x', 'y', '', data=dict(x=[0, 1, 2], y=[[0, 1], [1, 2], [0, 1]]))
    np.testing.assert_equal(ax.core.shape_poly_data(1).y, [1, 2, 1])
    assert [color_of(p._entry) for p in (a, b)] == [hexrgba(c) for c in _mpl.TAB10[:2]]


def test_fill_column_labels_and_format():
    _, ax = plt.subplots()
    labels = ['one', 'two']
    a, b = plt.fill([[0, 2], [1, 3], [0, 2]], 'r--', label=labels)
    labels.reverse()
    assert ax.get_legend_handles_labels() == ([a, b], ['one', 'two'])
    assert a.get_facecolor() == (1, 0, 0, 1) and not ax._patch_cycle
    b.set_color('blue')
    assert b._entry[2]['edgecolor'] == (0, 0, 1, 1)
    with pytest.raises(ValueError):
        ax.fill([[0, 2], [1, 3], [0, 2]], label=['one'])
    assert not ax._patch_cycle and len(ax.patches) == 2


@pytest.mark.parametrize('kind', ['fill', 'circle', 'wedge', 'polygon'])
def test_patch_linewidth_alone_leaves_edge_transparent(kind):
    from sextant.patches import Circle, Polygon, Wedge

    fig, ax = plt.subplots()
    ax.axis('off')
    if kind == 'fill':
        patch, = ax.fill([0, 1, 0])
    else:
        patch = ax.add_patch({'circle': Circle((0, 0), 1), 'wedge': Wedge((0, 0), 1, 0, 90),
                              'polygon': Polygon([[0, 0], [1, 1], [2, 0]])}[kind])
    before = fig.core.render_rgba()
    patch.set_linewidth(10)
    np.testing.assert_array_equal(fig.core.render_rgba(), before)
    patch.set_edgecolor('red')
    assert not np.array_equal(fig.core.render_rgba(), before)


@pytest.mark.parametrize('width', [0, 3])
def test_polygon_remembers_width_until_edge_is_set(width):
    fig, ax = plt.subplots()
    ax.axis('off')
    poly, = ax.fill([0, 1, 0], linewidth=width)
    before = fig.core.render_rgba()
    poly.set_edgecolor('red')
    after = fig.core.render_rgba()
    assert np.array_equal(before, after) == (width == 0)
    assert poly._entry[2]['linewidth'] == pytest.approx(width * _mpl.PT)
    poly.set_linewidth(0)
    poly.set_edgecolor('green')
    np.testing.assert_equal(fig.core.render_rgba(), before)


@pytest.mark.parametrize('disabled', [0, np.bool_(False)])
def test_polygons_refuse_false_fill(disabled):
    _, ax = plt.subplots()
    with pytest.raises(NotImplementedError):
        ax.fill([0, 1, 0], fill=disabled)
    with pytest.raises(NotImplementedError):
        ax.arrow(0, 0, 1, 1, fill=disabled)
    assert not ax.core.shape_poly_count() and not ax._patch_cycle


def test_arrow_shape_and_setters():
    _, ax = plt.subplots()
    a = plt.arrow(1, 2, 3, 0, width=.2, head_width=1, head_length=.5, overhang=.2, label='force')
    np.testing.assert_allclose(ax.core.shape_poly_data(0).x, [4.5, 4, 4.1, 1, 1, 4.1, 4])
    np.testing.assert_allclose(ax.core.shape_poly_data(0).y, [2, 1.5, 1.9, 1.9, 2.1, 2.1, 2.5])
    assert not ax._patch_cycle and ax.get_legend_handles_labels() == ([a], ['force'])
    a.set_data(dx=0, dy=2)
    with pytest.raises(ValueError):
        a.set_data(x=np.nan)
    a.set_data(y=0)
    a.set_zorder(7)
    a.set_alpha(.5)
    with pytest.raises(ValueError):
        a.set_alpha(2)
    assert a._entry[2]['alpha'] == .5
    np.testing.assert_allclose(a.get_xy()[0], [1, 2.5])
    assert a.get_zorder() == 7 and ax.core.shape_poly_data(0).y[0] == 2.5
    a.remove()
    with pytest.raises(ValueError):
        a.set_data(y=0)
    b = ax.arrow(0, 0, 1, 0, width=.1, shape='right', length_includes_head=True)
    np.testing.assert_allclose(b.get_xy()[0], [1, 0])
    assert np.min(b.get_xy()[:, 1]) == 0


@pytest.mark.parametrize('call', [
    lambda a: a.pcolor([[1, 0], [0, 1]]), lambda a: a.matshow([[1, 0], [0, 1]]),
    lambda a: a.spy([[1, 0], [0, 1]]), lambda a: a.spy([[1, 0], [0, 1]], marker='s'),
    lambda a: a.fill([0, 1, 2], [0, 1, 0]), lambda a: a.arrow(0, 0, 1, 1, width=.1),
])
def test_field_and_polygon_pixels(call):
    fig, ax = plt.subplots()
    call(ax)
    ax.axis('off')
    ink = fig.core.render_rgba(width=320, height=240)[..., :3].min(axis=-1) < 160
    assert ink.sum() > 100
    ax._rebuild()
    np.testing.assert_equal(fig.core.render_rgba(width=320, height=240)[..., :3].min(axis=-1) < 160, ink)


def test_patches_circle_wedge_polygon():
    from sextant.patches import Circle, Polygon, Wedge

    fig, ax = plt.subplots()
    ax.plot([0, 4], [0, 4], label="line")
    c = Circle((2, 2), 1, fc="green", ec="k", lw=2, alpha=0.5, label="disc", zorder=4)
    assert c.axes is None and c.get_zorder() == 4.0
    assert ax.add_patch(c) is c and c.axes is ax
    assert ax.core.shape_circle_data(0).r == 1.0
    kw = c._entry[2]
    assert kw["alpha"] == 0.5 and kw["name"] == "disc" and kw["zorder"] == 4.0
    assert color_of(c._entry) == hexrgba("#008000") and kw["linewidth"] == pytest.approx(2 * _mpl.PT)

    w = ax.add_patch(Wedge((1, 1), 1, 0, 90, width=0.25))
    assert ax.core.shape_wedge_data(0).inner == pytest.approx(0.75) and w.get_zorder() == 1.0
    assert color_of(w._entry) == hexrgba(_mpl.TAB10[0])  # patch.facecolor, C0
    p = ax.add_patch(Polygon([[0, 0], [1, 0], [0.5, 1]]))
    np.testing.assert_array_equal(ax.core.shape_poly_data(0).y, [0, 0, 1])
    assert "linewidth" not in p._entry[2]  # no outline unless one is asked for
    ax.legend()
    svg = fig.core.render_svg()[0]
    assert "disc" in svg
    fig.core.render_rgba()


def test_patch_setters_before_and_after_add():
    from sextant.patches import Circle

    fig, ax = plt.subplots()
    c = Circle((0, 0), 1)
    c.set_facecolor("red")
    c.set_zorder(3)
    c.set_visible(False)
    c.set_label("x")
    c.set_alpha(0.25)
    assert ax.core.shape_circle_count() == 0
    ax.add_patch(c)
    assert color_of(c._entry) == (1, 0, 0, 1) and c.get_zorder() == 3.0 and c.get_visible() is False
    assert ax.core.shape_circle_visible(0) is False and ax.core.shape_circle_data(0).r == 1.0
    c.set_visible(True)
    c.set_facecolor("blue")  # replay
    c.set_zorder(0.5)
    c.set_edgecolor("k")
    c.set_linewidth(2)
    c.set_linestyle("--")
    assert ax.core.shape_circle_visible(0) is True and color_of(c._entry) == (0, 0, 1, 1)
    assert c._entry[2]["linestyle"] == "dashed" and c.get_zorder() == 0.5
    with pytest.raises(ValueError, match="re-use an artist"):
        plt.figure().gca().add_patch(c)


def test_patch_remove_and_pick():
    from sextant.patches import Circle, Polygon, Wedge

    fig, ax = plt.subplots()
    c = ax.add_patch(Circle((0, 0), 1))
    w = ax.add_patch(Wedge((0, 0), 2, 0, 90))
    p = ax.add_patch(Polygon([[0, 0], [1, 0], [0, 1]]))
    picked = [twin_event(fig, ax, pick_kind=kind, pick_object=oid, pick_index=0)
              for kind, oid in ((sextant.PickKind.CIRCLE, ax.core.last_object() - 2),
                                (sextant.PickKind.WEDGE, ax.core.last_object() - 1),
                                (sextant.PickKind.POLY, ax.core.last_object()))]
    assert [m.artist for m in picked] == [c, w, p]
    c.remove()
    assert ax.core.shape_circle_count() == 0 and ax.core.shape_wedge_count() == 1
    with pytest.raises(ValueError):
        c.remove()
    w.set_facecolor("red")  # the others still work after the replay
    assert color_of(w._entry) == (1, 0, 0, 1) and ax.core.shape_wedge_count() == 1
    ax.cla()
    assert ax.core.shape_poly_count() == 0


def test_patch_limits_and_errors():
    from sextant.patches import Circle, Polygon, Wedge

    fig, ax = plt.subplots()
    with pytest.raises(NotImplementedError, match="fill=False"):
        Circle((0, 0), 1, fill=False)
    with pytest.raises(NotImplementedError, match="data coordinates"):
        Circle((0, 0), 1, transform=ax.transAxes)
    Circle((0, 0), 1, transform=ax.transData)
    with pytest.raises(ValueError, match="hatching"):
        Circle((0, 0), 1, hatch="//")
    with pytest.raises(NotImplementedError, match="closed"):
        Polygon([[0, 0], [1, 0], [0, 1]], closed=False)
    with pytest.raises(ValueError, match="shape"):
        Polygon([0, 1, 2])
    with pytest.raises(TypeError):
        ax.add_patch(object())
    for bad in (Circle((0, 0), 0), Wedge((0, 0), 1, 0, 90, width=2), Polygon([[0, 0], [1, 1]])):
        with pytest.raises(ValueError):
            ax.add_patch(bad)
        assert bad.axes is None
    assert not ax._log and not ax._artists
    ax.add_patch(Circle((10, 20), 5))
    lo, hi = ax.core.xlim()
    assert lo <= 5 and hi >= 15  # autoscale takes the shape


# --- review fixes: dropped keywords, replay, weights, alpha, arrows --------------------

def test_contour_origin_extent_and_rejected_keywords():
    ax = plt.gca()
    Z = np.arange(12.0).reshape(3, 4)
    ax.contour(Z, origin="lower", extent=(0, 8, 0, 6))
    d = ax.core.contour_data(0)
    np.testing.assert_allclose(d.x, [1, 3, 5, 7])  # pixel centres of the extent
    np.testing.assert_allclose(d.y, [1, 3, 5])
    ax.contour(Z, origin="upper")
    d = ax.core.contour_data(1)
    np.testing.assert_allclose(d.y, [0, 1, 2])
    np.testing.assert_array_equal(d.z, Z[::-1].T)  # row 0 is at the top, so y ascends over the flipped rows
    ax.contourf(*np.meshgrid(range(4), range(3)), Z)
    np.testing.assert_array_equal(ax.core.contour_data(2).z, Z.T)
    for bad in (lambda: ax.contour(Z, linestyles="dashed"), lambda: ax.contourf(Z, extend="both"),
                lambda: ax.contour(Z, colors=["r", "g"]), lambda: ax.contour(*np.meshgrid(range(4), range(3)), Z, origin="lower")):
        with pytest.raises(ValueError):
            bad()
    X, Y = np.meshgrid(range(4), range(3))
    with pytest.raises(ValueError, match="rectilinear"):
        ax.contour(X + 0.3 * Y, Y, Z)
    with pytest.raises(ValueError, match="rectilinear"):
        ax.pcolormesh(X + 0.3 * Y, Y, Z)


def test_weighted_hist2d_hints_follow_bins():
    ax = plt.gca()
    ax.hist2d([0.5], [1.5], bins=(3, 2), range=[[0, 3], [0, 2]], weights=[1], hint_labels=list("abcdef"))
    assert ax.core.heatmap_options(0)["hint_labels"] == list("adbecf")


def test_weighted_hist2d_replay_is_independent_of_returned_counts():
    fig, ax = plt.subplots()
    counts, _, _, im = ax.hist2d([0.5], [1.5], bins=(3, 2), range=[[0, 3], [0, 2]], weights=[7])
    counts[:] = -1
    fig.colorbar(im)
    np.testing.assert_array_equal(im.get_array(), [[0, 0, 0], [7, 0, 0]])


def test_hist2d_weights_and_set_data_guard():
    ax = plt.gca()
    x = np.array([0.1, 0.2, 0.8, 0.9])
    y = np.array([0.1, 0.2, 0.8, 0.9])
    w = np.array([1.0, 2.0, 3.0, 4.0])
    counts, xe, ye, im = ax.hist2d(x, y, bins=(2, 3), range=[[0, 1], [0, 1]], weights=w)
    np.testing.assert_allclose(counts, [[3, 0, 0], [0, 0, 7]])
    np.testing.assert_allclose(ax.core.heatmap_data(0).data, counts)
    np.testing.assert_allclose(im.get_array(), counts.T)
    counts, _, _, im2 = ax.hist2d(x, y, bins=(2, 3))
    np.testing.assert_allclose(ax.core.heatmap_data(1).data, counts)
    np.testing.assert_allclose(im2.get_array(), counts.T)
    with pytest.raises(NotImplementedError):
        im2.set_data(np.zeros((2, 2)))
    assert im2._entry[0] == "hist2d" and len(im2._entry[1]) == 2  # replay log untouched
    with pytest.raises(ValueError):
        ax.hist2d(x, y, weights=w[:2])


def test_imshow_rgb_alpha_and_uint8_set_data():
    ax = plt.gca()
    ax.imshow(np.full((2, 2, 3), 255, dtype=np.uint8), alpha=0.5)
    d = ax.core.heatmap_data(0)
    assert d.data.shape == (2, 2, 4) and d.data[..., 3].max() == pytest.approx(0.5)
    sc = ax.imshow(np.full((2, 2), 200, dtype=np.uint8))
    sc.set_data(np.full((2, 2), 200, dtype=np.uint8))
    assert ax.core.heatmap_data(1).data.max() == 200.0  # not rescaled as colours
    with pytest.warns(UserWarning, match="alpha"):
        ax.imshow(np.eye(2), alpha=0.5)


def test_log_norm_string_is_case_insensitive_and_uneven_pcolormesh_kwargs():
    ax = plt.gca()
    ax.imshow(np.array([[1.0, 10.0], [100.0, 1000.0]]), norm="LOG")
    with pytest.warns(UserWarning, match="alpha"):
        ax.pcolormesh([0, 1, 3], [0, 2, 3], np.ones((2, 2)), alpha=0.5)
    assert ax.core.heatmap_count() == 2


def test_quiver3d_arrow_length_ratio():
    ax = plt.figure().add_subplot(projection="3d")
    pts = np.zeros(3), np.zeros(3), np.zeros(3), np.ones(3), np.zeros(3), np.zeros(3)
    short = ax.quiver(*pts, arrow_length_ratio=0.1)._entry[2]["head_length"]
    long = ax.quiver(*pts, arrow_length_ratio=0.5)._entry[2]["head_length"]
    assert long == pytest.approx(5 * short) or long > short
    assert "head_length" not in ax.quiver(*pts)._entry[2]


# --- subplots figure keywords, spines, axis colours ---------------------------------

def _frame(fig):
    """The frame's strokes in the SVG: {stroke colour: its path data}."""
    svg = fig.core.render_svg()[0]
    return {m.group(2): m.group(1).strip() for m in
            re.finditer(r'<path d="([^"]*)" fill="none" stroke="(rgb\([^)]*\))"', svg)}


def _edges(fig):
    """How many frame edges each stroke colour draws (paths of one colour may be split)."""
    out = {}
    for m in re.finditer(r'<path d="([^"]*)" fill="none" stroke="(rgb\([^)]*\))"', fig.core.render_svg()[0]):
        out[m.group(2)] = out.get(m.group(2), 0) + len(_segments(m.group(1)))
    return out


def _segments(d):
    return sorted(s for s in re.split(r"(?=M)", d) if s)


RED, GREEN, BLUE, GREY = "rgb(255,0,0)", "rgb(0,255,0)", "rgb(0,0,255)", "rgb(76,76,76)"


def test_subplots_takes_figure_keywords():
    fig, ax = plt.subplots(facecolor="#102030", sharex=True)
    assert fig.get_facecolor() == pytest.approx((16 / 255, 32 / 255, 48 / 255, 1.0))
    assert '<rect width="640" height="480" fill="#102030"' in fig.core.render_svg()[0]
    # As in matplotlib, a figure that exists keeps its own.
    fig2, _ = plt.subplots(num=fig.number, facecolor="#ff0000")
    assert fig2 is fig and '"#102030"' in fig.core.render_svg()[0]
    with pytest.raises(TypeError):
        plt.subplots(num="other", bogus=1)


def test_spines_visibility_and_width():
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    assert list(ax.spines) == ["left", "right", "bottom", "top"] and ax.spines.keys() == list(ax.spines)
    assert len(_segments(_frame(fig)[GREY])) == 4
    ax.spines["top"].set_visible(False)
    ax.spines.right.set_visible(False)
    assert not ax.spines["top"].get_visible() and ax.spines["left"].get_visible()
    assert len(_segments(_frame(fig)[GREY])) == 2
    ax.spines[["top", "right"]].set_visible(True)
    ax.spines[:].set_linewidth(3)
    assert ax.spines["left"].get_linewidth() == pytest.approx(3)
    assert 'stroke-width="4.16667"' in fig.core.render_svg()[0]
    with pytest.raises(KeyError):
        ax.spines["middle"]


def test_spine_colour_is_per_edge():
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    ax.spines["top"].set_color("#ff0000")
    frame = _frame(fig)
    assert len(_segments(frame[RED])) == 1 and "H" in frame[RED] and len(_segments(frame[GREY])) == 3
    assert ax.spines["top"].get_edgecolor() == (1.0, 0.0, 0.0, 1.0)
    assert ax.spines["left"].get_edgecolor() == pytest.approx((0.3, 0.3, 0.3, 1.0))
    ax.spines["bottom"].set_edgecolor("#0000ff")
    ax.spines["top"].set_visible(False)  # one edge's call keeps the others' fields
    frame = _frame(fig)
    assert RED not in frame and len(_segments(frame[BLUE])) == 1 and len(_segments(frame[GREY])) == 2
    assert ax.spines["top"].get_edgecolor() == (1.0, 0.0, 0.0, 1.0)
    ax.spines[:].set_color("#00ff00")
    ax.spines["top"].set_visible(True)
    assert _edges(fig) == {GREEN: 4}
    ax.cla()
    ax.plot([0, 1], [0, 1])
    assert list(_frame(fig)) == [GREY]


def test_spine_colour_follows_the_twin_axes():
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    tw = ax.twinx()
    tw.plot([0, 1], [3, 2])
    ax.spines["left"].set_color("#00ff00")
    tw.spines["right"].set_color("#0000ff")
    frame = _frame(fig)
    # the left edge's x depends on the tick label font (34 px here, 36 on CI's Linux), so only its shape is pinned
    assert re.fullmatch(r"M\d+ 15\.5V450", _segments(frame[GREEN])[0]) and len(_segments(frame[GREEN])) == 1
    assert len(_segments(frame[BLUE])) == 1
    assert len(_segments(frame[GREY])) == 2  # top and bottom keep the cell's colour
    # As in matplotlib the host has a right spine of its own, under the twin's.
    assert tw.spines["right"].get_edgecolor() == (0.0, 0.0, 1.0, 1.0)
    assert ax.spines["right"].get_edgecolor() == pytest.approx((0.3, 0.3, 0.3, 1.0))
    ax.spines["right"].set_color("#ff0000")
    assert BLUE in _frame(fig) and RED not in _frame(fig)  # the twin's colour goes first
    # A twin's other edges are the host's.
    tw.spines["top"].set_color("#ff0000")
    assert ax.spines["top"].get_edgecolor() == (1.0, 0.0, 0.0, 1.0)
    frame = _frame(fig)
    assert len(_segments(frame[RED])) == 1 and GREEN in frame and BLUE in frame
    # The right edge is drawn only while both spines are on (matplotlib keeps the twin's).
    ax.spines["right"].set_visible(False)
    assert tw.spines["right"].get_visible() and BLUE not in _frame(fig)
    ax.spines["right"].set_visible(True)
    tw.spines["right"].set_visible(False)
    assert ax.spines["right"].get_visible() and BLUE not in _frame(fig) and sum(_edges(fig).values()) == 3
    tw.spines["right"].set_visible(True)
    # twiny: bottom is the host's x axis, top the twin's.
    fig, ax = plt.subplots()
    (line,) = ax.plot([0, 1], [0, 1])
    ty = ax.twiny()
    ty.plot([0, 1], [3, 2])
    ax.spines["bottom"].set_color("#00ff00")
    ty.spines["top"].set_color("#0000ff")
    frame = _frame(fig)
    assert len(_segments(frame[GREEN])) == 1 and len(_segments(frame[BLUE])) == 1
    assert "H" in frame[GREEN] and "H" in frame[BLUE] and len(_segments(frame[GREY])) == 2
    # A twin's other edges are the host's, whichever object they are asked on.
    ty.spines["left"].set_visible(False)
    assert not ax.spines["left"].get_visible()
    ty.spines["top"].set_visible(False)
    assert ax.spines["top"].get_visible() and BLUE not in _frame(fig)
    ty.spines["top"].set_visible(True)
    # A rebuild (here: a removed artist) keeps them.
    line.remove()
    assert GREEN in _frame(fig) and BLUE in _frame(fig)


def test_axis_label_and_tick_params():
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    ax.set_xlabel("XL")
    ax.xaxis.label.set_color("#ff0000")
    ax.yaxis.label.set_fontsize(20)
    assert ax.xaxis.label.get_color() == (1.0, 0.0, 0.0, 1.0)
    assert ax.yaxis.label.get_fontsize() == pytest.approx(20)
    assert ax.xaxis.label.get_text() == "XL"
    assert re.search(r'fill="rgb\(255,0,0\)"[^>]*>XL<', fig.core.render_svg()[0])
    ax.set_ylabel("YL", color="#00ff00", fontsize=12)
    ax.set_title("TT", color="#0000ff")
    svg = fig.core.render_svg()[0]
    assert re.search(r'fill="rgb\(0,255,0\)"[^>]*>YL<', svg) and re.search(r'fill="rgb\(0,0,255\)"[^>]*>TT<', svg)
    assert ax.yaxis.label.get_color() == (0.0, 1.0, 0.0, 1.0)
    ax.xaxis.set_tick_params(labelcolor="#ff00ff", length=9)
    assert ax._style["xlabel_color"] == (1.0, 0.0, 1.0, 1.0) and "ylabel_color" not in ax._style
    assert ax._style["xtick_length"] == pytest.approx(9 * _mpl.PT)
    # A twin's own label is its own; the shared axis' is the host's.
    tw = ax.twinx()
    tw.plot([0, 1], [3, 2])
    tw.yaxis.label.set_color("#0000ff")
    tw.xaxis.label.set_color("#ffff00")
    assert "ytitle_color" in tw._style and tw._style["ytitle_color"] == (0.0, 0.0, 1.0, 1.0)
    assert ax._style["xtitle_color"] == (1.0, 1.0, 0.0, 1.0) and "xtitle_color" not in tw._style
    assert ax._style["ytitle_color"] == (0.0, 1.0, 0.0, 1.0)


@pytest.mark.parametrize("draw", [
    lambda ax: ax.hist2d(np.arange(10.0), np.arange(10.0) % 3, bins=3),
    lambda ax: ax.imshow(np.arange(6.0).reshape(2, 3)),
    lambda ax: ax.contourf(np.arange(3.0), np.arange(2.0), np.arange(6.0).reshape(2, 3), levels=3),
    lambda ax: ax.hist([1, 2, 2, 3]),
], ids=["hist2d", "imshow", "contourf", "hist"])
def test_derived_calls_replay_without_deprecated_methods(draw):
    # The record names sextant's derived layer like methods; a replay calls the
    # module functions (sextant.hist2d(ax, ...)) and contourf is contour(filled=True).
    import warnings
    fig, ax = plt.subplots()
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        draw(ax)
        before = fig.core.render_svg()[0]
        ax._rebuild()
    assert "contourf" not in [e[0] for e in ax._log]
    assert fig.core.render_svg()[0] == before


@pytest.mark.parametrize('call', [
    lambda ax: ax.hlines([1, 2, 3], 0, [1, 2, 3]),
    lambda ax: ax.hlines([1, 2, 3], 0, [1, 2, 3], linestyles='dashed'),
    lambda ax: ax.vlines([1, 2, 3], 0, [1, 2, 3], colors=['r', 'g', 'r']),
    lambda ax: ax.stem([1, 2, 3], [3, 1, 2]),
    lambda ax: ax.eventplot([[1, 2, 3], [1.5, 2.5]]),
    lambda ax: ax.triplot([0, 1, 0, 1], [0, 0, 1, 1]),
    lambda ax: ax.boxplot([1, 2, 3, 4, 5]),
    lambda ax: ax.boxplot([[1, 2, 3, 4, 5], [2, 3, 9]], showbox=False),
    lambda ax: ax.boxplot([1, 2, 3, 4, 5], orientation='horizontal'),
    lambda ax: ax.violinplot([[1], [2, 2], [1, 2, 9]], showmedians=True, showmeans=True, facecolor='none'),
    lambda ax: ax.violinplot([[1], [2, 2], [1, 2, 9]], showmedians=True, showmeans=True, facecolor='none',
                             orientation='horizontal'),
])
def test_mark_segments_reach_the_pixels(call):
    """Marks pack their segments into lines with NaN gaps: each must be drawn as if it were a line of its own."""
    def ink(fig):
        return fig.core.render_rgba(width=400, height=300)[..., :3].min(axis=-1) < 200

    fig, ax = plt.subplots()
    call(ax)
    limits = ax.get_xlim(), ax.get_ylim()
    ref, alone = plt.subplots()
    for a in (ax, alone):
        a.set_xlim(limits[0])
        a.set_ylim(limits[1])
        a.axis('off')
    empty = ink(ref)
    runs = 0
    for i in range(ax.core.line_count()):
        d, opts = ax.core.line_data(i), ax.core.line_options(i)
        x, y = np.asarray(d.x), np.asarray(d.y)
        gaps = np.flatnonzero(~(np.isfinite(x) & np.isfinite(y)))
        for a, b in zip([-1, *gaps], [*gaps, len(x)], strict=True):
            if b - a > 2:
                alone.core.line(x[a + 1:b], y[a + 1:b], **opts)
                runs += 1
    wanted = ink(ref) & ~empty
    assert runs > 1 and wanted.sum() > 50
    assert not (wanted & ~ink(fig)).any()


def test_scatter_norm_and_uniform_outline():
    from sextant.colors import LogNorm

    _, ax = plt.subplots()
    ax.scatter([1, 2], [3, 4], c=[1, 100], norm="log", vmin=0.5, vmax=200,
               linewidths=[2], edgecolors=[(1, 0, 0)])
    opts = ax.core.scatter_z_options(0)
    assert (opts["vmin"], opts["vmax"]) == (0.5, 200)
    assert opts["edge_linewidth"] == pytest.approx(2 * _mpl.PT)
    assert tuple(opts["edgecolor"]) == pytest.approx((1, 0, 0, 1))
    for kw in (dict(norm=LogNorm(), vmin=1), dict(linewidths=[1, 2]),
               dict(edgecolors=["red", "blue"]), dict(edgecolors="none", linewidths=[1, 2])):
        with pytest.raises(ValueError):
            ax.scatter([1, 2], [3, 4], c=[1, 100], **kw)
    assert ax.core.scatter_z_count() == 1
    assert ax._patch_cycle == 0


@pytest.mark.parametrize("every, wanted", [(2, [1, 0, 3, 0]), ((1, 2), [0, 2, 0, 4])])
def test_errorbar_errorevery_keeps_samples_and_survives_replay(every, wanted):
    _, ax = plt.subplots()
    xerr = np.array([1., 2., 3., 4.])
    line = ax.errorbar([1, 2, 3, 4], [2, 3, 4, 5], xerr=xerr, yerr=0.5,
                       errorevery=every, fmt="-o", capsize=3)
    xerr[:] = 100
    line.set_color("green")
    err = ax.core.line_errorbar(0)
    np.testing.assert_array_equal(err.x_cap_lo, wanted)
    np.testing.assert_array_equal(err.y_cap_lo, np.where(np.asarray(wanted), 0.5, 0))
    np.testing.assert_array_equal(ax.core.line_data(0).x, [1, 2, 3, 4])
    np.testing.assert_array_equal(ax.core.scatter_data(0).x, [1, 2, 3, 4])
    for bad in (0, 1.5, (1,), (1, 0), (1, 2.5)):
        with pytest.raises(ValueError):
            ax.errorbar([1], [2], yerr=1, errorevery=bad)
    with pytest.raises(TypeError, match="marker"):
        ax.errorbar([1], [2], yerr=1, fmt="-", marker="invalid", errorevery=2)
    assert ax.core.line_count() == ax._line_cycle == 1


def test_errorbar_errorevery_draws_only_selected_caps():
    fig, ax = plt.subplots()
    ax.errorbar([1, 2, 3], [1, 1, 1], yerr=0.75, fmt="none", ecolor="red", capsize=5,
                errorevery=(1, 3))
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 2)
    rgba = fig.core.render_rgba(width=400, height=300)
    rows, cols = np.where((rgba[..., 0].astype(int) - rgba[..., 1]) > 100)
    assert len(cols) > 50 and np.ptp(rows) > 100
    assert 3 < np.ptp(cols) < 35  # one pair of caps, not three spread across the plot


def test_rectangle_vertices_and_geometry_edits():
    from sextant.patches import Rectangle

    fig, ax = plt.subplots()
    assert plt.Rectangle is Rectangle
    p = ax.add_patch(Rectangle((1, 2), 4, 2, angle=90, rotation_point="center", label="rect", facecolor="red"))
    np.testing.assert_allclose(ax.core.shape_poly_data(0).x, [4, 4, 2, 2])
    np.testing.assert_allclose(ax.core.shape_poly_data(0).y, [1, 5, 5, 1])
    rgba = fig.core.render_rgba(width=300, height=200)
    assert (rgba[..., 0].astype(int) - rgba[..., 1] > 100).sum() > 100
    p.set_bounds(0, 0, 2, 4)
    p.set_angle(0)
    p.set_zorder(2.5)
    p.set_visible(False)
    p.set_facecolor("red")
    np.testing.assert_allclose(ax.core.shape_poly_data(0).x, [0, 2, 2, 0])
    np.testing.assert_allclose(ax.core.shape_poly_data(0).y, [0, 0, 4, 4])
    assert p.get_zorder() == 2.5 and not p.get_visible()
    assert list(ax.patches) == [p]
    p.remove()
    assert ax.core.shape_poly_count() == 0


def test_ellipse_axes_angle_and_pixels():
    fig, ax = plt.subplots()
    p = ax.add_patch(plt.Ellipse((1, 2), 4, 2, angle=90, facecolor="red", label="oval"))
    d = ax.core.shape_poly_data(0)
    assert (min(d.x), max(d.x), min(d.y), max(d.y)) == pytest.approx((0, 2, 0, 4))
    p.set_center((3, 4))
    p.set_width(6)
    p.set_alpha(0.75)
    assert ax.get_legend_handles_labels() == ([p], ["oval"])
    d = ax.core.shape_poly_data(0)
    assert (min(d.x), max(d.x), min(d.y), max(d.y)) == pytest.approx((2, 4, 1, 7))
    rgba = fig.core.render_rgba(width=300, height=200)
    assert (rgba[..., 0].astype(int) - rgba[..., 1] > 100).sum() > 100
    ax.cla()
    with pytest.raises(ValueError):
        p.set_center((0, 0))


@pytest.mark.parametrize("orientation, axis", [("vertical", "y"), ("horizontal", "x")])
def test_hist_stacked_density_alignment_and_log(orientation, axis):
    fig, ax = plt.subplots()
    x = np.array([[0.25, 1.5], [1.5, 2.5]])
    n, edges, bars = plt.hist(x, [0, 1, 3], stacked=True, density=True, align="right",
                             rwidth=0.5, log=True, orientation=orientation, label=["a", "b"])
    # Matplotlib stacks columns of an array, and normalizes the whole stack.
    np.testing.assert_allclose(n, [[0.25, 0.125], [0.25, 0.375]])
    np.testing.assert_array_equal(edges, [0, 1, 3])
    x[:] = -10
    n[:] = -20
    bars[1].set_label("second")
    for i, want in enumerate(([0.25, 0.125], [0, 0.25])):
        d = ax.core.bar_data(i)
        np.testing.assert_array_equal(d.x, [1, 3])
        np.testing.assert_array_equal(d.widths, [0.5, 1])
        np.testing.assert_allclose(d.height, want)
    np.testing.assert_allclose(ax.core.bar_data(1).bottom, [0.25, 0.125])
    assert getattr(ax, f"get_{axis}scale")() == "log"
    rgba = fig.core.render_rgba(width=340, height=240)
    assert ((rgba[..., 2].astype(int) - rgba[..., 0]) > 60).sum() > 100
    bars[0].remove()
    np.testing.assert_allclose(ax.core.bar_data(0).bottom, [0.25, 0.125])
    assert getattr(ax, f"get_{axis}scale")() == "log"


def test_hist_grouped_and_stacked_bottom():
    _, ax = plt.subplots()
    ax.set_prop_cycle(color=["r", "g", "b"])
    n, _, _ = ax.hist([[0.5, 2], [2, 2]], [0, 1, 3], align="left")
    np.testing.assert_array_equal(n, [[1, 1], [0, 2]])
    np.testing.assert_allclose(ax.core.bar_data(0).x, [-0.2, 0.6])
    np.testing.assert_allclose(ax.core.bar_data(1).x, [0.2, 1.4])
    np.testing.assert_allclose(ax.core.bar_data(0).widths, [0.4, 0.8])
    assert ax._line_cycle == 2 and ax._patch_cycle == 0
    ax.cla()
    n, _, _ = ax.hist([[0.5, 2], [2, 2]], [0, 1, 3], histtype="barstacked", bottom=5, color="r")
    np.testing.assert_array_equal(n, [[1, 1], [1, 3]])
    np.testing.assert_array_equal(ax.core.bar_data(0).height, [-4, -4])
    np.testing.assert_array_equal(ax.core.bar_data(1).height, [0, 2])
    with pytest.raises(ValueError):
        ax.hist([[0.5, 2], [2]], [0, 1, 3], weights=[[1, 2], [5, 6]], log=True, stacked=True)
    assert ax.core.bar_count() == 2 and ax._line_cycle == 0 and ax.get_yscale() == "linear"


@pytest.mark.parametrize("projection, name, args, kw, expected", [
    (None, "bar", ("xcol", "ycol"), {"width": "widths", "color": "paint"}, {}),
    (None, "barh", ("xcol", "ycol"), {"height": "widths", "left": "bases"}, {}),
    (None, "scatter", ("xcol", "ycol"), {"s": "widths", "linewidths": "stroke", "edgecolors": "paint"},
     {"label": "ycol"}),
    (None, "hist", ("xcol",), {"weights": "weights"}, {"label": "xcol"}),
    (None, "ecdf", ("xcol",), {"weights": "weights"}, {"label": "xcol"}),
    (None, "hist2d", ("xcol", "ycol"), {"weights": "weights", "bins": 3}, {}),
    (None, "errorbar", ("xcol", "ycol"), {"yerr": "widths", "fmt": "-o"}, {"label": "ycol"}),
    (None, "hexbin", ("xcol", "ycol"), {"gridsize": 3}, {"label": "ycol"}),
    (None, "pie", ("ycol",), {"explode": "bases", "labels": "labels", "colors": "palette"}, {}),
    (None, "hlines", ("xcol", 0, "ycol"), {"colors": "paint"}, {"label": "xcol"}),
    (None, "vlines", ("xcol", 0, "ycol"), {"colors": "paint"}, {"label": "xcol"}),
    (None, "eventplot", ("xcol",), {"linelengths": "stroke", "linestyles": "stroke_style"}, {}),
    (None, "stem", ("xcol", "ycol"), {"linefmt": "stem_style", "zorder": "stroke"}, {}),
    (None, "stairs", ("ycol", "edges"), {"baseline": "bases"}, {}),
    (None, "fill_between", ("xcol", "ycol", 0), {"where": "where"}, {}),
    (None, "fill_betweenx", ("xcol", "ycol", 0), {"where": "where"}, {}),
    (None, "stackplot", ("xcol", "ycol", "weights"), {"colors": "palette"}, {}),
    (None, "quiver", ("xcol", "ycol", "weights", "widths"), {"color": "paint"}, {}),
    (None, "imshow", ("grid",), {"cmap": "map"}, {}),
    (None, "pcolor", ("grid",), {"cmap": "map"}, {}),
    (None, "pcolormesh", ("grid",), {"cmap": "map"}, {}),
    (None, "contour", ("grid",), {"levels": "levels", "colors": "paint"}, {}),
    (None, "contourf", ("grid", "levels"), {"cmap": "map"}, {}),
    ("polar", "bar", ("xcol", "ycol"), {"width": "widths"}, {}),
    ("polar", "scatter", ("xcol", "ycol"), {"s": "widths"}, {"label": "ycol"}),
    ("polar", "fill", ("xcol", "ycol"), {"facecolor": "red"}, {"label": "ycol"}),
    ("3d", "scatter", ("xcol", "ycol", "weights"), {"s": "widths"}, {}),
    ("3d", "bar3d", ("xcol", "bar3y", 0, "stroke", "stroke", "ycol"), {}, {}),
    ("3d", "quiver", ("xcol", "ycol", "weights", "weights", "widths", "bases"), {"color": "paint"}, {}),
], ids=lambda v: v if isinstance(v, str) else None)
def test_plot_method_data_matches_explicit_core_render(projection, name, args, kw, expected):
    data = dict(xcol=[1., 2., 3.], ycol=[2., 1., 4.], weights=[1., 3., 2.], widths=[.25, .5, .25],
                bar3y=[1, 1, 1], bases=[0., .05, .1], paint="red", stroke=1.5,
                stroke_style="dashed", stem_style="g-", labels=["A", "B", "C"],
                palette=["red", "green", "blue"], edges=[0, 1, 2, 4], grid=[[1, 3], [4, 2]],
                where=[True, True, False], map="viridis", levels=[1.5, 2.5, 3.5])
    f1, ax = plt.subplots(subplot_kw={"projection": projection})
    get_call = getattr(plt if projection is None else ax, name)
    get_call(*args, data=data, **kw)
    f2, ref = plt.subplots(subplot_kw={"projection": projection})
    getattr(ref, name)(*[data.get(a, a) if isinstance(a, str) else a for a in args],
                       **{k: data.get(v, v) if isinstance(v, str) else v for k, v in kw.items()}, **expected)
    assert f1.core.render_svg()[0] == f2.core.render_svg()[0]


def test_plot_data_formats_labels_and_replay_ownership():
    class Column(np.ndarray):
        name = "Series name"

    x = np.array([1., 2., 3.])
    y = np.array([4., 5., 6.]).view(Column)
    data = {"time": x, "r": y, "o": [0, 0, 0]}
    _, ax = plt.subplots()
    with pytest.warns(RuntimeWarning, match="both a data key and a format"):
        line, = plt.plot("time", "r", data=data, marker="o", linestyle="-")
    assert line.get_label() == "Series name"
    assert ax.core.scatter_count() == 1
    step, = plt.step("time", "r", "", data=data, label="")
    assert step.get_label() == ""
    with pytest.raises(ValueError):
        ax.plot("time", "r", "", "time", data=data)
    assert ax.core.line_count() == 2
    x[:] = 99
    y[:] = 99
    line.set_color("green")
    np.testing.assert_array_equal(ax.core.line_data(0).x, [1, 2, 3])
    np.testing.assert_array_equal(ax.core.line_data(0).y, [4, 5, 6])


@pytest.mark.parametrize("name, projection, xscale, yscale", [
    ("semilogx", None, "log", "linear"), ("semilogy", None, "linear", "log"),
    ("loglog", None, "log", "log"), ("polar", "polar", None, None),
])
def test_named_data_plot_shortcuts(name, projection, xscale, yscale):
    fig = plt.figure()
    ax = fig.add_subplot(1, 1, 1, projection=projection) if projection == "polar" else plt.gca()
    line, = getattr(plt, name)("xcol", "ycol", data={"xcol": [1, 2], "ycol": [3, 4]})
    np.testing.assert_array_equal(line.get_xdata(), [1, 2])
    np.testing.assert_array_equal(line.get_ydata(), [3, 4])
    assert line.get_label() == "ycol"
    if projection is None:
        assert (ax.get_xscale(), ax.get_yscale()) == (xscale, yscale)


def test_log_shortcut_rejected_data_keeps_linear_scale():
    _, ax = plt.subplots()
    with pytest.raises(ValueError):
        ax.loglog("xcol", "ycol", data={"xcol": [1, 2], "ycol": [3, 4, 5]})
    assert ax.get_xscale() == ax.get_yscale() == "linear"
    assert ax._line_cycle == ax.core.line_count() == 0


def test_named_plot_broadcasts_one_column_and_preflights_shape():
    _, ax = plt.subplots()
    x = np.array([[1], [2], [3]])
    y = np.arange(6).reshape(3, 2)
    lines = ax.plot("xcol", "ycol", data={"xcol": x, "ycol": y})
    assert len(lines) == 2
    for i, line in enumerate(lines):
        np.testing.assert_array_equal(line.get_xdata(), x[:, 0])
        np.testing.assert_array_equal(line.get_ydata(), y[:, i])
    with pytest.raises(ValueError, match="column counts"):
        ax.plot("xcol", "ycol", data={"xcol": np.zeros((3, 3)), "ycol": y})
    assert ax.core.line_count() == ax._line_cycle == 2


def test_add_rectangle_registers_before_message_handler_replay(messages):
    _, ax = plt.subplots()
    first = ax.add_patch(plt.Rectangle((0, 0), 1, 1))

    def remove_once(message):
        sextant.set_message_handler(messages.append)
        first.remove()

    sextant.set_message_handler(remove_once)
    second = ax.add_patch(plt.Rectangle((2, 2), 1, 1, label=r'$\alp$'))
    assert list(ax.patches) == [second]
    assert ax.core.shape_poly_count() == 1
    second.set_width(3)
    assert np.ptp(ax.core.shape_poly_data(0).x) == 3

    def relabel_once(message):
        sextant.set_message_handler(messages.append)
        second.set_label('callback')

    sextant.set_message_handler(relabel_once)
    second.set_label(r'$\alpa$')
    assert second.get_label() == second._entry[2]['name'] == 'callback'


@pytest.mark.parametrize('cumulative, expected', [(False, [100, 0]), (True, [1, 1])])
def test_shifted_hist_density_avoids_intermediate_overflow(cumulative, expected):
    _, ax = plt.subplots()
    n, _, bars = ax.hist([.005], [0, .01, .02], weights=[1e307], density=True,
                         align='left', cumulative=cumulative)
    np.testing.assert_array_equal(n, expected)
    np.testing.assert_array_equal(bars.datavalues, expected)


def test_hist_scalar_ticks_and_shifted_error_ownership():
    _, ax = plt.subplots()
    n, _, _ = ax.hist(np.array(1), bins=2)
    assert n.sum() == 1

    class BadLabel:
        def __str__(self):
            raise ValueError("bad tick")

    with pytest.raises(ValueError, match="bad tick"):
        ax.hist(1, bins=2, log=True, tick_label=[BadLabel()])
    assert ax.core.bar_count() == ax._line_cycle == 1
    assert ax.get_yscale() == "linear"
    errors = np.array([1., 2.])
    _, _, bars = ax.hist([1, 2], bins=2, align="left", err=sextant.ErrorBar(y_cap_lo=errors))
    errors[:] = 90
    bars.set_label("replay")
    np.testing.assert_array_equal(ax.core.bar_errorbar(1).y_cap_lo, [1, 2])


def test_outline_single_named_color_and_rejected_unselected_negative_error():
    _, ax = plt.subplots()
    ax.scatter([1, 2], [2, 3], edgecolors=["red"])
    assert ax.core.scatter_options(0)["edgecolor"] == (1, 0, 0, 1)
    with pytest.raises(ValueError, match="negative values"):
        ax.errorbar([1, 2], [2, 3], yerr=[-1, 1], errorevery=(1, 2))
    assert ax.core.line_count() == ax._line_cycle == 0
