"""Data objects whose fields run Python while they are converted or printed (an __array__
or __repr__ that replaces fields of the same object), and arrays over a misaligned buffer."""

import sys

import numpy as np
import pytest

import sextant

X = np.array([0.0, 1.0, 2.0])
Y = np.array([1.0, 3.0, 2.0])
Z = np.array([0.5, 1.5, 1.0])
X4, Y4, Z4 = np.array([0.0, 1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0, 0.0]), np.array([0.0, 0.0, 0.0, 1.0])
GRID = np.arange(9.0).reshape(3, 3)
CUBE = np.arange(27.0).reshape(3, 3, 3)
TRI = np.array([[0, 1, 2]], dtype=np.uint32)


def axes():
    return sextant.Figure(width=240, height=180).add_subplot(1, 1, 1)


def axes3d():
    return sextant.Figure(width=240, height=180).add_subplot3d(1, 1, 1)


def polar():
    return sextant.Figure(width=240, height=180).add_subplot_polar(1, 1, 1)


# (axes, kind, the call that plots one): <kind>_data(0) is a valid data object.
KINDS = [
    (axes, "line", lambda a: a.line(X, Y)),
    (axes, "scatter", lambda a: a.scatter(X, Y)),
    (axes, "scatter_z", lambda a: a.scatter_z(X, Y, Z)),
    (axes, "bar", lambda a: a.bar(X, Y)),
    (axes, "heatmap", lambda a: a.heatmap(GRID, (0, 1), (0, 1))),
    (axes, "heatmap_tri", lambda a: a.heatmap_tri(X, Y, Z, TRI)),
    (axes, "contour", lambda a: a.contour(X, X, GRID)),
    (axes, "fill", lambda a: a.fill(X, Y, Z)),
    (axes, "stack", lambda a: a.stack(X, [Y, Z])),
    (axes, "bar_stack", lambda a: a.bar_stack(X, [Y, Z])),
    (axes, "quiver", lambda a: a.quiver(X, Y, X, Z)),
    (axes, "shape_poly", lambda a: a.shape_poly(X, Y)),
    (axes, "pie", lambda a: a.pie(Y)),
    (polar, "line", lambda a: a.plot(X, Y)),
    (polar, "scatter", lambda a: a.scatter(X, Y)),
    (polar, "scatter_z", lambda a: a.scatter_z(X, Y, Z)),
    (polar, "bar", lambda a: a.bar(X, Y)),
    (polar, "fill", lambda a: a.fill(X, Y, Z)),
    (polar, "shape_poly", lambda a: a.shape_poly(X, Y)),
    (axes3d, "bar3d", lambda a: a.bar3d("xy", X, X, GRID)),
    (axes3d, "surface", lambda a: a.surface("xy", X, X, GRID)),
    (axes3d, "surface_tri", lambda a: a.surface_tri(X, Y, Z, TRI)),
    (axes3d, "isosurface", lambda a: a.isosurface(X, X, X, CUBE, [13.0])),
    (axes3d, "isosurface_tet", lambda a: a.isosurface_tet(X4, Y4, Z4, X4, [0.5])),
    (axes3d, "volume", lambda a: a.volume(X, X, X, CUBE)),
    (axes3d, "quiver3d", lambda a: a.quiver3d(X, Y, Z, X, Y, Z)),
    (axes3d, "scatter3d", lambda a: a.scatter3d(X, Y, Z)),
    (axes3d, "line3d", lambda a: a.line3d(X, Y, Z)),
]


@pytest.fixture(params=KINDS, ids=lambda k: f"{k[0].__name__}-{k[1]}")
def plotted(request):
    make, kind, plot = request.param
    ax = make()
    plot(ax)
    return ax, kind


def fields(d):
    """The array fields: {name: array or None}."""
    values = {n: getattr(d, n) for n in dir(d) if not n.startswith("_")}
    return {n: v for n, v in values.items() if v is None or isinstance(v, np.ndarray)}


class Converts:
    """Runs `hook` when numpy asks for the array, then hands `result` over."""

    def __init__(self, hook, result):
        self.hook, self.result = hook, result

    def __array__(self, dtype=None, copy=None):
        self.hook()
        return self.result if dtype is None else self.result.astype(dtype)

    def __repr__(self):
        return "<converts>"


class Prints:
    def __init__(self, text, hook=lambda: None):
        self.text, self.hook = text, hook

    def __repr__(self):
        self.hook()
        return self.text


def test_setter_uses_the_fields_it_was_given(plotted):
    ax, kind = plotted
    getter, setter = getattr(ax, f"{kind}_data"), getattr(ax, f"set_{kind}_data")
    before = fields(getter(0))
    for name, value in before.items():
        if value is None:
            continue
        d = getter(0)

        def replace_all(d=d):
            for n in before:
                setattr(d, n, "replaced")

        setattr(d, name, Converts(replace_all, value))
        setter(0, d)
        after = fields(getter(0))
        for n, v in before.items():
            np.testing.assert_array_equal(after[n], v, err_msg=f"{n} after converting {name}")


def test_setter_field_that_replaces_itself_and_fails(plotted):
    ax, kind = plotted
    getter, setter = getattr(ax, f"{kind}_data"), getattr(ax, f"set_{kind}_data")
    before = fields(getter(0))
    for name, value in before.items():
        if value is None:
            continue
        d = getter(0)
        # The error message prints the field that was just replaced.
        setattr(d, name, Converts(lambda d=d, n=name: setattr(d, n, "replaced"), np.zeros((2, 2, 2, 2))))
        with pytest.raises((TypeError, ValueError)):
            setter(0, d)
        for n, v in before.items():
            np.testing.assert_array_equal(fields(getter(0))[n], v)


def test_repr_prints_the_fields_it_was_given(plotted):
    ax, kind = plotted
    for name in fields(getattr(ax, f"{kind}_data")(0)):
        d = getattr(ax, f"{kind}_data")(0)
        names = list(fields(d))

        def replace_all(d=d, names=names):
            for n in names:
                setattr(d, n, Prints("<new>"))

        for n in names:
            setattr(d, n, Prints("<old>"))
        setattr(d, name, Prints("<old>", replace_all))
        text = repr(d)
        assert text.count("<old>") == len(names) and "<new>" not in text


def misaligned(a):
    """`a` copied to an address that is not a multiple of its item size."""
    a = np.asarray(a)
    raw = np.zeros(a.nbytes + 2 * a.itemsize, dtype=np.uint8)
    offset = -raw.ctypes.data % a.itemsize + 1
    out = raw[offset:offset + a.nbytes].view(a.dtype).reshape(a.shape)
    out[...] = a
    assert not out.flags.aligned and out.flags.c_contiguous
    return out


class HandsOver:
    def __init__(self, a):
        self.a = a

    def __array__(self, dtype=None, copy=None):
        return self.a


class OnlyDLPack:
    def __init__(self, a):
        self.a = a

    def __dlpack__(self, **kw):
        return self.a.__dlpack__()

    def __dlpack_device__(self):
        return self.a.__dlpack_device__()


class OneExport:
    """A buffer (PEP 688) that refuses a second export while one is out."""

    def __init__(self, a):
        self.a, self.out = a, False

    def __buffer__(self, flags):
        if self.out:
            raise BufferError("already exported")
        self.out = True
        return memoryview(self.a)

    def __release_buffer__(self, view):
        self.out = False


needs_pep688 = pytest.mark.skipif(sys.version_info < (3, 12), reason="__buffer__ in Python code needs 3.12")


@pytest.mark.parametrize("wrap", [
    pytest.param(lambda a: a, id="ndarray"),
    memoryview,
    HandsOver,
    OnlyDLPack,
    pytest.param(OneExport, marks=needs_pep688),
])
def test_misaligned_float64_is_copied(wrap):
    # An ErrorBar end reads back over the very array the binding holds.
    end = sextant.ErrorBar(x_cap_lo=wrap(misaligned(X))).x_cap_lo
    assert end.flags.aligned
    np.testing.assert_array_equal(end, X)


def test_aligned_float64_is_not_copied():
    assert np.shares_memory(sextant.ErrorBar(x_cap_lo=X).x_cap_lo, X)


def test_misaligned_indices_are_copied():
    ax = axes3d()
    ax.surface_tri(X, Y, Z, TRI)
    d = ax.surface_tri_data(0)
    tri = misaligned(TRI)
    d.tri = tri
    # colors is converted after tri: a tri read in place would show the change.
    d.colors = Converts(lambda: tri.fill(0), Z)
    ax.set_surface_tri_data(0, d)
    assert not tri.any()
    np.testing.assert_array_equal(ax.surface_tri_data(0).tri, TRI)


def test_misaligned_data_and_indices():
    ax = axes()
    ax.line(misaligned(X), misaligned(Y))
    np.testing.assert_array_equal(ax.line_data(0).y, Y)
    ax.heatmap(misaligned(GRID), (0, 1), (0, 1))
    np.testing.assert_array_equal(ax.heatmap_data(0).data, GRID)
    ax.heatmap_tri(misaligned(X), Y, Z, misaligned(TRI))
    np.testing.assert_array_equal(ax.heatmap_tri_data(0).tri, TRI)
