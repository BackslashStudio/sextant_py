// The C++ types behind the Python classes. Every wrapper holds its figure's
// state, so any of them keeps the figure (and its window) alive, as in
// matplotlib.
#pragma once

#include "casters.h"
#include "state.h"

#include <nanobind/stl/array.h>
#include <nanobind/stl/tuple.h>
#include <array>
#include <cstdint>
#include <tuple>
#include <optional>

namespace sextant_py {
    using namespace nb::literals;

    // The Python callable inside sextant's std::function (events.cpp).
    struct PyCallable;

    struct PyFigure {
        std::shared_ptr<FigureState> st;

        // Callbacks connected through this object, which owns them: the GC sees
        // them through the Figure type's tp_traverse, so a callback referring
        // to its figure is collectable, and they are disconnected when this
        // object goes. GIL-protected.
        struct Connection {
            int id;
            std::shared_ptr<PyCallable> cb;
        };
        std::vector<Connection> callbacks;

        explicit PyFigure(std::shared_ptr<FigureState> s) : st(std::move(s)) {}
        PyFigure(const PyFigure&) = delete;
        PyFigure& operator=(const PyFigure&) = delete;
        ~PyFigure();
    };

    // tp_traverse/tp_clear for the Figure type (events.cpp).
    int figure_traverse(PyObject* self, visitproc visit, void* arg);
    int figure_clear(PyObject* self);

    // An object of a figure's graph: Axes, Axes3D, Plane2D or PolarAxes.
    template <class T>
    struct Wrapped {
        std::shared_ptr<FigureState> st;
        std::shared_ptr<T> obj;
    };
    using PyAxes = Wrapped<sextant::Axes>;
    using PyAxes3D = Wrapped<sextant::Axes3D>;
    using PyPlane = Wrapped<sextant::Plane2D>;
    using PyPolar = Wrapped<sextant::PolarAxes>;

    template <class T>
    using SelfOf = nb::pointer_and_handle<Wrapped<T>>;

    // Run a graph call on the object and return the same Python object, for
    // chaining. Arguments are converted before, with the GIL.
    template <class T, class F>
    nb::typed<nb::object, Wrapped<T>> chain(SelfOf<T> self, F&& f) {
        Wrapped<T>& w = *self.p;
        locked(*w.st, [&] { f(*w.obj); });
        return nb::borrow(self.h);
    }

    template <class T, class F>
    auto read(Wrapped<T>& w, F&& f) {
        return locked(*w.st, [&] { return f(*w.obj); });
    }

    inline sextant::AxesRect axes_rect(const std::array<double, 4>& r) {
        return {r[0], r[1], r[2], r[3]};
    }

    template <class F>
    auto host(const std::shared_ptr<FigureState>& st, F&& create);

    template <class T>
    void bind_cell(nb::class_<Wrapped<T>>& cls) {
        cls.def("cell_id", [](Wrapped<T>& w) { return read(w, [](T& t) { return t.cell_id(); }); },
                "The cell's stable, nonzero id within its figure. Twins share the host's id.")
            .def("_attached", [](Wrapped<T>& w) {
                return read(w, [](T& t) { return sextant::detail::CellAccess::attached(t); });
            })
            .def("inset_axes", [](Wrapped<T>& w, const std::array<double, 4>& rect) {
                return host(w.st, [&] { return w.obj->inset_axes(axes_rect(rect)); });
            }, "rect"_a, "Create a Cartesian inset. The whole decorated cell occupies (left, bottom, width, height)\n"
                         "in fractions of the parent's actual data frame. Insets can nest on any projection.")
            .def("inset_axes3d", [](Wrapped<T>& w, const std::array<double, 4>& rect) {
                return host(w.st, [&] { return w.obj->inset_axes3d(axes_rect(rect)); });
            }, "rect"_a, "Create a 3D inset in parent frame fractions, as in inset_axes().")
            .def("inset_axes_polar", [](Wrapped<T>& w, const std::array<double, 4>& rect) {
                return host(w.st, [&] { return w.obj->inset_axes_polar(axes_rect(rect)); });
            }, "rect"_a, "Create a polar inset in parent frame fractions, as in inset_axes().")
            .def("cell_zorder", [](Wrapped<T>& w) { return read(w, [](T& t) { return t.cell_zorder(); }); },
                 "Whole-cell paint order (default 0), shared by twins and independent of plot zorder.")
            .def("set_cell_zorder", [](SelfOf<T> self, ZorderArg value) {
                const int z = zorder_from_python(value);
                return chain(self, [&](T& t) { t.set_cell_zorder(z); });
            }, "zorder"_a, "Paint low to high; ties paint grid then free cells in creation order. Insets stay above parents.")
            .def("position", [](Wrapped<T>& w) {
                const auto r = read(w, [](T& t) { return t.position(); });
                return std::tuple{r.left, r.bottom, r.width, r.height};
            }, "The free cell's whole rectangle (left, bottom, width, height) including decorations.\n"
               "Fractions refer to the figure or, for insets, the parent data frame. Grid axes raise ValueError.")
            .def("set_position", [](SelfOf<T> self, const std::array<double, 4>& rect) {
                return chain(self, [&](T& t) { t.set_position(axes_rect(rect)); });
            }, "rect"_a, "Set the whole rectangle in bottom-left figure or parent frame fractions.\n"
                         "Dimensions must be positive, all values finite. Grid axes raise ValueError.");
    }

    // Register only hosts, never twins. Keep creation and registration under
    // the same graph lock; wrap() needs the GIL back.
    template <class F>
    auto host(const std::shared_ptr<FigureState>& st, F&& create) {
        auto ax = locked(*st, [&] {
            auto p = create();
            st->hosts.try_emplace(p->cell_id(), p);
            return p;
        });
        return wrap<Wrapped<typename decltype(ax)::element_type>>(st, std::move(ax));
    }

    template <class T>
    bool set_zorder(Wrapped<T>& w, std::uint64_t id, ZorderArg value) {
        const int z = zorder_from_python(value); // __index__ needs the GIL, before the graph lock
        return read(w, [&](T& t) { return t.set_zorder(id, z); });
    }

    // Python indexing: negative counts from the end. Call under the graph
    // lock, so `n` is the count the call will see.
    std::size_t index(std::int64_t i, std::size_t n);

    // set_<kind>_visible(i, visible) and <kind>_visible(i) for one kind, from
    // T's own member functions; `set`/`get` are the Python names.
    template <class T>
    void bind_visible(nb::class_<Wrapped<T>>& cls, const char* set, const char* get,
                      std::size_t (T::*count)() const, T& (T::*setter)(std::size_t, bool),
                      bool (T::*getter)(std::size_t) const) {
        cls.def(set,
                [count, setter](SelfOf<T> self, std::int64_t i, bool visible) {
                    return chain(self, [&](T& t) { (t.*setter)(index(i, (t.*count)()), visible); });
                },
                "i"_a, "visible"_a,
                "Show or hide object i of this kind (its options' visible). A hidden object is\n"
                "not drawn or exported, has no legend key or colorbar, takes no hover or pick,\n"
                "and leaves the automatic limits; its data, color and draw order stay.")
            .def(get,
                 [count, getter](Wrapped<T>& w, std::int64_t i) {
                     return read(w, [&](T& t) { return (t.*getter)(index(i, (t.*count)())); });
                 },
                 "i"_a);
    }

    // `h` as an N-D float64 array, or TypeError naming `what`.
    template <int N>
    Array<N> as_array(nb::handle h, const char* what) {
        try {
            return nb::cast<Array<N>>(h);
        } catch (const nb::cast_error&) {
            throw nb::type_error((std::string(what) + ": expected a " + std::to_string(N) +
                                  "-D array of numbers, got " + nb::cast<std::string>(nb::repr(h))).c_str());
        }
    }

    // sextant::ErrorBar holds spans, so the arrays live here until the plotting
    // call has copied them.
    struct PyErrorBar {
        std::optional<Vec> x_cap_lo, x_cap_hi, x_box_lo, x_box_hi;
        std::optional<Vec> y_cap_lo, y_cap_hi, y_box_lo, y_box_hi;
        sextant::ErrorBar spans() const;
    };

    struct PyErrorBar3D {
        std::optional<Vec> x_cap_lo, x_cap_hi, x_box_lo, x_box_hi;
        std::optional<Vec> y_cap_lo, y_cap_hi, y_box_lo, y_box_hi;
        std::optional<Vec> z_cap_lo, z_cap_hi, z_box_lo, z_box_hi;
        sextant::ErrorBar3D spans() const;
    };

    // Read-back: numpy arrays that own the copies sextant returned (None for an
    // empty optional part). Also what set_*_data() takes back. Any object is
    // stored; the types only name them for the stubs. set_*_data() takes them by
    // value: converting a field may run Python (__array__, __repr__) that
    // replaces fields of the caller's object, and another thread may write to it
    // once the GIL is released.
    using F64 = NumpyObject<double>;
    using F64OrNone = NumpyObject<double, true>;
    using U32 = NumpyObject<std::uint32_t>;
    using BoolOrNone = NumpyObject<bool, true>;
    struct PyFigureImageData { F64 data; };
    struct PyLineData { F64 x, y; };
    // sizes/bottom: per point, None for none (the uniform size, bars on 0).
    // to_cpp() is what set_*_data(i, data) sends: None clears them, as in C++.
    struct PyScatterData {
        F64 x, y;
        F64OrNone sizes;
        sextant::ScatterData to_cpp() const;
    };
    struct PyScatterZData {
        F64 x, y, z;
        F64OrNone sizes;
        sextant::ScatterZData to_cpp() const;
    };
    struct PyBarData {
        F64 x, height;
        F64OrNone bottom, widths, colors;
        sextant::BarData to_cpp() const;
    };
    // exclude: one bool per point, None for none (FillOptions::exclude).
    struct PyFillData {
        F64 x, y1, y2;
        BoolOrNone exclude;
        sextant::FillData to_cpp() const;
    };
    // c: one value per arrow to colormap, None for a flat quiver.
    struct PyQuiverData {
        F64 x, y, u, v;
        F64OrNone c;
        sextant::QuiverData to_cpp() const;
    };
    // Check both dimensions before flattening: C++ only sees the product.
    void check_contour_shape(const Grid& z, std::size_t nx, std::size_t ny, const char* what);
    void check_mesh_shape(const Grid& data, std::size_t x_edges, std::size_t y_edges, const char* what);
    sextant::HeatmapData heatmap_from_grid(const Grid& data, sextant::Range xrange, sextant::Range yrange);

    // data (nx, ny), or (nx, ny, channels) for an imshow_rgb() image;
    // x_edges / y_edges (nx + 1, ny + 1) for a heatmap_rec(), else None.
    struct PyHeatmapData {
        F64 data;
        sextant::Range xrange, yrange;
        F64OrNone x_edges, y_edges;
        sextant::HeatmapData to_cpp() const;
    };
    struct PyHeatmapTriData;
    struct PyContourData;
    struct PyHeatmapTriData { F64 x, y, values; U32 tri; }; // tri (n, 3)
    struct PyContourData {
        F64 x, y, z, levels; // z (len(x), len(y))
        bool filled = false;
        sextant::ContourData to_cpp() const;
    };

    // Triangle or tetrahedron indices of any integer dtype, as uint32.
    struct MeshIndices {
        nb::object keep; // owns the uint32 array the span points into
        std::span<const std::uint32_t> s;
    };
    using Triangles = MeshIndices;
    Triangles triangles(nb::handle obj, const std::string& ctx);
    MeshIndices tetrahedra(nb::handle obj, const std::string& ctx);
    struct PyQuiver3DData {
        F64 x, y, z, u, v, w;
        F64OrNone c;
        sextant::Quiver3DData to_cpp() const;
    };
    struct PyBar3DData {
        sextant::PlaneOrientation orient;
        F64 u, v, heights; // heights/bottoms (len(u), len(v))
        F64OrNone bottoms;
    };
    struct PySurfaceData {
        sextant::PlaneOrientation orient;
        F64 u, v, heights;
    };
    struct PySurfaceTriData { F64 x, y, z; U32 tri; F64OrNone colors; }; // tri (n, 3)
    struct PyIsosurfaceData { F64 x, y, z, values, levels; }; // values (nx, ny, nz)
    struct PyVolumeData { F64 x, y, z, values; }; // values (nx, ny, nz)
    struct PyIsosurfaceTetData { F64 x, y, z, values; U32 tets; F64 levels; }; // tets (m, 4)
    struct PyScatter3DData {
        F64 x, y, z;
        F64OrNone colors, sizes;
        sextant::Scatter3DData to_cpp() const;
    };
    struct PyLine3DData { F64 x, y, z; F64OrNone colors; };
    // sextant::TextData with each Pos split into a value and its Coords.
    struct PyTextData {
        std::string text;
        double x = 0.0, y = 0.0;
        sextant::Coords xcoords = sextant::Coords::Data, ycoords = sextant::Coords::Data;
        bool arrow = false;
        double px = 0.0, py = 0.0;
        sextant::TextData to_cpp() const;
    };
    using PyText3DData = sextant::Text3DData; // plain fields, bound as they are
    // sextant::PolyData, CircleData, WedgeData and AxLineData with each Pos split into a
    // value and its Coords (as PyTextData).
    struct PyPolyData { F64 x, y; };
    struct PyCircleData {
        double cx = 0.0, cy = 0.0, r = 1.0;
        sextant::Coords cxcoords = sextant::Coords::Data, cycoords = sextant::Coords::Data,
                        rcoords = sextant::Coords::Data;
        sextant::CircleData to_cpp() const;
    };
    struct PyWedgeData {
        double cx = 0.0, cy = 0.0, r = 1.0, theta1 = 0.0, theta2 = 90.0, inner = 0.0;
        sextant::Coords cxcoords = sextant::Coords::Data, cycoords = sextant::Coords::Data,
                        rcoords = sextant::Coords::Data;
        sextant::WedgeData to_cpp() const;
    };
    struct PyAxLineData {
        double value = 0.0;
        sextant::AxLineMode mode = sextant::AxLineMode::Value;
        double x = 0.0, y = 0.0, x2 = 0.0, y2 = 0.0, slope = 0.0;
        sextant::Coords xcoords = sextant::Coords::Data, ycoords = sextant::Coords::Data,
                        x2coords = sextant::Coords::Data, y2coords = sextant::Coords::Data;
        sextant::AxLineData to_cpp() const;
    };
    using PyAxSpanData = sextant::AxSpanData;
    // explode: one per slice, None for none (as labels, empty).
    struct PyPieData {
        F64 values;
        std::vector<std::string> labels;
        F64OrNone explode;
        sextant::PieData to_cpp() const;
    };

    // stack()/bar_stack(): ys/heights a (layers, points) array, one row per
    // layer, as given (not stacked); bottom None for none.
    struct PyStackData {
        F64 x, ys;
        sextant::StackData to_cpp() const;
    };
    struct PyBarStackData {
        F64 x, heights;
        F64OrNone bottom;
        sextant::BarStackData to_cpp() const;
    };

    // stack()'s and bar_stack()'s layers: a 2-D array-like, one layer per row
    // (a 1-D one is one layer), as the C++ vectors; `what` ("stack() ys") names
    // the argument in the TypeError.
    std::vector<std::vector<double>> layers(nb::handle ys, const std::string& what);

    PyLineData to_python(sextant::LineData&& d);
    // A plot's error bars read back (line_errorbar(i), ...): each end None or
    // one value per point; all None = none.
    PyErrorBar to_python(sextant::ErrorBarData&& d);
    PyErrorBar3D to_python(sextant::ErrorBar3DData&& d);
    PyScatterData to_python(sextant::ScatterData&& d);
    PyScatterZData to_python(sextant::ScatterZData&& d);
    PyBarData to_python(sextant::BarData&& d);
    PyFillData to_python(sextant::FillData&& d);
    PyQuiverData to_python(sextant::QuiverData&& d);
    PyHeatmapData to_python(sextant::HeatmapData&& d);
    PyHeatmapTriData to_python(sextant::HeatmapTriData&& d);
    PyContourData to_python(sextant::ContourData&& d);
    PyQuiver3DData to_python(sextant::Quiver3DData&& d);
    PyBar3DData to_python(sextant::Bar3DData&& d);
    PySurfaceData to_python(sextant::SurfaceData&& d);
    PySurfaceTriData to_python(sextant::SurfaceTriData&& d);
    PyIsosurfaceData to_python(sextant::IsosurfaceData&& d);
    PyVolumeData to_python(sextant::VolumeData&& d);
    PyIsosurfaceTetData to_python(sextant::IsosurfaceTetData&& d);
    PyScatter3DData to_python(sextant::Scatter3DData&& d);
    PyLine3DData to_python(sextant::Line3DData&& d);
    PyTextData to_python(sextant::TextData&& d);
    PyPolyData to_python(sextant::PolyData&& d);
    PyCircleData to_python(sextant::CircleData&& d);
    PyWedgeData to_python(sextant::WedgeData&& d);
    PyAxLineData to_python(sextant::AxLineData&& d);
    PyPieData to_python(sextant::PieData&& d);
    PyStackData to_python(sextant::StackData&& d);
    PyBarStackData to_python(sextant::BarStackData&& d);

    void bind_data(nb::module_& m);
    void bind_events(nb::module_& m, nb::class_<PyFigure>& fig);
    void bind_axes3d(nb::module_& m);
    void bind_plane(nb::module_& m);
    void bind_derived(nb::module_& m); // after bind_axes and bind_plane
    void bind_polar(nb::module_& m);
} // namespace sextant_py
