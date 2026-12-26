// Axes3D.
#include "options.h"
#include "wrappers.h"

#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <limits>
#include <optional>
#include <string>

namespace sextant_py {
    namespace {
        using sextant::Axes3D;
        using sextant::PlaneOrientation;
        using Self = SelfOf<Axes3D>;

        template <class T>
        std::string opts_doc(const char* signature, const char* text) {
            return std::string(signature) + "\n\n" + text + "\n\nKeyword options (" + Fields<T>::name +
                   "): " + field_names<T>() + ".";
        }

        sextant::ErrorBar3D spans(const PyErrorBar3D* err) { return err ? err->spans() : sextant::ErrorBar3D{}; }

        constexpr const char* set_data_err_doc =
            "Replace the data. With err=, the error bars too, taken as given (the count may change);\n"
            "without it they stay while the count holds and are dropped when it changes.";
        constexpr const char* errorbar_doc =
            "The object's error bars as it holds them: an ErrorBar3D whose ends are None or one value\n"
            "per point (all None, any() False: none). Pass it back to set_*_errorbar() or err=.";
        constexpr const char* set_errorbar_doc =
            "Add, replace or remove (None, or an ErrorBar3D with no ends) the error bars, keeping the\n"
            "data. Each given end must hold one value per point; their look is the options' errorbar.";
        constexpr const char* options_doc =
            "The object's options as a dict of keyword names, as stored (the color the call took from\n"
            "the cycle filled in). Each one is a keyword set_*_options() and the plotting call take.";
        constexpr const char* set_options_text =
            "Change the object's options: the keywords given replace those fields, the rest keep their\n"
            "current values. Checked as the plotting call checks them; the data and the id stay.";

        using ArrowArg = nb::typed<nb::object, Named<"ArrowOptions">>;

        // A bar3d/surface `heights` (or `bottoms`): flat, or 2-D with shape
        // (len(u), len(v)) -- u major, as sextant lays it out. A transposed
        // array has the right length and would be misread, so it is refused.
        std::span<const double> grid_values(const Grid& g, std::size_t nu, std::size_t nv, const std::string& what) {
            if (g.ndim() == 2 && (g.shape(0) != nu || g.shape(1) != nv))
                throw nb::value_error((what + " has shape (" + std::to_string(g.shape(0)) + ", " +
                                       std::to_string(g.shape(1)) + "); expected (len(u), len(v)) = (" +
                                       std::to_string(nu) + ", " + std::to_string(nv) + ")").c_str());
            if (g.ndim() > 2)
                throw nb::value_error((what + " must be 1-D or (len(u), len(v))").c_str());
            return g.span();
        }

        void check_volume_shape(const Grid& g, std::size_t nx, std::size_t ny, std::size_t nz,
                                const std::string& what) {
            if (g.shape(0) != nx || g.shape(1) != ny || g.shape(2) != nz)
                throw nb::value_error((what + " has shape (" + std::to_string(g.shape(0)) + ", " +
                                       std::to_string(g.shape(1)) + ", " + std::to_string(g.shape(2)) +
                                       "); expected (len(x), len(y), len(z)) = (" + std::to_string(nx) + ", " +
                                       std::to_string(ny) + ", " + std::to_string(nz) + ")").c_str());
        }

        std::span<const double> volume_values(const Grid& g, const Vec& x, const Vec& y, const Vec& z,
                                              const std::string& what) {
            if (g.ndim() == 1) return g.span();
            if (g.ndim() != 3)
                throw nb::value_error((what + " must be 1-D or (len(x), len(y), len(z))").c_str());
            check_volume_shape(g, x.a.size(), y.a.size(), z.a.size(), what);
            return g.span();
        }

        std::vector<double> iso_levels(nb::handle levels) {
            std::vector<double> out;
            if (!doubles_from_python(levels, out))
                throw nb::type_error("levels must be a number or a 1-D sequence of numbers");
            return out;
        }

        template <class T>
        std::vector<T> copied(std::span<const T> s) { return {s.begin(), s.end()}; }

        Grid as_grid(nb::handle h, const char* what) {
            try {
                return nb::cast<Grid>(h);
            } catch (const nb::cast_error&) {
                throw nb::type_error((std::string(what) + ": expected an array of numbers, got " +
                                      nb::cast<std::string>(nb::repr(h))).c_str());
            }
        }

        nb::dict camera_dict(const sextant::Camera3D& c) {
            nb::dict d;
            d["azimuth"] = c.azimuth;
            d["elevation"] = c.elevation;
            d["target"] = nb::cast(c.target);
            d["zoom"] = c.zoom;
            d["projection"] = nb::cast(c.projection);
            d["fov"] = c.fov;
            return d;
        }
    } // namespace

    void bind_axes3d(nb::module_& m) {
        static const std::string bar3d_doc = opts_doc<sextant::Bar3DOptions>(
            "bar3d(orient, u, v, heights, *, bottoms=None, **opts)",
            "Bars on the grid u x v, standing along orient's normal ('xy' -> along z). heights (and bottoms)\n"
            "are (len(u), len(v)) or flat, u major.");
        static const std::string surface_doc = opts_doc<sextant::SurfaceOptions>(
            "surface(orient, u, v, heights, **opts)",
            "A surface over the grid u x v (at least 2 x 2), rising along orient's normal; heights as bar3d.");
        static const std::string quiver3d_doc = opts_doc<sextant::Quiver3DOptions>(
            "quiver3d(x, y, z, u, v, w, c=None, **opts)",
            "An arrow field in the scene: an arrow at (x, y, z) along (u, v, w) times amp. With c, each\n"
            "arrow is coloured by its value through cmap/vmin/vmax/norm. One value per arrow; an arrow\n"
            "with a NaN or a zero vector is not drawn.");
        static const std::string surface_tri_doc = opts_doc<sextant::SurfaceTriOptions>(
            "surface_tri(x, y, z, triangles=None, *, orient=None, colors=None, **opts)",
            "A sheet on a triangulated mesh. Give exactly one of triangles ((n, 3) or flat, any integer dtype)\n"
            "and orient (Delaunay triangulation of the points projected onto that plane). colors, one per\n"
            "vertex, colormaps the mesh.");
        static const std::string isosurface_doc = opts_doc<sextant::IsosurfaceOptions>(
            "isosurface(x, y, z, values, levels, **opts)",
            "Draw a surface at each level of a sampled field. values is (len(x), len(y), len(z))\n"
            "as with meshgrid(indexing='ij'), or flat with x slowest. levels is a number or a 1-D\n"
            "sequence, stored sorted and unique. Use colormap=True to color by level.");
        static const std::string volume_doc = opts_doc<sextant::VolumeOptions>(
            "volume(x, y, z, values, **opts)",
            "Draw a translucent field. values is (len(x), len(y), len(z)) or flat with x slowest.\n"
            "opacity takes (value, alpha) pairs in increasing value order or an (n, 2) array; []\n"
            "restores the default ramp. opacity_depth is a fraction of the longest side.\n"
            "A visible volume needs a raster group in SVG.");
        static const std::string isosurface_tet_doc = opts_doc<sextant::IsosurfaceOptions>(
            "isosurface_tet(x, y, z, values, levels, tets=None, **opts)",
            "As isosurface(), with one value per point. tets is an (m, 4) or flat integer array of point\n"
            "indices. None builds Delaunay tetrahedra filling the convex hull of the points.");
        static const std::string scatter3d_doc = opts_doc<sextant::Scatter3DOptions>(
            "scatter3d(x, y, z, *, colors=None, err=None, **opts)",
            "Markers at the points; colors (one per point) colormaps them. In 3D z is a coordinate.");
        static const std::string line3d_doc = opts_doc<sextant::Line3DOptions>(
            "line3d(x, y, z, *, colors=None, err=None, **opts)", "A path through the points in order.");
        static const std::string text_doc = opts_doc<sextant::TextOptions>(
            "text(s, x, y, z, **opts)",
            "Text at the projected data point (x, y, z), drawn over the scene at a fixed pixel size\n"
            "whatever the camera, never hidden behind geometry. Hidden while the point is outside\n"
            "the limits or behind the camera.");
        static const std::string text2d_doc = opts_doc<sextant::TextOptions>(
            "text2d(s, fx, fy, **opts)",
            "Text at (fx, fy), fractions of the frame from its bottom-left corner, whatever the\n"
            "camera does.");
        static const std::string annotate_doc = opts_doc<sextant::TextOptions>(
            "annotate(x, y, z, s, dx, dy, *, arrow=None, **opts)",
            "Text dx, dy pixels (y up) from the projected point (x, y, z), with an arrow to it.\n"
            "arrow is a dict of ArrowOptions fields: head, tail, head_length, head_width,\n"
            "linewidth, color, linestyle, gap_text, gap_point, arc. Hidden as text() is.");
        static const std::string plane_doc = opts_doc<sextant::Plane2DOptions>(
            "plane(orient, offset=0.0, **opts)",
            "A Plane2D spanning orient's two axes at offset (data units) along the third.");
        static const std::string grid_doc = opts_doc<sextant::GridOptions>(
            "grid(enable=True, **opts)", "Grid lines on the three back panes (on by default).");
        static const std::string style_doc = opts_doc<sextant::AxesStyle>(
            "set_axes_style(**opts)", "Axis annotation, shared with 2D. Unnamed fields reset to their defaults.\n"
            "spines (and the deprecated spine_*, xaxis_color, yaxis_color) are 2D only.");
        static const std::string box_doc = opts_doc<sextant::Box3DStyle>(
            "set_box_style(**opts)",
            "The box's panes and margin. Unnamed fields reset to their defaults. panes= (all three\n"
            "panes) is deprecated: use pane_xy, pane_yz, pane_zx; removed in 1.5.0.");
        static const std::string xscale3d_doc = opts_doc<sextant::ScaleOptions>(
            "set_xscale(scale, **opts)",
            "The x axis' scale: 'linear', 'log' or 'symlog', as Axes.set_xscale(). Limits stay in\n"
            "data units; switching to log drops set limits reaching 0 or below back to automatic.\n"
            "Every 3D kind is drawn through it: on log a value <= 0 is not drawn, picked or counted\n"
            "in the automatic limits. ValueError for options the scale cannot use.");
        static const std::string yscale3d_doc =
            opts_doc<sextant::ScaleOptions>("set_yscale(scale, **opts)", "set_xscale() for the y axis.");
        static const std::string zscale3d_doc =
            opts_doc<sextant::ScaleOptions>("set_zscale(scale, **opts)", "set_xscale() for the z axis.");
        static const std::string legend_doc = opts_doc<sextant::LegendOptions>(
            "legend(**opts)", "Keys every named series of this axes, then of its planes.");
        static const std::string colorbar_doc = opts_doc<sextant::ColorbarOptions>(
            "set_colorbar_style(**opts)", "Style of every colorbar in the cell, planes' included.");
        static const std::string camera_doc = opts_doc<sextant::Camera3D>(
            "set_camera(**opts)", "Replace the camera; unnamed fields take their defaults. "
                                  "ax.set_camera(**ax.camera()) round-trips.");
        static const std::string default_camera_doc = opts_doc<sextant::Camera3D>(
            "set_default_camera(**opts)", "The camera a double-click in the window resets to.");

        nb::class_<PyAxes3D> cls(m, "Axes3D", nb::is_weak_referenceable());
        cls
            // --- plotting ------------------------------------------------
            .def("bar3d",
                 [](Self self, PlaneOrientation orient, const Vec& u, const Vec& v, const Grid& heights,
                    const std::optional<Grid>& bottoms, const nb::kwargs& kw) {
                     auto o = options<sextant::Bar3DOptions>("bar3d()", kw);
                     const std::size_t nu = u.a.size(), nv = v.a.size();
                     const auto h = grid_values(heights, nu, nv, "bar3d(): heights");
                     const auto b = bottoms ? grid_values(*bottoms, nu, nv, "bar3d(): bottoms")
                                            : std::span<const double>{};
                     return chain(self, [&](Axes3D& ax) {
                         if (bottoms) ax.bar3d(orient, u.span(), v.span(), h, b, std::move(o));
                         else ax.bar3d(orient, u.span(), v.span(), h, std::move(o));
                     });
                 },
                 "orient"_a, "u"_a, "v"_a, "heights"_a, nb::kw_only(), "bottoms"_a = nb::none(), "opts"_a,
                 bar3d_doc.c_str())
            .def("surface",
                 [](Self self, PlaneOrientation orient, const Vec& u, const Vec& v, const Grid& heights,
                    const nb::kwargs& kw) {
                     auto o = options<sextant::SurfaceOptions>("surface()", kw);
                     const auto h = grid_values(heights, u.a.size(), v.a.size(), "surface(): heights");
                     return chain(self, [&](Axes3D& ax) { ax.surface(orient, u.span(), v.span(), h, std::move(o)); });
                 },
                 "orient"_a, "u"_a, "v"_a, "heights"_a, "opts"_a, surface_doc.c_str())
            .def("surface_tri",
                 [](Self self, const Vec& x, const Vec& y, const Vec& z, const U32& tri,
                    std::optional<PlaneOrientation> orient, const std::optional<Vec>& colors, const nb::kwargs& kw) {
                     if (tri.is_none() == !orient.has_value())
                         throw nb::type_error("surface_tri(): pass exactly one of triangles and orient");
                     auto o = options<sextant::SurfaceTriOptions>("surface_tri()", kw);
                     std::optional<Triangles> t;
                     if (!tri.is_none()) t = triangles(tri, "surface_tri()");
                     return chain(self, [&](Axes3D& ax) {
                         if (t && colors) ax.surface_tri(x.span(), y.span(), z.span(), t->s, colors->span(), std::move(o));
                         else if (t) ax.surface_tri(x.span(), y.span(), z.span(), t->s, std::move(o));
                         else if (colors) ax.surface_tri(x.span(), y.span(), z.span(), *orient, colors->span(), std::move(o));
                         else ax.surface_tri(x.span(), y.span(), z.span(), *orient, std::move(o));
                     });
                 },
                 "x"_a, "y"_a, "z"_a, "triangles"_a.none() = nb::none(), nb::kw_only(),
                 "orient"_a = nb::none(), "colors"_a = nb::none(), "opts"_a, surface_tri_doc.c_str())
            .def("isosurface",
                 [](Self self, const Vec& x, const Vec& y, const Vec& z, const Grid& values, const F64& levels,
                    const nb::kwargs& kw) {
                     auto o = options<sextant::IsosurfaceOptions>("isosurface()", kw);
                     const auto v = volume_values(values, x, y, z, "isosurface(): values");
                     const auto l = iso_levels(levels);
                     return chain(self, [&](Axes3D& ax) {
                         ax.isosurface(x.span(), y.span(), z.span(), v, l, std::move(o));
                     });
                 },
                 "x"_a, "y"_a, "z"_a, "values"_a, "levels"_a, "opts"_a, isosurface_doc.c_str())
            .def("volume",
                 [](Self self, const Vec& x, const Vec& y, const Vec& z, const Grid& values, const nb::kwargs& kw) {
                     auto o = options<sextant::VolumeOptions>("volume()", kw);
                     const auto v = volume_values(values, x, y, z, "volume(): values");
                     return chain(self, [&](Axes3D& ax) {
                         ax.volume(x.span(), y.span(), z.span(), v, std::move(o));
                     });
                 },
                 "x"_a, "y"_a, "z"_a, "values"_a, "opts"_a, volume_doc.c_str())
            .def("isosurface_tet",
                 [](Self self, const Vec& x, const Vec& y, const Vec& z, const Vec& values, const F64& levels,
                    const U32& tets, const nb::kwargs& kw) {
                     auto o = options<sextant::IsosurfaceOptions>("isosurface_tet()", kw);
                     const auto l = iso_levels(levels);
                     std::optional<MeshIndices> t;
                     if (!tets.is_none()) t = tetrahedra(tets, "isosurface_tet()");
                     return chain(self, [&](Axes3D& ax) {
                         if (t) ax.isosurface_tet(x.span(), y.span(), z.span(), values.span(), t->s, l, std::move(o));
                         else ax.isosurface_tet(x.span(), y.span(), z.span(), values.span(), l, std::move(o));
                     });
                 },
                 "x"_a, "y"_a, "z"_a, "values"_a, "levels"_a, "tets"_a.none() = nb::none(), "opts"_a,
                 isosurface_tet_doc.c_str())
            .def("quiver3d",
                 [](Self self, const Vec& x, const Vec& y, const Vec& z, const Vec& u, const Vec& v, const Vec& w,
                    const std::optional<Vec>& c, const nb::kwargs& kw) {
                     auto o = options<sextant::Quiver3DOptions>("quiver3d()", kw);
                     return chain(self, [&](Axes3D& ax) {
                         if (c) ax.quiver3d(x.span(), y.span(), z.span(), u.span(), v.span(), w.span(), c->span(),
                                            std::move(o));
                         else ax.quiver3d(x.span(), y.span(), z.span(), u.span(), v.span(), w.span(), std::move(o));
                     });
                 },
                 "x"_a, "y"_a, "z"_a, "u"_a, "v"_a, "w"_a, "c"_a.none() = nb::none(), "opts"_a,
                 quiver3d_doc.c_str())
            .def("scatter3d",
                 [](Self self, const Vec& x, const Vec& y, const Vec& z, const std::optional<Vec>& colors,
                    const PyErrorBar3D* err, const nb::kwargs& kw) {
                     auto o = options<sextant::Scatter3DOptions>("scatter3d()", kw);
                     const auto e = spans(err);
                     return chain(self, [&](Axes3D& ax) {
                         if (colors && err) ax.scatter3d(x.span(), y.span(), z.span(), colors->span(), e, std::move(o));
                         else if (colors) ax.scatter3d(x.span(), y.span(), z.span(), colors->span(), std::move(o));
                         else if (err) ax.scatter3d(x.span(), y.span(), z.span(), e, std::move(o));
                         else ax.scatter3d(x.span(), y.span(), z.span(), std::move(o));
                     });
                 },
                 "x"_a, "y"_a, "z"_a, nb::kw_only(), "colors"_a = nb::none(), "err"_a.none() = nb::none(),
                 "opts"_a, scatter3d_doc.c_str())
            .def("line3d",
                 [](Self self, const Vec& x, const Vec& y, const Vec& z, const std::optional<Vec>& colors,
                    const PyErrorBar3D* err, const nb::kwargs& kw) {
                     auto o = options<sextant::Line3DOptions>("line3d()", kw);
                     const auto e = spans(err);
                     return chain(self, [&](Axes3D& ax) {
                         if (colors && err) ax.line3d(x.span(), y.span(), z.span(), colors->span(), e, std::move(o));
                         else if (colors) ax.line3d(x.span(), y.span(), z.span(), colors->span(), std::move(o));
                         else if (err) ax.line3d(x.span(), y.span(), z.span(), e, std::move(o));
                         else ax.line3d(x.span(), y.span(), z.span(), std::move(o));
                     });
                 },
                 "x"_a, "y"_a, "z"_a, nb::kw_only(), "colors"_a = nb::none(), "err"_a.none() = nb::none(),
                 "opts"_a, line3d_doc.c_str())

            // --- text ------------------------------------------------------
            .def("text",
                 [](Self self, std::string s, double x, double y, double z, const nb::kwargs& kw) {
                     auto o = options<sextant::TextOptions>("text()", kw);
                     return chain(self, [&](Axes3D& ax) { ax.text(s, x, y, z, std::move(o)); });
                 },
                 "s"_a, "x"_a, "y"_a, "z"_a, "opts"_a, text_doc.c_str())
            .def("text2d",
                 [](Self self, std::string s, double fx, double fy, const nb::kwargs& kw) {
                     auto o = options<sextant::TextOptions>("text2d()", kw);
                     return chain(self, [&](Axes3D& ax) { ax.text2d(s, fx, fy, std::move(o)); });
                 },
                 "s"_a, "fx"_a, "fy"_a, "opts"_a, text2d_doc.c_str())
            .def("annotate",
                 [](Self self, double x, double y, double z, std::string s, double dx, double dy, ArrowArg arrow,
                    const nb::kwargs& kw) {
                     auto o = options<sextant::TextOptions>("annotate()", kw);
                     auto a = options_arg<sextant::ArrowOptions>(arrow, "annotate()", "arrow");
                     return chain(self, [&](Axes3D& ax) { ax.annotate(x, y, z, s, dx, dy, std::move(o), std::move(a)); });
                 },
                 "x"_a, "y"_a, "z"_a, "s"_a, "dx"_a, "dy"_a, nb::kw_only(), "arrow"_a.none() = nb::none(), "opts"_a,
                 annotate_doc.c_str())

            // --- planes ----------------------------------------------------
            .def("plane",
                 [](PyAxes3D& a, PlaneOrientation orient, double offset, const nb::kwargs& kw) {
                     auto o = options<sextant::Plane2DOptions>("plane()", kw);
                     auto p = read(a, [&](Axes3D& ax) { return ax.plane(orient, offset, o); });
                     return wrap<PyPlane>(a.st, std::move(p));
                 },
                 "orient"_a, "offset"_a = 0.0, "opts"_a, plane_doc.c_str())
            .def("plane_count", [](PyAxes3D& a) { return read(a, [](Axes3D& ax) { return ax.plane_count(); }); })
            .def("plane_at",
                 [](PyAxes3D& a, std::int64_t i) {
                     auto p = read(a, [&](Axes3D& ax) { return ax.plane_at(index(i, ax.plane_count())); });
                     return wrap<PyPlane>(a.st, std::move(p));
                 },
                 "i"_a, "The i-th plane plane() made -- the same object.")
            .def("last_plane", [](PyAxes3D& a) { return read(a, [](Axes3D& ax) { return ax.last_plane(); }); },
                 "The id (an int, 0 = none) of the plane the latest plane() call made.")
            .def("remove_plane",
                 [](PyAxes3D& a, std::uint64_t id) { return read(a, [&](Axes3D& ax) { return ax.remove_plane(id); }); },
                 "id"_a,
                 "Take the plane with this id (Plane2D.id()) out of the box: True. The Plane2D you hold\n"
                 "keeps working but is no longer drawn; later planes move down one in plane_at(). An id\n"
                 "that is not one of this axes' planes returns False and sends a message.")
            .def("plane_index",
                 [](PyAxes3D& a, std::uint64_t id) { return read(a, [&](Axes3D& ax) { return ax.plane_index(id); }); },
                 "id"_a, "The i of plane_at(i) for the plane with this id; None if it is not here.")
            .def("last_object", [](PyAxes3D& a) { return read(a, [](Axes3D& ax) { return ax.last_object(); }); },
                 "The id (an int, 0 = none) of the object the latest plotting call made on the axes\n"
                 "itself (a plane's objects are its own: Plane2D.last_object()).")
            .def("remove",
                 [](PyAxes3D& a, std::uint64_t id) { return read(a, [&](Axes3D& ax) { return ax.remove(id); }); },
                 "id"_a,
                 "Take the axes' own object with this id out for good: True. An id that is not here\n"
                 "(removed already, unknown, a plane's object) changes nothing, returns False and sends a\n"
                 "message. Later objects of its kind move down one index; ids stay.")
            .def("find_object",
                 [](PyAxes3D& a, std::uint64_t id) {
                     return read(a, [&](Axes3D& ax) -> std::optional<std::pair<sextant::PickKind, std::size_t>> {
                         const auto loc = ax.find_object(id);
                         if (!loc) return std::nullopt;
                         return std::pair{loc->kind, loc->index};
                     });
                 },
                 "id"_a,
                 "(PickKind, index) of the axes' own object with this id; None if it is not here, was\n"
                 "removed, or is a text.")
            .def("set_zorder", &set_zorder<Axes3D>, "id"_a, "zorder"_a,
                 "Set the integer group of a last_object() or last_plane() id. Higher groups paint\n"
                 "over lower ones; depth decides within each group. Text is ordered separately above\n"
                 "the scene. True; False and a message for a missing id.")
            .def("zorder", [](PyAxes3D& a, std::uint64_t id) { return read(a, [&](Axes3D& ax) { return ax.zorder(id); }); },
                 "id"_a, "The integer group of the object or plane; None and a message for a missing id.")

            // --- decoration ------------------------------------------------
            .def("set_title",
                 [](Self self, std::string text, float fontsize) {
                     return chain(self, [&](Axes3D& ax) { ax.set_title(text, fontsize); });
                 },
                 "text"_a, "fontsize"_a = 18.0f)
            .def("set_xtitle",
                 [](Self self, std::string text, float fontsize) {
                     return chain(self, [&](Axes3D& ax) { ax.set_xtitle(text, fontsize); });
                 },
                 "text"_a, "fontsize"_a = 16.5f)
            .def("set_ytitle",
                 [](Self self, std::string text, float fontsize) {
                     return chain(self, [&](Axes3D& ax) { ax.set_ytitle(text, fontsize); });
                 },
                 "text"_a, "fontsize"_a = 16.5f)
            .def("set_ztitle",
                 [](Self self, std::string text, float fontsize) {
                     return chain(self, [&](Axes3D& ax) { ax.set_ztitle(text, fontsize); });
                 },
                 "text"_a, "fontsize"_a = 16.5f)
            .def("set_xlim",
                 [](Self self, double lo, double hi) { return chain(self, [&](Axes3D& ax) { ax.set_xlim(lo, hi); }); },
                 "lo"_a, "hi"_a)
            .def("set_ylim",
                 [](Self self, double lo, double hi) { return chain(self, [&](Axes3D& ax) { ax.set_ylim(lo, hi); }); },
                 "lo"_a, "hi"_a)
            .def("set_zlim",
                 [](Self self, double lo, double hi) { return chain(self, [&](Axes3D& ax) { ax.set_zlim(lo, hi); }); },
                 "lo"_a, "hi"_a)
            .def("set_xlim_auto", [](Self self) { return chain(self, [](Axes3D& ax) { ax.set_xlim_auto(); }); },
                 "Let x follow the data again.")
            .def("set_ylim_auto", [](Self self) { return chain(self, [](Axes3D& ax) { ax.set_ylim_auto(); }); },
                 "Let y follow the data again.")
            .def("set_zlim_auto", [](Self self) { return chain(self, [](Axes3D& ax) { ax.set_zlim_auto(); }); },
                 "Let z follow the data again.")
            .def("set_xticks",
                 [](Self self, const Vec& positions, std::vector<std::string> labels) {
                     return chain(self, [&](Axes3D& ax) { ax.set_xticks(positions.span(), std::move(labels)); });
                 },
                 "positions"_a, "labels"_a = std::vector<std::string>{})
            .def("set_yticks",
                 [](Self self, const Vec& positions, std::vector<std::string> labels) {
                     return chain(self, [&](Axes3D& ax) { ax.set_yticks(positions.span(), std::move(labels)); });
                 },
                 "positions"_a, "labels"_a = std::vector<std::string>{})
            .def("set_zticks",
                 [](Self self, const Vec& positions, std::vector<std::string> labels) {
                     return chain(self, [&](Axes3D& ax) { ax.set_zticks(positions.span(), std::move(labels)); });
                 },
                 "positions"_a, "labels"_a = std::vector<std::string>{})
            .def("set_xscale",
                 [](Self self, sextant::Scale scale, const nb::kwargs& kw) {
                     auto o = options<sextant::ScaleOptions>("set_xscale()", kw);
                     return chain(self, [&](Axes3D& ax) { ax.set_xscale(scale, o); });
                 },
                 "scale"_a, "opts"_a, xscale3d_doc.c_str())
            .def("set_yscale",
                 [](Self self, sextant::Scale scale, const nb::kwargs& kw) {
                     auto o = options<sextant::ScaleOptions>("set_yscale()", kw);
                     return chain(self, [&](Axes3D& ax) { ax.set_yscale(scale, o); });
                 },
                 "scale"_a, "opts"_a, yscale3d_doc.c_str())
            .def("set_zscale",
                 [](Self self, sextant::Scale scale, const nb::kwargs& kw) {
                     auto o = options<sextant::ScaleOptions>("set_zscale()", kw);
                     return chain(self, [&](Axes3D& ax) { ax.set_zscale(scale, o); });
                 },
                 "scale"_a, "opts"_a, zscale3d_doc.c_str())
            .def("set_xtick_format",
                 [](Self self, std::string fmt) { return chain(self, [&](Axes3D& ax) { ax.set_xtick_format(fmt); }); },
                 "fmt"_a,
                 "printf's format for one double, used for every x tick label, as\n"
                 "Axes.set_xtick_format(): exactly one %f, %F, %e, %E, %g or %G plus any %% and text\n"
                 "('%.1f', '%.0e'); on a log axis it replaces the power labels. ValueError otherwise.\n"
                 "'' restores the default.")
            .def("set_ytick_format",
                 [](Self self, std::string fmt) { return chain(self, [&](Axes3D& ax) { ax.set_ytick_format(fmt); }); },
                 "fmt"_a, "set_xtick_format() for the y axis.")
            .def("set_ztick_format",
                 [](Self self, std::string fmt) { return chain(self, [&](Axes3D& ax) { ax.set_ztick_format(fmt); }); },
                 "fmt"_a, "set_xtick_format() for the z axis.")
            .def("grid",
                 [](Self self, bool enable, const nb::kwargs& kw) {
                     auto o = options<sextant::GridOptions>("grid()", kw);
                     return chain(self, [&](Axes3D& ax) { ax.grid(enable, o); });
                 },
                 "enable"_a = true, "opts"_a, grid_doc.c_str())
            .def("set_axes_style",
                 [](Self self, const nb::kwargs& kw) {
                     auto o = axes_style_options(kw);
                     return chain(self, [&](Axes3D& ax) { ax.set_axes_style(std::move(o)); });
                 },
                 "opts"_a, style_doc.c_str())
            .def("set_box_style",
                 [](Self self, nb::kwargs kw) {
                     // 1.4.0's panes= (Box3DStyle::panes before sextant 1.4.1): all three panes,
                     // under any pane_* given; removed in 1.5.0.
                     std::optional<bool> panes;
                     if (kw.contains("panes")) {
                         if (PyErr_WarnEx(PyExc_DeprecationWarning,
                                          "set_box_style(panes=) is deprecated: use pane_xy, pane_yz and "
                                          "pane_zx (removed in 1.5.0)",
                                          1) < 0)
                             throw nb::python_error();
                         bool on = false;
                         if (!nb::try_cast<bool>(kw["panes"], on))
                             throw nb::type_error(("set_box_style(): bad value for 'panes': " +
                                                   std::string(nb::repr(kw["panes"]).c_str()) +
                                                   " (expected bool)")
                                                      .c_str());
                         panes = on;
                         nb::del(kw["panes"]);
                     }
                     sextant::Box3DStyle init;
                     if (panes) init.pane_xy = init.pane_yz = init.pane_zx = *panes;
                     auto o = options<sextant::Box3DStyle>("set_box_style()", kw, init);
                     return chain(self, [&](Axes3D& ax) { ax.set_box_style(o); });
                 },
                 "opts"_a, box_doc.c_str())
            .def("set_aspect",
                 [](Self self, sextant::Aspect3D aspect) {
                     return chain(self, [&](Axes3D& ax) { ax.set_aspect(aspect); });
                 },
                 "aspect"_a,
                 "How the box is sized, as matplotlib's 3D set_aspect(): 'auto' (the box aspect),\n"
                 "'equal' (one unit as long on every axis, from the limit spans; decades on a log\n"
                 "axis), or 'equalxy', 'equalxz', 'equalyz' (the named pair only). The limits never\n"
                 "change. set_box_aspect() and cla() return to 'auto'.")
            .def("set_xaxis_visible",
                 [](Self self, bool on) { return chain(self, [&](Axes3D& ax) { ax.set_xaxis_visible(on); }); },
                 "on"_a = true,
                 "Draw the x axis or not: off hides its axis line, tick marks and labels, title and its\n"
                 "grid lines on both panes it lies in. The panes and the box margin stay. cla() turns\n"
                 "every axis back on.")
            .def("set_yaxis_visible",
                 [](Self self, bool on) { return chain(self, [&](Axes3D& ax) { ax.set_yaxis_visible(on); }); },
                 "on"_a = true, "set_xaxis_visible() for the y axis.")
            .def("set_zaxis_visible",
                 [](Self self, bool on) { return chain(self, [&](Axes3D& ax) { ax.set_zaxis_visible(on); }); },
                 "on"_a = true, "set_xaxis_visible() for the z axis.")
            .def("set_axis_visible",
                 [](Self self, bool on) { return chain(self, [&](Axes3D& ax) { ax.set_axis_visible(on); }); },
                 "on"_a = true,
                 "Every axis and every pane at once, as matplotlib's set_axis_off()/set_axis_on().")
            .def("set_box_visible",
                 [](Self self, bool on) { return chain(self, [&](Axes3D& ax) { ax.set_box_visible(on); }); },
                 "on"_a = true, "Draw the three back panes or not (their fill and edges; grid lines stay).")
            .def("set_box_visible",
                 [](Self self, sextant::PlaneOrientation pane, bool on) {
                     return chain(self, [&](Axes3D& ax) { ax.set_box_visible(pane, on); });
                 },
                 "pane"_a, "on"_a, "The one pane spanning `pane`'s two axes ('xy' lies across z).")
            .def("set_box_aspect",
                 [](Self self, sextant::BoxAspect aspect) {
                     return chain(self, [&](Axes3D& ax) { ax.set_box_aspect(aspect); });
                 },
                 "aspect"_a, "Box side lengths as an (x, y, z) tuple; (1, 1, 1) is a cube.")
            .def("legend",
                 [](Self self, const nb::kwargs& kw) {
                     auto o = options<sextant::LegendOptions>("legend()", kw);
                     return chain(self, [&](Axes3D& ax) { ax.legend(std::move(o)); });
                 },
                 "opts"_a, legend_doc.c_str())
            .def("set_colorbar_style",
                 [](Self self, const nb::kwargs& kw) {
                     auto o = options<sextant::ColorbarOptions>("set_colorbar_style()", kw);
                     return chain(self, [&](Axes3D& ax) { ax.set_colorbar_style(std::move(o)); });
                 },
                 "opts"_a, colorbar_doc.c_str())
            .def("set_color_cycle",
                 [](Self self, std::vector<sextant::Color> colors) {
                     return chain(self, [&](Axes3D& ax) { ax.set_color_cycle(std::move(colors)); });
                 },
                 "colors"_a,
                 "The colors an unset `color` takes in turn: bar3d(), surface(), surface_tri(),\n"
                 "isosurface(), isosurface_tet(), scatter3d(), line3d() and the 2D calls on this\n"
                 "axes' planes, which share it. A colormapped object takes the next color without\n"
                 "advancing. Restarts from the first; [] restores the default, matplotlib's tab10.")

            // --- camera ----------------------------------------------------
            .def("set_view",
                 [](Self self, double azimuth, double elevation) {
                     return chain(self, [&](Axes3D& ax) { ax.set_view(azimuth, elevation); });
                 },
                 "azimuth"_a, "elevation"_a, "Degrees; elevation is clamped to +-89.")
            .def("set_camera",
                 [](Self self, const nb::kwargs& kw) {
                     auto c = options<sextant::Camera3D>("set_camera()", kw);
                     return chain(self, [&](Axes3D& ax) { ax.set_camera(c); });
                 },
                 "opts"_a, camera_doc.c_str())
            .def("camera",
                 [](PyAxes3D& a) { return camera_dict(read(a, [](Axes3D& ax) { return ax.camera(); })); },
                 "The camera as a dict: azimuth, elevation, target (x, y, z), zoom, projection, fov.")
            .def("set_projection",
                 [](Self self, sextant::Projection mode) {
                     return chain(self, [&](Axes3D& ax) { ax.set_projection(mode); });
                 },
                 "mode"_a, "'orthographic' or 'perspective'.")
            .def("set_fov",
                 [](Self self, double degrees) { return chain(self, [&](Axes3D& ax) { ax.set_fov(degrees); }); },
                 "degrees"_a, "Perspective field of view, clamped to [5, 120].")
            .def("set_default_camera",
                 [](Self self, const nb::kwargs& kw) {
                     auto c = options<sextant::Camera3D>("set_default_camera()", kw);
                     return chain(self, [&](Axes3D& ax) { ax.set_default_camera(c); });
                 },
                 "opts"_a, default_camera_doc.c_str())
            .def("cla", [](Self self) { return chain(self, [](Axes3D& ax) { ax.cla(); }); })

            // --- read-back -------------------------------------------------
            .def("title", [](PyAxes3D& a) { return read(a, [](Axes3D& ax) { return ax.title(); }); })
            .def("xtitle", [](PyAxes3D& a) { return read(a, [](Axes3D& ax) { return ax.xtitle(); }); })
            .def("ytitle", [](PyAxes3D& a) { return read(a, [](Axes3D& ax) { return ax.ytitle(); }); })
            .def("ztitle", [](PyAxes3D& a) { return read(a, [](Axes3D& ax) { return ax.ztitle(); }); })
            .def("xlim", [](PyAxes3D& a) { return read(a, [](Axes3D& ax) { return ax.xlim(); }); })
            .def("ylim", [](PyAxes3D& a) { return read(a, [](Axes3D& ax) { return ax.ylim(); }); })
            .def("zlim", [](PyAxes3D& a) { return read(a, [](Axes3D& ax) { return ax.zlim(); }); })
            .def("xscale", [](PyAxes3D& a) { return read(a, [](Axes3D& ax) { return ax.xscale(); }); })
            .def("yscale", [](PyAxes3D& a) { return read(a, [](Axes3D& ax) { return ax.yscale(); }); })
            .def("zscale", [](PyAxes3D& a) { return read(a, [](Axes3D& ax) { return ax.zscale(); }); })
            .def("aspect", [](PyAxes3D& a) { return read(a, [](Axes3D& ax) { return ax.aspect(); }); })
            .def("xaxis_visible", [](PyAxes3D& a) { return read(a, [](Axes3D& ax) { return ax.xaxis_visible(); }); })
            .def("yaxis_visible", [](PyAxes3D& a) { return read(a, [](Axes3D& ax) { return ax.yaxis_visible(); }); })
            .def("zaxis_visible", [](PyAxes3D& a) { return read(a, [](Axes3D& ax) { return ax.zaxis_visible(); }); })
            .def("axis_visible", [](PyAxes3D& a) { return read(a, [](Axes3D& ax) { return ax.axis_visible(); }); },
                 "True while every axis and every pane is on.")
            .def("box_visible",
                 [](PyAxes3D& a, sextant::PlaneOrientation pane) {
                     return read(a, [&](Axes3D& ax) { return ax.box_visible(pane); });
                 },
                 "pane"_a)
            .def("bar3d_count", [](PyAxes3D& a) { return read(a, [](Axes3D& ax) { return ax.bar3d_count(); }); })
            .def("surface_count", [](PyAxes3D& a) { return read(a, [](Axes3D& ax) { return ax.surface_count(); }); })
            .def("surface_tri_count",
                 [](PyAxes3D& a) { return read(a, [](Axes3D& ax) { return ax.surface_tri_count(); }); })
            .def("isosurface_count",
                 [](PyAxes3D& a) { return read(a, [](Axes3D& ax) { return ax.isosurface_count(); }); })
            .def("volume_count", [](PyAxes3D& a) { return read(a, [](Axes3D& ax) { return ax.volume_count(); }); })
            .def("isosurface_tet_count",
                 [](PyAxes3D& a) { return read(a, [](Axes3D& ax) { return ax.isosurface_tet_count(); }); })
            .def("quiver3d_count",
                 [](PyAxes3D& a) { return read(a, [](Axes3D& ax) { return ax.quiver3d_count(); }); })
            .def("quiver3d_data",
                 [](PyAxes3D& a, std::int64_t i) {
                     return to_python(
                         read(a, [&](Axes3D& ax) { return ax.quiver3d_data(index(i, ax.quiver3d_count())); }));
                 },
                 "i"_a)
            .def("scatter3d_count",
                 [](PyAxes3D& a) { return read(a, [](Axes3D& ax) { return ax.scatter3d_count(); }); })
            .def("line3d_count", [](PyAxes3D& a) { return read(a, [](Axes3D& ax) { return ax.line3d_count(); }); })
            .def("text_count", [](PyAxes3D& a) { return read(a, [](Axes3D& ax) { return ax.text_count(); }); })
            .def("text_data",
                 [](PyAxes3D& a, std::int64_t i) {
                     return read(a, [&](Axes3D& ax) { return ax.text_data(index(i, ax.text_count())); });
                 },
                 "i"_a, "text(), text2d() and annotate() alike.")
            .def("bar3d_data",
                 [](PyAxes3D& a, std::int64_t i) {
                     return to_python(read(a, [&](Axes3D& ax) { return ax.bar3d_data(index(i, ax.bar3d_count())); }));
                 },
                 "i"_a)
            .def("surface_data",
                 [](PyAxes3D& a, std::int64_t i) {
                     return to_python(
                         read(a, [&](Axes3D& ax) { return ax.surface_data(index(i, ax.surface_count())); }));
                 },
                 "i"_a)
            .def("surface_tri_data",
                 [](PyAxes3D& a, std::int64_t i) {
                     return to_python(
                         read(a, [&](Axes3D& ax) { return ax.surface_tri_data(index(i, ax.surface_tri_count())); }));
                 },
                 "i"_a)
            .def("isosurface_data",
                 [](PyAxes3D& a, std::int64_t i) {
                     return to_python(read(a, [&](Axes3D& ax) {
                         return ax.isosurface_data(index(i, ax.isosurface_count()));
                     }));
                 },
                 "i"_a)
            .def("volume_data",
                 [](PyAxes3D& a, std::int64_t i) {
                     return to_python(read(a, [&](Axes3D& ax) { return ax.volume_data(index(i, ax.volume_count())); }));
                 },
                 "i"_a)
            .def("isosurface_tet_data",
                 [](PyAxes3D& a, std::int64_t i) {
                     return to_python(read(a, [&](Axes3D& ax) {
                         return ax.isosurface_tet_data(index(i, ax.isosurface_tet_count()));
                     }));
                 },
                 "i"_a)
            .def("scatter3d_data",
                 [](PyAxes3D& a, std::int64_t i) {
                     return to_python(
                         read(a, [&](Axes3D& ax) { return ax.scatter3d_data(index(i, ax.scatter3d_count())); }));
                 },
                 "i"_a)
            .def("line3d_data",
                 [](PyAxes3D& a, std::int64_t i) {
                     return to_python(read(a, [&](Axes3D& ax) { return ax.line3d_data(index(i, ax.line3d_count())); }));
                 },
                 "i"_a)

            // --- updating plotted data ------------------------------------
            .def("set_bar3d_data",
                 [](Self self, std::int64_t i, const PyBar3DData d) {
                     const auto u = as_array<1>(d.u, "Bar3DData.u"), v = as_array<1>(d.v, "Bar3DData.v");
                     const auto hg = as_grid(d.heights, "Bar3DData.heights");
                     const auto h = grid_values(hg, u.a.size(), v.a.size(), "Bar3DData.heights");
                     std::optional<Grid> bg;
                     if (!d.bottoms.is_none()) bg = as_grid(d.bottoms, "Bar3DData.bottoms");
                     const auto b = bg ? grid_values(*bg, u.a.size(), v.a.size(), "Bar3DData.bottoms")
                                       : std::span<const double>{};
                     return chain(self, [&](Axes3D& ax) {
                         const std::size_t k = index(i, ax.bar3d_count());
                         if (bg) ax.set_bar3d_data(k, d.orient, u.span(), v.span(), h, b);
                         else ax.set_bar3d_data(k, d.orient, u.span(), v.span(), h);
                     });
                 },
                 "i"_a, "data"_a)
            .def("set_bar3d_data",
                 [](Self self, std::int64_t i, PlaneOrientation orient, const Vec& u, const Vec& v,
                    const Grid& heights, const std::optional<Grid>& bottoms) {
                     const auto h = grid_values(heights, u.a.size(), v.a.size(), "set_bar3d_data(): heights");
                     const auto b = bottoms ? grid_values(*bottoms, u.a.size(), v.a.size(), "set_bar3d_data(): bottoms")
                                            : std::span<const double>{};
                     return chain(self, [&](Axes3D& ax) {
                         const std::size_t k = index(i, ax.bar3d_count());
                         if (bottoms) ax.set_bar3d_data(k, orient, u.span(), v.span(), h, b);
                         else ax.set_bar3d_data(k, orient, u.span(), v.span(), h);
                     });
                 },
                 "i"_a, "orient"_a, "u"_a, "v"_a, "heights"_a, "bottoms"_a = nb::none())
            .def("set_surface_data",
                 [](Self self, std::int64_t i, const PySurfaceData d) {
                     const auto u = as_array<1>(d.u, "SurfaceData.u"), v = as_array<1>(d.v, "SurfaceData.v");
                     const auto hg = as_grid(d.heights, "SurfaceData.heights");
                     const auto h = grid_values(hg, u.a.size(), v.a.size(), "SurfaceData.heights");
                     return chain(self, [&](Axes3D& ax) {
                         ax.set_surface_data(index(i, ax.surface_count()), d.orient, u.span(), v.span(), h);
                     });
                 },
                 "i"_a, "data"_a)
            .def("set_surface_data",
                 [](Self self, std::int64_t i, PlaneOrientation orient, const Vec& u, const Vec& v,
                    const Grid& heights) {
                     const auto h = grid_values(heights, u.a.size(), v.a.size(), "set_surface_data(): heights");
                     return chain(self, [&](Axes3D& ax) {
                         ax.set_surface_data(index(i, ax.surface_count()), orient, u.span(), v.span(), h);
                     });
                 },
                 "i"_a, "orient"_a, "u"_a, "v"_a, "heights"_a)
            .def("set_surface_tri_data",
                 [](Self self, std::int64_t i, const PySurfaceTriData d) {
                     const auto x = as_array<1>(d.x, "SurfaceTriData.x"), y = as_array<1>(d.y, "SurfaceTriData.y"),
                                z = as_array<1>(d.z, "SurfaceTriData.z");
                     const auto t = triangles(d.tri, "SurfaceTriData.tri");
                     std::optional<Vec> c;
                     if (!d.colors.is_none()) c = as_array<1>(d.colors, "SurfaceTriData.colors");
                     return chain(self, [&](Axes3D& ax) {
                         const std::size_t k = index(i, ax.surface_tri_count());
                         if (c) ax.set_surface_tri_data(k, x.span(), y.span(), z.span(), t.s, c->span());
                         else ax.set_surface_tri_data(k, x.span(), y.span(), z.span(), t.s);
                     });
                 },
                 "i"_a, "data"_a)
            .def("set_surface_tri_data",
                 [](Self self, std::int64_t i, const Vec& x, const Vec& y, const Vec& z, PlaneOrientation orient,
                    const std::optional<Vec>& colors) {
                     return chain(self, [&](Axes3D& ax) {
                         const std::size_t k = index(i, ax.surface_tri_count());
                         if (colors) ax.set_surface_tri_data(k, x.span(), y.span(), z.span(), orient, colors->span());
                         else ax.set_surface_tri_data(k, x.span(), y.span(), z.span(), orient);
                     });
                 },
                 "i"_a, "x"_a, "y"_a, "z"_a, "orient"_a, "colors"_a = nb::none(),
                 "Replace the vertices without triangles, as surface_tri() with `orient`: the triangles\n"
                 "are kept while the two coordinates orient projects onto are unchanged (only the heights\n"
                 "moved), else the points are triangulated again in that plane.")
            .def("set_surface_tri_data",
                 [](Self self, std::int64_t i, const Vec& x, const Vec& y, const Vec& z, const U32& tri,
                    const std::optional<Vec>& colors) {
                     const auto t = triangles(tri, "set_surface_tri_data()");
                     return chain(self, [&](Axes3D& ax) {
                         const std::size_t k = index(i, ax.surface_tri_count());
                         if (colors) ax.set_surface_tri_data(k, x.span(), y.span(), z.span(), t.s, colors->span());
                         else ax.set_surface_tri_data(k, x.span(), y.span(), z.span(), t.s);
                     });
                 },
                 "i"_a, "x"_a, "y"_a, "z"_a, "triangles"_a, "colors"_a = nb::none())
            .def("set_isosurface_data",
                 [](Self self, std::int64_t i, const PyIsosurfaceData d) {
                     const auto x = as_array<1>(d.x, "IsosurfaceData.x"), y = as_array<1>(d.y, "IsosurfaceData.y"),
                                z = as_array<1>(d.z, "IsosurfaceData.z");
                     const auto g = as_grid(d.values, "IsosurfaceData.values");
                     const auto v = volume_values(g, x, y, z, "IsosurfaceData.values");
                     const sextant::IsosurfaceData data{copied(x.span()), copied(y.span()), copied(z.span()),
                                                        copied(v), iso_levels(d.levels)};
                     return chain(self, [&](Axes3D& ax) {
                         ax.set_isosurface_data(index(i, ax.isosurface_count()), data);
                     });
                 },
                 "i"_a, "data"_a, "Replace the field and its levels.")
            .def("set_isosurface_data",
                 [](Self self, std::int64_t i, const Vec& x, const Vec& y, const Vec& z, const Grid& values) {
                     const auto v = volume_values(values, x, y, z, "set_isosurface_data(): values");
                     return chain(self, [&](Axes3D& ax) {
                         ax.set_isosurface_data(index(i, ax.isosurface_count()), x.span(), y.span(), z.span(), v);
                     });
                 },
                 "i"_a, "x"_a, "y"_a, "z"_a, "values"_a, "Replace the field, keeping the levels.")
            .def("set_isosurface_levels",
                 [](Self self, std::int64_t i, const F64& levels) {
                     const auto l = iso_levels(levels);
                     return chain(self, [&](Axes3D& ax) { ax.set_isosurface_levels(index(i, ax.isosurface_count()), l); });
                 },
                 "i"_a, "levels"_a, "Replace the levels (a number or a 1-D sequence), keeping the field.")
            .def("set_volume_data",
                 [](Self self, std::int64_t i, const PyVolumeData d) {
                     const auto x = as_array<1>(d.x, "VolumeData.x"), y = as_array<1>(d.y, "VolumeData.y"),
                                z = as_array<1>(d.z, "VolumeData.z");
                     const auto g = as_grid(d.values, "VolumeData.values");
                     const auto v = volume_values(g, x, y, z, "VolumeData.values");
                     const sextant::VolumeData data{copied(x.span()), copied(y.span()), copied(z.span()), copied(v)};
                     return chain(self, [&](Axes3D& ax) { ax.set_volume_data(index(i, ax.volume_count()), data); });
                 },
                 "i"_a, "data"_a, "Replace the grid and its values.")
            .def("set_volume_data",
                 [](Self self, std::int64_t i, const Grid& values) {
                     if (values.ndim() != 1 && values.ndim() != 3)
                         throw nb::value_error("set_volume_data(): values must be 1-D or (len(x), len(y), len(z))");
                     const auto v = values.span();
                     return chain(self, [&](Axes3D& ax) {
                         const auto j = index(i, ax.volume_count());
                         // Only a shaped input needs the current grid. Check and replace under one lock.
                         if (values.ndim() == 3) {
                             const auto d = ax.volume_data(j);
                             check_volume_shape(values, d.x.size(), d.y.size(), d.z.size(), "set_volume_data(): values");
                         }
                         ax.set_volume_data(j, v);
                     });
                 },
                 "i"_a, "values"_a, "Replace only the values, flat or shaped like the current grid.")
            .def("set_isosurface_tet_data",
                 [](Self self, std::int64_t i, const PyIsosurfaceTetData d) {
                     const sextant::IsosurfaceTetData data{
                         copied(as_array<1>(d.x, "IsosurfaceTetData.x").span()),
                         copied(as_array<1>(d.y, "IsosurfaceTetData.y").span()),
                         copied(as_array<1>(d.z, "IsosurfaceTetData.z").span()),
                         copied(as_array<1>(d.values, "IsosurfaceTetData.values").span()),
                         copied(tetrahedra(d.tets, "IsosurfaceTetData.tets").s), iso_levels(d.levels)};
                     return chain(self, [&](Axes3D& ax) {
                         ax.set_isosurface_tet_data(index(i, ax.isosurface_tet_count()), data);
                     });
                 },
                 "i"_a, "data"_a, "Replace the points, values, tetrahedra and levels.")
            .def("set_isosurface_tet_data",
                 [](Self self, std::int64_t i, const Vec& x, const Vec& y, const Vec& z, const Vec& values) {
                     return chain(self, [&](Axes3D& ax) {
                         ax.set_isosurface_tet_data(index(i, ax.isosurface_tet_count()), x.span(), y.span(),
                                                    z.span(), values.span());
                     });
                 },
                 "i"_a, "x"_a, "y"_a, "z"_a, "values"_a,
                 "Keep the levels and, if the point count stays the same, the tetrahedra. A new count runs Delaunay.")
            .def("set_isosurface_tet_levels",
                 [](Self self, std::int64_t i, const F64& levels) {
                     const auto l = iso_levels(levels);
                     return chain(self, [&](Axes3D& ax) {
                         ax.set_isosurface_tet_levels(index(i, ax.isosurface_tet_count()), l);
                     });
                 },
                 "i"_a, "levels"_a, "Replace the levels (a number or a 1-D sequence), keeping the field and mesh.")
            .def("set_quiver3d_data",
                 [](Self self, std::int64_t i, const PyQuiver3DData d) {
                     const sextant::Quiver3DData cd = d.to_cpp();
                     return chain(self, [&](Axes3D& ax) { ax.set_quiver3d_data(index(i, ax.quiver3d_count()), cd); });
                 },
                 "i"_a, "data"_a)
            .def("set_quiver3d_data",
                 [](Self self, std::int64_t i, const Vec& x, const Vec& y, const Vec& z, const Vec& u, const Vec& v,
                    const Vec& w) {
                     return chain(self, [&](Axes3D& ax) {
                         ax.set_quiver3d_data(index(i, ax.quiver3d_count()), x.span(), y.span(), z.span(), u.span(),
                                              v.span(), w.span());
                     });
                 },
                 "i"_a, "x"_a, "y"_a, "z"_a, "u"_a, "v"_a, "w"_a, "Replace the arrows, keeping c (the count must hold).")
            .def("set_scatter3d_data",
                 [](Self self, std::int64_t i, const PyScatter3DData d, const PyErrorBar3D* err) {
                     const sextant::Scatter3DData cd = d.to_cpp();
                     return chain(self, [&](Axes3D& ax) {
                         const std::size_t k = index(i, ax.scatter3d_count());
                         if (err) ax.set_scatter3d_data(k, cd, err->spans());
                         else ax.set_scatter3d_data(k, cd);
                     });
                 },
                 "i"_a, "data"_a, nb::kw_only(), "err"_a.none() = nb::none(), set_data_err_doc)
            .def("set_scatter3d_data",
                 [](Self self, std::int64_t i, const Vec& x, const Vec& y, const Vec& z,
                    const std::optional<Vec>& colors) {
                     return chain(self, [&](Axes3D& ax) {
                         const std::size_t k = index(i, ax.scatter3d_count());
                         if (colors) ax.set_scatter3d_data(k, x.span(), y.span(), z.span(), colors->span());
                         else ax.set_scatter3d_data(k, x.span(), y.span(), z.span());
                     });
                 },
                 "i"_a, "x"_a, "y"_a, "z"_a, "colors"_a = nb::none())
            .def("set_line3d_data",
                 [](Self self, std::int64_t i, const PyLine3DData d, const PyErrorBar3D* err) {
                     const auto x = as_array<1>(d.x, "Line3DData.x"), y = as_array<1>(d.y, "Line3DData.y"),
                                z = as_array<1>(d.z, "Line3DData.z");
                     std::optional<Vec> c;
                     if (!d.colors.is_none()) c = as_array<1>(d.colors, "Line3DData.colors");
                     return chain(self, [&](Axes3D& ax) {
                         const std::size_t k = index(i, ax.line3d_count());
                         if (err) {
                             auto v = [](const Vec& a) { return std::vector<double>(a.span().begin(), a.span().end()); };
                             ax.set_line3d_data(k, sextant::Line3DData{v(x), v(y), v(z), c ? v(*c) : std::vector<double>{}},
                                                err->spans());
                         } else if (c) ax.set_line3d_data(k, x.span(), y.span(), z.span(), c->span());
                         else ax.set_line3d_data(k, x.span(), y.span(), z.span());
                     });
                 },
                 "i"_a, "data"_a, nb::kw_only(), "err"_a.none() = nb::none(), set_data_err_doc)
            .def("set_line3d_data",
                 [](Self self, std::int64_t i, const Vec& x, const Vec& y, const Vec& z,
                    const std::optional<Vec>& colors) {
                     return chain(self, [&](Axes3D& ax) {
                         const std::size_t k = index(i, ax.line3d_count());
                         if (colors) ax.set_line3d_data(k, x.span(), y.span(), z.span(), colors->span());
                         else ax.set_line3d_data(k, x.span(), y.span(), z.span());
                     });
                 },
                 "i"_a, "x"_a, "y"_a, "z"_a, "colors"_a = nb::none())
            .def("scatter3d_errorbar",
                 [](PyAxes3D& a, std::int64_t i) {
                     return to_python(read(a, [&](Axes3D& ax) { return ax.scatter3d_errorbar(index(i, ax.scatter3d_count())); }));
                 },
                 "i"_a, errorbar_doc)
            .def("set_scatter3d_errorbar",
                 [](Self self, std::int64_t i, const PyErrorBar3D* err) {
                     return chain(self, [&](Axes3D& ax) { ax.set_scatter3d_errorbar(index(i, ax.scatter3d_count()), spans(err)); });
                 },
                 "i"_a, "err"_a.none(), set_errorbar_doc)
            .def("line3d_errorbar",
                 [](PyAxes3D& a, std::int64_t i) {
                     return to_python(read(a, [&](Axes3D& ax) { return ax.line3d_errorbar(index(i, ax.line3d_count())); }));
                 },
                 "i"_a, errorbar_doc)
            .def("set_line3d_errorbar",
                 [](Self self, std::int64_t i, const PyErrorBar3D* err) {
                     return chain(self, [&](Axes3D& ax) { ax.set_line3d_errorbar(index(i, ax.line3d_count()), spans(err)); });
                 },
                 "i"_a, "err"_a.none(), set_errorbar_doc)
            .def("surface_options",
                 [](PyAxes3D& a, std::int64_t i) {
                     return to_dict(read(a, [&](Axes3D& ax) { return ax.surface_options(index(i, ax.surface_count())); }));
                 },
                 "i"_a, options_doc)
            .def("set_surface_options",
                 option_setter("set_surface_options()", &Axes3D::surface_count,
                               &Axes3D::surface_options, &Axes3D::set_surface_options),
                 "i"_a, "opts"_a, opts_doc<sextant::SurfaceOptions>("set_surface_options(i, **opts)", set_options_text).c_str())
            .def("surface_tri_options",
                 [](PyAxes3D& a, std::int64_t i) {
                     return to_dict(read(a, [&](Axes3D& ax) { return ax.surface_tri_options(index(i, ax.surface_tri_count())); }));
                 },
                 "i"_a, options_doc)
            .def("set_surface_tri_options",
                 option_setter("set_surface_tri_options()", &Axes3D::surface_tri_count,
                               &Axes3D::surface_tri_options, &Axes3D::set_surface_tri_options),
                 "i"_a, "opts"_a, opts_doc<sextant::SurfaceTriOptions>("set_surface_tri_options(i, **opts)", set_options_text).c_str())
            .def("isosurface_options",
                 [](PyAxes3D& a, std::int64_t i) {
                     return to_dict(read(a, [&](Axes3D& ax) {
                         return ax.isosurface_options(index(i, ax.isosurface_count()));
                     }));
                 },
                 "i"_a, options_doc)
            .def("set_isosurface_options",
                 option_setter("set_isosurface_options()", &Axes3D::isosurface_count,
                               &Axes3D::isosurface_options, &Axes3D::set_isosurface_options),
                 "i"_a, "opts"_a, opts_doc<sextant::IsosurfaceOptions>("set_isosurface_options(i, **opts)", set_options_text).c_str())
            .def("volume_options",
                 [](PyAxes3D& a, std::int64_t i) {
                     return to_dict(read(a, [&](Axes3D& ax) { return ax.volume_options(index(i, ax.volume_count())); }));
                 },
                 "i"_a, "The volume's keyword options. opacity is a list of (value, alpha) pairs.")
            .def("set_volume_options",
                 option_setter("set_volume_options()", &Axes3D::volume_count,
                               &Axes3D::volume_options, &Axes3D::set_volume_options),
                 "i"_a, "opts"_a, opts_doc<sextant::VolumeOptions>("set_volume_options(i, **opts)", set_options_text).c_str())
            .def("isosurface_tet_options",
                 [](PyAxes3D& a, std::int64_t i) {
                     return to_dict(read(a, [&](Axes3D& ax) {
                         return ax.isosurface_tet_options(index(i, ax.isosurface_tet_count()));
                     }));
                 },
                 "i"_a, options_doc)
            .def("set_isosurface_tet_options",
                 option_setter("set_isosurface_tet_options()", &Axes3D::isosurface_tet_count,
                               &Axes3D::isosurface_tet_options, &Axes3D::set_isosurface_tet_options),
                 "i"_a, "opts"_a, opts_doc<sextant::IsosurfaceOptions>("set_isosurface_tet_options(i, **opts)", set_options_text).c_str())
            .def("scatter3d_options",
                 [](PyAxes3D& a, std::int64_t i) {
                     return to_dict(read(a, [&](Axes3D& ax) { return ax.scatter3d_options(index(i, ax.scatter3d_count())); }));
                 },
                 "i"_a, options_doc)
            .def("set_scatter3d_options",
                 option_setter("set_scatter3d_options()", &Axes3D::scatter3d_count,
                               &Axes3D::scatter3d_options, &Axes3D::set_scatter3d_options),
                 "i"_a, "opts"_a, opts_doc<sextant::Scatter3DOptions>("set_scatter3d_options(i, **opts)", set_options_text).c_str())
            .def("line3d_options",
                 [](PyAxes3D& a, std::int64_t i) {
                     return to_dict(read(a, [&](Axes3D& ax) { return ax.line3d_options(index(i, ax.line3d_count())); }));
                 },
                 "i"_a, options_doc)
            .def("set_line3d_options",
                 option_setter("set_line3d_options()", &Axes3D::line3d_count,
                               &Axes3D::line3d_options, &Axes3D::set_line3d_options),
                 "i"_a, "opts"_a, opts_doc<sextant::Line3DOptions>("set_line3d_options(i, **opts)", set_options_text).c_str())
            .def("set_text_data",
                 [](Self self, std::int64_t i, const PyText3DData d) {
                     return chain(self, [&](Axes3D& ax) { ax.set_text_data(index(i, ax.text_count()), d); });
                 },
                 "i"_a, "data"_a,
                 "Replace text i's string and placement, which may turn it into any of the three\n"
                 "calls' kinds. ValueError for arrow with in_frame.")
            .def("set_text_data",
                 [](Self self, std::int64_t i, std::string s, double x, double y, double z) {
                     return chain(self, [&](Axes3D& ax) { ax.set_text_data(index(i, ax.text_count()), s, x, y, z); });
                 },
                 "i"_a, "s"_a, "x"_a, "y"_a, "z"_a = 0.0,
                 "The string and (x, y, z) only: a text2d() reads x, y as fractions and ignores z;\n"
                 "an annotate() keeps its offset.");
        bind_visible(cls, "set_bar3d_visible", "bar3d_visible", &Axes3D::bar3d_count, &Axes3D::set_bar3d_visible,
                     &Axes3D::bar3d_visible);
        bind_visible(cls, "set_surface_visible", "surface_visible", &Axes3D::surface_count,
                     &Axes3D::set_surface_visible, &Axes3D::surface_visible);
        bind_visible(cls, "set_quiver3d_visible", "quiver3d_visible", &Axes3D::quiver3d_count,
                     &Axes3D::set_quiver3d_visible, &Axes3D::quiver3d_visible);
        bind_visible(cls, "set_surface_tri_visible", "surface_tri_visible", &Axes3D::surface_tri_count,
                     &Axes3D::set_surface_tri_visible, &Axes3D::surface_tri_visible);
        bind_visible(cls, "set_isosurface_visible", "isosurface_visible", &Axes3D::isosurface_count,
                     &Axes3D::set_isosurface_visible, &Axes3D::isosurface_visible);
        bind_visible(cls, "set_volume_visible", "volume_visible", &Axes3D::volume_count,
                     &Axes3D::set_volume_visible, &Axes3D::volume_visible);
        bind_visible(cls, "set_isosurface_tet_visible", "isosurface_tet_visible", &Axes3D::isosurface_tet_count,
                     &Axes3D::set_isosurface_tet_visible, &Axes3D::isosurface_tet_visible);
        bind_visible(cls, "set_scatter3d_visible", "scatter3d_visible", &Axes3D::scatter3d_count,
                     &Axes3D::set_scatter3d_visible, &Axes3D::scatter3d_visible);
        bind_visible(cls, "set_line3d_visible", "line3d_visible", &Axes3D::line3d_count,
                     &Axes3D::set_line3d_visible, &Axes3D::line3d_visible);
        bind_visible(cls, "set_text_visible", "text_visible", &Axes3D::text_count, &Axes3D::set_text_visible,
                     &Axes3D::text_visible);
    }
} // namespace sextant_py
