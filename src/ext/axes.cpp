// Axes and Plane2D: the 2D plot kinds, bound once for both, plus what each has
// of its own.
#include "options.h"
#include "wrappers.h"

#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <string>

namespace sextant_py {
    namespace {
        using sextant::AxisTransform;
        using sextant::SecondaryAxis;
        using PySecondary = Wrapped<SecondaryAxis>;
        using Conversion = nb::typed<nb::object, Named<"Callable[[numpy.typing.NDArray[numpy.float64]], ArrayLike]">>;

        template <class T>
        std::string opts_doc(const char* signature, const char* text) {
            return std::string(signature) + "\n\n" + text + "\n\nKeyword options (" + Fields<T>::name +
                   "): " + field_names<T>() + ".";
        }

        void bind_secondary(nb::module_& m) {
            nb::class_<AxisTransform>(m, "AxisTransform", "Owned conversion between primary and secondary units.")
                .def_static("affine", &AxisTransform::affine, "a"_a, "b"_a, "Convert x to a*x + b, with nonzero a.")
                .def_static("reciprocal", &AxisTransform::reciprocal, "k"_a, "Convert x to k/x, with nonzero k.")
                .def_static("table", [](const Vec& x, const Vec& y) {
                    const auto xs = x.span(), ys = y.span();
                    return AxisTransform::table({xs.begin(), xs.end()}, {ys.begin(), ys.end()});
                }, "x"_a, "y"_a, "Piecewise linear in both directions. Increasing x, strictly monotonic y; no extrapolation.")
                .def_static("sample", [](Conversion forward, Conversion inverse, const Vec& domain,
                                         nb::typed<nb::object, Named<"SupportsIndex">> count, sextant::Scale scale,
                                         double base, double linthresh, double linscale) -> nb::typed<nb::object, AxisTransform> {
                    const auto ends = domain.span();
                    if (ends.size() != 2) throw nb::value_error("domain needs two endpoints");
                    return nb::module_::import_("sextant._sampling").attr("sample")(
                        forward, inverse, ends[0], ends[1], count, scale, base, linthresh, linscale);
                }, "forward"_a, "inverse"_a, "domain"_a, nb::kw_only(), "count"_a = 1025,
                   "scale"_a = "linear", "base"_a = 10., "linthresh"_a = 1., "linscale"_a = 1.,
                   "Sample evenly in primary scale space over two endpoints in either order. Each function\n"
                   "receives one float64 vector and must return the same shape. Check the inverse and keep\n"
                   "only the resulting table; navigation never resamples it.")
                .def("forward", &AxisTransform::forward, "x"_a, "Secondary value, or None where undefined.")
                .def("inverse", &AxisTransform::inverse, "y"_a, "Primary value, or None where undefined.");

            using Self = SelfOf<SecondaryAxis>;
            static const auto scale_doc = opts_doc<sextant::ScaleOptions>("set_scale(scale, **opts)",
                "Scale for ticks in secondary units: 'linear', 'log' or 'symlog'.");
            static const auto style_doc = opts_doc<sextant::SecondaryAxisStyle>("set_style(**opts)",
                "Replace the secondary axis appearance. Unnamed fields reset to defaults.");
            nb::class_<PySecondary>(m, "SecondaryAxis", nb::is_weak_referenceable())
                .def("transform", [](PySecondary& a) { return read(a, [](SecondaryAxis& s) { return s.transform(); }); })
                .def("set_scale", [](Self self, sextant::Scale scale, const nb::kwargs& kw) {
                    auto o = options<sextant::ScaleOptions>("set_scale()", kw);
                    return chain(self, [&](SecondaryAxis& a) { a.set_scale(scale, o); });
                }, "scale"_a, "opts"_a, scale_doc.c_str())
                .def("set_ticks", [](Self self, const Vec& positions, std::vector<std::string> labels) {
                    const auto pos = positions.span();
                    return chain(self, [&](SecondaryAxis& a) { a.set_ticks(pos, std::move(labels)); });
                }, "positions"_a, "labels"_a = std::vector<std::string>{}, "Secondary units; [] restores automatic ticks.")
                .def("set_tick_count", [](Self self, int count) {
                    return chain(self, [&](SecondaryAxis& a) { a.set_tick_count(count); });
                }, "count"_a)
                .def("set_tick_format", [](Self self, std::string fmt) {
                    return chain(self, [&](SecondaryAxis& a) { a.set_tick_format(fmt); });
                }, "fmt"_a)
                .def("set_tick_rotation", [](Self self, float degrees) {
                    return chain(self, [&](SecondaryAxis& a) { a.set_tick_rotation(degrees); });
                }, "degrees"_a)
                .def("set_title", [](Self self, std::string text) {
                    return chain(self, [&](SecondaryAxis& a) { a.set_title(text); });
                }, "text"_a)
                .def("title", [](PySecondary& a) { return read(a, [](SecondaryAxis& s) { return s.title(); }); })
                .def("set_style", [](Self self, const nb::kwargs& kw) {
                    auto o = options<sextant::SecondaryAxisStyle>("set_style()", kw);
                    return chain(self, [&](SecondaryAxis& a) { a.set_style(std::move(o)); });
                }, "opts"_a, style_doc.c_str())
                .def("style", [](PySecondary& a) { return to_dict(read(a, [](SecondaryAxis& s) { return s.style(); })); })
                .def("set_visible", [](Self self, bool on) {
                    return chain(self, [&](SecondaryAxis& a) { a.set_visible(on); });
                }, "on"_a)
                .def("visible", [](PySecondary& a) { return read(a, [](SecondaryAxis& s) { return s.visible(); }); })
                .def("attached", [](PySecondary& a) { return read(a, [](SecondaryAxis& s) { return s.attached(); }); })
                .def("remove", [](PySecondary& a) { return read(a, [](SecondaryAxis& s) { return s.remove(); }); });
        }

        using sextant::BarOptions;
        using sextant::HeatmapOptions;
        using sextant::LineOptions;
        using sextant::Range;
        using sextant::ScatterOptions;
        using sextant::ScatterZOptions;

        // fill()'s y2: a number (one value for every point) or one per point.
        using NumberOrArray = nb::typed<nb::object, Named<"float | ArrayLike">>;

        bool is_number(nb::handle h) {
            if (PyFloat_Check(h.ptr()) || PyLong_Check(h.ptr())) return !PyBool_Check(h.ptr());
            // A numpy scalar or 0-d array.
            return nb::hasattr(h, "ndim") && nb::cast<int>(h.attr("ndim")) == 0;
        }

        sextant::ErrorBar spans(const PyErrorBar* err) { return err ? err->spans() : sextant::ErrorBar{}; }

        using sextant::Coords;
        using ArrowArg = nb::typed<nb::object, Named<"ArrowOptions">>;

        sextant::Pos pos(double v, Coords c) {
            sextant::Pos p(v);
            p.space = c;
            return p;
        }

        // sharex()/sharey() take only an axes of the same figure: another
        // figure's graph is under another lock, so it is refused before the call.
        void same_figure(const PyAxes& self, const PyAxes& other, const char* what) {
            if (self.st != other.st)
                throw nb::value_error((std::string(what) + ": the axes belong to different figures").c_str());
        }

        // The derived layer's module functions.
        template <class T>
        nb::typed<nb::object, Wrapped<T>> imshow_on(SelfOf<T> self, const Grid& data, const nb::kwargs& kw) {
            if (data.ndim() != 2) throw nb::type_error("imshow(): data must be (rows, cols)");
            auto o = options<HeatmapOptions>("imshow()", kw);
            return chain(self, [&](T& t) {
                sextant::imshow(t, data.span(), static_cast<int>(data.shape(0)), static_cast<int>(data.shape(1)),
                                std::move(o));
            });
        }

        std::vector<double> values_of(const std::optional<Vec>& v) {
            if (!v || v->span().empty()) return {};
            return {v->span().begin(), v->span().end()};
        }

        std::vector<double> weights_of(const std::optional<NumberOrArray>& v) {
            std::vector<double> out;
            if (v && !doubles_from_python(*v, out))
                throw nb::type_error("weights must be a number or a 1-D sequence of numbers");
            return out;
        }

        template <class T>
        nb::typed<nb::object, Wrapped<T>> hist_on(SelfOf<T> self, const Vec& data, int bins, bool density,
                                                  bool cumulative, std::optional<Range> range,
                                                  const std::optional<Vec>& edges,
                                                  const std::optional<NumberOrArray>& weights,
                                                  const nb::kwargs& kw) {
            BarOptions init;
            init.width = 1.0f; // the C++ default argument's; see hist_doc
            auto o = options<BarOptions>("hist()", kw, init);
            sextant::HistOptions hist{.density = density, .cumulative = cumulative, .range = range,
                                      .edges = values_of(edges), .weights = weights_of(weights)};
            return chain(self, [&](T& ax) { sextant::hist(ax, data.span(), bins, std::move(o), std::move(hist)); });
        }

        template <class T>
        nb::typed<nb::object, Wrapped<T>> ecdf_on(SelfOf<T> self, const Vec& data,
                                                  const std::optional<NumberOrArray>& weights,
                                                  bool complementary, const nb::kwargs& kw) {
            auto line = options<LineOptions>("ecdf()", kw);
            sextant::EcdfOptions ecdf{.weights = weights_of(weights), .complementary = complementary};
            return chain(self, [&](T& ax) { sextant::ecdf(ax, data.span(), std::move(line), std::move(ecdf)); });
        }

        nb::typed<nb::object, PyAxes> hist2d_on(SelfOf<sextant::Axes> self, const Vec& x, const Vec& y,
                                                const nb::kwargs& kw) {
            auto o = options<sextant::Hist2dOptions>("hist2d()", kw);
            return chain(self,
                         [&](sextant::Axes& ax) { sextant::hist2d(ax, x.span(), y.span(), std::move(o)); });
        }

        template <class T>
        nb::typed<nb::object, Wrapped<T>> hist_hex_on(SelfOf<T> self, const Vec& x, const Vec& y,
                                                     const nb::kwargs& kw) {
            auto o = options<sextant::HistHexOptions>("hist_hex()", kw);
            return chain(self, [&](T& ax) { sextant::hist_hex(ax, x.span(), y.span(), std::move(o)); });
        }

        using Samples = nb::typed<nb::object, Named<"ArrayLike | collections.abc.Sequence[ArrayLike]">>;

        template <class T, class Draw>
        auto samples_on(Wrapped<T>& w, Samples data, const std::string& ctx, Draw draw) {
            // Unlike stack layers, groups need not have the same length. Snapshot
            // the outer sequence before any group's array conversion can change it.
            nb::object source = data;
            if (PySequence_Check(data.ptr()) && !PyUnicode_Check(data.ptr()) && !nb::hasattr(data, "ndim")) {
                const nb::tuple items(data);
                source = items;
                if (nb::len(items) && !is_number(items[0]) &&
                    (PySequence_Check(items[0].ptr()) || nb::hasattr(items[0], "__array__"))) {
                    std::vector<std::vector<double>> groups;
                    for (nb::handle item : items)
                        groups.push_back(values_of(as_array<1>(item, (ctx + " group").c_str())));
                    return read(w, [&](T& ax) { return draw(ax, groups); });
                }
            }
            const auto sample = as_array<1>(source, (ctx + " data").c_str());
            return read(w, [&](T& ax) { return draw(ax, sample.span()); });
        }

        template <class T>
        sextant::BoxWhiskerParts boxes_on(Wrapped<T>& w, Samples data, const nb::kwargs& kw) {
            auto o = options<sextant::BoxWhiskerOptions>("box_whisker()", kw);
            return samples_on(w, data, "box_whisker()", [&](T& ax, const auto& groups) {
                return sextant::box_whisker(ax, groups, o);
            });
        }

        template <class T>
        sextant::ViolinParts violin_on(Wrapped<T>& w, Samples data, const nb::kwargs& kw) {
            auto o = options<sextant::ViolinOptions>("violin()", kw);
            return samples_on(w, data, "violin()", [&](T& ax, const auto& groups) {
                return sextant::violin(ax, groups, o);
            });
        }

        constexpr const char* set_data_err_doc =
            "Replace the data. With err=, the error bars too, taken as given (the count may change);\n"
            "without it they stay while the count holds and are dropped when it changes.";
        constexpr const char* errorbar_doc =
            "The object's error bars as it holds them: an ErrorBar whose ends are None or one value\n"
            "per point (all None, any() False: none). Pass it back to set_*_errorbar() or err=.";
        constexpr const char* set_errorbar_doc =
            "Add, replace or remove (None, or an ErrorBar with no ends) the error bars, keeping the\n"
            "data. Each given end must hold one value per point; their look is the options' errorbar.";
        constexpr const char* options_doc =
            "The object's options as a dict of keyword names, as stored (the color the call took from\n"
            "the cycle filled in). Each one is a keyword set_*_options() and the plotting call take.";
        constexpr const char* set_options_text =
            "Change the object's options: the keywords given replace those fields, the rest keep their\n"
            "current values. Checked as the plotting call checks them; the data and the id stay.";

        // The plot kinds, read-back and updates Axes and Plane2D share. `T` is
        // sextant::Axes or sextant::Plane2D, whose methods have the same names.
        template <class T>
        void bind_plot2d(nb::class_<Wrapped<T>>& cls) {
            using W = Wrapped<T>;
            using Self = SelfOf<T>;

            static const std::string line_doc = opts_doc<LineOptions>(
                "line(x, y=None, *, err=None, **opts)", "A line through (x, y); line(y) plots y against 0, 1, 2, ...");
            static const std::string scatter_doc =
                opts_doc<ScatterOptions>("scatter(x, y, *, err=None, **opts)", "Markers at (x, y).");
            static const std::string scatter_z_doc = opts_doc<ScatterZOptions>(
                "scatter_z(x, y, z, *, err=None, **opts)", "Markers at (x, y), coloured by z through cmap/vmin/vmax.");
            static const std::string bar_doc =
                opts_doc<BarOptions>("bar(x, height, *, err=None, **opts)",
                                     "Bars centred on x. widths (in data units) and colors each take one value per bar,\n"
                                     "overriding width (a fraction of the spacing) and color respectively.");
            static const std::string heatmap_doc = opts_doc<HeatmapOptions>(
                "heatmap(data, xrange, yrange, **opts)",
                "A sample grid (nx, ny), x slowest, over xrange x yrange, (lo, hi) tuples of outer cell edges.\n"
                "data[i, j] and hint_labels[i*ny + j] refer to the same cell. origin places y index 0.");
            static const std::string fill_doc = opts_doc<sextant::FillOptions>(
                "fill(x, y1, y2=0, **opts)",
                "The area between y1(x) and y2(x) (matplotlib's fill_between); y2 is a number or one\n"
                "value per point. With orientation='vertical', between x1(y) and x2(y), the arrays\n"
                "then reading y, x1, x2 (fill_betweenx). exclude= leaves points out (the inverse of\n"
                "matplotlib's where); a NaN splits the fill. ValueError for lengths that differ.");
            static const std::string stack_doc = opts_doc<sextant::StackOptions>(
                "stack(x, ys, **opts)",
                "Stacked areas (matplotlib's stackplot): ys is a 2-D array, one row per layer (or a\n"
                "sequence of 1-D arrays), each one value per x. One object (stack_count(), stack_data(),\n"
                "picked with the layer), restacked when drawn, so editing a layer moves the ones above.\n"
                "colors/names: empty, or one per layer; a legend entry per named layer.");
            static const std::string bar_stack_doc = opts_doc<sextant::BarStackOptions>(
                "bar_stack(x, heights, **opts)",
                "Stacked bars: heights is a 2-D array, one row per layer (or a sequence of 1-D arrays),\n"
                "each one value per x. Positive heights stack up and negative ones down from bottom,\n"
                "each on its own running sum; a NaN draws no bar and moves neither. One object\n"
                "(bar_stack_count(), bar_stack_data(), picked with the layer and the bar), restacked\n"
                "when drawn. width is a fraction of the bar spacing; colors/names: empty, or one per layer.");
            static const std::string imshow_rgb_doc = opts_doc<sextant::ImageOptions>(
                "imshow_rgb(data, **opts)",
                "A true-color image: data is (rows, cols, 3 or 4) of RGB(A). uint8 arrays span 0..255, anything\n"
                "else 0..1; a pixel with a NaN channel is transparent. Over x in [0, cols], y in [0, rows]\n"
                "unless xrange / yrange are given. hint_labels follow image order on input. Read-back,\n"
                "updates and picks use heatmap order (cols, rows, channels).");
            static const std::string heatmap_rec_doc = opts_doc<sextant::HeatmapRecOptions>(
                "heatmap_rec(data, x_edges, y_edges, **opts)",
                "A heatmap over uneven cells: data is (len(x_edges) - 1, len(y_edges) - 1), x slowest.\n"
                "Each edge array is strictly monotone. A heatmap for read-back and picking.");
            static const std::string heatmap_tri_doc = opts_doc<sextant::HeatmapTriOptions>(
                "heatmap_tri(x, y, values, tri=None, **opts)",
                "A heatmap over triangles (matplotlib's tripcolor, gouraud): one value per vertex. tri is\n"
                "(n, 3) or flat vertex indices; left out, the Delaunay triangulation of (x, y) is used.");
            static const std::string contour_doc = opts_doc<sextant::ContourOptions>(
                "contour(x, y, z, **opts)",
                "Contour lines or filled bands: z is (len(x), len(y)), x slowest, as from\n"
                "numpy.meshgrid(x, y, indexing='ij'). z[i, j] is at (x[i], y[j]).");
            static const std::string quiver_doc = opts_doc<sextant::QuiverOptions>(
                "quiver(x, y, u, v, c=None, **opts)",
                "An arrow per point from (x, y) along amp * (u, v) in data units (matplotlib's quiver\n"
                "with angles='xy', scale_units='xy'; amp is its 1/scale); unset amp is chosen from the\n"
                "data and kept. With c (one value per arrow), each arrow is colored through\n"
                "cmap/vmin/vmax. width, head_width and head_length are pixels. ValueError for\n"
                "lengths that differ or an amp that is not finite and > 0.");
            static const std::string axspan_doc = opts_doc<sextant::AxSpanOptions>(
                "axspan(lo, hi, **opts)",
                "A band across the frame over y in [lo, hi] (matplotlib's axhspan), or over x with\n"
                "orientation='vertical' (axvspan); lo > hi is stored swapped. Limits take both ends\n"
                "as axline() takes its value. Takes no color from the color cycle (unset: blue).\n"
                "On a Plane2D the band spans the plane's v (its u when vertical).");
            static const std::string poly_doc = opts_doc<sextant::PolyOptions>(
                "shape_poly(x, y, **opts)",
                "A filled polygon through the vertices (x[i], y[i]), closed implicitly, in `space`\n"
                "('data' by default, 'fraction' of the frame, or 'pixels' from its bottom left\n"
                "corner). A simple polygon only. ValueError for fewer than 3 vertices, lengths that\n"
                "differ or a non-finite number; nothing is added then.");
            static const std::string circle_doc = opts_doc<sextant::CircleOptions>(
                "shape_circle(cx, cy, r, *, coords='data', xcoords=None, ycoords=None, rcoords=None, **opts)",
                "A filled circle. Each of cx, cy and r is in xcoords/ycoords/rcoords (default:\n"
                "coords): 'data', 'fraction' of the frame, or 'pixels'. A data radius is measured\n"
                "along each axis, so it is an ellipse on unequal axes and bends on a log axis; a\n"
                "'fraction' radius is a fraction of the frame's shorter side, and a pixel one a\n"
                "length; both are round. ValueError for a non-finite number, r <= 0, or a data\n"
                "radius with a centre that is not in data units.");
            static const std::string wedge_doc = opts_doc<sextant::WedgeOptions>(
                "shape_wedge(cx, cy, r, theta1, theta2, *, coords='data', xcoords=None, ycoords=None, "
                "rcoords=None, **opts)",
                "A sector of the circle, from theta1 to theta2 degrees counter-clockwise from +x\n"
                "(theta2 < theta1 wraps; 360 or more apart is the whole circle), with a hole of\n"
                "radius `inner` in r's space (a ring segment). Checks as shape_circle(), plus finite\n"
                "angles and 0 <= inner < r.");

            cls.def("line",
                    [](Self self, const Vec& x, const std::optional<Vec>& y, const PyErrorBar* err,
                       const nb::kwargs& kw) {
                        auto o = options<LineOptions>("line()", kw);
                        const auto e = spans(err);
                        return chain(self, [&](T& t) {
                            if (y && err) t.line(x.span(), y->span(), e, std::move(o));
                            else if (y) t.line(x.span(), y->span(), std::move(o));
                            else if (err) t.line(x.span(), e, std::move(o));
                            else t.line(x.span(), std::move(o));
                        });
                    },
                    "x"_a, "y"_a = nb::none(), nb::kw_only(), "err"_a.none() = nb::none(), "opts"_a,
                    line_doc.c_str())
                .def("scatter",
                     [](Self self, const Vec& x, const Vec& y, const PyErrorBar* err, const nb::kwargs& kw) {
                         auto o = options<ScatterOptions>("scatter()", kw);
                         const auto e = spans(err);
                         return chain(self, [&](T& t) {
                             if (err) t.scatter(x.span(), y.span(), e, std::move(o));
                             else t.scatter(x.span(), y.span(), std::move(o));
                         });
                     },
                     "x"_a, "y"_a, nb::kw_only(), "err"_a.none() = nb::none(), "opts"_a, scatter_doc.c_str())
                .def("scatter_z",
                     [](Self self, const Vec& x, const Vec& y, const Vec& z, const PyErrorBar* err,
                        const nb::kwargs& kw) {
                         auto o = options<ScatterZOptions>("scatter_z()", kw);
                         const auto e = spans(err);
                         return chain(self, [&](T& t) {
                             if (err) t.scatter_z(x.span(), y.span(), z.span(), e, std::move(o));
                             else t.scatter_z(x.span(), y.span(), z.span(), std::move(o));
                         });
                     },
                     "x"_a, "y"_a, "z"_a, nb::kw_only(), "err"_a.none() = nb::none(), "opts"_a,
                     scatter_z_doc.c_str())
                .def("bar",
                     [](Self self, const Vec& x, const Vec& height, const PyErrorBar* err, const nb::kwargs& kw) {
                         auto o = options<BarOptions>("bar()", kw);
                         const auto e = spans(err);
                         return chain(self, [&](T& t) {
                             if (err) t.bar(x.span(), height.span(), e, std::move(o));
                             else t.bar(x.span(), height.span(), std::move(o));
                         });
                     },
                     "x"_a, "height"_a, nb::kw_only(), "err"_a.none() = nb::none(), "opts"_a, bar_doc.c_str())
                .def("heatmap",
                     [](Self self, const Grid& data, Range xrange, Range yrange, const nb::kwargs& kw) {
                         if (data.ndim() != 2) throw nb::type_error("heatmap(): data must be (nx, ny)");
                         auto o = options<HeatmapOptions>("heatmap()", kw);
                         return chain(self, [&](T& t) {
                             t.heatmap(data.span(), xrange, yrange, static_cast<int>(data.shape(0)),
                                       static_cast<int>(data.shape(1)), std::move(o));
                         });
                     },
                     "data"_a, "xrange"_a, "yrange"_a, "opts"_a, heatmap_doc.c_str())
                .def("imshow_rgb",
                     [](Self self, nb::object data, const nb::kwargs& kw) {
                         auto o = options<sextant::ImageOptions>("imshow_rgb()", kw);
                         nb::module_ np = nb::module_::import_("numpy");
                         nb::object a = np.attr("asarray")(data);
                         if (nb::cast<int>(a.attr("ndim")) != 3)
                             throw nb::value_error("imshow_rgb(): data must be (rows, cols, channels)");
                         const auto shape = nb::cast<nb::tuple>(a.attr("shape"));
                         const int rows = nb::cast<int>(shape[0]), cols = nb::cast<int>(shape[1]),
                                   ch = nb::cast<int>(shape[2]);
                         if (nb::cast<std::string>(a.attr("dtype").attr("name")) == "uint8") {
                             a = np.attr("ascontiguousarray")(a, "dtype"_a = np.attr("uint8"));
                             const auto nd = nb::cast<
                                 nb::ndarray<const std::uint8_t, nb::c_contig, nb::device::cpu>>(a);
                             return chain(self, [&](T& t) {
                                 t.imshow_rgb(std::span<const std::uint8_t>(nd.data(), nd.size()), rows, cols, ch,
                                              std::move(o));
                             });
                         }
                         const auto g = nb::cast<Grid>(a);
                         return chain(self, [&](T& t) { t.imshow_rgb(g.span(), rows, cols, ch, std::move(o)); });
                     },
                     "data"_a, "opts"_a, imshow_rgb_doc.c_str())
                .def("heatmap_rec",
                     [](Self self, const Grid& data, const Vec& x_edges, const Vec& y_edges, const nb::kwargs& kw) {
                         check_mesh_shape(data, x_edges.shape(0), y_edges.shape(0), "heatmap_rec()");
                         auto o = options<sextant::HeatmapRecOptions>("heatmap_rec()", kw);
                         return chain(self, [&](T& t) {
                             t.heatmap_rec(data.span(), x_edges.span(), y_edges.span(), std::move(o));
                         });
                     },
                     "data"_a, "x_edges"_a, "y_edges"_a, "opts"_a, heatmap_rec_doc.c_str())
                .def("heatmap_tri",
                     [](Self self, const Vec& x, const Vec& y, const Vec& values, nb::object tri,
                        const nb::kwargs& kw) {
                         auto o = options<sextant::HeatmapTriOptions>("heatmap_tri()", kw);
                         std::optional<Triangles> tr;
                         if (!tri.is_none()) tr = triangles(tri, "heatmap_tri()");
                         return chain(self, [&](T& t) {
                             if (tr) t.heatmap_tri(x.span(), y.span(), values.span(), tr->s, std::move(o));
                             else t.heatmap_tri(x.span(), y.span(), values.span(), std::move(o));
                         });
                     },
                     "x"_a, "y"_a, "values"_a, "tri"_a.none() = nb::none(), "opts"_a, heatmap_tri_doc.c_str())
                .def("contour",
                     [](Self self, const Vec& x, const Vec& y, const Grid& z, const nb::kwargs& kw) {
                         auto o = options<sextant::ContourOptions>("contour()", kw);
                         check_contour_shape(z, x.shape(0), y.shape(0), "contour()");
                         return chain(self, [&](T& t) { t.contour(x.span(), y.span(), z.span(), std::move(o)); });
                     },
                     "x"_a, "y"_a, "z"_a, "opts"_a, contour_doc.c_str())
                .def("fill",
                     [](Self self, const Vec& x, const Vec& y1, NumberOrArray y2, const nb::kwargs& kw) {
                         auto o = options<sextant::FillOptions>("fill()", kw);
                         if (is_number(y2)) {
                             const double v = nb::cast<double>(y2);
                             return chain(self, [&](T& t) { t.fill(x.span(), y1.span(), v, std::move(o)); });
                         }
                         const auto a = as_array<1>(y2, "fill() y2");
                         return chain(self, [&](T& t) { t.fill(x.span(), y1.span(), a.span(), std::move(o)); });
                     },
                     "x"_a, "y1"_a, "y2"_a = 0.0, "opts"_a, fill_doc.c_str())
                .def("stack",
                     [](Self self, const Vec& x, nb::typed<nb::object, Named<"ArrayLike">> ys, const nb::kwargs& kw) {
                         auto o = options<sextant::StackOptions>("stack()", kw);
                         const auto l = layers(ys, "stack() ys");
                         return chain(self, [&](T& t) { t.stack(x.span(), l, std::move(o)); });
                     },
                     "x"_a, "ys"_a, "opts"_a, stack_doc.c_str())
                .def("bar_stack",
                     [](Self self, const Vec& x, nb::typed<nb::object, Named<"ArrayLike">> heights,
                        const nb::kwargs& kw) {
                         auto o = options<sextant::BarStackOptions>("bar_stack()", kw);
                         const auto l = layers(heights, "bar_stack() heights");
                         return chain(self, [&](T& t) { t.bar_stack(x.span(), l, std::move(o)); });
                     },
                     "x"_a, "heights"_a, "opts"_a, bar_stack_doc.c_str())
                .def("quiver",
                     [](Self self, const Vec& x, const Vec& y, const Grid& u, const Grid& v, const std::optional<Grid>& c,
                        const nb::kwargs& kw) {
                         auto o = options<sextant::QuiverOptions>("quiver()", kw);
                         return chain(self, [&](T& t) {
                             if (c) t.quiver(x.span(), y.span(), u.span(), v.span(), c->span(), std::move(o));
                             else t.quiver(x.span(), y.span(), u.span(), v.span(), std::move(o));
                         });
                     },
                     "x"_a, "y"_a, "u"_a, "v"_a, "c"_a.none() = nb::none(), "opts"_a, quiver_doc.c_str())
                .def("axspan",
                     [](Self self, double lo, double hi, const nb::kwargs& kw) {
                         auto o = options<sextant::AxSpanOptions>("axspan()", kw);
                         return chain(self, [&](T& t) { t.axspan(lo, hi, std::move(o)); });
                     },
                     "lo"_a, "hi"_a, "opts"_a, axspan_doc.c_str())
                .def("shape_poly",
                     [](Self self, const Vec& x, const Vec& y, const nb::kwargs& kw) {
                         auto o = options<sextant::PolyOptions>("shape_poly()", kw);
                         return chain(self, [&](T& t) { t.shape_poly(x.span(), y.span(), std::move(o)); });
                     },
                     "x"_a, "y"_a, "opts"_a, poly_doc.c_str())
                .def("shape_circle",
                     [](Self self, double cx, double cy, double r, Coords coords, std::optional<Coords> xcoords,
                        std::optional<Coords> ycoords, std::optional<Coords> rcoords, const nb::kwargs& kw) {
                         auto o = options<sextant::CircleOptions>("shape_circle()", kw);
                         return chain(self, [&](T& t) {
                             t.shape_circle(pos(cx, xcoords.value_or(coords)), pos(cy, ycoords.value_or(coords)),
                                            pos(r, rcoords.value_or(coords)), std::move(o));
                         });
                     },
                     "cx"_a, "cy"_a, "r"_a, nb::kw_only(), "coords"_a = Coords::Data, "xcoords"_a = nb::none(),
                     "ycoords"_a = nb::none(), "rcoords"_a = nb::none(), "opts"_a, circle_doc.c_str())
                .def("shape_wedge",
                     [](Self self, double cx, double cy, double r, double theta1, double theta2, Coords coords,
                        std::optional<Coords> xcoords, std::optional<Coords> ycoords, std::optional<Coords> rcoords,
                        const nb::kwargs& kw) {
                         auto o = options<sextant::WedgeOptions>("shape_wedge()", kw);
                         return chain(self, [&](T& t) {
                             t.shape_wedge(pos(cx, xcoords.value_or(coords)), pos(cy, ycoords.value_or(coords)),
                                           pos(r, rcoords.value_or(coords)), theta1, theta2, std::move(o));
                         });
                     },
                     "cx"_a, "cy"_a, "r"_a, "theta1"_a, "theta2"_a, nb::kw_only(), "coords"_a = Coords::Data,
                     "xcoords"_a = nb::none(), "ycoords"_a = nb::none(), "rcoords"_a = nb::none(), "opts"_a,
                     wedge_doc.c_str())
                .def("cla", [](Self self) { return chain(self, [](T& t) { t.cla(); }); },
                     "Clear all plot objects (on Axes, also reset limits, the color cycle and the\n"
                     "aspect; a shared axis stays shared).")

                // --- identity and removal -----------------------------------
                .def("last_object", [](W& w) { return read(w, [](T& t) { return t.last_object(); }); },
                     "The id (an int, 0 = none) of the object the latest plotting call made. Events\n"
                     "name picked objects by it.")
                .def("remove",
                     [](W& w, std::uint64_t id) { return read(w, [&](T& t) { return t.remove(id); }); },
                     "id"_a,
                     "Take the object with this id out for good: True. An id that is not here (removed\n"
                     "already, unknown, another axes') changes nothing, returns False and sends a\n"
                     "message to the message handler. Later objects of its kind move down one index\n"
                     "(line_data(i) and the rest follow); ids stay.")
                .def("find_object",
                     [](W& w, std::uint64_t id) {
                         return read(w, [&](T& t) -> std::optional<std::pair<sextant::PickKind, std::size_t>> {
                             const auto loc = t.find_object(id);
                             if (!loc) return std::nullopt;
                             return std::pair{loc->kind, loc->index};
                         });
                     },
                     "id"_a,
                     "(PickKind, index) of the object with this id, the i of line_data(i) and the\n"
                     "other read-back calls; None if it is not here, was removed, or is a text,\n"
                     "axline or axspan.")
                .def("set_zorder", &set_zorder<T>, "id"_a, "zorder"_a,
                     "Set the paint order of the object with this id: objects draw in ascending zorder,\n"
                     "equal ones in the order of the calls (the legend and colorbars stay in call\n"
                     "order). True; False and a message for an id that is not here or a text. The zorder\n"
                     "is a signed 32-bit int; integral floats like 2.0 are also accepted.")
                .def("zorder",
                     [](W& w, std::uint64_t id) {
                         return read(w, [&](T& t) { return t.zorder(id); });
                     },
                     "id"_a,
                     "The zorder of the object with this id; None (and a message) for an id that is\n"
                     "not here or a text.")

                // --- read-back ---------------------------------------------
                .def("line_count", [](W& w) { return read(w, [](T& t) { return t.line_count(); }); })
                .def("scatter_count", [](W& w) { return read(w, [](T& t) { return t.scatter_count(); }); })
                .def("scatter_z_count", [](W& w) { return read(w, [](T& t) { return t.scatter_z_count(); }); })
                .def("bar_count", [](W& w) { return read(w, [](T& t) { return t.bar_count(); }); })
                .def("heatmap_count", [](W& w) { return read(w, [](T& t) { return t.heatmap_count(); }); })
                .def("fill_count", [](W& w) { return read(w, [](T& t) { return t.fill_count(); }); })
                .def("stack_count", [](W& w) { return read(w, [](T& t) { return t.stack_count(); }); })
                .def("bar_stack_count", [](W& w) { return read(w, [](T& t) { return t.bar_stack_count(); }); })
                .def("quiver_count", [](W& w) { return read(w, [](T& t) { return t.quiver_count(); }); })
                .def("line_data",
                     [](W& w, std::int64_t i) {
                         return to_python(read(w, [&](T& t) { return t.line_data(index(i, t.line_count())); }));
                     },
                     "i"_a)
                .def("scatter_data",
                     [](W& w, std::int64_t i) {
                         return to_python(read(w, [&](T& t) { return t.scatter_data(index(i, t.scatter_count())); }));
                     },
                     "i"_a)
                .def("scatter_z_data",
                     [](W& w, std::int64_t i) {
                         return to_python(
                             read(w, [&](T& t) { return t.scatter_z_data(index(i, t.scatter_z_count())); }));
                     },
                     "i"_a)
                .def("bar_data",
                     [](W& w, std::int64_t i) {
                         return to_python(read(w, [&](T& t) { return t.bar_data(index(i, t.bar_count())); }));
                     },
                     "i"_a, "bar() and hist() alike.")
                .def("heatmap_data",
                     [](W& w, std::int64_t i) {
                         return to_python(read(w, [&](T& t) { return t.heatmap_data(index(i, t.heatmap_count())); }));
                     },
                     "i"_a, "heatmap() and imshow() alike.")
                .def("heatmap_tri_count", [](W& w) { return read(w, [](T& t) { return t.heatmap_tri_count(); }); })
                .def("heatmap_tri_data",
                     [](W& w, std::int64_t i) {
                         return to_python(
                             read(w, [&](T& t) { return t.heatmap_tri_data(index(i, t.heatmap_tri_count())); }));
                     },
                     "i"_a)
                .def("contour_count", [](W& w) { return read(w, [](T& t) { return t.contour_count(); }); })
                .def("contour_data",
                     [](W& w, std::int64_t i) {
                         return to_python(read(w, [&](T& t) { return t.contour_data(index(i, t.contour_count())); }));
                     },
                     "i"_a, "Contour lines and filled bands alike.")
                .def("fill_data",
                     [](W& w, std::int64_t i) {
                         return to_python(read(w, [&](T& t) { return t.fill_data(index(i, t.fill_count())); }));
                     },
                     "i"_a)
                .def("stack_data",
                     [](W& w, std::int64_t i) {
                         return to_python(read(w, [&](T& t) { return t.stack_data(index(i, t.stack_count())); }));
                     },
                     "i"_a)
                .def("bar_stack_data",
                     [](W& w, std::int64_t i) {
                         return to_python(
                             read(w, [&](T& t) { return t.bar_stack_data(index(i, t.bar_stack_count())); }));
                     },
                     "i"_a)
                .def("quiver_data",
                     [](W& w, std::int64_t i) {
                         return to_python(read(w, [&](T& t) { return t.quiver_data(index(i, t.quiver_count())); }));
                     },
                     "i"_a)
                .def("axspan_count", [](W& w) { return read(w, [](T& t) { return t.axspan_count(); }); })
                .def("axspan_data",
                     [](W& w, std::int64_t i) {
                         return read(w, [&](T& t) { return t.axspan_data(index(i, t.axspan_count())); });
                     },
                     "i"_a)
                .def("shape_poly_count", [](W& w) { return read(w, [](T& t) { return t.shape_poly_count(); }); })
                .def("shape_circle_count", [](W& w) { return read(w, [](T& t) { return t.shape_circle_count(); }); })
                .def("shape_wedge_count", [](W& w) { return read(w, [](T& t) { return t.shape_wedge_count(); }); })
                .def("shape_poly_data",
                     [](W& w, std::int64_t i) {
                         return to_python(
                             read(w, [&](T& t) { return t.shape_poly_data(index(i, t.shape_poly_count())); }));
                     },
                     "i"_a)
                .def("shape_circle_data",
                     [](W& w, std::int64_t i) {
                         return to_python(
                             read(w, [&](T& t) { return t.shape_circle_data(index(i, t.shape_circle_count())); }));
                     },
                     "i"_a)
                .def("shape_wedge_data",
                     [](W& w, std::int64_t i) {
                         return to_python(
                             read(w, [&](T& t) { return t.shape_wedge_data(index(i, t.shape_wedge_count())); }));
                     },
                     "i"_a)

                // --- updating plotted data ------------------------------------
                .def("set_line_data",
                     [](Self self, std::int64_t i, const PyLineData d, const PyErrorBar* err) {
                         const auto x = as_array<1>(d.x, "LineData.x"), y = as_array<1>(d.y, "LineData.y");
                         return chain(self, [&](T& t) {
                             const std::size_t k = index(i, t.line_count());
                             if (err)
                                 t.set_line_data(k, sextant::LineData{{x.span().begin(), x.span().end()},
                                                                      {y.span().begin(), y.span().end()}},
                                                 err->spans());
                             else t.set_line_data(k, x.span(), y.span());
                         });
                     },
                     "i"_a, "data"_a, nb::kw_only(), "err"_a.none() = nb::none(), set_data_err_doc)
                .def("set_line_data",
                     [](Self self, std::int64_t i, const Vec& x, const Vec& y) {
                         return chain(self, [&](T& t) { t.set_line_data(index(i, t.line_count()), x.span(), y.span()); });
                     },
                     "i"_a, "x"_a, "y"_a)
                .def("set_scatter_data",
                     [](Self self, std::int64_t i, const PyScatterData d, const PyErrorBar* err) {
                         const sextant::ScatterData cd = d.to_cpp();
                         return chain(self, [&](T& t) {
                             const std::size_t k = index(i, t.scatter_count());
                             if (err) t.set_scatter_data(k, cd, err->spans());
                             else t.set_scatter_data(k, cd);
                         });
                     },
                     "i"_a, "data"_a, nb::kw_only(), "err"_a.none() = nb::none(), set_data_err_doc)
                .def("set_scatter_data",
                     [](Self self, std::int64_t i, const Vec& x, const Vec& y) {
                         return chain(self, [&](T& t) {
                             t.set_scatter_data(index(i, t.scatter_count()), x.span(), y.span());
                         });
                     },
                     "i"_a, "x"_a, "y"_a)
                .def("set_scatter_z_data",
                     [](Self self, std::int64_t i, const PyScatterZData d, const PyErrorBar* err) {
                         const sextant::ScatterZData cd = d.to_cpp();
                         return chain(self, [&](T& t) {
                             const std::size_t k = index(i, t.scatter_z_count());
                             if (err) t.set_scatter_z_data(k, cd, err->spans());
                             else t.set_scatter_z_data(k, cd);
                         });
                     },
                     "i"_a, "data"_a, nb::kw_only(), "err"_a.none() = nb::none(), set_data_err_doc)
                .def("set_scatter_z_data",
                     [](Self self, std::int64_t i, const Vec& x, const Vec& y, const Vec& z) {
                         return chain(self, [&](T& t) {
                             t.set_scatter_z_data(index(i, t.scatter_z_count()), x.span(), y.span(), z.span());
                         });
                     },
                     "i"_a, "x"_a, "y"_a, "z"_a)
                .def("set_bar_data",
                     [](Self self, std::int64_t i, const PyBarData d, const PyErrorBar* err) {
                         const sextant::BarData cd = d.to_cpp();
                         return chain(self, [&](T& t) {
                             const std::size_t k = index(i, t.bar_count());
                             if (err) t.set_bar_data(k, cd, err->spans());
                             else t.set_bar_data(k, cd);
                         });
                     },
                     "i"_a, "data"_a, nb::kw_only(), "err"_a.none() = nb::none(), set_data_err_doc)
                .def("set_bar_data",
                     [](Self self, std::int64_t i, const Vec& x, const Vec& height) {
                         return chain(self, [&](T& t) {
                             t.set_bar_data(index(i, t.bar_count()), x.span(), height.span());
                         });
                     },
                     "i"_a, "x"_a, "height"_a)
                .def("set_heatmap_data",
                     [](Self self, std::int64_t i, const PyHeatmapData d) {
                         const sextant::HeatmapData hd = d.to_cpp();
                         return chain(self, [&](T& t) { t.set_heatmap_data(index(i, t.heatmap_count()), hd); });
                     },
                     "i"_a, "data"_a)
                .def("set_heatmap_data",
                     [](Self self, std::int64_t i, const Grid& data, Range xrange, Range yrange) {
                         if (data.ndim() != 2) {
                             // The struct overload checks that an image keeps its channel count.
                             const auto hd = heatmap_from_grid(data, xrange, yrange);
                             return chain(self, [&](T& t) { t.set_heatmap_data(index(i, t.heatmap_count()), hd); });
                         }
                         return chain(self, [&](T& t) {
                             t.set_heatmap_data(index(i, t.heatmap_count()), data.span(), xrange, yrange,
                                                static_cast<int>(data.shape(0)), static_cast<int>(data.shape(1)));
                         });
                     },
                     "i"_a, "data"_a, "xrange"_a, "yrange"_a)
                .def("set_heatmap_tri_data",
                     [](Self self, std::int64_t i, const PyHeatmapTriData d) {
                         const auto x = as_array<1>(d.x, "HeatmapTriData.x"), y = as_array<1>(d.y, "HeatmapTriData.y"),
                                    v = as_array<1>(d.values, "HeatmapTriData.values");
                         const auto tr = triangles(d.tri, "HeatmapTriData.tri");
                         return chain(self, [&](T& t) {
                             t.set_heatmap_tri_data(index(i, t.heatmap_tri_count()), x.span(), y.span(), v.span(),
                                                    tr.s);
                         });
                     },
                     "i"_a, "data"_a)
                .def("set_heatmap_tri_data",
                     [](Self self, std::int64_t i, const Vec& x, const Vec& y, const Vec& values) {
                         return chain(self, [&](T& t) {
                             t.set_heatmap_tri_data(index(i, t.heatmap_tri_count()), x.span(), y.span(),
                                                    values.span());
                         });
                     },
                     "i"_a, "x"_a, "y"_a, "values"_a,
                     "Replace the vertices and values: the triangles are kept while x and y are unchanged\n"
                     "(only values moved), else the points are triangulated again, as heatmap_tri() does.")
                .def("set_contour_data",
                     [](Self self, std::int64_t i, const PyContourData d) {
                         const sextant::ContourData cd = d.to_cpp();
                         return chain(self, [&](T& t) { t.set_contour_data(index(i, t.contour_count()), cd); });
                     },
                     "i"_a, "data"_a)
                .def("set_contour_data",
                     [](Self self, std::int64_t i, const Vec& x, const Vec& y, const Grid& z) {
                         check_contour_shape(z, x.shape(0), y.shape(0), "set_contour_data()");
                         return chain(self, [&](T& t) {
                             t.set_contour_data(index(i, t.contour_count()), x.span(), y.span(), z.span());
                         });
                     },
                     "i"_a, "x"_a, "y"_a, "z"_a, "Replace the grid, keeping the levels and filled.")
                .def("line_errorbar",
                     [](W& w, std::int64_t i) {
                         return to_python(read(w, [&](T& t) { return t.line_errorbar(index(i, t.line_count())); }));
                     },
                     "i"_a, errorbar_doc)
                .def("set_line_errorbar",
                     [](Self self, std::int64_t i, const PyErrorBar* err) {
                         return chain(self, [&](T& t) { t.set_line_errorbar(index(i, t.line_count()), spans(err)); });
                     },
                     "i"_a, "err"_a.none(), set_errorbar_doc)
                .def("scatter_errorbar",
                     [](W& w, std::int64_t i) {
                         return to_python(read(w, [&](T& t) { return t.scatter_errorbar(index(i, t.scatter_count())); }));
                     },
                     "i"_a, errorbar_doc)
                .def("set_scatter_errorbar",
                     [](Self self, std::int64_t i, const PyErrorBar* err) {
                         return chain(self, [&](T& t) { t.set_scatter_errorbar(index(i, t.scatter_count()), spans(err)); });
                     },
                     "i"_a, "err"_a.none(), set_errorbar_doc)
                .def("scatter_z_errorbar",
                     [](W& w, std::int64_t i) {
                         return to_python(read(w, [&](T& t) { return t.scatter_z_errorbar(index(i, t.scatter_z_count())); }));
                     },
                     "i"_a, errorbar_doc)
                .def("set_scatter_z_errorbar",
                     [](Self self, std::int64_t i, const PyErrorBar* err) {
                         return chain(self, [&](T& t) { t.set_scatter_z_errorbar(index(i, t.scatter_z_count()), spans(err)); });
                     },
                     "i"_a, "err"_a.none(), set_errorbar_doc)
                .def("bar_errorbar",
                     [](W& w, std::int64_t i) {
                         return to_python(read(w, [&](T& t) { return t.bar_errorbar(index(i, t.bar_count())); }));
                     },
                     "i"_a, errorbar_doc)
                .def("set_bar_errorbar",
                     [](Self self, std::int64_t i, const PyErrorBar* err) {
                         return chain(self, [&](T& t) { t.set_bar_errorbar(index(i, t.bar_count()), spans(err)); });
                     },
                     "i"_a, "err"_a.none(), set_errorbar_doc)
                .def("line_options",
                     [](W& w, std::int64_t i) {
                         return to_dict(read(w, [&](T& t) { return t.line_options(index(i, t.line_count())); }));
                     },
                     "i"_a, options_doc)
                .def("set_line_options",
                     option_setter("set_line_options()", &T::line_count, &T::line_options, &T::set_line_options),
                     "i"_a, "opts"_a, opts_doc<sextant::LineOptions>("set_line_options(i, **opts)", set_options_text).c_str())
                .def("scatter_options",
                     [](W& w, std::int64_t i) {
                         return to_dict(read(w, [&](T& t) { return t.scatter_options(index(i, t.scatter_count())); }));
                     },
                     "i"_a, options_doc)
                .def("set_scatter_options",
                     option_setter("set_scatter_options()", &T::scatter_count, &T::scatter_options, &T::set_scatter_options),
                     "i"_a, "opts"_a, opts_doc<sextant::ScatterOptions>("set_scatter_options(i, **opts)", set_options_text).c_str())
                .def("scatter_z_options",
                     [](W& w, std::int64_t i) {
                         return to_dict(read(w, [&](T& t) { return t.scatter_z_options(index(i, t.scatter_z_count())); }));
                     },
                     "i"_a, options_doc)
                .def("set_scatter_z_options",
                     option_setter("set_scatter_z_options()", &T::scatter_z_count, &T::scatter_z_options, &T::set_scatter_z_options),
                     "i"_a, "opts"_a, opts_doc<sextant::ScatterZOptions>("set_scatter_z_options(i, **opts)", set_options_text).c_str())
                .def("bar_options",
                     [](W& w, std::int64_t i) {
                         return to_dict(read(w, [&](T& t) { return t.bar_options(index(i, t.bar_count())); }));
                     },
                     "i"_a, options_doc)
                .def("set_bar_options",
                     option_setter("set_bar_options()", &T::bar_count, &T::bar_options, &T::set_bar_options),
                     "i"_a, "opts"_a, opts_doc<sextant::BarOptions>("set_bar_options(i, **opts)", set_options_text).c_str())
                .def("heatmap_options",
                     [](W& w, std::int64_t i) {
                         return to_dict(read(w, [&](T& t) { return t.heatmap_options(index(i, t.heatmap_count())); }));
                     },
                     "i"_a, options_doc)
                .def("set_heatmap_options",
                     option_setter("set_heatmap_options()", &T::heatmap_count, &T::heatmap_options, &T::set_heatmap_options),
                     "i"_a, "opts"_a, opts_doc<sextant::HeatmapOptions>("set_heatmap_options(i, **opts)", set_options_text).c_str())
                .def("heatmap_tri_options",
                     [](W& w, std::int64_t i) {
                         return to_dict(read(w, [&](T& t) { return t.heatmap_tri_options(index(i, t.heatmap_tri_count())); }));
                     },
                     "i"_a, options_doc)
                .def("set_heatmap_tri_options",
                     option_setter("set_heatmap_tri_options()", &T::heatmap_tri_count,
                                   &T::heatmap_tri_options, &T::set_heatmap_tri_options),
                     "i"_a, "opts"_a, opts_doc<sextant::HeatmapTriOptions>("set_heatmap_tri_options(i, **opts)", set_options_text).c_str())
                .def("contour_options",
                     [](W& w, std::int64_t i) {
                         return to_dict(read(w, [&](T& t) { return t.contour_options(index(i, t.contour_count())); }));
                     },
                     "i"_a, options_doc)
                .def("set_contour_options",
                     option_setter("set_contour_options()", &T::contour_count, &T::contour_options, &T::set_contour_options),
                     "i"_a, "opts"_a, opts_doc<sextant::ContourOptions>("set_contour_options(i, **opts)", set_options_text).c_str())
                .def("set_fill_data",
                     [](Self self, std::int64_t i, const PyFillData d) {
                         const sextant::FillData cd = d.to_cpp();
                         return chain(self, [&](T& t) { t.set_fill_data(index(i, t.fill_count()), cd); });
                     },
                     "i"_a, "data"_a)
                .def("set_fill_data",
                     [](Self self, std::int64_t i, const Vec& x, const Vec& y1, const Vec& y2) {
                         return chain(self, [&](T& t) {
                             t.set_fill_data(index(i, t.fill_count()), x.span(), y1.span(), y2.span());
                         });
                     },
                     "i"_a, "x"_a, "y1"_a, "y2"_a)
                .def("set_stack_data",
                     [](Self self, std::int64_t i, const PyStackData d) {
                         const sextant::StackData cd = d.to_cpp();
                         return chain(self, [&](T& t) { t.set_stack_data(index(i, t.stack_count()), cd); });
                     },
                     "i"_a, "data"_a)
                .def("set_stack_data",
                     [](Self self, std::int64_t i, const Vec& x, nb::typed<nb::object, Named<"ArrayLike">> ys) {
                         const auto l = layers(ys, "set_stack_data() ys");
                         return chain(self, [&](T& t) { t.set_stack_data(index(i, t.stack_count()), x.span(), l); });
                     },
                     "i"_a, "x"_a, "ys"_a,
                     "Restacks from the new layers; a new layer count trims the colors and names (or\n"
                     "extends them, from the cycle and empty).")
                .def("set_bar_stack_data",
                     [](Self self, std::int64_t i, const PyBarStackData d) {
                         const sextant::BarStackData cd = d.to_cpp();
                         return chain(self, [&](T& t) { t.set_bar_stack_data(index(i, t.bar_stack_count()), cd); });
                     },
                     "i"_a, "data"_a)
                .def("set_bar_stack_data",
                     [](Self self, std::int64_t i, const Vec& x, nb::typed<nb::object, Named<"ArrayLike">> heights) {
                         const auto l = layers(heights, "set_bar_stack_data() heights");
                         return chain(self, [&](T& t) {
                             t.set_bar_stack_data(index(i, t.bar_stack_count()), x.span(), l);
                         });
                     },
                     "i"_a, "x"_a, "heights"_a,
                     "Restacks from the new heights; the bottom stays while the bar count holds.")
                .def("set_quiver_data",
                     [](Self self, std::int64_t i, const PyQuiverData d) {
                         const sextant::QuiverData cd = d.to_cpp();
                         return chain(self, [&](T& t) { t.set_quiver_data(index(i, t.quiver_count()), cd); });
                     },
                     "i"_a, "data"_a)
                .def("set_quiver_data",
                     [](Self self, std::int64_t i, const Vec& x, const Vec& y, const Vec& u, const Vec& v) {
                         return chain(self, [&](T& t) {
                             t.set_quiver_data(index(i, t.quiver_count()), x.span(), y.span(), u.span(), v.span());
                         });
                     },
                     "i"_a, "x"_a, "y"_a, "u"_a, "v"_a)
                .def("set_axspan_data",
                     [](Self self, std::int64_t i, const PyAxSpanData d) {
                         return chain(self, [&](T& t) { t.set_axspan_data(index(i, t.axspan_count()), d); });
                     },
                     "i"_a, "data"_a)
                .def("set_axspan_data",
                     [](Self self, std::int64_t i, double lo, double hi) {
                         return chain(self, [&](T& t) { t.set_axspan_data(index(i, t.axspan_count()), {lo, hi}); });
                     },
                     "i"_a, "lo"_a, "hi"_a, "Move span i (validated as axspan(); lo > hi stored swapped).")
                .def("set_shape_poly_data",
                     [](Self self, std::int64_t i, const PyPolyData d) {
                         const auto x = as_array<1>(d.x, "PolyData.x"), y = as_array<1>(d.y, "PolyData.y");
                         return chain(self, [&](T& t) {
                             t.set_shape_poly_data(index(i, t.shape_poly_count()), x.span(), y.span());
                         });
                     },
                     "i"_a, "data"_a)
                .def("set_shape_poly_data",
                     [](Self self, std::int64_t i, const Vec& x, const Vec& y) {
                         return chain(self, [&](T& t) {
                             t.set_shape_poly_data(index(i, t.shape_poly_count()), x.span(), y.span());
                         });
                     },
                     "i"_a, "x"_a, "y"_a)
                .def("set_shape_circle_data",
                     [](Self self, std::int64_t i, const PyCircleData& d) {
                         const sextant::CircleData cd = d.to_cpp();
                         return chain(self, [&](T& t) { t.set_shape_circle_data(index(i, t.shape_circle_count()), cd); });
                     },
                     "i"_a, "data"_a)
                .def("set_shape_circle_data",
                     [](Self self, std::int64_t i, double cx, double cy, double r, std::optional<Coords> coords,
                        std::optional<Coords> xcoords, std::optional<Coords> ycoords, std::optional<Coords> rcoords) {
                         return chain(self, [&](T& t) {
                             const std::size_t k = index(i, t.shape_circle_count());
                             const sextant::CircleData cur = t.shape_circle_data(k);
                             t.set_shape_circle_data(
                                 k, {pos(cx, xcoords ? *xcoords : coords ? *coords : cur.cx.space),
                                     pos(cy, ycoords ? *ycoords : coords ? *coords : cur.cy.space),
                                     pos(r, rcoords ? *rcoords : coords ? *coords : cur.r.space)});
                         });
                     },
                     "i"_a, "cx"_a, "cy"_a, "r"_a, nb::kw_only(), "coords"_a = nb::none(), "xcoords"_a = nb::none(),
                     "ycoords"_a = nb::none(), "rcoords"_a = nb::none(),
                     "Replace circle i's centre and radius (validated as shape_circle()). Each keeps its\n"
                     "current coords unless coords/xcoords/ycoords/rcoords says otherwise.")
                .def("set_shape_wedge_data",
                     [](Self self, std::int64_t i, const PyWedgeData& d) {
                         const sextant::WedgeData cd = d.to_cpp();
                         return chain(self, [&](T& t) { t.set_shape_wedge_data(index(i, t.shape_wedge_count()), cd); });
                     },
                     "i"_a, "data"_a)
                .def("set_shape_wedge_data",
                     [](Self self, std::int64_t i, double cx, double cy, double r, double theta1, double theta2,
                        std::optional<double> inner, std::optional<Coords> coords, std::optional<Coords> xcoords,
                        std::optional<Coords> ycoords, std::optional<Coords> rcoords) {
                         return chain(self, [&](T& t) {
                             const std::size_t k = index(i, t.shape_wedge_count());
                             const sextant::WedgeData cur = t.shape_wedge_data(k);
                             t.set_shape_wedge_data(
                                 k, {pos(cx, xcoords ? *xcoords : coords ? *coords : cur.cx.space),
                                     pos(cy, ycoords ? *ycoords : coords ? *coords : cur.cy.space),
                                     pos(r, rcoords ? *rcoords : coords ? *coords : cur.r.space), theta1, theta2,
                                     inner.value_or(cur.inner)});
                         });
                     },
                     "i"_a, "cx"_a, "cy"_a, "r"_a, "theta1"_a, "theta2"_a, nb::kw_only(), "inner"_a = nb::none(),
                     "coords"_a = nb::none(), "xcoords"_a = nb::none(), "ycoords"_a = nb::none(),
                     "rcoords"_a = nb::none(),
                     "Replace wedge i's numbers (validated as shape_wedge()). inner keeps its value when\n"
                     "left out; each coords is kept as for set_shape_circle_data().");

            // --- hiding plotted objects ---------------------------------------
            bind_visible(cls, "set_line_visible", "line_visible", &T::line_count, &T::set_line_visible,
                         &T::line_visible);
            bind_visible(cls, "set_scatter_visible", "scatter_visible", &T::scatter_count,
                         &T::set_scatter_visible, &T::scatter_visible);
            bind_visible(cls, "set_scatter_z_visible", "scatter_z_visible", &T::scatter_z_count,
                         &T::set_scatter_z_visible, &T::scatter_z_visible);
            bind_visible(cls, "set_bar_visible", "bar_visible", &T::bar_count, &T::set_bar_visible,
                         &T::bar_visible);
            bind_visible(cls, "set_heatmap_visible", "heatmap_visible", &T::heatmap_count,
                         &T::set_heatmap_visible, &T::heatmap_visible);
            bind_visible(cls, "set_heatmap_tri_visible", "heatmap_tri_visible", &T::heatmap_tri_count,
                         &T::set_heatmap_tri_visible, &T::heatmap_tri_visible);
            bind_visible(cls, "set_contour_visible", "contour_visible", &T::contour_count,
                         &T::set_contour_visible, &T::contour_visible);
            bind_visible(cls, "set_fill_visible", "fill_visible", &T::fill_count, &T::set_fill_visible,
                         &T::fill_visible);
            bind_visible(cls, "set_stack_visible", "stack_visible", &T::stack_count, &T::set_stack_visible,
                         &T::stack_visible);
            bind_visible(cls, "set_bar_stack_visible", "bar_stack_visible", &T::bar_stack_count,
                         &T::set_bar_stack_visible, &T::bar_stack_visible);
            bind_visible(cls, "set_quiver_visible", "quiver_visible", &T::quiver_count,
                         &T::set_quiver_visible, &T::quiver_visible);
            bind_visible(cls, "set_axspan_visible", "axspan_visible", &T::axspan_count, &T::set_axspan_visible,
                         &T::axspan_visible);
            bind_visible(cls, "set_shape_poly_visible", "shape_poly_visible", &T::shape_poly_count,
                         &T::set_shape_poly_visible, &T::shape_poly_visible);
            bind_visible(cls, "set_shape_circle_visible", "shape_circle_visible", &T::shape_circle_count,
                         &T::set_shape_circle_visible, &T::shape_circle_visible);
            bind_visible(cls, "set_shape_wedge_visible", "shape_wedge_visible", &T::shape_wedge_count,
                         &T::set_shape_wedge_visible, &T::shape_wedge_visible);
        }
    } // namespace

    void bind_axes(nb::module_& m) {
        m.def("_share_cell", [](PyAxes& cell, PyAxes& x, PyAxes& y) {
            same_figure(cell, x, "sharex()");
            same_figure(cell, y, "sharey()");
            locked(*cell.st, [&] { sextant::detail::CellSharing::join(*cell.obj, *x.obj, *y.obj); });
        });

        using sextant::Axes;
        using Self = SelfOf<Axes>;

        nb::class_<PyAxes> cls(m, "Axes", nb::is_weak_referenceable());
        bind_cell(cls);
        bind_plot2d<Axes>(cls);
        bind_secondary(m);
        cls.def("secondary_xaxis", [](PyAxes& a, AxisTransform transform) {
            return wrap<PySecondary>(a.st, read(a, [&](Axes& ax) { return ax.secondary_xaxis(std::move(transform)); }));
        }, "transform"_a, "Create a top secondary axis or replace its conversion on the same handle.")
            .def("secondary_yaxis", [](PyAxes& a, AxisTransform transform) {
                return wrap<PySecondary>(a.st, read(a, [&](Axes& ax) { return ax.secondary_yaxis(std::move(transform)); }));
            }, "transform"_a, "Create a right secondary axis or replace its conversion on the same handle.");

        static const std::string indicator_doc = opts_doc<sextant::InsetIndicatorOptions>(
            "indicate_inset(bounds, inset_ax, **opts)",
            "Outline (left, bottom, width, height) in data units and connect to a direct Cartesian inset.\n"
            "One parent object, excluded from autoscale and the legend. Removed with the inset.");
        static const std::string zoom_doc = opts_doc<sextant::InsetIndicatorOptions>(
            "indicate_inset_zoom(inset_ax, **opts)",
            "Like indicate_inset, following the inset's displayed limits on every draw.");
        cls.def("indicate_inset",
                [](Self self, const std::array<double, 4>& bounds, PyAxes& inset, const nb::kwargs& kw) {
                    same_figure(*self.p, inset, "indicate_inset()");
                    auto o = options<sextant::InsetIndicatorOptions>("indicate_inset()", kw);
                    return chain(self, [&](Axes& ax) { ax.indicate_inset(axes_rect(bounds), *inset.obj, o); });
                }, "bounds"_a, "inset_ax"_a, "opts"_a, indicator_doc.c_str())
            .def("indicate_inset_zoom",
                 [](Self self, PyAxes& inset, const nb::kwargs& kw) {
                     same_figure(*self.p, inset, "indicate_inset_zoom()");
                     auto o = options<sextant::InsetIndicatorOptions>("indicate_inset_zoom()", kw);
                     return chain(self, [&](Axes& ax) { ax.indicate_inset_zoom(*inset.obj, o); });
                 }, "inset_ax"_a, "opts"_a, zoom_doc.c_str())
            .def("_indicator_ids", [](PyAxes& a) {
                return read(a, [](Axes& ax) { return sextant::detail::CellAccess::indicator_ids(ax); });
            })
            .def("inset_indicator_count", [](PyAxes& a) {
                return read(a, [](Axes& ax) { return ax.inset_indicator_count(); });
            });
        bind_visible(cls, "set_inset_indicator_visible", "inset_indicator_visible", &Axes::inset_indicator_count,
                     &Axes::set_inset_indicator_visible, &Axes::inset_indicator_visible);

        static const std::string axline_doc = opts_doc<sextant::AxLineOptions>(
            "axline(value, **opts)",
            "A line across the frame at y = value (matplotlib's axhline), or at x = value with\n"
            "orientation='vertical' (axvline). It runs from from_ to to, fractions of the frame,\n"
            "whatever the limits. Automatic limits take value as a point on its axis. Not\n"
            "hovered or picked. ValueError for a non-finite value, from_ or to.\n"
            "Also axline(x, y, *, slope=...) and axline(x1, y1, x2, y2): see the next overloads.");
        static const std::string axline_slope_doc = opts_doc<sextant::AxLineOptions>(
            "axline(x, y, *, slope, coords='data', xcoords=None, ycoords=None, **opts)",
            "The infinite line through (x, y) with slope dy/dx (matplotlib's axline). With the\n"
            "point in data units it is the straight line of the data: it bends on a log or symlog\n"
            "axis. With a 'fraction' or 'pixels' coordinate it is a straight screen line, its slope\n"
            "the screen's (y up). orientation, from_ and to do not apply. Automatic limits take the\n"
            "point. ValueError for a non-finite number.");
        static const std::string axline_two_doc = opts_doc<sextant::AxLineOptions>(
            "axline(x1, y1, x2, y2, *, coords='data', xcoords=None, ycoords=None, **opts)",
            "The infinite line through two points, as above; equal x gives a vertical line.\n"
            "ValueError for a non-finite number or two equal points.");
        static const std::string grid_doc = opts_doc<sextant::GridOptions>("grid(enable=True, **opts)", "Grid lines.");
        static const std::string style_doc = opts_doc<sextant::AxesStyle>(
            "set_axes_style(**opts)",
            "Spines, ticks, labels and titles. Unnamed fields reset to their defaults.\n"
            "xtick_rotation and ytick_rotation are finite degrees counter-clockwise (2D only).\n"
            "spines takes a dict per edge: spines={\"top\": {\"on\": False}, \"left\": {\"color\": \"red\"}};\n"
            "on a twinx() its right edge (a twiny(): top) is the twin's own, drawn only when the host's is on.");
        static const std::string legend_doc =
            opts_doc<sextant::LegendOptions>("legend(**opts)", "Replace the cell legend. entries=None selects automatically; [] selects none.");
        static const std::string text_doc = opts_doc<sextant::TextOptions>(
            "text(s, x, y, *, coords='data', xcoords=None, ycoords=None, **opts)",
            "Text at (x, y), drawn over the data at a fixed pixel size. Each coordinate is in\n"
            "xcoords/ycoords (default: coords): 'data', 'fraction' of the plot frame or 'pixels', from its\n"
            "bottom-left corner. Never widens the auto limits; hidden while a data coordinate is\n"
            "out of view (unless clip_to_frame=True, which cuts it at the frame instead).\n"
            "TextOptions.zorder only affects text on Axes3D.");
        static const std::string annotate_doc = opts_doc<sextant::TextOptions>(
            "annotate(px, py, s, tx, ty, *, coords='data', xcoords=None, ycoords=None, arrow=None, **opts)",
            "Text at (tx, ty), placed as text() places it, with an arrow to the data point\n"
            "(px, py). arrow is a dict of ArrowOptions fields: head, tail, head_length,\n"
            "head_width, linewidth, color, linestyle, gap_text, gap_point, arc. Hidden while\n"
            "the point is out of view. TextOptions.zorder only affects text on Axes3D.");
        static const std::string colorbar_doc = opts_doc<sextant::ColorbarOptions>(
            "set_colorbar_style(**opts)", "Style shared by this axes' colorbars; a colorbar itself is asked for "
                                          "with colorbar=True on heatmap/scatter_z.");
        static const std::string pie_doc = opts_doc<sextant::PieOptions>(
            "pie(values, **opts)",
            "A pie chart (matplotlib's pie()): slice k is values[k]'s share of the circle (of the\n"
            "sum, or of 1 with normalize=False), from startangle degrees, centred at (cx, cy) in\n"
            "data units. labels and explode: one per slice or empty; explode is a fraction of the\n"
            "radius. autopct is a printf conversion of the percent ('%1.1f%%'). One legend entry\n"
            "per labelled slice; a press on slice k picks the pie with pick_index k. Turns the\n"
            "axis off and sets aspect 1, as matplotlib's does. ValueError for a negative or\n"
            "non-finite value, a sum of 0 (over 1 without normalize), labels or explode of another\n"
            "length, a negative explode, radius <= 0, inner outside [0, radius), or a bad autopct.");

        static const std::string xscale_doc = opts_doc<sextant::ScaleOptions>(
            "set_xscale(scale, **opts)",
            "The x axis' scale: 'linear', 'log' or 'symlog' (linear within +-linthresh, so it\n"
            "takes 0 and negatives). Limits stay in data units. ValueError for options the\n"
            "scale cannot use, and for log/symlog on an axes holding a heatmap.");
        static const std::string yscale_doc =
            opts_doc<sextant::ScaleOptions>("set_yscale(scale, **opts)", "set_xscale() for the y axis.");

        bind_visible(cls, "set_axline_visible", "axline_visible", &Axes::axline_count, &Axes::set_axline_visible,
                     &Axes::axline_visible);
        bind_visible(cls, "set_text_visible", "text_visible", &Axes::text_count, &Axes::set_text_visible,
                     &Axes::text_visible);
        bind_visible(cls, "set_pie_visible", "pie_visible", &Axes::pie_count, &Axes::set_pie_visible,
                     &Axes::pie_visible);
        cls.def("pie",
                [](Self self, const Vec& values, const nb::kwargs& kw) {
                    auto o = options<sextant::PieOptions>("pie()", kw);
                    return chain(self, [&](Axes& ax) { ax.pie(values.span(), std::move(o)); });
                },
                "values"_a, "opts"_a, pie_doc.c_str())
            .def("pie_count", [](PyAxes& a) { return read(a, [](Axes& ax) { return ax.pie_count(); }); })
            .def("pie_data",
                 [](PyAxes& a, std::int64_t i) {
                     return to_python(read(a, [&](Axes& ax) { return ax.pie_data(index(i, ax.pie_count())); }));
                 },
                 "i"_a)
            .def("set_pie_data",
                 [](Self self, std::int64_t i, const PyPieData d) {
                     const sextant::PieData cd = d.to_cpp();
                     return chain(self, [&](Axes& ax) { ax.set_pie_data(index(i, ax.pie_count()), cd); });
                 },
                 "i"_a, "data"_a,
                 "Replace pie i's values, labels and explode (checked as pie()); the slices' angles\n"
                 "follow, the options stay.")
            .def("set_pie_data",
                 [](Self self, std::int64_t i, const Vec& values, std::optional<std::vector<std::string>> labels,
                    const std::optional<Vec>& explode) {
                     return chain(self, [&](Axes& ax) {
                         const std::size_t k = index(i, ax.pie_count());
                         sextant::PieData cur = ax.pie_data(k);
                         cur.values.assign(values.span().begin(), values.span().end());
                         if (labels) cur.labels = std::move(*labels);
                         if (explode) cur.explode.assign(explode->span().begin(), explode->span().end());
                         ax.set_pie_data(k, cur);
                     });
                 },
                 "i"_a, "values"_a, "labels"_a = nb::none(), "explode"_a = nb::none(),
                 "New values; labels and explode keep theirs unless given (the count must then hold).");

        // --- reference lines and spans -----------------------------------
        cls.def("axline",
                 [](Self self, double value, const nb::kwargs& kw) {
                     auto o = options<sextant::AxLineOptions>("axline()", kw);
                     return chain(self, [&](Axes& ax) { ax.axline(value, std::move(o)); });
                 },
                 "value"_a, "opts"_a, axline_doc.c_str())
            .def("axline",
                 [](Self self, double x, double y, double slope, Coords coords, std::optional<Coords> xcoords,
                    std::optional<Coords> ycoords, const nb::kwargs& kw) {
                     auto o = options<sextant::AxLineOptions>("axline()", kw);
                     return chain(self, [&](Axes& ax) {
                         ax.axline(pos(x, xcoords.value_or(coords)), pos(y, ycoords.value_or(coords)), slope,
                                   std::move(o));
                     });
                 },
                 "x"_a, "y"_a, nb::kw_only(), "slope"_a, "coords"_a = Coords::Data, "xcoords"_a = nb::none(),
                 "ycoords"_a = nb::none(), "opts"_a, axline_slope_doc.c_str())
            .def("axline",
                 [](Self self, double x1, double y1, double x2, double y2, Coords coords,
                    std::optional<Coords> xcoords, std::optional<Coords> ycoords, const nb::kwargs& kw) {
                     auto o = options<sextant::AxLineOptions>("axline()", kw);
                     return chain(self, [&](Axes& ax) {
                         ax.axline(pos(x1, xcoords.value_or(coords)), pos(y1, ycoords.value_or(coords)),
                                   pos(x2, xcoords.value_or(coords)), pos(y2, ycoords.value_or(coords)), std::move(o));
                     });
                 },
                 "x1"_a, "y1"_a, "x2"_a, "y2"_a, nb::kw_only(), "coords"_a = Coords::Data, "xcoords"_a = nb::none(),
                 "ycoords"_a = nb::none(), "opts"_a, axline_two_doc.c_str())
            .def("axline_count", [](PyAxes& a) { return read(a, [](Axes& ax) { return ax.axline_count(); }); })
            .def("axline_data",
                 [](PyAxes& a, std::int64_t i) {
                     return to_python(read(a, [&](Axes& ax) { return ax.axline_data(index(i, ax.axline_count())); }));
                 },
                 "i"_a)
            .def("set_axline_data",
                 [](Self self, std::int64_t i, const PyAxLineData& d) {
                     const sextant::AxLineData cd = d.to_cpp();
                     return chain(self, [&](Axes& ax) { ax.set_axline_data(index(i, ax.axline_count()), cd); });
                 },
                 "i"_a, "data"_a)
            .def("set_axline_data",
                 [](Self self, std::int64_t i, double value) {
                     return chain(self, [&](Axes& ax) { ax.set_axline_data(index(i, ax.axline_count()), {value}); });
                 },
                 "i"_a, "value"_a, "Move reference line i to this value (mode 'value'; validated as axline()).")

            // --- text ----------------------------------------------------------
            .def("text",
                 [](Self self, std::string s, double x, double y, Coords coords, std::optional<Coords> xcoords,
                    std::optional<Coords> ycoords, const nb::kwargs& kw) {
                     auto o = options<sextant::TextOptions>("text()", kw);
                     return chain(self, [&](Axes& ax) {
                         ax.text(s, pos(x, xcoords.value_or(coords)), pos(y, ycoords.value_or(coords)), std::move(o));
                     });
                 },
                 "s"_a, "x"_a, "y"_a, nb::kw_only(), "coords"_a = Coords::Data, "xcoords"_a = nb::none(),
                 "ycoords"_a = nb::none(), "opts"_a, text_doc.c_str())
            .def("annotate",
                 [](Self self, double px, double py, std::string s, double tx, double ty, Coords coords,
                    std::optional<Coords> xcoords, std::optional<Coords> ycoords, ArrowArg arrow,
                    const nb::kwargs& kw) {
                     auto o = options<sextant::TextOptions>("annotate()", kw);
                     auto a = options_arg<sextant::ArrowOptions>(arrow, "annotate()", "arrow");
                     return chain(self, [&](Axes& ax) {
                         ax.annotate(px, py, s, pos(tx, xcoords.value_or(coords)), pos(ty, ycoords.value_or(coords)),
                                     std::move(o), std::move(a));
                     });
                 },
                 "px"_a, "py"_a, "s"_a, "tx"_a, "ty"_a, nb::kw_only(), "coords"_a = Coords::Data,
                 "xcoords"_a = nb::none(), "ycoords"_a = nb::none(), "arrow"_a.none() = nb::none(), "opts"_a,
                 annotate_doc.c_str())
            .def("text_count", [](PyAxes& a) { return read(a, [](Axes& ax) { return ax.text_count(); }); })
            .def("text_data",
                 [](PyAxes& a, std::int64_t i) {
                     return to_python(read(a, [&](Axes& ax) { return ax.text_data(index(i, ax.text_count())); }));
                 },
                 "i"_a, "text() and annotate() alike.")
            .def("set_text_data",
                 [](Self self, std::int64_t i, const PyTextData& d) {
                     const sextant::TextData cd = d.to_cpp();
                     return chain(self, [&](Axes& ax) { ax.set_text_data(index(i, ax.text_count()), cd); });
                 },
                 "i"_a, "data"_a,
                 "Replace text i's string, position and arrow (arrow=True on a text() gives it\n"
                 "default arrow options).")
            .def("set_text_data",
                 [](Self self, std::int64_t i, std::string s, double x, double y, std::optional<Coords> coords,
                    std::optional<Coords> xcoords, std::optional<Coords> ycoords) {
                     return chain(self, [&](Axes& ax) {
                         const std::size_t k = index(i, ax.text_count());
                         const sextant::TextData cur = ax.text_data(k);
                         const Coords cx = xcoords ? *xcoords : coords ? *coords : cur.x.space;
                         const Coords cy = ycoords ? *ycoords : coords ? *coords : cur.y.space;
                         ax.set_text_data(k, s, pos(x, cx), pos(y, cy));
                     });
                 },
                 "i"_a, "s"_a, "x"_a, "y"_a, nb::kw_only(), "coords"_a = nb::none(), "xcoords"_a = nb::none(),
                 "ycoords"_a = nb::none(),
                 "The string and position only; an annotation keeps its arrow and point. A\n"
                 "coordinate keeps its current coords unless coords/xcoords/ycoords says otherwise.")

            // --- decoration ------------------------------------------------
            .def("set_title",
                 [](Self self, std::string text, float fontsize) {
                     return chain(self, [&](Axes& ax) { ax.set_title(text, fontsize); });
                 },
                 "text"_a, "fontsize"_a = 18.0f)
            .def("set_xtitle",
                 [](Self self, std::string text, float fontsize) {
                     return chain(self, [&](Axes& ax) { ax.set_xtitle(text, fontsize); });
                 },
                 "text"_a, "fontsize"_a = 16.5f)
            .def("set_ytitle",
                 [](Self self, std::string text, float fontsize) {
                     return chain(self, [&](Axes& ax) { ax.set_ytitle(text, fontsize); });
                 },
                 "text"_a, "fontsize"_a = 16.5f)
            .def("set_xlim",
                 [](Self self, double lo, double hi) { return chain(self, [&](Axes& ax) { ax.set_xlim(lo, hi); }); },
                 "lo"_a, "hi"_a)
            .def("set_ylim",
                 [](Self self, double lo, double hi) { return chain(self, [&](Axes& ax) { ax.set_ylim(lo, hi); }); },
                 "lo"_a, "hi"_a)
            .def("set_xlim_auto", [](Self self) { return chain(self, [](Axes& ax) { ax.set_xlim_auto(); }); },
                 "Let x follow the data again, for the whole share group.")
            .def("set_ylim_auto", [](Self self) { return chain(self, [](Axes& ax) { ax.set_ylim_auto(); }); },
                 "Let y follow the data again, for the whole share group.")
            .def("set_xmargin",
                 [](Self self, double margin) { return chain(self, [&](Axes& ax) { ax.set_xmargin(margin); }); },
                 "margin"_a, "Automatic x padding at each end as a fraction of the scaled span (finite, >= 0).")
            .def("set_ymargin",
                 [](Self self, double margin) { return chain(self, [&](Axes& ax) { ax.set_ymargin(margin); }); },
                 "margin"_a, "Automatic y padding at each end as a fraction of the scaled span (finite, >= 0).")
            .def("grid",
                 [](Self self, bool enable, const nb::kwargs& kw) {
                     auto o = options<sextant::GridOptions>("grid()", kw);
                     return chain(self, [&](Axes& ax) { ax.grid(enable, o); });
                 },
                 "enable"_a = true, "opts"_a, grid_doc.c_str())
            .def("set_axes_style",
                 [](Self self, const nb::kwargs& kw) {
                     auto o = options<sextant::AxesStyle>("set_axes_style()", kw);
                     return chain(self, [&](Axes& ax) { ax.set_axes_style(std::move(o)); });
                 },
                 "opts"_a, style_doc.c_str())
            .def("legend",
                 [](Self self, const nb::kwargs& kw) {
                     auto o = options<sextant::LegendOptions>("legend()", kw);
                     return chain(self, [&](Axes& ax) { ax.legend(std::move(o)); });
                 },
                 "opts"_a, legend_doc.c_str())
            .def("_legend_flags", [](PyAxes& a) {
                return read(a, [](Axes& ax) { return sextant::detail::CellAccess::legend_flags(ax); });
            })
            .def("_legend_labels", [](PyAxes& a) {
                return read(a, [](Axes& ax) { return sextant::detail::CellAccess::legend_labels(ax); });
            })
            .def("_sampling_view", [](PyAxes& a, bool x, bool limits) {
                return read(a, [x, limits](Axes& ax) {
                    auto [domain, scale, s] = sextant::detail::CellAccess::sampling_view(ax, x, limits);
                    return std::make_tuple(domain, scale, s.base, s.linthresh, s.linscale);
                });
            }, "x"_a, "limits"_a)
            .def("_replay_clear", [](Self self) {
                return chain(self, [](Axes& ax) { sextant::detail::CellAccess::replay_clear(ax); });
            })
            .def("_rebind_legend", [](Self self, const nb::kwargs& kw) {
                auto o = options<sextant::LegendOptions>("legend()", kw);
                return chain(self, [&](Axes& ax) { sextant::detail::CellAccess::rebind_legend(ax, std::move(o)); });
            })
            .def("_reverse_legend", [](Self self) {
                return chain(self, [](Axes& ax) { sextant::detail::CellAccess::reverse_legend(ax); });
            })
            .def("remove_legend", [](Self self) { return chain(self, [](Axes& ax) { ax.remove_legend(); }); },
                 "Remove the cell's legend.")
            .def("set_colorbar_style",
                 [](Self self, const nb::kwargs& kw) {
                     auto o = options<sextant::ColorbarOptions>("set_colorbar_style()", kw);
                     return chain(self, [&](Axes& ax) { ax.set_colorbar_style(std::move(o)); });
                 },
                 "opts"_a, colorbar_doc.c_str())
            .def("set_xtick_count",
                 [](Self self, int count) { return chain(self, [&](Axes& ax) { ax.set_xtick_count(count); }); },
                 "count"_a,
                 "Target for automatic x ticks in the share group (positive, default 7). Explicit ticks win.")
            .def("set_ytick_count",
                 [](Self self, int count) { return chain(self, [&](Axes& ax) { ax.set_ytick_count(count); }); },
                 "count"_a, "set_xtick_count() for the y axis.")
            .def("set_xticks",
                 [](Self self, const Vec& positions, std::vector<std::string> labels) {
                     return chain(self, [&](Axes& ax) { ax.set_xticks(positions.span(), std::move(labels)); });
                 },
                 "positions"_a, "labels"_a = std::vector<std::string>{})
            .def("set_yticks",
                 [](Self self, const Vec& positions, std::vector<std::string> labels) {
                     return chain(self, [&](Axes& ax) { ax.set_yticks(positions.span(), std::move(labels)); });
                 },
                 "positions"_a, "labels"_a = std::vector<std::string>{})
            .def("set_xscale",
                 [](Self self, sextant::Scale scale, const nb::kwargs& kw) {
                     auto o = options<sextant::ScaleOptions>("set_xscale()", kw);
                     return chain(self, [&](Axes& ax) { ax.set_xscale(scale, o); });
                 },
                 "scale"_a, "opts"_a, xscale_doc.c_str())
            .def("set_yscale",
                 [](Self self, sextant::Scale scale, const nb::kwargs& kw) {
                     auto o = options<sextant::ScaleOptions>("set_yscale()", kw);
                     return chain(self, [&](Axes& ax) { ax.set_yscale(scale, o); });
                 },
                 "scale"_a, "opts"_a, yscale_doc.c_str())
            .def("set_xtick_format",
                 [](Self self, std::string fmt) { return chain(self, [&](Axes& ax) { ax.set_xtick_format(fmt); }); },
                 "fmt"_a,
                 "printf's format for one double, used for every x tick label: exactly one %f, %F,\n"
                 "%e, %E, %g or %G (flags, width, precision allowed) plus any %% and other text:\n"
                 "'%.1f', '%.0f%%', '$%.2g$ s'. ValueError otherwise. '' restores the default.")
            .def("set_ytick_format",
                 [](Self self, std::string fmt) { return chain(self, [&](Axes& ax) { ax.set_ytick_format(fmt); }); },
                 "fmt"_a, "set_xtick_format() for the y axis.")
            .def("set_color_cycle",
                 [](Self self, std::vector<sextant::Color> colors) {
                     return chain(self, [&](Axes& ax) { ax.set_color_cycle(std::move(colors)); });
                 },
                 "colors"_a,
                 "The colors an unset `color` takes in turn: line(), scatter(), bar(), hist(),\n"
                 "fill(), stack() and bar_stack() (one per layer), quiver() without c, axline()\n"
                 "(not axspan()).\n"
                 "Restarts from the first; [] restores the default, matplotlib's tab10. Objects\n"
                 "already plotted keep theirs. A twin shares its host's cycle.")
            .def("sharex",
                 [](Self self, PyAxes& other) {
                     same_figure(*self.p, other, "sharex()");
                     return chain(self, [&](Axes& ax) { ax.sharex(*other.obj); });
                 },
                 "other"_a,
                 "Share the x axis with `other` (and every axes it shares it with): one set of\n"
                 "limits and one scale, moved together by setters, pan and zoom; this axes takes\n"
                 "other's. Inner tick labels hide by themselves (AxesStyle.show_xtick_labels).\n"
                 "ValueError for another figure's axes, or a heatmap's axes taking a log/symlog\n"
                 "scale. There is no unsharing.")
            .def("sharey",
                 [](Self self, PyAxes& other) {
                     same_figure(*self.p, other, "sharey()");
                     return chain(self, [&](Axes& ax) { ax.sharey(*other.obj); });
                 },
                 "other"_a, "sharex() for the y axis.")
            .def("twinx",
                 [](PyAxes& a) {
                     return wrap<PyAxes>(a.st, read(a, [](Axes& ax) { return ax.twinx(); }));
                 },
                 "A second axes over this one's frame, sharing its x axis, its own y axis on the\n"
                 "right. The same object on every call. The cell's title, legend and colorbars\n"
                 "stay this axes' (set_title()/legend() on the twin set them; the legend lists\n"
                 "both axes' series); the twin continues this axes' color cycle. ValueError on a\n"
                 "twin.")
            .def("twiny",
                 [](PyAxes& a) {
                     return wrap<PyAxes>(a.st, read(a, [](Axes& ax) { return ax.twiny(); }));
                 },
                 "twinx() with the axes swapped: shares the y axis, its own x axis at the top.")
            .def("set_aspect",
                 [](Self self, double ratio, sextant::Adjustable adjustable) {
                     return chain(self, [&](Axes& ax) { ax.set_aspect(ratio, adjustable); });
                 },
                 "ratio"_a, "adjustable"_a = sextant::Adjustable::Box,
                 "Draw one y unit `ratio` times as long as one x unit (1: equal; 0: auto, fill the\n"
                 "frame), in the scales' units. adjustable='box' shrinks the frame, 'datalim'\n"
                 "widens one axis' limits as drawn. ValueError for a negative or non-finite ratio,\n"
                 "on a twin, and for 'datalim' when both axes are shared. cla() resets it.")
            .def("set_axis_visible",
                 [](Self self, bool on) { return chain(self, [&](Axes& ax) { ax.set_axis_visible(on); }); },
                 "on"_a = true,
                 "Draw the axis or not, as matplotlib's axis('off'): off hides the spines, tick marks\n"
                 "and labels, the x/y titles, the grid and the background fill, and the layout gives\n"
                 "their room to the frame. The data, title, legend, colorbars and texts stay, as do\n"
                 "pan, zoom and hover; the style setters keep their values. On a twin, its own layer\n"
                 "only. pie() turns it off; cla() turns it back on.")
            .def("axis_visible", [](PyAxes& a) { return read(a, [](Axes& ax) { return ax.axis_visible(); }); })
            .def("set_xaxis_visible",
                 [](Self self, bool on) { return chain(self, [&](Axes& ax) { ax.set_xaxis_visible(on); }); },
                 "on"_a = true,
                 "Draw the x axis or not: off hides its spine (the frame edge it lies on, or its line\n"
                 "across the frame), tick marks and labels, title and grid lines, and the layout gives\n"
                 "their room to the frame. The y axis, the other spines and the background stay. On a\n"
                 "twin, its own layer only. set_axis_visible() sets both; cla() turns both back on.")
            .def("set_yaxis_visible",
                 [](Self self, bool on) { return chain(self, [&](Axes& ax) { ax.set_yaxis_visible(on); }); },
                 "on"_a = true, "set_xaxis_visible() for the y axis.")
            .def("xaxis_visible", [](PyAxes& a) { return read(a, [](Axes& ax) { return ax.xaxis_visible(); }); })
            .def("yaxis_visible", [](PyAxes& a) { return read(a, [](Axes& ax) { return ax.yaxis_visible(); }); })

            // --- read-back -------------------------------------------------
            .def("title", [](PyAxes& a) { return read(a, [](Axes& ax) { return ax.title(); }); })
            .def("xtitle", [](PyAxes& a) { return read(a, [](Axes& ax) { return ax.xtitle(); }); })
            .def("ytitle", [](PyAxes& a) { return read(a, [](Axes& ax) { return ax.ytitle(); }); })
            .def("xlim", [](PyAxes& a) { return read(a, [](Axes& ax) { return ax.xlim(); }); },
                 "The x limits as drawn: set_xlim()'s, or the data's auto scale.")
            .def("ylim", [](PyAxes& a) { return read(a, [](Axes& ax) { return ax.ylim(); }); })
            .def("xscale", [](PyAxes& a) { return read(a, [](Axes& ax) { return ax.xscale(); }); })
            .def("yscale", [](PyAxes& a) { return read(a, [](Axes& ax) { return ax.yscale(); }); })
            .def("aspect", [](PyAxes& a) { return read(a, [](Axes& ax) { return ax.aspect(); }); },
                 "set_aspect()'s ratio; 0 is auto.")
            .def("adjustable", [](PyAxes& a) { return read(a, [](Axes& ax) { return ax.adjustable(); }); });
    }

    void bind_plane(nb::module_& m) {
        using sextant::Plane2D;
        using Self = SelfOf<Plane2D>;

        nb::class_<PyPlane> cls(m, "Plane2D", nb::is_weak_referenceable(),
                                "A 2D plane in a 3D scene (Axes3D.plane()), carrying the 2D plot kinds in the\n"
                                "parent's data coordinates along its two axes: xy -> (x, y), yz -> (y, z),\n"
                                "zx -> (z, x). Limits, ticks and titles belong to the parent.");
        bind_plot2d<Plane2D>(cls);
        cls.def("set_offset",
                [](Self self, double offset) { return chain(self, [&](Plane2D& p) { p.set_offset(offset); }); },
                "offset"_a, "Position along the plane's normal axis, in data units.")
            .def("set_alpha",
                 [](Self self, float alpha) { return chain(self, [&](Plane2D& p) { p.set_alpha(alpha); }); },
                 "alpha"_a, "Whole-plane opacity; multiplies the objects' own alpha.")
            .def("id", [](PyPlane& p) { return read(p, [](Plane2D& pl) { return pl.id(); }); },
                 "The plane's id, as events' pick_plane names it and Axes3D.remove_plane() takes it.")
            .def("orientation", [](PyPlane& p) { return read(p, [](Plane2D& pl) { return pl.orientation(); }); })
            .def("offset", [](PyPlane& p) { return read(p, [](Plane2D& pl) { return pl.offset(); }); });
    }

    void bind_derived(nb::module_& m) {
        using sextant::Axes;
        using sextant::Plane2D;

        constexpr auto hist_sig = "hist(ax, data, bins=10, *, density=False, cumulative=False, range=None, "
                                  "edges=None, weights=None, **opts)";
        static const std::string hist_doc = opts_doc<BarOptions>(
            hist_sig, "Draw bars at the bin centres. Increasing edges override bins and range; weights\n"
                      "give one weight per sample. Non-finite data and NaN weights are skipped. width is\n"
                      "a fraction of each bin width, default 1.0 (bins touch). Read heights with bar_data().\n"
                      "Returns ax.");
        static const std::string hist_plane_doc = opts_doc<BarOptions>(hist_sig, "The same on a Plane2D. Returns ax.");
        static const std::string hist_polar_doc = opts_doc<BarOptions>(
            hist_sig, "On PolarAxes, angles wrap into one turn from the first edge (default range 0 to 2*pi\n"
                      "radians). Vertical bars only. Returns ax.");
        constexpr auto ecdf_sig = "ecdf(target, data, *, weights=None, complementary=False, **opts)";
        static const std::string ecdf_doc = opts_doc<LineOptions>(
            ecdf_sig, "Draw the empirical cumulative distribution as a stepped line, or its complement\n"
                      "(1 - CDF). Non-finite data and NaN weights are skipped. The weights must have a\n"
                      "nonzero total. Read the sorted steps with line_data(). Returns target.");
        static const std::string ecdf_plane_doc = opts_doc<LineOptions>(ecdf_sig, "The same on a Plane2D. Returns target.");
        static const std::string hist2d_doc = opts_doc<sextant::Hist2dOptions>(
            "hist2d(ax, x, y, **opts)",
            "A 2D histogram of the points (x[i], y[i]) drawn on ax as a heatmap (a heatmap_rec when\n"
            "x_edges or y_edges are given). heatmap_data() reads the bins as (nx, ny). Returns ax.");
        constexpr auto hex_sig = "hist_hex(target, x, y, **opts)";
        static const std::string hex_doc = opts_doc<sextant::HistHexOptions>(
            hex_sig, "Count finite pairs in hexagons. xbins defaults to 100; ybins to max(1, floor(xbins / sqrt(3))).\n"
                     "cmin omits counts below it; no bins left adds nothing. heatmap_tri_data() gives six vertices\n"
                     "per bin, each with its count. Returns target.");
        static const std::string hex_plane_doc = opts_doc<sextant::HistHexOptions>(
            hex_sig, "The same on a Plane2D, over its (u, v). Returns target.");
        constexpr auto box_sig = "box_whisker(target, data, **opts)";
        static const std::string box_doc = opts_doc<sextant::BoxWhiskerOptions>(
            box_sig, "One sample or a list of samples. Non-finite values are skipped. Returns BoxWhiskerParts:\n"
                     "one box id (one per group with colors); outlier and mean ids omit empty series.\n"
                     "No finite samples gives three empty lists. whis_percentiles overrides whis.");
        static const std::string box_plane_doc = opts_doc<sextant::BoxWhiskerOptions>(
            box_sig, "The same on a Plane2D. Returns BoxWhiskerParts.");
        constexpr auto violin_sig = "violin(target, data, **opts)";
        static const std::string violin_doc = opts_doc<sextant::ViolinOptions>(
            violin_sig, "One sample or a list of samples. Gaussian density with Scott's bandwidth or a factor\n"
                        "times the sample standard deviation. Non-finite values are skipped. ViolinParts.bodies\n"
                        "lists one fill id per sample (hidden for empty or constant samples); lines lists the\n"
                        "scatter ids for medians and ranges, one per sample with colors, else one together.");
        static const std::string violin_plane_doc = opts_doc<sextant::ViolinOptions>(
            violin_sig, "The same on a Plane2D. Returns ViolinParts.");
        // Two overloads: nanobind shows a docstring once when they are equal.
        static const std::string imshow_doc = opts_doc<HeatmapOptions>(
            "imshow(target, data, **opts)",
            "Image data (rows, cols) over x in [0, cols], y in [0, rows]. hint_labels follow image\n"
            "order on input. Read-back, updates and picks use heatmap order (cols, rows). Returns target.");
        static const std::string imshow_plane_doc = opts_doc<HeatmapOptions>(
            "imshow(target, data, **opts)", "The same on a Plane2D, over its (u, v). Returns target.");

        // sextant's derived layer (<sextant/derived.h>): free functions, target first.
        const auto bind_hist = [&](auto fn, const std::string& doc) {
            m.def("hist", fn, "ax"_a, "data"_a, "bins"_a = 10, nb::kw_only(), "density"_a = false,
                  "cumulative"_a = false, "range"_a = nb::none(), "edges"_a = nb::none(), "weights"_a = nb::none(),
                  "opts"_a, doc.c_str());
        };
        bind_hist(&hist_on<Axes>, hist_doc);
        bind_hist(&hist_on<Plane2D>, hist_plane_doc);
        bind_hist(&hist_on<sextant::PolarAxes>, hist_polar_doc);
        m.def("ecdf", &ecdf_on<Axes>, "target"_a, "data"_a, nb::kw_only(), "weights"_a = nb::none(),
              "complementary"_a = false, "opts"_a, ecdf_doc.c_str());
        m.def("ecdf", &ecdf_on<Plane2D>, "target"_a, "data"_a, nb::kw_only(), "weights"_a = nb::none(),
              "complementary"_a = false, "opts"_a, ecdf_plane_doc.c_str());
        m.def("hist2d", &hist2d_on, "ax"_a, "x"_a, "y"_a, "opts"_a, hist2d_doc.c_str());
        m.def("hist_hex", &hist_hex_on<Axes>, "target"_a, "x"_a, "y"_a, "opts"_a, hex_doc.c_str());
        m.def("hist_hex", &hist_hex_on<Plane2D>, "target"_a, "x"_a, "y"_a, "opts"_a, hex_plane_doc.c_str());
        m.def("box_whisker", &boxes_on<Axes>, "target"_a, "data"_a, "opts"_a, box_doc.c_str());
        m.def("box_whisker", &boxes_on<Plane2D>, "target"_a, "data"_a, "opts"_a, box_plane_doc.c_str());
        m.def("violin", &violin_on<Axes>, "target"_a, "data"_a, "opts"_a, violin_doc.c_str());
        m.def("violin", &violin_on<Plane2D>, "target"_a, "data"_a, "opts"_a, violin_plane_doc.c_str());
        m.def("imshow", &imshow_on<Axes>, "target"_a, "data"_a, "opts"_a, imshow_doc.c_str());
        m.def("imshow", &imshow_on<Plane2D>, "target"_a, "data"_a, "opts"_a, imshow_plane_doc.c_str());
    }
} // namespace sextant_py
