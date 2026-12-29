#include "options.h"
#include "wrappers.h"

#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/vector.h>

#include <cctype>
#include <cstdint>
#include <optional>
#include <string>
#include <type_traits>

namespace sextant_py {
    namespace {
        // savefig(): a path or a file object in; the SVG report, or None, out.
        using PathOrFile = nb::typed<nb::object, Named<"str | os.PathLike[str] | typing.IO[typing.Any]">>;
        using PathLike = nb::typed<nb::object, Named<"str | os.PathLike[str]">>;
        using SaveResult = nb::typed<nb::object, std::optional<sextant::SvgSaveReport>>;

        sextant::FigureOptions figure_options(const nb::kwargs& kw) {
            return options<sextant::FigureOptions>("Figure()", kw);
        }

        // Keep the array alive across the native call. Only integer RGB(A) uses byte scaling.
        template <class Fn>
        void with_image(nb::handle x, Fn consume) {
            auto np = nb::module_::import_("numpy");
            nb::object a = np.attr("asanyarray")(x);
            const auto shape = nb::cast<nb::tuple>(a.attr("shape"));
            if (shape.size() != 2 && shape.size() != 3)
                throw nb::type_error("Expected image shape (rows, cols) or (rows, cols, 3 or 4)");
            const int rows = nb::cast<int>(shape[0]), cols = nb::cast<int>(shape[1]);
            const int ch = shape.size() == 3 ? nb::cast<int>(shape[2]) : 1;
            if (shape.size() == 3 && ch != 3 && ch != 4)
                throw nb::value_error("RGB(A) images must have 3 or 4 channels");
            const auto kind = nb::cast<std::string>(a.attr("dtype").attr("kind"));
            const bool integer_rgb = ch > 1 && (kind == "i" || kind == "u");
            const auto ma = np.attr("ma");
            const bool masked = nb::cast<bool>(ma.attr("is_masked")(a));
            if (masked) {
                a = ma.attr("filled")(a.attr("astype")(np.attr("float64")), np.attr("nan"));
                if (integer_rgb) a = np.attr("divide")(np.attr("clip")(a, 0, 255), 255.0);
            }
            a = np.attr("asarray")(a);
            if (integer_rgb && !masked) {
                if (nb::cast<std::string>(a.attr("dtype").attr("name")) != "uint8")
                    a = np.attr("clip")(a, 0, 255);
                a = np.attr("ascontiguousarray")(a, np.attr("uint8"));
                const auto bytes = nb::cast<nb::ndarray<const unsigned char, nb::c_contig, nb::device::cpu>>(a);
                consume(std::span<const unsigned char>(bytes.data(), bytes.size()), rows, cols, ch);
            } else {
                const auto grid = nb::cast<Grid>(a);
                consume(grid.span(), rows, cols, ch);
            }
        }

        // Where show() should not block: a REPL, `python -i`, IPython/Jupyter.
        bool interactive_session() {
            nb::module_ sys = nb::module_::import_("sys");
            if (nb::hasattr(sys, "ps1")) return true;
            if (nb::cast<int>(sys.attr("flags").attr("interactive"))) return true;
            nb::dict modules = nb::borrow<nb::dict>(sys.attr("modules"));
            if (modules.contains("IPython")) {
                nb::object get = nb::getattr(modules["IPython"], "get_ipython", nb::none());
                if (!get.is_none() && !get().is_none()) return true;
            }
            return false;
        }

        nb::bytes as_bytes(const std::vector<std::uint8_t>& v) {
            return nb::bytes(reinterpret_cast<const char*>(v.data()), v.size());
        }

        template <class F>
        auto call(PyFigure& self, F&& f) {
            return locked(*self.st, [&] { return f(*self.st->fig); });
        }

        template <class T>
        void remove_axes(PyFigure& self, const Wrapped<T>& ax) {
            if (ax.st != self.st) throw nb::value_error("remove_axes(): axes belong to a different figure");
            call(self, [&](sextant::Figure& f) {
                f.remove_axes(ax.obj);
                auto& hosts = self.st->hosts;
                // Retire the whole subtree, never the host of a removed twin.
                std::erase_if(hosts, [](const auto& entry) {
                    return std::visit([](const auto& p) { return !sextant::detail::CellAccess::attached(*p); },
                                      entry.second);
                });
                self.st->explicitly_emptied = hosts.empty();
            });
        }

        template <class T>
        std::string opts_doc(const char* signature, const char* text) {
            return std::string(signature) + "\n\n" + text + "\n\nKeyword options (" + Fields<T>::name +
                   "): " + field_names<T>() + ".";
        }

        // A window shown in an interactive session keeps working between
        // statements: in IPython through its inputhook machinery
        // (sextant/_interactive.py), in the plain REPL through PyOS_InputHook.
        void keep_interactive_windows_live() {
            if (nb::cast<bool>(nb::module_::import_("sextant._interactive").attr("enable_ipython")())) return;
            install_input_hook();
        }

        // What _repr_png_/_repr_svg_ offer; set_repr_formats(). GIL-protected.
        bool g_repr_png = true, g_repr_svg = false;

        enum class Format { Png, Svg };

        Format parse_format(std::string f) {
            for (char& c : f) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (!f.empty() && f[0] == '.') f.erase(0, 1);
            if (f == "png") return Format::Png;
            if (f == "svg") return Format::Svg;
            throw nb::value_error(("unknown format '" + f + "'; sextant writes 'png' and 'svg'").c_str());
        }

        sextant::Figure::StyleDetail parse_style_detail(std::string d) {
            std::string low = d;
            for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (low == "style") return sextant::Figure::StyleDetail::Style;
            if (low == "state") return sextant::Figure::StyleDetail::State;
            throw nb::value_error(("unknown detail '" + d + "'; a style file holds 'style' or 'state'").c_str());
        }

        std::string fspath_of(nb::handle fname, const char* who) {
            nb::object fs = nb::module_::import_("os").attr("fspath")(fname);
            if (!nb::isinstance<nb::str>(fs))
                throw nb::type_error((std::string(who) + ": a str path or a text-named PathLike, please").c_str());
            return nb::cast<std::string>(fs);
        }

        float raster_dpi(nb::handle v, const std::string& ctx) {
            // Real includes numpy scalars and fractions, but not Decimal. Don't
            // coerce strings, booleans or complex numbers to a resolution.
            const auto bad = [&] {
                return nb::value_error((ctx + ": raster_res dpi must be a finite positive number").c_str());
            };
            if (PyBool_Check(v.ptr()) ||
                (!nb::isinstance(v, nb::module_::import_("numbers").attr("Real")) &&
                 !nb::isinstance(v, nb::module_::import_("decimal").attr("Decimal"))))
                throw nb::type_error((ctx + ": raster_res dpi must be a real number").c_str());
            const double dpi = PyFloat_AsDouble(v.ptr());
            if (dpi == -1 && PyErr_Occurred()) {
                if (!PyErr_ExceptionMatches(PyExc_OverflowError)) throw nb::python_error();
                PyErr_Clear();
                throw bad();
            }
            // The builder checks finiteness and positivity at float precision.
            return static_cast<float>(dpi);
        }

        SaveResult save_svg(PyFigure& self, nb::handle file, const std::string& path, int width, int height,
                            const nb::kwargs& kw, std::optional<float> initial_dpi = {}) {
            SvgOptions o(*self.st);
            if (initial_dpi) o.raster_res(*initial_dpi);
            apply(o, kw, "savefig()");
            if (!file.is_valid())
                return nb::cast(call(self, [&](sextant::Figure& f) { return f.savefig_svg(path, o, width, height); }));
            auto r = call(self, [&](sextant::Figure& f) { return f.render_svg(o, width, height); });
            // A text stream takes str, anything else bytes.
            nb::object io = nb::module_::import_("io");
            if (nb::isinstance(file, io.attr("TextIOBase")))
                file.attr("write")(nb::str(r.svg.data(), r.svg.size()));
            else
                file.attr("write")(nb::bytes(r.svg.data(), r.svg.size()));
            return nb::cast(std::move(r.report));
        }
    } // namespace

    void SvgOptions::set_rule(SvgOptions& o, nb::handle v, const std::string& ctx, const std::string& path) {
        if (v.is_none() || v.ptr() == Py_False || (PyList_Check(v.ptr()) && PyList_Size(v.ptr()) == 0) ||
            (PyDict_Check(v.ptr()) && PyDict_Size(v.ptr()) == 0)) return;

        auto add = [&](nb::handle target, nb::handle dpi = {}) {
            if (!dpi.is_valid()) {
                if (target.is_none() || target.ptr() == Py_False) return;
                if (target.ptr() == Py_True) {
                    o.vectorize();
                    return;
                }
            }
            nb::handle group;
            if (PyTuple_Check(target.ptr()) && PyTuple_Size(target.ptr()) == 2) {
                group = PyTuple_GetItem(target.ptr(), 1);
                target = PyTuple_GetItem(target.ptr(), 0);
            }
            if (!nb::isinstance<PyAxes3D>(target))
                throw nb::type_error((ctx + ": " + path + " expected an Axes3D or (Axes3D, zorder)").c_str());
            const auto& ax = nb::cast<const PyAxes3D&>(target);
            if (ax.st.get() != &o.owner)
                throw nb::value_error((ctx + ": " + path + " Axes3D belongs to another figure").c_str());
            if (group.is_valid()) {
                const int z = zorder_from_python(group);
                if (dpi.is_valid()) o.raster_res(ax.obj, z, raster_dpi(dpi, ctx));
                else o.vectorize(ax.obj, z);
            } else if (dpi.is_valid()) o.raster_res(ax.obj, raster_dpi(dpi, ctx));
            else o.vectorize(ax.obj);
        };

        // Snapshot mutable containers before calling Python's __index__ or __float__.
        if (path == "vectorize") {
            if (PyList_Check(v.ptr())) {
                for (nb::handle item : nb::tuple(v)) add(item);
            } else add(v);
        } else if (PyDict_Check(v.ptr())) {
            for (nb::handle item : nb::borrow<nb::dict>(v).items()) {
                const auto pair = nb::borrow<nb::tuple>(item);
                add(pair[0], pair[1]);
            }
        } else o.raster_res(raster_dpi(v, ctx));
    }

    void bind_figure(nb::module_& m) {
        using sextant::Figure;
        using sextant::SubplotSpan;

        // Let adapters check a converted colour before allocating a cell.
        m.def("_valid_color", [](nb::handle value) { return color_from_python(value).has_value(); });

        // Tests: inspect window-only options before Figure::create() consumes them.
        m.def("_figure_options", [](const nb::kwargs& kw) { return to_dict(figure_options(kw)); });

        static const std::string init_doc = opts_doc<sextant::FigureOptions>(
            "Figure(**opts)", "A figure. Nothing is shown until show(); savefig() works without a window.");
        static const std::string legend_doc = opts_doc<sextant::LegendOptions>(
            "legend(**opts)", "Replace the figure legend. entries=None collects across cells; [] selects none.");
        static const std::string image_doc = opts_doc<sextant::FigureImageOptions>(
            "figimage(X, xo=0, yo=0, **opts)",
            "Draw scalar or RGB(A) pixels at a lower-left pixel offset. Integer RGB(A) uses 0 to 255.");
        static const std::string image_options_doc = opts_doc<sextant::FigureImageOptions>(
            "set_image_options(i, **opts)", "Change only the named fields of an existing figure image.");
        static const std::string text_doc = opts_doc<sextant::TextOptions>(
            "text(x, y, text, **opts)", "Add text in bottom-left figure fractions, clipped to the figure.\n"
            "Higher zorder draws above other figure text. No axes limits or legend entries change.");
        static const std::string text_options_doc = opts_doc<sextant::TextOptions>(
            "set_text_options(i, **opts)", "Change only the named fields of an existing figure text.");
        static const std::string supx_style_doc = opts_doc<sextant::SharedTitleOptions>(
            "set_supxtitle_style(**opts)", "Replace shared x title appearance; unnamed fields reset.");
        static const std::string supy_style_doc = opts_doc<sextant::SharedTitleOptions>(
            "set_supytitle_style(**opts)", "Replace shared y title appearance; unnamed fields reset.");
        static const std::string suptitle_style_doc = opts_doc<sextant::SuptitleOptions>(
            "set_suptitle_style(**opts)", "Unnamed fields reset to their defaults.");
        static const std::string margins_doc = opts_doc<sextant::FigureMargins>(
            "set_margins(**opts)", "Figure edge to subplot grid, in pixels. Unnamed sides reset to 10.");
        static const std::string rgba_doc = opts_doc<sextant::PngExportOptions>(
            "render_rgba(*, width=0, height=0, **opts)",
            "The rendered figure as a (height, width, 4) uint8 array, top row first; width/height <= 0 use "
            "the figure's size.");
        static const std::string png_doc = opts_doc<sextant::PngExportOptions>(
            "render_png(*, width=0, height=0, **opts)", "The PNG file savefig() would write, as bytes.");
        static const std::string svg_doc = opts_doc<SvgOptions>(
            "render_svg(*, width=0, height=0, **opts)",
            "(svg_text, SvgSaveReport): the SVG savefig() would write and its export report.\n"
            "3D groups are images by default. vectorize=True, ax, (ax, zorder) or a list of these\n"
            "selects vectors. raster_res=dpi or {ax: dpi, (ax, zorder): dpi} selects images.\n"
            "Group overrides axes overrides figure; last keyword wins ties. plane_image='warped'\n"
            "or 'affine' controls perspective images in vector groups.");
        static const std::string savefig_doc =
            "savefig(fname, *, format=None, width=0, height=0, **opts)\n\n"
            "Write the figure to fname: a path (str or os.PathLike) or a file object with write().\n"
            "format is 'png' or 'svg'; by default the path's extension, and PNG for a file object.\n"
            "A text file object gets SVG as str, a binary one bytes. width/height <= 0 use the\n"
            "figure's size. Keyword options: PngExportOptions (" + field_names<sextant::PngExportOptions>() +
            ") or SvgExportOptions (" + field_names<SvgOptions>() + ").\n"
            "See render_svg() for 3D rules. Returns the SvgSaveReport for SVG, None for PNG.";

        nb::class_<sextant::SvgSaveReport>(m, "SvgSaveReport",
                                           "scene_order_exact False: part of a 3D scene was left in plain depth\n"
                                           "order (a budget ran out). raster_fallback True: raster groups had to\n"
                                           "be drawn as vectors. See `warning` for details.")
            .def_ro("scene_order_exact", &sextant::SvgSaveReport::scene_order_exact)
            .def_ro("splits", &sextant::SvgSaveReport::splits)
            .def_ro("tests", &sextant::SvgSaveReport::tests)
            .def_ro("warning", &sextant::SvgSaveReport::warning)
            .def_ro("raster_fallback", &sextant::SvgSaveReport::raster_fallback)
            .def("__repr__", [](const sextant::SvgSaveReport& r) {
                return "SvgSaveReport(scene_order_exact=" + std::string(r.scene_order_exact ? "True" : "False") +
                       ", splits=" + std::to_string(r.splits) + ", tests=" + std::to_string(r.tests) +
                       ", raster_fallback=" + (r.raster_fallback ? "True" : "False") + ")";
            });

        m.def("set_repr_formats",
              [](nb::args formats) {
                  bool png = false, svg = false;
                  for (nb::handle f : formats)
                      (parse_format(nb::cast<std::string>(f)) == Format::Png ? png : svg) = true;
                  g_repr_png = png;
                  g_repr_svg = svg;
              },
              "set_repr_formats(*formats)\n\n"
              "What a Figure offers Jupyter/IPython to display it: 'png' (the default), 'svg', both,\n"
              "or none. SVG of a 3D scene can be slow to order, so it is opt-in.");

        nb::class_<sextant::FrameStats>(m, "FrameStats")
            .def_ro("frames", &sextant::FrameStats::frames)
            .def_ro("total_ms", &sextant::FrameStats::total_ms)
            .def_ro("last_ms", &sextant::FrameStats::last_ms)
            .def_ro("max_ms", &sextant::FrameStats::max_ms)
            .def("__repr__", [](const sextant::FrameStats& s) {
                return "FrameStats(frames=" + std::to_string(s.frames) + ", total_ms=" +
                       std::to_string(s.total_ms) + ", last_ms=" + std::to_string(s.last_ms) +
                       ", max_ms=" + std::to_string(s.max_ms) + ")";
            });

        static PyType_Slot figure_slots[] = {
            {Py_tp_traverse, reinterpret_cast<void*>(&figure_traverse)},
            {Py_tp_clear, reinterpret_cast<void*>(&figure_clear)},
            {0, nullptr}};
        nb::class_<PyFigure> cls(m, "Figure", nb::type_slots(figure_slots), nb::is_weak_referenceable());
        bind_events(m, cls);
        cls
            .def("__init__",
                 [](PyFigure* self, const nb::kwargs& kw) {
                     new (self) PyFigure{register_figure(Figure::create(figure_options(kw)))};
                 },
                 "opts"_a, init_doc.c_str())

            // --- subplots ----------------------------------------------------
            .def("remove_axes", &remove_axes<sextant::Axes>, "ax"_a,
                 "Detach an axes with its insets and twins, or just one twin. Keeps the grid and the detached axes' data.")
            .def("remove_axes", &remove_axes<sextant::Axes3D>, "ax"_a)
            .def("remove_axes", &remove_axes<sextant::PolarAxes>, "ax"_a)
            .def("clear", [](PyFigure& self) {
                call(self, [&](Figure& f) {
                    f.clear();
                    self.st->hosts.clear();
                    self.st->explicitly_emptied = true;
                });
            }, "Detach all axes and reset the grid and decorations. Keep the window, appearance and connections.")
            .def("axes",
                 [](PyFigure& self) { return host(self.st, [&] { return self.st->fig->axes(); }); },
                 "The single axes of a 1x1 grid (made on first use).")
            .def("add_axes", [](PyFigure& self, const std::array<double, 4>& rect) {
                return host(self.st, [&] { return self.st->fig->add_axes(axes_rect(rect)); });
            }, "rect"_a, "Create a Cartesian cell without using or fixing the grid. Unlike matplotlib,\n"
                         "rect (left, bottom, width, height) describes the whole decorated cell,\n"
                         "not its data frame, in bottom-left figure fractions. Off-figure parts are clipped.\n"
                         "Oversized decorations can spill out of a small cell, as with subplots.")
            .def("add_axes3d", [](PyFigure& self, const std::array<double, 4>& rect) {
                return host(self.st, [&] { return self.st->fig->add_axes3d(axes_rect(rect)); });
            }, "rect"_a, "Create a free 3D cell; rect describes the whole decorated cell as in add_axes().")
            .def("add_axes_polar", [](PyFigure& self, const std::array<double, 4>& rect) {
                return host(self.st, [&] { return self.st->fig->add_axes_polar(axes_rect(rect)); });
            }, "rect"_a, "Create a free polar cell; rect describes the whole decorated cell as in add_axes().")
            .def("add_subplot",
                 [](PyFigure& self, int rows, int cols, int index) {
                     return host(self.st, [&] { return self.st->fig->add_subplot(rows, cols, index); });
                 },
                 "rows"_a, "cols"_a, "index"_a,
                 "The subplot at 1-based `index` of a rows x cols grid; `index` may be a (first, last) span.\n"
                 "The first call fixes the grid; returns the existing subplot at that cell or span.")
            .def("add_subplot",
                 [](PyFigure& self, int rows, int cols, SubplotSpan span) {
                     return host(self.st, [&] { return self.st->fig->add_subplot(rows, cols, span); });
                 },
                 "rows"_a, "cols"_a, "index"_a)
            .def("add_subplot",
                 [](PyFigure& self, int index) {
                     return host(self.st, [&] { return self.st->fig->add_subplot(index); });
                 },
                 "index"_a, "On the grid an earlier call fixed.")
            .def("add_subplot",
                 [](PyFigure& self, SubplotSpan span) {
                     return host(self.st, [&] { return self.st->fig->add_subplot(span); });
                 },
                 "index"_a)
            .def("add_subplot3d",
                 [](PyFigure& self, int rows, int cols, int index) {
                     return host(self.st, [&] { return self.st->fig->add_subplot3d(rows, cols, index); });
                 },
                 "rows"_a, "cols"_a, "index"_a,
                 "A 3D subplot on the same grid as add_subplot(), same rules; a cell holding a 2D axes throws.")
            .def("add_subplot3d",
                 [](PyFigure& self, int rows, int cols, SubplotSpan span) {
                     return host(self.st, [&] { return self.st->fig->add_subplot3d(rows, cols, span); });
                 },
                 "rows"_a, "cols"_a, "index"_a)
            .def("add_subplot3d",
                 [](PyFigure& self, int index) {
                     return host(self.st, [&] { return self.st->fig->add_subplot3d(index); });
                 },
                 "index"_a)
            .def("add_subplot3d",
                 [](PyFigure& self, SubplotSpan span) {
                     return host(self.st, [&] { return self.st->fig->add_subplot3d(span); });
                 },
                 "index"_a)
            .def("add_subplot_polar",
                 [](PyFigure& self, int rows, int cols, int index) {
                     return host(self.st, [&] { return self.st->fig->add_subplot_polar(rows, cols, index); });
                 },
                 "rows"_a, "cols"_a, "index"_a,
                 "A polar subplot (PolarAxes) on the same grid as add_subplot(), same rules; a cell\n"
                 "holding another kind of axes throws.")
            .def("add_subplot_polar",
                 [](PyFigure& self, int rows, int cols, SubplotSpan span) {
                     return host(self.st, [&] { return self.st->fig->add_subplot_polar(rows, cols, span); });
                 },
                 "rows"_a, "cols"_a, "index"_a)
            .def("add_subplot_polar",
                 [](PyFigure& self, int index) {
                     return host(self.st, [&] { return self.st->fig->add_subplot_polar(index); });
                 },
                 "index"_a)
            .def("add_subplot_polar",
                 [](PyFigure& self, SubplotSpan span) {
                     return host(self.st, [&] { return self.st->fig->add_subplot_polar(span); });
                 },
                 "index"_a)

            // --- figure objects ------------------------------------------------
            .def("text",
                 [](PyFigure& self, double x, double y, std::string text, const nb::kwargs& kw) -> PyFigure& {
                     auto o = options<sextant::TextOptions>("text()", kw);
                     call(self, [&](Figure& f) { f.text(x, y, text, o); });
                     return self;
                 }, "x"_a, "y"_a, "text"_a, "opts"_a, nb::rv_policy::reference, text_doc.c_str())
            .def("last_object", [](PyFigure& self) {
                return call(self, [](Figure& f) { return f.last_object(); });
            }, "The last figure object id, independent of axes objects.")
            .def("remove", [](PyFigure& self, std::uint64_t id) {
                return call(self, [&](Figure& f) { return f.remove(id); });
            }, "id"_a, "Remove a figure object by id. False if not found.")
            .def("set_zorder", [](PyFigure& self, std::uint64_t id, ZorderArg value) {
                const int z = zorder_from_python(value);
                return call(self, [&](Figure& f) { return f.set_zorder(id, z); });
            }, "id"_a, "zorder"_a, "Set the paint order within the object's layer. False if not found.")
            .def("zorder", [](PyFigure& self, std::uint64_t id) {
                return call(self, [&](Figure& f) { return f.zorder(id); });
            }, "id"_a, "The within-layer paint order, or None if not found.")
            .def("object_kind", [](PyFigure& self, std::uint64_t id) {
                return call(self, [&](Figure& f) { return f.object_kind(id); });
            }, "id"_a, "The figure object's kind, or None if not found.")
            .def("figimage", [](PyFigure& self, F64 x, int xo, int yo, const nb::kwargs& kw) -> PyFigure& {
                auto o = options<sextant::FigureImageOptions>("figimage()", kw);
                o.xo = xo;
                o.yo = yo;
                with_image(x, [&](auto pixels, int rows, int cols, int ch) {
                    call(self, [&](Figure& f) { f.figimage(pixels, rows, cols, ch, std::move(o)); });
                });
                return self;
            }, "X"_a, "xo"_a = 0, "yo"_a = 0, "opts"_a, nb::rv_policy::reference, image_doc.c_str())
            .def("image_count", [](PyFigure& self) {
                return call(self, [](Figure& f) { return f.image_count(); });
            })
            .def("_image_orders", [](PyFigure& self) {
                return call(self, [](Figure& f) { return sextant::detail::CellAccess::image_orders(f); });
            })
            .def("image_index", [](PyFigure& self, std::uint64_t id) {
                return call(self, [&](Figure& f) { return f.image_index(id); });
            }, "id"_a, "Current index of this figure image id, or None if not found.")
            .def("image_data", [](PyFigure& self, std::int64_t i) {
                auto d = call(self, [&](Figure& f) { return f.image_data(index(i, f.image_count())); });
                const auto rows = static_cast<std::size_t>(d.rows), cols = static_cast<std::size_t>(d.cols);
                const auto ch = static_cast<std::size_t>(d.channels);
                return PyFigureImageData{ch == 1 ? to_numpy(std::move(d.data), {rows, cols})
                                                 : to_numpy(std::move(d.data), {rows, cols, ch})};
            }, "i"_a)
            .def("set_image_data", [](PyFigure& self, std::int64_t i,
                                      nb::typed<nb::object, Named<"ArrayLike | FigureImageData">> x) -> PyFigure& {
                nb::object a = x;
                if (nb::isinstance<PyFigureImageData>(x)) a = nb::inst_ptr<PyFigureImageData>(x)->data;
                with_image(a, [&](auto pixels, int rows, int cols, int ch) {
                    call(self, [&](Figure& f) {
                        const auto j = index(i, f.image_count());
                        sextant::FigureImageData d{{pixels.begin(), pixels.end()}, rows, cols, ch};
                        if constexpr (std::is_same_v<typename decltype(pixels)::value_type, unsigned char>)
                            for (double& v : d.data) v /= 255.0;
                        f.set_image_data(j, d);
                    });
                });
                return self;
            }, "i"_a, "X"_a, nb::rv_policy::reference)
            .def("image_options", [](PyFigure& self, std::int64_t i) {
                return to_dict(call(self, [&](Figure& f) { return f.image_options(index(i, f.image_count())); }));
            }, "i"_a, "Current figure image options.")
            .def("set_image_options", [](PyFigure& self, std::int64_t i, const nb::kwargs& kw) -> PyFigure& {
                auto patch = prepare_patch<sextant::FigureImageOptions>(kw, "set_image_options()");
                call(self, [&](Figure& f) {
                    const auto j = index(i, f.image_count());
                    auto o = f.image_options(j);
                    for (const auto& edit : patch) edit(o);
                    f.set_image_options(j, o);
                });
                return self;
            }, "i"_a, "opts"_a, nb::rv_policy::reference, image_options_doc.c_str())
            .def("set_image_visible", [](PyFigure& self, std::int64_t i, bool visible) -> PyFigure& {
                call(self, [&](Figure& f) { f.set_image_visible(index(i, f.image_count()), visible); });
                return self;
            }, "i"_a, "visible"_a, nb::rv_policy::reference)
            .def("image_visible", [](PyFigure& self, std::int64_t i) {
                return call(self, [&](Figure& f) { return f.image_visible(index(i, f.image_count())); });
            }, "i"_a)
            .def("text_count", [](PyFigure& self) {
                return call(self, [](Figure& f) { return f.text_count(); });
            })
            .def("_text_orders", [](PyFigure& self) {
                return call(self, [](Figure& f) { return sextant::detail::CellAccess::text_orders(f); });
            })
            .def("text_index", [](PyFigure& self, std::uint64_t id) {
                return call(self, [&](Figure& f) { return f.text_index(id); });
            }, "id"_a, "Current index of this figure text id, or None if not found.")
            .def("text_data", [](PyFigure& self, std::int64_t i) {
                return call(self, [&](Figure& f) { return f.text_data(index(i, f.text_count())); });
            }, "i"_a)
            .def("set_text_data", [](PyFigure& self, std::int64_t i, sextant::FigureTextData data) -> PyFigure& {
                call(self, [&](Figure& f) { f.set_text_data(index(i, f.text_count()), data); });
                return self;
            }, "i"_a, "data"_a, nb::rv_policy::reference)
            .def("set_text_data",
                 [](PyFigure& self, std::int64_t i, std::string text, double x, double y) -> PyFigure& {
                     call(self, [&](Figure& f) { f.set_text_data(index(i, f.text_count()), text, x, y); });
                     return self;
                 }, "i"_a, "text"_a, "x"_a, "y"_a, nb::rv_policy::reference)
            .def("text_options", [](PyFigure& self, std::int64_t i) {
                return to_dict(call(self, [&](Figure& f) { return f.text_options(index(i, f.text_count())); }));
            }, "i"_a, "Current figure text options, including applied style changes.")
            .def("set_text_options", [](PyFigure& self, std::int64_t i, const nb::kwargs& kw) -> PyFigure& {
                auto patch = prepare_patch<sextant::TextOptions>(kw, "set_text_options()");
                call(self, [&](Figure& f) {
                    const auto j = index(i, f.text_count());
                    auto o = f.text_options(j);
                    for (const auto& edit : patch) edit(o);
                    f.set_text_options(j, o);
                });
                return self;
            }, "i"_a, "opts"_a, nb::rv_policy::reference, text_options_doc.c_str())
            .def("set_text_visible", [](PyFigure& self, std::int64_t i, bool visible) -> PyFigure& {
                call(self, [&](Figure& f) { f.set_text_visible(index(i, f.text_count()), visible); });
                return self;
            }, "i"_a, "visible"_a, nb::rv_policy::reference)
            .def("text_visible", [](PyFigure& self, std::int64_t i) {
                return call(self, [&](Figure& f) { return f.text_visible(index(i, f.text_count())); });
            }, "i"_a)

            // --- layout --------------------------------------------------------
            .def("legend",
                 [](PyFigure& self, const nb::kwargs& kw) {
                     auto o = options<sextant::LegendOptions>("legend()", kw);
                     call(self, [&](Figure& f) { f.legend(std::move(o)); });
                 },
                 "opts"_a, legend_doc.c_str())
            .def("_legend_flags", [](PyFigure& self) {
                return call(self, [](Figure& f) { return sextant::detail::CellAccess::legend_flags(f); });
            })
            .def("_legend_labels", [](PyFigure& self) {
                return call(self, [](Figure& f) { return sextant::detail::CellAccess::legend_labels(f); });
            })
            .def("_reverse_legend", [](PyFigure& self) {
                call(self, [](Figure& f) { sextant::detail::CellAccess::reverse_legend(f); });
            })
            .def("_rebind_legend", [](PyFigure& self, const nb::kwargs& kw) {
                auto o = options<sextant::LegendOptions>("legend()", kw);
                call(self, [&](Figure& f) { sextant::detail::CellAccess::rebind_legend(f, std::move(o)); });
            })
            .def("remove_legend", [](PyFigure& self) { call(self, [](Figure& f) { f.remove_legend(); }); },
                 "Remove only the figure legend.")
            .def("suptitle",
                 [](PyFigure& self, std::string text, float fontsize) {
                     call(self, [&](Figure& f) { f.suptitle(text, fontsize); });
                 },
                 "text"_a, "fontsize"_a = 21.0f)
            .def("set_suptitle_style",
                 [](PyFigure& self, const nb::kwargs& kw) {
                     auto o = options<sextant::SuptitleOptions>("set_suptitle_style()", kw);
                     call(self, [&](Figure& f) { f.set_suptitle_style(std::move(o)); });
                 },
                 "opts"_a, suptitle_style_doc.c_str())
            .def("supxtitle", [](PyFigure& self, std::string text, float fontsize) {
                call(self, [&](Figure& f) { f.supxtitle(text, fontsize); });
            }, "text"_a, "fontsize"_a = 16.5f, "Label the grid below its bottom row. Empty text removes the band.")
            .def("supytitle", [](PyFigure& self, std::string text, float fontsize) {
                call(self, [&](Figure& f) { f.supytitle(text, fontsize); });
            }, "text"_a, "fontsize"_a = 16.5f, "Label the grid on the left, rotated 90 degrees counterclockwise.")
            .def("set_supxtitle_style", [](PyFigure& self, const nb::kwargs& kw) {
                auto o = options<sextant::SharedTitleOptions>("set_supxtitle_style()", kw);
                call(self, [&](Figure& f) { f.set_supxtitle_style(std::move(o)); });
            }, "opts"_a, supx_style_doc.c_str())
            .def("set_supytitle_style", [](PyFigure& self, const nb::kwargs& kw) {
                auto o = options<sextant::SharedTitleOptions>("set_supytitle_style()", kw);
                call(self, [&](Figure& f) { f.set_supytitle_style(std::move(o)); });
            }, "opts"_a, supy_style_doc.c_str())
            .def("_shared_title", [](PyFigure& self, bool y) {
                auto title = call(self, [&](Figure& f) { return sextant::detail::CellAccess::shared_title(f, y); });
                return nb::make_tuple(title.first, to_dict(title.second));
            })
            .def("_update_shared_title", [](PyFigure& self, bool y, std::optional<std::string> text, const nb::kwargs& kw) {
                auto patch = prepare_patch<sextant::SharedTitleOptions>(kw, "shared title");
                call(self, [&](Figure& f) {
                    using Access = sextant::detail::CellAccess;
                    if (!patch.empty()) {
                        auto o = Access::shared_title(f, y).second;
                        for (const auto& edit : patch) edit(o);
                        if (y) f.set_supytitle_style(std::move(o));
                        else f.set_supxtitle_style(std::move(o));
                    }
                    if (text) Access::set_shared_title_text(f, y, *text);
                });
            })
            .def("set_margins",
                 [](PyFigure& self, const nb::kwargs& kw) {
                     auto o = options<sextant::FigureMargins>("set_margins()", kw);
                     call(self, [&](Figure& f) { f.set_margins(o); });
                 },
                 "opts"_a, margins_doc.c_str())
            .def("set_subplot_gaps",
                 [](PyFigure& self, float col_gap, float row_gap) {
                     call(self, [&](Figure& f) { f.set_subplot_gaps(col_gap, row_gap); });
                 },
                 "col_gap"_a, "row_gap"_a,
                 "Set the gaps between whole subplot cells in logical pixels (finite and nonnegative).")
            .def("_set_spacing",
                 [](PyFigure& self, std::optional<float> width, std::optional<float> height) {
                     call(self, [&](Figure& f) { sextant::detail::CellAccess::set_spacing(f, width, height); });
                 }, "width"_a.none(), "height"_a.none())
            .def("_check_subplot",
                 [](PyFigure& self, int rows, int cols, int first, int last, std::string kind) -> nb::object {
                     auto ax = call(self, [&](Figure& f) {
                         return sextant::detail::CellAccess::check_subplot(f, rows, cols, first, last, kind);
                     });
                     if (!ax) return nb::none();
                     return wrap<PyAxes>(self.st, std::move(ax));
                 })
            .def("_check_sharing", [](PyFigure& self, PyAxes& ax, bool x, bool y) {
                if (ax.st != self.st) throw nb::value_error("sharing needs axes on the same figure");
                call(self, [&](Figure&) { sextant::detail::CellAccess::check_sharing(*ax.obj, x, y); });
            })
            .def("set_background",
                 [](PyFigure& self, sextant::Color c) {
                     call(self, [&](Figure& f) { f.set_background(c); });
                 },
                 "color"_a,
                 "The fill behind the whole figure (default light gray). Alpha 0 leaves a PNG or SVG "
                 "transparent there.")
            .def("set_pick_radius",
                 [](PyFigure& self, float px) {
                     call(self, [&](Figure& f) { f.set_pick_radius(px); });
                 },
                 "px"_a,
                 "How near, in pixels, the cursor must come to a point, marker, arrow or path vertex for "
                 "the hover hint and a pick (default 12); bars, fills and heatmaps answer where the cursor "
                 "is inside them. Shown at the next refresh(). ValueError for a negative or non-finite "
                 "radius.")
            .def("pick_radius", [](PyFigure& self) { return call(self, [](Figure& f) { return f.pick_radius(); }); },
                 "The pick radius set_pick_radius() or Figure(pick_radius=) gave.")
            .def("set_col_ratios",
                 [](PyFigure& self, std::vector<float> r) {
                     call(self, [&](Figure& f) { f.set_col_ratios(std::move(r)); });
                 },
                 "ratios"_a, "Relative column widths, e.g. [2, 1]; [] = equal.")
            .def("set_row_ratios",
                 [](PyFigure& self, std::vector<float> r) {
                     call(self, [&](Figure& f) { f.set_row_ratios(std::move(r)); });
                 },
                 "ratios"_a)
            .def("col_ratios", [](PyFigure& self) { return call(self, [](Figure& f) { return f.col_ratios(); }); })
            .def("row_ratios", [](PyFigure& self) { return call(self, [](Figure& f) { return f.row_ratios(); }); })
            .def("resize",
                 [](PyFigure& self, int width, int height) {
                     call(self, [&](Figure& f) { f.resize(width, height); });
                 },
                 "width"_a, "height"_a, "Resize the plot area (what savefig() writes).")
            .def("size_for_frame",
                 [](PyFigure& self, int frame_w, int frame_h, int slot_index) {
                     return call(self, [&](Figure& f) { return f.size_for_frame(frame_w, frame_h, slot_index); });
                 },
                 "frame_w"_a, "frame_h"_a, "slot_index"_a = 1,
                 "(width, height) at which subplot slot_index's data frame is frame_w x frame_h.")
            .def("resize_to_frame",
                 [](PyFigure& self, int frame_w, int frame_h, int slot_index) {
                     call(self, [&](Figure& f) { f.resize_to_frame(frame_w, frame_h, slot_index); });
                 },
                 "frame_w"_a, "frame_h"_a, "slot_index"_a = 1)

            // --- window --------------------------------------------------------
            .def("show",
                 [](PyFigure& self, std::optional<bool> block) {
                     // Never show(true): it reads the console.
                     call(self, [&](Figure& f) {
                         f.show(false);
                         // show() supplies a default host on a previously empty figure.
                         if (self.st->hosts.empty() && !self.st->explicitly_emptied) {
                             auto ax = f.axes();
                             self.st->hosts.emplace(ax->cell_id(), ax);
                         }
                     });
                     keep_shown(nb::find(&self), self.st);
                     const bool interactive = interactive_session();
                     if (interactive) keep_interactive_windows_live();
                     if (block.value_or(!interactive)) wait_closed(*self.st, -1);
                 },
                 "block"_a = nb::none(),
                 "Open the window. block=None blocks until it closes, except in an\n"
                 "interactive session (REPL, IPython, Jupyter), where the window keeps\n"
                 "working between statements. A shown figure is kept, with its callbacks,\n"
                 "until its window closes, even with no reference left to it.")
            .def("close",
                 [](PyFigure& self) {
                     call(self, [](Figure& f) { f.close(); });
                     forget_shown(*self.st);
                 })
            .def("is_open", [](PyFigure& self) { return self.st->fig->is_open(); })
            .def("wait_closed",
                 [](PyFigure& self, std::optional<double> timeout) {
                     return wait_closed(*self.st, timeout.value_or(-1.0));
                 },
                 "timeout"_a = nb::none(),
                 "Wait until the window has closed (True) or timeout seconds passed (False).")
            .def("refresh", [](PyFigure& self) { call(self, [](Figure& f) { f.refresh(); }); },
                 "Publish changes to an open window.")
            .def("frame_stats", [](PyFigure& self) { return self.st->fig->frame_stats(); })

            // --- style files -------------------------------------------------------
            .def("style_yaml",
                 [](PyFigure& self, const std::string& detail) {
                     const auto d = parse_style_detail(detail);
                     return call(self, [&](Figure& f) { return f.style_yaml(d); });
                 },
                 "detail"_a = "style",
                 "style_yaml(detail='style') -> str\n\n"
                 "The figure's looks as a YAML style file. detail='style' holds the looks (options, grid,\n"
                 "legend, scales, camera, ...); 'state' adds titles, limits, tick overrides, the suptitle\n"
                 "and the figure size. Plot data is never in it.")
            .def("apply_style_yaml",
                 [](PyFigure& self, const std::string& text) {
                     return call(self, [&](Figure& f) { return f.apply_style_yaml(text); });
                 },
                 "text"_a,
                 "apply_style_yaml(text) -> list[str]\n\n"
                 "Apply a style file's text. Axes and plots are matched by cell, kind and order; what does\n"
                 "not match, or a bad value, is skipped and described in the returned list ([] when all\n"
                 "applied). ValueError for text that is not YAML, not a style file, or newer than this\n"
                 "library reads. A shown figure is updated.")
            .def("save_style",
                 [](PyFigure& self, PathLike fname, const std::string& detail) {
                     const std::string path = fspath_of(fname, "save_style()");
                     const auto d = parse_style_detail(detail);
                     call(self, [&](Figure& f) { f.save_style(path, d); });
                 },
                 "fname"_a, "detail"_a = "style",
                 "save_style(fname, detail='style') -> None\n\n"
                 "style_yaml(detail) written to a file. OSError when it cannot be written.")
            .def("load_style",
                 [](PyFigure& self, PathLike fname) {
                     const std::string path = fspath_of(fname, "load_style()");
                     return call(self, [&](Figure& f) { return f.load_style(path); });
                 },
                 "fname"_a,
                 "load_style(fname) -> list[str]\n\n"
                 "apply_style_yaml() of a file's text. OSError (FileNotFoundError, ...) when it cannot be\n"
                 "read.")

            // --- output ----------------------------------------------------------
            .def("savefig",
                 [](PyFigure& self, PathOrFile fname, std::optional<std::string> format, int width, int height,
                    const nb::kwargs& kw) -> SaveResult {
                     const bool is_file = nb::hasattr(fname, "write");
                     const std::string path = is_file ? "" : fspath_of(fname, "savefig()");
                     Format fmt = Format::Png;
                     if (format) {
                         fmt = parse_format(*format);
                     } else if (!is_file) {
                         const auto dot = path.find_last_of('.');
                         const auto sep = path.find_last_of("/\\");
                         if (dot == std::string::npos || (sep != std::string::npos && dot < sep))
                             throw nb::value_error(("savefig(): '" + path +
                                                    "' has no extension; give format='png' or 'svg'").c_str());
                         fmt = parse_format(path.substr(dot));
                     }
                     if (fmt == Format::Svg)
                         return save_svg(self, is_file ? fname : nb::handle(), path, width, height, kw);
                     auto o = options<sextant::PngExportOptions>("savefig()", kw);
                     if (is_file) {
                         auto png = call(self, [&](Figure& f) { return f.render_png(o, width, height); });
                         fname.attr("write")(as_bytes(png));
                     } else call(self, [&](Figure& f) { f.savefig_png(path, o, width, height); });
                     return nb::none();
                 },
                 "fname"_a, nb::kw_only(), "format"_a = nb::none(), "width"_a = 0, "height"_a = 0, "opts"_a,
                 savefig_doc.c_str())
            // pyplot's dpi is a figure rule before all explicit rules. It cannot
            // share the raster_res keyword with a user's axes/group dictionary.
            .def("_savefig_svg",
                 [](PyFigure& self, PathOrFile fname, float dpi, int width, int height, const nb::kwargs& kw) {
                     if (nb::hasattr(fname, "write")) return save_svg(self, fname, "", width, height, kw, dpi);
                     return save_svg(self, {}, fspath_of(fname, "savefig()"), width, height, kw, dpi);
                 },
                 "fname"_a, "dpi"_a, nb::kw_only(), "width"_a = 0, "height"_a = 0, "opts"_a)
            .def("render_png",
                 [](PyFigure& self, int width, int height, const nb::kwargs& kw) {
                     auto o = options<sextant::PngExportOptions>("render_png()", kw);
                     return as_bytes(call(self, [&](Figure& f) { return f.render_png(o, width, height); }));
                 },
                 nb::kw_only(), "width"_a = 0, "height"_a = 0, "opts"_a, png_doc.c_str())
            .def("render_svg",
                 [](PyFigure& self, int width, int height,
                    const nb::kwargs& kw) -> nb::typed<nb::tuple, nb::str, sextant::SvgSaveReport> {
                     auto o = options("render_svg()", kw, SvgOptions(*self.st));
                     auto r = call(self, [&](Figure& f) { return f.render_svg(o, width, height); });
                     return nb::make_tuple(nb::str(r.svg.data(), r.svg.size()), std::move(r.report));
                 },
                 nb::kw_only(), "width"_a = 0, "height"_a = 0, "opts"_a, svg_doc.c_str())
            .def("_repr_png_",
                 [](PyFigure& self) -> nb::object {
                     if (!g_repr_png) return nb::none();
                     return as_bytes(call(self, [](Figure& f) { return f.render_png(); }));
                 })
            .def("_repr_svg_",
                 [](PyFigure& self) -> nb::object {
                     if (!g_repr_svg) return nb::none();
                     auto r = call(self, [](Figure& f) { return f.render_svg(); });
                     return nb::str(r.svg.data(), r.svg.size());
                 })
            .def("render_rgba",
                 [](PyFigure& self, int width, int height, const nb::kwargs& kw) {
                     auto o = options<sextant::PngExportOptions>("render_rgba()", kw);
                     auto img = call(self, [&](Figure& f) { return f.render_rgba(o, width, height); });
                     const auto h = static_cast<std::size_t>(img.height), w = static_cast<std::size_t>(img.width);
                     return to_numpy(std::move(img.pixels), {h, w, 4});
                 },
                 nb::kw_only(), "width"_a = 0, "height"_a = 0, "opts"_a, rgba_doc.c_str())

            .def("__enter__", [](nb::handle self) -> nb::typed<nb::object, PyFigure> { return nb::borrow(self); })
            .def("__exit__", [](PyFigure& self, nb::args) {
                call(self, [](Figure& f) { f.close(); });
                forget_shown(*self.st);
            });
    }
} // namespace sextant_py
