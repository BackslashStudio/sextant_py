// How sextant's value types look from Python: arrays are anything numpy can
// make float64 of, enums are strings, a Color is a name, "#rrggbb[aa]" or an
// (r, g, b[, a]) tuple, a Range or a SubplotSpan a 2-tuple.
#pragma once

#include <sextant/sextant.h>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sextant_py {
    namespace nb = nanobind;

    // An N-dimensional float64 array argument. Zero-copy for a C-contiguous
    // aligned float64 ndarray (sextant copies at ingest, so it only has to outlive
    // the call); a misaligned one is copied, and anything else numpy.asarray() turns
    // into one (lists, other dtypes, strided views), which this then owns.
    template <class Inner>
    struct ArrayOf {
        Inner a;
        std::span<const double> span() const { return {a.data(), a.size()}; }
        std::size_t shape(std::size_t i) const { return a.shape(i); }
        std::size_t ndim() const { return a.ndim(); }
    };
    template <int N>
    using Array = ArrayOf<nb::ndarray<const double, nb::ndim<N>, nb::c_contig, nb::device::cpu>>;
    using Vec = Array<1>;
    using Mat = Array<2>;
    // Any number of dimensions, read flat (a bar3d/surface `heights` grid).
    using Grid = ArrayOf<nb::ndarray<const double, nb::c_contig, nb::device::cpu>>;

    // A name for the type stubs only: NumpyObject converts as a plain object
    // (anything in, the object out) and reads "ArrayLike" as an argument,
    // "numpy.typing.NDArray[numpy.<T>]" as a result; OrNone adds "| None" to the
    // result (an argument that takes None says so with .none()).
    template <class T, bool OrNone = false>
    struct NumpyOf {};
    template <class T, bool OrNone = false>
    using NumpyObject = nb::typed<nb::object, NumpyOf<T, OrNone>>;

    // Also stubs only: nb::typed<nb::object, Named<"...">> is an object the
    // stubs call "...".
    template <std::size_t N>
    struct StubName {
        char text[N];
        constexpr StubName(const char (&s)[N]) { std::copy_n(s, N, text); }
    };
    template <StubName S>
    struct Named {};

    // Integer paint order: the same conversion for option fields and set_zorder().
    using ZorderArg = nb::typed<nb::object, Named<"ZorderLike">>;
    int zorder_from_python(nb::handle h);

    // A new numpy array that owns `v` (moved, not copied).
    template <class T>
    NumpyObject<T> to_numpy(std::vector<T>&& v, std::initializer_list<std::size_t> shape) {
        auto* heap = new std::vector<T>(std::move(v));
        nb::capsule owner(heap, [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
        return nb::cast(nb::ndarray<nb::numpy, T>(heap->data(), shape, owner));
    }

    // --- enums as strings ----------------------------------------------------

    // Per enum: `py_name`, its class in sextant/_enums.py; `names`, one
    // canonical spelling per value (the Python member's value); `aliases`,
    // matched verbatim (matplotlib's "--", "o", ...).
    template <class E>
    struct EnumNames;

    template <class E>
    using NameList = std::vector<std::pair<std::string_view, E>>;

    // Lower case without '_', '-' or ' ': "inside_tl", "InsideTL" and
    // "inside-tl" are one name.
    inline std::string fold(std::string_view s) {
        std::string out;
        for (char c : s)
            if (c != '_' && c != '-' && c != ' ')
                out += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return out;
    }

    template <class E>
    std::optional<E> enum_from_string(std::string_view s) {
        for (const auto& [alias, v] : EnumNames<E>::aliases)
            if (alias == s) return v;
        const std::string f = fold(s);
        for (const auto& [name, v] : EnumNames<E>::names)
            if (fold(name) == f) return v;
        return std::nullopt;
    }

    template <class E>
    std::string_view enum_to_string(E e) {
        for (const auto& [name, v] : EnumNames<E>::names)
            if (v == e) return name;
        return "?";
    }

    template <class E>
    std::string enum_choices() {
        std::string out;
        for (const auto& [name, v] : EnumNames<E>::names)
            out += (out.empty() ? "'" : ", '") + std::string(name) + "'";
        for (const auto& [alias, v] : EnumNames<E>::aliases)
            out += ", '" + std::string(alias) + "'";
        return out;
    }

    template <class E>
    constexpr bool is_named_enum = requires { EnumNames<E>::names; };

#define SEXTANT_PY_UNPAREN(...) __VA_ARGS__
#define SEXTANT_PY_ENUM(E, NAMES, ALIASES)                                        \
    template <>                                                                   \
    struct EnumNames<sextant::E> {                                                \
        using enum sextant::E;                                                    \
        static constexpr const char* py_name = #E;                                \
        static inline const NameList<sextant::E> names{SEXTANT_PY_UNPAREN NAMES}; \
        static inline const NameList<sextant::E> aliases{SEXTANT_PY_UNPAREN ALIASES}; \
    };

    SEXTANT_PY_ENUM(LineStyle,
                    ({"solid", Solid}, {"dashed", Dashed}, {"dotted", Dotted},
                     {"dashdot", DashDot}, {"none", None}),
                    ({"-", Solid}, {"--", Dashed}, {":", Dotted}, {"-.", DashDot}, {"", None}))
    // Aliases: matplotlib's marker codes. Its "x" and "+" are strokes (thin_cross,
    // thin_plus); its filled cross and plus are "X" and "P".
    SEXTANT_PY_ENUM(MarkerStyle,
                    ({"none", None}, {"circle", Circle}, {"square", Square},
                     {"triangle", Triangle}, {"cross", Cross}, {"plus", Plus},
                     {"diamond", Diamond}, {"triangle_down", TriangleDown},
                     {"triangle_left", TriangleLeft}, {"triangle_right", TriangleRight},
                     {"star", Star}, {"pentagon", Pentagon}, {"hexagon", Hexagon},
                     {"thin_cross", ThinCross}, {"thin_plus", ThinPlus}, {"vline", VLine},
                     {"hline", HLine}),
                    ({"o", Circle}, {"s", Square}, {"^", Triangle}, {"v", TriangleDown},
                     {"<", TriangleLeft}, {">", TriangleRight}, {"*", Star}, {"p", Pentagon},
                     {"h", Hexagon}, {"x", ThinCross}, {"+", ThinPlus}, {"X", Cross}, {"P", Plus},
                     {"|", VLine}, {"_", HLine}, {"D", Diamond}, {"d", Diamond}, {"", None}))
    // Aliases: matplotlib's drawstyle names (its "steps" is steps-pre).
    SEXTANT_PY_ENUM(DrawStyle,
                    ({"default", Default}, {"steps_pre", StepsPre}, {"steps_mid", StepsMid},
                     {"steps_post", StepsPost}),
                    ({"steps", StepsPre}, {"steps-pre", StepsPre}, {"steps-mid", StepsMid},
                     {"steps-post", StepsPost}))
    SEXTANT_PY_ENUM(Orientation, ({"vertical", Vertical}, {"horizontal", Horizontal}), ())
    // matplotlib's stackplot baseline names.
    SEXTANT_PY_ENUM(StackBaseline,
                    ({"zero", Zero}, {"sym", Sym}, {"wiggle", Wiggle}, {"weighted_wiggle", WeightedWiggle}), ())
    // Alias: matplotlib's quiver pivot "mid".
    SEXTANT_PY_ENUM(QuiverPivot, ({"tail", Tail}, {"middle", Middle}, {"tip", Tip}), ({"mid", Middle}))
    SEXTANT_PY_ENUM(CapStyle, ({"flat", Flat}, {"arrow", Arrow}), ())
    SEXTANT_PY_ENUM(AxisPosition,
                    ({"auto", Auto}, {"low", Low}, {"mid", Mid}, {"high", High}), ())
    SEXTANT_PY_ENUM(Scale, ({"linear", Linear}, {"log", Log}, {"symlog", Symlog}), ())
    SEXTANT_PY_ENUM(Adjustable, ({"box", Box}, {"datalim", Datalim}), ())
    SEXTANT_PY_ENUM(LegendAnchor,
                    ({"inside_tl", InsideTL}, {"inside_tr", InsideTR},
                     {"inside_bl", InsideBL}, {"inside_br", InsideBR},
                     {"outside_tl", OutsideTL}, {"outside_tr", OutsideTR},
                     {"outside_bl", OutsideBL}, {"outside_br", OutsideBR},
                     {"outside_lt", OutsideLT}, {"outside_lb", OutsideLB},
                     {"outside_rt", OutsideRT}, {"outside_rb", OutsideRB},
                     {"inside_tc", InsideTC}, {"inside_bc", InsideBC},
                     {"inside_cl", InsideCL}, {"inside_cr", InsideCR}, {"inside_c", InsideC},
                     {"outside_tc", OutsideTC}, {"outside_bc", OutsideBC},
                     {"outside_lc", OutsideLC}, {"outside_rc", OutsideRC}),
                    ())
    SEXTANT_PY_ENUM(ColorbarAnchor,
                    ({"left", Left}, {"right", Right}, {"top", Top}, {"bottom", Bottom}), ())
    SEXTANT_PY_ENUM(HAlign,
                    ({"left", Left}, {"center", Center}, {"right", Right}), ({"centre", Center}))
    SEXTANT_PY_ENUM(VAlign,
                    ({"top", Top}, {"center", Center}, {"baseline", Baseline}, {"bottom", Bottom}),
                    ({"centre", Center}))
    // Alias: matplotlib's xycoords name for a frame fraction.
    SEXTANT_PY_ENUM(Coords, ({"data", Data}, {"fraction", Fraction}, {"pixels", Pixels}), ({"axes fraction", Fraction}))
    SEXTANT_PY_ENUM(AxLineMode, ({"value", Value}, {"point_slope", PointSlope}, {"two_points", TwoPoints}), ())
    SEXTANT_PY_ENUM(ArrowHead, ({"none", None}, {"open", Open}, {"filled", Filled}, {"bar", Bar}), ())
    SEXTANT_PY_ENUM(PanelTheme,
                    ({"dark", Dark}, {"light", Light}, {"classic", Classic}), ())
    // Aliases: matplotlib's mathtext.fontset names (stixsans and the DejaVu sets
    // draw as sextant's nearest).
    SEXTANT_PY_ENUM(MathFontset,
                    ({"text", Text}, {"stix", Stix}, {"cm", Cm}, {"custom", Custom}),
                    ({"stixsans", Stix}, {"dejavusans", Text}, {"dejavuserif", Text}))
    SEXTANT_PY_ENUM(Projection,
                    ({"orthographic", Orthographic}, {"perspective", Perspective}),
                    ({"ortho", Orthographic}, {"persp", Perspective}))
    SEXTANT_PY_ENUM(PlaneOrientation, ({"xy", XY}, {"yz", YZ}, {"zx", ZX}), ())
    SEXTANT_PY_ENUM(Aspect3D,
                    ({"auto", Auto}, {"equal", Equal}, {"equalxy", EqualXY}, {"equalxz", EqualXZ},
                     {"equalyz", EqualYZ}),
                    ())
    // Aliases: matplotlib's mpl_connect() names.
    SEXTANT_PY_ENUM(EventKind,
                    ({"close", Close}, {"mouse_down", MouseDown}, {"mouse_up", MouseUp},
                     {"mouse_move", MouseMove}, {"scroll", Scroll}, {"key_down", KeyDown},
                     {"key_up", KeyUp}, {"resize", Resize}, {"pick", Pick}),
                    ({"close_event", Close}, {"button_press_event", MouseDown},
                     {"button_release_event", MouseUp}, {"motion_notify_event", MouseMove},
                     {"scroll_event", Scroll}, {"key_press_event", KeyDown},
                     {"key_release_event", KeyUp}, {"resize_event", Resize}, {"pick_event", Pick}))
    SEXTANT_PY_ENUM(PickKind,
                    ({"none", None}, {"line", Line}, {"scatter", Scatter}, {"scatter_z", ScatterZ},
                     {"bar", Bar}, {"heatmap", Heatmap}, {"bar3d", Bar3D}, {"surface", Surface},
                     {"surface_tri", SurfaceTri}, {"scatter3d", Scatter3D}, {"line3d", Line3D},
                     {"quiver", Quiver}, {"fill", Fill}, {"poly", Poly}, {"circle", Circle},
                     {"wedge", Wedge}, {"heatmap_tri", HeatmapTri}, {"contour", Contour},
                     {"quiver3d", Quiver3D}, {"pie", Pie}, {"stack", Stack}, {"bar_stack", BarStack},
                     {"isosurface", Isosurface}, {"isosurface_tet", IsosurfaceTet}, {"volume", Volume}),
                    ())
    SEXTANT_PY_ENUM(FigureImageLayer, ({"background", Background}, {"foreground", Foreground}), ())
    SEXTANT_PY_ENUM(FigureObjectKind, ({"text", Text}, {"image", Image}), ())
    SEXTANT_PY_ENUM(ThetaZero,
                    ({"e", E}, {"n", N}, {"w", W}, {"s", S}, {"ne", NE}, {"nw", NW}, {"sw", SW}, {"se", SE}),
                    ())
    SEXTANT_PY_ENUM(EventConsumed,
                    ({"none", None}, {"select", Select}, {"navigate", Navigate}, {"grid_drag", GridDrag}),
                    ())
#undef SEXTANT_PY_ENUM
#undef SEXTANT_PY_UNPAREN

    // Nested enums by hand: the Python name omits the enclosing type.
    template <>
    struct EnumNames<sextant::SvgExportOptions::PlaneImage> {
        using enum sextant::SvgExportOptions::PlaneImage;
        static constexpr const char* py_name = "PlaneImage";
        static inline const NameList<sextant::SvgExportOptions::PlaneImage> names{
            {"warped", Warped}, {"affine", Affine}};
        static inline const NameList<sextant::SvgExportOptions::PlaneImage> aliases{};
    };

    template <>
    struct EnumNames<sextant::ColorNorm::Kind> {
        using enum sextant::ColorNorm::Kind;
        static constexpr const char* py_name = "NormKind";
        static inline const NameList<sextant::ColorNorm::Kind> names{
            {"linear", Linear}, {"log", Log}, {"two_slope", TwoSlope}, {"boundaries", Boundaries}};
        static inline const NameList<sextant::ColorNorm::Kind> aliases{};
    };

    // "#rrggbb", "#rrggbbaa", a name (sextant's), or 3/4 floats in [0, 1].
    std::optional<sextant::Color> color_from_python(nb::handle h) noexcept;
    constexpr const char* kColorHint =
        "a color: a name (red, blue, green, orange, purple, cyan, black, white, gray), "
        "'#rrggbb', '#rrggbbaa' or an (r, g, b[, a]) tuple of floats in [0, 1]";

    // A colormap by name: sextant's (any case, "_r" for reversed, registered
    // ones too) or "grey"/"grey_r"; or any object with a str `name` attribute
    // (a matplotlib Colormap).
    std::optional<sextant::Colormap> colormap_from_python(nb::handle h) noexcept;
    constexpr const char* kColormapHint =
        "a colormap name: one of sextant.colormaps(), optionally ending in '_r' (reversed)";

    // The built-in colormaps, in declaration order (Colormap's id order).
    const std::vector<sextant::Colormap>& builtin_colormaps();

    // A tuple or list of exactly `n` numbers.
    bool numbers_from_python(nb::handle h, std::size_t n, double* out) noexcept;

    // The member of sextant._enums.<cls> whose value is `value` (a new
    // reference); the plain string if that class cannot be had.
    PyObject* enum_member(const char* cls, std::string_view value) noexcept;

    // For _enums.py and tests: {class name: {"names": [...], "aliases": {...}}}.
    nb::dict enum_tables();

    // The bound sextant.ColorNorm: a wrapper, as nanobind cannot bind a type that has a caster.
    struct PyColorNorm {
        sextant::ColorNorm n;
    };
} // namespace sextant_py

namespace nanobind::detail {
    template <class Inner>
    struct type_caster<sextant_py::ArrayOf<Inner>> {
        NB_TYPE_CASTER(sextant_py::ArrayOf<Inner>, const_name("ArrayLike"))

        bool from_python(handle src, uint32_t flags, cleanup_list* cleanup) noexcept {
            make_caster<Inner> c;
            if (c.from_python(src, flags, cleanup)) return take(c.value);
            if (!(flags & static_cast<uint32_t>(cast_flags::convert))) return false;
            try {
                object np = module_::import_("numpy");
                object arr = np.attr("asarray")(src, arg("dtype") = np.attr("float64"));
                if (!c.from_python(arr, flags, cleanup)) return false;
                return take(c.value); // holds a reference to arr, or a copy
            } catch (python_error&) {
                return false; // not array-like: nanobind reports the mismatch
            }
        }

        // Copies from the import at hand: the exporter may not allow a second one.
        bool take(const Inner& a) noexcept {
            if (reinterpret_cast<std::uintptr_t>(a.data()) % alignof(double) == 0) {
                value.a = a;
                return true;
            }
            try {
                std::vector<std::size_t> shape(a.ndim());
                for (std::size_t i = 0; i < shape.size(); ++i) shape[i] = a.shape(i);
                auto copy = std::make_unique<double[]>(a.size());
                std::memcpy(copy.get(), static_cast<const void*>(a.data()), a.size() * sizeof(double));
                capsule owner(copy.get(), [](void* p) noexcept { delete[] static_cast<double*>(p); });
                const double* data = copy.release();
                value.a = Inner(data, shape.size(), shape.data(), owner);
                return true;
            } catch (const std::exception&) {
                return false;
            }
        }
    };

    // Name only: typed<object, NumpyOf<...>> converts through object's caster.
    template <class T, bool OrNone>
    struct type_caster<sextant_py::NumpyOf<T, OrNone>> {
        static constexpr auto Dtype = const_name<std::is_same_v<T, double>>(
            const_name("float64"),
            const_name<std::is_same_v<T, bool>>(
                const_name("bool"),
                const_name<std::is_same_v<T, std::uint8_t>>(const_name("uint8"), const_name("uint32"))));
        static constexpr auto None = const_name<OrNone>(const_name(" | None"), const_name(""));
        static constexpr auto Name = const_name('@') + const_name("ArrayLike") + const_name('@') +
                                     const_name("numpy.typing.NDArray[numpy.") + Dtype + const_name("]") +
                                     None + const_name('@');
    };

    template <sextant_py::StubName S>
    struct type_caster<sextant_py::Named<S>> {
        static constexpr auto Name = const_name(S.text);
    };

    // Full specializations below: nanobind's own enum caster is a partial one.
    template <class E>
    struct sextant_enum_caster {
        NB_TYPE_CASTER(E, const_name("str"))

        bool from_python(handle src, uint32_t, cleanup_list*) noexcept {
            if (!PyUnicode_Check(src.ptr())) return false;
            Py_ssize_t n = 0;
            const char* s = PyUnicode_AsUTF8AndSize(src.ptr(), &n);
            if (!s) {
                PyErr_Clear();
                return false;
            }
            auto v = sextant_py::enum_from_string<E>({s, static_cast<std::size_t>(n)});
            if (!v) return false;
            value = *v;
            return true;
        }

        static handle from_cpp(E v, rv_policy, cleanup_list*) noexcept {
            return sextant_py::enum_member(sextant_py::EnumNames<E>::py_name, sextant_py::enum_to_string(v));
        }
    };

    // Named for the stubs: `LineStyleLike` in (the member or any listed string,
    // an alias the stub generator writes), the _enums class out.
#define SEXTANT_PY_ENUM_CASTER(E)                                               \
    template <> struct type_caster<sextant::E> : sextant_enum_caster<sextant::E> { \
        static constexpr auto Name = io_name(#E "Like", "sextant._enums." #E);   \
    };
    SEXTANT_PY_ENUM_CASTER(LineStyle)
    SEXTANT_PY_ENUM_CASTER(MarkerStyle)
    SEXTANT_PY_ENUM_CASTER(DrawStyle)
    SEXTANT_PY_ENUM_CASTER(Orientation)
    SEXTANT_PY_ENUM_CASTER(StackBaseline)
    SEXTANT_PY_ENUM_CASTER(QuiverPivot)
    SEXTANT_PY_ENUM_CASTER(CapStyle)
    SEXTANT_PY_ENUM_CASTER(AxisPosition)
    SEXTANT_PY_ENUM_CASTER(Scale)
    SEXTANT_PY_ENUM_CASTER(Adjustable)
    SEXTANT_PY_ENUM_CASTER(LegendAnchor)
    SEXTANT_PY_ENUM_CASTER(ColorbarAnchor)
    SEXTANT_PY_ENUM_CASTER(HAlign)
    SEXTANT_PY_ENUM_CASTER(VAlign)
    SEXTANT_PY_ENUM_CASTER(Coords)
    SEXTANT_PY_ENUM_CASTER(AxLineMode)
    SEXTANT_PY_ENUM_CASTER(ArrowHead)
    SEXTANT_PY_ENUM_CASTER(PanelTheme)
    SEXTANT_PY_ENUM_CASTER(MathFontset)
    SEXTANT_PY_ENUM_CASTER(Projection)
    SEXTANT_PY_ENUM_CASTER(PlaneOrientation)
    SEXTANT_PY_ENUM_CASTER(Aspect3D)
    SEXTANT_PY_ENUM_CASTER(EventKind)
    SEXTANT_PY_ENUM_CASTER(PickKind)
    SEXTANT_PY_ENUM_CASTER(EventConsumed)
    SEXTANT_PY_ENUM_CASTER(FigureImageLayer)
    SEXTANT_PY_ENUM_CASTER(FigureObjectKind)
    SEXTANT_PY_ENUM_CASTER(ThetaZero)
#undef SEXTANT_PY_ENUM_CASTER
    template <>
    struct type_caster<sextant::SvgExportOptions::PlaneImage> : sextant_enum_caster<sextant::SvgExportOptions::PlaneImage> {
        static constexpr auto Name = io_name("PlaneImageLike", "sextant._enums.PlaneImage");
    };
    template <>
    struct type_caster<sextant::ColorNorm::Kind> : sextant_enum_caster<sextant::ColorNorm::Kind> {
        static constexpr auto Name = io_name("NormKindLike", "sextant._enums.NormKind");
    };

    // A ColorNorm in: the bound sextant.ColorNorm or "linear" / "log"; out: the
    // bound object (binding in data.cpp).
    template <>
    struct type_caster<sextant::ColorNorm> {
        NB_TYPE_CASTER(sextant::ColorNorm, io_name("ColorNormLike", "sextant.ColorNorm | str"))

        bool from_python(handle src, uint32_t flags, cleanup_list* cleanup) noexcept {
            if (PyUnicode_Check(src.ptr())) {
                Py_ssize_t n = 0;
                const char* s = PyUnicode_AsUTF8AndSize(src.ptr(), &n);
                if (!s) {
                    PyErr_Clear();
                    return false;
                }
                const std::string f = sextant_py::fold({s, static_cast<std::size_t>(n)});
                if (f == "linear") value = sextant::ColorNorm::linear();
                else if (f == "log") value = sextant::ColorNorm::log();
                else return false;
                return true;
            }
            if (!isinstance<sextant_py::PyColorNorm>(src)) return false;
            value = inst_ptr<sextant_py::PyColorNorm>(src)->n;
            return true;
        }

        static handle from_cpp(const sextant::ColorNorm& v, rv_policy, cleanup_list*) noexcept {
            return nanobind::cast(sextant_py::PyColorNorm{v}).release();
        }
    };

    // Vec3 and BoxAspect: (x, y, z).
    template <class T>
    struct xyz_caster {
        NB_TYPE_CASTER(T, const_name("tuple[float, float, float]"))

        bool from_python(handle src, uint32_t, cleanup_list*) noexcept {
            double v[3];
            if (!sextant_py::numbers_from_python(src, 3, v)) return false;
            value = {v[0], v[1], v[2]};
            return true;
        }

        static handle from_cpp(const T& t, rv_policy, cleanup_list*) noexcept {
            return make_tuple(t.x, t.y, t.z).release();
        }
    };
    template <> struct type_caster<sextant::Vec3> : xyz_caster<sextant::Vec3> {};
    template <> struct type_caster<sextant::BoxAspect> : xyz_caster<sextant::BoxAspect> {};

    template <>
    struct type_caster<sextant::Color> {
        NB_TYPE_CASTER(sextant::Color, const_name("str | tuple[float, ...]"))

        bool from_python(handle src, uint32_t, cleanup_list*) noexcept {
            auto c = sextant_py::color_from_python(src);
            if (!c) return false;
            value = *c;
            return true;
        }

        static handle from_cpp(const sextant::Color& c, rv_policy, cleanup_list*) noexcept {
            return make_tuple(c.r, c.g, c.b, c.a).release();
        }
    };

    // A name in (see colormap_from_python), the name out: an _enums.Colormap
    // member for a built-in, the plain string for a reversed or registered map.
    template <>
    struct type_caster<sextant::Colormap> {
        NB_TYPE_CASTER(sextant::Colormap, io_name("ColormapLike", "sextant._enums.Colormap | str"))

        bool from_python(handle src, uint32_t, cleanup_list*) noexcept {
            auto c = sextant_py::colormap_from_python(src);
            if (!c) return false;
            value = *c;
            return true;
        }

        static handle from_cpp(const sextant::Colormap& c, rv_policy, cleanup_list*) noexcept {
            try {
                return sextant_py::enum_member("Colormap", c.name());
            } catch (...) {
                return nullptr;
            }
        }
    };

    template <>
    struct type_caster<sextant::Range> {
        NB_TYPE_CASTER(sextant::Range, const_name("tuple[float, float]"))

        bool from_python(handle src, uint32_t, cleanup_list*) noexcept {
            double v[2];
            if (!sextant_py::numbers_from_python(src, 2, v)) return false;
            value = {v[0], v[1]};
            return true;
        }

        static handle from_cpp(const sextant::Range& r, rv_policy, cleanup_list*) noexcept {
            return make_tuple(r.lo, r.hi).release();
        }
    };

    template <>
    struct type_caster<sextant::SubplotSpan> {
        NB_TYPE_CASTER(sextant::SubplotSpan, const_name("tuple[int, int]"))

        bool from_python(handle src, uint32_t, cleanup_list*) noexcept {
            if (!PyTuple_Check(src.ptr()) || PyTuple_Size(src.ptr()) != 2) return false;
            const long a = PyLong_AsLong(PyTuple_GetItem(src.ptr(), 0));
            const long b = PyLong_AsLong(PyTuple_GetItem(src.ptr(), 1));
            if (PyErr_Occurred()) {
                PyErr_Clear();
                return false;
            }
            value = {static_cast<int>(a), static_cast<int>(b)};
            return true;
        }

        static handle from_cpp(const sextant::SubplotSpan& s, rv_policy, cleanup_list*) noexcept {
            return make_tuple(s.first, s.last).release();
        }
    };

    template <>
    struct type_caster<sextant::FigureSize> {
        NB_TYPE_CASTER(sextant::FigureSize, const_name("tuple[int, int]"))

        bool from_python(handle, uint32_t, cleanup_list*) noexcept { return false; }

        static handle from_cpp(const sextant::FigureSize& s, rv_policy, cleanup_list*) noexcept {
            return make_tuple(s.width, s.height).release();
        }
    };
} // namespace nanobind::detail
