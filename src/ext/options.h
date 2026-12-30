// sextant's option structs as keyword arguments: one field table per struct,
// and apply() that sets fields from a kwargs/dict by name. A nested struct
// (LineOptions::errorbar, FigureOptions::margins) takes a dict.
//
// Every field of a struct must be listed here: a field added to a sextant
// header is a binding edit (tests/test_options.py sets every listed name).
#pragma once

#include "casters.h"
#include "wrappers.h"

#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace sextant_py {
    // Prepared with the GIL, applied once under the graph lock. The edits own
    // only C++ values, never the Python objects they came from.
    template <class T>
    using Patch = std::vector<std::function<void(T&)>>;

    template <class T>
    struct Field {
        const char* name;
        // Sets the field from `v`; `ctx` ("line()") and `path` ("errorbar.capsize")
        // are for the message when `v` does not fit.
        void (*set)(T& o, nb::handle v, const std::string& ctx, const std::string& path);
        // The Python annotation of what `set` takes, for the type stubs.
        std::string (*type)();
        // The field's value as Python for to_dict(); null for write-only builder calls.
        nb::object (*get)(const T& o);
        // Append the assignment for a later merge; unused for SVG builder calls.
        void (*prepare)(Patch<T>&, nb::handle, const std::string&, const std::string&) = nullptr;
    };

    template <class T>
    struct Fields; // specialised per struct: `name`, `list()`

    template <class T>
    constexpr bool has_fields = requires { Fields<T>::list(); };

    // A caster name's input side: nanobind writes io_name(in, out) as "@in@out@".
    inline std::string input_side(const char* text) {
        std::string out;
        for (const char* p = text; *p; ++p) {
            if (*p != '@') {
                out += *p;
                continue;
            }
            while (*++p && *p != '@') out += *p;     // in
            while (*p && *++p && *p != '@') {}       // out
        }
        return out;
    }

    using LegendEntries = decltype(sextant::LegendOptions::entries);

    // What a field of type F takes, as a Python annotation. A nested struct is
    // the TypedDict of its name, which the stub generator writes.
    template <class F>
    std::string annotation(std::string_view name) {
        if (name == "zorder") return "ZorderLike";
        if constexpr (has_fields<F>) return Fields<F>::name;
        else if constexpr (std::is_same_v<F, LegendEntries>) return "collections.abc.Sequence[LegendEntry] | None";
        else if constexpr (std::is_same_v<F, std::vector<double>>) return "ArrayLike | float | None";
        else if constexpr (std::is_same_v<F, std::vector<bool>>) return "ArrayLike | None";
        else if constexpr (std::is_same_v<F, std::vector<sextant::VolumeOpacity>>)
            return "collections.abc.Sequence[tuple[float, float]] | numpy.typing.NDArray[Any]";
        else return input_side(nb::detail::make_caster<F>::Name.text);
    }

    template <class T>
    std::string field_names() {
        std::string out;
        for (const auto& f : Fields<T>::list()) out += (out.empty() ? "" : ", ") + std::string(f.name);
        return out;
    }

    // What a value for a field of type F looks like, for error messages.
    template <class F>
    std::string expected() {
        if constexpr (is_named_enum<F>) return "one of " + enum_choices<F>();
        else if constexpr (std::is_same_v<F, sextant::Color> || std::is_same_v<F, std::optional<sextant::Color>>)
            return kColorHint;
        else if constexpr (std::is_same_v<F, sextant::Colormap>) return kColormapHint;
        else if constexpr (std::is_same_v<F, std::vector<double>>) return "a 1-D array of numbers, a number or None";
        else if constexpr (std::is_same_v<F, std::vector<bool>>) return "a 1-D array of booleans or None";
        else if constexpr (std::is_same_v<F, std::vector<sextant::VolumeOpacity>>)
            return "a sequence of (value, alpha) pairs or an (n, 2) array";
        else return input_side(nb::detail::make_caster<F>::Name.text);
    }

    template <class T>
    void apply(T& o, nb::handle mapping, const std::string& ctx, const std::string& prefix = "");

    // A per-point field (sizes, bottom): any 1-D array-like through numpy, a
    // single number as one value, None as empty.
    bool doubles_from_python(nb::handle h, std::vector<double>& out);

    // A per-point mask (FillOptions::exclude): any 1-D array-like numpy makes
    // booleans of, None as empty.
    bool bools_from_python(nb::handle h, std::vector<bool>& out);

    bool opacity_from_python(nb::handle h, std::vector<sextant::VolumeOpacity>& out);

    template <class F>
    void check_nested(nb::handle v, const std::string& ctx, const std::string& path) {
        if (!PyDict_Check(v.ptr()))
            throw nb::type_error((ctx + ": '" + path + "' takes a dict of " + Fields<F>::name +
                                  " fields: " + field_names<F>()).c_str());
    }

    template <class F>
    void assign(F& dst, nb::handle v, const std::string& ctx, const std::string& path) {
        if constexpr (std::is_same_v<F, int>) {
            if (path == "zorder") {
                dst = zorder_from_python(v);
                return;
            }
        }
        if constexpr (std::is_same_v<F, LegendEntries>) {
            if (v.is_none()) return dst.reset();
            std::vector<nb::dict> items;
            if (!nb::try_cast(v, items)) throw nb::type_error("legend: entries expects a sequence of dicts or None");
            auto& entries = dst.emplace();
            entries.reserve(items.size());
            for (const auto& item : items) {
                const auto prefix = path + "[" + std::to_string(entries.size()) + "].";
                apply(entries.emplace_back(), item, ctx, prefix);
            }
        } else if constexpr (std::is_same_v<F, std::vector<double>> || std::is_same_v<F, std::vector<bool>> ||
                      std::is_same_v<F, std::vector<sextant::VolumeOpacity>>) {
            const bool ok = [&] {
                if constexpr (std::is_same_v<F, std::vector<double>>) return doubles_from_python(v, dst);
                else if constexpr (std::is_same_v<F, std::vector<bool>>) return bools_from_python(v, dst);
                else return opacity_from_python(v, dst);
            }();
            if (!ok)
                throw nb::type_error((ctx + ": bad value for '" + path + "': " +
                                      nb::cast<std::string>(nb::repr(v)) + " (expected " +
                                      expected<F>() + ")").c_str());
        } else if constexpr (has_fields<F>) {
            check_nested<F>(v, ctx, path);
            apply(dst, v, ctx, path + ".");
        } else {
            try {
                dst = nb::cast<F>(v);
            } catch (const nb::cast_error&) {
                throw nb::type_error((ctx + ": bad value for '" + path + "': " +
                                      nb::cast<std::string>(nb::repr(v)) + " (expected " +
                                      expected<F>() + ")").c_str());
            }
        }
    }

    template <class T, class Visit>
    void visit_fields(nb::handle mapping, const std::string& ctx, const std::string& prefix, Visit visit) {
        // Owning references: converting a value runs Python, which may change the
        // dict or drop its last reference to a value still being read.
        nb::list items = nb::borrow<nb::dict>(mapping).items();
        for (nb::handle item : items) {
            nb::object k = nb::borrow(item[0]), v = nb::borrow(item[1]);
            const std::string key = nb::cast<std::string>(k);
            const Field<T>* hit = nullptr;
            for (const auto& f : Fields<T>::list())
                if (key == f.name) hit = &f;
            if (!hit) {
                const std::string where = prefix.empty()
                    ? ctx + " got an unexpected keyword argument '" + key + "'"
                    : ctx + ": '" + prefix.substr(0, prefix.size() - 1) + "' has no field '" + key + "'";
                throw nb::type_error((where + " (" + Fields<T>::name + " fields: " +
                                      field_names<T>() + ")").c_str());
            }
            visit(*hit, v, prefix + key);
        }
    }

    template <class T>
    void apply(T& o, nb::handle mapping, const std::string& ctx, const std::string& prefix) {
        visit_fields<T>(mapping, ctx, prefix, [&](const Field<T>& f, nb::handle v, const std::string& path) {
            f.set(o, v, ctx, path);
        });
    }

    template <class T>
    Patch<T> prepare_patch(nb::handle mapping, const std::string& ctx, const std::string& prefix = "") {
        Patch<T> patch;
        visit_fields<T>(mapping, ctx, prefix, [&](const Field<T>& f, nb::handle v, const std::string& path) {
            f.prepare(patch, v, ctx, path);
        });
        return patch;
    }

    template <class T, class F>
    void prepare_field(Patch<T>& patch, F T::*member, nb::handle v, const std::string& ctx, const std::string& path) {
        if constexpr (has_fields<F>) {
            // Do not replace the whole nested struct: its other fields may have changed too.
            check_nested<F>(v, ctx, path);
            auto nested = prepare_patch<F>(v, ctx, path + ".");
            patch.emplace_back([member, nested = std::move(nested)](T& o) {
                for (const auto& edit : nested) edit(o.*member);
            });
        } else {
            F value{};
            assign(value, v, ctx, path);
            patch.emplace_back([member, value = std::move(value)](T& o) mutable {
                o.*member = std::move(value);
            });
        }
    }

    // Conversion can itself call back into the figure. Resolve the index and
    // read the current options only afterwards, in the same lock as the write.
    template <class T, class O>
    auto option_setter(const char* ctx, std::size_t (T::*count)() const,
                       O (T::*get)(std::size_t) const, T& (T::*set)(std::size_t, O)) {
        return [ctx, count, get, set](SelfOf<T> self, std::int64_t i, const nb::kwargs& kw) {
            // A bad index is reported before any keyword, as it always was.
            read(*self.p, [&](T& ax) { return index(i, (ax.*count)()); });
            auto patch = prepare_patch<O>(kw, ctx);
            return chain(self, [&](T& ax) {
                const auto j = index(i, (ax.*count)());
                auto o = (ax.*get)(j);
                for (const auto& edit : patch) edit(o);
                (ax.*set)(j, std::move(o));
            });
        };
    }

    // A field's value as Python: a nested struct as a dict of its fields, a
    // per-point vector as a list, the rest through its caster.
    template <class T>
    nb::dict to_dict(const T& o);

    template <class F>
    nb::object to_py(const F& v) {
        if constexpr (has_fields<F>) return to_dict(v);
        else if constexpr (std::is_same_v<F, LegendEntries>) {
            if (!v) return nb::none();
            nb::list entries;
            for (const auto& entry : *v) entries.append(to_dict(entry));
            return entries;
        }
        else if constexpr (std::is_same_v<F, std::vector<sextant::VolumeOpacity>>) {
            nb::list points;
            for (const auto& p : v) points.append(nb::make_tuple(p.value, p.alpha));
            return points;
        } else return nb::cast(v);
    }

    // Every field of `o` by name, in declaration order: what an options getter
    // (line_options(i), ...) returns, and what set_*_options() and the plotting
    // call take back as keywords.
    template <class T>
    nb::dict to_dict(const T& o) {
        nb::dict d;
        for (const auto& f : Fields<T>::list())
            if (f.get) d[f.name] = f.get(o);
        return d;
    }

    // A T from `kwargs` over `init` (T's defaults unless given).
    template <class T>
    T options(const std::string& ctx, const nb::kwargs& kwargs, T init = {}) {
        apply(init, kwargs, ctx);
        return init;
    }

#define SEXTANT_PY_FIELD_AS(f, py)                                                   \
    Field<Self>{py, [](Self& o, nb::handle v, const std::string& ctx, const std::string& path) { \
        assign(o.f, v, ctx, path);                                                   \
    }, [] { return annotation<decltype(Self::f)>(py); },                            \
    [](const Self& o) { return to_py(o.f); },                                         \
    [](Patch<Self>& patch, nb::handle v, const std::string& ctx, const std::string& path) { \
        prepare_field<Self, decltype(Self::f)>(patch, &Self::f, v, ctx, path);         \
    }}
#define SEXTANT_PY_FIELD(f) SEXTANT_PY_FIELD_AS(f, #f)
#define SEXTANT_PY_OPTIONS(T, ...)                                                   \
    template <>                                                                      \
    struct Fields<sextant::T> {                                                      \
        using Self = sextant::T;                                                     \
        static constexpr const char* name = #T;                                      \
        static const std::vector<Field<Self>>& list() {                              \
            static const std::vector<Field<Self>> l{__VA_ARGS__};                    \
            return l;                                                                \
        }                                                                            \
    };
#define F SEXTANT_PY_FIELD
// A field named after a Python keyword takes a trailing underscore (PEP 8):
// AxLineOptions' `from` is from_=.
#define F_KW(f) SEXTANT_PY_FIELD_AS(f, #f "_")

    // Nested ones first: their Fields must exist where a parent's assign() is
    // instantiated.
    SEXTANT_PY_OPTIONS(ErrorBarOptions,
                       F(color), F(linewidth), F(capsize), F(capstyle), F(boxwidth), F(box_alpha),
                       F(whisker_from_box), F(box_line), F(box_line_color))
    SEXTANT_PY_OPTIONS(FigureMargins, F(left), F(right), F(top), F(bottom))
    SEXTANT_PY_OPTIONS(Spine, F(on), F(color))
    SEXTANT_PY_OPTIONS(Spines, F(bottom), F(left), F(top), F(right))
    SEXTANT_PY_OPTIONS(ErrorBar3DOptions,
                       F(color), F(linewidth), F(capsize), F(capstyle), F(boxwidth), F(box_alpha))

    SEXTANT_PY_OPTIONS(LineOptions,
                       F(color), F(linewidth), F(linestyle), F(name), F(show_legend), F(visible), F(zorder), F(alpha),
                       F(loop), F(marker), F(markersize), F(drawstyle), F(errorbar), F(hint_labels))
    SEXTANT_PY_OPTIONS(ScatterOptions,
                       F(color), F(size), F(sizes), F(marker), F(name), F(show_legend), F(visible), F(zorder), F(alpha),
                       F(filled), F(edgecolor), F(edge_linewidth), F(errorbar), F(hint_labels))
    SEXTANT_PY_OPTIONS(ScatterZOptions,
                       F(cmap), F(size), F(sizes), F(marker), F(alpha), F(filled), F(edgecolor),
                       F(edge_linewidth), F(vmin), F(vmax), F(norm), F(colorbar), F(name), F(show_legend), F(visible), F(zorder), F(errorbar), F(hint_labels))
    SEXTANT_PY_OPTIONS(BarOptions,
                       F(color), F(orientation), F(bottom), F(width), F(alpha), F(name), F(show_legend), F(visible), F(zorder),
                       F(edgecolor), F(linewidth), F(errorbar), F(hint_labels), F(widths), F(colors))
    SEXTANT_PY_OPTIONS(InsetIndicatorOptions, F(color), F(linewidth), F(linestyle), F(alpha), F(visible))
    SEXTANT_PY_OPTIONS(AxLineOptions,
                       F(orientation), F(color), F(linewidth), F(linestyle), F(alpha), F_KW(from), F(to),
                       F(name), F(show_legend), F(visible), F(zorder))
    SEXTANT_PY_OPTIONS(AxSpanOptions,
                       F(orientation), F(color), F(alpha), F(edgecolor), F(linewidth), F_KW(from), F(to),
                       F(name), F(show_legend), F(visible), F(zorder))
    SEXTANT_PY_OPTIONS(FillOptions,
                       F(orientation), F(color), F(alpha), F(edgecolor), F(linewidth), F(linestyle),
                       F(drawstyle), F(exclude), F(interpolate), F(name), F(show_legend), F(visible), F(zorder))
    SEXTANT_PY_OPTIONS(PolyOptions,
                       F(color), F(alpha), F(edgecolor), F(linewidth), F(linestyle), F(space), F(name),
                       F(show_legend), F(visible), F(zorder))
    SEXTANT_PY_OPTIONS(CircleOptions,
                       F(color), F(alpha), F(edgecolor), F(linewidth), F(linestyle), F(name), F(show_legend),
                       F(visible), F(zorder))
    SEXTANT_PY_OPTIONS(WedgeOptions,
                       F(color), F(alpha), F(edgecolor), F(linewidth), F(linestyle), F(inner), F(name),
                       F(show_legend), F(visible), F(zorder))
    SEXTANT_PY_OPTIONS(PieOptions,
                       F(labels), F(explode), F(colors), F(autopct), F(pctdistance), F(labeldistance),
                       F(startangle), F(counterclock), F(radius), F(cx), F(cy), F(normalize), F(inner),
                       F(edgecolor), F(linewidth), F(alpha), F(fontsize), F(textcolor), F(name),
                       F(show_legend), F(visible), F(zorder))
    SEXTANT_PY_OPTIONS(StackOptions,
                       F(orientation), F(baseline), F(colors), F(names), F(alpha), F(edgecolor), F(linewidth),
                       F(linestyle), F(drawstyle), F(name), F(show_legend), F(visible), F(zorder))
    SEXTANT_PY_OPTIONS(BarStackOptions,
                       F(orientation), F(bottom), F(colors), F(names), F(width), F(alpha), F(edgecolor),
                       F(linewidth), F(name), F(show_legend), F(visible), F(zorder), F(hint_labels))
    SEXTANT_PY_OPTIONS(QuiverOptions,
                       F(color), F(alpha), F(cmap), F(vmin), F(vmax), F(norm), F(colorbar), F(amp), F(pivot), F(width),
                       F(head_width), F(head_length), F(name), F(show_legend), F(visible), F(zorder), F(hint_labels))
    SEXTANT_PY_OPTIONS(Quiver3DOptions,
                       F(color), F(alpha), F(cmap), F(vmin), F(vmax), F(norm), F(colorbar), F(amp), F(pivot), F(width),
                       F(head_width), F(head_length), F(depthshade), F(name), F(show_legend), F(visible),
                       F(hint_labels), F(zorder))
    SEXTANT_PY_OPTIONS(HeatmapOptions,
                       F(cmap), F(vmin), F(vmax), F(norm), F(colorbar), F(name), F(visible), F(zorder), F(origin), F(contours),
                       F(contour_color), F(contour_linewidth), F(contour_labels),
                       F(contour_fontsize), F(hint_labels))
    SEXTANT_PY_OPTIONS(FigureImageOptions,
                       F(xo), F(yo), F(origin), F(layer), F(cmap), F(vmin), F(vmax), F(norm), F(alpha), F(visible), F(zorder))
    SEXTANT_PY_OPTIONS(ImageOptions, F(xrange), F(yrange), F(origin), F(visible), F(zorder), F(hint_labels))
    SEXTANT_PY_OPTIONS(HeatmapRecOptions,
                       F(cmap), F(vmin), F(vmax), F(norm), F(colorbar), F(name), F(visible), F(zorder), F(contours),
                       F(contour_color), F(contour_linewidth), F(contour_labels), F(contour_fontsize),
                       F(hint_labels))
    SEXTANT_PY_OPTIONS(HeatmapTriOptions,
                       F(cmap), F(vmin), F(vmax), F(norm), F(colorbar), F(name), F(visible), F(zorder),
                       F(hint_labels))
    SEXTANT_PY_OPTIONS(Hist2dOptions,
                       F(xbins), F(ybins), F(xrange), F(yrange), F(x_edges), F(y_edges), F(density), F(cmin),
                       F(cmax), F(cmap), F(norm), F(vmin), F(vmax), F(colorbar), F(name), F(visible), F(zorder))
    SEXTANT_PY_OPTIONS(HistHexOptions,
                       F(xbins), F(ybins), F(xrange), F(yrange), F(cmin), F(cmap), F(norm), F(vmin), F(vmax),
                       F(colorbar), F(name), F(visible), F(zorder))
    SEXTANT_PY_OPTIONS(BoxWhiskerOptions,
                       F(positions), F(widths), F(orientation), F(whis), F(whis_percentiles), F(capsize),
                       F(outliers), F(outlier_marker), F(outlier_size), F(outlier_color), F(means), F(mean_marker),
                       F(mean_size), F(mean_color), F(colors), F(median_color), F(median_linewidth), F(linewidth),
                       F(box_alpha), F(name), F(visible), F(zorder))
    SEXTANT_PY_OPTIONS(ViolinOptions,
                       F(positions), F(widths), F(orientation), F(points), F(bandwidth), F(medians),
                       F(median_marker), F(median_size), F(median_color), F(lines), F(linewidth), F(line_color),
                       F(capsize), F(body_alpha), F(edgecolor), F(edge_linewidth), F(colors), F(name), F(visible),
                       F(zorder))
    SEXTANT_PY_OPTIONS(ContourOptions,
                       F(levels), F(nlevels), F(filled), F(cmap), F(norm), F(vmin), F(vmax), F(line_color),
                       F(linewidth), F(labels), F(fontsize), F(colorbar), F(name), F(visible), F(zorder))
    SEXTANT_PY_OPTIONS(GridOptions, F(color), F(linestyle), F(linewidth), F(minor), F(minor_color))
    SEXTANT_PY_OPTIONS(ScaleOptions, F(base), F(linthresh), F(linscale))
    SEXTANT_PY_OPTIONS(SecondaryAxisStyle, F(spine), F(spine_linewidth), F(show_ticks), F(show_tick_labels),
                       F(minor_ticks), F(tick_color), F(tick_length), F(tick_linewidth), F(minor_tick_length),
                       F(label_color), F(label_fontsize), F(tick_rotation), F(title_color), F(title_fontsize), F(font_path))
    SEXTANT_PY_OPTIONS(AxesStyle,
                       F(background), F(spine_color), F(spine_linewidth), F(spines), F(xaxis_y),
                       F(xaxis_z), F(yaxis_x),
                       F(yaxis_z), F(zaxis_x), F(zaxis_y), F(origin_x), F(origin_y), F(origin_z),
                       F(frame_margin), F(show_xticks), F(show_yticks), F(show_zticks),
                       F(show_xtick_labels), F(show_ytick_labels), F(tick_color),
                       F(tick_length), F(tick_linewidth), F(minor_xticks), F(minor_yticks), F(minor_zticks),
                       F(minor_tick_length),
                       F(label_color), F(label_fontsize),
                       F(xtick_color), F(ytick_color), F(ztick_color), F(xtick_length), F(ytick_length),
                       F(ztick_length), F(xtick_linewidth), F(ytick_linewidth), F(ztick_linewidth),
                       F(minor_xtick_length), F(minor_ytick_length), F(minor_ztick_length), F(xlabel_color), F(ylabel_color),
                       F(zlabel_color), F(xlabel_fontsize), F(ylabel_fontsize), F(zlabel_fontsize),
                       F(xtick_rotation), F(ytick_rotation), F(title_color), F(title_fontsize),
                       F(xtitle_color), F(xtitle_fontsize), F(ytitle_color), F(ytitle_fontsize),
                       F(ztitle_color), F(ztitle_fontsize), F(font_path))
    SEXTANT_PY_OPTIONS(LegendEntry, F(id), F(component), F(label))
    SEXTANT_PY_OPTIONS(LegendOptions,
                       F(anchor), F(margin), F(offset_x), F(offset_y), F(fontsize), F(frameon),
                       F(text_color), F(frame_color), F(border_color), F(border_linewidth),
                       F(font_path), F(ncols), F(title), F(title_fontsize), F(title_color), F(anchor_x), F(anchor_y), F(entries))
    SEXTANT_PY_OPTIONS(ColorbarOptions,
                       F(anchor), F(width), F(margin), F(offset_x), F(offset_y), F(fontsize),
                       F(text_color), F(border_color), F(border_linewidth), F(font_path))
    SEXTANT_PY_OPTIONS(SharedTitleOptions,
                       F(fontsize), F(color), F(font_path), F(align), F(offset_x), F(offset_y))
    SEXTANT_PY_OPTIONS(SuptitleOptions,
                       F(fontsize), F(color), F(font_path), F(align), F(offset_x), F(offset_y))
    SEXTANT_PY_OPTIONS(TextOptions,
                       F(fontsize), F(color), F(alpha), F(font_path), F(ha), F(va), F(rotation), F(dx), F(dy),
                       F(linespacing), F(background), F(edgecolor), F(edge_linewidth), F(pad),
                       F(clip_to_frame), F(parse_math), F(visible), F(zorder))
    SEXTANT_PY_OPTIONS(ArrowOptions,
                       F(head), F(tail), F(head_length), F(head_width), F(linewidth), F(color),
                       F(linestyle), F(gap_text), F(gap_point), F(arc))
    SEXTANT_PY_OPTIONS(PngExportOptions, F(peel_layers), F(dpi))

    // SVG rules are builder calls, not assignments to `rules`. Carry the figure
    // through apply() so each call can validate its axes in keyword order.
    struct FigureState;
    struct SvgOptions : sextant::SvgExportOptions {
        explicit SvgOptions(const FigureState& state) : owner(state) {}
        const FigureState& owner;
        static void set_rule(SvgOptions& o, nb::handle v, const std::string& ctx, const std::string& path);
    };
    template <>
    struct Fields<SvgOptions> {
        using Self = SvgOptions;
        static constexpr const char* name = "SvgExportOptions";
        static const std::vector<Field<Self>>& list() {
            static const std::vector<Field<Self>> fields{
                F(max_splits), F(max_tests), F(plane_image),
                {"vectorize", Self::set_rule, []() -> std::string {
                    return "bool | Axes3D | tuple[Axes3D, ZorderLike] | list[bool | Axes3D | tuple[Axes3D, ZorderLike]]"
                           " | dict[Never, Never] | None";
                }, nullptr},
                {"raster_res", Self::set_rule, []() -> std::string {
                    return "SupportsFloat | dict[Axes3D | tuple[Axes3D, ZorderLike], SupportsFloat] | list[Never] | None";
                }, nullptr}};
            return fields;
        }
    };

    SEXTANT_PY_OPTIONS(FigureOptions,
                       F(width), F(height), F(title), F(resizable), F(dpi), F(subplot_col_gap),
                       F(subplot_row_gap), F(margins), F(background), F(pick_radius), F(mathtext), F(math_fontset),
                       F(math_font_path), F(panel_width), F(supersample),
                       F(vsync),
                       F(theme), F(navigate))

    // 3D
    SEXTANT_PY_OPTIONS(Plane2DOptions, F(alpha), F(visible), F(zorder))
    SEXTANT_PY_OPTIONS(Bar3DOptions,
                       F(color), F(alpha), F(width), F(depth), F(bottom), F(shading), F(edges),
                       F(edgecolor), F(edge_linewidth), F(name), F(show_legend), F(visible),
                       F(hint_labels), F(zorder))
    SEXTANT_PY_OPTIONS(SurfaceOptions,
                       F(color), F(colormap), F(cmap), F(vmin), F(vmax), F(norm), F(colorbar), F(name),
                       F(show_legend), F(visible), F(alpha), F(shading), F(edges), F(edgecolor),
                       F(edge_linewidth), F(hint_labels), F(zorder))
    SEXTANT_PY_OPTIONS(IsosurfaceOptions,
                       F(color), F(colormap), F(cmap), F(vmin), F(vmax), F(norm), F(colorbar), F(name),
                       F(show_legend), F(visible), F(alpha), F(shading), F(zorder))
    SEXTANT_PY_OPTIONS(VolumeOptions,
                       F(cmap), F(vmin), F(vmax), F(norm), F(opacity), F(opacity_depth), F(alpha), F(colorbar),
                       F(name), F(visible), F(zorder))
    SEXTANT_PY_OPTIONS(SurfaceTriOptions,
                       F(color), F(cmap), F(vmin), F(vmax), F(norm), F(colorbar), F(name), F(show_legend), F(visible),
                       F(alpha), F(shading), F(edges), F(edgecolor), F(edge_linewidth),
                       F(hint_labels), F(zorder))
    SEXTANT_PY_OPTIONS(Scatter3DOptions,
                       F(color), F(size), F(sizes), F(marker), F(alpha), F(filled), F(edgecolor),
                       F(edge_linewidth), F(depthshade), F(cmap), F(vmin), F(vmax), F(norm), F(colorbar), F(name), F(show_legend), F(visible), F(errorbar),
                       F(hint_labels), F(zorder))
    SEXTANT_PY_OPTIONS(Line3DOptions,
                       F(color), F(linewidth), F(alpha), F(loop), F(depthshade), F(cmap), F(vmin),
                       F(vmax), F(norm), F(colorbar), F(name), F(show_legend), F(visible), F(errorbar), F(hint_labels), F(zorder))
    SEXTANT_PY_OPTIONS(Box3DStyle, F(pane_xy), F(pane_yz), F(pane_zx), F(pane_color), F(pane_edge_color), F(margin))
    SEXTANT_PY_OPTIONS(Camera3D, F(azimuth), F(elevation), F(target), F(zoom), F(projection), F(fov))
#undef F_KW
#undef F
#undef SEXTANT_PY_OPTIONS
#undef SEXTANT_PY_FIELD_AS
#undef SEXTANT_PY_FIELD

    // An option struct passed as one dict-valued argument (annotate()'s
    // `arrow`); None leaves T's defaults.
    template <class T>
    T options_arg(nb::handle h, const std::string& ctx, const std::string& name) {
        T o;
        if (!h.is_none()) assign(o, h, ctx, name);
        return o;
    }

    // For tests and tools/gen_stubs.py: {struct: {field: annotation}}, in
    // declaration order.
    nb::dict option_fields();
} // namespace sextant_py
