// sextant's diagnostics as Python warnings, or a Python handler.
#include "state.h"
#include "wrappers.h"

#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cstdio>
#include <string>
#include <thread>
#include <vector>

namespace sextant_py {
    namespace {
        // handler(message: str), for the stubs; None is taken and returned too.
        using HandlerFn = nb::typed<nb::callable, void(std::string)>;
        using Handler = nb::typed<nb::object, HandlerFn>;
        using OptionalHandler = nb::typed<nb::object, std::optional<HandlerFn>>;

        // The user's handler; None = warnings.warn. Heap-allocated and never
        // freed, so no Python object is released after the interpreter is gone;
        // _shutdown (atexit, interpreter whole) releases it.
        // GIL-protected.
        nb::object& user_handler() {
            static auto* h = new nb::object(nb::none());
            return *h;
        }

        // sextant's warn_no_pump() (src/window_broker.cpp): raised on a thread that
        // is blocked waiting for the main thread, often under a graph lock that only
        // the wait's end releases. Deferred, it would arrive after the hang it
        // explains, so it goes out at once; a handler that uses that figure from it
        // gets GraphLock's error. tests/test_lifecycle.py pins the core's wording.
        // The whole text: other messages may begin with a user's file name.
        constexpr std::string_view kWaitWarning =
            "still waiting for a window. On this platform windows are "
            "made and pumped on the main thread -- one shown from another thread "
            "appears once the main thread calls Figure::run(), "
            "Figure::poll_events() or Figure::wait_closed().";

        thread_local unsigned lock_depth = 0;
        thread_local std::vector<std::string> pending;

        // sextant holds no lock here, but the binding may hold a graph lock
        // on this thread. A window's messages come from the call that delivers
        // its events, or from close(), never from the window thread.
        void deliver(std::string_view msg) {
            if (shutting_down()) {
                std::fprintf(stderr, "sextant: %.*s\n", static_cast<int>(msg.size()), msg.data());
                return;
            }
            if (lock_depth != 0 && msg != kWaitWarning) {
                pending.emplace_back(msg);
                return;
            }
            nb::gil_scoped_acquire gil;
            try {
                nb::str text(msg.data(), msg.size());
                nb::object& h = user_handler();
                if (!h.is_none())
                    h(text);
                else
                    nb::module_::import_("warnings").attr("warn")(text, nb::handle(PyExc_RuntimeWarning));
            } catch (nb::python_error& e) {
                // Nowhere to raise it: the call that delivers the message is
                // not at fault, and may be on another thread than the cause.
                e.discard_as_unraisable("sextant message handler");
            }
        }
    } // namespace

    DeferMessages::DeferMessages() { ++lock_depth; }

    DeferMessages::~DeferMessages() {
        if (--lock_depth != 0 || pending.empty()) return;
        // A handler can make another graph call and drain its own messages.
        std::vector<std::string> batch;
        batch.swap(pending);
        for (const auto& msg : batch) {
            try {
                deliver(msg);
            } catch (...) {
                // As in sextant's emit_message(), a diagnostic must not fail the call.
            }
        }
    }

    void release_message_handler() { user_handler() = nb::none(); }

    void bind_messages(nb::module_& m) {
        sextant::Figure::set_message_handler(deliver);

        // A pyplot operation may need several graph calls before its handles
        // are consistent again. Queue this thread's diagnostics, not the locks.
        m.def("_defer_messages", [](nb::callable operation) {
            DeferMessages messages;
            return operation();
        });

        m.def("set_message_handler",
              [](Handler handler) -> OptionalHandler {
                  if (!handler.is_none() && !PyCallable_Check(handler.ptr()))
                      throw nb::type_error("handler must be callable or None");
                  nb::object prev = user_handler();
                  user_handler() = std::move(handler);
                  return prev;
              },
              nb::arg("handler").none(),
              "Route sextant's diagnostics to handler(message: str); None restores the default,\n"
              "warnings.warn(message, RuntimeWarning). Returns the previous handler.");

        // Tests only: call the handler sextant holds, as sextant would, on this
        // thread or a new one; with `figure`, on this thread under its graph lock.
        m.def("_emit_message", [](std::vector<std::string> msgs, bool other_thread, nb::object figure) {
            sextant::MessageHandler h = sextant::Figure::set_message_handler({});
            sextant::Figure::set_message_handler(h);
            if (!h) return;
            if (!figure.is_none()) {
                PyFigure& f = nb::cast<PyFigure&>(figure);
                locked(*f.st, [&] { for (const auto& msg : msgs) h(msg); });
                return;
            }
            nb::gil_scoped_release nogil;
            for (const auto& msg : msgs) {
                if (other_thread)
                    std::thread([&] { h(msg); }).join();
                else
                    h(msg);
            }
        }, "msgs"_a, "other_thread"_a = false, "figure"_a.none() = nb::none());
    }
} // namespace sextant_py
