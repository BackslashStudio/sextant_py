// Per-figure state shared by the Python wrappers, and the locking rule every
// binding follows.
#pragma once

#include <sextant/sextant.h>

#include <nanobind/nanobind.h>

#include <atomic>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace sextant_py {
    namespace nb = nanobind;

    // One per sextant::Figure. A figure and every axes it hands out form one
    // object graph that sextant leaves the caller to serialise; `graph` is that
    // exclusion, taken around every call into the graph.
    //
    // Only Python objects (the Figure and Axes wrappers, and the shown-figure
    // list of keep_shown()) own a FigureState, so the last owner always goes
    // away with the GIL held -- which the destructor
    // relies on, since the stable ABI has no way to ask. Code that needs one
    // from another thread must hold a weak_ptr.
    struct FigureState {
        explicit FigureState(std::shared_ptr<sextant::Figure> f) : fig(std::move(f)) {}
        ~FigureState();
        FigureState(const FigureState&) = delete;
        FigureState& operator=(const FigureState&) = delete;

        std::mutex graph;
        // The thread inside locked(), which sets it; that thread alone can find
        // its own id here.
        std::atomic<std::thread::id> graph_owner{};
        // Reset only by the destructor, so the lock-free calls (is_open(),
        // wait_closed()) may read it without `graph`.
        std::shared_ptr<sextant::Figure> fig;
        // The host of each live cell, under graph. A queued event must still
        // find it if its Python wrapper has gone, but never create a subplot.
        using Host = std::variant<std::shared_ptr<sextant::Axes>, std::shared_ptr<sextant::Axes3D>,
                                  std::shared_ptr<sextant::PolarAxes>>;
        std::unordered_map<sextant::CellId, Host> hosts;
        // An explicitly emptied figure stays empty on show(), unlike a new one.
        bool explicitly_emptied = false;
        // The Python wrapper handed out for each axes, so fig.axes() is
        // fig.axes(). Keyed by the C++ object; GIL-protected.
        std::unordered_map<const void*, nb::weakref> wrappers;

        // Ids of the callbacks connected through Python, so the exit sweep can
        // take every Python callable out of sextant. GIL-protected.
        std::vector<int> connections;
    };

    // Keeps `st` until the current event dispatch has returned: a callback may
    // drop the last Python reference to the figure it is being called for, and
    // a figure must not be destroyed from inside its own dispatch. GIL held.
    void defer_release(std::shared_ptr<FigureState> st);

    // Keeps a shown figure -- its Python object `fig`, which owns the
    // callbacks -- while its window is open, as matplotlib does: show(block=False)
    // in a function does not close the window, or disconnect its callbacks, when
    // the function's last reference goes. drain_deferred() lets it go once the window has closed, close()
    // and the exit sweep at once. GIL held.
    void keep_shown(nb::handle fig, std::shared_ptr<FigureState> st);
    void forget_shown(const FigureState& st);

    // Releases what defer_release() and keep_shown() kept (the latter once its
    // window has closed and its last events are delivered). Call with the GIL
    // held, after a call that dispatched events has returned.
    void drain_deferred();

    // A KeyboardInterrupt raised inside an event callback, which cannot
    // propagate from there: the wait that delivered it raises it instead.
    // GIL held.
    void note_interrupt();

    // Raise KeyboardInterrupt (or another signal's exception) if one is due:
    // a pending signal or note_interrupt(). GIL held.
    void check_signals();

    // A diagnostic can call back into this same graph. Defer it until the
    // outermost locked() on this thread has unlocked and regained the GIL.
    struct DeferMessages {
        DeferMessages();
        ~DeferMessages();
        DeferMessages(const DeferMessages&) = delete;
        DeferMessages& operator=(const DeferMessages&) = delete;
    };

    // Holds st.graph. Throws if this thread already does: a message handler
    // called during the call that holds it would wait on itself.
    class GraphLock {
    public:
        explicit GraphLock(FigureState& st) : st_(st) {
            if (st.graph_owner.load() == std::this_thread::get_id())
                throw std::runtime_error(
                    "this figure is already in a call on this thread: a message handler "
                    "called while show() waits for its window cannot use that figure");
            st.graph.lock();
            st.graph_owner.store(std::this_thread::get_id());
        }
        ~GraphLock() {
            st_.graph_owner.store(std::thread::id{});
            st_.graph.unlock();
        }
        GraphLock(const GraphLock&) = delete;
        GraphLock& operator=(const GraphLock&) = delete;

    private:
        FigureState& st_;
    };

    // Release the GIL before waiting for the graph lock. Destruction in
    // reverse order also delivers diagnostics if f() throws.
    template <class F>
    decltype(auto) locked(FigureState& st, F&& f) {
        DeferMessages messages;
        nb::gil_scoped_release nogil;
        GraphLock lock(st);
        return std::forward<F>(f)();
    }

    // A new FigureState, recorded for run() and the exit sweep. GIL held.
    std::shared_ptr<FigureState> register_figure(std::shared_ptr<sextant::Figure> fig);

    // Every figure whose wrappers are still alive. GIL held.
    std::vector<std::shared_ptr<FigureState>> live_figures();

    // Set by the exit sweep (_shutdown), after which Python may be finalizing.
    bool shutting_down();

    // Drop the user's message handler (the exit sweep does, with the interpreter
    // whole: a lambda holds its module's globals, and so every Figure in them). GIL held.
    void release_message_handler();

    // Wait for st's window to close, `timeout` seconds at most (negative:
    // forever), with the GIL released in short slices and Ctrl+C checked
    // between them. Lock-free. GIL held on entry.
    bool wait_closed(FigureState& st, double timeout);

    // Install/remove the REPL's PyOS_InputHook (keeps windows pumped and events
    // delivered while the prompt waits). GIL held.
    bool install_input_hook();
    void uninstall_input_hook();

    void bind_figure(nb::module_& m);
    void bind_axes(nb::module_& m);
    void bind_messages(nb::module_& m);
    void bind_lifecycle(nb::module_& m);

    // Python wrapper for `ax`, the one already handed out if it is alive.
    template <class Wrapper, class T>
    nb::typed<nb::object, Wrapper> wrap(const std::shared_ptr<FigureState>& st, std::shared_ptr<T> obj) {
        const void* key = obj.get();
        if (auto it = st->wrappers.find(key); it != st->wrappers.end()) {
            nb::object alive = it->second();
            if (!alive.is_none()) return alive;
        }
        nb::object o = nb::cast(Wrapper{st, std::move(obj)}, nb::rv_policy::move);
        st->wrappers.insert_or_assign(key, nb::weakref(o));
        return o;
    }
} // namespace sextant_py
