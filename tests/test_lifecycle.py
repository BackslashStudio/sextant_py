"""Ownership, locking, blocking waits and shutdown."""

import _thread
import gc
import os
import pathlib
import re
import sys
import textwrap
import threading
import time

import numpy as np
import pytest

import sextant
from _subproc import run_python

window = pytest.mark.window


def run_script(code):
    """Run code in a fresh interpreter; return (returncode, stdout, stderr, seconds)."""
    start = time.monotonic()
    p = run_python(["-c", textwrap.dedent(code)])
    return p.returncode, p.stdout, p.stderr, time.monotonic() - start


def close_later(fig, delay=0.3):
    t = threading.Timer(delay, fig.close)
    t.start()
    return t


# --- ownership ---------------------------------------------------------------

def test_axes_wrapper_is_reused():
    fig = sextant.Figure()
    assert fig.axes() is fig.axes()


def test_axes_keeps_its_figure_alive():
    ax = sextant.Figure().axes()
    gc.collect()
    ax.line(np.arange(3.0))
    assert ax.line_count() == 1


def test_concurrent_calls_on_one_figure_are_serialised():
    fig = sextant.Figure()
    ax = fig.axes()
    y = np.arange(100.0)

    def plot():
        for _ in range(200):
            ax.line(y)

    threads = [threading.Thread(target=plot) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert ax.line_count() == 800


# --- errors ------------------------------------------------------------------

def test_file_error_is_oserror_subclass(tmp_path):
    fig = sextant.Figure()
    fig.axes().line(np.arange(3.0))
    with pytest.raises(FileNotFoundError):
        fig.savefig(str(tmp_path / "no_such_dir" / "out.png"))


# --- diagnostics -------------------------------------------------------------

@pytest.mark.parametrize("other_thread", [False, True])
def test_messages_become_runtime_warnings(other_thread):
    with pytest.warns(RuntimeWarning, match="hello from sextant"):
        sextant._sextant._emit_message(["hello from sextant"], other_thread)


@pytest.mark.parametrize("other_thread", [False, True])
def test_custom_message_handler(other_thread):
    got = []
    handler = got.append
    prev = sextant.set_message_handler(handler)
    try:
        assert prev is None
        sextant._sextant._emit_message(["to the handler"], other_thread)
    finally:
        assert sextant.set_message_handler(prev) is handler
    assert got == ["to the handler"]


def test_message_handler_can_query_the_emitting_figure():
    # Isolate the worker: if it deadlocks, the exit sweep would wait on its lock too.
    rc, _, err, _ = run_script("""
        import os, sys, threading, sextant
        ax = sextant.Figure().axes()
        ax.line([1, 2])
        stale = ax.last_object()
        assert ax.remove(stale)
        seen = []

        def handler(message):
            seen.append((threading.current_thread() is worker, ax.line_count()))

        def remove_again():
            seen.append(ax.remove(stale))

        sextant.set_message_handler(handler)
        worker = threading.Thread(target=remove_again)
        worker.start()
        worker.join(timeout=5)
        if worker.is_alive():
            print("message handler deadlocked", file=sys.stderr, flush=True)
            os._exit(1)
        assert seen == [(True, 0), False], seen
    """)
    assert rc == 0, err


ROOT = pathlib.Path(__file__).resolve().parents[1]
WAIT_WARNING = (  # src/ext/messages.cpp kWaitWarning: sextant's warn_no_pump()
    "still waiting for a window. On this platform windows are made and pumped on the main thread -- one shown "
    "from another thread appears once the main thread calls Figure::run(), Figure::poll_events() or "
    "Figure::wait_closed()."
)


def test_wait_warning_is_not_deferred(messages):
    # Raised under the graph lock, an ordinary message waits for the unlock; the
    # broker's wait warning goes out at once, so it explains the wait it reports.
    # A message that merely starts like it (a path prefix) is still deferred.
    fig = sextant.Figure()
    lookalike = WAIT_WARNING[:26] + ".svg: drawn inexactly"
    sextant._sextant._emit_message(["deferred", lookalike, WAIT_WARNING], figure=fig)
    assert messages == [WAIT_WARNING, "deferred", lookalike]


def test_reentering_a_held_graph_lock_raises():
    # The wait warning is the one message delivered under the graph lock. A
    # handler that uses that figure is told so, instead of waiting on itself;
    # another figure is free, and the call that raised the message carries on.
    rc, _, err, _ = run_script(f"""
        import faulthandler, sys, sextant
        faulthandler.dump_traceback_later(20, exit=True)
        fig = sextant.Figure()
        ax = fig.axes()
        ax.line([1, 2])
        other = sextant.Figure().axes()
        seen, raised = [], []

        def handler(message):
            seen.append(other.line_count())
            for use in (ax.line_count, fig.close):
                try:
                    use()
                except RuntimeError as e:
                    seen.append(str(e))
            ax.line_count()

        sys.unraisablehook = lambda u: raised.append(u.exc_type)
        sextant.set_message_handler(handler)
        sextant._sextant._emit_message([{WAIT_WARNING!r}], figure=fig)
        assert seen[0] == 0 and len(seen) == 3, seen
        assert all("already in a call on this thread" in s for s in seen[1:]), seen
        assert raised == [RuntimeError], raised
        assert ax.line_count() == 1
    """)
    assert rc == 0, err


@window
@pytest.mark.skipif(sys.platform != "darwin", reason="windows are made on the main thread on macOS only")
def test_wait_warning_handler_that_queries_the_figure():
    rc, _, err, _ = run_script("""
        import faulthandler, sys, threading, time, sextant
        faulthandler.dump_traceback_later(20, exit=True)
        fig = sextant.Figure(width=300, height=200)
        ax = fig.axes()
        seen, raised = [], []

        def handler(message):
            seen.append(threading.current_thread() is worker)
            ax.line_count()

        sys.unraisablehook = lambda u: raised.append(u.exc_type)
        sextant.set_message_handler(handler)
        worker = threading.Thread(target=lambda: fig.show(block=False))
        worker.start()
        time.sleep(3)
        while worker.is_alive():
            sextant.poll_events()
            time.sleep(0.01)
        assert fig.is_open()
        fig.close()
        assert seen == [True], seen
        assert raised == [RuntimeError], raised
    """)
    assert rc == 0, err


def test_wait_warning_matches_the_core():
    src = ROOT / (os.environ.get("SEXTANT_SOURCE_DIR") or "extern/sextant") / "src" / "window_broker.cpp"
    if not src.exists():
        pytest.skip("no sextant source tree")
    m = re.search(r'warn_no_pump\(\) \{.*?emit_message\((.*?)\);', src.read_text(encoding="utf-8"), re.S)
    assert m and "".join(re.findall(r'"((?:[^"\\]|\\.)*)"', m.group(1))) == WAIT_WARNING


def test_set_message_handler_returns_previous():
    def h(msg):
        pass

    assert sextant.set_message_handler(h) is None
    assert sextant.set_message_handler(None) is h


def test_raising_handler_goes_to_unraisablehook(monkeypatch):
    seen = []
    monkeypatch.setattr(sys, "unraisablehook", seen.append)

    def bad(msg):
        raise ValueError("boom")

    sextant.set_message_handler(bad)
    try:
        sextant._sextant._emit_message(["x"], True)
    finally:
        sextant.set_message_handler(None)
    assert len(seen) == 1 and isinstance(seen[0].exc_value, ValueError)


def test_handler_must_be_callable():
    with pytest.raises(TypeError):
        sextant.set_message_handler(42)


# --- windows -----------------------------------------------------------------

@window
def test_wait_closed_times_out_then_sees_close():
    fig = sextant.Figure(width=200, height=150)
    fig.show(block=False)
    assert fig.is_open()
    assert fig.wait_closed(0.2) is False
    t = close_later(fig)
    assert fig.wait_closed() is True
    t.join()
    assert not fig.is_open()


def test_wait_closed_on_a_figure_never_shown():
    assert sextant.Figure().wait_closed() is True


@window
def test_ctrl_c_interrupts_wait_closed():
    fig = sextant.Figure(width=200, height=150)
    fig.show(block=False)
    threading.Timer(0.3, _thread.interrupt_main).start()
    try:
        with pytest.raises(KeyboardInterrupt):
            fig.wait_closed()
    finally:
        fig.close()


@window
def test_graph_calls_proceed_while_another_thread_waits():
    fig = sextant.Figure(width=200, height=150)
    fig.show(block=False)
    done = threading.Event()

    def plot_then_close():
        fig.axes().line(np.arange(5.0))
        done.set()
        fig.close()

    t = threading.Thread(target=plot_then_close)
    t.start()
    assert fig.wait_closed(10) is True
    t.join()
    assert done.is_set()


@window
def test_context_manager_closes():
    with sextant.Figure(width=200, height=150) as fig:
        fig.show(block=False)
        assert fig.is_open()
    assert not fig.is_open()


@window
def test_run_returns_when_every_figure_closed():
    figs = [sextant.Figure(width=200, height=150) for _ in range(2)]
    for f in figs:
        f.show(block=False)
    timers = [close_later(f, 0.2 + 0.2 * i) for i, f in enumerate(figs)]
    sextant.run()
    for t in timers:
        t.join()
    assert not any(f.is_open() for f in figs)


@window
def test_show_does_not_block_in_an_interactive_session(monkeypatch):
    monkeypatch.setattr(sys, "ps1", ">>> ", raising=False)
    fig = sextant.Figure(width=200, height=150)
    try:
        fig.show()
        assert fig.is_open()
    finally:
        fig.close()


@window
def test_show_blocks_in_a_script():
    rc, out, err, _ = run_script("""
        import threading, sextant
        fig = sextant.Figure(width=200, height=150)
        threading.Timer(0.5, fig.close).start()
        fig.show()
        print("closed" if not fig.is_open() else "still open")
    """)
    assert rc == 0, err
    assert out.strip() == "closed"


@window
def test_a_shown_figure_outlives_its_last_reference():
    # show(block=False) in a function: the window stays until it is closed,
    # here by a timer, else by the exit sweep.
    rc, out, err, secs = run_script("""
        import gc, threading, sextant
        def plot(close_after):
            fig = sextant.Figure(width=200, height=150)
            fig.axes().line([0, 1], [0, 1])
            fig.show(block=False)
            if close_after:
                threading.Timer(close_after, fig.close).start()
        plot(0.5)
        gc.collect()
        print("open", sextant._sextant._any_open())
        sextant.run()
        print("open", sextant._sextant._any_open())
        plot(None)
        gc.collect()
        print("open", sextant._sextant._any_open())
    """)
    assert rc == 0, err
    assert out.split() == ["open", "True", "open", "False", "open", "True"]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="a display is optional on Linux only")
def test_show_without_a_display_raises():
    env = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY")}
    code = textwrap.dedent("""
        import numpy as np, sextant, tempfile, os
        fig = sextant.Figure(width=200, height=150)
        fig.axes().line(np.arange(4.0))
        try:
            fig.show(block=False)
            print("no error")
        except RuntimeError as e:
            print("RuntimeError", "DISPLAY" in str(e))
        print("open", fig.is_open())
        fig.savefig(os.path.join(tempfile.mkdtemp(), "x.png"))
        print("saved")
    """)
    p = run_python(["-c", code], env=env)
    assert p.returncode == 0, p.stderr
    assert p.stdout.split("\n")[:3] == ["RuntimeError True", "open False", "saved"]


@window
def test_exit_with_open_windows_is_clean():
    rc, out, err, secs = run_script("""
        import sextant, numpy as np
        figs = [sextant.Figure(width=200, height=150) for _ in range(3)]
        for f in figs:
            f.axes().line(np.arange(4.0))
            f.show(block=False)
        keep = figs[0].axes()   # an Axes still holding a figure at exit
        print("exiting")
    """)
    assert rc == 0, err
    assert out.strip() == "exiting"
    assert err == ""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires fork()")
def test_fork_after_headless_export_refuses_child_savefig():
    rc, out, err, _ = run_script("""
        import io, os, signal, warnings
        import sextant

        fig = sextant.Figure(width=160, height=120)
        fig.axes().line([1, 2])
        fig.savefig(io.BytesIO())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)  # multithreaded fork on Python >= 3.12
            pid = os.fork()
        if pid == 0:
            signal.alarm(10)  # do not leave a hung grandchild holding the output pipes
            try:
                fig.savefig(io.BytesIO())
            except RuntimeError as exc:
                print(exc, flush=True)
                os._exit(0)
            except BaseException:
                os._exit(1)
            os._exit(2)
        _, status = os.waitpid(pid, 0)
        assert os.waitstatus_to_exitcode(status) == 0, status
        fig.savefig(io.BytesIO())  # the parent's worker still serves exports
    """)
    assert rc == 0, err
    assert "spawn" in out and "forkserver" in out


def test_exit_after_headless_export_with_live_figure_and_handler():
    # A lambda holds its module's globals, and so the Figure in them: the handler
    # must be released by the exit sweep or nanobind reports "leaked N instances".
    rc, out, err, secs = run_script("""
        import sextant
        sextant.set_message_handler(lambda *a: None)
        fig = sextant.Figure(width=200, height=150)
        fig.axes().line([1.0, 2.0, 3.0])
        assert fig.render_png()  # leave the headless export thread running at shutdown
    """)
    assert rc == 0, err
    assert err == ""
