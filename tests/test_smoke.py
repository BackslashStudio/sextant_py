import numpy as np
import pytest

import sextant
from _subproc import run_python

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


@pytest.mark.parametrize("statement", ["import sextant.pyplot as plt", "from sextant import pyplot as plt"])
def test_pyplot_warns_only_on_first_import(statement):
    code = f"""
import sys
import warnings
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter('always', DeprecationWarning)
    import sextant
    assert 'sextant.pyplot' not in sys.modules
    assert not caught, caught
    line = sys._getframe().f_lineno + 1
    {statement}
    warning, = caught
    assert warning.category is DeprecationWarning
    assert (warning.filename, warning.lineno) == ('<string>', line), warning
    message = str(warning.message)
    assert 'sextant.pyplot' in message and '2.0.0' in message, message
    assert 'https://github.com/BackslashStudio/sextant_py/blob/v1.5.0/doc/pyplot_migration.md' in message, message
    import sextant.pyplot
    from sextant import pyplot
    plt.plot([1, 2])
    plt.plot([3, 4])
    plt.close()
    assert caught == [warning], caught
"""
    child = run_python(["-c", code])
    assert child.returncode == 0, child.stderr


def make_figure():
    fig = sextant.Figure(width=320, height=240)
    x = np.linspace(0.0, 2.0 * np.pi, 50)
    fig.axes().line(x, np.sin(x)).line(np.cos(x))
    return fig


def test_render_png_without_a_window():
    fig = make_figure()
    assert fig.axes().line_count() == 2
    png = fig.render_png()
    assert png.startswith(PNG_SIGNATURE)
    assert not fig.is_open()


def test_savefig_writes_render_png_bytes(tmp_path):
    fig = make_figure()
    path = tmp_path / "smoke.png"
    fig.savefig(str(path))
    assert path.read_bytes() == fig.render_png()


def test_chained_calls_return_the_same_axes():
    fig = sextant.Figure()
    ax = fig.axes()
    assert ax.line(np.arange(3.0)) is ax


def test_non_float64_input_is_converted():
    fig = sextant.Figure()
    ax = fig.axes()
    ax.line(np.arange(5), np.arange(10, dtype=np.float32)[::2])
    assert ax.line_count() == 1


def test_length_mismatch_raises_value_error():
    ax = sextant.Figure().axes()
    with pytest.raises(ValueError):
        ax.line(np.arange(3.0), np.arange(4.0))
