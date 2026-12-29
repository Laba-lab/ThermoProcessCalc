import importlib.util
import math
import os
import sys
import types
from unittest.mock import MagicMock

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

PROGRAM_FILE = "ThermoProcessCalc_v2.5.py"

# Headless machines may have no Tkinter: the tests never open a window.
try:
    import tkinter  # noqa: F401
except ImportError:
    _tk = types.ModuleType("tkinter")

    class _Window:
        def __init__(self, *args, **kwargs):
            pass

    _tk.Tk = _Window
    _tk.Toplevel = _Window

    for _name in ("ttk", "messagebox", "filedialog"):
        setattr(_tk, _name, MagicMock())
        sys.modules["tkinter." + _name] = getattr(_tk, _name)

    for _name in ("BOTH", "LEFT", "RIGHT", "TOP", "BOTTOM", "X", "Y", "E",
                  "W", "EW", "N", "NW", "END", "VERTICAL", "NONE", "WORD"):
        setattr(_tk, _name, _name)

    sys.modules["tkinter"] = _tk

    _backend = types.ModuleType("matplotlib.backends.backend_tkagg")
    _backend.FigureCanvasTkAgg = MagicMock()
    _backend.NavigationToolbar2Tk = MagicMock()
    sys.modules["matplotlib.backends.backend_tkagg"] = _backend


class StubGas:
    """Ideal gas with constant cp and cv (air-like). Mimics PYroMat."""

    _R, _cp, _cv, _mw = 0.287, 1.005, 0.718, 28.97

    def R(self):
        return np.array([self._R])

    def mw(self):
        return np.array([self._mw])

    def cp(self, T=None, p=None):
        return np.array([self._cp])

    def cv(self, T=None, p=None):
        return np.array([self._cv])

    def rho(self, T, p):
        return np.array([p / (self._R * T)])

    def h(self, T=None, p=None):
        return np.array([self._cp * T])

    def e(self, T=None, p=None):
        return np.array([self._cv * T])

    def s(self, T=None, p=None):
        return np.array([self._cp * math.log(T) - self._R * math.log(p)])


# Without PYroMat the program is still importable (stand-in module).
try:
    import pyromat  # noqa: F401
    REAL_PYROMAT = True
except ImportError:
    _pm = types.ModuleType("pyromat")
    _pm.config = {}
    _pm.get = lambda gas_id: StubGas()
    sys.modules["pyromat"] = _pm
    REAL_PYROMAT = False

_program = None


def load_program():
    """Import the program file (its name contains a version number)."""

    global _program

    if _program is None:
        spec = importlib.util.spec_from_file_location(
            "program", os.path.join(ROOT, PROGRAM_FILE)
        )
        _program = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_program)

    return _program


@pytest.fixture
def gas():
    return StubGas()


@pytest.fixture
def base():
    """Initial state: 10 bar = 1000 kPa, 1 L = 0.001 m3, 300 K."""
    return dict(p1=1000.0, V1=1.0e-3, T1=300.0, p2=None, V2=None, T2=None,
                reversibility="Reversible", n_input=None, gas_id="stub")
