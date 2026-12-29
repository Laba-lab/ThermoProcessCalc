"""Checks with the REAL PYroMat library. Skipped when it is not installed."""

import pytest

from conftest import REAL_PYROMAT, load_program

pytestmark = pytest.mark.skipif(
    not REAL_PYROMAT, reason="real PYroMat is not installed"
)


def test_air_properties():
    P = load_program()
    air = P.get_gas_object("ig.air")
    properties = P.get_state_properties(air, 300.0, 101.325)
    assert properties["R"] == pytest.approx(0.287, abs=0.001)
    assert properties["mw"] == pytest.approx(28.96, abs=0.1)
    assert properties["gamma"] == pytest.approx(1.40, abs=0.02)


def test_reversible_adiabatic_compression_of_air():
    P = load_program()
    air = P.get_gas_object("ig.air")
    r = P.solve_process(
        process_name="Adiabatic", reversibility="Reversible",
        p1=100.0, T1=300.0, V1=None, p2=None, T2=None, V2=None,
        gas=air, gas_id="ig.air", n_input=None, compression_ratio=8.0,
    )
    assert r["T2"] == pytest.approx(300.0 * 8.0 ** 0.4, rel=0.02)
    assert r["delta_s"] == 0.0
