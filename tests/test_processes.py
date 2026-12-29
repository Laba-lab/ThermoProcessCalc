import math

import pytest

from conftest import load_program

P = load_program()
MACHINE_TYPES = P.MACHINE_TYPES
parse_optional_float = P.parse_optional_float
solve_process = P.solve_process


def run(gas, base, process, **changes):
    args = dict(base)
    args.update(changes)
    return solve_process(process_name=process, gas=gas, **args)


def test_isothermal_work_and_heat(gas, base):
    r = run(gas, base, "Isothermal", V2=2.0e-3)
    assert r["p2"] == pytest.approx(500.0)
    assert r["T2"] == pytest.approx(300.0)
    assert r["W"] == pytest.approx(1000.0 * 1.0e-3 * math.log(2.0))
    assert r["delta_u"] == pytest.approx(0.0)
    assert r["Q"] == pytest.approx(r["W"])


def test_isobaric(gas, base):
    r = run(gas, base, "Isobaric", T2=600.0)
    assert r["V2"] == pytest.approx(2.0e-3)
    assert r["W"] == pytest.approx(1000.0 * 1.0e-3)
    assert r["Q"] == pytest.approx(r["delta_u"] + r["W"])
    assert r["Q"] == pytest.approx(r["delta_h"])


def test_isochoric(gas, base):
    r = run(gas, base, "Isochoric", p2=2000.0)
    assert r["T2"] == pytest.approx(600.0)
    assert r["W"] == 0.0
    m = 1000.0 * 1.0e-3 / (0.287 * 300.0)
    assert r["Q"] == pytest.approx(m * 0.718 * 300.0)


def test_reversible_adiabatic(gas, base):
    r = run(gas, base, "Adiabatic", V2=0.5e-3)
    gamma = 1.005 / 0.718
    assert r["n"] == pytest.approx(gamma)
    assert r["p2"] == pytest.approx(1000.0 * 2.0 ** gamma)
    assert r["Q"] == 0.0
    assert r["W"] == pytest.approx(-r["delta_u"])
    assert r["delta_s"] == 0.0


def test_polytropic_given_pressure(gas, base):
    r = run(gas, base, "Polytropic", p2=4000.0, n_input=1.25)
    assert r["p2"] * r["V2"] ** 1.25 == pytest.approx(
        r["p1"] * r["V1"] ** 1.25)
    assert r["Q"] == pytest.approx(r["delta_u"] + r["W"])


def test_non_reversible_adiabatic_needs_n(gas, base):
    with pytest.raises(ValueError, match="enter a polytropic exponent"):
        run(gas, base, "Adiabatic", reversibility="Non-reversible", V2=0.5e-3)


def test_non_reversible_adiabatic_n_equal_gamma_rejected(gas, base):
    with pytest.raises(ValueError, match="different from gamma"):
        run(gas, base, "Adiabatic", reversibility="Non-reversible",
            V2=0.5e-3, n_input=1.005 / 0.718)


def test_non_reversible_adiabatic_generates_entropy(gas, base):
    r = run(gas, base, "Adiabatic", reversibility="Non-reversible",
            V2=0.5e-3, n_input=1.5)
    assert r["Q"] == 0.0
    assert r["delta_s"] > 0.0


@pytest.mark.parametrize("finals", [
    {}, {"p2": 500.0, "V2": 2.0e-3}, {"p2": 500.0, "T2": 300.0, "V2": 2.0e-3}])
def test_requires_exactly_one_final_value(gas, base, finals):
    with pytest.raises(ValueError):
        run(gas, base, "Polytropic", n_input=1.2, **finals)


def test_incomplete_initial_state(gas, base):
    with pytest.raises(ValueError, match="initial state"):
        run(gas, base, "Isothermal", T1=None, V2=2.0e-3)


def test_negative_value_rejected(gas, base):
    with pytest.raises(ValueError, match="greater than zero"):
        run(gas, base, "Isothermal", V2=-1.0e-3)


def test_isochoric_volume_mismatch(gas, base):
    with pytest.raises(ValueError, match="V1 and V2 must be equal"):
        run(gas, base, "Isochoric", V2=2.0e-3, p2=2000.0)


def test_parse_optional_float():
    assert parse_optional_float("  ") is None
    assert parse_optional_float("2.5") == 2.5
    with pytest.raises(ValueError):
        parse_optional_float("abc")


# ---- mass, specific volume, compression ratio and power ----

RT = 0.287 * 300.0     # R T1 of the stub gas at 300 K, kJ/kg


def free(gas, process, reversibility="Reversible", **kw):
    """Call solve_process with explicit keyword arguments only."""
    args = dict(p1=None, T1=None, V1=None, p2=None, T2=None, V2=None,
                reversibility=reversibility, n_input=None, gas_id="stub")
    args.update(kw)
    return solve_process(process_name=process, gas=gas, **args)


def test_mass_replaces_volume(gas, base):
    m = 1000.0 * 1.0e-3 / RT
    a = run(gas, base, "Isothermal", V2=2.0e-3)
    b = free(gas, "Isothermal", p1=1000.0, T1=300.0, m=m, V2=2.0e-3)
    assert b["V1"] == pytest.approx(1.0e-3)
    assert b["W"] == pytest.approx(a["W"])


def test_mass_gives_missing_pressure_and_temperature(gas):
    m = 1000.0 * 1.0e-3 / RT
    r = free(gas, "Isothermal", T1=300.0, V1=1.0e-3, m=m, p2=500.0)
    assert r["p1"] == pytest.approx(1000.0)
    r = free(gas, "Isobaric", p1=1000.0, V1=1.0e-3, m=m, V2=2.0e-3)
    assert r["T1"] == pytest.approx(300.0) and r["T2"] == pytest.approx(600.0)


def test_specific_volume_input(gas):
    v1 = RT / 1000.0
    r = free(gas, "Isothermal", p1=1000.0, v1=v1, m=2.0, p2=500.0)
    assert r["T1"] == pytest.approx(300.0)
    assert r["V1"] == pytest.approx(2.0 * v1)
    assert r["m"] == 2.0 and not r["m_assumed"]
    r = free(gas, "Isobaric", T1=300.0, v1=v1, V1=v1 * 0.5, T2=600.0)
    assert r["p1"] == pytest.approx(1000.0) and r["m"] == pytest.approx(0.5)


def test_only_intensive_values_assume_one_kg(gas):
    r = free(gas, "Isothermal", p1=1000.0, T1=300.0, p2=500.0)
    assert r["m"] == 1.0 and r["m_assumed"]
    assert r["W"] == pytest.approx(1000.0 * (RT / 1000.0) * math.log(2.0))
    assert r["w"] == pytest.approx(r["W"])


def test_absolute_final_volume_needs_a_size(gas):
    with pytest.raises(ValueError, match="absolute volume"):
        free(gas, "Isothermal", p1=1000.0, T1=300.0, V2=2.0e-3)


def test_compression_ratio(gas, base):
    r = run(gas, base, "Isothermal", compression_ratio=4.0)
    assert r["V2"] == pytest.approx(0.25e-3)
    assert r["p2"] == pytest.approx(4000.0)
    assert r["compression_ratio"] == pytest.approx(4.0)
    r = run(gas, base, "Adiabatic", compression_ratio=8.0)
    gamma = 1.005 / 0.718
    assert r["T2"] == pytest.approx(300.0 * 8.0 ** (gamma - 1.0))
    assert r["pressure_ratio"] == pytest.approx(8.0 ** gamma)


def test_final_specific_volume(gas, base):
    m = 1000.0 * 1.0e-3 / RT
    r = run(gas, base, "Isothermal", v2=2.0e-3 / m)
    assert r["V2"] == pytest.approx(2.0e-3)


def test_only_one_volume_type_final_input(gas, base):
    with pytest.raises(ValueError, match="only one of V2, v2"):
        run(gas, base, "Isothermal", V2=2.0e-3, compression_ratio=2.0)


def test_isochoric_ratio_and_specific_volume(gas, base):
    r = run(gas, base, "Isochoric", p2=2000.0, compression_ratio=1.0)
    assert r["compression_ratio"] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="compression ratio is 1"):
        run(gas, base, "Isochoric", p2=2000.0, compression_ratio=2.0)
    with pytest.raises(ValueError, match="v1 and v2 must be equal"):
        free(gas, "Isochoric", p1=1000.0, T1=300.0, v1=RT / 1000.0, v2=1.0,
             p2=2000.0)


def test_inconsistent_initial_state(gas, base):
    with pytest.raises(ValueError, match="do not satisfy"):
        run(gas, base, "Isothermal", m=5.0, V2=2.0e-3)
    with pytest.raises(ValueError, match="p v = R T"):
        free(gas, "Isothermal", p1=1000.0, T1=300.0, v1=1.0, p2=500.0)


def test_specific_and_shaft_work(gas, base):
    r = run(gas, base, "Isothermal", V2=2.0e-3)
    assert r["w"] == pytest.approx(r["W"] / r["m"])
    assert r["w_shaft"] == pytest.approx(r["w"])          # isothermal: w_s = w
    n = 1.25
    r = run(gas, base, "Polytropic", p2=4000.0, n_input=n)
    assert r["w_shaft"] == pytest.approx(n * r["w"])      # w_s = n w
    r = run(gas, base, "Isobaric", T2=600.0)
    assert r["w_shaft"] == 0.0
    r = run(gas, base, "Isochoric", p2=2000.0)
    assert r["w_shaft"] == pytest.approx(r["v1"] * (1000.0 - 2000.0))


def test_reversible_adiabatic_shaft_work_equals_enthalpy_drop(gas, base):
    r = run(gas, base, "Adiabatic", V2=2.0e-3)
    assert r["w_shaft"] * r["m"] == pytest.approx(-r["delta_h"], rel=1e-9)


def test_power_with_mass_flow(gas, base):
    r = run(gas, base, "Adiabatic", V2=2.0e-3, mass_flow=0.5)
    assert r["power"]["work_rate"] == pytest.approx(0.5 * r["w_shaft"])
    assert r["power"]["heat_rate"] == 0.0
    assert r["power"]["work_rate"] > 0            # expansion delivers power
    piston = run(gas, base, "Adiabatic", V2=2.0e-3, mass_flow=0.5,
                 machine=MACHINE_TYPES[1])
    assert piston["power"]["work_rate"] == pytest.approx(0.5 * r["w"])
    comp = run(gas, base, "Adiabatic", V2=0.5e-3, mass_flow=0.5)
    assert comp["power"]["work_rate"] < 0         # compression needs power


def test_power_with_process_time(gas, base):
    r = run(gas, base, "Isothermal", V2=2.0e-3, process_time=2.0)
    assert r["power"]["work_rate"] == pytest.approx(r["W"] / 2.0)
    assert r["power"]["heat_rate"] == pytest.approx(r["Q"] / 2.0)


def test_steady_flow_heat_rate_isothermal(gas, base):
    r = run(gas, base, "Isothermal", V2=2.0e-3, mass_flow=1.0)
    assert r["power"]["heat_rate"] == pytest.approx(r["power"]["work_rate"])


def test_power_input_rules(gas, base):
    with pytest.raises(ValueError, match="not both"):
        run(gas, base, "Isothermal", V2=2.0e-3, mass_flow=1.0, process_time=1.0)
    with pytest.raises(ValueError, match="Unknown machine"):
        run(gas, base, "Isothermal", V2=2.0e-3, mass_flow=1.0, machine="x")
    with pytest.raises(ValueError, match="greater than zero"):
        run(gas, base, "Isothermal", V2=2.0e-3, mass_flow=-1.0)
    assert run(gas, base, "Isothermal", V2=2.0e-3)["power"] is None


def test_report_and_csv_include_new_values(gas, base):
    r = run(gas, base, "Isothermal", V2=2.0e-3, mass_flow=0.5)
    text = "\n".join(P.extra_report_lines(r))
    assert "Compression ratio V1/V2" in text and "Work rate" in text
    rows = P.build_csv_rows(r)
    assert all(len(row) == 4 for row in rows)
    assert any(row[1] == "Work rate (output)" for row in rows)
