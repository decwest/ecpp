"""Checks of the supplementary simulations and their Test 3 kernel options."""

import csv
import json
import math
import shutil
from dataclasses import replace

import numpy as np
import pytest

from ecpp.controllers.gates import gate_abs
from ecpp.paper import ieee_access as ia
from ecpp.paper import coverage
from ecpp.paper import supplement as supp
from ecpp.paper import test3_phase_plane as t3
from ecpp.paper.tracking import ActuatorModel, simulate_fixed_speed

HAS_CXX = shutil.which("g++") is not None or shutil.which("c++") is not None
FIELDS = ("pose", "e_y", "e_psi", "curvature", "omega_raw", "omega_cmd", "sigma")
WN = ia.SPEED_OMEGA_N_MAX
STRAIGHT = np.array([[0.0, 0.0], [8.0, 0.0]])


def _run(method="ECPP", e_y0=1.0, e_psi0=-math.pi / 2, t_max=8.0, **options):
    return simulate_fixed_speed(path=STRAIGHT, method=method, lookahead_m=1.0,
                                omega_n=ia.SPEED_OMEGA_N_MAX, zeta=1.0, e_y0=e_y0,
                                e_psi0=e_psi0, t_max=t_max, **options)


@pytest.mark.parametrize("method", ["PP", "DPP", "ECPP w/o gate", "ECPP"])
def test_explicit_default_options_reproduce_the_paper_run(method):
    plain = _run(method)
    explicit = _run(method, gate_error_on=0.10, gate_error_off=0.50, gate_residual=0.01)
    for field in ("pose", "e_y", "e_psi", "curvature", "omega_raw", "omega_cmd", "sigma"):
        assert np.array_equal(getattr(plain, field), getattr(explicit, field)), field


def test_gate_thresholds_reach_the_controller():
    trace = _run(e_y0=0.6, e_psi0=0.0, t_max=0.1, gate_error_on=0.05, gate_error_off=1.2,
                 gate_residual=0.001)
    assert trace.sigma[0] == pytest.approx(gate_abs(0.36, 0.05, 1.2, 0.001), abs=1e-12)
    assert trace.sigma[0] != pytest.approx(gate_abs(0.36, 0.10, 0.50, 0.01), abs=1e-3)


def test_heading_gate_mode_multiplies_the_heading_gate():
    trace = _run(e_y0=0.3, e_psi0=math.radians(60.0), t_max=0.1, gate_mode="sigmoid")
    eps_psi = abs(math.radians(60.0) - math.sin(math.radians(60.0))) / math.sin(math.radians(60.0))
    expected = gate_abs(0.09, 0.1, 0.5, 0.01) * gate_abs(eps_psi, 0.1, 0.5, 0.01)
    assert trace.sigma[0] == pytest.approx(expected, abs=1e-12)
    with pytest.raises(ValueError):
        _run("ECPP w/o gate", gate_mode="sigmoid")
    with pytest.raises(ValueError):
        _run(gate_mode="always_on")


def test_lyapunov_closed_form_matches_quadrature():
    c = t3.SweepConfig("x", 3, 1.0, ia.SPEED_OMEGA_N_MAX, 1.0, eps_on=0.05, eps_off=0.8, rho=0.05)
    dky = (c.wn / 0.5) ** 2 - 2.0
    for y in (0.2, 0.7, 2.5):
        s = np.linspace(0.0, y, 100001)
        integrand = np.asarray(t3.gate(s, 1.0, 0.05, 0.8, 0.05)) * s
        numeric = float(np.sum((integrand[1:] + integrand[:-1]) * np.diff(s)) / 2)
        closed = float(t3.lyapunov(y, 0.0, c)) - math.log1p(y * y)
        assert closed == pytest.approx(dky * numeric, rel=1e-8)
    pp = t3.SweepConfig("p", 0, 1.0, 1.0, 1.0)
    assert float(t3.lyapunov(1.0, math.pi / 2, pp)) == pytest.approx(math.log(2.0) + 1.0)


def test_omega_boundary_values_of_theorem_1():
    # Delta K_y = 0 (PP-equivalent design): on the path the boundary of Omega is
    # |e_theta| = arccos(-ln 2) (Section V-A).
    c = t3.SweepConfig("x", 3, 1.0, math.sqrt(0.5), 1 / math.sqrt(2))
    th = math.acos(-math.log(2.0))
    assert float(t3.lyapunov(0.0, th, c)) == pytest.approx(t3.C_STAR, abs=1e-9)


def test_linearization_error_reference_values():
    rel, _, _ = supp.linearization_error(math.sqrt(0.1), 0.0)
    assert float(rel) == pytest.approx(0.1, rel=1e-12)
    rel, _, _ = supp.linearization_error(math.sqrt(0.5), 0.0)
    assert float(rel) == pytest.approx(0.5, rel=1e-12)
    rel, absolute, _ = supp.linearization_error(0.0, math.radians(70.0))
    assert float(rel) == pytest.approx(0.0, abs=1e-15) and float(absolute) == pytest.approx(0.0, abs=1e-15)


def test_heading_gate_angles():
    on, off = supp.heading_gate_angles()
    for deg, eps in ((on, 0.1), (off, 0.5)):
        x = math.radians(deg)
        assert abs(x - math.sin(x)) / math.sin(x) == pytest.approx(eps, abs=1e-5)


@pytest.mark.skipif(not HAS_CXX, reason="needs a C++ compiler")
def test_kernel_options_match_the_python_trace(tmp_path):
    exe = tmp_path / "kernel"
    t3.compile_kernel(exe)
    configs = [t3.SweepConfig("heading", 3, 1.0, ia.SPEED_OMEGA_N_MAX, 1.0, gate_mode="sigmoid", horizon=15.0),
               t3.SweepConfig("regulated", 1, 1.0, ia.SPEED_OMEGA_N_MAX, 1.0, speed_reg=True, horizon=15.0),
               t3.SweepConfig("thresholds", 3, 1.0, ia.SPEED_OMEGA_N_MAX, 1.0, eps_on=0.05, eps_off=1.2,
                              rho=0.001, horizon=15.0),
               t3.SweepConfig("entry", 3, 1.0, ia.SPEED_OMEGA_N_MAX, 1.0, track=True, horizon=15.0)]
    points = np.array([[0.3, 0.0], [3.0, -90.0], [-2.0, 150.0], [1.0, 45.0]])
    pts = tmp_path / "points.tsv"
    np.savetxt(pts, points, fmt="%.17g", delimiter="\t")
    grid = tmp_path / "grid.tsv"
    grid.write_text("\n".join(c.tsv() for c in configs) + "\n")
    out = tmp_path / "out"
    out.mkdir()
    t3.run_kernel(exe, grid, out, threads=2, points_tsv=pts)
    for c in configs:
        rec = np.fromfile(out / f"{c.name}.bin", dtype="<f4").reshape(-1, len(t3.FIELDS))
        for (y0, th0), r in zip(points, rec):
            a = t3.trace(c, y0, th0)
            assert r[5] == pytest.approx(a[-1, 2], abs=2e-4)
            assert r[11] == pytest.approx(np.abs(a[:, 4]).max(), rel=1e-4, abs=1e-4)
    lyap = np.fromfile(out / "entry_lyap.bin", dtype="<f4").reshape(-1, len(t3.LYAP_FIELDS))
    for (y0, th0), row in zip(points, lyap):
        a = t3.trace(configs[3], y0, th0)
        v = t3.lyapunov(a[:, 2], a[:, 3], configs[3])
        assert row[0] == pytest.approx(float(v[0]), rel=1e-6)
        entry = np.flatnonzero(v < t3.C_STAR)
        assert row[1] == pytest.approx(entry[0] * configs[3].dt if len(entry) else -1.0, abs=1e-6)
    assert not (out / "heading_lyap.bin").exists()


@pytest.mark.skipif(not HAS_CXX, reason="needs a C++ compiler")
def test_default_sweep_config_gives_the_paper_kernel_output(tmp_path):
    exe = tmp_path / "kernel"
    t3.compile_kernel(exe)
    paper = t3.reduced(t3.configurations()[:4], ny=9, nth=16, horizon=20.0)
    ext = [t3.SweepConfig(**{k: getattr(c, k) for k in c.__dataclass_fields__}) for c in paper]
    ext = [replace(c, name=c.name + "_ext") for c in ext]
    grid = tmp_path / "grid.tsv"
    grid.write_text("\n".join(c.tsv() for c in paper + ext) + "\n")
    out = tmp_path / "out"
    out.mkdir()
    t3.run_kernel(exe, grid, out, threads=2)
    for c in paper:
        a = (out / f"{c.name}.bin").read_bytes()
        b = (out / f"{c.name}_ext.bin").read_bytes()
        assert a == b


def test_zero_actuator_model_reproduces_the_zoh_run():
    plain = _run("ECPP", e_y0=0.3, e_psi0=0.0)
    lagged = _run("ECPP", e_y0=0.3, e_psi0=0.0, actuator=ActuatorModel())
    assert len(plain.time) == len(lagged.time)
    assert np.max(np.abs(plain.pose - lagged.pose)) < 1e-9
    assert np.max(np.abs(plain.omega_raw - lagged.omega_raw)) < 1e-8


def test_dead_time_delays_the_angular_velocity_by_whole_steps():
    dt = 1.0 / 30.0
    tr = _run("PP", e_y0=0.3, e_psi0=0.0, t_max=3.0, actuator=ActuatorModel(dead_time=2 * dt))
    # omega_actual is the value at the sample instant, i.e. the left limit when
    # the delayed command switches exactly there: over [t_k, t_k+1) the robot turns
    # with omega_cmd[k-2], which omega_actual shows at t_k+1.
    assert np.allclose(tr.omega_actual[:3], 0.0)
    assert np.allclose(tr.omega_actual[3:], tr.omega_cmd[:-3], atol=1e-12)
    heading_rate = np.diff(np.unwrap(tr.pose[:, 2])) / dt
    assert np.allclose(heading_rate[2:], tr.omega_cmd[:-3], atol=1e-9)


def test_first_order_lag_follows_its_exact_solution():
    dt, T, K = 1.0 / 30.0, 0.2, 0.8
    tr = _run("PP", e_y0=0.3, e_psi0=0.0, t_max=3.0,
              actuator=ActuatorModel(dead_time=dt, time_constant=T, gain=K))
    a = math.exp(-dt / T)
    # with a dead time of one step the input over [t_k, t_k+1] is omega_cmd[k-1]
    expected = K * tr.omega_cmd[:-2] + (tr.omega_actual[1:-1] - K * tr.omega_cmd[:-2]) * a
    assert np.allclose(tr.omega_actual[2:], expected, atol=1e-12)
    with pytest.raises(ValueError):
        ActuatorModel(dead_time=-0.1)
    with pytest.raises(ValueError):
        ActuatorModel(gain=0.0)


def test_lagged_forward_speed():
    tr = _run("PP", e_y0=0.3, e_psi0=0.0, t_max=1.0,
              actuator=ActuatorModel(time_constant=0.1, gain=0.9, linear=True))
    assert tr.speed_actual[0] == pytest.approx(0.45)
    assert np.allclose(tr.speed_actual, 0.45)


def test_speed_regulation_realizes_the_curvature_within_the_limit():
    tr = _run("DPP", e_y0=3.0, speed_regulation=True)
    assert np.max(np.abs(tr.omega_cmd)) <= 1.5 + 1e-12
    expected = np.minimum(0.5, 1.5 / np.abs(tr.curvature))
    assert np.allclose(tr.speed_cmd, expected, rtol=0, atol=1e-15)
    assert np.allclose(tr.omega_cmd, tr.speed_cmd * tr.curvature, atol=1e-12)
    assert np.allclose(tr.omega_raw, 0.5 * tr.curvature)
    assert tr.speed_cmd.min() < 0.2
    # the same run without saturation is unchanged by the option
    near = _run("ECPP", e_y0=0.15, e_psi0=0.0)
    near_reg = _run("ECPP", e_y0=0.15, e_psi0=0.0, speed_regulation=True)
    for field in FIELDS:
        assert np.array_equal(getattr(near, field), getattr(near_reg, field)), field


def test_loop_margins():
    # ideal loop with zeta = 1: x^4 - 4 x^2 - 1 = 0 at the crossover
    wc, pm = supp.loop_margins(1.0, 1.0)
    assert wc == pytest.approx(math.sqrt(2 + math.sqrt(5)), rel=1e-9)
    assert pm == pytest.approx(math.degrees(math.atan(2 * wc)), rel=1e-9)
    assert supp.dead_time_for_pm(1.0, 1.0, 0.0) == pytest.approx(math.radians(pm) / wc, rel=1e-9)
    # third-order Routh limit of the lag alone: T < 2 zeta / omega_n
    assert supp.lag_for_pm(1.0, 1.0, 0.0) == pytest.approx(2.0, rel=1e-6)


def test_arc_linearization_matches_the_theory_table():
    # S4.1, design point, L_d = 1.0 m: R = 1 m -> +2.02 % / -6.06 %, R = 3 m -> +0.19 % / -0.69 %
    for R, dw, dz in ((1.0, 2.02, -6.06), (3.0, 0.19, -0.69), (10.0, -0.01, -0.09)):
        w, z = supp.arc_linearization(WN, 1.0, 1.0, R)
        assert 100 * (w / WN - 1) == pytest.approx(dw, abs=0.006)
        assert 100 * (z - 1) == pytest.approx(dz, abs=0.006)
    w, z = supp.arc_linearization(None, None, 1.0, None, method="PP")
    assert w == pytest.approx(math.sqrt(2) * 0.5) and z == pytest.approx(1 / math.sqrt(2))


def test_kernel_speed_regulation_matches_the_wrapper():
    """The kernel's speed-regulated DPP and the wrapper's agree on a straight path."""
    c = t3.SweepConfig("dpp", 1, 1.0, WN, 1.0, horizon=6.0, speed_reg=True)
    a = t3.trace(c, 2.0, -60.0)
    path = np.array([[-50.0, 0.0], [50.0, 0.0]])
    tr = simulate_fixed_speed(path=path, method="DPP", lookahead_m=1.0, omega_n=WN, zeta=1.0, e_y0=2.0,
                              e_psi0=math.radians(-60.0), t_max=6.0, speed_regulation=True)
    n = min(len(a), len(tr.e_y))
    assert np.max(np.abs(a[:n, 2] - tr.e_y[:n])) < 1e-6


def test_supp_gate_opening_and_heading_gate():
    ia.configure(ld=1.0)
    assert len(supp.gate_configs()) == 36
    start, _ = supp.run_case(ia.StraightPath(), "ECPP", WN, 1.0, 1.0, -90)
    assert start["T_s"] == pytest.approx(4.27, abs=0.005)
    assert start["peak_alpha_raw"] == pytest.approx(0.88, abs=0.005)
    steep, _ = supp.run_case(ia.StraightPath(), "ECPP", WN, 1.0, 1.0, -90,
                             gate_error_on=0.2, gate_error_off=0.3, gate_residual=0.001)
    assert steep["peak_alpha_raw"] == pytest.approx(4.88, abs=0.005)
    heading, _ = supp.run_case(ia.ArcPath(), "ECPP", WN, 1.0, 0.30, -90, gate_mode="sigmoid")
    assert heading["T_s"] == pytest.approx(6.33, abs=0.005)
    assert heading["M_os"] == pytest.approx(0.143, abs=0.0005)
    rel, absolute, pp = supp.linearization_error(math.sqrt(0.1), math.pi / 2)
    assert 100 * rel == pytest.approx(44.8, abs=0.05)
    assert (absolute, pp) == pytest.approx((0.407, -0.909), abs=0.0005)


def test_supp_stability_coverage(tmp_path):
    from ecpp.paper.__main__ import main

    main(["supp-coverage", "--out-root", str(tmp_path), "--apply"])
    tables = tmp_path / "generated" / "tables"
    checks = json.loads((tables / "supp_stability_checks.json").read_text())
    assert checks["M_sigma"] == pytest.approx(1.115, abs=0.0005)
    assert checks["min_a"] == pytest.approx(-1.793, abs=0.0005)
    assert checks["m_sigma"] == pytest.approx(0.407, abs=0.0005)
    assert checks["peak_omega"] == pytest.approx(2.35, abs=0.005)
    assert checks["omega_bound"] == pytest.approx(2.52, abs=0.005)
    assert checks["on_path_angles_deg"] == pytest.approx([46.8, 133.2], abs=0.05)
    assert checks["eta_star_deg"] == pytest.approx(160.53, abs=0.005)
    assert checks["backward_offset"] == pytest.approx(0.51, abs=0.005)
    assert checks["unstable_foci"] == [True] * 3
    rows, _, _ = coverage.coverage_rows()
    assert coverage.counts(rows) == (12, 6, 9, 3, 13, 5)
    assert sum(row["rear"] for row in rows) == 6
    assert rows[9]["c_star"] == pytest.approx(0.348, abs=0.001)
    assert rows[9]["c_exact"] == pytest.approx(1.046, abs=0.001)
    for row in rows[6:9]:
        assert row["e_U"] == pytest.approx(0.401, abs=0.0005)
        assert row["U_limit"] == pytest.approx(0.625, abs=0.0005)
        assert row["positive_rate_levels"] == 1374


def test_s4_all_settings_and_curvature_change():
    row = supp.arc_predictions()[2]
    assert row["R_over_Ld"] == 3
    assert (row["max_abs_dw"], row["max_abs_dz"]) == pytest.approx((1.99, 3.68), abs=0.005)
    step = supp.curvature_step((0.5, "ECPP", 10))
    assert step["e_y_in"] * 1000 == pytest.approx(2.8, abs=0.05)
    assert step["e_y_out"] * 1000 == pytest.approx(-2.8, abs=0.05)
    assert step["T_s_02_out"] == pytest.approx(5.67, abs=0.005)


def test_s7_period_lag_and_margins():
    row = supp.delay_run(("lag grid", ("ECPP", WN, 1.0), 1.0, -90, ia.DT, 0.2, 0.175))
    assert row["T_s"] == pytest.approx(5.13, abs=0.005)
    assert row["M_os_pct"] < 0.1
    assert supp.dead_time_for_pm(WN, 1, 0, dt=ia.DT) == pytest.approx(0.61, abs=0.005)
    assert supp.lag_for_pm(WN, 1, 0, dt=ia.DT) == pytest.approx(1.86, abs=0.005)
    for which, hi, tol, expected in (("dead", 0.6, 0.0025, 0.49), ("lag", 1.0, 0.005, 0.73)):
        task = ("ECPP", WN, 1.0, 0.15, 0.0, which, "overshoot", hi, tol, supp.DELAY_HORIZON)
        assert supp._delay_threshold(task) == pytest.approx(expected, abs=0.005)


def test_supp_inside_arc_starts_and_projection_exclusions(tmp_path):
    supp.inside_arc(tmp_path, tmp_path, 1)
    with (tmp_path / "supp_inside_arc.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 16
    # Whole-path search with the arc's lead-in: e_y is the circle offset in every run.
    assert [r["method"] for r in rows if r["valid"] == "False"] == []
    assert [float(r["T_s"]) for r in rows if r["method"] == "ECPP"] == pytest.approx(
        [5.57, 6.07, 7.37, 6.27], abs=0.005
    )
