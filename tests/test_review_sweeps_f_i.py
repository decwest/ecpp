"""Tests of the review options of items f-i (2026-12-03): bounded ECPP
variants, speed regulation, gains at a fixed speed, the actuator model, the
pass-through options of the paper wrapper, the Test-3 kernel methods 4 and 5
with speed regulation, and the analysis helpers of ``review_sweeps``.

The options must leave the paper's default runs unchanged and must do what
they say when they are set explicitly."""

from __future__ import annotations

import math
import shutil

import numpy as np
import pytest

from ecpp.paper import ieee_access as ia
from ecpp.paper import review_sweeps as rv
from ecpp.paper import test3_phase_plane as t3
from ecpp.paper.tracking import ActuatorModel, bounded_lateral, simulate_fixed_speed

HAS_CXX = shutil.which("g++") is not None or shutil.which("c++") is not None
STRAIGHT = np.array([[0.0, 0.0], [8.0, 0.0]])
WN = ia.SPEED_OMEGA_N_MAX
FIELDS = ("pose", "e_y", "e_psi", "curvature", "omega_raw", "omega_cmd", "sigma")


def _run(method="ECPP", e_y0=1.0, e_psi0=-math.pi / 2, t_max=8.0, **options):
    return simulate_fixed_speed(path=STRAIGHT, method=method, lookahead_m=1.0, omega_n=WN, zeta=1.0,
                                e_y0=e_y0, e_psi0=e_psi0, v_epsilon=0.0, t_max=t_max, **options)


@pytest.mark.parametrize("method", ["PP", "DPP", "ECPP w/o gate", "ECPP"])
def test_explicit_default_f_i_options_reproduce_the_paper_run(method):
    plain = _run(method)
    explicit = _run(method, gain_speed=None, speed_regulation=False, actuator=None, bound_ebar=None)
    for field in FIELDS:
        assert np.array_equal(getattr(plain, field), getattr(explicit, field)), field
    assert np.array_equal(plain.speed_cmd, np.full(len(plain.time), 0.5))
    assert np.array_equal(plain.omega_actual, plain.omega_cmd)


@pytest.mark.parametrize("method", ["PP", "ECPP"])
def test_gain_speed_equal_to_speed_is_the_paper_run(method):
    plain = _run(method)
    same = _run(method, gain_speed=0.5)
    for field in FIELDS:
        assert np.array_equal(getattr(plain, field), getattr(same, field)), field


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


@pytest.mark.parametrize("kind,method", [("hard", "ECPP sat"), ("tanh", "ECPP tanh")])
def test_bounded_variant_command(kind, method):
    ebar = 0.4
    y0, th0 = 1.2, math.radians(30.0)
    tr = _run(method, e_y0=y0, e_psi0=th0, t_max=0.1, bound_ebar=ebar)
    ky, kth = (WN / 0.5) ** 2, 2 * WN / 0.5
    pp = -2 * (y0 * math.cos(th0) + math.sin(th0)) / (1 + y0 * y0)
    s = bounded_lateral(y0, ebar, kind)
    expected = pp - ((ky - 2) * s + (kth - 2) * math.sin(th0))
    assert tr.curvature[0] == pytest.approx(expected, abs=1e-9)
    assert tr.sigma[0] == pytest.approx(s / y0)
    c = t3.SweepConfig("x", 4 if kind == "hard" else 5, 1.0, WN, 1.0, ebar=ebar)
    assert float(t3.raw_command(y0, th0, c)) == pytest.approx(0.5 * expected, abs=1e-9)


def test_hard_bound_wider_than_the_error_is_the_ungated_law():
    free = _run("ECPP w/o gate", e_y0=0.3)
    wide = _run("ECPP sat", e_y0=0.3, bound_ebar=5.0)
    for field in ("pose", "curvature", "omega_raw"):
        assert np.array_equal(getattr(free, field), getattr(wide, field)), field


def test_bounded_variant_option_errors():
    with pytest.raises(ValueError):
        _run("ECPP sat")
    with pytest.raises(ValueError):
        _run("ECPP", bound_ebar=0.3)
    with pytest.raises(ValueError):
        _run("ECPP tanh", bound_ebar=0.3, gate_mode="ey_only")
    with pytest.raises(ValueError):
        _run("ECPP", gain_speed=0.0)


def test_fixed_gains_make_the_path_speed_independent():
    slow = _run("ECPP", e_y0=0.15, e_psi0=0.0, t_max=24.0, speed=0.25, gain_speed=0.5)
    nominal = _run("ECPP", e_y0=0.15, e_psi0=0.0, t_max=12.0)
    assert slow.curvature[0] == pytest.approx(nominal.curvature[0], abs=1e-12)
    s_nom = nominal.path_s - nominal.path_s[0]
    s_slow = slow.path_s - slow.path_s[0]
    mask = s_slow <= s_nom[-1]
    dev = np.max(np.abs(slow.e_y[mask] - np.interp(s_slow[mask], s_nom, nominal.e_y)))
    assert dev < 2e-3


def test_wrapper_pass_through_defaults():
    ia.configure(ld=1.0)
    path = ia.StraightPath()
    m0, a0, _ = ia.run_metrics(path, "ECPP", WN, 1.0, 0.3, -math.pi / 2)
    m1, a1, _ = ia.run_metrics(path, "ECPP", WN, 1.0, 0.3, -math.pi / 2, speed=ia.V0,
                               v_epsilon=ia.V_EPSILON, control_period=ia.DT, horizon=ia.TMAX,
                               stop_at_goal=True, speed_regulation=False, gain_speed=None)
    assert m0 == m1 and np.array_equal(a0, a1)
    trace, _ = ia.simulate_trace(path, "ECPP", WN, 1.0, 0.3, -math.pi / 2)
    assert np.array_equal(trace.e_y, a0[:, 5])


def test_wrapper_plugin_rule_and_horizon():
    ia.configure(ld=1.0)
    path = ia.StraightPath()
    # at v = v0 the plugin rule (v_g = v + eps, omega_n scaled by (v0 + eps)/v0) gives the paper gains
    _, a0, _ = ia.run_metrics(path, "ECPP", WN, 1.0, 0.15, 0.0)
    _, a1, _ = ia.run_metrics(path, "ECPP", WN, 1.0, 0.15, 0.0, v_epsilon=0.05)
    assert np.max(np.abs(a0[:, 7] - a1[:, 7])) < 1e-9
    _, a2, _ = ia.run_metrics(path, "ECPP", WN, 1.0, 0.15, 0.0, horizon=2.0, stop_at_goal=False)
    assert a2[-1, 0] == pytest.approx(2.0)


def test_second_order_response_and_fit():
    t = np.linspace(0, 20, 601)
    for z in (0.7071, 1.0, 1.0 + 1e-9, 1.4142):
        ref = ia.second_order_response_with_initial_rate(t, 0.15, 0.02, 1.03, z)
        assert np.max(np.abs(rv.so_response(t, 0.15, 0.02, 1.03, z) - ref)) < 1e-9
    e = rv.so_response(t, 0.15, 0.0, 0.83, 1.21)
    wn, z, rms = rv.fit_second_order(t, e, 0.15, 0.0, 1.0, 1.0)
    assert wn == pytest.approx(0.83, rel=1e-6) and z == pytest.approx(1.21, rel=1e-6) and rms < 1e-8
    # free initial rate: recovers (wn, z) when the data start with a nonzero slope
    e = rv.so_response(t, 0.15, 0.01, 0.9, 0.8)
    wn, z, rms = rv.fit_second_order(t, e, 0.15, 0.0, 1.0, 1.0, free_rate=True)
    assert wn == pytest.approx(0.9, rel=1e-6) and z == pytest.approx(0.8, rel=1e-6) and rms < 1e-8


def test_path_crossings():
    assert rv.path_crossings([0.1, 0.0005, -0.0005, 0.05]) == 0
    assert rv.path_crossings([0.1, -0.01, 0.02, -0.002]) == 3


def test_loop_margins_reproduce_the_plugin_limits():
    # tools/response_id/omega_n_limit.py of the Nav2 plugin, 30 Hz, zeta = 1
    assert rv.omega_n_pm_limit(0.930, 0.030, 0.065, 1 / 30, 1.0, 30.0) == pytest.approx(4.081, abs=2e-3)
    assert rv.omega_n_pm_limit(0.930, 0.0675, 0.065, 1 / 30, 1.0, 30.0) == pytest.approx(2.914, abs=2e-3)
    assert rv.omega_n_pm_limit(0.828, 0.0375, 0.175, 1 / 30, 1.0, 30.0) == pytest.approx(2.285, abs=2e-3)
    wc, pm = rv.loop_margins(2.0, 1.0, 0.930, 0.0675, 0.065, 1 / 30)
    assert pm == pytest.approx(43.32, abs=0.01) and wc == pytest.approx(3.74, abs=0.01)
    # ideal loop with zeta = 1: x^4 - 4 x^2 - 1 = 0 at the crossover
    wc, pm = rv.loop_margins(1.0, 1.0)
    assert wc == pytest.approx(math.sqrt(2 + math.sqrt(5)), rel=1e-9)
    assert pm == pytest.approx(math.degrees(math.atan(2 * wc)), rel=1e-9)
    assert rv.dead_time_for_pm(1.0, 1.0, 0.0) == pytest.approx(math.radians(pm) / wc, rel=1e-9)
    # third-order Routh limit of the lag alone: T < 2 zeta / omega_n
    assert rv.lag_for_pm(1.0, 1.0, 0.0) == pytest.approx(2.0, rel=1e-6)


def test_arc_linearization_matches_the_theory_table():
    # theory report T4, design point, L_d = 1.0 m: R = 1 m -> +2.02 % / -6.06 %, R = 3 m -> +0.19 % / -0.69 %
    for R, dw, dz in ((1.0, 2.02, -6.06), (3.0, 0.19, -0.69), (10.0, -0.01, -0.09)):
        w, z = rv.arc_linearization(WN, 1.0, 1.0, R)
        assert 100 * (w / WN - 1) == pytest.approx(dw, abs=0.006)
        assert 100 * (z - 1) == pytest.approx(dz, abs=0.006)
    w, z = rv.arc_linearization(None, None, 1.0, None, method="PP")
    assert w == pytest.approx(math.sqrt(2) * 0.5) and z == pytest.approx(1 / math.sqrt(2))


def test_command_envelope_matches_brute_force():
    th = np.radians(np.linspace(-180, 180, 7201))
    for kind, code, ebar in (("gate", 3, 0.0), ("hard", 4, 0.316), ("tanh", 5, 0.707), ("ungated", 2, 0.0)):
        c = t3.SweepConfig("x", code, 1.0, WN, 1.0, ebar=ebar)
        for y in (0.0, 0.2, 0.5, 1.3):
            full, axis = rv.command_envelope(kind, y, WN, 1.0, ebar or None)
            raw = t3.raw_command(y, th, c)
            assert float(full) == pytest.approx(float(np.max(np.abs(raw))), rel=1e-5)
            assert float(axis) == pytest.approx(abs(float(t3.raw_command(y, 0.0, c))), abs=1e-12)
    # ECPP at the design point: theory report T2 gives 2.3480 rad/s
    assert rv.command_sups("gate", WN, 1.0)[0] == pytest.approx(2.348, abs=1e-3)


def test_multiturn_arc_projection_stays_on_the_current_turn():
    ia.configure(ld=1.0)
    path = rv.MultiTurnArc(1.0, -1.0, 16.0, 14.0)
    poly = path.control_polyline()
    assert np.max(np.abs(np.linalg.norm(poly - [0.0, -1.0], axis=1) - 1.0)) < 1e-12
    m, arr = rv.run_case(path, "ECPP", WN, 1.0, 0.15, 0.0, horizon=25.0, stop_at_goal=False)
    ds = np.diff(arr[:, 4])
    assert ds.max() < 0.05 and arr[-1, 4] > 1.5 * 2 * math.pi
    assert abs(arr[-1, 5]) < 1e-3


def test_sweep_config_extra_columns():
    base = t3.SweepConfig("x", 3, 1.0, WN, 1.0)
    assert len(base.tsv().split("\t")) == 19
    ext = t3.SweepConfig("x", 4, 1.0, WN, 1.0, ebar=0.316, speed_reg=True)
    assert ext.tsv().split("\t")[19:] == ["0.316", "1"]
    with pytest.raises(ValueError):
        t3.SweepConfig("x", 4, 1.0, WN, 1.0).tsv()
    with pytest.raises(ValueError):
        t3.SweepConfig("x", 1, 1.0, WN, 1.0, clip=None, speed_reg=True).tsv()


@pytest.mark.skipif(not HAS_CXX, reason="needs a C++ compiler")
def test_kernel_bounded_methods_and_speed_regulation_match_the_python_trace(tmp_path):
    exe = tmp_path / "kernel"
    t3.compile_kernel(exe)
    configs = [t3.SweepConfig("s", 4, 1.0, WN, 1.0, ebar=0.316, horizon=15.0),
               t3.SweepConfig("t", 5, 1.0, WN, 1.0, ebar=0.707, horizon=15.0, speed_reg=True),
               t3.SweepConfig("d", 1, 1.0, WN, 1.0, horizon=15.0, speed_reg=True),
               t3.SweepConfig("e", 3, 1.0, WN, 1.0, horizon=15.0, speed_reg=True)]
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


@pytest.mark.skipif(not HAS_CXX, reason="needs a C++ compiler")
def test_kernel_speed_regulation_matches_the_wrapper(tmp_path):
    """The kernel's speed-regulated DPP and the wrapper's agree on a straight path."""
    c = t3.SweepConfig("d", 1, 1.0, WN, 1.0, horizon=6.0, speed_reg=True)
    a = t3.trace(c, 2.0, -60.0)
    path = np.array([[-50.0, 0.0], [50.0, 0.0]])
    tr = simulate_fixed_speed(path=path, method="DPP", lookahead_m=1.0, omega_n=WN, zeta=1.0, e_y0=2.0,
                              e_psi0=math.radians(-60.0), v_epsilon=0.0, t_max=6.0, speed_regulation=True)
    n = min(len(a), len(tr.e_y))
    assert np.max(np.abs(a[:n, 2] - tr.e_y[:n])) < 1e-6
