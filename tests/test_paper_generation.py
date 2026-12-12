from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest
import numpy as np

from ecpp.paper import figure1, ieee_access, test2_preview
from ecpp.paper.tracking import simulate_fixed_speed


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_canonical_cli_is_importable():
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    completed = subprocess.run(
        [sys.executable, "-m", "ecpp.paper", "--help"],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    for command in ("figure1", "test1", "test2", "test3", "test4", "all",
                    "supp-gate", "supp-curvature", "supp-coverage", "supp-delay", "supp-inside-arc"):
        assert command in completed.stdout


def test_paper_generators_define_omega_n_at_the_nominal_speed():
    ky, kpsi = figure1.target_gains(1.0, 1.0)
    gains = ieee_access.Gains(1.0, 1.0)
    assert gains.v_gain == pytest.approx(0.5)
    assert gains.Ky == pytest.approx((1.0 / 0.5) ** 2)
    assert gains.Kth == pytest.approx(2.0 / 0.5)
    assert ky == pytest.approx(gains.Ky)
    assert kpsi == pytest.approx(gains.Kth)
    from ecpp.config import EcppConfig
    from ecpp.controllers.ecpp import calc_ecpp_terms
    from ecpp.geometry import calc_path_distances
    config = EcppConfig(
        lookahead_m=1.0, v_max=0.5, ecpp_omega_n=gains.omega_n,
        ecpp_zeta=1.0,
    )
    path = np.array([[0.0, 0.0], [4.0, 0.0]])
    terms = calc_ecpp_terms(
        np.array([1.0, 0.1, 0.0]), np.array([0.5, 0.0]), 0, path,
        calc_path_distances(path), 1.0, config,
    )
    assert terms.v_gain == pytest.approx(0.5)
    assert terms.k_y == pytest.approx(gains.Ky)
    assert terms.k_psi == pytest.approx(gains.Kth)


def test_analytic_overlay_uses_the_paper_natural_frequency():
    omega_n = 1.2
    time = np.array([0.0, 1.0])
    response = ieee_access.second_order_response(time, 1.0, omega_n, 1.0)
    expected = np.exp(-omega_n * time) * (1.0 + omega_n * time)
    assert response == pytest.approx(expected)


@pytest.mark.parametrize("omega_n", ieee_access.GRID_OMEGAS)
@pytest.mark.parametrize("zeta", ieee_access.GRID_ZETAS)
def test_nominal_overlay_is_unfitted_and_uses_the_same_evaluation_times(omega_n, zeta):
    import matplotlib.pyplot as plt

    time = np.linspace(0.0, 12.0, 361)
    trace = np.zeros((len(time), 11))
    trace[:, 0] = time
    # Deliberately unrelated observations must not change the reference.
    trace[:, 5] = 0.4 + 0.1 * np.sin(time)
    row = {"omega_n": omega_n, "zeta": zeta, "pp_equivalent": False}
    fig, ax = plt.subplots()
    try:
        actual, nominal = ieee_access._plot_test1_response(ax, row, trace, "blue")
        np.testing.assert_array_equal(actual.get_ydata(), trace[:, 5])
        np.testing.assert_array_equal(nominal.get_xdata(), time)
        assert nominal.get_ydata()[0] == pytest.approx(0.15)
        assert actual.get_linestyle() == "-" and nominal.get_linestyle() == "--"
        # The nominal model is drawn in the same dark dashed style in every cell.
        assert actual.get_color() == "blue" and nominal.get_color() == "0.15"
        # Independent numerical integration of the nominal ODE (RK4).
        state = np.array([0.15, 0.0])
        expected = [state[0]]
        def rhs(y):
            return np.array([y[1], -2 * zeta * omega_n * y[1] - omega_n**2 * y[0]])
        for dt in np.diff(time):
            k1 = rhs(state)
            k2 = rhs(state + dt * k1 / 2)
            k3 = rhs(state + dt * k2 / 2)
            k4 = rhs(state + dt * k3)
            state = state + dt * (k1 + 2*k2 + 2*k3 + k4) / 6
            expected.append(state[0])
        np.testing.assert_allclose(nominal.get_ydata(), expected, atol=1e-7, rtol=0)
    finally:
        plt.close(fig)


def test_preview_is_the_default_output_location(tmp_path):
    figure1.configure_output_root(tmp_path)
    assert figure1.FIG_OUT == tmp_path / "generated_preview" / "figures"
    assert figure1.TABLE_OUT == tmp_path / "generated_preview" / "tables"
    assert not (tmp_path / "generated").exists()


def test_apply_output_location_is_explicit(tmp_path):
    figure1.configure_output_root(tmp_path, apply=True)
    assert figure1.FIG_OUT == tmp_path / "generated" / "figures"
    assert figure1.TABLE_OUT == tmp_path / "generated" / "tables"


def test_paper_tracking_uses_position_goal_tolerance():
    trace = simulate_fixed_speed(
        path=np.array([[0.0, 0.0], [2.0, 0.0]]),
        method="PP",
        lookahead_m=0.5,
        omega_n=1.0,
        zeta=1.0,
        e_y0=0.0,
        e_psi0=0.0,
        goal_arc_length=1.005,
        goal_position=np.array([1.005, 0.0]),
    )
    assert np.linalg.norm(trace.pose[-1, :2] - np.array([1.005, 0.0])) <= 0.02
    assert trace.path_s[-1] < 1.005


def test_paper_simulation_rejects_nonstandard_state_update_clip():
    with pytest.raises(ValueError, match=r"fixed \+/-1\.5"):
        simulate_fixed_speed(
            path=np.array([[0.0, 0.0], [1.0, 0.0]]),
            method="PP",
            lookahead_m=0.5,
            omega_n=1.0,
            zeta=1.0,
            e_y0=0.0,
            e_psi0=0.0,
            omega_limit=2.0,
        )


def test_paper_cli_rejects_nonstandard_state_update_clip(tmp_path):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "ecpp.paper",
            "test1",
            "--out-root",
            str(tmp_path),
            "--omega-max",
            "2.0",
        ],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode != 0
    assert "fixed at 1.5" in completed.stderr
    assert not (tmp_path / "generated_preview").exists()


def test_saturation_includes_raw_request_exactly_at_limit():
    trace = np.zeros((2, 8), dtype=float)
    trace[:, 0] = (0.0, 0.1)
    trace[:, 2] = (0.1, 0.05)
    trace[:, 5] = (1.5, -1.5)
    assert figure1.trace_metrics(trace)["clip_ratio"] == 1.0


def test_frozen_paper_experiment_conditions_are_exact():
    assert ieee_access.DT == pytest.approx(1.0 / 30.0)
    assert ieee_access.OMEGA_MAX == pytest.approx(1.5)
    assert ieee_access.SPEED_LD == pytest.approx(1.0)
    assert ieee_access.SPEED_COND == pytest.approx((0.30, 0.0))
    assert ieee_access.SPEED_ZETA == pytest.approx(1.0 / np.sqrt(2.0))
    assert ieee_access.SPEED_PP_OMEGA_N == pytest.approx(
        np.sqrt(2.0) * 0.5
    )
    assert ieee_access.SPEED_OMEGA_N_MAX == pytest.approx(
        0.5 * np.sqrt(1.5 / (0.5 * np.sqrt(0.5))), rel=1e-9
    )
    assert ieee_access.GRID_LD_SHORT == pytest.approx(0.5)
    assert ieee_access.GRID_PP_OMEGA_N_LD05 == pytest.approx(
        np.sqrt(2.0) * 0.5 / 0.5
    )
    assert ieee_access.GRID_LDS == pytest.approx((1.0, 0.5))
    assert ieee_access.GRID_COND == pytest.approx((0.15, 0.0))
    assert ieee_access.GRID_ZETAS == pytest.approx(
        (1.0 / np.sqrt(2.0), 1.0, np.sqrt(2.0))
    )
    assert ieee_access.GRID_OMEGAS == pytest.approx((
        ieee_access.SPEED_PP_OMEGA_N,
        ieee_access.SPEED_OMEGA_N_MAX,
        ieee_access.GRID_PP_OMEGA_N_LD05,
    ))
    assert not hasattr(ieee_access, "_select_grid_cell")
    # Test 4 uses the reference design point, the paper's
    # DPP construction, a right-turning arc, and the far conditions that
    # expose the reachability limit of the ungated linear laws.
    assert ieee_access.TEST4_LD == pytest.approx(1.0)
    assert ieee_access.TEST4_OMEGA_N == pytest.approx(ieee_access.SPEED_OMEGA_N_MAX)
    assert ieee_access.TEST4_ZETA == pytest.approx(1.0)
    assert ieee_access.DPP_FAR_FACTOR == pytest.approx(2.0)
    assert ieee_access.ARC_TURN == pytest.approx(-1.0)
    assert ieee_access.ARC_GOAL == pytest.approx(3.0 * 3.0 * np.pi / 4.0)
    assert [(ey, round(np.rad2deg(epsi)))
            for ey, epsi in ieee_access.TEST4_CONDS] == [
        (0.0, -90),
        (0.3, 0), (0.3, -90),
        (3.0, 0), (3.0, -90),
    ]
    l1, l2, a1, a2, v_gain = ieee_access.dpp_parameters(
        ieee_access.TEST4_OMEGA_N, ieee_access.TEST4_ZETA, ld=ieee_access.TEST4_LD
    )
    assert v_gain == pytest.approx(0.5)
    assert l1 == pytest.approx(2.0)
    assert l2 == pytest.approx(1.4286, abs=2e-3)
    assert a1 * l1**2 + a2 * l2**2 == pytest.approx(2.0)


def test_figure1_uses_the_reference_frequency():
    assert not hasattr(figure1, "OMEGA_N_CANDIDATES")
    assert not hasattr(figure1, "evaluate_candidates")
    speed, damping = figure1.SCENARIOS
    assert speed["key"] == "speed"
    assert speed["lookahead"] == pytest.approx(ieee_access.SPEED_LD)
    assert speed["ey0"] == pytest.approx(ieee_access.SPEED_COND[0])
    assert speed["eth0"] == pytest.approx(ieee_access.SPEED_COND[1])
    assert speed["omega_n"] == pytest.approx(ieee_access.SPEED_OMEGA_N_MAX)
    assert speed["zeta"] == pytest.approx(ieee_access.SPEED_ZETA)
    assert damping["key"] == "damping"
    assert damping["lookahead"] == pytest.approx(ieee_access.SPEED_LD)
    assert damping["ey0"] == pytest.approx(ieee_access.SPEED_COND[0])
    assert damping["eth0"] == pytest.approx(ieee_access.SPEED_COND[1])
    assert damping["omega_n"] == pytest.approx(ieee_access.SPEED_OMEGA_N_MAX)
    assert damping["zeta"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("ld", "ey0", "epsi0"),
    ((1.0, 0.30, 0.0), (0.5, 0.15, np.deg2rad(-30.0))),
)
def test_configured_pp_equivalent_ecpp_matches_pp(ld, ey0, epsi0):
    path = np.array([[0.0, 0.0], [8.0, 0.0]])
    omega_n = np.sqrt(2.0) * 0.5 / ld
    common = dict(
        path=path,
        lookahead_m=ld,
        omega_n=omega_n,
        zeta=1.0 / np.sqrt(2.0),
        e_y0=ey0,
        e_psi0=epsi0,
        speed=0.5,
        omega_limit=1.5,
        dt=1.0 / 30.0,
        t_max=20.0,
        goal_arc_length=6.0,
        goal_position=np.array([6.0, 0.0]),
    )
    pp = simulate_fixed_speed(method="PP", **common)
    ecpp = simulate_fixed_speed(method="ECPP", **common)
    np.testing.assert_allclose(ecpp.pose, pp.pose, atol=2e-12, rtol=0.0)
    np.testing.assert_allclose(ecpp.curvature, pp.curvature, atol=2e-12, rtol=0.0)


def test_frozen_test2_conditions_are_exact():
    assert test2_preview.V0 == pytest.approx(0.5)
    assert test2_preview.DT == pytest.approx(1.0 / 30.0)
    assert test2_preview.OMEGA_MAX == pytest.approx(1.5)
    assert test2_preview.OMEGA_N == pytest.approx(ieee_access.SPEED_OMEGA_N_MAX)
    assert test2_preview.OMEGA_N == pytest.approx(ieee_access.TEST4_OMEGA_N)
    assert test2_preview.ZETA == pytest.approx(1.0)
    assert test2_preview.COND == pytest.approx((0.0, 0.0))
    assert test2_preview.LOOKAHEADS == pytest.approx((0.5, 1.0))
    assert test2_preview.METHODS == ("PP", "ECPP")
    assert test2_preview.ARMS == (("PP", 0.5), ("PP", 1.0), ("ECPP", 0.5), ("ECPP", 1.0))
    assert test2_preview.LEAD_IN == pytest.approx(2.0)
    assert test2_preview.ARC_R == pytest.approx(1.0)
    assert test2_preview.ARC_ANGLE == pytest.approx(np.pi / 2.0)
    assert test2_preview.EXIT_CONTROL == pytest.approx(8.0)
    assert test2_preview.EXIT_EVAL == pytest.approx(6.0)
    assert test2_preview.SETTLING_FRACTION == pytest.approx(0.02)
    assert test2_preview.ENTRY_MARGIN == pytest.approx(0.5)
    assert test2_preview.EXIT_MARGIN == pytest.approx(0.5)
    assert test2_preview.LEAD_SEARCH_START == pytest.approx(0.5)
    path = test2_preview.StraightArcStraightPath()
    assert path.s_entry == pytest.approx(2.0)
    assert path.s_exit == pytest.approx(2.0 + 0.5 * np.pi)
    assert path.goal == pytest.approx(path.s_exit + 6.0)
    assert path.length == pytest.approx(path.s_exit + 8.0)
    np.testing.assert_allclose(path.point(path.s_exit), [3.0, 1.0], atol=1e-12)
    assert path.heading(path.s_exit) == pytest.approx(np.pi / 2.0)
    np.testing.assert_allclose(path.point(path.goal), [3.0, 7.0], atol=1e-12)
    # The zero-error feedforward is exactly the arc curvature once the carrot
    # and the robot are both on the arc, and zero on the lead-in straight.
    assert path.feedforward_curvature(2.3, 1.0) == pytest.approx(1.0)
    assert path.feedforward_curvature(0.5, 1.0) == pytest.approx(0.0)
    assert path.feedforward_curvature(1.5, 1.0) > 0.0


def test_test2_preview_follows_ld_and_recovery_follows_the_gains():
    _, _, metrics = test2_preview.simulate_arms()
    assert [m["key"] for m in metrics] == [
        "PP_ld0p50", "PP_ld1p00", "ECPP_ld0p50", "ECPP_ld1p00",
    ]
    by_key = {m["key"]: m for m in metrics}
    for m in metrics:
        assert m["sat_ratio"] == 0.0
        assert m["goal_reached"]
        assert m["d_lead"] is not None
        assert m["T_s_02_out"] is not None
        assert m["N_zc_exit"] >= 0
        assert m["e_y_in"] > 0.0 > m["e_y_out"]
    # Preview: the steering lead follows L_d for both methods (about 0.6 L_d).
    for method in ("PP", "ECPP"):
        short, long = by_key[f"{method}_ld0p50"], by_key[f"{method}_ld1p00"]
        assert long["d_lead"] > 1.5 * short["d_lead"]
        assert long["e_y_in"] > short["e_y_in"]
        assert long["e_y_out"] < short["e_y_out"]
    # Local response: PP's settling after the exit scales with L_d, ECPP's does not.
    design = by_key["ECPP_ld1p00"]
    assert (design["e_y_in"], design["e_y_out"]) == pytest.approx((0.056, -0.048), abs=0.0005)
    assert design["T_s_02_out"] == pytest.approx(5.70, abs=0.005)
    pp_ratio = by_key["PP_ld1p00"]["T_s_02_out"] / by_key["PP_ld0p50"]["T_s_02_out"]
    ecpp_ratio = by_key["ECPP_ld1p00"]["T_s_02_out"] / by_key["ECPP_ld0p50"]["T_s_02_out"]
    assert pp_ratio > 1.8
    assert abs(ecpp_ratio - 1.0) < 0.15


def test_test2_cli_preview_and_apply(tmp_path):
    test2_preview.main(["--out-root", str(tmp_path)])
    preview = tmp_path / "generated_preview"
    assert (preview / "tables" / "sim_test2_results.tex").is_file()
    assert (preview / "tables" / "sim_test2_results_display.tex").is_file()
    assert (preview / "tables" / "sim_test2_metrics.json").is_file()
    assert (preview / "figures" / "sim_test2_preview_decoupling.pdf").is_file()
    assert not (tmp_path / "generated").exists()
    test2_preview.main(["--out-root", str(tmp_path), "--apply"])
    applied = tmp_path / "generated"
    assert (applied / "tables" / "sim_test2_results.tex").is_file()
    assert (applied / "figures" / "sim_test2_preview_decoupling.pdf").is_file()
    assert (applied / "traces" / "sim_test2_PP_ld0p50.csv").is_file()
    table = (applied / "tables" / "sim_test2_results.tex").read_text()
    assert "\\bottomrule" in table and table.count("\nPP &") == 2 and table.count("\nECPP &") == 2
    assert "$T_s^{2\\%}$" in table and "$N_{\\mathrm{zc}}$" in table
    display = (applied / "tables" / "sim_test2_results_display.tex").read_text()
    assert " & [m] & [m] & [m] & [s] & [m] & [$^\\circ$] & & [1/m] \\\\" in display
    assert [l for l in table.splitlines() if l.startswith("PP &")] == [
        l for l in display.splitlines() if l.startswith("PP &")]
    with pytest.raises(SystemExit):
        test2_preview.main(["--out-root", str(tmp_path), "--apply", "--tag", "x"])


def test_test4_display_tables_use_the_five_conditions(tmp_path):
    results = {}
    for (ey0, eth0) in ieee_access.TEST4_CONDS:
        for method in ieee_access.TEST4_METHODS:
            results[(method, ey0, round(np.degrees(eth0)))] = {
                "bar_e_y": 0.1, "bar_e_theta_deg": 1.0, "T_r": 1.0, "T_s": 2.0,
                "M_os": 0.0, "kappa_max": 1.0, "sat_ratio": 0.0}
    full = tmp_path / "full.tex"
    shown = tmp_path / "display.tex"
    ieee_access.write_test4_table(full, results)
    ieee_access.write_test4_table(shown, results, two_line_header=True)
    assert full.read_text().count("\\multicolumn") == 5
    assert shown.read_text().count("\\multicolumn") == 5
    assert "e_y(0)=2.00" not in shown.read_text()
    assert " & [m] & [$^\\circ$] & [s] & [s] & [m] & [1/m] & [\\%] \\\\" in shown.read_text()


def test_ungated_linear_laws_stay_saturated_far_from_the_path():
    """Reproduce observed circling and ECPP settling in this finite simulation."""
    ieee_access.configure(ld=ieee_access.TEST4_LD)
    path = ieee_access.StraightPath()
    results = {}
    for method in ("DPP", "ECPP w/o gate", "ECPP"):
        m, _, _ = ieee_access.run_metrics(
            path, method, ieee_access.TEST4_OMEGA_N, ieee_access.TEST4_ZETA, 3.0, 0.0
        )
        results[method] = m
    assert results["DPP"]["evaluation_completed"] is False
    assert results["ECPP w/o gate"]["evaluation_completed"] is False
    assert results["DPP"]["sat_ratio"] == pytest.approx(1.0)
    assert results["ECPP w/o gate"]["sat_ratio"] == pytest.approx(1.0)
    assert results["ECPP"]["evaluation_completed"] is True
    assert results["ECPP"]["sat_ratio"] == 0.0
    assert results["ECPP"]["T_s"] == pytest.approx(10.80, abs=0.005)
    assert results["DPP"]["kappa_max"] == pytest.approx(15.67, abs=0.005)


@pytest.mark.parametrize("ld,rise,settle", [(1.0, 3.23, 5.70), (0.5, 3.37, 5.87)])
def test_table1_response_at_reference_frequency(ld, rise, settle):
    ieee_access.configure(ld=ld)
    m, _, _ = ieee_access.run_metrics(
        ieee_access.StraightPath(), "ECPP", ieee_access.SPEED_OMEGA_N_MAX, 1.0, 0.15, 0.0
    )
    assert (m["T_r"], m["T_s_02"]) == pytest.approx((rise, settle), abs=0.005)
    assert m["M_os"] == pytest.approx(0.0, abs=0.00005)
