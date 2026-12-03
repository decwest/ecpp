"""Tests of the review-sweep options (2026-12) and of ``ecpp.paper.review_sweeps``.

The options must leave the paper's default runs unchanged and must do what
they say when they are set explicitly."""

from __future__ import annotations

import math
import shutil
from dataclasses import replace

import numpy as np
import pytest

from ecpp.controllers.gates import gate_abs
from ecpp.paper import ieee_access as ia
from ecpp.paper import review_sweeps as rv
from ecpp.paper import test3_phase_plane as t3
from ecpp.paper.tracking import simulate_fixed_speed

HAS_CXX = shutil.which("g++") is not None or shutil.which("c++") is not None
STRAIGHT = np.array([[0.0, 0.0], [8.0, 0.0]])


def _run(method="ECPP", e_y0=1.0, e_psi0=-math.pi / 2, t_max=8.0, **options):
    return simulate_fixed_speed(path=STRAIGHT, method=method, lookahead_m=1.0,
                                omega_n=ia.SPEED_OMEGA_N_MAX, zeta=1.0, e_y0=e_y0,
                                e_psi0=e_psi0, v_epsilon=0.0, t_max=t_max, **options)


@pytest.mark.parametrize("method", ["PP", "DPP", "ECPP w/o gate", "ECPP"])
def test_explicit_default_options_reproduce_the_paper_run(method):
    plain = _run(method)
    explicit = _run(method, gate_error_on=0.10, gate_error_off=0.50, gate_residual=0.01,
                    omega_clip=1.5)
    for field in ("pose", "e_y", "e_psi", "curvature", "omega_raw", "omega_cmd", "sigma"):
        assert np.array_equal(getattr(plain, field), getattr(explicit, field)), field


def test_omega_clip_none_and_value():
    free = _run("DPP", e_y0=3.0, omega_clip=None)
    assert np.array_equal(free.omega_cmd, free.omega_raw)
    assert np.abs(free.omega_raw).max() > 3.0
    clipped = _run("DPP", e_y0=3.0, omega_clip=3.0)
    assert np.abs(clipped.omega_cmd).max() == pytest.approx(3.0)
    assert np.allclose(clipped.omega_cmd, np.clip(clipped.omega_raw, -3.0, 3.0))
    with pytest.raises(ValueError):
        _run(omega_clip=0.0)
    with pytest.raises(ValueError, match=r"fixed \+/-1\.5"):
        _run(omega_limit=2.0)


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


def test_run_metrics_options_and_default_saturation():
    ia.configure(ld=1.0)
    path = ia.StraightPath()
    m_default, _, _ = ia.run_metrics(path, "ECPP", ia.SPEED_OMEGA_N_MAX, 1.0, 0.3, -math.pi / 2)
    m_explicit, _, _ = ia.run_metrics(path, "ECPP", ia.SPEED_OMEGA_N_MAX, 1.0, 0.3, -math.pi / 2,
                                      omega_clip=1.5)
    assert m_default == m_explicit
    m_free, _, _ = ia.run_metrics(path, "ECPP", ia.SPEED_OMEGA_N_MAX, 1.0, 0.3, -math.pi / 2,
                                  omega_clip=None)
    assert m_free["sat_ratio"] == 0.0
    with pytest.raises(TypeError):
        ia.simulate(path, "PP", 1.0, 1.0, 0.1, 0.0, unknown=1)


def test_sweep_config_defaults_keep_the_paper_columns():
    base = t3.configurations()[3]
    ext = t3.SweepConfig(base.name, base.method, base.ld, base.wn, base.zeta)
    assert ext.tsv().split("\t")[:13] == base.tsv().split("\t")
    assert ext.tsv().split("\t")[13:] == ["0.1", "0.5", "0.01", "1.5", "0", "0"]
    assert t3.SweepConfig("x", 1, 1, 1, 1, clip=None).tsv().split("\t")[16] == "-1.0"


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
    assert float(t3.lyapunov(0.0, th, c)) == pytest.approx(rv.C_STAR, abs=1e-9)


def test_linearization_error_reference_values():
    rel, _, _ = rv.linearization_error(math.sqrt(0.1), 0.0)
    assert float(rel) == pytest.approx(0.1, rel=1e-12)
    rel, _, _ = rv.linearization_error(math.sqrt(0.5), 0.0)
    assert float(rel) == pytest.approx(0.5, rel=1e-12)
    rel, absolute, _ = rv.linearization_error(0.0, math.radians(70.0))
    assert float(rel) == pytest.approx(0.0, abs=1e-15) and float(absolute) == pytest.approx(0.0, abs=1e-15)


def test_curvature_difference_closed_form():
    rows, peak = rv.curvature_difference_table()
    for r in rows:
        assert r["max_dkappa"] == pytest.approx(r["max_dkappa_bruteforce"], rel=1e-6, abs=1e-12)
        assert r["sup_dkappa_beyond"] >= r["max_dkappa"] - 1e-12
    assert peak["dK_y"] > 0 and peak["dK_theta"] > 0


def test_heading_gate_angles():
    on, off = rv.heading_gate_angles()
    for deg, eps in ((on, 0.1), (off, 0.5)):
        x = math.radians(deg)
        assert abs(x - math.sin(x)) / math.sin(x) == pytest.approx(eps, abs=1e-5)


def test_e_settings_are_the_theorem_1_rows_of_table_1():
    names = [c.name for c in rv.e_settings()]
    assert names[0] == "ecpp_ld1_w1_z1"
    assert len(names) == 12
    assert all(n.startswith("ecpp_ld1_") or n.startswith("ecpp_ld0.5_w2") for n in names)


@pytest.mark.skipif(not HAS_CXX, reason="needs a C++ compiler")
def test_kernel_options_match_the_python_trace(tmp_path):
    exe = tmp_path / "kernel"
    t3.compile_kernel(exe)
    configs = [t3.SweepConfig("h", 3, 1.0, ia.SPEED_OMEGA_N_MAX, 1.0, gate_mode="sigmoid", horizon=15.0),
               t3.SweepConfig("n", 1, 1.0, ia.SPEED_OMEGA_N_MAX, 1.0, clip=None, horizon=15.0),
               t3.SweepConfig("g", 3, 1.0, ia.SPEED_OMEGA_N_MAX, 1.0, eps_on=0.05, eps_off=1.2,
                              rho=0.001, clip=3.0, horizon=15.0),
               t3.SweepConfig("l", 3, 1.0, ia.SPEED_OMEGA_N_MAX, 1.0, track=True, horizon=15.0)]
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
            if c.clip is None:
                assert r[3] == 0.0
    lyap = np.fromfile(out / "l_lyap.bin", dtype="<f4").reshape(-1, len(t3.LYAP_FIELDS))
    for (y0, th0), row in zip(points, lyap):
        a = t3.trace(configs[3], y0, th0)
        v = t3.lyapunov(a[:, 2], a[:, 3], configs[3])
        assert row[0] == pytest.approx(float(v[0]), rel=1e-6)
        entry = np.flatnonzero(v < rv.C_STAR)
        assert row[1] == pytest.approx(entry[0] * configs[3].dt if len(entry) else -1.0, abs=1e-6)
    assert not (out / "h_lyap.bin").exists()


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


@pytest.mark.skipif(not HAS_CXX, reason="needs a C++ compiler")
def test_review_cli_smoke(tmp_path):
    rv.main(["all", "--out", str(tmp_path), "--threads", "2", "--smoke"])
    for item, folder in rv.FOLDERS.items():
        d = tmp_path / folder
        assert (d / "COMMAND.txt").is_file(), item
        assert list(d.glob("*.csv")) and list(d.glob("*.md")), item
        assert list(d.glob("*.pdf")), item
    assert (tmp_path / "e_entry" / "e_settle_map_overlay.pdf").is_file()
