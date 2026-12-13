"""Simulation tables and figures of the supplementary material (S1, S4, S7, S8, S9)."""

from __future__ import annotations

import math
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import ieee_access as ia
from . import test2_preview as t2
from . import test3_phase_plane as t3
from .tracking import ActuatorModel

plt.rcParams.update(ia.PAPER_RCPARAMS)

V = ia.V0
DT = ia.DT
LIMIT = ia.OMEGA_MAX
LD = 1.0
WN = ia.SPEED_OMEGA_N_MAX          # 1.029884 rad/s, reference design value at L_d = 1 m
ZETA = 1.0
METHODS = tuple(ia.TEST4_METHODS)  # PP, DPP, ECPP w/o gate, ECPP


def write_table(folder, stem, columns, header, rows):
    """Write a booktabs fragment with a row for each condition."""
    lines = [r"\begin{tabular}{" + columns + "}", r"\toprule",
             header + r" \\", r"\midrule"]
    lines.extend(" & ".join(row) + r" \\" for row in rows)
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (folder / f"{stem}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def number(value, digits=2):
    if value is None:
        return "--"
    if math.isinf(value):
        return r"$\infty$"
    return f"{value:.{digits}f}"


def save_fig(fig, folder, stem):
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(folder / f"{stem}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def legend_strip(folder, stem, handles, ncol=None, width=5.0):
    fig = plt.figure(figsize=(width, 0.3))
    fig.legend(handles=handles, loc="center", ncol=ncol or len(handles), fontsize=7,
               frameon=False, columnspacing=1.4)
    save_fig(fig, folder, stem)


def small_axes(width=2.35, height=1.75):
    plt.rcParams.update({"font.size": 8})
    fig, ax = plt.subplots(figsize=(width, height))
    ax.grid(True, color="0.9", lw=0.5)
    ax.tick_params(labelsize=7)
    return fig, ax


def run_case(path, method, omega_n, zeta, ey0, eth0_deg, **options):
    """One wrapper run with the Test-4 metrics plus the command-rate peaks.

    The peak angular acceleration is the largest |Delta omega / Delta t|
    between consecutive control steps inside the evaluation interval, for the
    applied (clipped) angular velocity and for the command before clipping;
    its time and the gate value of the step that issued it are recorded."""
    m, arr, _ = ia.run_metrics(path, method, omega_n, zeta, ey0, math.radians(eth0_deg), **options)
    t, s = arr[:, 0], arr[:, 4]
    emask = ia.evaluation_mask(s, path.goal)
    te, sig = t[emask], arr[emask, 10]
    for key, col in (("applied", 8), ("raw", 9)):
        w = arr[emask, col]
        if len(w) > 1:
            rate = np.abs(np.diff(w)) / options.get("control_period", DT)
            k = int(np.argmax(rate))
            m[f"peak_alpha_{key}"] = float(rate[k])
            m[f"t_peak_alpha_{key}"] = float(te[k + 1])
            m[f"sigma_at_peak_alpha_{key}"] = float(sig[k + 1])
        else:
            m[f"peak_alpha_{key}"] = m[f"t_peak_alpha_{key}"] = m[f"sigma_at_peak_alpha_{key}"] = None
    return m, arr


# ---------------------------------------------------------------------------
# S1 and S8: linearization error, heading gate and gate thresholds
# ---------------------------------------------------------------------------
EPS_ON_GRID = (0.05, 0.10, 0.20)
EPS_OFF_GRID = (0.30, 0.50, 0.80, 1.20)
RESIDUALS = (0.001, 0.01, 0.05)


def gate_configs():
    return [t3.SweepConfig(f"gate_on{on:g}_off{off:g}_rho{rho:g}", 3, LD, WN, ZETA,
                           eps_on=on, eps_off=off, rho=rho)
            for on, off, rho in product(EPS_ON_GRID, EPS_OFF_GRID, RESIDUALS)]


def gate_sweep(tables, figures, threads):
    ia.configure(ld=LD)
    configs = gate_configs()
    heading = t3.SweepConfig("heading_gate", 3, LD, WN, ZETA, gate_mode="sigmoid")
    work = tables.parent / "supp_gate_sweep"
    work.mkdir(exist_ok=True)
    exe = work / "phase_plane_kernel"
    t3.compile_kernel(exe)
    grid = work / "grid.tsv"
    grid.write_text("".join(c.tsv() + "\n" for c in configs + [heading]))
    t3.run_kernel(exe, grid, work, threads)
    rows, starts = [], []
    path = ia.StraightPath()
    ey0, deg = 1.0, -90.0
    pp, _ = run_case(path, "PP", ia.PP_OMEGA_N, ia.SPEED_ZETA, ey0, deg)
    starts.append(gate_start("PP", None, None, None, pp))
    for c in configs + [heading]:
        rec = t3._package(work / f"{c.name}.bin", (c.ny, c.nth, len(t3.FIELDS)))
        stats = t3.grid_stats(rec)
        stats["settled_without_minimum_hold"] = int((rec[..., 13] <= c.horizon).sum())
        on, off, rho = c.eps_on, c.eps_off, c.rho
        slope, _ = t3.gate_constants(on, off, rho)
        nominal = (on, off, rho) == (ia.EPS_ON, ia.EPS_OFF, ia.GATE_P)
        if nominal or c == heading:
            ey, th = t3.grid_axes(vars(c))
            eta = np.abs(t3.eta_deg(ey, th, c.ld))
            regions = {}
            for key, mask in (("front", eta < 90), ("star", eta < t3.ETA_STAR_DEG)):
                regions[key + "_settled"] = f"{(mask & (rec[..., 2] >= 0)).sum()}/{mask.sum()}"
            if c == heading:
                heading_stats = {**stats, **regions}
                continue
            lateral_stats = {**stats, **regions}
        rows.append({"eps_on": on, "eps_off": off, "rho": rho, "omega_n": WN,
                     "slope": slope, "nominal": nominal, **stats})
        metrics, _ = run_case(path, "ECPP", WN, ZETA, ey0, deg, gate_error_on=on,
                              gate_error_off=off, gate_residual=rho)
        starts.append(gate_start("ECPP", on, off, rho, metrics))

    for row in rows:
        row["settled_minus_nominal"] = row["settled"] - lateral_stats["settled"]
    t3._write_csv(tables / "supp_gate_grid.csv", rows)
    t3._write_csv(tables / "supp_gate_starts.csv", starts)
    body = []
    for row, start in zip(rows, starts[1:]):
        marker = r"$^\ast$" if row["nominal"] else ""
        body.append([number(row["eps_on"]) + marker, number(row["eps_off"]), str(row["rho"]),
                     number(row["slope"], 1), t3.fmt_int(row["settled"]), number(start["T_s"]),
                     number(start["peak_alpha_raw"])])
    write_table(tables, "s1_1_gate", "lllrrrr",
                r"$\varepsilon_{\rm on}$ & $\varepsilon_{\rm off}$ & $\rho$ & $k_\sigma$ & "
                r"Settled & $T_s^{2\%}$ [s] & $\alpha_{\max}$ [rad/s$^2$]", body)
    gate_figures(figures, starts[1:])
    linearization(tables, figures)
    heading_comparison(tables, lateral_stats, heading_stats)


def gate_start(method, on, off, rho, m):
    keys = ("T_r", "T_s", "M_os", "omega_raw_max", "peak_alpha_applied", "t_peak_alpha_applied",
            "sigma_at_peak_alpha_applied", "peak_alpha_raw", "t_peak_alpha_raw",
            "sigma_at_peak_alpha_raw", "sat_ratio", "evaluation_completed")
    return {"method": method, "eps_on": on, "eps_off": off, "rho": rho,
            "omega_n": WN if method == "ECPP" else None, "ey0": 1.0, "eth0_deg": -90.0,
            **{key: m.get(key) for key in keys}}


def gate_figures(folder, ic):
    from matplotlib.lines import Line2D
    colors = dict(zip(EPS_ON_GRID, plt.get_cmap("viridis")(np.linspace(0.1, 0.8, len(EPS_ON_GRID)))))
    styles = {0.01: "-", 0.001: "--", 0.05: ":"}
    panels = [(ic, "T_s", r"$T_s^{2\%}$ at (1.0 m, $-90^\circ$) [s]", "ts_ey1_m90"),
              (ic, "peak_alpha_raw", r"Peak $|\Delta\omega/\Delta t|$ [rad/s$^2$]", "alpha_ey1_m90")]
    for data, key, ylabel, stem in panels:
        fig, ax = small_axes()
        for eon in EPS_ON_GRID:
            for rho in RESIDUALS:
                sel = sorted([r for r in data if r["eps_on"] == eon
                              and r["rho"] == rho], key=lambda r: r["eps_off"])
                if not sel:
                    continue
                ax.plot([r["eps_off"] for r in sel], [r[key] for r in sel], ls=styles[rho],
                        marker="o" if rho == 0.01 else None, ms=3, lw=1.2 if rho == 0.01 else 0.8,
                        color=colors[eon])
        ax.set_xlabel(r"$\varepsilon_\mathrm{off}$", fontsize=8)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.set_xticks(EPS_OFF_GRID)
        fig.tight_layout(pad=0.3)
        save_fig(fig, folder, f"s1_1_{stem}")
    handles = [Line2D([], [], color=colors[e], lw=1.2, marker="o", ms=3,
                      label=rf"$\varepsilon_\mathrm{{on}}={e:g}$") for e in EPS_ON_GRID]
    handles += [Line2D([], [], color="0.3", ls=styles[r], lw=1.0, label=rf"$\rho={r:g}$")
                for r in (0.001, 0.01, 0.05)]
    legend_strip(folder, "s1_1_legend", handles, width=6.0)


GATE_OFFSETS = (math.sqrt(0.1), math.sqrt(0.5))
HEADINGS = (0.0, 30.0, -30.0, 60.0, -60.0, 90.0, -90.0)


def linearization_error(r, th_rad):
    """Relative and normalized absolute error of -(2/L)(r + sin th) against the
    exact straight-path PP curvature -(2/L)(sin th + r cos th)/(1 + r^2)
    (manuscript eq. (10)); r = e_y / L_d.  Errors are in units of 2/L_d."""
    r = np.asarray(r, dtype=float)
    th = np.asarray(th_rad, dtype=float)
    kpp = -(np.sin(th) + r * np.cos(th)) / (1 + r * r)
    klin = -(r + np.sin(th))
    absolute = np.abs(klin - kpp)
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(np.abs(kpp) > 0, absolute / np.abs(kpp), np.inf)
    return rel, absolute, kpp


def heading_gate_angles(eps_on=ia.EPS_ON, eps_off=ia.EPS_OFF):
    """|e_theta| at which eps_theta = |e - sin e| / |sin e| reaches eps_on / eps_off."""
    th = np.linspace(1e-6, math.pi - 1e-6, 2_000_001)
    eps = np.abs(th - np.sin(th)) / np.abs(np.sin(th))
    return (math.degrees(th[np.searchsorted(eps, eps_on)]),
            math.degrees(th[np.searchsorted(eps, eps_off)]))


def linearization(tables, figures):
    # Linearization error map and table
    rr = np.linspace(0.0, 1.5, 301)
    tt = np.linspace(-180.0, 180.0, 721)
    _, absolute, _ = linearization_error(rr[:, None], np.radians(tt)[None, :])
    lin_rows = []
    for r in GATE_OFFSETS:
        for th in HEADINGS:
            e_rel, e_abs, kpp = linearization_error(r, math.radians(th))
            lin_rows.append({"r": r, "eth_deg": th, "rel_error_percent": 100 * float(e_rel),
                             "abs_error_norm": float(e_abs), "kappa_pp_norm": float(kpp)})
    t3._write_csv(tables / "supp_linearization.csv", lin_rows)
    write_table(tables, "s1_2_linearization", "rrrrr",
                r"$r$ & $e_\theta$ [deg] & Relative [\%] & Absolute [$2/L_d$] & $\kappa_{\rm PP} L_d/2$",
                [[number(r["r"], 3), number(r["eth_deg"], 0), number(r["rel_error_percent"], 1),
                  number(r["abs_error_norm"], 3), number(r["kappa_pp_norm"], 3)] for r in lin_rows])
    levels = (0.1, 0.5)
    fig, ax = small_axes(3.0, 2.2)
    ax.grid(False)
    im = ax.pcolormesh(rr, tt, absolute.T, shading="auto", cmap="viridis", vmin=0.0,
                       vmax=float(np.max(absolute)), rasterized=True)
    cs = ax.contour(rr, tt, absolute.T, levels=levels, colors="white", linewidths=0.7,
                    linestyles=["--", "-"])
    ax.clabel(cs, fmt={levels[0]: f"{levels[0]:g}", levels[1]: f"{levels[1]:g}"}, fontsize=6)
    for x in GATE_OFFSETS:
        ax.axvline(x, color="0.85", lw=0.6, ls=":")
    ax.set_xlabel(r"$|e_y|/L_d$", fontsize=8)
    ax.set_ylabel(r"$e_\theta$ [$^\circ$]", fontsize=8)
    ax.set_yticks([-180, -90, 0, 90, 180])
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_label(r"$|\kappa_\mathrm{lin}-\kappa_\mathrm{PP}|\,L_d/2$", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.tight_layout(pad=0.3)
    save_fig(fig, figures, "s1_2_linearization")


def heading_comparison(tables, lateral, heading):
    on, off = heading_gate_angles()
    t3._write_csv(tables / "supp_heading_grid.csv", [
        {"gate_mode": "ey_only", "on_deg": None, "off_deg": None, **lateral},
        {"gate_mode": "sigmoid", "on_deg": on, "off_deg": off, **heading},
    ])
    run_rows = []
    for test, path in (("Test 4 straight", ia.StraightPath()), ("Test 4 arc", ia.ArcPath())):
        for ey0 in (0.30, 3.0):
            for mode, label in (("ey_only", "ECPP (lateral gate)"), ("sigmoid", "ECPP (lateral x heading gate)")):
                m, _ = run_case(path, "ECPP", WN, ZETA, ey0, -90, gate_mode=mode)
                run_rows.append({"test": test, "ey0": ey0, "eth0_deg": -90, "variant": label,
                                 **{k: m.get(k) for k in ("bar_e_y", "bar_e_theta_deg", "T_r", "T_s", "M_os",
                                                          "kappa_max", "sat_ratio", "peak_alpha_applied",
                                                          "sigma_min", "evaluation_completed")}})
    t3._write_csv(tables / "supp_heading_runs.csv", run_rows)


# ---------------------------------------------------------------------------
# S4: response on a circular arc and at a change of curvature
# ---------------------------------------------------------------------------
def _pmap(fn, items, threads):
    items = list(items)
    if threads <= 1 or len(items) <= 1:
        return [fn(x) for x in items]
    with ProcessPoolExecutor(max_workers=min(threads, len(items))) as ex:
        return list(ex.map(fn, items, chunksize=max(1, len(items) // (8 * threads))))


def arc_linearization(omega_n, zeta, ld, R=None, method="ECPP", v=V):
    """Realized (omega_n, zeta) of the constant-curvature linearization
    (S14 and S15): with the chord l = 2R sin(L_d/2R),
      omega_r^2 = v^2 2/l^2 + s0 (omega_n^2 - 2 v^2/L_d^2),
      2 zeta_r omega_r = v (2/l) cos(L_d/2R) + s0 (2 zeta omega_n - 2 v/L_d),
    s0 = sigma(0) for ECPP and 0 for PP; R = None is the straight path."""
    s0 = 0.0 if method == "PP" else float(t3.gate(0.0, ld))
    if R is None:
        ell, cosf = ld, 1.0
    else:
        ell, cosf = 2.0 * R * math.sin(ld / (2.0 * R)), math.cos(ld / (2.0 * R))
    if method == "PP":
        omega_n, zeta = math.sqrt(2.0) * v / ld, ia.SPEED_ZETA
    w2 = v * v * 2.0 / ell ** 2 + s0 * (omega_n ** 2 - 2.0 * v * v / ld ** 2)
    two_zw = v * (2.0 / ell) * cosf + s0 * (2.0 * zeta * omega_n - 2.0 * v / ld)
    wr = math.sqrt(w2)
    return wr, two_zw / (2.0 * wr)


RADII = (1, 2, 3, 5, 10)


def arc_deviation(ld, wn, zeta, ratio):
    wr, zr = arc_linearization(wn, zeta, ld, ratio * ld)
    return 100 * (wr / wn - 1), 100 * (zr / zeta - 1)


def arc_predictions():
    settings = list(product(ia.GRID_LDS, ia.GRID_OMEGAS, ia.GRID_ZETAS))
    rows = []
    for ratio in RADII:
        changes = [arc_deviation(*setting, ratio) for setting in settings]
        worst = np.max(np.abs(changes), axis=0)
        dw, dz = arc_deviation(1.0, WN, ZETA, ratio)
        short_dw, short_dz = arc_deviation(0.5, WN, ZETA, ratio)
        rows.append({"R_over_Ld": ratio, "dw_ld100": dw, "dz_ld100": dz,
                     "dw_ld050": short_dw, "dz_ld050": short_dz,
                     "max_abs_dw": worst[0], "max_abs_dz": worst[1]})
    return rows


def stability_radius(ld, wn, zeta):
    # The chord term keeps the stiffness positive. The damping coefficient
    # increases monotonically with R/Ld above the half-circle limit.
    lo, hi = 1 / math.pi, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if arc_linearization(wn, zeta, ld, ld * mid)[1] > 0:
            hi = mid
        else:
            lo = mid
    return hi


def curvature_step(job):
    ld, method, radius = job
    path = t2.StraightArcStraightPath(radius=radius)
    trace = t2._run(path.control_polyline(), path, method, ld)
    tm = t2.transition_metrics(trace, path)
    before_exit = np.flatnonzero(trace.path_s <= path.s_exit - ld)
    end = float(trace.e_y[before_exit[-1]]) if len(before_exit) and path.s_exit - ld > path.s_entry else None
    mask = trace.path_s <= path.goal
    return {"ld": ld, "method": method, "R": radius, "R_over_Ld": radius / ld,
            "e_y_in": tm["e_y_in"], "e_y_out": tm["e_y_out"], "e_y_arc_end": end,
            "arc_settled": abs(end) < 0.02 * abs(tm["e_y_in"]) if end is not None else None,
            "T_s_02_out": tm["T_s_02_out"], "N_zc_exit": tm["N_zc_exit"],
            "kappa_max": float(np.max(np.abs(trace.curvature[mask]))),
            "sat_ratio": float(np.mean(np.abs(trace.omega_raw[mask]) >= LIMIT))}


def curvature(tables, figures, threads):
    pred = arc_predictions()
    t3._write_csv(tables / "supp_arc_predictions.csv", pred)
    radius = max(stability_radius(*s) for s in product(ia.GRID_LDS, ia.GRID_OMEGAS, ia.GRID_ZETAS))
    t3._write_json(tables / "supp_arc_stability.json", {"max_critical_R_over_Ld": radius})
    body = [[str(r["R_over_Ld"])] + [f"{r[key]:+.2f}" for key in
             ("dw_ld100", "dz_ld100", "dw_ld050", "dz_ld050")] +
            [number(r["max_abs_dw"]), number(r["max_abs_dz"])] for r in pred]
    write_table(tables, "s4_1_arc_predictions", "rrrrrrr",
                r"$R/L_d$ & $\Delta\omega_{1.0}$ & $\Delta\zeta_{1.0}$ & $\Delta\omega_{0.5}$ & "
                r"$\Delta\zeta_{0.5}$ & $\max|\Delta\omega|$ & $\max|\Delta\zeta|$ [\%]", body)
    steps = _pmap(curvature_step, product(ia.GRID_LDS, ("PP", "ECPP"), RADII), threads)
    t3._write_csv(tables / "supp_curvature_steps.csv", steps)
    write_table(tables, "s4_2_curvature_steps", "rlrrrrr",
                r"$L_d$ [m] & Method & $R$ [m] & Entry [mm] & Exit [mm] & $T_s^{2\%}$ [s] & $N_{\rm zc}$",
                [[str(r["ld"]), r["method"], str(r["R"]), number(1000 * r["e_y_in"], 1),
                  number(1000 * r["e_y_out"], 1), number(r["T_s_02_out"]), str(r["N_zc_exit"])]
                 for r in steps])


# ---------------------------------------------------------------------------
# S7: control period and actuation lag
# ---------------------------------------------------------------------------
DELAY_SETTINGS = (("PP", math.sqrt(2.0) * V / LD, 1.0 / math.sqrt(2.0)),
                  ("ECPP", math.sqrt(0.5), 1.0), ("ECPP", WN, 1.0), ("ECPP", math.sqrt(2.0), 1.0),
                  ("ECPP", WN, 1.0 / math.sqrt(2.0)))
DELAY_ICS = ((0.15, 0.0), (1.0, -90.0))
DELAY_DTS = (1 / 60, 1 / 30, 1 / 15, 1 / 10, 1 / 5)
DELAY_DEAD = (0.0, 0.03, 0.05, 0.1, 0.2)
DELAY_LAG = (0.0, 0.065, 0.1, 0.175)
DELAY_HORIZON = 70.0
DELAY_OS_LIMIT = 0.02             # overshoot criterion, fraction of |e_y(0)|


def delay_path():
    return ia.StraightPath(length=32.0, goal=30.0)


def loop_margins(omega_n, zeta, K=1.0, L=0.0, T=0.0, dt=0.0):
    """Crossover [rad/s] and phase margin [deg] of the linearized local loop
    L(s) = K e^{-(L + dt/2) s} / (T s + 1) * omega_n (2 zeta s + omega_n) / s^2
    with a half-period delay for the zero-order hold."""
    def logmag(x):
        return (math.log(K) + math.log(math.hypot(1.0, 2 * zeta * x)) - 2 * math.log(x)
                - math.log(math.hypot(1.0, T * omega_n * x)))
    lo = hi = 1.0
    while logmag(lo) < 0:
        lo /= 2
    while logmag(hi) > 0:
        hi *= 2
    for _ in range(80):
        mid = math.sqrt(lo * hi)
        if logmag(mid) > 0:
            lo = mid
        else:
            hi = mid
    x = math.sqrt(lo * hi)
    wc = x * omega_n
    pm = math.degrees(math.atan(2 * zeta * x) - math.atan(T * wc) - (L + dt / 2) * wc)
    return wc, pm


def dead_time_for_pm(omega_n, zeta, target, K=1.0, T=0.0, dt=0.0):
    """Largest dead time L (excluding dt/2) with phase margin >= target; the
    crossover does not depend on L."""
    wc, pm0 = loop_margins(omega_n, zeta, K, 0.0, T, dt)
    return math.radians(pm0 - target) / wc


def lag_for_pm(omega_n, zeta, target, K=1.0, L=0.0, dt=0.0, hi=20.0):
    """Largest first-order lag T with phase margin >= target."""
    if loop_margins(omega_n, zeta, K, L, 0.0, dt)[1] < target:
        return 0.0
    if loop_margins(omega_n, zeta, K, L, hi, dt)[1] >= target:
        return math.inf
    lo = 0.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if loop_margins(omega_n, zeta, K, L, mid, dt)[1] >= target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _delay_options(dt=1 / 30, K=1.0, L=0.0, T=0.0, horizon=DELAY_HORIZON):
    opts = {"horizon": horizon}
    if abs(dt - DT) > 1e-15:
        opts["control_period"] = dt
    if L > 0 or T > 0 or K != 1.0:
        opts["actuator"] = ActuatorModel(dead_time=L, time_constant=T, gain=K)
    return opts


def _delay_ok(m, ey0, criterion):
    settled = m.get("T_s") is not None and m.get("evaluation_completed")
    if criterion == "settle":
        return bool(settled)
    return bool(settled and m.get("M_os") is not None and m["M_os"] < DELAY_OS_LIMIT * abs(ey0))


def _delay_threshold(task):
    """Bisection of the largest dead time (or lag) meeting the criterion."""
    method, wn, z, ey0, deg, which, criterion, hi, tol, horizon = task
    path = delay_path()

    def ok(x):
        opts = _delay_options(L=x if which == "dead" else 0.0, T=x if which == "lag" else 0.0, horizon=horizon)
        ia.configure(ld=LD)
        m, _ = run_case(path, method, wn, z, ey0, deg, **opts)
        return _delay_ok(m, ey0, criterion)

    if not ok(0.0):
        return None
    if ok(hi):
        return math.inf
    lo = 0.0
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if ok(mid):
            lo = mid
        else:
            hi = mid
    return lo


def _delay_row(series, setting, ey0, deg, dt, K, L, T, m):
    method, wn, z = setting
    wc, pm = loop_margins(wn, z, K, L, T, dt)
    return {"series": series, "method": method, "omega_n": wn, "zeta": z, "ey0": ey0, "eth0_deg": deg,
            "dt": dt, "K": K, "L": L, "T": T,
            **{k: m.get(k) for k in ("T_r", "T_s", "M_os", "zero_crossings", "omega_raw_max", "sat_ratio",
                                     "evaluation_completed")},
            "M_os_pct": (100.0 * m["M_os"] / abs(ey0)) if m.get("M_os") is not None else None,
            "bounded": bool(m.get("evaluation_completed")) and m["max_abs_ey_run"] <= abs(ey0) + 0.5,
            "settled": m.get("T_s") is not None,
            "os_below_2pct": _delay_ok(m, ey0, "overshoot"),
            "pm_deg": pm, "crossover": wc, "delay_margin_s": math.radians(pm) / wc}


def delay_run(job):
    series, setting, ey0, deg, dt, L, T = job
    ia.configure(ld=LD)
    path = delay_path()
    m, arr = run_case(path, *setting, ey0, deg, **_delay_options(dt=dt, L=L, T=T))
    mask = ia.evaluation_mask(arr[:, 4], path.goal)
    ey = arr[mask, 5]
    m["zero_crossings"] = int(np.count_nonzero(np.diff(np.sign(ey[np.abs(ey) > 0.001]))))
    m["max_abs_ey_run"] = float(np.max(np.abs(arr[:, 5])))
    return _delay_row(series, setting, ey0, deg, dt, 1.0, L, T, m)


def delay(tables, figures, threads):
    # Extend the straight path to evaluate slow transients near the delay limit.
    jobs, searches = [], []
    for st, (ey0, deg) in product(DELAY_SETTINGS, DELAY_ICS):
        for dt in DELAY_DTS:
            jobs.append(("period", st, ey0, deg, dt, 0.0, 0.0))
        for L, T in product(DELAY_DEAD, DELAY_LAG):
            jobs.append(("lag grid", st, ey0, deg, DT, L, T))
        for which, hi_os, hi_st, tol in (("dead", 0.6, 1.2, 0.0025), ("lag", 1.0, 3.0, 0.005)):
            for criterion, hi in (("overshoot", hi_os), ("settle", hi_st)):
                searches.append((*st, ey0, deg, which, criterion, hi, tol, DELAY_HORIZON))

    rows = _pmap(delay_run, jobs, threads)
    t3._write_csv(tables / "supp_delay_runs.csv", rows)
    found = _pmap(_delay_threshold, searches, threads)
    thr = {task[:7]: value for task, value in zip(searches, found)}
    thr_rows = []
    body = []
    for st, (ey0, deg) in product(DELAY_SETTINGS, DELAY_ICS):
        method, wn, z = st
        row = dict(method=method, omega_n=wn, zeta=z, ey0=ey0, eth0_deg=deg)
        for which, crit in product(("dead", "lag"), ("overshoot", "settle")):
            row[f"{which}_{crit}"] = thr[(*st, ey0, deg, which, crit)]
        for which in ("dead", "lag"):
            x = row[f"{which}_overshoot"]
            pm = None
            if x is not None and math.isfinite(x):
                L, T = (x, 0.0) if which == "dead" else (0.0, x)
                pm = loop_margins(wn, z, L=L, T=T, dt=DT)[1]
            row[f"pm_at_{which}_overshoot"] = pm
        row["pred_dead_pm0"] = dead_time_for_pm(wn, z, 0.0, dt=DT)
        row["pred_lag_pm0"] = lag_for_pm(wn, z, 0.0, dt=DT)
        thr_rows.append(row)
        label = "PP" if method == "PP" else f"ECPP $({wn:.3f},{ia._zeta_math(z)})$"
        cells = [label, rf"$({ey0:g},{deg:g}^\circ)$"]
        for series in ("period", "lag grid"):
            group = [r for r in rows if r["series"] == series and
                     (r["method"], r["omega_n"], r["zeta"], r["ey0"], r["eth0_deg"]) == (*st, ey0, deg)]
            times = [r["T_s"] for r in group if r["T_s"] is not None]
            cells += [f"{min(times):.2f}--{max(times):.2f}", number(max(r["M_os_pct"] for r in group), 1)]
        cells.extend(number(row[k]) for k in ("dead_overshoot", "lag_overshoot", "dead_settle",
                                               "lag_settle", "pred_dead_pm0", "pred_lag_pm0"))
        body.append(cells)
    t3._write_csv(tables / "supp_delay_thresholds.csv", thr_rows)
    write_table(tables, "s7_1_delay", "llrrrrrrrrrr",
                r"Design & Start & \multicolumn{2}{c}{Period} & \multicolumn{2}{c}{Delay} & "
                r"\multicolumn{2}{c}{$M_{\rm os}<2\%$} & \multicolumn{2}{c}{Settles} & "
                r"\multicolumn{2}{c}{Positive margin} \\ "
                r" & & $T_s$ [s] & Peak [\%] & $T_s$ [s] & Peak [\%] & $L$ [s] & $T$ [s] & "
                r"$L$ [s] & $T$ [s] & $L$ [s] & $T$ [s]", body)


# ---------------------------------------------------------------------------
# S9: inside starts on the Test 4 arc
# ---------------------------------------------------------------------------
def projection_checks(path, arr):
    """Validity of the closest-point projection over the evaluation interval
    of one wrapper run (the interval ends when the projected arc length
    reaches the evaluation goal, also when it gets there by a jump)."""
    centre = np.array([0.0, path.turn * path.R])
    s = arr[:, 4]
    emask = ia.evaluation_mask(s, path.goal)
    last = int(np.flatnonzero(emask)[-1]) + 2 if emask.any() else 1
    run = arr[:min(last, len(arr))]                 # up to the first step past the goal
    dist = np.linalg.norm(run[:, 1:3] - centre, axis=1)
    kappa_r = path.turn / path.R
    e_y = run[:, 5]
    circle_ey = -path.turn * (dist - path.R)       # left-positive normal offset to the circle
    ds = np.diff(run[:, 4])
    return {"min_1_minus_kappa_ey": float(np.min(1.0 - kappa_r * e_y)),
            "min_dist_centre_m": float(np.min(dist)),
            "min_dist_centre_run_m": float(np.min(np.linalg.norm(arr[:, 1:3] - centre, axis=1))),
            "max_ey_vs_circle_m": float(np.max(np.abs(e_y - circle_ey))),
            "max_ds_step_m": float(np.max(ds)) if len(ds) else 0.0}


def inside_arc(tables, figures, threads):
    ia.configure(ld=LD)
    path = ia.ArcPath()
    rows, body = [], []
    for ey0, deg in product((-0.30, -2.0), (0.0, 90.0)):
        for method in METHODS:
            m, arr = run_case(path, method, WN, ZETA, ey0, deg)
            chk = projection_checks(path, arr)
            unique = chk["min_1_minus_kappa_ey"] > 0 and chk["max_ds_step_m"] < 0.2
            closest = chk["max_ey_vs_circle_m"] <= 0.01
            near = chk["min_dist_centre_m"] < 0.5
            rows.append({"arc": "cw", "side": "inside", "ey0": ey0, "eth0_deg": deg, "method": method,
                         **{k: m.get(k) for k in ("bar_e_y", "bar_e_theta_deg", "T_r", "T_s", "M_os",
                                                  "kappa_max", "sat_ratio", "evaluation_completed")},
                         **chk, "projection_unique": unique, "projection_is_circle_normal": closest,
                         "near_centre": near, "valid": closest})
            row = rows[-1]
            cells = [number(ey0), f"{deg:+.0f}" if deg else "0", method]
            for key, digits in (("bar_e_y", 3), ("T_r", 2), ("T_s", 2), ("M_os", 3)):
                value = row[key]
                cells.append("--" if not row["valid"] else "n/r" if value is None else number(value, digits))
            cells += [number(100 * row["sat_ratio"], 1), number(row["min_1_minus_kappa_ey"])]
            body.append(cells)
    t3._write_csv(tables / "supp_inside_arc.csv", rows)
    write_table(tables, "s8_1_inside_arc", "rrlrrrrrr",
                r"$e_y$ [m] & $e_\theta$ [deg] & Method & $\bar e_y$ [m] & $T_r$ [s] & "
                r"$T_s^{2\%}$ [s] & $M_{\rm os}$ [m] & Sat. [\%] & $\min(1-\kappa_r e_y)$", body)
