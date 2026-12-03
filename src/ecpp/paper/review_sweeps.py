"""Review sweeps for the resubmission of the ECPP paper (IEEE Access, 2026-12).

Each item answers reviewer comments with new simulations; the paper's own
generators and their default results are unchanged.  The items reuse the
paper's simulator through explicit options only (gate thresholds, gate mode,
state-update clip, initial conditions):

a  gate thresholds eps_on, eps_off, rho (R1-1, R2-8)
b  angular-velocity clip 1.5 / 3.0 / 10.0 rad/s / none (R2-1)
c  starts inside the R = 3 m arc and on the mirrored arc (R2-6)
d  linearization error over both errors; lateral gate vs lateral x heading
   gate (R2-7)
e  entry of the trajectories into the region Omega_c of Theorem 1 (R2-2)

Grids: the Test-3 sweeps use the paper's full grid (e_y(0) in [-10, 10] m,
0.1 m steps; e_theta(0) in [-180, 179] deg, 1 deg steps; 120 s) through the
C++ kernel of Test 3, which runs one configuration in about a second.  The
runs at single initial conditions use the paper's Test-1/Test-4 wrapper
(:func:`ecpp.paper.ieee_access.run_metrics`) and its metrics.

Usage::

    python -m ecpp.paper review {a,b,c,d,e,all} --out DIR [--work DIR] [--threads N]

Tables (CSV and Markdown), figures (PDF and PNG, one file per panel) and the
regenerating command go to ``DIR/<item folder>/``; raw kernel outputs go to
``--work`` (default ``DIR/_work``).  ``--smoke`` shrinks every grid and run
for the tests.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shlex
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import ieee_access as ia
from . import test3_phase_plane as t3

plt.rcParams.update(ia.PAPER_RCPARAMS)

V = ia.V0
DT = ia.DT
LIMIT = ia.OMEGA_MAX
LD = 1.0
WN = ia.SPEED_OMEGA_N_MAX          # 1.029884 rad/s, reference design value at L_d = 1 m
ZETA = 1.0
METHODS = tuple(ia.TEST4_METHODS)  # PP, DPP, ECPP w/o gate, ECPP
METHOD_CODES = {"PP": 0, "DPP": 1, "ECPP w/o gate": 2, "ECPP": 3}
COLORS = ia.METHOD_COLORS
C_STAR = t3.C_STAR
PAPER_SETTLED_ECPP = 70977         # Table 3, ECPP at the design point
PAPER_SETTLED_PP = 70897           # Table 3, PP at L_d = 1 m

FOLDERS = {"a": "a_gate", "b": "b_clip", "c": "c_inside_arc",
           "d": "d_heading_gate", "e": "e_entry"}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def omega_n_ref(eps_off, ld=LD):
    """Reference design value of manuscript eq. (32) for a given eps_off."""
    return ia.omega_n_max(1.0, math.sqrt(eps_off) * ld, sbar=0.0)


def _fmt(x, d=3, none="--"):
    if x is None:
        return none
    if isinstance(x, (bool, np.bool_)):
        return "yes" if x else "no"
    if isinstance(x, (int, np.integer)):
        return f"{int(x):,}"
    if isinstance(x, float) and math.isnan(x):
        return none
    if isinstance(x, (float, np.floating)):
        if d == "e":
            return f"{float(x):.2e}"
        return f"{float(x):.{d}f}"
    return str(x)


def write_table(folder, stem, rows, columns, md_title=None, md_rows=None, digits=None,
                md_note=None):
    """Write ``stem.csv`` (all rows, full precision) and ``stem.md``."""
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"{stem}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(columns), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in columns})
    digits = digits or {}
    lines = []
    if md_title:
        lines += [f"## {md_title}", ""]
    if md_note:
        lines += [md_note, ""]
    lines.append("| " + " | ".join(columns.values()) + " |")
    lines.append("|" + "---|" * len(columns))
    for r in (rows if md_rows is None else md_rows):
        lines.append("| " + " | ".join(_fmt(r.get(k), digits.get(k, 3)) for k in columns) + " |")
    (folder / f"{stem}.md").write_text("\n".join(lines) + "\n")
    return lines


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


def write_command(folder, item, args):
    folder.mkdir(parents=True, exist_ok=True)
    src = Path(__file__).resolve().parents[2]
    cmd = (f"PYTHONPATH={src} {sys.executable} -m ecpp.paper review {item} "
           f"--out {shlex.quote(str(args.out))} --work {shlex.quote(str(args.work))} "
           f"--threads {args.threads}" + (" --smoke" if args.smoke else ""))
    (folder / "COMMAND.txt").write_text(cmd + "\n")


# ---------------------------------------------------------------------------
# Test-3 kernel runs
# ---------------------------------------------------------------------------
class Kernel:
    """Compile the Test-3 kernel once and run configuration batches."""

    def __init__(self, work, threads, smoke=False):
        self.work = Path(work).resolve()
        self.work.mkdir(parents=True, exist_ok=True)
        self.threads = threads
        self.smoke = smoke
        self.exe = self.work / "phase_plane_kernel"
        if not self.exe.exists():
            t3.compile_kernel(self.exe)

    def shrink(self, configs):
        return t3.reduced(configs, ny=11, nth=12, horizon=30.0) if self.smoke else configs

    def run_grid(self, configs, folder):
        """Run full-grid configurations; return {name: (records, lyap|None)}."""
        out_dir = self.work / folder
        out_dir.mkdir(parents=True, exist_ok=True)
        grid = out_dir / "grid.tsv"
        grid.write_text("\n".join(c.tsv() for c in configs) + "\n")
        t3.run_kernel(self.exe, grid, out_dir, self.threads)
        result = {}
        for c in configs:
            shape = (c.ny, c.nth)
            rec = np.fromfile(out_dir / f"{c.name}.bin", dtype="<f4").reshape(*shape, len(t3.FIELDS))
            lyap = None
            lp = out_dir / f"{c.name}_lyap.bin"
            if lp.exists():
                lyap = np.fromfile(lp, dtype="<f4").reshape(*shape, len(t3.LYAP_FIELDS))
                lp.unlink()
            np.savez_compressed(out_dir / f"{c.name}.npz", records=rec,
                                **({"lyap": lyap} if lyap is not None else {}))
            (out_dir / f"{c.name}.bin").unlink()
            result[c.name] = (rec, lyap)
        (out_dir / "configurations.json").write_text(json.dumps(
            [{**c.__dict__} for c in configs], indent=1, default=str))
        return result

    def run_points(self, configs, points, folder):
        """Run configurations at the given (e_y [m], e_theta [deg]) points."""
        out_dir = self.work / folder
        out_dir.mkdir(parents=True, exist_ok=True)
        pts = out_dir / "points.tsv"
        np.savetxt(pts, np.asarray(points, dtype=float), fmt="%.17g", delimiter="\t")
        grid = out_dir / "grid.tsv"
        grid.write_text("\n".join(c.tsv() for c in configs) + "\n")
        t3.run_kernel(self.exe, grid, out_dir, self.threads, pts)
        result = {}
        for c in configs:
            result[c.name] = np.fromfile(out_dir / f"{c.name}.bin", dtype="<f4").reshape(-1, len(t3.FIELDS))
        return result


def grid_axes(c):
    return c.ymin + c.dy * np.arange(c.ny), c.thmin + c.dth * np.arange(c.nth)


def pp_regions(c):
    """Masks of PP's certified regions D_front and D_star on the grid of ``c``."""
    ey, th = grid_axes(c)
    eta = t3.eta_deg(ey, th, c.ld)
    return np.abs(eta) < 90.0, np.abs(eta) < t3.ETA_STAR_DEG


def grid_stats(rec):
    settle = rec[..., 2]
    ok = settle >= 0
    ts = settle[ok]
    return {
        "grid_points": int(ok.size), "settled": int(ok.sum()),
        "settled_percent": float(100.0 * ok.mean()), "unsettled": int((~ok).sum()),
        "ics_with_saturation": int((rec[..., 3] > 0).sum()),
        "median_Ts_s": float(np.median(ts)) if ts.size else None,
        "p95_Ts_s": float(np.percentile(ts, 95)) if ts.size else None,
        "max_peak_omega_raw": float(rec[..., 11].max()),
        "unsettled_tail_saturated": int(((~ok) & (rec[..., 9] >= 0.999)).sum()),
    }


# ---------------------------------------------------------------------------
# Single-run metrics (paper wrapper)
# ---------------------------------------------------------------------------
def run_case(path, method, omega_n, zeta, ey0, eth0_deg, **options):
    """One wrapper run with the Test-4 metrics plus the command-rate peaks.

    The peak angular acceleration is the largest |Delta omega / Delta t|
    between consecutive control steps inside the evaluation interval, for the
    applied (clipped) angular velocity and for the command before clipping;
    its time and the gate value of the step that issued it are recorded."""
    m, arr, _ = ia.run_metrics(path, method, omega_n, zeta, ey0, math.radians(eth0_deg), **options)
    t, s = arr[:, 0], arr[:, 4]
    emask = (s >= 0.0) & (s <= path.goal)
    te, sig = t[emask], arr[emask, 10]
    clip = options.get("omega_clip", LIMIT)
    for key, col in (("applied", 8), ("raw", 9)):
        w = arr[emask, col]
        if len(w) > 1:
            rate = np.abs(np.diff(w)) / DT
            k = int(np.argmax(rate))
            m[f"peak_alpha_{key}"] = float(rate[k])
            m[f"t_peak_alpha_{key}"] = float(te[k + 1])
            m[f"sigma_at_peak_alpha_{key}"] = float(sig[k + 1])
        else:
            m[f"peak_alpha_{key}"] = m[f"t_peak_alpha_{key}"] = m[f"sigma_at_peak_alpha_{key}"] = None
    ore = arr[emask, 9]
    m["share_above_1p5"] = float(np.mean(np.abs(ore) > LIMIT)) if len(ore) else None
    m["share_clipped"] = (float(np.mean(np.abs(ore) > clip)) if clip is not None else 0.0) if len(ore) else None
    return m, arr


# ---------------------------------------------------------------------------
# a. Gate thresholds
# ---------------------------------------------------------------------------
A_EPS_ON = (0.05, 0.10, 0.20)
A_EPS_OFF = (0.30, 0.50, 0.80, 1.20)
A_RHO = (0.001, 0.01, 0.05)
A_ICS = ((0.30, 0.0), (1.0, -90.0), (3.0, 0.0), (3.0, -90.0))


def a_settings():
    rows = []
    for series in ("i", "ii"):
        for eon in A_EPS_ON:
            for eoff in A_EPS_OFF:
                if not eon < eoff:
                    continue
                for rho in A_RHO:
                    wn = WN if series == "i" else omega_n_ref(eoff)
                    name = f"a{series}_on{eon:g}_off{eoff:g}_rho{rho:g}"
                    rows.append({"name": name, "series": series, "eps_on": eon,
                                 "eps_off": eoff, "rho": rho, "omega_n": wn})
    return rows


def item_a(args, kernel):
    folder = args.out / FOLDERS["a"]
    ia.configure(ld=LD)
    settings = a_settings()
    configs = kernel.shrink([t3.SweepConfig(s["name"], 3, LD, s["omega_n"], ZETA,
                                            eps_on=s["eps_on"], eps_off=s["eps_off"], rho=s["rho"])
                             for s in settings])
    t0 = time.time()
    res = kernel.run_grid(configs, "a_gate")
    grid_rows = []
    for s, c in zip(settings, configs):
        st = grid_stats(res[c.name][0])
        grid_rows.append({**s, **st, "settled_minus_paper": st["settled"] - PAPER_SETTLED_ECPP,
                          "paper_setting": (s["series"] == "i" and s["eps_on"] == 0.10
                                            and s["eps_off"] == 0.50 and s["rho"] == 0.01)})
    print(f"[a] grid sweep: {len(configs)} settings in {time.time() - t0:.1f} s", flush=True)

    # Four initial conditions through the paper wrapper (straight path of Test 4)
    path = ia.StraightPath()
    ic_rows = []
    for ey0, deg in A_ICS:
        m, _ = run_case(path, "PP", ia.PP_OMEGA_N, 1 / math.sqrt(2), ey0, deg)
        ic_rows.append(_a_ic_row({"name": "PP", "series": "PP", "eps_on": None, "eps_off": None,
                                  "rho": None, "omega_n": None}, ey0, deg, m))
    ics = A_ICS[:1] if args.smoke else A_ICS
    for s in (settings[:3] if args.smoke else settings):
        for ey0, deg in ics:
            m, _ = run_case(path, "ECPP", s["omega_n"], ZETA, ey0, deg,
                            gate_error_on=s["eps_on"], gate_error_off=s["eps_off"],
                            gate_residual=s["rho"])
            ic_rows.append(_a_ic_row(s, ey0, deg, m))
    print(f"[a] single-condition runs done ({len(ic_rows)} runs)", flush=True)

    gcols = {"series": "series", "eps_on": "eps_on", "eps_off": "eps_off", "rho": "rho",
             "omega_n": "omega_n [rad/s]", "settled": "settled", "settled_percent": "settled [%]",
             "settled_minus_paper": "settled - 70,977", "ics_with_saturation": "ICs with saturation",
             "median_Ts_s": "median T_s [s]", "p95_Ts_s": "p95 T_s [s]",
             "max_peak_omega_raw": "max peak |omega_raw| [rad/s]",
             "unsettled_tail_saturated": "unsettled, tail saturated"}
    note = ("Test-3 grid (full: 201 x 360 = 72,360 initial conditions, 120 s), ECPP, L_d = 1.0 m, "
            "zeta = 1. Series i: omega_n = 1.030 rad/s fixed. Series ii: omega_n = omega_n,ref(eps_off) "
            "of eq. (32). Settling: |e_y| <= 0.02 m and |e_theta| <= 1 deg held to the end (>= 5 s). "
            "Median and p95 of T_s over the settled initial conditions.")
    write_table(folder, "a_gate_grid", grid_rows, gcols, md_title="a. Gate thresholds: Test-3 grid",
                digits={"omega_n": 3, "settled_percent": 2, "median_Ts_s": 2, "p95_Ts_s": 2,
                        "max_peak_omega_raw": 2, "eps_on": 2, "eps_off": 2, "rho": 3}, md_note=note)
    icols = {"series": "series", "eps_on": "eps_on", "eps_off": "eps_off", "rho": "rho",
             "omega_n": "omega_n", "ey0": "e_y(0) [m]", "eth0_deg": "e_theta(0) [deg]",
             "T_r": "T_r [s]", "T_s": "T_s^2% [s]", "M_os": "M_os [m]",
             "omega_raw_max": "peak |omega_raw| [rad/s]",
             "peak_alpha_applied": "peak |dw/dt| applied [rad/s^2]",
             "t_peak_alpha_applied": "t at peak [s]", "sigma_at_peak_alpha_applied": "sigma at peak",
             "peak_alpha_raw": "peak |dw_raw/dt| [rad/s^2]", "t_peak_alpha_raw": "t at raw peak [s]",
             "sigma_at_peak_alpha_raw": "sigma at raw peak", "sat_ratio": "sat. share",
             "evaluation_completed": "completed"}
    md_rows = [r for r in ic_rows if r["series"] == "PP" or r["rho"] == 0.01]
    md_rows.sort(key=lambda r: (r["ey0"], r["eth0_deg"], r["series"] != "PP", r["series"],
                                r["eps_off"] or 0, r["eps_on"] or 0))
    write_table(folder, "a_gate_ics", ic_rows, icols,
                md_title="a. Gate thresholds: four initial conditions (straight path of Test 4)",
                md_rows=md_rows,
                digits={"omega_n": 3, "T_r": 2, "T_s": 2, "M_os": 3, "omega_raw_max": 2,
                        "peak_alpha_applied": 2, "t_peak_alpha_applied": 2,
                        "sigma_at_peak_alpha_applied": 3, "peak_alpha_raw": 2,
                        "t_peak_alpha_raw": 2, "sigma_at_peak_alpha_raw": 3, "sat_ratio": 3,
                        "ey0": 2, "eth0_deg": 0, "eps_on": 2, "eps_off": 2, "rho": 3},
                md_note=("Markdown shows rho = 0.01 and the PP reference; the CSV has every rho. "
                         "Metrics over the evaluation interval (first 6 m) as in Test 4. "
                         "Peak |dw/dt|: largest change of the angular velocity between consecutive "
                         "30 Hz steps (applied = after the 1.5 rad/s clip; raw = command before it)."))
    _a_figures(folder, grid_rows, ic_rows)
    write_command(folder, "a", args)
    return {"grid": grid_rows, "ics": ic_rows}


def _a_ic_row(s, ey0, deg, m):
    keys = ("T_r", "T_s", "M_os", "omega_raw_max", "peak_alpha_applied", "t_peak_alpha_applied",
            "sigma_at_peak_alpha_applied", "peak_alpha_raw", "t_peak_alpha_raw",
            "sigma_at_peak_alpha_raw", "sat_ratio", "evaluation_completed")
    return {**{k: s[k] for k in ("series", "eps_on", "eps_off", "rho", "omega_n")},
            "ey0": ey0, "eth0_deg": deg, **{k: m.get(k) for k in keys}}


def _a_figures(folder, rows, ic_rows):
    from matplotlib.lines import Line2D
    colors = dict(zip(A_EPS_ON, plt.get_cmap("viridis")(np.linspace(0.1, 0.8, len(A_EPS_ON)))))
    styles = {0.01: "-", 0.001: "--", 0.05: ":"}
    ic = [r for r in ic_rows if r["series"] != "PP" and r["ey0"] == 1.0 and r["eth0_deg"] == -90.0]
    panels = [(rows, "settled_minus_paper", "Settled ICs $-$ 70,977", "settled"),
              (rows, "median_Ts_s", "Median $T_s$ [s]", "median_ts"),
              (rows, "p95_Ts_s", "95th pct. $T_s$ [s]", "p95_ts"),
              (rows, "ics_with_saturation", "ICs with saturation", "saturated"),
              (ic, "T_s", r"$T_s^{2\%}$ at (1.0 m, $-90^\circ$) [s]", "ts_ey1_m90"),
              (ic, "peak_alpha_applied", r"Peak $|\Delta\omega/\Delta t|$ [rad/s$^2$]", "alpha_ey1_m90")]
    for data, key, ylabel, stem in panels:
        for series in ("i", "ii"):
            fig, ax = small_axes()
            for eon in A_EPS_ON:
                for rho in A_RHO:
                    sel = sorted([r for r in data if r["series"] == series and r["eps_on"] == eon
                                  and r["rho"] == rho], key=lambda r: r["eps_off"])
                    if not sel:
                        continue
                    ax.plot([r["eps_off"] for r in sel], [r[key] for r in sel], ls=styles[rho],
                            marker="o" if rho == 0.01 else None, ms=3, lw=1.2 if rho == 0.01 else 0.8,
                            color=colors[eon])
            if key == "settled_minus_paper":
                ax.axhline(0.0, color="0.5", lw=0.6, ls=(0, (1, 2)))
            ax.set_xlabel(r"$\varepsilon_\mathrm{off}$", fontsize=8)
            ax.set_ylabel(ylabel, fontsize=8)
            ax.set_xticks(A_EPS_OFF)
            fig.tight_layout(pad=0.3)
            save_fig(fig, folder, f"a_{stem}_series_{series}")
    handles = [Line2D([], [], color=colors[e], lw=1.2, marker="o", ms=3,
                      label=rf"$\varepsilon_\mathrm{{on}}={e:g}$") for e in A_EPS_ON]
    handles += [Line2D([], [], color="0.3", ls=styles[r], lw=1.0, label=rf"$\rho={r:g}$")
                for r in (0.001, 0.01, 0.05)]
    legend_strip(folder, "a_legend", handles, width=6.0)


# ---------------------------------------------------------------------------
# b. Angular-velocity clip
# ---------------------------------------------------------------------------
B_CLIPS = (1.5, 3.0, 10.0, None)
B_ICS = ((3.0, 0.0), (3.0, -90.0), (10.0, 0.0), (10.0, -90.0))


def _clip_tag(clip):
    return "none" if clip is None else f"{clip:g}"


def item_b(args, kernel):
    folder = args.out / FOLDERS["b"]
    configs = [t3.SweepConfig(f"b_{METHOD_CODES[m]}_clip{_clip_tag(c)}", METHOD_CODES[m], LD, WN,
                              ZETA, clip=c) for m in METHODS for c in B_CLIPS]
    labels = {f"b_{METHOD_CODES[m]}_clip{_clip_tag(c)}": (m, c) for m in METHODS for c in B_CLIPS}
    res = kernel.run_grid(kernel.shrink(configs), "b_clip")
    grid_rows = []
    for name, (rec, _) in res.items():
        m, c = labels[name]
        grid_rows.append({"method": m, "clip": _clip_tag(c), **grid_stats(rec)})
    pts = kernel.run_points(configs, [(y, th) for y, th in B_ICS], "b_clip_points")
    ic_rows = []
    for name, rec in pts.items():
        m, c = labels[name]
        cfg = next(x for x in configs if x.name == name)
        for (y0, th0), r in zip(B_ICS, rec):
            tr = t3.trace(cfg, y0, th0, horizon=30.0 if args.smoke else None)
            ic_rows.append({"method": m, "clip": _clip_tag(c), "ey0": y0, "eth0_deg": th0,
                            "settled": bool(r[2] >= 0), "Ts_s": float(r[2]) if r[2] >= 0 else None,
                            "peak_omega_raw": float(r[11]), "share_clipped": float(r[3]),
                            "share_above_1p5": float(np.mean(np.abs(tr[:-1, 4]) > LIMIT)),
                            "net_turns": float(r[10]), "final_abs_ey": abs(float(r[5]))})
    gcols = {"method": "method", "clip": "clip [rad/s]", "settled": "settled",
             "settled_percent": "settled [%]", "ics_with_saturation": "ICs with saturation",
             "median_Ts_s": "median T_s [s]", "p95_Ts_s": "p95 T_s [s]",
             "max_peak_omega_raw": "max peak |omega_raw| [rad/s]",
             "unsettled_tail_saturated": "unsettled, tail saturated"}
    write_table(folder, "b_clip_grid", grid_rows, gcols, md_title="b. Clip: Test-3 settled counts",
                digits={"settled_percent": 2, "median_Ts_s": 2, "p95_Ts_s": 2, "max_peak_omega_raw": 2},
                md_note=("Full Test-3 grid (72,360 initial conditions, 120 s) for every clip value, "
                         "design point L_d = 1.0 m, (omega_n, zeta) = (1.030 rad/s, 1). "
                         "Saturation = |omega_raw| above the clip; none for the unclipped runs."))
    icols = {"method": "method", "clip": "clip [rad/s]", "ey0": "e_y(0) [m]",
             "eth0_deg": "e_theta(0) [deg]", "settled": "settled", "Ts_s": "T_s [s]",
             "peak_omega_raw": "peak |omega_raw| [rad/s]", "share_clipped": "share clipped",
             "share_above_1p5": "share |omega_raw| > 1.5", "net_turns": "net turns",
             "final_abs_ey": "|e_y| at 120 s [m]"}
    write_table(folder, "b_clip_ics", ic_rows, icols, md_title="b. Clip: four far initial conditions",
                digits={"Ts_s": 2, "peak_omega_raw": 2, "share_clipped": 3, "share_above_1p5": 3,
                        "net_turns": 1, "final_abs_ey": 3, "ey0": 1, "eth0_deg": 0},
                md_note=("Straight path of Test 3 (analytic, no end), 120 s, settling as in Test 3. "
                         "Shares over the 3,600 control steps. Net turns = total heading change / 2 pi."))
    radius_rows = sign_definite_radii()
    write_table(folder, "b_sign_definite", radius_rows,
                {"method": "method", "nonzero_beyond_m": "omega_raw != 0 for every heading beyond |e_y| [m]",
                 "above_1p5_beyond_m": "|omega_raw| > 1.5 for every heading beyond [m]",
                 "above_3_beyond_m": "|omega_raw| > 3.0 beyond [m]",
                 "above_10_beyond_m": "|omega_raw| > 10 beyond [m]"},
                md_title="b. Lateral errors beyond which the command cannot vanish or always exceeds the clip",
                digits={"nonzero_beyond_m": 3, "above_1p5_beyond_m": 3, "above_3_beyond_m": 3,
                        "above_10_beyond_m": 3},
                md_note=("Straight path, design point; min over e_theta of |omega_raw(e_y, e_theta)| on a "
                         "0.001 m x 0.05 deg grid. Beyond the first radius the command keeps one sign for every "
                         "heading, so the robot turns continuously; beyond the clip radius every heading is "
                         "clipped, so the robot drives a closed circle of radius v0 / clip and makes no progress. "
                         "PP and ECPP: the command vanishes at some heading for every e_y ('--')."))
    _b_figures(folder, configs, labels, args.smoke)
    write_command(folder, "b", args)
    return {"grid": grid_rows, "ics": ic_rows, "radii": radius_rows}


def sign_definite_radii(ld=LD, omega_n=WN, zeta=ZETA):
    """For each method, the |e_y| beyond which min over e_theta of |omega_raw|
    is positive, and beyond which it exceeds 1.5, 3 and 10 rad/s."""
    ey = np.arange(0.0, 12.0 + 1e-9, 0.001)
    th = np.radians(np.arange(-180.0, 180.0, 0.05))
    rows = []
    for m in METHODS:
        c = t3.Config("x", METHOD_CODES[m], ld, omega_n, zeta)
        lo = np.empty(len(ey))
        for k in range(0, len(ey), 500):
            raw = t3.raw_command(ey[k:k + 500, None], th[None, :], c)
            sign_change = (raw.max(axis=1) > 0) & (raw.min(axis=1) < 0)
            lo[k:k + 500] = np.where(sign_change, 0.0, np.abs(raw).min(axis=1))
        row = {"method": m}
        for key, level in (("nonzero_beyond_m", 0.0), ("above_1p5_beyond_m", 1.5),
                           ("above_3_beyond_m", 3.0), ("above_10_beyond_m", 10.0)):
            bad = np.flatnonzero(lo <= level)
            row[key] = None if bad[-1] == len(ey) - 1 else float(ey[bad[-1] + 1])
        rows.append(row)
    return rows


def _b_figures(folder, configs, labels, smoke):
    from matplotlib.lines import Line2D
    horizon = 20.0
    y0, th0 = 3.0, -90.0
    styles = {1.5: "-", None: "--"}
    traces = {}
    for c in configs:
        m, clip = labels[c.name]
        if m in ("DPP", "ECPP") and clip in styles:
            traces[(m, clip)] = t3.trace(c, y0, th0, horizon=horizon)
    for m in ("DPP", "ECPP"):
        fig, ax = small_axes(2.35, 1.9)
        ax.axhline(0.0, color="k", lw=0.8, ls="--")
        for clip, ls in styles.items():
            a = traces[(m, clip)]
            ax.plot(a[:, 1], a[:, 2], color=COLORS[m], ls=ls, lw=1.1)
            ax.plot(a[0, 1], a[0, 2], "o", color="0.3", ms=2.5)
        ax.set_xlabel(r"$x$ [m]", fontsize=8)
        ax.set_ylabel(r"$e_y$ [m]", fontsize=8)
        ax.set_aspect("equal", adjustable="datalim")
        fig.tight_layout(pad=0.3)
        save_fig(fig, folder, f"b_trajectory_{m.lower()}_ey3_m90")
    fig, ax = small_axes(2.35, 1.75)
    for (m, clip), a in traces.items():
        ax.plot(a[:, 0], a[:, 4], color=COLORS[m], ls=styles[clip], lw=1.0)
    ax.axhline(LIMIT, color="0.5", lw=0.6, ls=":")
    ax.axhline(-LIMIT, color="0.5", lw=0.6, ls=":")
    ax.set_xlim(0, 10)
    ax.set_xlabel(r"$t$ [s]", fontsize=8)
    ax.set_ylabel(r"$\omega_\mathrm{raw}$ [rad/s]", fontsize=8)
    fig.tight_layout(pad=0.3)
    save_fig(fig, folder, "b_omega_raw_ey3_m90")
    # DPP from (10 m, -90 deg) without the clip: continuous turning with a slow drift
    dpp_free = next(c for c in configs if labels[c.name] == ("DPP", None))
    a = t3.trace(dpp_free, 10.0, -90.0, horizon=30.0 if smoke else 120.0)
    fig, ax = small_axes(2.35, 1.9)
    ax.plot(a[:, 1], a[:, 2], color=COLORS["DPP"], ls="--", lw=0.6)
    ax.plot(a[0, 1], a[0, 2], "o", color="0.3", ms=2.5)
    ax.set_xlabel(r"$x$ [m]", fontsize=8)
    ax.set_ylabel(r"$e_y$ [m]", fontsize=8)
    ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout(pad=0.3)
    save_fig(fig, folder, "b_trajectory_dpp_ey10_m90_noclip")
    handles = [Line2D([], [], color=COLORS[m], lw=1.2, label=m) for m in ("DPP", "ECPP")]
    handles += [Line2D([], [], color="0.3", ls="-", lw=1.0, label="clip 1.5 rad/s"),
                Line2D([], [], color="0.3", ls="--", lw=1.0, label="no clip"),
                Line2D([], [], color="k", ls="--", lw=0.8, label="Reference path")]
    legend_strip(folder, "b_legend", handles, width=5.5)


# ---------------------------------------------------------------------------
# c. Starts inside the arc
# ---------------------------------------------------------------------------
C_INSIDE = tuple((ey, deg) for ey in (-0.30, -2.0) for deg in (0.0, 90.0, -90.0))


def c_cases():
    """(arc, side, e_y0, e_theta0_deg).  The clockwise arc is the paper's
    (positive e_y outside); the counterclockwise arc mirrors it."""
    cases = [("cw", "inside", ey, deg) for ey, deg in C_INSIDE]
    cases += [("cw", "outside", -ey, -deg + 0.0) for ey, deg in C_INSIDE]
    cases += [("ccw", "inside (mirror)", -ey, -deg + 0.0) for ey, deg in C_INSIDE]
    return cases


def _arc(turn_key):
    return ia.ArcPath(turn=-1.0 if turn_key == "cw" else 1.0)


def projection_checks(path, arr):
    """Validity of the closest-point projection over the evaluation interval
    of one wrapper run (the interval ends when the projected arc length
    reaches the evaluation goal, also when it gets there by a jump)."""
    centre = np.array([0.0, path.turn * path.R])
    s = arr[:, 4]
    emask = (s >= 0) & (s <= path.goal)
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


def item_c(args):
    folder = args.out / FOLDERS["c"]
    ia.configure(ld=LD)
    rows, traces = [], {}
    cases = c_cases()
    if args.smoke:
        cases = cases[:1] + cases[6:7] + cases[12:13]
    for arc_key, side, ey0, deg in cases:
        path = _arc(arc_key)
        for method in METHODS:
            m, arr = run_case(path, method, WN, ZETA, ey0, deg)
            chk = projection_checks(path, arr)
            unique = chk["min_1_minus_kappa_ey"] > 0 and chk["max_ds_step_m"] < 0.2
            closest = chk["max_ey_vs_circle_m"] < 0.01
            near = chk["min_dist_centre_m"] < 0.5
            rows.append({"arc": arc_key, "side": side, "ey0": ey0, "eth0_deg": deg, "method": method,
                         **{k: m.get(k) for k in ("bar_e_y", "bar_e_theta_deg", "T_r", "T_s", "M_os",
                                                  "kappa_max", "sat_ratio", "evaluation_completed")},
                         **chk, "projection_unique": unique, "projection_is_circle_normal": closest,
                         "near_centre": near, "valid": unique and closest and not near})
            traces[(arc_key, ey0, deg, method)] = arr
    cols = {"arc": "arc", "side": "side", "ey0": "e_y(0) [m]", "eth0_deg": "e_theta(0) [deg]",
            "method": "method", "bar_e_y": "bar e_y [m]", "bar_e_theta_deg": "bar e_theta [deg]",
            "T_r": "T_r [s]", "T_s": "T_s^2% [s]", "M_os": "M_os [m]", "kappa_max": "kappa_max [1/m]",
            "sat_ratio": "sat. share", "evaluation_completed": "completed",
            "min_1_minus_kappa_ey": "min(1 - kappa_r e_y)", "min_dist_centre_m": "min dist. to centre [m]",
            "max_ds_step_m": "max ds/step [m]", "max_ey_vs_circle_m": "max |e_y - circle e_y| [m]",
            "projection_unique": "1 - kappa_r e_y > 0, no jump",
            "projection_is_circle_normal": "e_y = circle normal offset",
            "near_centre": "near centre (< 0.5 m)", "valid": "valid run",
            "min_dist_centre_run_m": "min dist. to centre, whole run [m]"}
    write_table(folder, "c_inside_arc", rows, cols, md_title="c. Starts inside the arc (R = 3.0 m)",
                digits={"bar_e_y": 3, "bar_e_theta_deg": 2, "T_r": 2, "T_s": 2, "M_os": 3,
                        "kappa_max": 2, "sat_ratio": 3, "min_1_minus_kappa_ey": 3,
                        "min_dist_centre_m": 2, "max_ey_vs_circle_m": 3, "max_ds_step_m": 3,
                        "ey0": 2, "eth0_deg": 0},
                md_note=("Test-4 arc (R = 3.0 m, 180 deg, first 135 deg evaluated), design point, 60 s cap. "
                         "cw = the paper's clockwise arc (positive e_y outside, negative inside); "
                         "ccw = the mirrored counterclockwise arc (positive e_y inside) with (e_y, e_theta) "
                         "sign-mirrored. On the cw inside, e_theta = +90 deg heads toward the path and -90 deg "
                         "toward the arc centre. Checks over the evaluation interval (up to the step at which the "
                         "projected arc length passes the goal): 1 - kappa_r e_y > 0 at every step with the "
                         "simulator's e_y and no jump of the projected arc length (> 0.2 m per step); the "
                         "simulator's e_y equal (within 0.01 m) to the normal offset to the full circle (fails when "
                         "the forward-only projection holds a point behind the robot, e.g. while a method circles, "
                         "or near the path ends); near centre = closest approach to the arc centre < 0.5 m. "
                         "Valid run = all three; the metrics of invalid runs are not comparable "
                         "(a jump across the centre ends the evaluation interval early)."))
    pair_rows = _c_pairs(rows, traces)
    pcols = {"pair": "pair", "ey0": "cw inside e_y(0) [m]", "eth0_deg": "cw inside e_theta(0) [deg]",
             "method": "method", "max_traj_dev_m": "max mirrored trajectory deviation [m]",
             "max_metric_dev": "max |metric difference|", "equivalent": "equivalent"}
    write_table(folder, "c_pairs", pair_rows, pcols, md_title="c. Which pairs are equivalent",
                digits={"max_traj_dev_m": 6, "max_metric_dev": 4, "ey0": 2, "eth0_deg": 0},
                md_note=("mirror: cw inside (e_y, e_theta) vs ccw (-e_y, -e_theta), trajectories compared "
                         "after reflecting y. sides: cw inside (e_y, e_theta) vs cw outside (-e_y, -e_theta) "
                         "(same distance and the same heading relative to the path). Metric deviation over "
                         "bar e_y, bar e_theta, T_r, T_s, M_os, kappa_max; equivalent when both are < 1e-6."))
    _c_figures(folder, traces, cases)
    write_command(folder, "c", args)
    return {"rows": rows, "pairs": pair_rows}


def _c_pairs(rows, traces):
    keys = ("bar_e_y", "bar_e_theta_deg", "T_r", "T_s", "M_os", "kappa_max")
    by = {(r["arc"], r["ey0"], r["eth0_deg"], r["method"]): r for r in rows}
    out = []
    for ey, deg in C_INSIDE:
        for method in METHODS:
            a = by.get(("cw", ey, deg, method))
            for pair, key in (("mirror", ("ccw", -ey, -deg, method)), ("sides", ("cw", -ey, -deg, method))):
                b = by.get(key)
                if a is None or b is None:
                    continue
                ta, tb = traces[("cw", ey, deg, method)], traces[(key[0], key[1], key[2], method)]
                n = min(len(ta), len(tb))
                if pair == "mirror":
                    dev = float(np.max(np.abs(ta[:n, 1:3] * [1, -1] - tb[:n, 1:3]))) + abs(len(ta) - len(tb))
                else:
                    dev = None
                mdev = 0.0
                for k in keys:
                    x, y = a.get(k), b.get(k)
                    if (x is None) != (y is None):
                        mdev = math.inf
                    elif x is not None:
                        mdev = max(mdev, abs(x - y))
                out.append({"pair": pair, "ey0": ey, "eth0_deg": deg, "method": method,
                            "max_traj_dev_m": dev, "max_metric_dev": mdev,
                            "equivalent": mdev < 1e-6 and (dev is None or dev < 1e-6)})
    return out


def _c_figures(folder, traces, cases):
    from matplotlib.lines import Line2D
    for arc_key, side, ey0, deg in cases:
        path = _arc(arc_key)
        ref = path.sample(400)
        stem = f"c_{arc_key}_ey{ey0:+.2f}_th{deg:+.0f}".replace(".", "p").replace("+", "p").replace("-", "m")
        fig, ax = small_axes(1.9, 1.9)
        full = path.control_polyline()
        ax.plot(full[:, 0], full[:, 1], color="0.6", ls="--", lw=0.6)
        ax.plot(ref[:, 0], ref[:, 1], "k--", lw=0.8)
        ax.plot(0.0, path.turn * path.R, "+", color="0.4", ms=5)
        for method in METHODS:
            arr = traces[(arc_key, ey0, deg, method)]
            arr = arr[arr[:, 0] <= 30.0 + 1e-9]
            ax.plot(arr[:, 1], arr[:, 2], color=COLORS[method], lw=0.9)
        ax.set_xlabel(r"$x$ [m]", fontsize=8)
        ax.set_ylabel(r"$y$ [m]", fontsize=8)
        ax.set_aspect("equal", adjustable="datalim")
        fig.tight_layout(pad=0.3)
        save_fig(fig, folder, stem + "_trajectory")
        fig, ax = small_axes(1.9, 1.5)
        for method in METHODS:
            arr = traces[(arc_key, ey0, deg, method)]
            ax.plot(arr[:, 0], arr[:, 5], color=COLORS[method], lw=0.9)
        ax.axhline(0, color="0.6", lw=0.6)
        ax.set_xlim(0, 20)
        ax.set_xlabel(r"$t$ [s]", fontsize=8)
        ax.set_ylabel(r"$e_y$ [m]", fontsize=8)
        fig.tight_layout(pad=0.3)
        save_fig(fig, folder, stem + "_error_y")
    handles = [Line2D([], [], color="k", ls="--", lw=0.8, label="Reference arc (evaluated)"),
               Line2D([], [], color="0.6", ls="--", lw=0.6, label="rest of the arc"),
               Line2D([], [], color="0.4", marker="+", ls="", ms=5, label="Arc centre")]
    handles += [Line2D([], [], color=COLORS[m], lw=1.2, label=m) for m in METHODS]
    legend_strip(folder, "c_legend", handles, width=7.0)


# ---------------------------------------------------------------------------
# d. Linearization error over both errors; heading gate
# ---------------------------------------------------------------------------
D_R_POINTS = (math.sqrt(0.1), math.sqrt(0.5))
D_TH_POINTS = (0.0, 30.0, -30.0, 60.0, -60.0, 90.0, -90.0)


def linearization_error(r, th_rad):
    """Relative and normalized absolute error of -(2/L)(r + sin th) against the
    exact straight-path PP curvature -(2/L)(sin th + r cos th)/(1 + r^2)
    (manuscript eq. (12)); r = e_y / L_d.  Errors are in units of 2/L_d."""
    r = np.asarray(r, dtype=float)
    th = np.asarray(th_rad, dtype=float)
    kpp = (np.sin(th) + r * np.cos(th)) / (1 + r * r)
    klin = r + np.sin(th)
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


def item_d(args, kernel):
    folder = args.out / FOLDERS["d"]
    ia.configure(ld=LD)
    # Linearization error map and table
    rr = np.linspace(0.0, 1.5, 301)
    tt = np.linspace(-180.0, 180.0, 721)
    rel, absolute, _ = linearization_error(rr[:, None], np.radians(tt)[None, :])
    lin_rows = []
    for r in D_R_POINTS:
        for th in D_TH_POINTS:
            e_rel, e_abs, kpp = linearization_error(r, math.radians(th))
            lin_rows.append({"r": r, "eth_deg": th, "rel_error_percent": 100 * float(e_rel),
                             "abs_error_norm": float(e_abs), "kappa_pp_norm": float(kpp)})
    write_table(folder, "d_linearization_error", lin_rows,
                {"r": "|e_y|/L_d", "eth_deg": "e_theta [deg]", "rel_error_percent": "relative error [%]",
                 "abs_error_norm": "|kappa_lin - kappa_PP| L_d/2", "kappa_pp_norm": "kappa_PP L_d/2"},
                md_title="d. Linearization error of the PP curvature on a straight path",
                digits={"r": 3, "eth_deg": 0, "rel_error_percent": 1, "abs_error_norm": 3,
                        "kappa_pp_norm": 3},
                md_note=("kappa_lin = -(2/L_d^2) e_y - (2/L_d) sin e_theta; kappa_PP exact (eq. (12)); "
                         "e_y > 0 (e_y < 0 with -e_theta gives the same values). Relative error = "
                         "|kappa_lin - kappa_PP| / |kappa_PP|. |e_y|/L_d = 0.316 and 0.707 are the ON and OFF "
                         "thresholds of the gate."))
    np.savez_compressed(Path(args.work) / "d_linearization_map.npz", r=rr, eth_deg=tt, rel=rel, abs=absolute)
    _d_map_figures(folder, rr, tt, rel, absolute)

    # Gate modes: Test 3 grid
    th_on, th_off = heading_gate_angles()
    modes = ("ey_only", "sigmoid")
    configs = [t3.SweepConfig(f"d_ecpp_{mode}", 3, LD, WN, ZETA, gate_mode=mode) for mode in modes]
    configs = kernel.shrink(configs)
    res = kernel.run_grid(configs, "d_heading_gate")
    grid_rows = []
    for mode, c in zip(modes, configs):
        rec = res[c.name][0]
        front, star = pp_regions(c)
        ok = rec[..., 2] >= 0
        grid_rows.append({"gate_mode": mode, **grid_stats(rec),
                          "front_settled": f"{int((front & ok).sum())}/{int(front.sum())}",
                          "star_settled": f"{int((star & ok).sum())}/{int(star.sum())}"})
    write_table(folder, "d_gate_mode_test3", grid_rows,
                {"gate_mode": "gate mode", "settled": "settled", "settled_percent": "settled [%]",
                 "ics_with_saturation": "ICs with saturation", "median_Ts_s": "median T_s [s]",
                 "p95_Ts_s": "p95 T_s [s]", "max_peak_omega_raw": "max peak |omega_raw| [rad/s]",
                 "front_settled": "settled in D_front", "star_settled": "settled in D_star"},
                md_title="d. Lateral gate (paper) vs lateral x heading gate: Test 3",
                digits={"settled_percent": 2, "median_Ts_s": 2, "p95_Ts_s": 2, "max_peak_omega_raw": 2},
                md_note=(f"Full Test-3 grid, design point. Heading gate (gate_mode 'sigmoid' of "
                         f"controllers/ecpp.py): sigma = sigma_y(eps_y) * sigma_theta(eps_theta) with "
                         f"eps_theta = |e_theta - sin e_theta| / |sin e_theta| (the relative error of "
                         f"sin e_theta ~ e_theta) and the same sigmoid and thresholds (0.10, 0.50, rho = 0.01); "
                         f"sigma_theta = 0.99 at |e_theta| = {th_on:.1f} deg and 0.01 at {th_off:.1f} deg."))
    # Gate modes: Test 1 and Test 4 metrics
    run_rows = []
    straight, arc = ia.StraightPath(), ia.ArcPath()
    cases = [("Test 1", straight, 0.15, 0.0), ("Test 4 straight", straight, 0.30, -90.0),
             ("Test 4 straight", straight, 3.0, -90.0), ("Test 4 arc", arc, 0.30, -90.0),
             ("Test 4 arc", arc, 3.0, -90.0)]
    for test, path, ey0, deg in cases:
        variants = [("PP", "PP", ia.PP_OMEGA_N, 1 / math.sqrt(2), {}),
                    ("ECPP (lateral gate)", "ECPP", WN, ZETA, {}),
                    ("ECPP (lateral x heading gate)", "ECPP", WN, ZETA, {"gate_mode": "sigmoid"})]
        for label, method, wn, zeta, opt in variants:
            m, _ = run_case(path, method, wn, zeta, ey0, deg, **opt)
            run_rows.append({"test": test, "ey0": ey0, "eth0_deg": deg, "variant": label,
                             **{k: m.get(k) for k in ("bar_e_y", "bar_e_theta_deg", "T_r", "T_s", "M_os",
                                                      "kappa_max", "sat_ratio", "peak_alpha_applied",
                                                      "sigma_min", "evaluation_completed")}})
    write_table(folder, "d_gate_mode_runs", run_rows,
                {"test": "test", "ey0": "e_y(0) [m]", "eth0_deg": "e_theta(0) [deg]", "variant": "variant",
                 "bar_e_y": "bar e_y [m]", "bar_e_theta_deg": "bar e_theta [deg]", "T_r": "T_r [s]",
                 "T_s": "T_s^2% [s]", "M_os": "M_os [m]", "kappa_max": "kappa_max [1/m]",
                 "sat_ratio": "sat. share", "peak_alpha_applied": "peak |dw/dt| [rad/s^2]",
                 "sigma_min": "min sigma", "evaluation_completed": "completed"},
                md_title="d. Lateral gate vs lateral x heading gate: Test 1 and Test 4 metrics",
                digits={"bar_e_y": 3, "bar_e_theta_deg": 2, "T_r": 2, "T_s": 2, "M_os": 4,
                        "kappa_max": 2, "sat_ratio": 3, "peak_alpha_applied": 2, "sigma_min": 3,
                        "ey0": 2, "eth0_deg": 0},
                md_note=("Design point L_d = 1.0 m, (1.030 rad/s, 1); Test 1 initial condition (0.15 m, 0 deg) "
                         "on the 8 m straight path; Test 4 on the straight path and the clockwise R = 3 m arc. "
                         "PP for reference."))
    write_command(folder, "d", args)
    return {"lin": lin_rows, "grid": grid_rows, "runs": run_rows, "heading_gate_deg": (th_on, th_off)}


def _d_map_figures(folder, rr, tt, rel, absolute):
    from matplotlib.colors import LogNorm
    for stem, data, label, norm, levels in (
            ("d_linearization_relative_error", np.clip(100 * rel, 1e-2, 1e4), "Relative error [%]",
             LogNorm(vmin=1.0, vmax=1000.0), (10.0, 50.0)),
            ("d_linearization_absolute_error", absolute, r"$|\kappa_\mathrm{lin}-\kappa_\mathrm{PP}|\,L_d/2$",
             None, (0.1, 0.5))):
        fig, ax = small_axes(3.0, 2.2)
        ax.grid(False)
        im = ax.pcolormesh(rr, tt, data.T, shading="auto", cmap="viridis", norm=norm,
                           vmin=None if norm else 0.0, vmax=None if norm else float(np.max(absolute)),
                           rasterized=True)
        cs = ax.contour(rr, tt, data.T, levels=levels, colors="white", linewidths=0.7,
                        linestyles=["--", "-"])
        ax.clabel(cs, fmt={levels[0]: f"{levels[0]:g}", levels[1]: f"{levels[1]:g}"}, fontsize=6)
        for x in D_R_POINTS:
            ax.axvline(x, color="0.85", lw=0.6, ls=":")
        ax.set_xlabel(r"$|e_y|/L_d$", fontsize=8)
        ax.set_ylabel(r"$e_\theta$ [$^\circ$]", fontsize=8)
        ax.set_yticks([-180, -90, 0, 90, 180])
        cb = fig.colorbar(im, ax=ax, pad=0.02)
        cb.set_label(label, fontsize=8)
        cb.ax.tick_params(labelsize=7)
        fig.tight_layout(pad=0.3)
        save_fig(fig, folder, stem)


# ---------------------------------------------------------------------------
# e. Entry into the region of Theorem 1
# ---------------------------------------------------------------------------
def e_settings():
    """The ECPP settings of Table 1 (Test 3) with dK_y >= 0 and dK_theta >= 0;
    the design point first."""
    out = []
    for c in t3.configurations():
        if c.method != 3:
            continue
        dky = (c.wn / V) ** 2 - 2 / c.ld ** 2
        dkth = 2 * c.zeta * c.wn / V - 2 / c.ld
        if dky >= -1e-12 and dkth >= -1e-12:
            out.append(t3.SweepConfig(c.name, 3, c.ld, c.wn, c.zeta, track=True))
    return out


def entry_counts(c, rec, lyap):
    """Counts of item e per region (D_front, D_star, outside D_star, all)."""
    front, star = pp_regions(c)
    settled = rec[..., 2] >= 0
    v0 = lyap[..., 0]
    t_entry = lyap[..., 1]
    entered = t_entry >= 0
    inside0 = v0 < C_STAR
    max_dv = lyap[..., 2]
    rise = lyap[..., 3]
    exited = lyap[..., 4] > 0
    clipped_after = lyap[..., 5] > 0
    rows = []
    for region, mask in (("D_front", front), ("D_star", star), ("outside D_star", ~star),
                         ("all", np.ones_like(star))):
        e_mask = mask & entered
        later = mask & entered & (t_entry > 0)
        rows.append({
            "setting": c.name, "ld": c.ld, "omega_n": c.wn, "zeta": c.zeta, "region": region,
            "points": int(mask.sum()), "start_inside": int((mask & inside0).sum()),
            "entered": int(e_mask.sum()), "entered_later": int(later.sum()),
            "never_entered": int((mask & ~entered).sum()),
            "settled": int((mask & settled).sum()),
            "settled_not_entered": int((mask & settled & ~entered).sum()),
            "entered_not_settled": int((e_mask & ~settled).sum()),
            "no_rise_after_entry": int((e_mask & (rise <= 1e-6)).sum()),
            "max_rise_above_entry": float(rise[e_mask].max()) if e_mask.any() else None,
            "steps_nonincreasing": int((e_mask & (max_dv <= 0)).sum()),
            "max_V_step_increase": float(max_dv[e_mask].max()) if e_mask.any() else None,
            "exited_after_entry": int((e_mask & exited).sum()),
            "clipped_after_entry": int((e_mask & clipped_after).sum()),
            "median_entry_s": float(np.median(t_entry[later])) if later.any() else None,
            "max_entry_s": float(np.max(t_entry[later])) if later.any() else None,
        })
    return rows


def curvature_difference_table(ld=LD, omega_n=WN, zeta=ZETA, eps_on=ia.EPS_ON,
                               eps_off=ia.EPS_OFF, rho=ia.GATE_P):
    """max over e_theta of |kappa_ECPP - kappa_PP| = sigma(e_y)(dK_y |e_y| + dK_theta)
    on a straight path (both gain differences nonnegative), with a brute-force
    check over e_theta and the envelope sup over |e| >= |e_y|."""
    dky = (omega_n / V) ** 2 - 2 / ld ** 2
    dkth = 2 * zeta * omega_n / V - 2 / ld
    th = np.radians(np.linspace(-180, 180, 3601))
    fine = np.linspace(0, 10, 100001)
    env_all = np.asarray(t3.gate(fine, ld, eps_on, eps_off, rho)) * (abs(dky) * fine + abs(dkth))
    values = [0.0, 0.1, 0.2, 0.3, math.sqrt(0.1) * ld, 0.4, 0.5, 0.6, math.sqrt(0.5) * ld, 0.8, 0.9,
              1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 5.0, 10.0]
    rows = []
    for e in values:
        sig = float(t3.gate(e, ld, eps_on, eps_off, rho))
        closed = sig * (abs(dky) * e + abs(dkth))
        brute = float(np.max(np.abs(sig * (dky * e + dkth * np.sin(th)))))
        env = max(closed, float(env_all[fine >= e].max()))
        rows.append({"abs_ey_m": e, "sigma": sig, "max_dkappa": closed, "max_dkappa_bruteforce": brute,
                     "max_domega": V * closed, "sup_dkappa_beyond": env, "sup_domega_beyond": V * env})
    k = int(np.argmax(env_all))
    return rows, {"dK_y": dky, "dK_theta": dkth, "peak_dkappa": float(env_all[k]),
                  "peak_at_abs_ey_m": float(fine[k]), "peak_domega": V * float(env_all[k])}


def item_e(args, kernel):
    folder = args.out / FOLDERS["e"]
    configs = kernel.shrink(e_settings())
    res = kernel.run_grid(configs, "e_entry")
    rows = []
    for c in configs:
        rec, lyap = res[c.name]
        rows.extend(entry_counts(c, rec, lyap))
    cols = {"setting": "setting", "ld": "L_d [m]", "omega_n": "omega_n", "zeta": "zeta",
            "region": "region", "points": "ICs", "start_inside": "start in Omega",
            "entered": "entered Omega", "entered_later": "entered after t=0",
            "never_entered": "never entered", "settled": "settled",
            "entered_not_settled": "entered, not settled", "settled_not_entered": "settled, never entered",
            "no_rise_after_entry": "V <= V(entry) + 1e-6 after entry",
            "max_rise_above_entry": "max of V - V(entry) after entry",
            "steps_nonincreasing": "every step dV <= 0",
            "max_V_step_increase": "max single-step dV", "exited_after_entry": "left Omega after entry",
            "clipped_after_entry": "clipped after entry", "median_entry_s": "median entry time [s]",
            "max_entry_s": "max entry time [s]"}
    design = configs[0].name
    write_table(folder, "e_entry_counts", rows, cols, md_title="e. Entry into Omega_c of Theorem 1",
                md_rows=[r for r in rows if r["setting"] == design],
                digits={"ld": 1, "omega_n": 3, "zeta": 3, "max_V_step_increase": "e",
                        "max_rise_above_entry": "e", "median_entry_s": 2, "max_entry_s": 2},
                md_note=("Omega = {V < 1 + ln 2} (the union of Omega_c over c < 1 + ln 2; the sublevel set is "
                         "connected for e_theta wrapped to [-pi, pi) because V increases with |e_y| and |e_theta|). "
                         "V of eq. (25) along each 30 Hz trajectory of the Test-3 kernel (exact ZOH update, "
                         "1.5 rad/s clip, 120 s). D_front: |eta| < 90 deg; D_star: |eta| < 160.53 deg (contains "
                         "D_front); eta = e_theta + atan(e_y/L_d). 'V <= V(entry) + 1e-6': V never rises above its "
                         "value at the entry step (single steps of the 30 Hz sample-and-hold can raise V by "
                         "O(dt^2) after it has decreased; Theorem 1 is in continuous time). Markdown: design "
                         "point (full grid); the CSV has every setting."))
    others = [r for r in rows if r["setting"] != design and r["region"] in ("D_front", "D_star", "all")]
    write_table(folder, "e_entry_counts_other_settings", others, cols,
                md_title="e. Entry into Omega_c: the other Table-1 settings with dK_y, dK_theta >= 0",
                digits={"ld": 1, "omega_n": 3, "zeta": 3, "max_V_step_increase": "e",
                        "max_rise_above_entry": "e", "median_entry_s": 2, "max_entry_s": 2},
                md_note="Full Test-3 grid for every setting (the kernel runs one setting in about a second).")
    dk_rows, dk_peak = curvature_difference_table()
    write_table(folder, "e_curvature_difference", dk_rows,
                {"abs_ey_m": "|e_y| [m]", "sigma": "sigma", "max_dkappa": "max_theta |kappa_ECPP - kappa_PP| [1/m]",
                 "max_dkappa_bruteforce": "brute force [1/m]", "max_domega": "x v0 [rad/s]",
                 "sup_dkappa_beyond": "sup over |e| >= |e_y| [1/m]",
                 "sup_domega_beyond": "sup x v0 [rad/s]"},
                md_title="e. ECPP minus PP curvature command at the design point",
                digits={"abs_ey_m": 3, "sigma": "e", "max_dkappa": "e", "max_dkappa_bruteforce": "e",
                        "max_domega": "e", "sup_dkappa_beyond": "e", "sup_domega_beyond": "e"},
                md_note=(f"Straight path, L_d = 1.0 m, (1.030 rad/s, 1): dK_y = {dk_peak['dK_y']:.4f} 1/m^2, "
                         f"dK_theta = {dk_peak['dK_theta']:.4f} 1/m. Closed form sigma(e_y)(dK_y |e_y| + dK_theta). "
                         f"Largest difference {dk_peak['peak_dkappa']:.4f} 1/m ({dk_peak['peak_domega']:.4f} rad/s) "
                         f"at |e_y| = {dk_peak['peak_at_abs_ey_m']:.3f} m."))
    _e_figures(folder, configs[0], res[configs[0].name])
    write_command(folder, "e", args)
    return {"rows": rows, "dk": dk_rows, "dk_peak": dk_peak}


def _e_figures(folder, c, result):
    from matplotlib.lines import Line2D
    rec, lyap = result
    ey, th = grid_axes(c)
    settle = rec[..., 2].astype(float)
    t_entry = lyap[..., 1].astype(float)
    front, star = pp_regions(c)
    # Omega boundary on a fine grid
    fy = np.linspace(ey[0], ey[-1], 801)
    ft = np.linspace(-180, 180, 721)
    vv = t3.lyapunov(fy[:, None], np.radians(ft)[None, :], c)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(t3.UNSETTLED_COLOR)
    for stem, data, label, xlim in (("e_settle_map_overlay", settle, "Settling time $T_s$ [s]", None),
                                    ("e_settle_map_overlay_zoom", settle, "Settling time $T_s$ [s]", (-4, 4)),
                                    ("e_entry_time_map", t_entry, r"Entry time into $\Omega$ [s]", None)):
        fig, ax = small_axes(3.3, 2.45)
        ax.grid(False)
        masked = np.ma.masked_less(data, 0.0).T
        extent = [ey[0] - c.dy / 2, ey[-1] + c.dy / 2, th[0] - c.dth / 2, th[-1] + c.dth / 2]
        vmax = c.horizon if "settle" in stem else max(1.0, float(np.nanmax(data)))
        im = ax.imshow(masked, origin="lower", extent=extent, aspect="auto", cmap=cmap, vmin=0.0,
                       vmax=vmax, interpolation="nearest")
        for x, y in t3.boundary_curves(ey, c.ld, 90.0):
            ax.plot(x, y, color="white", ls="--", lw=0.9)
        for x, y in t3.boundary_curves(ey, c.ld, t3.ETA_STAR_DEG):
            ax.plot(x, y, color="white", ls=":", lw=1.2)
        ax.contour(fy, ft, vv.T, levels=[C_STAR], colors="#d62728", linewidths=1.1)
        if xlim:
            ax.set_xlim(*xlim)
        ax.set_yticks([-180, -90, 0, 90, 180])
        ax.set_xlabel("$e_y(0)$ [m]", fontsize=8)
        ax.set_ylabel(r"$e_\theta(0)$ [$^\circ$]", fontsize=8)
        cb = fig.colorbar(im, ax=ax, pad=0.02)
        cb.set_label(label, fontsize=8)
        cb.ax.tick_params(labelsize=7)
        fig.tight_layout(pad=0.3)
        save_fig(fig, folder, stem)
    handles = [Line2D([], [], color="#d62728", lw=1.1, label=r"$\partial\Omega$, $V=1+\ln 2$"),
               Line2D([], [], color="0.2", ls="--", lw=0.9, label=r"$\partial\mathcal{D}_\mathrm{front}$"),
               Line2D([], [], color="0.2", ls=":", lw=1.2, label=r"$\partial\mathcal{D}_\star$"),
               Line2D([], [], color=t3.UNSETTLED_COLOR, marker="s", ls="", ms=6,
                      label="not settled (entry map: not entered) in 120 s")]
    legend_strip(folder, "e_legend", handles, width=6.5)
    # entry-time histogram (initial conditions that start outside Omega)
    later = t_entry > 0
    fig, ax = small_axes(3.0, 1.9)
    bins = np.arange(0, c.horizon + 2, 2.0)
    for mask, color, label in ((front, "#1f77b4", r"$\mathcal{D}_\mathrm{front}$"),
                               (star & ~front, "#ff7f0e", r"$\mathcal{D}_\star\setminus\mathcal{D}_\mathrm{front}$"),
                               (~star, "#7f7f7f", r"outside $\mathcal{D}_\star$")):
        ax.hist(t_entry[mask & later], bins=bins, histtype="step", color=color, lw=1.1, label=label)
    ax.set_yscale("log")
    ax.set_xlabel(r"Entry time into $\Omega$ [s]", fontsize=8)
    ax.set_ylabel("Initial conditions", fontsize=8)
    ax.legend(fontsize=6.5, frameon=False)
    fig.tight_layout(pad=0.3)
    save_fig(fig, folder, "e_entry_time_histogram")


# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(prog="ecpp-paper review", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("item", choices=("a", "b", "c", "d", "e", "all"))
    ap.add_argument("--out", type=Path, required=True, help="output folder (item subfolders)")
    ap.add_argument("--work", type=Path, default=None, help="raw kernel outputs (default OUT/_work)")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--smoke", action="store_true", help="tiny grids and runs (tests only)")
    args = ap.parse_args(argv)
    args.out = args.out.resolve()
    args.work = (args.work or args.out / "_work").resolve()
    kernel = None
    items = ("a", "b", "c", "d", "e") if args.item == "all" else (args.item,)
    results = {}
    for item in items:
        t0 = time.time()
        if item in ("a", "b", "d", "e") and kernel is None:
            kernel = Kernel(args.work, args.threads, args.smoke)
        if item == "a":
            results[item] = item_a(args, kernel)
        elif item == "b":
            results[item] = item_b(args, kernel)
        elif item == "c":
            results[item] = item_c(args)
        elif item == "d":
            results[item] = item_d(args, kernel)
        else:
            results[item] = item_e(args, kernel)
        print(f"[{item}] done in {time.time() - t0:.1f} s -> {args.out / FOLDERS[item]}", flush=True)
    return results


if __name__ == "__main__":
    main()
