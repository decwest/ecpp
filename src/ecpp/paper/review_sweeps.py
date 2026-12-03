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
f  bounded nonlinear baselines (saturated / tanh lateral term without a
   gate) and curvature-based speed regulation for every method (R2-12)
g  path curvature: arcs R = 1-10 m and curvature steps; realized
   (omega_n, zeta) against the constant-curvature linearization (R2-5)
h  control period and actuation lag (dead time + first-order lag) against
   the phase-margin estimate of the linearized loop (R2-10)
i  constant speeds other than v0 with the gains of v0, and the plugin's
   gain rule v_g = |v| + eps_v (R2-9)

Grids: the Test-3 sweeps use the paper's full grid (e_y(0) in [-10, 10] m,
0.1 m steps; e_theta(0) in [-180, 179] deg, 1 deg steps; 120 s) through the
C++ kernel of Test 3, which runs one configuration in about a second.  The
runs at single initial conditions use the paper's Test-1/Test-4 wrapper
(:func:`ecpp.paper.ieee_access.run_metrics`) and its metrics.

Usage::

    python -m ecpp.paper review {a,b,c,d,e,f,g,h,i,all} --out DIR [--work DIR] [--threads N]

Tables (CSV and Markdown), figures (PDF and PNG, one file per panel) and the
regenerating command go to ``DIR/<item folder>/``; raw kernel outputs go to
``--work`` (default ``DIR/_work``).  ``--smoke`` shrinks every grid and run
for the tests.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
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

from concurrent.futures import ProcessPoolExecutor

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
METHOD_CODES = {"PP": 0, "DPP": 1, "ECPP w/o gate": 2, "ECPP": 3}
COLORS = ia.METHOD_COLORS
C_STAR = t3.C_STAR
PAPER_SETTLED_ECPP = 70977         # Table 3, ECPP at the design point
PAPER_SETTLED_PP = 70897           # Table 3, PP at L_d = 1 m

FOLDERS = {"a": "a_gate", "b": "b_clip", "c": "c_inside_arc",
           "d": "d_heading_gate", "e": "e_entry", "f": "f_bounded",
           "g": "g_curvature", "h": "h_delay", "i": "i_speed"}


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
        # Recompile when the kernel source changed since the binary in the work
        # folder was built (a stale binary would ignore newer trailing columns).
        digest = hashlib.sha256(Path(str(t3.KERNEL_SOURCE)).read_bytes()).hexdigest()
        stamp = self.work / "phase_plane_kernel.sha256"
        if not self.exe.exists() or not stamp.exists() or stamp.read_text().strip() != digest:
            t3.compile_kernel(self.exe)
            stamp.write_text(digest + "\n")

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
            rate = np.abs(np.diff(w)) / options.get("control_period", DT)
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
# Helpers of items f-i: parallel wrapper runs, second-order fits, crossings
# ---------------------------------------------------------------------------
ZC_DEADBAND = 0.001   # m, dead band of the path-crossing count (Test-2 rule)


def path_crossings(e, deadband=ZC_DEADBAND):
    """Sign reversals of e, ignoring samples with |e| <= deadband."""
    e = np.asarray(e, dtype=float)
    s = np.sign(e[np.abs(e) > deadband])
    return int(np.count_nonzero(np.diff(s))) if len(s) > 1 else 0


def so_response(x, e0, de0, wn, z):
    """Solution of e'' + 2 z wn e' + wn^2 e = 0 with e(0) = e0, e'(0) = de0,
    written so that it is smooth and accurate across z = 1."""
    x = np.asarray(x, dtype=float)
    s = z * wn
    d2 = wn * wn * (z * z - 1.0)
    d = math.sqrt(abs(d2))
    xmax = float(np.max(np.abs(x))) if x.size else 0.0
    if d2 < 0.0:
        decay = np.exp(-s * x)
        c, sn = decay * np.cos(d * x), decay * x * np.sinc(d * x / math.pi)
    elif d * xmax < 1e-3:
        decay = np.exp(-s * x)
        a2 = (d * x) ** 2
        c, sn = decay * (1.0 + a2 / 2.0), decay * x * (1.0 + a2 / 6.0)
    else:
        p, q = np.exp((d - s) * x), np.exp(-(d + s) * x)
        c, sn = 0.5 * (p + q), (p - q) / (2.0 * d)
    return e0 * c + (de0 + s * e0) * sn


def fit_second_order(x, e, e0, de0, wn0, z0, iters=200, free_rate=False):
    """Least-squares fit of (wn, z) of :func:`so_response` to samples e(x)
    with the initial value e0 fixed (Levenberg-Marquardt on log wn, log z).
    The initial slope is de0, or a third fitted parameter (starting at de0)
    with ``free_rate=True``.  Returns (wn, z, RMS residual / |e0|)."""
    x = np.asarray(x, dtype=float)
    e = np.asarray(e, dtype=float)
    scale = abs(e0) * wn0

    def res(p):
        rate = de0 + (p[2] * scale if free_rate else 0.0)
        return so_response(x, e0, rate, math.exp(p[0]), math.exp(p[1])) - e

    n = 3 if free_rate else 2
    p = np.array([math.log(wn0), math.log(z0), 0.0][:n])
    r = res(p)
    cost = float(r @ r)
    lam = 1e-3
    for _ in range(iters):
        jac = np.empty((len(x), n))
        for k in range(n):
            dp = np.zeros(n)
            dp[k] = 1e-6
            jac[:, k] = (res(p + dp) - res(p - dp)) / 2e-6
        a = jac.T @ jac
        g = jac.T @ r
        improved = False
        while lam < 1e12:
            step = np.linalg.solve(a + lam * np.diag(np.diag(a) + 1e-15), -g)
            r_new = res(p + step)
            c_new = float(r_new @ r_new)
            if c_new < cost:
                p, r, cost, improved = p + step, r_new, c_new, True
                lam = max(lam / 3.0, 1e-12)
                break
            lam *= 4.0
        if not improved or float(np.max(np.abs(step))) < 1e-10:
            break
    return math.exp(p[0]), math.exp(p[1]), math.sqrt(cost / max(len(x), 1)) / abs(e0)


def _pmap(fn, items, threads):
    items = list(items)
    if threads <= 1 or len(items) <= 1:
        return [fn(x) for x in items]
    with ProcessPoolExecutor(max_workers=min(threads, len(items))) as ex:
        return list(ex.map(fn, items, chunksize=max(1, len(items) // (8 * threads))))


def _run_job(job):
    """One wrapper run (worker process).  ``job`` holds path, method, omega_n,
    zeta, ey0, eth0_deg, ld, options, and optionally ``fit`` (list of
    (axis, window, wn0, z0)) and ``keep`` (return the rows)."""
    ia.configure(ld=job["ld"])
    path = job["path"]
    options = dict(job.get("options", {}))
    m, arr = run_case(path, job["method"], job["omega_n"], job["zeta"], job["ey0"],
                      job["eth0_deg"], **options)
    s = arr[:, 4]
    emask = (s >= 0.0) & (s <= path.goal)
    m["zero_crossings"] = path_crossings(arr[emask, 5])
    m["max_abs_ey_run"] = float(np.max(np.abs(arr[:, 5])))
    m["n_steps"] = int(len(arr))
    speed = options.get("speed", V)
    if options.get("speed_regulation"):
        kap = arr[:, 7]
        v = np.where(np.abs(kap) > 1e-12, np.minimum(speed, np.abs(arr[:, 8]) / np.maximum(np.abs(kap), 1e-300)), speed)
        m["min_speed"] = float(v[emask].min()) if emask.any() else None
    else:
        m["min_speed"] = float(speed)
    for axis, window, wn0, z0, *free in job.get("fit", ()):
        x = arr[:, 0] if axis == "t" else arr[:, 4] - arr[0, 4]
        sel = emask & (x <= window)
        de0 = (speed if axis == "t" else 1.0) * math.sin(math.radians(job["eth0_deg"]))
        try:
            wn, z, rms = fit_second_order(x[sel], arr[sel, 5], job["ey0"], de0, wn0, z0,
                                          free_rate=bool(free and free[0]))
        except (np.linalg.LinAlgError, OverflowError, ValueError):
            wn = z = rms = None
        m[f"fit_{axis}_omega_n"], m[f"fit_{axis}_zeta"], m[f"fit_{axis}_rms_rel"] = wn, z, rms
    return m, (arr if job.get("keep") else None)


def _job(path, method, omega_n, zeta, ey0, deg, ld=LD, keep=False, fit=(), **options):
    return {"path": path, "method": method, "omega_n": omega_n, "zeta": zeta, "ey0": ey0,
            "eth0_deg": deg, "ld": ld, "options": options, "keep": keep, "fit": list(fit)}


def _pp_design(ld):
    return math.sqrt(2.0) * V / ld, 1.0 / math.sqrt(2.0)


# ---------------------------------------------------------------------------
# f. Bounded nonlinear baselines and speed regulation
# ---------------------------------------------------------------------------
F_EBARS = (math.sqrt(ia.EPS_ON) * LD, math.sqrt(ia.EPS_OFF) * LD)   # 0.316 m, 0.707 m
F_VARIANTS = (  # label, wrapper method, kernel method, ebar
    ("PP", "PP", 0, 0.0),
    ("DPP", "DPP", 1, 0.0),
    ("ECPP w/o gate", "ECPP w/o gate", 2, 0.0),
    ("ECPP sat 0.316", "ECPP sat", 4, F_EBARS[0]),
    ("ECPP sat 0.707", "ECPP sat", 4, F_EBARS[1]),
    ("ECPP tanh 0.316", "ECPP tanh", 5, F_EBARS[0]),
    ("ECPP tanh 0.707", "ECPP tanh", 5, F_EBARS[1]),
    ("ECPP", "ECPP", 3, 0.0),
)
F_STYLE = {"PP": (COLORS["PP"], "-"), "DPP": (COLORS["DPP"], "-"),
           "ECPP w/o gate": (COLORS["ECPP w/o gate"], "-"),
           "ECPP sat 0.316": ("#ff7f0e", "--"), "ECPP sat 0.707": ("#8c564b", "--"),
           "ECPP tanh 0.316": ("#ff7f0e", ":"), "ECPP tanh 0.707": ("#8c564b", ":"),
           "ECPP": (COLORS["ECPP"], "-")}
F_ICS = ((0.15, 0.0), (0.30, 0.0), (0.30, -90.0), (1.0, -90.0), (3.0, 0.0), (3.0, -90.0))
F_PANEL_ICS = ((3.0, -90.0), (0.30, -90.0))
F_HORIZON = 120.0
F_OTHER_GAINS = ((WN, 1.0 / math.sqrt(2.0)), (math.sqrt(2.0), 1.0), (math.sqrt(2.0), 1.0 / math.sqrt(2.0)))
F_KINDS = {"PP": "pp", "DPP": "dpp", "ECPP w/o gate": "ungated", "ECPP": "gate",
           "ECPP sat": "hard", "ECPP tanh": "tanh"}


def _tag(label):
    return label.lower().replace(" w/o gate", "_ungated").replace(" ", "_").replace(".", "p")


def f_kernel_configs():
    out = []
    for label, _, code, ebar in F_VARIANTS:
        for reg in (False, True):
            name = f"f_{_tag(label)}_{'reg' if reg else 'noreg'}"
            out.append((label, reg, t3.SweepConfig(name, code, LD, WN, ZETA, ebar=ebar, speed_reg=reg)))
    return out


def command_envelope(kind, r, omega_n, zeta, ebar=None, ld=LD, v=V):
    """Straight path, r = |e_y| / L_d >= 0: max over e_theta of |omega_raw|
    (``full``) and |omega_raw(e_y, 0)| (``axis``).  With
    L_d kappa = -(alpha cos e_theta + beta sin e_theta + gamma), the maximum
    over e_theta is sqrt(alpha^2 + beta^2) + |gamma| (theory report T2)."""
    r = np.asarray(r, dtype=float)
    ky, kth = (omega_n / v) ** 2, 2.0 * zeta * omega_n / v
    a = (ky - 2.0 / ld ** 2) * ld ** 2
    b = (kth - 2.0 / ld) * ld
    y = r * ld
    if kind == "dpp":
        return v * (ky * y + kth), v * ky * y
    if kind == "pp":
        sig_th, gam = 0.0, 0.0 * r
    elif kind == "gate":
        sig = np.asarray(t3.gate(y, ld), dtype=float)
        sig_th, gam = sig, sig * a * r
    elif kind == "ungated":
        sig_th, gam = 1.0, a * r
    elif kind == "hard":
        sig_th, gam = 1.0, a * np.clip(y, -ebar, ebar) / ld
    elif kind == "tanh":
        sig_th, gam = 1.0, a * ebar * np.tanh(y / ebar) / ld
    else:
        raise ValueError(kind)
    alpha = 2.0 * r / (1.0 + r * r)
    beta = 2.0 / (1.0 + r * r) + sig_th * b
    return (v / ld) * (np.hypot(alpha, beta) + np.abs(gam)), (v / ld) * np.abs(alpha + gam)


def command_sups(kind, omega_n, zeta, ebar=None, ld=LD, v=V):
    """(sup over all states, sup on e_theta = 0, limit for |e_y| -> infinity)
    of |omega_raw| on a straight path; the far-field value is the max over
    e_theta as |e_y| -> infinity."""
    ky, kth = (omega_n / v) ** 2, 2.0 * zeta * omega_n / v
    dky, dkth = ky - 2.0 / ld ** 2, kth - 2.0 / ld
    if kind in ("dpp", "ungated"):
        return math.inf, math.inf, math.inf
    r = np.linspace(0.0, 30.0, 30001)
    full, axis = command_envelope(kind, r, omega_n, zeta, ebar, ld, v)
    far = {"pp": 0.0, "gate": 0.0}.get(kind)
    if far is None:
        far = v * (abs(dkth) + abs(dky) * ebar)
    far_axis = 0.0 if kind in ("pp", "gate") else v * abs(dky) * ebar
    return max(float(full.max()), far), max(float(axis.max()), far_axis), far


def _largest_omega_n(fn, grid, vals, limit=LIMIT):
    """Largest omega_n below the first crossing of fn(omega_n) > limit, from
    values ``vals`` on ``grid`` refined by bisection (None if the first grid
    value already exceeds the limit, inf if none does)."""
    bad = [k for k, val in enumerate(vals) if val > limit]
    if not bad:
        return math.inf
    if bad[0] == 0:
        return None
    a, b = grid[bad[0] - 1], grid[bad[0]]
    for _ in range(30):
        mid = 0.5 * (a + b)
        if fn(mid) > limit:
            b = mid
        else:
            a = mid
    return float(a)


def bounded_limit_rows(zetas=(ZETA, 1.0 / math.sqrt(2.0))):
    """Command bounds and the largest omega_n within 1.5 rad/s per variant."""
    rows = []
    for label, method, _, ebar in F_VARIANTS:
        kind = F_KINDS[method]
        for zeta in zetas:
            if kind == "pp":
                wn_pp, _ = _pp_design(LD)
                sups = command_sups("pp", wn_pp, 1 / math.sqrt(2.0))
                rows.append({"variant": label, "zeta": None, "ebar": None, "sup_all": sups[0],
                             "sup_axis": sups[1], "far": sups[2], "wn_all": None, "wn_axis": None,
                             "wn_far": None, "wn_balance": None, "wn_ref_eq32": None,
                             "far_heading_deg": -90.0, "far_approach_speed": V})
                break
            sups = command_sups(kind, WN, zeta, ebar)
            row = {"variant": label, "zeta": zeta, "ebar": ebar or None, "sup_all": sups[0],
                   "sup_axis": sups[1], "far": sups[2]}
            grid = np.arange(0.2, 4.0 + 1e-12, 0.01)
            table = [command_sups(kind, w, zeta, ebar) for w in grid]
            for key, idx in (("wn_all", 0), ("wn_axis", 1), ("wn_far", 2)):
                row[key] = _largest_omega_n(lambda w, i=idx: command_sups(kind, w, zeta, ebar)[i],
                                            grid, [t[idx] for t in table])
            row["wn_ref_eq32"] = (math.sqrt(V * LIMIT / ebar) if ebar else
                                  (WN if kind == "gate" else None))
            if kind in ("hard", "tanh"):
                # largest omega_n with dK_y e <= dK_theta (a far-field heading with kappa = 0 exists)
                # scanned upward from the PP-equivalent omega_n, where both gain differences vanish
                bal = lambda w: ((w / V) ** 2 - 2 / LD ** 2) * ebar - (2 * zeta * w / V - 2 / LD) + LIMIT
                bgrid = np.arange(math.sqrt(2.0) * V / LD, 4.0 + 1e-12, 0.01)
                row["wn_balance"] = _largest_omega_n(bal, bgrid, [bal(w) for w in bgrid])
            else:
                row["wn_balance"] = math.inf if kind == "gate" else None
            dky = (WN / V) ** 2 - 2 / LD ** 2
            dkth = 2 * zeta * WN / V - 2 / LD
            if kind in ("hard", "tanh"):
                q = dky * ebar / dkth
                row["far_heading_deg"] = -math.degrees(math.asin(q)) if abs(q) <= 1 else None
                row["far_approach_speed"] = V * abs(q) if abs(q) <= 1 else 0.0
            elif kind == "gate":
                row["far_heading_deg"], row["far_approach_speed"] = -90.0, V
            else:
                row["far_heading_deg"], row["far_approach_speed"] = None, 0.0
            rows.append(row)
    return rows


def item_f(args, kernel):
    folder = args.out / FOLDERS["f"]
    ia.configure(ld=LD)
    t0 = time.time()
    # Test-3 grid, every variant with and without speed regulation
    labelled = f_kernel_configs()
    configs = kernel.shrink([c for _, _, c in labelled])
    res = kernel.run_grid(configs, "f_bounded")
    grid_rows = []
    for (label, reg, _), c in zip(labelled, configs):
        rec = res[c.name][0]
        st = grid_stats(rec)
        min_speed = min(V, LIMIT * V / st["max_peak_omega_raw"]) if reg else V
        grid_rows.append({"variant": label, "speed_regulation": reg, **st, "min_speed": min_speed})
    # the same variants (no speed regulation) at three other Table-1 gain settings
    other = []
    for wn, zeta in F_OTHER_GAINS:
        for label, _, code, ebar in F_VARIANTS:
            name = f"f_{_tag(label)}_w{wn:.3f}_z{zeta:.3f}".replace(".", "p")
            other.append((label, wn, zeta, t3.SweepConfig(name, code, LD, wn, zeta, ebar=ebar)))
    oconfigs = kernel.shrink([c for *_, c in other])
    ores = kernel.run_grid(oconfigs, "f_bounded_other_gains")
    other_rows = []
    for (label, wn, zeta, _), c in zip(other, oconfigs):
        other_rows.append({"variant": label, "omega_n": None if label == "PP" else wn,
                           "zeta": None if label == "PP" else zeta, **grid_stats(ores[c.name][0])})
    print(f"[f] grid: {len(configs) + len(oconfigs)} settings in {time.time() - t0:.1f} s", flush=True)

    # Single starts through the paper wrapper (straight path of Test 4)
    path = ia.StraightPath()
    ics = F_ICS[2:3] + F_ICS[5:6] if args.smoke else F_ICS
    horizon = 20.0 if args.smoke else F_HORIZON
    jobs, keys = [], []
    for label, method, _, ebar in F_VARIANTS:
        wn, z = _pp_design(LD) if method == "PP" else (WN, ZETA)
        for reg in (False, True):
            for ey0, deg in ics:
                opts = {"horizon": horizon, "speed_regulation": reg}
                if ebar:
                    opts["bound_ebar"] = ebar
                jobs.append(_job(path, method, wn, z, ey0, deg, keep=True, **opts))
                keys.append((label, reg, ey0, deg))
    out = dict(zip(keys, _pmap(_run_job, jobs, args.threads)))
    ic_rows = []
    for (label, reg, ey0, deg), (m, arr) in out.items():
        ref = out[("ECPP", reg, ey0, deg)][1]
        n = min(len(arr), len(ref))
        s = arr[:n, 4]
        mask = (s >= 0) & (s <= path.goal) & (ref[:n, 4] <= path.goal)
        dev = float(np.max(np.abs(arr[:n, 5][mask] - ref[:n, 5][mask]))) if mask.any() else None
        ic_rows.append({"variant": label, "speed_regulation": reg, "ey0": ey0, "eth0_deg": deg,
                        **{k: m.get(k) for k in ("T_r", "T_s", "M_os", "omega_raw_max", "omega_cmd_max",
                                                 "T_eval", "sat_ratio", "min_speed", "zero_crossings",
                                                 "evaluation_completed", "bar_e_y")},
                        "max_dev_from_ecpp": dev})
    print(f"[f] single starts: {len(jobs)} runs", flush=True)

    limit_rows = bounded_limit_rows()

    gcols = {"variant": "method", "speed_regulation": "speed regulation", "settled": "settled",
             "settled_percent": "settled [%]", "ics_with_saturation": "ICs with |omega_raw| > 1.5",
             "median_Ts_s": "median T_s [s]", "p95_Ts_s": "p95 T_s [s]",
             "max_peak_omega_raw": "max peak |omega_raw| [rad/s]", "min_speed": "min speed [m/s]",
             "unsettled_tail_saturated": "unsettled, tail at the limit"}
    write_table(folder, "f_bounded_grid", grid_rows, gcols,
                md_title="f. Bounded baselines and speed regulation: Test-3 grid",
                digits={"settled_percent": 2, "median_Ts_s": 2, "p95_Ts_s": 2, "max_peak_omega_raw": 2,
                        "min_speed": 3},
                md_note=("Full Test-3 grid (72,360 initial conditions, analytic straight path, 120 s, settling "
                         "|e_y| <= 0.02 m and |e_theta| <= 1 deg held >= 5 s), design point L_d = 1.0 m, "
                         "(1.030 rad/s, 1), gains at v0 = 0.5 m/s. ECPP sat / tanh e: kappa = kappa_PP - dK_y s(e_y) "
                         "- dK_theta sin e_theta without a gate, s = clamp(e_y, -e, e) or e tanh(e_y/e), "
                         "e = L_d sqrt(eps_on) = 0.316 m or L_d sqrt(eps_off) = 0.707 m. Without speed "
                         "regulation the angular velocity is clipped at 1.5 rad/s (the paper); with it the "
                         "speed is v = min(v0, 1.5/|kappa|) and the commanded curvature is realized exactly. "
                         "|omega_raw| = v0 |kappa| (demand at the nominal speed); with speed regulation the "
                         "ICs counted in that column are those at which the speed was lowered. Min speed = "
                         "1.5 v0 / max peak (regulated runs)."))
    ocols = {"variant": "method", "omega_n": "omega_n [rad/s]", "zeta": "zeta", "settled": "settled",
             "settled_percent": "settled [%]", "ics_with_saturation": "ICs with |omega_raw| > 1.5",
             "median_Ts_s": "median T_s [s]", "p95_Ts_s": "p95 T_s [s]",
             "max_peak_omega_raw": "max peak |omega_raw| [rad/s]",
             "unsettled_tail_saturated": "unsettled, tail at the limit"}
    write_table(folder, "f_bounded_grid_other_gains", other_rows, ocols,
                md_title="f. Bounded baselines at other gain settings: Test-3 grid (no speed regulation)",
                digits={"omega_n": 3, "zeta": 3, "settled_percent": 2, "median_Ts_s": 2, "p95_Ts_s": 2,
                        "max_peak_omega_raw": 2},
                md_note=("As f_bounded_grid (full grid, 120 s, clip 1.5 rad/s), at the Table-1 settings (1.030, "
                         "1/sqrt 2), (1.414, 1) and (1.414, 1/sqrt 2) with L_d = 1.0 m; the bounds e stay 0.316 / "
                         "0.707 m. PP repeated for reference (gain-free)."))
    icols = {"variant": "method", "speed_regulation": "speed regulation", "ey0": "e_y(0) [m]",
             "eth0_deg": "e_theta(0) [deg]", "T_r": "T_r [s]", "T_s": "T_s^2% [s]", "M_os": "M_os [m]",
             "omega_raw_max": "peak |omega_raw| [rad/s]", "T_eval": "travel time [s]",
             "sat_ratio": "share at the limit", "min_speed": "min speed [m/s]",
             "zero_crossings": "path crossings", "max_dev_from_ecpp": "max |e_y - e_y,ECPP| [m]",
             "evaluation_completed": "completed"}
    md_rows = sorted(ic_rows, key=lambda r: (r["speed_regulation"], r["ey0"], r["eth0_deg"],
                                              [v[0] for v in F_VARIANTS].index(r["variant"])))
    write_table(folder, "f_bounded_ics", ic_rows, icols,
                md_title="f. Bounded baselines and speed regulation: single starts (straight path of Test 4)",
                md_rows=md_rows,
                digits={"T_r": 2, "T_s": 2, "M_os": 3, "omega_raw_max": 2, "T_eval": 2, "sat_ratio": 3,
                        "min_speed": 3, "max_dev_from_ecpp": 4, "ey0": 2, "eth0_deg": 0},
                md_note=(f"Paper wrapper, 8 m straight path evaluated over the first 6 m (Test 4), 30 Hz, "
                         f"horizon {horizon:g} s. Travel time = time to complete the 6 m evaluation interval "
                         "('--' when it is not completed). Share at the limit = share of evaluated steps with "
                         "|omega_raw| >= 1.5 rad/s (clipped without regulation, slowed with it). Max |e_y - "
                         "e_y,ECPP| compares each run with ECPP at the same start and the same regulation, step by "
                         "step over the evaluation interval. PP runs at its own (sqrt 2 v0/L_d, 1/sqrt 2)."))
    lcols = {"variant": "method", "zeta": "zeta", "ebar": "e [m]",
             "sup_all": "sup |omega_raw|, all states [rad/s]",
             "sup_axis": "sup on e_theta = 0 [rad/s]", "far": "far-field max [rad/s]",
             "wn_all": "max omega_n, all states", "wn_axis": "max omega_n, e_theta = 0",
             "wn_far": "max omega_n, far field", "wn_balance": "max omega_n, dK_y e <= dK_theta",
             "wn_ref_eq32": "omega_n,ref of eq. (32) with e",
             "far_heading_deg": "far-field approach heading [deg]",
             "far_approach_speed": "far-field approach speed [m/s]"}
    write_table(folder, "f_bounded_limits", limit_rows, lcols,
                md_title="f. Command bounds and the largest omega_n within 1.5 rad/s",
                digits={"zeta": 3, "ebar": 3, "sup_all": 3, "sup_axis": 3, "far": 3, "wn_all": 3,
                        "wn_axis": 3, "wn_far": 3, "wn_balance": 3, "wn_ref_eq32": 3, "far_heading_deg": 1,
                        "far_approach_speed": 3},
                md_note=("Straight path, v0 = 0.5 m/s, L_d = 1.0 m; sup values at omega_n = 1.030 rad/s. "
                         "max_theta |omega_raw| = (v/L_d)(sqrt(alpha^2 + beta^2) + |gamma|), alpha = 2r/(1+r^2), "
                         "beta = 2/(1+r^2) + sigma b, gamma = a s(e_y)/L_d (r = e_y/L_d, a = dK_y L_d^2, "
                         "b = dK_theta L_d; gate: s = sigma e_y), evaluated on 0 <= r <= 30 plus the limit "
                         "r -> infinity. 'max omega_n' = largest omega_n (same zeta) for which the bound stays <= "
                         "1.5 rad/s: over all states; on the axis e_theta = 0 (the condition of theory Proposition "
                         "T2 under which clipping keeps Theorem 1); and for |e_y| -> infinity ('inf' = no limit). "
                         "For zeta = 1 every variant has |omega_raw| = 2 zeta omega_n sigma(0)-ish at (0, +/-90 deg), "
                         "so the all-state limit is just below 0.75 rad/s for all of them. Far-field approach heading "
                         "= the heading at which kappa vanishes for |e_y| -> infinity (e_y > 0; it exists only if "
                         "dK_y e <= dK_theta, the 'balance' column): -asin(dK_y e / "
                         "dK_theta) for the bounded variants, -90 deg (toward the carrot) for PP and ECPP; "
                         "approach speed = v0 |sin| of it. DPP and ungated ECPP are unbounded."))
    _f_figures(folder, out, path)
    write_command(folder, "f", args)
    return {"grid": grid_rows, "other_gains": other_rows, "ics": ic_rows, "limits": limit_rows}


def _f_speed(arr, reg):
    if not reg:
        return np.full(len(arr), V)
    kap = arr[:, 7]
    return np.where(np.abs(kap) > 1e-12, np.minimum(V, np.abs(arr[:, 8]) / np.maximum(np.abs(kap), 1e-300)), V)


def _f_figures(folder, out, path):
    from matplotlib.lines import Line2D
    available = {(k[2], k[3]) for k in out}
    for ey0, deg in F_PANEL_ICS:
        if (ey0, deg) not in available:
            continue
        for reg in (False, True):
            runs = {lab: out[(lab, reg, ey0, deg)] for lab, *_ in F_VARIANTS}
            done = [m["T_eval"] for m, _ in runs.values() if m.get("T_eval") is not None]
            t_plot = min(F_HORIZON, 1.15 * max(done)) if done else 30.0
            stem = f"f_ey{ey0:.2f}_th{deg:+.0f}_{'reg' if reg else 'noreg'}".replace(".", "p").replace("+", "p").replace("-", "m")
            fig, ax = small_axes(2.6, 2.1)
            ax.axhline(0.0, color="k", lw=0.8, ls="--")
            for lab, (m, arr) in runs.items():
                a = arr[arr[:, 0] <= t_plot + 1e-9]
                color, ls = F_STYLE[lab]
                ax.plot(a[:, 1], a[:, 2], color=color, ls=ls, lw=0.9)
            ax.plot(0.0, ey0, "o", color="0.3", ms=2.5)
            ax.set_xlabel(r"$x$ [m]", fontsize=8)
            ax.set_ylabel(r"$y$ [m]", fontsize=8)
            ax.set_aspect("equal", adjustable="datalim")
            fig.tight_layout(pad=0.3)
            save_fig(fig, folder, stem + "_trajectory")
            panels = [("error_y", 5, r"$e_y$ [m]")]
            if reg:
                panels.append(("speed", None, r"$v$ [m/s]"))
            else:
                panels.append(("omega_raw", 9, r"$\omega_\mathrm{raw}$ [rad/s]"))
            for suffix, col, ylabel in panels:
                fig, ax = small_axes(2.6, 1.6)
                for lab, (m, arr) in runs.items():
                    color, ls = F_STYLE[lab]
                    yv = _f_speed(arr, reg) if col is None else arr[:, col]
                    ax.plot(arr[:, 0], yv, color=color, ls=ls, lw=0.9)
                if suffix == "omega_raw":
                    for sgn in (1, -1):
                        ax.axhline(sgn * LIMIT, color="0.5", lw=0.6, ls=(0, (1, 2)))
                    ax.set_ylim(-4.0, 4.0)
                ax.set_xlim(0, t_plot)
                ax.set_xlabel(r"$t$ [s]", fontsize=8)
                ax.set_ylabel(ylabel, fontsize=8)
                fig.tight_layout(pad=0.3)
                save_fig(fig, folder, f"{stem}_{suffix}")
    handles = [Line2D([], [], color=F_STYLE[lab][0], ls=F_STYLE[lab][1], lw=1.1, label=lab)
               for lab, *_ in F_VARIANTS]
    handles.append(Line2D([], [], color="k", ls="--", lw=0.8, label="Reference path"))
    legend_strip(folder, "f_legend", handles, ncol=5, width=7.0)


# ---------------------------------------------------------------------------
# g. Path curvature
# ---------------------------------------------------------------------------
G_RADII = (1.0, 2.0, 3.0, 5.0, 10.0)
G_LDS = (1.0, 0.5)
G_SETTINGS = (("PP", None, None),
              ("ECPP", math.sqrt(0.5), 1.0), ("ECPP", WN, 1.0), ("ECPP", math.sqrt(2.0), 1.0),
              ("ECPP", WN, 1.0 / math.sqrt(2.0)), ("ECPP", WN, math.sqrt(2.0)))
G_E0 = 0.15
G_SMALL_E0 = 0.02             # small-amplitude series (clockwise arcs only) for the linearization
G_HORIZON = 40.0
G_FIT_WINDOW = 30.0
G_VERTEX_SPACING = 0.005


class MultiTurnArc:
    """Constant-curvature arc of any length (several turns allowed).

    The control polyline has its vertices at equal angles 2 pi / N with the
    spacing at most 5 mm, so the vertices of successive turns coincide and the
    forward-only closest-point projection resolves the tie toward the current
    turn.  ``turn`` = -1: clockwise (positive e_y outside), +1: counterclockwise."""

    key = "multiturn_arc"
    name = "Multi-turn arc"

    def __init__(self, R, turn, length, goal):
        self.R = float(R)
        self.turn = 1.0 if turn >= 0 else -1.0
        self.length = float(length)
        self.goal = float(goal)

    def point(self, s):
        a = float(s) / self.R
        return np.array([self.R * math.sin(a), self.turn * self.R * (1.0 - math.cos(a))])

    def sample(self, n=400):
        return np.array([self.point(s) for s in np.linspace(0.0, self.goal, n)])

    def control_polyline(self):
        per_turn = int(math.ceil(2.0 * math.pi * self.R / G_VERTEX_SPACING))
        dphi = 2.0 * math.pi / per_turn
        count = int(math.ceil(self.length / (self.R * dphi))) + 1
        a = dphi * (np.arange(count) % per_turn)
        return np.column_stack([self.R * np.sin(a), self.turn * self.R * (1.0 - np.cos(a))])


def arc_linearization(omega_n, zeta, ld, R=None, method="ECPP", v=V):
    """Realized (omega_n, zeta) of the constant-curvature linearization
    (theory report T4): with the chord l = 2R sin(L_d/2R),
      omega_r^2 = v^2 2/l^2 + s0 (omega_n^2 - 2 v^2/L_d^2),
      2 zeta_r omega_r = v (2/l) cos(L_d/2R) + s0 (2 zeta omega_n - 2 v/L_d),
    s0 = sigma(0) for ECPP and 0 for PP; R = None is the straight path."""
    s0 = 0.0 if method == "PP" else float(t3.gate(0.0, ld))
    if R is None:
        ell, cosf = ld, 1.0
    else:
        ell, cosf = 2.0 * R * math.sin(ld / (2.0 * R)), math.cos(ld / (2.0 * R))
    if method == "PP":
        omega_n, zeta = _pp_design(ld)
    w2 = v * v * 2.0 / ell ** 2 + s0 * (omega_n ** 2 - 2.0 * v * v / ld ** 2)
    two_zw = v * (2.0 / ell) * cosf + s0 * (2.0 * zeta * omega_n - 2.0 * v / ld)
    wr = math.sqrt(w2)
    return wr, two_zw / (2.0 * wr)


def g_cases(smoke=False):
    """(ld, method, omega_n, zeta, R, turn, side, amplitude); R = None is the
    straight path.  The 0.15 m starts run on both turn directions, the
    small-amplitude starts on the clockwise arc only (the mirror image is
    identical)."""
    radii = (3.0,) if smoke else G_RADII
    lds = (1.0,) if smoke else G_LDS
    settings = G_SETTINGS[:3] if smoke else G_SETTINGS
    cases = []
    for ld in lds:
        for method, wn, z in settings:
            for amp in (G_E0, G_SMALL_E0):
                for R in (None,) + radii:
                    turns = ("straight",) if R is None else (("cw", "ccw") if amp == G_E0 else ("cw",))
                    for turn in turns:
                        for side in ("outside", "inside"):
                            if R is None and side == "inside":
                                continue
                            cases.append((ld, method, wn, z, R, turn, side, amp))
    return cases


def _g_path(R, turn, ld, horizon):
    """Straight path or multi-turn arc long enough for the whole run.  On the
    arc, a start on the inside projects at t = 0 onto the last segment of the
    first turn (the chord before the start vertex exists only there and is
    closer than the first chord), i.e. one turn ahead; the geometry is
    periodic, so the run is unaffected, and the arc is one turn longer so that
    the evaluation interval (s <= goal) still covers the whole run."""
    if R is None:
        length = V * horizon + 2.0 + ld
        return ia.StraightPath(length=length, goal=length - ld - 1.0)
    length = V * horizon + 2.0 * math.pi * R + ld + 2.0
    return MultiTurnArc(R, -1.0 if turn == "cw" else 1.0, length, length - ld - 1.0)


def _g_ey0(turn, side, amp=G_E0):
    if turn == "straight":
        return amp
    outside_sign = 1.0 if turn == "cw" else -1.0
    return outside_sign * amp if side == "outside" else -outside_sign * amp


def item_g(args):
    folder = args.out / FOLDERS["g"]
    horizon = 20.0 if args.smoke else G_HORIZON
    window = min(G_FIT_WINDOW, horizon)
    cases = g_cases(args.smoke)
    jobs = []
    for ld, method, wn, z, R, turn, side, amp in cases:
        spec = _pp_design(ld) if method == "PP" else (wn, z)
        jobs.append(_job(_g_path(R, turn, ld, horizon), method, spec[0], spec[1], _g_ey0(turn, side, amp), 0.0,
                         ld=ld, keep=True, fit=[("t", window, spec[0], spec[1], True)], horizon=horizon,
                         stop_at_goal=False))
    results = _pmap(_run_job, jobs, args.threads)
    rows, traces = [], {}
    straight = {}
    for (ld, method, wn, z, R, turn, side, amp), (m, arr) in zip(cases, results):
        spec = _pp_design(ld) if method == "PP" else (wn, z)
        pred = arc_linearization(spec[0], spec[1], ld, R, method)
        tail = arr[arr[:, 0] >= arr[-1, 0] - 5.0 - 1e-9, 5]
        row = {"ld": ld, "method": method, "omega_n": spec[0], "zeta": spec[1],
               "R": R, "R_over_Ld": (R / ld) if R else None, "turn": turn, "side": side,
               "amplitude": amp, "ey0": _g_ey0(turn, side, amp),
               **{k: m.get(k) for k in ("T_r", "T_s", "M_os", "zero_crossings")},
               "steady_mean_ey": float(np.mean(tail)), "steady_max_abs_ey": float(np.max(np.abs(tail))),
               "fit_omega_n": m.get("fit_t_omega_n"), "fit_zeta": m.get("fit_t_zeta"),
               "fit_rms_rel": m.get("fit_t_rms_rel"), "pred_omega_n": pred[0], "pred_zeta": pred[1]}
        for key, fit_key, spec_v in (("omega_n", "fit_omega_n", spec[0]), ("zeta", "fit_zeta", spec[1])):
            row[f"dev_{key}_fit_pct"] = (100.0 * (row[fit_key] / spec_v - 1.0) if row[fit_key] else None)
            row[f"dev_{key}_pred_pct"] = 100.0 * (row[f"pred_{key}"] / spec_v - 1.0)
        rows.append(row)
        traces[(ld, method, wn, z, R, turn, side, amp)] = arr
        if R is None:
            straight[(ld, method, wn, z, amp)] = row
    for row in rows:
        ref = straight.get((row["ld"], row["method"], row["omega_n"] if row["method"] != "PP" else None,
                            row["zeta"] if row["method"] != "PP" else None, row["amplitude"]))
        for key in ("omega_n", "zeta"):
            f, f0 = row[f"fit_{key}"], (ref or {}).get(f"fit_{key}")
            row[f"dev_{key}_vs_straight_pct"] = 100.0 * (f / f0 - 1.0) if (f and f0) else None
    # mirror check: cw outside (e_y > 0) vs ccw outside (e_y < 0), likewise inside
    mirror = []
    by = {(r["ld"], r["method"], r["omega_n"], r["zeta"], r["R"], r["turn"], r["side"], r["amplitude"]): r
          for r in rows}
    keys = ("T_r", "T_s", "M_os", "steady_mean_ey", "fit_omega_n", "fit_zeta")
    for (ld, method, wn, z, R, turn, side, amp), r in by.items():
        if turn != "cw":
            continue
        o = by.get((ld, method, wn, z, R, "ccw", side, amp))
        if o is None:
            continue
        dev = 0.0
        for k in keys:
            x, y = r.get(k), o.get(k)
            if k == "steady_mean_ey" and x is not None and y is not None:
                y = -y
            if (x is None) != (y is None):
                dev = math.inf
            elif x is not None:
                dev = max(dev, abs(x - y))
        mirror.append(dev)
    print(f"[g] arcs: {len(jobs)} runs; max mirror deviation {max(mirror) if mirror else 0:.2e}", flush=True)

    # Curvature steps (Test-2 path with radius R): PP and ECPP at the design point
    step_rows = _g_steps(args)

    cols = {"ld": "L_d [m]", "method": "method", "omega_n": "omega_n [rad/s]", "zeta": "zeta", "R": "R [m]",
            "R_over_Ld": "R/L_d", "turn": "turn", "side": "start side", "amplitude": "|e_y(0)| [m]",
            "ey0": "e_y(0) [m]",
            "T_r": "T_r [s]", "T_s": "T_s^2% [s]", "M_os": "M_os [m]", "zero_crossings": "path crossings",
            "steady_mean_ey": "steady e_y (last 5 s) [m]", "steady_max_abs_ey": "max |e_y| last 5 s [m]",
            "fit_omega_n": "fitted omega_n", "fit_zeta": "fitted zeta", "fit_rms_rel": "fit RMS / e0",
            "pred_omega_n": "predicted omega_n", "pred_zeta": "predicted zeta",
            "dev_omega_n_fit_pct": "fit dev. omega_n [%]", "dev_zeta_fit_pct": "fit dev. zeta [%]",
            "dev_omega_n_pred_pct": "pred. dev. omega_n [%]", "dev_zeta_pred_pct": "pred. dev. zeta [%]",
            "dev_omega_n_vs_straight_pct": "fit vs straight omega_n [%]",
            "dev_zeta_vs_straight_pct": "fit vs straight zeta [%]"}
    dig = {"ld": 1, "omega_n": 3, "zeta": 3, "R": 0, "R_over_Ld": 1, "ey0": 2, "T_r": 2, "T_s": 2, "M_os": 4,
           "steady_mean_ey": "e", "steady_max_abs_ey": "e", "fit_omega_n": 4, "fit_zeta": 4, "fit_rms_rel": 4,
           "pred_omega_n": 4, "pred_zeta": 4, "dev_omega_n_fit_pct": 2, "dev_zeta_fit_pct": 2,
           "dev_omega_n_pred_pct": 2, "dev_zeta_pred_pct": 2, "dev_omega_n_vs_straight_pct": 2,
           "dev_zeta_vs_straight_pct": 2}
    md_rows = [r for r in rows if r["turn"] in ("straight", "cw") and r["amplitude"] == G_E0]
    write_table(folder, "g_arc_runs", rows, cols, md_title="g. Starts on arcs of radius R (all runs)",
                md_rows=md_rows, digits=dig,
                md_note=(f"Constant-curvature arcs (several turns, 5 mm polyline), start (+/-{G_E0} m, 0 deg) on the "
                         f"arc, {horizon:g} s at v0 = 0.5 m/s, 30 Hz, clip 1.5 rad/s (never reached). Outside/inside "
                         "= the start offset away from / toward the arc centre. T_r, T_s, M_os as in Test 1 (bands of "
                         "the initial error). Fitted (omega_n, zeta): least-squares fit of the homogeneous "
                         "second-order response e'' + 2 zeta omega_n e' + omega_n^2 e = 0 with e(0) = e_y(0) and a "
                         f"fitted initial rate to e_y(t) over the first {window:g} s (the rate absorbs the start heading "
                         "of the 5 mm polyline, a chord turned by up to 2.5 mrad from the arc tangent; no fitting "
                         "code of the 2026-09 analysis "
                         "exists in the simulator repository; its reference_model_comparison.json holds the analytic "
                         "linearization, not a fit). Predicted: constant-curvature linearization of theory report T4 "
                         "(with sigma(0) = 0.99899 for ECPP). Deviations relative to the specified (omega_n, zeta) "
                         "(PP: sqrt 2 v0/L_d, 1/sqrt 2) and relative to the straight-path fit. Markdown: straight "
                         "and clockwise rows of the 0.15 m starts; the counterclockwise runs are the mirror images "
                         f"(identical metrics, max deviation {max(mirror) if mirror else 0:.1e}). The CSV also has a "
                         f"small-amplitude series (|e_y(0)| = {G_SMALL_E0} m, clockwise arcs) for the linearization."))
    dev_rows = _g_deviation_table(rows)
    write_table(folder, "g_deviation_vs_R_over_Ld", dev_rows,
                {"ld": "L_d [m]", "setting": "setting", "R": "R [m]", "R_over_Ld": "R/L_d",
                 "dw_out": "d omega_n out [%]", "dw_in": "d omega_n in [%]", "dw_mean": "d omega_n mean [%]",
                 "dw_small": "d omega_n mean, 0.02 m [%]", "dw_pred": "d omega_n pred [%]",
                 "dz_out": "d zeta out [%]", "dz_in": "d zeta in [%]", "dz_mean": "d zeta mean [%]",
                 "dz_small": "d zeta mean, 0.02 m [%]", "dz_pred": "d zeta pred [%]",
                 "dw_vs_straight": "d omega_n vs straight (mean) [%]",
                 "dz_vs_straight": "d zeta vs straight (mean) [%]",
                 "dw_small_vs_straight": "d omega_n vs straight, 0.02 m [%]",
                 "dz_small_vs_straight": "d zeta vs straight, 0.02 m [%]"},
                md_title="g. Deviation of the realized (omega_n, zeta) from the specified values against R/L_d",
                digits={"ld": 1, "R": 0, "R_over_Ld": 1, "dw_out": 2, "dw_in": 2, "dw_mean": 2, "dw_small": 2,
                        "dw_pred": 2, "dz_out": 2, "dz_in": 2, "dz_mean": 2, "dz_small": 2, "dz_pred": 2,
                        "dw_vs_straight": 2, "dz_vs_straight": 2, "dw_small_vs_straight": 2,
                        "dz_small_vs_straight": 2},
                md_note=("Fitted values from the runs of g_arc_runs (clockwise arc; outside and inside starts at "
                         f"{G_E0} m, and the mean of outside and inside at {G_SMALL_E0} m); pred = constant-curvature "
                         "linearization (theory T4). R = -- is the straight path. 'vs straight' = mean of the "
                         "outside/inside fits relative to the straight-path fit of the same setting and amplitude, "
                         "which removes the effects common to all paths (sigma(0), 30 Hz sampling, the nonlinearity "
                         "of the start)."))
    write_table(folder, "g_curvature_steps", step_rows,
                {"ld": "L_d [m]", "method": "method", "R": "R [m]", "R_over_Ld": "R/L_d",
                 "e_y_in": "entry peak e_y [m]", "e_y_out": "exit peak e_y [m]",
                 "e_y_arc_end": "e_y at s_exit - L_d [m]", "arc_settled": "|e_y| there < 2% of entry peak",
                 "T_s_02_out": "T_s after exit [s]", "N_zc_exit": "crossings after exit",
                 "kappa_max": "kappa_max [1/m]", "sat_ratio": "sat. share"},
                md_title="g. Curvature steps: straight - 90 deg arc of radius R - straight",
                digits={"ld": 1, "R": 0, "R_over_Ld": 1, "e_y_in": 4, "e_y_out": 4, "e_y_arc_end": "e",
                        "T_s_02_out": 2, "kappa_max": 3, "sat_ratio": 3},
                md_note=("Test-2 path (2 m lead-in, left 90 deg arc of radius R without a transition curve, straight "
                         "exit, evaluation to 6 m after the exit), start on the path, design point (1.030 rad/s, 1) "
                         "for ECPP at both L_d, 30 Hz, clip 1.5 rad/s. Entry peak = max signed e_y from 0.5 m before "
                         "the entry to the exit (+ = inside); exit peak = min signed e_y after 0.5 m before the exit; "
                         "e_y at s_exit - L_d = last sample with the lookahead point still on the arc (the arc's zero "
                         "equilibrium: steady error 0 if the transient has decayed; '--' if s_exit - L_d <= s_entry). "
                         "R = 1 m reproduces Table 2 of the paper."))
    _g_figures(folder, rows)
    write_command(folder, "g", args)
    return {"rows": rows, "deviation": dev_rows, "steps": step_rows, "mirror_max_dev": max(mirror) if mirror else 0.0}


def _setting_label(method, wn, z):
    if method == "PP":
        return "PP"
    return f"({wn:.3f}, {z:.3f})"


def _mean_of(sides, key):
    vals = [s[key] for s in sides if s is not None]
    return float(np.mean(vals)) if vals and all(v is not None for v in vals) else None


def _g_deviation_table(rows):
    out = []
    by = {}
    for r in rows:
        if r["turn"] not in ("straight", "cw"):
            continue
        key = (r["ld"], r["method"], r["omega_n"], r["zeta"], r["R"])
        by.setdefault(key, {})[(r["side"], r["amplitude"])] = r
    for (ld, method, wn, z, R), sides in by.items():
        o, i = sides.get(("outside", G_E0)), sides.get(("inside", G_E0))
        small = [sides.get(("outside", G_SMALL_E0)), sides.get(("inside", G_SMALL_E0))]
        ref = o or i
        big = [o, i]
        out.append({"ld": ld, "setting": _setting_label(method, wn, z), "R": R,
                    "R_over_Ld": R / ld if R else None,
                    "dw_out": o and o["dev_omega_n_fit_pct"], "dw_in": i and i["dev_omega_n_fit_pct"],
                    "dw_mean": _mean_of(big, "dev_omega_n_fit_pct"),
                    "dw_small": _mean_of(small, "dev_omega_n_fit_pct"),
                    "dw_pred": ref["dev_omega_n_pred_pct"],
                    "dz_out": o and o["dev_zeta_fit_pct"], "dz_in": i and i["dev_zeta_fit_pct"],
                    "dz_mean": _mean_of(big, "dev_zeta_fit_pct"),
                    "dz_small": _mean_of(small, "dev_zeta_fit_pct"),
                    "dz_pred": ref["dev_zeta_pred_pct"],
                    "dw_vs_straight": _mean_of(big, "dev_omega_n_vs_straight_pct") if R else None,
                    "dz_vs_straight": _mean_of(big, "dev_zeta_vs_straight_pct") if R else None,
                    "dw_small_vs_straight": _mean_of(small, "dev_omega_n_vs_straight_pct") if R else None,
                    "dz_small_vs_straight": _mean_of(small, "dev_zeta_vs_straight_pct") if R else None})
    return out


def _g_steps(args):
    radii = (1.0, 3.0) if args.smoke else G_RADII
    lds = (1.0,) if args.smoke else G_LDS
    jobs, keys = [], []
    for ld in lds:
        for method in ("PP", "ECPP"):
            for R in radii:
                path = t2.StraightArcStraightPath(radius=R)
                jobs.append(_job(path, method, WN, ZETA, 0.0, 0.0, ld=ld, keep=True))
                keys.append((ld, method, R, path))
    results = _pmap(_run_job, jobs, args.threads)
    rows = []
    for (ld, method, R, path), (m, arr) in zip(keys, results):
        tr = _rows_to_trace(arr)
        tm = t2.transition_metrics(tr, path)
        s = arr[:, 4]
        end = np.flatnonzero(s <= path.s_exit - ld)
        e_end = float(arr[end[-1], 5]) if (len(end) and path.s_exit - ld > path.s_entry) else None
        rows.append({"ld": ld, "method": method, "R": R, "R_over_Ld": R / ld,
                     "e_y_in": tm["e_y_in"], "e_y_out": tm["e_y_out"], "e_y_arc_end": e_end,
                     "arc_settled": (abs(e_end) < 0.02 * abs(tm["e_y_in"])) if e_end is not None else None,
                     "T_s_02_out": tm["T_s_02_out"], "N_zc_exit": tm["N_zc_exit"],
                     "kappa_max": m.get("kappa_max"), "sat_ratio": m.get("sat_ratio")})
    return rows


class _RowsTrace:
    """Minimal PaperTrace view of the wrapper rows for the Test-2 metrics."""

    def __init__(self, arr):
        self.time, self.path_s, self.e_y, self.curvature = arr[:, 0], arr[:, 4], arr[:, 5], arr[:, 7]


def _rows_to_trace(arr):
    return _RowsTrace(arr)


def _g_figures(folder, rows):
    """Deviation of the fitted (omega_n, zeta) from the specified values against
    R/L_d with the constant-curvature linearization (lines).  Panels ``small``:
    mean of the outside and inside fits at 0.02 m; panels ``e015``: outside
    (filled) and inside (open) fits at 0.15 m."""
    from matplotlib.lines import Line2D
    settings = list(G_SETTINGS)
    labels = ["PP" if m == "PP" else _setting_label(m, w, z) for m, w, z in settings]
    colors = dict(zip(labels, ["#d62728", "#1f77b4", "#9467bd", "#2ca02c", "#ff7f0e", "#8c564b"]))
    for key, ylabel in (("omega_n", r"$\Delta\omega_n$ [%]"), ("zeta", r"$\Delta\zeta$ [%]")):
        for series in ("small", "e015"):
            fig, ax = small_axes(2.6, 1.9)
            drawn = False
            for (method, wn, z), lab in zip(settings, labels):
                for ld, marker in ((1.0, "o"), (0.5, "s")):
                    sel = [r for r in rows if r["ld"] == ld and r["method"] == method and r["turn"] == "cw"
                           and (method == "PP" or (r["omega_n"] == wn and r["zeta"] == z))]
                    if not sel:
                        continue
                    drawn = True
                    radii = sorted({r["R"] for r in sel})
                    if series == "small":
                        xs, ys = [], []
                        for R in radii:
                            vals = [r[f"dev_{key}_fit_pct"] for r in sel
                                    if r["R"] == R and r["amplitude"] == G_SMALL_E0]
                            if vals and all(v is not None for v in vals):
                                xs.append(R / ld)
                                ys.append(float(np.mean(vals)))
                        ax.plot(xs, ys, ls="", marker=marker, ms=3, mfc=colors[lab], mec=colors[lab])
                    else:
                        for side, fill in (("outside", colors[lab]), ("inside", "none")):
                            pts = [r for r in sel if r["side"] == side and r["amplitude"] == G_E0
                                   and r[f"dev_{key}_fit_pct"] is not None]
                            ax.plot([r["R_over_Ld"] for r in pts], [r[f"dev_{key}_fit_pct"] for r in pts], ls="",
                                    marker=marker, ms=3, mfc=fill, mec=colors[lab], mew=0.7)
                    spec = _pp_design(ld) if method == "PP" else (wn, z)
                    idx = 0 if key == "omega_n" else 1
                    rr = np.geomspace(min(radii) / ld, max(radii) / ld, 60)
                    yy = [100 * (arc_linearization(spec[0], spec[1], ld, x * ld, method)[idx] / spec[idx] - 1)
                          for x in rr]
                    ax.plot(rr, yy, color=colors[lab], lw=0.8, ls="-" if ld == 1.0 else "--")
            if not drawn:
                plt.close(fig)
                continue
            ax.axhline(0.0, color="0.5", lw=0.6)
            ax.set_xscale("log")
            ax.set_xlabel(r"$R/L_d$", fontsize=8)
            ax.set_ylabel(ylabel, fontsize=8)
            fig.tight_layout(pad=0.3)
            save_fig(fig, folder, f"g_dev_{key}_{series}")
    handles = [Line2D([], [], color=c, lw=1.0, label=(lab if lab == "PP" else rf"ECPP $(\omega_n,\zeta)={lab}$"))
               for lab, c in colors.items()]
    handles += [Line2D([], [], color="0.3", marker="o", ls="", ms=3, label=r"fit, $L_d=1.0$ m"),
                Line2D([], [], color="0.3", marker="s", ls="", ms=3, label=r"fit, $L_d=0.5$ m"),
                Line2D([], [], color="0.3", marker="o", mfc="none", ls="", ms=3, label="inside start (0.15 m)"),
                Line2D([], [], color="0.3", ls="-", lw=0.8, label=r"linearization, $L_d=1.0$ m"),
                Line2D([], [], color="0.3", ls="--", lw=0.8, label=r"linearization, $L_d=0.5$ m")]
    legend_strip(folder, "g_legend", handles, ncol=4, width=7.5)


# ---------------------------------------------------------------------------
# h. Control period and actuation lag
# ---------------------------------------------------------------------------
H_SETTINGS = (("PP", math.sqrt(2.0) * V / LD, 1.0 / math.sqrt(2.0)),
              ("ECPP", math.sqrt(0.5), 1.0), ("ECPP", WN, 1.0), ("ECPP", math.sqrt(2.0), 1.0),
              ("ECPP", WN, 1.0 / math.sqrt(2.0)))
H_ICS = ((0.15, 0.0), (1.0, -90.0))
H_DTS = (1 / 60, 1 / 30, 1 / 15, 1 / 10, 1 / 5)
H_DEAD = (0.0, 0.03, 0.05, 0.1, 0.2)
H_LAG = (0.0, 0.065, 0.1, 0.175, 0.3)
H_IDENTIFIED = (("unoccupied", 0.930, 0.030, 0.065), ("occupied", 0.828, 0.0, 0.175))
H_PIPELINE = 0.0375          # s, command pipeline delay reported with the identification
H_HORIZON = 70.0
H_OS_LIMIT = 0.02             # overshoot criterion, fraction of |e_y(0)|
H_FINE_DEAD = tuple(np.round(np.arange(0.0, 0.3001, 0.025), 4))
H_FINE_LAG = tuple(np.round(np.arange(0.0, 0.4001, 0.05), 4))


def h_path():
    return ia.StraightPath(length=32.0, goal=30.0)


def loop_margins(omega_n, zeta, K=1.0, L=0.0, T=0.0, dt=0.0):
    """Crossover [rad/s] and phase margin [deg] of the linearized local loop
    L(s) = K e^{-(L + dt/2) s} / (T s + 1) * omega_n (2 zeta s + omega_n) / s^2
    (the same loop and half-period convention as the plugin's
    tools/response_id/omega_n_limit.py)."""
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


def omega_n_pm_limit(K, L, T, dt, zeta, target):
    """Largest omega_n with phase margin >= target (bisection; the margin
    decreases with omega_n when there is any lag or delay)."""
    if T == 0 and L + dt / 2 == 0:
        return math.inf
    if loop_margins(1e-6, zeta, K, L, T, dt)[1] < target:
        return 0.0
    lo, hi = 0.0, 1.0
    while loop_margins(hi, zeta, K, L, T, dt)[1] > target:
        hi *= 2
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if loop_margins(mid, zeta, K, L, T, dt)[1] >= target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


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


def _h_options(dt=1 / 30, K=1.0, L=0.0, T=0.0, horizon=H_HORIZON):
    opts = {"horizon": horizon}
    if abs(dt - DT) > 1e-15:
        opts["control_period"] = dt
    if L > 0 or T > 0 or K != 1.0:
        opts["actuator"] = ActuatorModel(dead_time=L, time_constant=T, gain=K)
    return opts


def _h_ok(m, ey0, criterion):
    settled = m.get("T_s") is not None and m.get("evaluation_completed")
    if criterion == "settle":
        return bool(settled)
    return bool(settled and m.get("M_os") is not None and m["M_os"] < H_OS_LIMIT * abs(ey0))


def _h_threshold(task):
    """Bisection of the largest dead time (or lag) meeting the criterion."""
    method, wn, z, ey0, deg, which, criterion, hi, tol, horizon = task
    path = h_path()

    def ok(x):
        opts = _h_options(L=x if which == "dead" else 0.0, T=x if which == "lag" else 0.0, horizon=horizon)
        ia.configure(ld=LD)
        m, _ = run_case(path, method, wn, z, ey0, deg, **opts)
        return _h_ok(m, ey0, criterion)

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


def _h_row(series, setting, ey0, deg, dt, K, L, T, m):
    method, wn, z = setting
    wc, pm = loop_margins(wn, z, K, L, T, dt)
    return {"series": series, "method": method, "omega_n": wn, "zeta": z, "ey0": ey0, "eth0_deg": deg,
            "dt": dt, "K": K, "L": L, "T": T,
            **{k: m.get(k) for k in ("T_r", "T_s", "M_os", "zero_crossings", "omega_raw_max", "sat_ratio",
                                     "evaluation_completed")},
            "M_os_pct": (100.0 * m["M_os"] / abs(ey0)) if m.get("M_os") is not None else None,
            "bounded": bool(m.get("evaluation_completed")) and m["max_abs_ey_run"] <= abs(ey0) + 0.5,
            "settled": m.get("T_s") is not None,
            "os_below_2pct": _h_ok(m, ey0, "overshoot"),
            "pm_deg": pm, "crossover": wc, "delay_margin_s": math.radians(pm) / wc}


def item_h(args):
    folder = args.out / FOLDERS["h"]
    ia.configure(ld=LD)
    path = h_path()
    horizon = 30.0 if args.smoke else H_HORIZON
    settings = H_SETTINGS[:3] if args.smoke else H_SETTINGS
    ics = H_ICS[:1] if args.smoke else H_ICS
    plan = []   # (series, setting, ey0, deg, dt, K, L, T)
    for st in settings:
        for ey0, deg in ics:
            for dt in ((1 / 30, 1 / 10) if args.smoke else H_DTS):
                plan.append(("period", st, ey0, deg, dt, 1.0, 0.0, 0.0))
            grid = [(L, T) for L in H_DEAD for T in H_LAG]
            if args.smoke:
                grid = [(0.0, 0.0), (0.05, 0.1)]
            for L, T in grid:
                plan.append(("lag grid", st, ey0, deg, 1 / 30, 1.0, L, T))
            for name, K, L, T in H_IDENTIFIED:
                plan.append((f"identified {name}", st, ey0, deg, 1 / 30, K, L, T))
                plan.append((f"identified {name} + pipeline", st, ey0, deg, 1 / 30, K, L + H_PIPELINE, T))
            if not args.smoke:
                for L in H_FINE_DEAD:
                    plan.append(("fine dead time", st, ey0, deg, 1 / 30, 1.0, float(L), 0.0))
                for T in H_FINE_LAG:
                    plan.append(("fine lag", st, ey0, deg, 1 / 30, 1.0, 0.0, float(T)))
    jobs = [_job(path, st[0], st[1], st[2], ey0, deg, **_h_options(dt, K, L, T, horizon))
            for _, st, ey0, deg, dt, K, L, T in plan]
    t0 = time.time()
    results = _pmap(_run_job, jobs, args.threads)
    rows = [_h_row(series, st, ey0, deg, dt, K, L, T, m)
            for (series, st, ey0, deg, dt, K, L, T), (m, _) in zip(plan, results)]
    print(f"[h] {len(jobs)} runs in {time.time() - t0:.1f} s", flush=True)

    # Thresholds by bisection (dead time with T = 0, lag with L = 0)
    tasks = []
    for st in settings:
        for ey0, deg in ics:
            for which, hi_os, hi_st, tol in (("dead", 0.6, 1.2, 0.0025), ("lag", 1.0, 3.0, 0.005)):
                tol = 0.1 if args.smoke else tol
                tasks.append((st, ey0, deg, which, "overshoot",
                              (st[0], st[1], st[2], ey0, deg, which, "overshoot", hi_os, tol, horizon)))
                tasks.append((st, ey0, deg, which, "settle",
                              (st[0], st[1], st[2], ey0, deg, which, "settle", hi_st, tol, horizon)))
    if args.smoke:
        tasks = tasks[:2]
    t0 = time.time()
    found = _pmap(_h_threshold, [t[-1] for t in tasks], args.threads)
    print(f"[h] {len(tasks)} threshold searches in {time.time() - t0:.1f} s", flush=True)
    thr = {}
    for (st, ey0, deg, which, crit, _), val in zip(tasks, found):
        thr[(st, ey0, deg, which, crit)] = val
    thr_rows = []
    for st in settings:
        for ey0, deg in ics:
            row = {"method": st[0], "omega_n": st[1], "zeta": st[2], "ey0": ey0, "eth0_deg": deg}
            for which in ("dead", "lag"):
                for crit in ("overshoot", "settle"):
                    row[f"{which}_{crit}"] = thr.get((st, ey0, deg, which, crit), "n/a")
            for key, which in (("dead_overshoot", "dead"), ("lag_overshoot", "lag")):
                x = row[key]
                if isinstance(x, float) and math.isfinite(x):
                    L, T = (x, 0.0) if which == "dead" else (0.0, x)
                    row[f"pm_at_{key}"] = loop_margins(st[1], st[2], 1.0, L, T, 1 / 30)[1]
                else:
                    row[f"pm_at_{key}"] = None
            row["pred_dead_pm0"] = dead_time_for_pm(st[1], st[2], 0.0, dt=1 / 30)
            row["pred_lag_pm0"] = lag_for_pm(st[1], st[2], 0.0, dt=1 / 30)
            thr_rows.append(row)

    # Frequency-domain table
    freq_rows = []
    for st in settings:
        method, wn, z = st
        wc0, pm0 = loop_margins(wn, z)
        wc, pm = loop_margins(wn, z, dt=1 / 30)
        row = {"method": method, "omega_n": wn, "zeta": z, "crossover": wc0, "pm_continuous": pm0,
               "pm_30hz": pm, "delay_margin_30hz": math.radians(pm) / wc,
               "dead_pm45": dead_time_for_pm(wn, z, 45.0, dt=1 / 30),
               "dead_pm30": dead_time_for_pm(wn, z, 30.0, dt=1 / 30),
               "lag_pm45": lag_for_pm(wn, z, 45.0, dt=1 / 30), "lag_pm30": lag_for_pm(wn, z, 30.0, dt=1 / 30),
               "lag_pm0": lag_for_pm(wn, z, 0.0, dt=1 / 30)}
        for name, K, L, T in H_IDENTIFIED:
            for tag, LL in (("", L), ("_pipe", L + H_PIPELINE)):
                row[f"pm_{name}{tag}"] = loop_margins(wn, z, K, LL, T, 1 / 30)[1]
                row[f"wn30_{name}{tag}"] = omega_n_pm_limit(K, LL, T, 1 / 30, z, 30.0)
                row[f"wn45_{name}{tag}"] = omega_n_pm_limit(K, LL, T, 1 / 30, z, 45.0)
        freq_rows.append(row)

    base = {"method": "method", "omega_n": "omega_n", "zeta": "zeta", "ey0": "e_y(0) [m]",
            "eth0_deg": "e_theta(0) [deg]"}
    run_cols = {"series": "series", **base, "dt": "dt [s]", "K": "K", "L": "L [s]", "T": "T [s]",
                "T_r": "T_r [s]", "T_s": "T_s^2% [s]", "M_os": "M_os [m]", "M_os_pct": "M_os [% of e0]",
                "zero_crossings": "path crossings", "bounded": "bounded", "settled": "settled",
                "os_below_2pct": "M_os < 2% and settled", "omega_raw_max": "peak |omega_raw| [rad/s]",
                "sat_ratio": "sat. share", "pm_deg": "PM (lin.) [deg]", "delay_margin_s": "delay margin [s]"}
    dig = {"omega_n": 3, "zeta": 3, "ey0": 2, "eth0_deg": 0, "dt": 4, "K": 3, "L": 4, "T": 3, "T_r": 2,
           "T_s": 2, "M_os": 4, "M_os_pct": 2, "omega_raw_max": 2, "sat_ratio": 3, "pm_deg": 1,
           "delay_margin_s": 3}
    note = (f"Straight path of {path.length:g} m evaluated over the first {path.goal:g} m ({horizon:g} s cap), "
            "v0 = 0.5 m/s, L_d = 1.0 m, clip 1.5 rad/s. 'period': control period dt, ZOH, no actuator model. "
            "Otherwise dt = 1/30 s and the actuator model of the wrapper: dead time L (exact delay line on the "
            "held command) and first-order lag K/(T s + 1) on the angular velocity; the forward speed is not "
            "lagged; the controller sees the true pose. 'identified': (K, L, T) = (0.930, 0.030, 0.065) unoccupied "
            "and (0.828, 0, 0.175) occupied (plugin README, body response); '+ pipeline' adds the 0.0375 s "
            "command pipeline delay. Bounded = evaluation completed and max |e_y| <= |e_y(0)| + 0.5 m; settled = "
            "T_s (2 % band of |e_y(0)|) exists in the evaluation interval. Path crossings: sign changes of e_y "
            "outside a 1 mm dead band. PM (lin.) and delay margin: linearized loop of the plugin's omega_n_limit.py "
            "with the run's K, L, T and dt/2 added once (PP as (omega_n, zeta) = (sqrt 2 v0/L_d, 1/sqrt 2)).")
    md_rows = [r for r in rows if r["series"] in ("period",) or r["series"].startswith("identified")
               or (r["series"] == "lag grid" and (r["L"] == 0.0 or r["T"] == 0.0))]
    write_table(folder, "h_runs", rows, run_cols, md_title="h. Control period and actuation lag: runs",
                md_rows=md_rows, digits=dig,
                md_note=note + " Markdown: the period sweep, the identified sets and the lag-grid rows with L = 0 or "
                               "T = 0; the CSV has the whole 5 x 5 grid and the fine sweeps of the figure.")
    tcols = {**base, "dead_overshoot": "max L, M_os < 2% [s]", "lag_overshoot": "max T, M_os < 2% [s]",
             "dead_settle": "max L, settles [s]", "lag_settle": "max T, settles [s]",
             "pm_at_dead_overshoot": "PM at that L [deg]", "pm_at_lag_overshoot": "PM at that T [deg]",
             "pred_dead_pm0": "lin. delay margin (L for PM 0) [s]", "pred_lag_pm0": "lin. T for PM 0 [s]"}
    write_table(folder, "h_thresholds", thr_rows, tcols,
                md_title="h. Largest dead time and lag meeting the criteria (simulation) vs the linear loop",
                digits={"omega_n": 3, "zeta": 3, "ey0": 2, "eth0_deg": 0, "dead_overshoot": 4, "lag_overshoot": 3,
                        "dead_settle": 4, "lag_settle": 3, "pm_at_dead_overshoot": 1, "pm_at_lag_overshoot": 1,
                        "pred_dead_pm0": 3, "pred_lag_pm0": 3},
                md_note=("dt = 1/30 s, K = 1. Bisection (tolerance 2.5 ms for L, 5 ms for T) of the largest dead time "
                         "L (with T = 0) and the largest lag T (with L = 0) for which the response settles with "
                         "overshoot below 2 % of |e_y(0)| ('M_os < 2%'), or settles at all ('settles', within the "
                         f"{horizon:g} s run). '--' = not met even without delay or lag; 'inf' = still met at the upper "
                         "end of the search (0.6 / 1.0 s and 1.2 / 3.0 s). The search assumes the criterion is lost "
                         "only once as L or T grows. 'lin.' columns: stability limits of the linearized loop "
                         "(phase margin 0) with dt/2."))
    fcols = {"method": "method", "omega_n": "omega_n", "zeta": "zeta", "crossover": "crossover [rad/s]",
             "pm_continuous": "PM continuous [deg]", "pm_30hz": "PM with dt/2 [deg]",
             "delay_margin_30hz": "delay margin [s]", "dead_pm45": "L for PM 45 [s]", "dead_pm30": "L for PM 30 [s]",
             "lag_pm45": "T for PM 45 [s]", "lag_pm30": "T for PM 30 [s]", "lag_pm0": "T for PM 0 [s]"}
    for name, *_ in H_IDENTIFIED:
        for tag, lab in (("", ""), ("_pipe", " + pipeline")):
            fcols[f"pm_{name}{tag}"] = f"PM {name}{lab} [deg]"
            fcols[f"wn30_{name}{tag}"] = f"max omega_n PM 30, {name}{lab}"
            fcols[f"wn45_{name}{tag}"] = f"max omega_n PM 45, {name}{lab}"
    write_table(folder, "h_frequency_domain", freq_rows, fcols,
                md_title="h. Frequency-domain estimate of the linearized loop",
                digits={k: 3 for k in fcols if k not in ("method",)} | {"pm_continuous": 1, "pm_30hz": 1,
                                                                         **{k: 1 for k in fcols if k.startswith("pm_")}},
                md_note=("Loop L(s) = G_a(s) omega_n (2 zeta s + omega_n) / s^2 with G_a = K e^{-(L + dt/2) s}/(T s + 1), "
                         "dt = 1/30 s (the formula of the plugin's tools/response_id/omega_n_limit.py, reimplemented "
                         "here). Delay margin = PM / crossover = the extra dead time that removes the margin. "
                         "'max omega_n PM 30/45' = largest omega_n (at the row's zeta) with that phase margin for the "
                         "identified actuator; '+ pipeline' adds 0.0375 s to L. The plugin README's limits for "
                         "30 deg (2.91 and 2.33 rad/s at zeta = 1) correspond to the '+ pipeline' columns."))
    _h_figures(folder, rows, settings, ics)
    write_command(folder, "h", args)
    return {"rows": rows, "thresholds": thr_rows, "frequency": freq_rows}


def _h_figures(folder, rows, settings, ics):
    from matplotlib.lines import Line2D
    colors = ["#d62728", "#1f77b4", "#9467bd", "#2ca02c", "#ff7f0e"]
    for ey0, deg in ics:
        for series, key, xlabel, stem in (("fine dead time", "L", r"Dead time $L$ [s]", "dead_time"),
                                          ("fine lag", "T", r"Time constant $T$ [s]", "lag")):
            fig, ax = small_axes(2.4, 1.75)
            any_line = False
            for st, color in zip(settings, colors):
                sel = sorted([r for r in rows if r["series"] == series and r["method"] == st[0]
                              and r["omega_n"] == st[1] and r["zeta"] == st[2] and r["ey0"] == ey0
                              and r["eth0_deg"] == deg], key=lambda r: r[key])
                if not sel:
                    continue
                any_line = True
                ax.plot([r[key] for r in sel], [r["M_os_pct"] if r["M_os_pct"] is not None else np.nan for r in sel],
                        color=color, marker="o", ms=2.5, lw=1.0)
                bad = [r for r in sel if not r["settled"]]
                ax.plot([r[key] for r in bad], [r["M_os_pct"] for r in bad], ls="", marker="x", ms=4, color=color)
            if not any_line:
                plt.close(fig)
                continue
            ax.axhline(100 * H_OS_LIMIT, color="0.4", lw=0.7, ls=(0, (2, 2)))
            ax.set_xlabel(xlabel, fontsize=8)
            ax.set_ylabel(r"$M_\mathrm{os}$ [% of $e_y(0)$]", fontsize=8)
            fig.tight_layout(pad=0.3)
            save_fig(fig, folder, f"h_overshoot_vs_{stem}_ey{ey0:.2f}_th{deg:+.0f}".replace(".", "p")
                     .replace("+", "p").replace("-", "m"))
    handles = []
    for st, color in zip(settings, colors):
        lab = "PP" if st[0] == "PP" else rf"ECPP $({st[1]:.3f},\ {st[2]:.3f})$"
        handles.append(Line2D([], [], color=color, marker="o", ms=2.5, lw=1.0, label=lab))
    handles += [Line2D([], [], color="0.3", marker="x", ls="", ms=4, label="not settled"),
                Line2D([], [], color="0.4", ls=(0, (2, 2)), lw=0.7, label="2 % of $e_y(0)$")]
    legend_strip(folder, "h_legend", handles, ncol=4, width=7.0)


# ---------------------------------------------------------------------------
# i. Speed and the realized response
# ---------------------------------------------------------------------------
I_SPEEDS = (0.2, 0.3, 0.4, 0.5, 0.6)
I_EPS = 0.05
I_START = (0.15, 0.0)


def i_predicted_omega_n(v, variant, omega_n=WN, v0=V, eps=I_EPS):
    """Time-domain natural frequency predicted by theory T5."""
    if variant == "nominal gains":
        return omega_n * v / v0
    return omega_n * (v / v0) * (v0 + eps) / (v + eps)


def item_i(args):
    folder = args.out / FOLDERS["i"]
    ia.configure(ld=LD)
    path = ia.StraightPath()
    speeds = (0.3, 0.5) if args.smoke else I_SPEEDS
    variants = (("nominal gains", lambda v: {"speed": v, "gain_speed": V}),
                ("plugin rule", lambda v: {"speed": v, "v_epsilon": I_EPS}))
    jobs, keys = [], []
    for name, opts in variants:
        for v in speeds:
            jobs.append(_job(path, "ECPP", WN, ZETA, I_START[0], I_START[1], keep=True,
                             fit=[("t", 1e9, WN, ZETA), ("s", 1e9, WN / V, ZETA)], **opts(v)))
            keys.append((name, v))
    out = dict(zip(keys, _pmap(_run_job, jobs, args.threads)))
    rows = []
    for (name, v), (m, arr) in out.items():
        ref = out[(name, V)][1] if (name, V) in out else None
        dev = None
        if ref is not None:
            s_ref, e_ref = ref[:, 4] - ref[0, 4], ref[:, 5]
            s, e = arr[:, 4] - arr[0, 4], arr[:, 5]
            mask = (s <= path.goal) & (s <= s_ref[-1])
            dev = float(np.max(np.abs(e[mask] - np.interp(s[mask], s_ref, e_ref))))
        s = arr[:, 4] - arr[0, 4]
        emask = arr[:, 4] <= path.goal
        e0 = I_START[0]
        pred = i_predicted_omega_n(v, name)
        rows.append({"variant": name, "speed": v,
                     **{k: m.get(k) for k in ("T_r", "T_s", "M_os", "T_eval")},
                     "s_r": ia.rise_time(s[emask], arr[emask, 5], e0),
                     "s_s": ia.settling_time(s[emask], arr[emask, 5], 0.02 * e0),
                     "fit_omega_n_t": m.get("fit_t_omega_n"), "pred_omega_n_t": pred,
                     "ratio_fit_pred": (m["fit_t_omega_n"] / pred) if m.get("fit_t_omega_n") else None,
                     "fit_zeta_t": m.get("fit_t_zeta"),
                     "fit_omega_s": m.get("fit_s_omega_n"), "pred_omega_s": pred / v,
                     "fit_omega_s_times_v0": (m["fit_s_omega_n"] * V) if m.get("fit_s_omega_n") else None,
                     "fit_zeta_s": m.get("fit_s_zeta"), "fit_rms_t": m.get("fit_t_rms_rel"),
                     "max_dev_ey_vs_v0_by_s": dev})
    cols = {"variant": "gains", "speed": "v [m/s]", "T_r": "T_r [s]", "T_s": "T_s^2% [s]", "M_os": "M_os [m]",
            "T_eval": "travel time [s]", "s_r": "rise distance [m]", "s_s": "settling distance [m]",
            "fit_omega_n_t": "fitted omega_n (time) [rad/s]", "pred_omega_n_t": "predicted [rad/s]",
            "ratio_fit_pred": "fitted / predicted", "fit_zeta_t": "fitted zeta (time)",
            "fit_omega_s": "fitted omega_s (distance) [1/m]", "pred_omega_s": "predicted omega_s [1/m]",
            "fit_omega_s_times_v0": "omega_s v0 [rad/s]", "fit_zeta_s": "fitted zeta (distance)",
            "fit_rms_t": "fit RMS / e0", "max_dev_ey_vs_v0_by_s": "max |e_y(s) - e_y,v0(s)| [m]"}
    write_table(folder, "i_speed", rows, cols, md_title="i. Speed and the realized response",
                digits={"speed": 2, "T_r": 2, "T_s": 2, "M_os": 4, "T_eval": 2, "s_r": 3, "s_s": 3,
                        "fit_omega_n_t": 4, "pred_omega_n_t": 4, "ratio_fit_pred": 4, "fit_zeta_t": 4,
                        "fit_omega_s": 4, "pred_omega_s": 4, "fit_omega_s_times_v0": 4, "fit_zeta_s": 4,
                        "fit_rms_t": 4, "max_dev_ey_vs_v0_by_s": "e"},
                md_note=("ECPP at the design point (omega_n, zeta) = (1.030 rad/s, 1), L_d = 1.0 m, start (0.15 m, 0 deg), "
                         "8 m straight path evaluated over 6 m, 30 Hz, constant speed v. 'nominal gains': K_y = "
                         "(omega_n/v0)^2, K_theta = 2 zeta omega_n/v0 with v0 = 0.5 m/s, kept fixed (the definition "
                         "planned for the revision). 'plugin rule': gains recomputed every step at v_g = |v| + eps_v, "
                         "eps_v = 0.05 m/s, with omega_n configured as omega_n (v0 + eps_v)/v0 (the hardware "
                         "implementation). Distance = projected path arc length. Fits: least-squares fit of the "
                         "homogeneous second-order response (e(0) = 0.15 m, zero initial slope) in time and in "
                         "distance over the evaluation interval. Predicted (theory T5): omega_n v/v0 (nominal gains) "
                         "and omega_n (v/v0)(v0 + eps_v)/(v + eps_v) (plugin rule), zeta unchanged; omega_s = "
                         "predicted / v. Last column: largest difference of e_y at equal distance from the v0 run of "
                         "the same variant."))
    _i_figures(folder, out, speeds)
    write_command(folder, "i", args)
    return {"rows": rows}


def _i_figures(folder, out, speeds):
    from matplotlib.lines import Line2D
    cmap = plt.get_cmap("viridis")
    colors = {v: cmap(0.1 + 0.75 * k / max(1, len(speeds) - 1)) for k, v in enumerate(speeds)}
    for name, tag in (("nominal gains", "nominal"), ("plugin rule", "plugin")):
        for axis, xlabel, stem in (("t", r"$t$ [s]", "time"), ("s", r"Distance along the path $s$ [m]", "distance")):
            fig, ax = small_axes(2.4, 1.7)
            for v in speeds:
                if (name, v) not in out:
                    continue
                arr = out[(name, v)][1]
                x = arr[:, 0] if axis == "t" else arr[:, 4] - arr[0, 4]
                ax.plot(x, arr[:, 5], color=colors[v], lw=1.0)
            ax.axhline(0, color="0.6", lw=0.6)
            ax.set_xlim(0, 20 if axis == "t" else 6)
            ax.set_xlabel(xlabel, fontsize=8)
            ax.set_ylabel(r"$e_y$ [m]", fontsize=8)
            fig.tight_layout(pad=0.3)
            save_fig(fig, folder, f"i_{tag}_ey_vs_{stem}")
    fig, ax = small_axes(2.4, 1.7)
    vv = np.linspace(min(speeds), max(speeds), 50)
    for name, color, marker in (("nominal gains", "#1f77b4", "o"), ("plugin rule", "#d62728", "s")):
        ax.plot(vv, [i_predicted_omega_n(v, name) for v in vv], color=color, lw=0.9)
        pts = [(v, out[(name, v)][0].get("fit_t_omega_n")) for v in speeds if (name, v) in out]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], ls="", marker=marker, ms=3.5, mfc="none", mec=color)
    ax.axhline(WN, color="0.6", lw=0.6, ls=":")
    ax.set_xlabel(r"$v$ [m/s]", fontsize=8)
    ax.set_ylabel(r"Realized $\omega_n$ [rad/s]", fontsize=8)
    fig.tight_layout(pad=0.3)
    save_fig(fig, folder, "i_omega_n_vs_speed")
    handles = [Line2D([], [], color=colors[v], lw=1.0, label=f"$v={v:g}$ m/s") for v in speeds]
    handles += [Line2D([], [], color="#1f77b4", marker="o", mfc="none", lw=0.9, label="nominal gains (fit, theory)"),
                Line2D([], [], color="#d62728", marker="s", mfc="none", lw=0.9, label="plugin rule (fit, theory)")]
    legend_strip(folder, "i_legend", handles, ncol=4, width=7.0)


# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(prog="ecpp-paper review", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("item", choices=tuple(FOLDERS) + ("all",))
    ap.add_argument("--out", type=Path, required=True, help="output folder (item subfolders)")
    ap.add_argument("--work", type=Path, default=None, help="raw kernel outputs (default OUT/_work)")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--smoke", action="store_true", help="tiny grids and runs (tests only)")
    args = ap.parse_args(argv)
    args.out = args.out.resolve()
    args.work = (args.work or args.out / "_work").resolve()
    kernel = None
    items = tuple(FOLDERS) if args.item == "all" else (args.item,)
    results = {}
    for item in items:
        t0 = time.time()
        if item in ("a", "b", "d", "e", "f") and kernel is None:
            kernel = Kernel(args.work, args.threads, args.smoke)
        if item == "a":
            results[item] = item_a(args, kernel)
        elif item == "b":
            results[item] = item_b(args, kernel)
        elif item == "c":
            results[item] = item_c(args)
        elif item == "d":
            results[item] = item_d(args, kernel)
        elif item == "e":
            results[item] = item_e(args, kernel)
        elif item == "f":
            results[item] = item_f(args, kernel)
        elif item == "g":
            results[item] = item_g(args)
        elif item == "h":
            results[item] = item_h(args)
        else:
            results[item] = item_i(args)
        print(f"[{item}] done in {time.time() - t0:.1f} s -> {args.out / FOLDERS[item]}", flush=True)
    return results


if __name__ == "__main__":
    main()
