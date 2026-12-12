"""Numerical checks for Table 2 and supplementary sections S2, S3, S5 and S6."""

from __future__ import annotations

import math
from itertools import product

import numpy as np

from . import ieee_access as ia
from . import test3_phase_plane as t3
from .supplement import write_table


def entry_condition(a, b):
    """Bound the determinant in S5 on cells, with a separate tail bound."""
    r = np.linspace(0.0, 2.0, 2001)
    sig = t3.gate(r, 1)
    h = np.hypot(1, r)
    cross = np.maximum(np.abs(a * h), np.abs(a * h - b))
    rhs = 4 * (1 + b * sig)
    if np.any((sig * h * cross) ** 2 >= rhs):
        return False  # a point violating the strict inequality
    # sigma decreases, h increases, and cross is convex in h.
    upper = sig[:-1] * h[1:] * np.maximum(cross[:-1], cross[1:])
    lower = np.minimum(rhs[:-1], rhs[1:])
    # For r >= 2, sigma*(1+r^2) decreases and cross <= (|a|+|b|)*h.
    tail = sig[-1] * h[-1] ** 2 * (abs(a) + abs(b))
    if np.any(upper ** 2 >= lower) or tail ** 2 >= min(rhs[-1], 4):
        raise ArithmeticError("unresolved entry condition")
    return True


def signed_levels(a, b, envelope, r, sigma, potential):
    """S2 closed-form lower bound and numerical minimum on the boundary."""
    p = 1 + min(a, 0) * envelope / 2
    q = 1 + min(b, 0) * envelope / 2
    if min(p, q) <= 0:
        raise ValueError("positive p and q required")
    u = (q*q*(1-p) + q * math.sqrt(q*q*(1-2*p) + 2*p)) / p
    level = p * math.log1p(u) + 2 * q*q / (u + q*q)
    g = 1 + b * (1 + r*r) * sigma / 2
    # U increases, so once U exceeds 2 the remaining tail cannot lower c_ex.
    if potential[-1] <= 2:
        raise ArithmeticError("extend the lateral grid")
    exact = min(2.0, float(np.min(potential + 2 * g*g / (r*r + g*g))))
    return p, q, level, exact


def clip_levels(c, r, potential, zero):
    """S3 first zero-heading clip and sampled levels with positive dV/dt."""
    index = np.flatnonzero(zero >= t3.LIMIT)
    if not index.size:
        return None, None, 0
    lo, hi = r[index[0] - 1], r[index[0]]
    for _ in range(50):
        mid = (lo + hi) / 2
        if abs(t3.raw_command(mid * c.ld, 0, c)) < t3.LIMIT:
            lo = mid
        else:
            hi = mid
    ey = hi * c.ld
    limit = float(t3.lyapunov(ey, 0, c))
    # On V=c, solve for a positive heading. Use the first grid point with
    # U above the clip threshold, where the realized turn cannot cancel U'.
    j = index[0]
    levels = np.arange(math.ceil(limit * 1000), 2000) / 1000
    theta = np.arccos(1 + potential[j] - levels)
    raw = t3.raw_command(r[j] * c.ld, theta, c)
    rate = np.sin(theta) * (zero[j] + np.clip(raw, -t3.LIMIT, t3.LIMIT))
    return ey, limit, int(np.count_nonzero(rate > 0))


def coverage_rows():
    # Normalized lateral coordinate. Beyond r=4, the gate is negligible,
    # 2r/(1+r^2) decreases, and U already exceeds both candidate levels.
    r = np.linspace(0, 4, 40001)
    sigma = t3.gate(r, 1)
    envelope = float(np.max((1 + r*r) * sigma))
    lateral = float(np.max(r * sigma))
    rows = []
    for ld, wn, zeta in product(ia.GRID_LDS, ia.GRID_OMEGAS, ia.GRID_ZETAS):
        c = t3.Config("coverage", 3, ld, wn, zeta)
        gains = ia.Gains(wn, zeta, ld=ld)
        a, b = gains.dKy * ld**2, gains.dKth * ld
        potential = t3.lyapunov(r * ld, 0.0, c)
        p, q, level, exact = signed_levels(a, b, envelope, r, sigma, potential)
        entry = entry_condition(a, b) and t3.LIMIT * ld >= t3.V
        theorem = min(a, b) >= -1e-12
        rear = entry and theorem and t3.LIMIT * ld >= 2 * t3.V
        zero = np.abs(t3.raw_command(r * ld, 0.0, c))
        ey, limit, positive = clip_levels(c, r, potential, zero)
        rows.append(dict(ld=ld, omega_n=wn, zeta=zeta, dKy=gains.dKy, dKtheta=gains.dKth,
                         a=a, b=b, p=p, q=q, theorem1=theorem, c_star=level, c_exact=exact,
                         entry=entry, global_clip=ey is None, rear=rear,
                         peak_zero=float(zero.max()), e_U=ey, U_limit=limit,
                         positive_rate_levels=positive))
    return rows, envelope, lateral


def design_checks(envelope, lateral):
    """S2 and S3 envelopes and S5 backward equilibria at the reference frequency."""
    r = np.linspace(0, 1, 100001)
    sigma = t3.gate(r, 1)
    gains = ia.Gains(t3.WN_REF, 1, ld=1)
    a, b = gains.dKy, gains.dKth
    peak = t3.V * (np.hypot(2*r/(1+r*r), 2/(1+r*r) + b*sigma) + abs(a)*r*sigma)
    angle = math.degrees(math.asin(t3.LIMIT / peak[0]))
    # At theta = pi a nonzero equilibrium requires a*sigma = 2/(1+r^2).
    eq = np.flatnonzero(a*sigma >= 2/(1+r*r))[-1]
    x, g = float(r[eq]), float(sigma[eq])
    det = 2*(1-x*x)/(1+x*x)**2 - a*g + 2*a*x*x*t3.GATE_SLOPE*g*(1-g)
    traces = [2/(1+x*x) + g*ia.Gains(t3.WN_REF, z, ld=1).dKth for z in ia.GRID_ZETAS]
    return dict(M_sigma=envelope, min_a=-2/envelope, m_sigma=lateral,
                peak_omega=float(peak.max()), peak_offset=float(r[peak.argmax()]),
                omega_bound=t3.V*(2 + sigma[0]*abs(b) + lateral*abs(a)),
                last_clipped_offset=float(r[peak > t3.LIMIT][-1]),
                on_path_angles_deg=[angle, 180-angle], eta_star_deg=t3.ETA_STAR_DEG,
                backward_offset=x, unstable_foci=[tr > 0 and tr*tr < 4*det for tr in traces])


def counts(rows):
    local = sum(r["theorem1"] for r in rows)
    clipped = sum(r["theorem1"] and r["global_clip"] for r in rows)
    front = sum(r["entry"] for r in rows)
    return local, len(rows) - local, clipped, local - clipped, front, len(rows) - front


def generate(tables):
    rows, envelope, lateral = coverage_rows()
    t3._write_csv(tables / "supp_coverage.csv", rows)
    t3._write_json(tables / "supp_stability_checks.json", design_checks(envelope, lateral))
    local, signed, clipped, restricted, front, missing = counts(rows)
    write_table(tables, "sim_test1_coverage", "llrrr",
                r"Region & Clipping & Main results & Supplement & Uncovered",
                [[r"$\Omega_c$", "Off", f"Thm. 1 ({local})", rf"S2 ({signed} $\S$)", "0"],
                 [r"$\Omega_c$", "On", f"Cor. 1 ({clipped})", rf"S3 ({signed} $\S$, {restricted} $\dagger$)", "0"],
                 [r"$\mathcal D_{\rm front}$", "Either", f"Thm. 3 ({front})", "--", str(missing)]])

    body = []
    for row in rows:
        cells = [str(row["ld"]), f'{row["omega_n"]:.3f}', "$" + ia._zeta_math(row["zeta"]) + "$",
                 f'{row["dKy"]:+.2f}', f'{row["dKtheta"]:+.2f}', "Thm. 1" if row["theorem1"] else "Prop. S1"]
        cells.extend(f"{math.floor(row[k]*1000)/1000:.3f}" for k in ("c_star", "c_exact"))
        cells.extend(r"$\checkmark$" if row[k] else "--" for k in ("entry", "global_clip", "rear"))
        body.append(cells)
    write_table(tables, "s6_1_coverage", "rrrrrlrrccc",
                r"$L_d$ & $\omega_n$ & $\zeta$ & $\Delta K_y$ & $\Delta K_\theta$ & Result & "
                r"$c^\star$ & $c^\star_{\rm ex}$ & Entry & Clip & $\mathcal D_\star^+$", body)
