"""Shared simulation engine and the Test 1 / Test 4 generators of the ECPP paper.

Test numbers follow the IEEE Access paper: Test 1 is the (omega_n, zeta, L_d)
sweep, Test 4 the method comparison at representative initial conditions.
Test 2 (preview range) lives in ``test2_preview`` and Test 3 (phase-plane
sweep of initial conditions) in ``test3_phase_plane``; both reuse this
engine.

Engine (frozen experiment values)
---------------------------------
* Pure-python unicycle, 30 Hz exact constant-twist update, no LPF (tau = 0).
* v0 = 0.5 m/s and the instantaneous state-update clip is fixed at
  +/-1.5 rad/s.  There is no acceleration or velocity-smoother model.
* Test 1 runs the full frozen grid: omega_n in {0.707107, 1.029884,
  1.414214} rad/s x zeta in {1/sqrt2, 1, sqrt2} x L_d in
  {1.0, 0.5} m at the single fixed initial condition (0.15 m, 0 deg).
  Every omega_n on the axis is a named quantity (PP-equivalent at L_d=1.0,
  the reference design value at L_d=1.0, PP-equivalent at L_d=0.5).
* Test 4 uses the reference design point: L_d = 1.0 m,
  omega_n = omega_n_ref(1.0 m) = 1.029884 rad/s, zeta = 1 (nominal critical
  damping). Its initial conditions are the one-sided
  grid {0, 0.30, 3.0 m} x {0, -90 deg} minus the origin.
* Controllers: PP, DPP, ECPP w/o gate (sigma == 1), ECPP (gated).
* ECPP law  kappa_des = kappa_PP - sigma(e_y) * (dK_y e_y + dK_theta sin e_theta)
      dK_y     = K_y - 2/L_d^2 ,  K_y     = (omega_n / v0)^2
      dK_theta = K_theta - 2/L_d,  K_theta = 2 zeta omega_n / v0
  omega_n is the paper quantity (natural frequency of the local second-order
  error dynamics at v = v0).
* Gate: descending sigmoid of eps_y = (e_y / L_d)^2 ONLY (heading independent),
  with eps_on = 0.10, eps_off = 0.50 (residual p = 0.01). This matches the
  current paper (the gate does not depend on heading error).
* DPP (Wang and Mouri, Trans. JSME 2025): preview points on the vehicle axis
  at L_1 = 2 L_d and L_2, lateral deviations e_p,i measured from the path,
  kappa = -(a1 e_p1 + a2 e_p2).  L_2, a1, a2 follow from the three design
  conditions (natural frequency, damping, and the constant-curvature
  condition a1 L1^2 + a2 L2^2 = 2); see ``controllers.dpp``.
* Paths: straight 8 m (eval goal s = 6.0 m); right-turning arc R = 3.0 m over
  180 deg (positive e_y is the outside) with the first 135 deg
  (eval goal s = R*3pi/4) evaluated so the lookahead never pins at the path
  end.
* PP, DPP, and ECPP all use the package's shared continuous ``PathProjection``
  and arc-length-interpolated carrots.  Stored path-pose orientation is not
  used by the controller.

Metrics (Section VI-A, noise-free -> no smoothing, deterministic -> no +/- std)
---------------------------------------------------------------------------
Over the eval interval (motion start .. s reaches the eval goal, s in [0, goal]):
  bar_e_y, bar_e_theta [deg], T_r (10->90% progress), T_s (2% of E0 band,
  enters-and-stays), M_os (opposite-side excursion after first zero crossing),
  T_m (motion start -> within 0.02 m of the eval goal),
  kappa_max (max |kappa_des|, unclipped),
  sat_ratio (fraction of steps with |omega_raw| >= omega_max before clip).
Failure/robustness fields: goal_reached (goal position reached within TMAX),
  t_end (last simulated time), max_abs_ey / final_abs_ey (divergence probes).

Deliverables (see the two drivers below). Writes to ``generated_preview/`` by
default; ``--apply`` switches to ``generated/``. Does not edit sections/*.tex.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Figure style shared by every paper figure: Times New Roman text and
# STIX (Times-like) math, matching the manuscript body font.
PAPER_RCPARAMS = {
    "pdf.fonttype": 42,  # embed TrueType (Type 42), not Type 3, for IEEE PDF checks
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "Liberation Serif",
                   "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
}
plt.rcParams.update(PAPER_RCPARAMS)

from ..config import EcppConfig
from ..controllers.dpp import calc_dpp_parameters
from ..controllers.gates import gate_abs
from .tracking import simulate_fixed_speed


ROOT = Path.cwd()

# ---------------------------------------------------------------------------
# Engine parameters (current paper values)
# ---------------------------------------------------------------------------
V0 = 0.50            # m/s forward speed
OMEGA_MAX = 1.5      # rad/s instantaneous state-update clip
DT = 1.0 / 30.0      # s control period (30 Hz)
LD = 1.0             # m mutable lookahead used by one simulation run
DPP_FAR_FACTOR = 2.0  # DPP far preview distance L_1 = DPP_FAR_FACTOR * L_d
EPS_ON = 0.10
EPS_OFF = 0.50
GATE_P = 0.01        # sigmoid residual
TMAX = 60.0          # s hard sim cap
CARROT_RULE = "arc"  # fixed: nominal arc-length lookahead

STRAIGHT_LEN = 8.0
STRAIGHT_GOAL = 6.0
ARC_R = 3.0
ARC_TURN = -1.0              # right turn: positive e_y is the outside of the arc
ARC_ANGLE = math.pi          # 180 deg control path
ARC_GOAL = ARC_R * 3.0 * math.pi / 4.0   # evaluate first 135 deg
# Lead-ins before the start: the path continues backward so that the closest
# point is the foot of the normal also behind the start (the arc's lead-in
# closes the circle).
STRAIGHT_LEAD_IN = 8.0       # m
ARC_LEAD_IN = math.pi        # rad

PP_OMEGA_N = math.sqrt(2.0) * V0 / LD


# ---------------------------------------------------------------------------
# Theory constants (documented functions)
# ---------------------------------------------------------------------------
def gate_envelope_error_bound(eps_off=None, ld=None):
    """Representative error scale at eps_off; not a zero-compensation boundary."""
    eps_off = EPS_OFF if eps_off is None else eps_off
    ld = LD if ld is None else ld
    return math.sqrt(eps_off) * ld


def omega_n_max(zeta, ebar, sbar=0.0, kappa_ref=0.0,
                v=None, omega_max=None):
    """Nominal-model rate criterion (legacy function name retained).

        omega_n_max(zeta; ebar, sbar)
            = (v/ebar) * (-zeta sbar + sqrt(zeta^2 sbar^2 + ebar w_budget / v))

    with w_budget = omega_max - v |kappa_ref| (straight: kappa_ref = 0).
    With sbar=0 and the representative gate error scale this gives the
    paper's omega_n,ref. It is a reference for tuning, not a non-saturation
    guarantee for the nonlinear closed loop."""
    v = V0 if v is None else v
    omega_max = OMEGA_MAX if omega_max is None else omega_max
    w_budget = omega_max - v * abs(kappa_ref)
    disc = zeta * zeta * sbar * sbar + ebar * w_budget / v
    return (abs(v) / ebar) * (-zeta * sbar + math.sqrt(disc))


EBAR_G = gate_envelope_error_bound()                 # 0.7071 m
OMEGA_N_MAX = omega_n_max(1.0, EBAR_G, sbar=0.0)


def configure(omega_max=None, ld=None, tmax=None, carrot_rule=None):
    """Reconfigure L_d, horizon, and representative conditions.

    ``omega_max`` remains as a compatibility argument but accepts only the
    fixed 1.5 rad/s state-update clip.
    """
    global OMEGA_MAX, LD, TMAX, CARROT_RULE
    global PP_OMEGA_N, EBAR_G, OMEGA_N_MAX
    if omega_max is not None:
        if not math.isclose(float(omega_max), 1.5, abs_tol=1e-12):
            raise ValueError(
                "paper simulation state updates use a fixed +/-1.5 rad/s clip"
            )
        OMEGA_MAX = 1.5
    if ld is not None:
        LD = float(ld)
    if tmax is not None:
        TMAX = float(tmax)
    if carrot_rule is not None:
        if carrot_rule != "arc":
            raise ValueError(f"unknown carrot rule: {carrot_rule!r}")
        CARROT_RULE = carrot_rule
    PP_OMEGA_N = math.sqrt(2.0) * V0 / LD
    EBAR_G = gate_envelope_error_bound()
    OMEGA_N_MAX = omega_n_max(1.0, EBAR_G, sbar=0.0)


def worst_effective_error(ld=None, ebar=None):
    """Lateral error inside the gate envelope that maximizes the effective
    (gated) compensation magnitude sigma(e) * e. This is the closed-loop
    worst case the rate bound protects: at the mild local step (e=0.3 m) the
    error is too small and at large e the gate is closed, so this intermediate
    error is where an over-designed omega_n actually saturates the command."""
    ld = LD if ld is None else ld
    ebar = EBAR_G if ebar is None else ebar
    es = np.linspace(1e-3, ebar, 2000)
    prod = np.array([_gate_scalar((e / ld) ** 2) * e for e in es])
    return float(es[int(np.argmax(prod))])


def _gate_scalar(eps):
    return sigmoid_desc(eps)


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
class StraightPath:
    key = "straight"
    name = "Straight path"

    def __init__(self, length=STRAIGHT_LEN, goal=STRAIGHT_GOAL):
        self.length = length
        self.goal = goal

    def point(self, s):
        s = float(np.clip(s, 0, self.length))
        return np.array([s, 0.0])

    def theta(self, s):
        return 0.0

    def curvature(self, s):
        return 0.0

    def closest_s(self, p):
        return float(np.clip(p[0], 0, self.length))

    def sample(self, n=400):
        ss = np.linspace(0, self.goal, n)
        return np.array([self.point(s) for s in ss])

    def control_polyline(self):
        return np.array([[0.0, 0.0], [self.length, 0.0]], dtype=float)

    def lead_in_polyline(self):
        return np.array([[-STRAIGHT_LEAD_IN, 0.0]], dtype=float)


class ArcPath:
    key = "arc"
    name = "Constant-curvature arc"

    def __init__(self, R=ARC_R, angle=ARC_ANGLE, goal=ARC_GOAL, turn=ARC_TURN):
        self.R = R
        self.angle = angle
        self.length = R * angle
        self.goal = goal
        # +1: left turn (positive e_y is the inside); -1: right turn
        # (positive e_y is the outside).
        self.turn = 1.0 if float(turn) >= 0.0 else -1.0

    def point(self, s):
        s = float(np.clip(s, 0, self.length))
        a = s / self.R
        return np.array([
            self.R * math.sin(a),
            self.turn * self.R * (1.0 - math.cos(a)),
        ])

    def theta(self, s):
        s = float(np.clip(s, 0, self.length))
        return self.turn * s / self.R

    def curvature(self, s):
        return self.turn / self.R

    def closest_s(self, p):
        v = np.array([p[0], p[1] - self.turn * self.R])
        ang = math.atan2(v[1], v[0])
        a = self.turn * ang + math.pi / 2.0
        return float(np.clip(self.R * a, 0, self.length))

    def sample(self, n=400):
        ss = np.linspace(0, self.goal, n)
        return np.array([self.point(s) for s in ss])

    def control_polyline(self):
        # The controller itself is sampling-density invariant; this resolution
        # only approximates the analytic circle supplied by this paper driver.
        count = max(2, int(math.ceil(self.length / 0.005)) + 1)
        ss = np.linspace(0.0, self.length, count)
        return np.array([self.point(s) for s in ss], dtype=float)

    def lead_in_polyline(self):
        # The same circle before the start (s < 0), same vertex spacing.
        length = self.R * ARC_LEAD_IN
        count = int(math.ceil(length / 0.005))
        a = np.linspace(-length, 0.0, count + 1)[:-1] / self.R
        return np.column_stack([self.R * np.sin(a), self.turn * self.R * (1.0 - np.cos(a))])


# ---------------------------------------------------------------------------
# Shared controller adapter
# ---------------------------------------------------------------------------
def dpp_parameters(omega_n, zeta, v=None, ld=None, far_factor=None):
    """DPP preview distances and coefficients (Wang-Mouri design pattern 3).

    Returns ``(L1, L2, a1, a2, v_gain)`` from the same controller function the
    simulation uses, so the paper tables and the closed loop cannot drift.
    Raises ``ValueError`` when the design point has no admissible near
    preview distance.
    """

    v = V0 if v is None else v
    ld = LD if ld is None else ld
    far_factor = DPP_FAR_FACTOR if far_factor is None else far_factor
    config = EcppConfig(
        lookahead_m=float(ld),
        v_max=abs(float(v)),
        ecpp_omega_n=float(omega_n),
        ecpp_zeta=float(zeta),
        dpp_omega_n=float(omega_n),
        dpp_zeta=float(zeta),
        dpp_far_factor=float(far_factor),
    )
    return calc_dpp_parameters(config)


class Gains:
    """Design gains recorded with a trace for analysis overlays.

    Both controllers use the natural frequency at the nominal speed."""

    def __init__(self, omega_n, zeta, v=None, ld=None):
        v = V0 if v is None else v
        ld = LD if ld is None else ld
        self.omega_n = omega_n
        self.zeta = zeta
        self.v_gain = v
        self.Ky = (omega_n / abs(v)) ** 2
        self.Kth = 2.0 * zeta * omega_n / abs(v)
        self.Ky_pp = 2.0 / ld**2
        self.Kth_pp = 2.0 / ld
        self.dKy = self.Ky - self.Ky_pp
        self.dKth = self.Kth - self.Kth_pp
        # DPP geometry exists only where the paper's three conditions admit a
        # positive near preview distance; other cells simply record None.
        self.L1 = self.L2 = self.a1 = self.a2 = None
        try:
            self.L1, self.L2, self.a1, self.a2, _ = dpp_parameters(
                omega_n, zeta, v=v, ld=ld
            )
        except ValueError:
            pass


def sigmoid_desc(eps, eps_on=EPS_ON, eps_off=EPS_OFF, p=GATE_P):
    return gate_abs(eps, eps_on, eps_off, p)


def gate(ey, ld=None):
    """e_y-only gate (heading independent)."""

    ld = LD if ld is None else ld
    return sigmoid_desc((ey / ld) ** 2)


SIMULATION_OPTIONS = ("gate_error_on", "gate_error_off", "gate_residual",
                      "gate_mode", "speed_regulation", "actuator", "control_period", "horizon")


def simulate(path, method, omega_n, zeta, ey0, eth0, **options):
    """Return the legacy table layout using the canonical package controller.

    The columns are t, x, y, psi, path_s, e_y, e_psi, kappa, omega_cmd,
    omega_raw, sigma; :func:`simulate_trace` returns the full trace."""

    trace, gains = simulate_trace(path, method, omega_n, zeta, ey0, eth0, **options)
    rows = np.column_stack(
        [
            trace.time,
            trace.pose,
            trace.path_s,
            trace.e_y,
            trace.e_psi,
            trace.curvature,
            trace.omega_cmd,
            trace.omega_raw,
            trace.sigma,
        ]
    )
    return rows, gains


def simulate_trace(path, method, omega_n, zeta, ey0, eth0, **options):
    """Run one simulation and return ``(PaperTrace, Gains)``.

    Optional gate settings, control period and actuator model are used
    by the supplementary simulations."""

    unknown = set(options) - set(SIMULATION_OPTIONS)
    if unknown:
        raise TypeError(f"unknown simulation options: {sorted(unknown)}")
    options = dict(options)
    dt = options.pop("control_period", DT)
    t_max = options.pop("horizon", TMAX)
    gains = Gains(omega_n, zeta)
    trace = simulate_fixed_speed(
        path=path.control_polyline(),
        method=method,
        lookahead_m=LD,
        omega_n=float(omega_n),
        zeta=zeta,
        e_y0=ey0,
        e_psi0=eth0,
        speed=V0,
        omega_limit=OMEGA_MAX,
        dt=dt,
        t_max=t_max,
        goal_arc_length=path.goal,
        goal_position=path.point(path.goal),
        goal_tolerance=0.02,
        lead_in=path.lead_in_polyline(),
        **options,
    )
    return trace, gains


# ---------------------------------------------------------------------------
# Metrics (Section VI-A, no smoothing)
# ---------------------------------------------------------------------------
def evaluation_mask(s, goal):
    """Steps from the start up to the first step whose arc length passes
    ``goal``.  Steps behind the start (s < 0) belong to it; a later return
    below the goal does not."""
    mask = np.ones(len(s), dtype=bool)
    passed = np.flatnonzero(np.asarray(s) > goal)
    if len(passed):
        mask[passed[0]:] = False
    return mask


def rise_time(t_rel, e, e0):
    a = np.abs(e)
    i90 = np.where(a <= 0.9 * abs(e0))[0]
    i10 = np.where(a <= 0.1 * abs(e0))[0]
    if len(i90) == 0 or len(i10) == 0:
        return None
    return float(t_rel[i10[0]] - t_rel[i90[0]])


def settling_time(t_rel, e, band):
    if len(e) == 0:
        return None
    viol = np.where(np.abs(e) > band)[0]
    if len(viol) == 0:
        return float(t_rel[0])
    if viol[-1] == len(e) - 1:
        return None
    return float(t_rel[viol[-1] + 1])


def overshoot(e, e0):
    sgn = math.copysign(1.0, e0)
    crossed = np.where(sgn * e < 0.0)[0]
    if len(crossed) == 0:
        return 0.0
    return float(max(0.0, np.max(-sgn * e[crossed[0]:])))


def second_order_response(t, e0, wn, z):
    """Homogeneous response of the designed second-order model.

    ``wn`` and ``z`` are the nominal design values, not fitted to a trace.
    """
    return second_order_response_with_initial_rate(t, e0, 0.0, wn, z)


def second_order_response_with_initial_rate(t, e0, e_dot0, wn, z):
    """Linear response of the designed model with an initial rate.

    ``wn`` is the paper's natural frequency (defined at v0).  The poles are
    computed from the target gains at nominal speed. Nonlinear geometry,
    the actual sigmoid, sampling, and saturation are absent from this model.
    """

    t = np.asarray(t, dtype=float)
    gains = Gains(wn, z)
    natural = abs(V0) * math.sqrt(gains.Ky)
    damping = abs(V0) * gains.Kth / (2.0 * natural)
    if damping < 1.0 - 1e-9:
        wd = natural * math.sqrt(1.0 - damping * damping)
        sine_coefficient = (e_dot0 + damping * natural * e0) / wd
        return np.exp(-damping * natural * t) * (
            e0 * np.cos(wd * t) + sine_coefficient * np.sin(wd * t)
        )
    if abs(damping - 1.0) <= 1e-9:
        return np.exp(-natural * t) * (
            e0 + (e_dot0 + natural * e0) * t
        )
    rt = natural * math.sqrt(damping * damping - 1.0)
    r1, r2 = -damping * natural + rt, -damping * natural - rt
    c1 = (e_dot0 - r2 * e0) / (r1 - r2)
    c2 = e0 - c1
    return c1 * np.exp(r1 * t) + c2 * np.exp(r2 * t)


def run_metrics(path, method, omega_n, zeta, ey0, eth0, **options):
    """Simulate one run and return metrics + eval-sliced arrays.

    Simulation options are passed through to :func:`simulate`."""
    arr, g = simulate(path, method, omega_n, zeta, ey0, eth0, **options)
    t = arr[:, 0]
    s = arr[:, 4]
    ey = arr[:, 5]
    eth = arr[:, 6]
    kappa = arr[:, 7]
    omega_raw = arr[:, 9]

    e0 = ey0 if abs(ey0) > 1e-9 else 0.0
    emask = evaluation_mask(s, path.goal)
    te, eye, ethe = t[emask], ey[emask], eth[emask]
    ke, ore = kappa[emask], omega_raw[emask]
    oce = arr[emask, 8]
    sigmae = arr[emask, 10]
    t_rel = te - te[0] if len(te) else te

    m = {"omega_n": omega_n, "zeta": zeta, "ey0": ey0,
         "eth0_deg": round(math.degrees(eth0))}
    if len(te) == 0:
        return m, arr, g

    m["bar_e_y"] = float(np.mean(np.abs(eye)))
    m["bar_e_theta_deg"] = float(np.degrees(np.mean(np.abs(ethe))))
    integrate = getattr(np, "trapezoid", None)
    if integrate is None:  # NumPy < 2.0 on the paper-generation host
        integrate = np.trapz
    m["iae_e_y"] = float(integrate(np.abs(eye), te))
    m["kappa_max"] = float(np.max(np.abs(ke)))
    m["sat_ratio"] = float(np.mean(np.abs(ore) >= OMEGA_MAX))
    m["peak_omega_ratio"] = float(np.max(np.abs(ore)) / OMEGA_MAX)
    m["omega_raw_max"] = float(np.max(np.abs(ore)))
    m["omega_cmd_max"] = float(np.max(np.abs(oce)))
    m["omega_raw_rate_max"] = (
        float(np.max(np.abs(np.diff(ore)) / options.get("control_period", DT)))
        if len(ore) > 1 else 0.0
    )
    m["sigma_min"] = float(np.min(sigmae))
    m["sigma_max"] = float(np.max(sigmae))

    goal_xy = path.point(path.goal)
    goal_distances = np.linalg.norm(arr[:, 1:3] - goal_xy, axis=1)
    goal_idx = np.where(goal_distances <= 0.02)[0]
    m["T_m"] = float(t[goal_idx[0]] - t[0]) if len(goal_idx) else None
    m["goal_reached"] = bool(len(goal_idx))
    # The straight and arc control paths deliberately extend beyond the
    # reported interval so the carrot never pins at its endpoint.  Therefore
    # completing the evaluation interval means crossing its arc-length
    # section, not necessarily passing within 2 cm of that virtual point.
    eval_idx = np.where(s >= path.goal - 0.02)[0]
    m["evaluation_completed"] = bool(len(eval_idx) or len(goal_idx))
    if len(eval_idx):
        m["T_eval"] = float(t[eval_idx[0]] - t[0])
    elif len(goal_idx):
        m["T_eval"] = float(t[goal_idx[0]] - t[0])
    else:
        m["T_eval"] = None
    m["t_end"] = float(t[-1])
    m["max_abs_ey"] = float(np.max(np.abs(ey)))
    m["final_abs_ey"] = float(abs(ey[-1]))

    if abs(e0) > 1e-9:
        m["T_r"] = rise_time(t_rel, eye, e0)
        m["T_s"] = settling_time(t_rel, eye, 0.02 * abs(e0))
        m["T_s_10"] = settling_time(t_rel, eye, 0.10 * abs(e0))
        m["T_s_05"] = settling_time(t_rel, eye, 0.05 * abs(e0))
        m["T_s_02"] = m["T_s"]
        m["M_os"] = overshoot(eye, e0)
    else:
        m["T_r"] = None
        m["T_s"] = None
        m["T_s_10"] = None
        m["T_s_05"] = None
        m["T_s_02"] = None
        m["M_os"] = None
    return m, arr, g


# ---------------------------------------------------------------------------
# LaTeX helpers
# ---------------------------------------------------------------------------
def f(x, d, none="--"):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return none
    return f"{x:.{d}f}"


def cond_encode(ey0, eth0_deg):
    eyt = f"ey{ey0:.2f}".replace(".", "p")
    if eth0_deg == 0:
        et = "epsi0"
    else:
        et = f"epsim{abs(int(eth0_deg))}"
    return f"{eyt}_{et}"


# ---------------------------------------------------------------------------
# Reference settings shared by Fig. 1 and Tests 1 to 4.
# ---------------------------------------------------------------------------
SPEED_LD = 1.0
SPEED_COND = (0.30, 0.0)
SPEED_ZETA = 1.0 / math.sqrt(2.0)
SPEED_PP_OMEGA_N = math.sqrt(2.0) * V0 / SPEED_LD
SPEED_EBAR_G = math.sqrt(EPS_OFF) * SPEED_LD
SPEED_OMEGA_N_MAX = omega_n_max(SPEED_ZETA, SPEED_EBAR_G, sbar=0.0)

GRID_LD_SHORT = 0.5
GRID_PP_OMEGA_N_LD05 = math.sqrt(2.0) * V0 / GRID_LD_SHORT

# ---------------------------------------------------------------------------
# Frozen TEST 1 design: full (omega_n, zeta, L_d) grid at one fixed initial
# condition.  Every omega_n column is a named quantity, not a tuned value
#   0.707107 rad/s = PP-equivalent omega_n = sqrt(2) v0 / L_d at L_d = 1.0 m
#   1.029884 rad/s = reference design value omega_n,ref at L_d = 1.0 m
#   1.414214 rad/s = PP-equivalent omega_n at L_d = 0.5 m
# The fixed initial condition keeps the gate nearly fully on for BOTH lookaheads
# ((0.15/0.5)^2 = 0.09 < eps_on = 0.10), so every cell starts in the linear
# nominal-design region; saturation phenomenology is exercised by the far
# test-4 conditions instead.  Test 1 is a parameter study only; it does not
# select the test-4 operating point.
# ---------------------------------------------------------------------------
GRID_LDS = (1.0, GRID_LD_SHORT)
GRID_COND = (0.15, 0.0)
GRID_ZETAS = (1.0 / math.sqrt(2.0), 1.0, math.sqrt(2.0))
GRID_OMEGAS = (SPEED_PP_OMEGA_N, SPEED_OMEGA_N_MAX, GRID_PP_OMEGA_N_LD05)
GRID_OMEGA_NAMES = (
    "pp_equivalent_ld_1p0",
    "omega_n_max_ld_1p0",
    "pp_equivalent_ld_0p5",
)


def _ld_tag(ld):
    return f"ld{round(ld * 100):03d}"


def _omega_tag(omega_n):
    return f"w{round(omega_n * 1000):04d}"


def _zeta_tag(zeta):
    return f"z{round(zeta * 1000):04d}"


def _zeta_math(zeta):
    if math.isclose(zeta, 1.0 / math.sqrt(2.0), abs_tol=1e-9):
        return r"1/\sqrt{2}"
    if math.isclose(zeta, math.sqrt(2.0), abs_tol=1e-9):
        return r"\sqrt{2}"
    return f"{zeta:g}"


def _run_test1_grid_block(ld, trace_dir):
    """Simulate the 3x3 (omega_n, zeta) block of the test-1 grid at one L_d."""

    configure(ld=ld)
    path = StraightPath()
    ey0, eth0 = GRID_COND
    pp_cfg = PP_OMEGA_N
    bound = OMEGA_N_MAX
    pp_metric, pp_arr, _ = run_metrics(
        path, "PP", pp_cfg, 1.0 / math.sqrt(2.0), ey0, eth0
    )
    rows = []
    traces = {}
    control_dev = None
    for omega_n, omega_name in zip(GRID_OMEGAS, GRID_OMEGA_NAMES):
        for zeta in GRID_ZETAS:
            metric, arr, _ = run_metrics(
                path, "ECPP", omega_n, zeta, ey0, eth0
            )
            key = f"{_ld_tag(ld)}_{_omega_tag(omega_n)}_{_zeta_tag(zeta)}"
            row = dict(metric)
            row["key"] = key
            row["ld"] = ld
            row["omega_name"] = omega_name
            row["lambda"] = omega_n / pp_cfg
            row["in_bound"] = bool(omega_n <= bound + 1e-9)
            row["pp_equivalent"] = bool(
                math.isclose(omega_n, pp_cfg, rel_tol=0.0, abs_tol=1e-9)
                and math.isclose(
                    zeta, 1.0 / math.sqrt(2.0), rel_tol=0.0, abs_tol=1e-9
                )
            )
            if row["pp_equivalent"]:
                steps = min(len(arr), len(pp_arr))
                control_dev = float(
                    np.max(np.abs(arr[:steps, 1:4] - pp_arr[:steps, 1:4]))
                )
                if len(arr) != len(pp_arr) or control_dev > 1e-9:
                    raise RuntimeError(
                        "negative control failed: the PP-equivalent ECPP "
                        f"cell {key} deviates from PP by {control_dev:.3e}"
                    )
            rows.append(row)
            traces[key] = arr
            np.savetxt(
                trace_dir / f"sim_test1_grid_{key}.csv",
                arr,
                delimiter=",",
                header=(
                    "t,x,y,psi,path_s,e_y,e_psi,kappa,omega_cmd,"
                    "omega_raw,sigma"
                ),
                comments="",
                fmt="%.9g",
            )
    block = {
        "lookahead_m": ld,
        "omega_n_pp": pp_cfg,
        "omega_n_max": bound,
        "lambda_max": bound / pp_cfg,
        "pp_negative_control_max_dev": control_dev,
        "pp_row": dict(pp_metric),
        "rows": rows,
    }
    return block, traces


def _write_test1_grid_table(path_out, blocks):
    """Write the combined table and compact per-lookahead companion tables."""

    lines = [
        r"\begin{tabular}{@{}rlrrrrrrr@{}}",
        r"\toprule",
        (
            r"$\omega_n$ [rad/s] & $\zeta$ & $\lambda$ & $\bar e_y$ [m] & "
            r"$\bar e_\theta$ [$^\circ$] & $T_r$ [s] & $T_s^{2\%}$ [s] & "
            r"$M_\mathrm{os}$ [m] & $\kappa_{\max}$ [1/m] \\"
        ),
        r"\midrule",
    ]
    first_block = True
    for ld in GRID_LDS:
        block = blocks[ld]
        if not first_block:
            lines.append(r"\midrule")
        first_block = False
        lines.append(
            r"\multicolumn{9}{@{}l}{$L_d=" + f"{ld:.1f}"
            + r"\,\mathrm{m}$:\ $\omega_{n,\mathrm{PP}}="
            + f"{block['omega_n_pp']:.3f}"
            + r"$, $\omega_{n,\mathrm{ref}}=" + f"{block['omega_n_max']:.3f}"
            + r"\,\mathrm{rad/s}$} \\"
        )
        block_start = len(lines)
        pp = block.get("pp_row")
        if pp is not None:
            lines.append(" & ".join([
                r"\multicolumn{3}{@{}l}{PP}",
                f(pp.get("bar_e_y"), 3),
                f(pp.get("bar_e_theta_deg"), 2),
                f(pp.get("T_r"), 2, none="n/r"),
                f(pp.get("T_s_02"), 2, none="n/r"),
                f(pp.get("M_os"), 4),
                f(pp.get("kappa_max"), 2),
            ]) + r"\\")
            lines.append(r"\addlinespace[1pt]")
        previous_omega = None
        for row in block["rows"]:
            if previous_omega is not None and row["omega_n"] != previous_omega:
                lines.append(r"\addlinespace[1pt]")
            previous_omega = row["omega_n"]
            omega_cell = f"{row['omega_n']:.3f}"
            if not row["in_bound"]:
                omega_cell += r"$^{\dagger}$"
            if row["lambda"] < 1.0 - 1e-12:
                omega_cell += r"$^\S$"
            zeta_cell = "$" + _zeta_math(row["zeta"]) + "$"
            if row["pp_equivalent"]:
                zeta_cell += r" (=PP)"
            lines.append(" & ".join([
                omega_cell,
                zeta_cell,
                f(row["lambda"], 2),
                f(row.get("bar_e_y"), 3),
                f(row.get("bar_e_theta_deg"), 2),
                f(row.get("T_r"), 2, none="n/r"),
                f(row.get("T_s_02"), 2, none="n/r"),
                f(row.get("M_os"), 4),
                f(row.get("kappa_max"), 2),
            ]) + r"\\")
        split_lines = [
            r"\begin{tabular}{@{}rlrrrrrrr@{}}",
            r"\toprule",
            r"\shortstack{$\omega_n$\\{[rad/s]}} & $\zeta$ & $\lambda$ & "
            r"\shortstack{$\bar e_y$\\{[m]}} & "
            r"\shortstack{$\bar e_\theta$\\{[$^\circ$]}} & "
            r"\shortstack{$T_r$\\{[s]}} & "
            r"\shortstack{$T_s^{2\%}$\\{[s]}} & "
            r"\shortstack{$M_\mathrm{os}$\\{[m]}} & "
            r"\shortstack{$\kappa_{\max}$\\{[1/m]}} \\",
            r"\midrule",
            *lines[block_start:],
            r"\bottomrule", r"\end{tabular}", "",
        ]
        split_path = path_out.with_name(f"{path_out.stem}_{_ld_tag(ld)}{path_out.suffix}")
        split_path.write_text("\n".join(split_lines), encoding="utf-8")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    path_out.write_text("\n".join(lines), encoding="utf-8")


def _plot_test1_response(ax, row, arr, color):
    """Overlay the unfitted nominal response on the unchanged evaluation trace."""
    time = arr[:, 0]
    reference = second_order_response_with_initial_rate(
        time, GRID_COND[0], V0 * math.sin(GRID_COND[1]),
        row["omega_n"], row["zeta"],
    )
    from matplotlib import patheffects
    actual_line, = ax.plot(time, arr[:, 5], color=color, ls="-", lw=1.4)
    reference_line, = ax.plot(
        time, reference, color="0.15", ls=(0, (4, 3)), lw=0.9, zorder=3,
        path_effects=[patheffects.Stroke(linewidth=1.8, foreground="white"),
                      patheffects.Normal()],
    )
    if row["pp_equivalent"]:
        ax.text(0.98, 0.95, rf"$\omega_n={row['omega_n']:.3f}$ (=PP)",
                transform=ax.transAxes, ha="right", va="top", fontsize=7,
                color="0.25")
    return actual_line, reference_line


def _fig_test1_grid(fig_dir, blocks, traces):
    """Fig. 4 panels grouped by L_d and zeta, with one curve per frequency."""

    plt.rcParams.update({"font.size": 8})
    colors = plt.get_cmap("viridis")(
        np.linspace(0.15, 0.85, len(GRID_OMEGAS))
    )
    from matplotlib.lines import Line2D
    frequency_handles = [
        Line2D([], [], color=color, lw=1.4,
               label=rf"$\omega_n={omega_n:.3f}$ rad/s")
        for omega_n, color in zip(GRID_OMEGAS, colors)
    ]
    style_handles = [
        Line2D([], [], color="0.3", lw=1.4, ls="-", label="Simulation"),
        Line2D([], [], color="0.15", lw=0.9, ls=(0, (4, 3)), label="Nominal model"),
    ]
    legend_handles = frequency_handles + style_handles
    # The manuscript assembles the grid from one file per cell with LaTeX
    # sub-captions "(a) L_d = ..., zeta = ..." (no parameter text inside the
    # panels) and a legend strip above the panels.
    legend_fig = plt.figure(figsize=(7.1, 0.22))
    legend_fig.legend(handles=legend_handles, loc="center", ncol=5,
                      fontsize=7, frameon=False, columnspacing=1.2)
    for ext in ("pdf", "png"):
        legend_fig.savefig(fig_dir / f"sim_test1_grid_legend.{ext}", dpi=300,
                           bbox_inches="tight", pad_inches=0.02)
    plt.close(legend_fig)
    for ld in GRID_LDS:
        rows_by_cell = {
            (round(r["omega_n"], 6), round(r["zeta"], 6)): r
            for r in blocks[ld]["rows"]
        }
        for zeta in GRID_ZETAS:
            pfig, pax = plt.subplots(figsize=(2.35, 1.2))
            for omega_n, color in zip(GRID_OMEGAS, colors):
                row = rows_by_cell[(round(omega_n, 6), round(zeta, 6))]
                arr = traces[row["key"]]
                _plot_test1_response(pax, row, arr, color)
            pax.axhline(0.0, color="0.65", lw=0.6)
            pax.grid(True, color="0.9", lw=0.5)
            pax.tick_params(labelsize=7)
            pax.set_xlim(0.0, 12.0)
            pax.set_ylim(-0.02, 0.16)
            pax.set_yticks([0, 0.05, 0.10, 0.15])
            pax.set_xlabel(r"$t$ [s]", fontsize=8)
            pax.set_ylabel(r"$e_y$ [m]", fontsize=8)
            pfig.tight_layout(pad=0.3)
            stem = f"sim_test1_grid_{_ld_tag(ld)}_{_zeta_tag(zeta)}"
            for ext in ("pdf", "png"):
                pfig.savefig(fig_dir / f"{stem}.{ext}", dpi=300,
                             bbox_inches="tight", pad_inches=0.02)
            plt.close(pfig)


def run_test1(table_dir, fig_dir, trace_dir=None):
    """Run the frozen full-grid (omega_n, zeta, L_d) parameter study."""

    from .coverage import generate

    generate(table_dir)
    trace_dir = table_dir.parent / "traces" if trace_dir is None else trace_dir
    trace_dir.mkdir(parents=True, exist_ok=True)
    blocks = {}
    traces = {}
    for ld in GRID_LDS:
        block, block_traces = _run_test1_grid_block(ld, trace_dir)
        blocks[ld] = block
        traces.update(block_traces)

    _write_test1_grid_table(table_dir / "sim_test1_grid_results.tex", blocks)
    _fig_test1_grid(fig_dir, blocks, traces)

    out = {
        "meta": {
            "v0": V0,
            "dt": DT,
            "control_rate_hz": 1.0 / DT,
            "omega_max": OMEGA_MAX,
            "acceleration_model": None,
            "clip_semantics": "instantaneous_state_update_only",
            "carrot_rule": "continuous_arc_length",
            "design": "full_grid_single_initial_condition",
            "initial_condition": [GRID_COND[0], math.degrees(GRID_COND[1])],
            "initial_condition_rule": (
                "fixed absolute (e_y, e_theta); e_y=0.15 m keeps the gate "
                "nearly fully on for both lookaheads ((0.15/0.5)^2 = 0.09 < "
                "eps_on = 0.10)"
            ),
            "omega_axis": {
                name: omega
                for name, omega in zip(GRID_OMEGA_NAMES, GRID_OMEGAS)
            },
            "reference_model": {
                "equation": "e_y'' + 2*zeta*omega_n*e_y' + omega_n**2*e_y = 0",
                "parameters": "the configured nominal omega_n and zeta of each cell",
                "initial_error_m": GRID_COND[0],
                "initial_error_rate_mps": V0 * math.sin(GRID_COND[1]),
                "time_samples": "same evaluation times as each simulation trace",
                "fitted_to_observations": False,
                "line_styles": {
                    "simulation": "frequency-colored solid",
                    "nominal": "black dashed with white outline",
                },
            },
            "reference_design_value": (
                "legacy keys omega_n_max, lambda_max, and in_bound refer to "
                "the approximate reference design value, not a guaranteed limit"
            ),
            "zetas": list(GRID_ZETAS),
            "lookaheads_m": list(GRID_LDS),
            "cell_count": (
                len(GRID_LDS) * len(GRID_OMEGAS) * len(GRID_ZETAS)
            ),
        },
        "blocks": {_ld_tag(ld): blocks[ld] for ld in GRID_LDS},
    }
    (table_dir / "sim_test1_metrics.json").write_text(
        json.dumps(_clean(out), indent=2), encoding="utf-8"
    )
    return out


# ---------------------------------------------------------------------------
# TEST 4 : method comparison on straight and smooth R=3 m arc
# ---------------------------------------------------------------------------
TEST4_METHODS = ["PP", "DPP", "ECPP w/o gate", "ECPP"]
# Operating point shared with Test 2: the
# reference design value at L_d = 1.0 m with nominal critical damping.
TEST4_LD = SPEED_LD
TEST4_OMEGA_N = SPEED_OMEGA_N_MAX
TEST4_ZETA = 1.0
# One-sided initial-condition grid minus the trivial origin.  Mirror-symmetric
# negative offsets / positive headings are omitted.  e_y = 0 rows exercise the
# pure-heading response, where the e_y-driven gate starts fully open and the
# initial-error-normalized transient metrics (T_r, T_s, M_os) are undefined.
TEST4_EY0S = (0.0, 0.30, 3.0)
TEST4_ETH0_DEGS = (0.0, -90.0)
TEST4_CONDS = [
    (ey0, math.radians(deg))
    for ey0 in TEST4_EY0S
    for deg in TEST4_ETH0_DEGS
    if not (ey0 == 0.0 and deg == 0.0)
]
METHOD_COLORS = {"PP": "#d62728", "DPP": "#1f77b4",
                 "ECPP w/o gate": "#2ca02c", "ECPP": "#9467bd"}


def write_test4_table(path_out, results, conds=None, two_line_header=False):
    """Write the compact method-comparison table for one path.

    ``--`` marks metrics that are undefined by construction (the
    initial-error-normalized transients when e_y(0) = 0); ``n/r`` marks
    metrics whose event was not reached inside the evaluation interval.
    The two-line header separates symbols and units.
    """
    if two_line_header:
        header = [
            r"Method & $\bar e_y$ & $\bar e_\theta$ & $T_r$ & $T_s^{2\%}$ & "
            r"$M_\mathrm{os}$ & $\kappa_{\max}$ & Sat. \\",
            r" & [m] & [$^\circ$] & [s] & [s] & [m] & [1/m] & [\%] \\",
        ]
    else:
        header = [
            r"Method & $\bar e_y$ [m] & $\bar e_\theta$ [$^\circ$] & "
            r"$T_r$ [s] & $T_s^{2\%}$ [s] & $M_\mathrm{os}$ [m] & "
            r"$\kappa_{\max}$ [1/m] & Sat. [\%] \\",
        ]
    lines = [r"\begin{tabular}{@{}lrrrrrrr@{}}", r"\toprule", *header, r"\midrule"]
    first = True
    for (ey0, eth0) in (TEST4_CONDS if conds is None else conds):
        if not first:
            lines.append(r"\addlinespace[1pt]")
        first = False
        deg = round(math.degrees(eth0))
        undefined = abs(ey0) <= 1e-9
        none = "--" if undefined else "n/r"
        lines.append(
            r"\multicolumn{8}{@{}l}{$e_y(0)=" + f"{ey0:.2f}" +
            r"\,\mathrm{m},\ e_\theta(0)=" + f"{deg}" + r"^\circ$} \\")
        for method in TEST4_METHODS:
            m = results[(method, ey0, deg)]
            lines.append(" & ".join([
                method,
                f(m["bar_e_y"], 3),
                f(m["bar_e_theta_deg"], 2),
                f(m.get("T_r"), 2, none=none),
                f(m.get("T_s"), 2, none=none),
                f(m.get("M_os"), 3, none=none),
                f(m["kappa_max"], 2),
                f(100.0 * m["sat_ratio"], 1),
            ]) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    path_out.write_text("\n".join(lines), encoding="utf-8")


def _equalize_trajectory_limits(ax):
    """Keep equal scales by expanding the shorter range, including after layout."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    unit = max((x1 - x0) / ax.bbox.width, (y1 - y0) / ax.bbox.height)
    dx = (unit * ax.bbox.width - (x1 - x0)) / 2
    dy = (unit * ax.bbox.height - (y1 - y0)) / 2
    ax.set_xlim(x0 - dx, x1 + dx)
    ax.set_ylim(y0 - dy, y1 + dy)


def make_by_condition_panels(fig_dir, path, omega_n, zeta, ey0, eth0):
    """Response panels clipped to the evaluation interval.

    The time axes end at the largest evaluation-completion time among the
    methods that completed the interval (runs that never complete it, e.g. a
    permanently saturated circle, are shown over that same window).  The
    trajectory panel covers the evaluation section of the reference path and
    the initial position.
    """
    runs = {}
    t_evals = []
    for method in TEST4_METHODS:
        m, arr, _ = run_metrics(path, method, omega_n, zeta, ey0, eth0)
        runs[method] = arr
        if m.get("T_eval") is not None:
            t_evals.append(float(m["T_eval"]) + arr[0, 0])
    t_plot = max(t_evals) if t_evals else TMAX
    runs = {
        method: arr[arr[:, 0] <= t_plot + 1e-9] for method, arr in runs.items()
    }
    stem = f"{path.key}_{cond_encode(ey0, round(math.degrees(eth0)))}"
    ref = path.sample(400)
    starts = np.array([arr[0, 1:3] for arr in runs.values()])
    margin = 0.35
    x_lo = min(ref[:, 0].min(), starts[:, 0].min()) - margin
    x_hi = max(ref[:, 0].max(), starts[:, 0].max()) + margin
    y_lo = min(ref[:, 1].min(), starts[:, 1].min()) - margin
    y_hi = max(ref[:, 1].max(), starts[:, 1].max()) + margin
    local_straight = path.key == "straight" and abs(ey0) < 1.5 and abs(eth0) < 1e-9
    if local_straight:
        y_values = np.concatenate([ref[:, 1], *(arr[:, 2] for arr in runs.values())])
        y_margin = 0.05 * max(float(np.ptp(y_values)), 0.01)
        y_lo, y_hi = float(y_values.min()) - y_margin, float(y_values.max()) + y_margin

    # One small panel per quantity, sized for a 0.24-textwidth minipage so
    # that the manuscript can put a LaTeX sub-caption under each and a shared
    # legend strip (sim_test4_legend.pdf) above the row.
    def newfig(height=1.35):
        plt.rcParams.update({"font.size": 7})
        return plt.subplots(figsize=(1.8, height))

    def finish(fig, ax, name):
        ax.grid(True, color="0.9", lw=0.6, ls=":")
        ax.tick_params(labelsize=6, pad=1.5)
        ax.xaxis.label.set_size(7)
        ax.yaxis.label.set_size(7)
        fig.tight_layout(pad=0.25)
        if name == "trajectory" and not local_straight:
            _equalize_trajectory_limits(ax)
        for ext in ("pdf", "png"):
            fig.savefig(fig_dir / f"{stem}_{name}.{ext}", dpi=300,
                        bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)

    _write_test4_legend(fig_dir)

    # trajectory; far starts get an inset of the approach to the path
    fig, ax = newfig()
    ax.plot(ref[:, 0], ref[:, 1], "k--", lw=0.9)
    for method in TEST4_METHODS:
        arr = runs[method]
        ax.plot(arr[:, 1], arr[:, 2], color=METHOD_COLORS[method], lw=0.9)
    ax.set_xlabel(r"$x$ [m]"); ax.set_ylabel(r"$y$ [m]")
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    if not local_straight:
        _equalize_trajectory_limits(ax)
    if abs(ey0) >= 1.5:
        _add_near_path_inset(ax, runs, ref)
    finish(fig, ax, "trajectory")

    # sigma
    fig, ax = newfig()
    for method in TEST4_METHODS:
        arr = runs[method]
        ax.plot(arr[:, 0], arr[:, 10], color=METHOD_COLORS[method], lw=0.9)
    ax.set_xlabel(r"$t$ [s]"); ax.set_ylabel(r"$\sigma$")
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlim(0.0, t_plot)
    finish(fig, ax, "sigma")

    # kappa (unclipped command; dotted lines = the rate limit kappa_bar = omega_max / v0)
    fig, ax = newfig()
    for method in TEST4_METHODS:
        arr = runs[method]
        ax.plot(arr[:, 0], arr[:, 7], color=METHOD_COLORS[method], lw=0.9)
    ax.axhline(OMEGA_MAX / V0, color="0.5", lw=0.7, ls=":")
    ax.axhline(-OMEGA_MAX / V0, color="0.5", lw=0.7, ls=":")
    ax.set_xlabel(r"$t$ [s]"); ax.set_ylabel(r"$\kappa$ [1/m]")
    ax.set_xlim(0.0, t_plot)
    finish(fig, ax, "kappa")

    # error_y
    fig, ax = newfig()
    for method in TEST4_METHODS:
        arr = runs[method]
        ax.plot(arr[:, 0], arr[:, 5], color=METHOD_COLORS[method], lw=0.9)
    ax.axhline(0.0, color="0.7", lw=0.6)
    ax.set_xlabel(r"$t$ [s]"); ax.set_ylabel(r"$e_y$ [m]")
    ax.set_xlim(0.0, t_plot)
    finish(fig, ax, "error_y")


def _write_test4_legend(fig_dir):
    """Legend strip shared by the per-condition panels of test 4."""
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color="k", ls="--", lw=0.9, label="Reference")]
    handles += [Line2D([], [], color=METHOD_COLORS[m], lw=1.2, label=m)
                for m in TEST4_METHODS]
    fig = plt.figure(figsize=(5.0, 0.3))
    fig.legend(handles=handles, loc="center", ncol=len(handles), fontsize=7,
               frameon=False, columnspacing=1.6)
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"sim_test4_legend.{ext}", dpi=300,
                    bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def _add_near_path_inset(ax, runs, ref, near_m=0.1, along_m=1.0):
    """Inset magnifying where PP and ECPP reach the path from a far start.

    The window covers the PP/ECPP trajectories from the first sample with
    |e_y| < ``near_m`` until ``along_m`` further along the reference path
    (the near-path approach and overshoot differ between PP and ECPP there);
    the inset sits in the emptiest corner of the panel."""
    segs = []
    for method in ("PP", "ECPP"):
        arr = runs.get(method)
        if arr is None:
            continue
        idx = np.flatnonzero(np.abs(arr[:, 5]) < near_m)
        if len(idx) == 0:
            continue
        s0 = arr[idx[0], 4]
        seg = arr[(arr[:, 4] >= s0) & (arr[:, 4] <= s0 + along_m)]
        if len(seg):
            segs.append(seg[:, 1:3])
    if not segs:
        return
    pts = np.vstack(segs)
    margin = 0.03
    wx0, wx1 = pts[:, 0].min() - margin, pts[:, 0].max() + margin
    wy0, wy1 = pts[:, 1].min() - margin, pts[:, 1].max() + margin
    # Keep a little context without expanding away the tracking differences.
    if wx1 - wx0 < 0.2:
        c = 0.5 * (wx0 + wx1); wx0, wx1 = c - 0.1, c + 0.1
    if wy1 - wy0 < 0.2:
        c = 0.5 * (wy0 + wy1); wy0, wy1 = c - 0.1, c + 0.1
    # emptiest candidate box: count plotted samples inside each box (the
    # reference path counts ten times, it must stay visible) and reject boxes
    # that overlap the zoom window
    x_lo, x_hi = ax.get_xlim(); y_lo, y_hi = ax.get_ylim()
    traces = np.vstack([runs[m][:, 1:3] for m in TEST4_METHODS])
    candidates = [
        (0.50, 0.46, 0.48, 0.50), (0.08, 0.46, 0.48, 0.50),
        (0.50, 0.02, 0.48, 0.50), (0.08, 0.02, 0.48, 0.50),
        (0.08, 0.20, 0.36, 0.60), (0.62, 0.20, 0.36, 0.60),
    ]
    def cost(box):
        fx0, fy0, fw, fh = box
        bx0 = x_lo + fx0 * (x_hi - x_lo); bx1 = bx0 + fw * (x_hi - x_lo)
        by0 = y_lo + fy0 * (y_hi - y_lo); by1 = by0 + fh * (y_hi - y_lo)
        def inside(pts):
            return ((pts[:, 0] >= bx0) & (pts[:, 0] <= bx1)
                    & (pts[:, 1] >= by0) & (pts[:, 1] <= by1)).sum()
        overlap = not (bx1 < wx0 or bx0 > wx1 or by1 < wy0 or by0 > wy1)
        return inside(traces) + 10 * inside(ref) + (10 ** 6 if overlap else 0)
    box = min(candidates, key=cost)
    axins = ax.inset_axes(list(box))
    axins.plot(ref[:, 0], ref[:, 1], "k--", lw=0.8)
    for method in TEST4_METHODS:
        arr = runs[method]
        axins.plot(arr[:, 1], arr[:, 2], color=METHOD_COLORS[method], lw=0.9)
    axins.set_xlim(wx0, wx1); axins.set_ylim(wy0, wy1)
    # Use the selected coordinate ranges; equal aspect would widen them again.
    axins.set_aspect("auto")
    axins.tick_params(labelsize=4.5, length=1.5, pad=1)
    axins.grid(True, color="0.9", lw=0.4, ls=":")
    ax.indicate_inset_zoom(axins, edgecolor="0.4", lw=0.6)


def run_test4(table_dir, fig_dir, omega_n, zeta, ld=None):
    if ld is not None:
        configure(ld=ld)
    bycond_dir = fig_dir / "sim_test4_by_condition"
    bycond_dir.mkdir(parents=True, exist_ok=True)
    paths = {"straight": StraightPath(), "arc": ArcPath()}
    dpp_l1, dpp_l2, dpp_a1, dpp_a2, _ = dpp_parameters(omega_n, zeta, ld=LD)
    json_out = {"meta": {"omega_n": omega_n, "zeta": zeta, "ld": LD,
                         "omega_max": OMEGA_MAX, "methods": TEST4_METHODS,
                         "dpp": {"definition": (
                             "vehicle-axis preview points; e_p,i = lateral "
                             "deviation of the point from the path; "
                             "kappa = -(a1 e_p1 + a2 e_p2); Wang-Mouri "
                             "pattern 3 with L1 = far_factor * L_d"),
                                 "far_factor": DPP_FAR_FACTOR,
                                 "L1": dpp_l1, "L2": dpp_l2,
                                 "a1": dpp_a1, "a2": dpp_a2,
                                 "a1L1sq_plus_a2L2sq": (
                                     dpp_a1 * dpp_l1**2 + dpp_a2 * dpp_l2**2)},
                         "arc": {"radius_m": ARC_R, "turn": ARC_TURN,
                                 "control_angle_deg": math.degrees(ARC_ANGLE),
                                 "eval_angle_deg": math.degrees(
                                     ARC_GOAL / ARC_R)},
                         "dt": DT,
                         "control_rate_hz": 1.0 / DT,
                         "v0": V0,
                         "acceleration_model": None,
                         "conditions": [
                             [ey, math.degrees(epsi)]
                             for ey, epsi in TEST4_CONDS
                         ],
                         "condition_count_per_path": len(TEST4_CONDS),
                         "method_count": len(TEST4_METHODS),
                         "path_count": 2,
                         "total_run_count": (
                             len(TEST4_CONDS) * len(TEST4_METHODS) * 2
                         )}, "paths": {}}
    json_out["meta"]["carrot_rule"] = "continuous_arc_length"
    for key, path in paths.items():
        results = {}
        table_rows = {}
        for (ey0, eth0) in TEST4_CONDS:
            deg = round(math.degrees(eth0))
            for method in TEST4_METHODS:
                m, _, _ = run_metrics(path, method, omega_n, zeta, ey0, eth0)
                results[(method, ey0, deg)] = m
                table_rows[f"{method}|{ey0}|{deg}"] = m
        write_test4_table(
            table_dir / f"sim_test4_results_{key}_display.tex", results,
            two_line_header=True)
        json_out["paths"][key] = table_rows
        for (ey0, eth0) in TEST4_CONDS:
            if eth0 == 0 and (key == "straight" or ey0 == 3.0):
                make_by_condition_panels(bycond_dir, path, omega_n, zeta, ey0, eth0)
    (table_dir / "sim_test4_metrics.json").write_text(
        json.dumps(_clean(json_out), indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


def _parse(argv, default_output_root, description):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--apply", action="store_true",
                    help="write frozen outputs to generated/ instead of preview")
    ap.add_argument(
        "--out-root",
        type=Path,
        default=default_output_root or Path.cwd(),
        help="output root (default: current directory); outputs go to "
             "<out-root>/generated_preview/ unless --apply is given",
    )
    ap.add_argument("--omega-max", type=float, default=None,
                    help="compatibility option; only 1.5 rad/s is accepted")
    ap.add_argument("--tag", type=str, default=None,
                    help="write into a tagged subdirectory of "
                         "generated_preview/ (preview only)")
    args = ap.parse_args(argv)
    if args.omega_max is not None and not math.isclose(
        args.omega_max, 1.5, abs_tol=1e-12
    ):
        ap.error("--omega-max is fixed at 1.5 rad/s for paper simulations")
    if args.tag and args.apply:
        ap.error("--tag is preview-only; do not combine with --apply")
    configure(omega_max=args.omega_max)

    sub = "generated" if args.apply else "generated_preview"
    table_dir = args.out_root / sub / "tables"
    fig_dir = args.out_root / sub / "figures"
    if args.tag:
        table_dir, fig_dir = table_dir / args.tag, fig_dir / args.tag
    table_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    print(f"Out root: {args.out_root / sub}  (apply={args.apply})")
    return args, table_dir, fig_dir


def _print_test1(test1):
    print("\n*** TEST 1 frozen grid ***")
    for ld in GRID_LDS:
        block = test1["blocks"][_ld_tag(ld)]
        print(f"Ld={ld:.1f}: omega_pp={block['omega_n_pp']:.6f}, "
              f"omega_n_ref={block['omega_n_max']:.6f}, "
              f"negative_control_dev="
              f"{block['pp_negative_control_max_dev']:.2e}")


def _print_test4_point():
    print("\n*** TEST 4 frozen operating point ***")
    dpp_l1, dpp_l2, dpp_a1, dpp_a2, _ = dpp_parameters(
        TEST4_OMEGA_N, TEST4_ZETA, ld=TEST4_LD
    )
    print(f"Ld={TEST4_LD:.2f}, omega_n={TEST4_OMEGA_N:.6f}, "
          f"zeta={TEST4_ZETA:.1f}; DPP L1={dpp_l1:.3f} m, L2={dpp_l2:.3f} m, "
          f"a1={dpp_a1:.3f}, a2={dpp_a2:.3f} 1/m^2 "
          f"(a1L1^2+a2L2^2={dpp_a1 * dpp_l1**2 + dpp_a2 * dpp_l2**2:.6f})")


def main_test1(argv=None, *, default_output_root=None):
    """``ecpp-paper test1``: the (omega_n, zeta, L_d) parameter sweep."""
    _, table_dir, fig_dir = _parse(argv, default_output_root, main_test1.__doc__)
    print(f"Config: omega_max = {OMEGA_MAX} rad/s, control_rate = {1.0 / DT:.1f} Hz, "
          f"test-1 grid lookaheads = {GRID_LDS} m")
    _print_test1(run_test1(table_dir, fig_dir))
    print("\nDone.")


def main_test4(argv=None, *, default_output_root=None):
    """``ecpp-paper test4``: PP, DPP, ungated ECPP, and ECPP at representative
    initial conditions on the straight path and the R = 3 m arc."""
    _, table_dir, fig_dir = _parse(argv, default_output_root, main_test4.__doc__)
    _print_test4_point()
    run_test4(table_dir, fig_dir, TEST4_OMEGA_N, TEST4_ZETA, ld=TEST4_LD)
    print("\nDone.")


def main(argv=None, *, default_output_root=None):
    """Run Test 1 and Test 4."""
    _, table_dir, fig_dir = _parse(argv, default_output_root, main.__doc__)
    print(f"Config: omega_max = {OMEGA_MAX} rad/s, control_rate = {1.0 / DT:.1f} Hz, "
          f"test-1 grid lookaheads = {GRID_LDS} m")
    _print_test1(run_test1(table_dir, fig_dir))
    _print_test4_point()
    run_test4(table_dir, fig_dir, TEST4_OMEGA_N, TEST4_ZETA, ld=TEST4_LD)
    print("\nDone.")


if __name__ == "__main__":
    main()
