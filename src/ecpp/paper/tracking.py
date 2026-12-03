"""Shared simulation adapter for paper artifact generators.

The paper generators intentionally contain only experiment orchestration and
rendering.  Controller evaluation is delegated to the same continuous path
projection and PP/DPP/ECPP implementations used by the public simulator.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..config import EcppConfig
from ..controllers.dpp import calc_dpp_curvature
from ..controllers.ecpp import calc_ecpp_terms
from ..controllers.gates import gate_abs
from ..controllers.pure_pursuit import calc_pp_curvature
from ..geometry import calc_path_distances, normalize_angle
from ..lookahead import calc_path_frame_error, project_to_path, sample_path_at_arc_length


@dataclass(frozen=True)
class PaperTrace:
    """One fixed-speed simulation trace.

    ``omega_raw`` is the controller request used by curvature, saturation, and
    smoothness metrics.  ``omega_cmd`` is the instantaneous clipped value used
    only by the unicycle state update, matching the paper simulation model.

    The trailing fields belong to the review options (2026-12) and are filled
    for every run: ``speed_cmd`` is the commanded forward speed (the nominal
    speed unless ``speed_regulation`` lowers it), and ``speed_actual`` /
    ``omega_actual`` are the velocities of the robot at the sample instants
    (equal to the commands without an ``actuator`` model; with one, the value
    reached at the sample instant, i.e. the left limit when a delayed command
    switches exactly there).
    """

    time: np.ndarray
    pose: np.ndarray
    path_s: np.ndarray
    e_y: np.ndarray
    e_psi: np.ndarray
    curvature: np.ndarray
    omega_raw: np.ndarray
    omega_cmd: np.ndarray
    sigma: np.ndarray
    speed_cmd: np.ndarray | None = None
    speed_actual: np.ndarray | None = None
    omega_actual: np.ndarray | None = None


@dataclass(frozen=True)
class ActuatorModel:
    """Velocity actuator between the controller and the unicycle (review option).

    Each commanded velocity passes a dead time ``dead_time`` [s] (an exact
    delay line on the zero-order-hold command) followed by a first-order lag
    ``gain / (time_constant s + 1)``.  The lag acts on the angular velocity
    and, with ``linear=True``, in the same way on the forward speed.  Before
    t = 0 the commands are omega = 0 and the nominal speed, and the lag starts
    in the steady state of those commands.  Between two control steps the
    plant is integrated in pieces no longer than ``max_substep`` [s] that also
    break at the delayed switching instants; within a piece the lag output is
    integrated exactly and the unicycle moves with the piece-average twist.
    """

    dead_time: float = 0.0
    time_constant: float = 0.0
    gain: float = 1.0
    linear: bool = False
    max_substep: float = 1.0 / 600.0

    def __post_init__(self):
        for name in ("dead_time", "time_constant"):
            value = float(getattr(self, name))
            if not (math.isfinite(value) and value >= 0.0):
                raise ValueError(f"{name} must be finite and nonnegative")
        if not (math.isfinite(float(self.gain)) and float(self.gain) > 0.0):
            raise ValueError("gain must be finite and positive")
        if not (math.isfinite(float(self.max_substep)) and float(self.max_substep) > 0.0):
            raise ValueError("max_substep must be finite and positive")


BOUNDED_METHODS = {"ecpp sat": "hard", "ecpp tanh": "tanh"}


def bounded_lateral(e_y: float, ebar: float, kind: str) -> float:
    """Bounded lateral error s(e_y) of the bounded ECPP variants: a hard
    saturation at +/-ebar (``"hard"``) or ebar tanh(e_y / ebar) (``"tanh"``)."""

    if kind == "hard":
        return float(min(max(e_y, -ebar), ebar))
    if kind == "tanh":
        return float(ebar * math.tanh(e_y / ebar))
    raise ValueError(f"unknown bound kind: {kind!r}")


class _Actuator:
    """State of :class:`ActuatorModel` during one run (see its docstring)."""

    def __init__(self, model: ActuatorModel, dt: float, speed: float):
        self.model = model
        self.dt = float(dt)
        self.omega_cmds: list[float] = []
        self.speed_cmds: list[float] = []
        self.pre_speed = float(speed)
        self.omega = 0.0
        self.speed = model.gain * float(speed) if model.linear else float(speed)

    def _command(self, t: float) -> tuple[float, float]:
        """Delayed commands in force at time t (just after any switch at t)."""
        tau = t - self.model.dead_time
        if tau < -1e-12:
            return 0.0, self.pre_speed
        j = min(int(math.floor(tau / self.dt + 1e-9)), len(self.omega_cmds) - 1)
        return self.omega_cmds[j], self.speed_cmds[j]

    def _lag(self, x0: float, u: float, h: float) -> tuple[float, float]:
        """End value and average over h of the lag output with constant input u."""
        target = self.model.gain * u
        T = self.model.time_constant
        if T <= 0.0:
            return target, target
        a = math.exp(-h / T)
        x1 = target + (x0 - target) * a
        average = target + (x0 - target) * (T / h) * (1.0 - a)
        return x1, average

    def advance(self, pose: np.ndarray, step: int, omega_cmd: float, speed_cmd: float) -> np.ndarray:
        """Register the commands of control step ``step`` and move the robot
        from t_k = step * dt to t_k + dt."""
        self.omega_cmds.append(float(omega_cmd))
        self.speed_cmds.append(float(speed_cmd))
        t0 = step * self.dt
        t1 = t0 + self.dt
        breaks = {t0, t1}
        L = self.model.dead_time
        first = int(math.ceil((t0 - L) / self.dt - 1e-9))
        last = int(math.floor((t1 - L) / self.dt + 1e-9))
        for j in range(first, last + 1):
            tj = j * self.dt + L
            if t0 + 1e-12 < tj < t1 - 1e-12:
                breaks.add(tj)
        edges = sorted(breaks)
        pose = pose.copy()
        for a, b in zip(edges[:-1], edges[1:]):
            n = max(1, int(math.ceil((b - a) / self.model.max_substep - 1e-9)))
            h = (b - a) / n
            omega_u, speed_u = self._command(a + 1e-12)
            for _ in range(n):
                self.omega, omega_bar = self._lag(self.omega, omega_u, h)
                if self.model.linear:
                    self.speed, speed_bar = self._lag(self.speed, speed_u, h)
                else:
                    self.speed = speed_bar = speed_u
                angle = omega_bar * h
                half = 0.5 * angle
                sinc = 1.0 - half * half / 6.0 if abs(half) < 1e-5 else math.sin(half) / half
                heading = float(pose[2])
                distance = speed_bar * h * sinc
                pose[0] += distance * math.cos(heading + half)
                pose[1] += distance * math.sin(heading + half)
                pose[2] = float(normalize_angle(heading + angle))
        return pose


def simulate_fixed_speed(
    *,
    path: np.ndarray,
    method: str,
    lookahead_m: float,
    omega_n: float,
    zeta: float,
    e_y0: float,
    e_psi0: float,
    speed: float = 0.5,
    v_epsilon: float = 0.05,
    omega_limit: float = 1.5,
    dt: float = 1.0 / 30.0,
    t_max: float = 60.0,
    goal_arc_length: float | None = None,
    goal_position: np.ndarray | None = None,
    goal_tolerance: float = 0.02,
    gate_error_on: float | None = None,
    gate_error_off: float | None = None,
    gate_residual: float | None = None,
    gate_mode: str | None = None,
    omega_clip: float | None = 1.5,
    gain_speed: float | None = None,
    speed_regulation: bool = False,
    actuator: ActuatorModel | None = None,
    bound_ebar: float | None = None,
) -> PaperTrace:
    """Run the canonical paper simulation through the package controllers.

    The keyword-only options exist for the review sweeps and default to the
    paper's values, so a call without them reproduces the paper exactly:

    * ``gate_error_on`` / ``gate_error_off`` / ``gate_residual``: the gate
      thresholds eps_on, eps_off and the residual rho (default 0.10, 0.50,
      0.01, the ``EcppConfig`` defaults).
    * ``gate_mode``: ``None`` keeps the paper's choice (``"ey_only"`` for
      ECPP, ``"always_on"`` for ungated ECPP); ECPP also accepts
      ``"sigmoid"``, which multiplies the lateral gate by the heading gate of
      :func:`ecpp.controllers.ecpp.calc_ecpp_terms`.
    * ``omega_clip``: the clip applied in the state update, any positive
      value or ``None`` for no clip.  ``omega_limit`` stays the paper's fixed
      1.5 rad/s limit that the controller configuration carries.

    Options of the review items f-i (2026-12-03), all off by default:

    * ``gain_speed``: speed used in the gain formulas of ECPP and DPP
      (default ``speed``, the paper).  Set it to the nominal speed to keep the
      gains of the nominal speed while the robot runs at another ``speed``.
    * ``speed_regulation``: command the forward speed
      v = min(speed, w_max / |kappa|) with w_max = ``omega_clip`` (or
      ``omega_limit`` without a clip), so that the commanded curvature is
      realized exactly and the angular velocity never exceeds w_max.  The
      gains stay those of ``gain_speed``/``speed``; ``omega_raw`` remains the
      demand ``speed * kappa`` at the nominal speed.
    * ``actuator``: an :class:`ActuatorModel` (dead time and first-order lag)
      between the commands and the unicycle.  The controller still sees the
      true pose at every control step.
    * method ``"ECPP sat"`` / ``"ECPP tanh"`` with ``bound_ebar``: the
      ungated compensation with a bounded lateral term,
      kappa = kappa_PP - dK_y s(e_y) - dK_theta sin e_theta, where s is a hard
      saturation at +/-``bound_ebar`` or ``bound_ebar`` tanh(e_y /
      ``bound_ebar``).  ``sigma`` then records s(e_y) / e_y (1 at e_y = 0).
    """

    path = np.asarray(path, dtype=float)
    path_distances = calc_path_distances(path)
    start = sample_path_at_arc_length(path, path_distances, 0.0)
    left = np.array([-start.tangent[1], start.tangent[0]], dtype=float)
    pose = np.array(
        [
            start.position[0] + e_y0 * left[0],
            start.position[1] + e_y0 * left[1],
            normalize_angle(start.heading + e_psi0),
        ],
        dtype=float,
    )
    projection = project_to_path(pose, path, path_distances)
    if not math.isclose(float(omega_limit), 1.5, abs_tol=1e-12):
        raise ValueError(
            "paper simulation state updates use a fixed +/-1.5 rad/s clip"
        )
    if omega_clip is not None and not (
        math.isfinite(float(omega_clip)) and float(omega_clip) > 0.0
    ):
        raise ValueError("omega_clip must be a positive finite value or None")
    if goal_tolerance <= 0.0:
        raise ValueError("goal_tolerance must be positive")
    goal_s = path_distances[-1] if goal_arc_length is None else goal_arc_length
    goal_s = float(np.clip(goal_s, 0.0, path_distances[-1]))
    if goal_position is None:
        goal_position = sample_path_at_arc_length(
            path, path_distances, goal_s
        ).position
    goal_position = np.asarray(goal_position, dtype=float)[:2]

    normalized_method = method.strip().lower().replace("_", " ")
    bound_kind = BOUNDED_METHODS.get(normalized_method)
    if bound_kind is not None:
        if bound_ebar is None or not (math.isfinite(float(bound_ebar)) and float(bound_ebar) > 0.0):
            raise ValueError("the bounded ECPP variants need a positive finite bound_ebar")
        bound_ebar = float(bound_ebar)
    elif bound_ebar is not None:
        raise ValueError("bound_ebar applies to the methods 'ECPP sat' and 'ECPP tanh' only")
    if gain_speed is not None and not (math.isfinite(float(gain_speed)) and float(gain_speed) > 0.0):
        raise ValueError("gain_speed must be a positive finite value or None")
    gain_v = float(speed) if gain_speed is None else float(gain_speed)
    ungated = normalized_method in {"ecpp w/o gate", "ecpp without gate"} or bound_kind is not None
    if gate_mode is None:
        gate_mode = "always_on" if ungated else "ey_only"
    elif ungated and gate_mode != "always_on":
        raise ValueError("ungated ECPP runs with gate_mode 'always_on' only")
    elif not ungated and gate_mode not in {"ey_only", "sigmoid"}:
        raise ValueError("gate_mode must be 'ey_only' or 'sigmoid'")
    gate_options = {
        key: float(value)
        for key, value in (
            ("ecpp_gate_error_on", gate_error_on),
            ("ecpp_gate_error_off", gate_error_off),
            ("ecpp_gate_sigmoid_endpoint_value", gate_residual),
        )
        if value is not None
    }
    config = EcppConfig(
        lookahead_m=float(lookahead_m),
        v_max=float(speed),
        omega_max=float(omega_limit),
        dt=float(dt),
        ecpp_omega_n=float(omega_n),
        ecpp_zeta=float(zeta),
        ecpp_v_epsilon=float(v_epsilon),
        ecpp_gate_mode=gate_mode,
        dpp_omega_n=float(omega_n),
        dpp_zeta=float(zeta),
        dpp_gain_speed=gain_v,
        **gate_options,
    )
    plant = None if actuator is None else _Actuator(actuator, float(dt), float(speed))
    regulation_limit = float(omega_limit if omega_clip is None else omega_clip)

    time_values: list[float] = []
    pose_values: list[np.ndarray] = []
    path_s_values: list[float] = []
    e_y_values: list[float] = []
    e_psi_values: list[float] = []
    curvature_values: list[float] = []
    omega_raw_values: list[float] = []
    omega_cmd_values: list[float] = []
    sigma_values: list[float] = []
    speed_cmd_values: list[float] = []
    speed_actual_values: list[float] = []
    omega_actual_values: list[float] = []

    max_steps = int(math.floor(float(t_max) / float(dt))) + 1
    for step in range(max_steps):
        e_y, e_psi = calc_path_frame_error(pose, projection)
        if normalized_method == "pp":
            curvature, _ = calc_pp_curvature(
                pose,
                projection,
                path,
                path_distances,
                lookahead_m,
                config,
            )
            sigma = gate_abs(
                (e_y / lookahead_m) ** 2,
                config.ecpp_gate_error_on,
                config.ecpp_gate_error_off,
                config.ecpp_gate_sigmoid_endpoint_value,
            )
        elif normalized_method == "dpp":
            curvature, _ = calc_dpp_curvature(
                pose, projection, path, path_distances, config
            )
            sigma = gate_abs(
                (e_y / lookahead_m) ** 2,
                config.ecpp_gate_error_on,
                config.ecpp_gate_error_off,
                config.ecpp_gate_sigmoid_endpoint_value,
            )
        elif normalized_method in {
            "ecpp",
            "ecpp w/o gate",
            "ecpp without gate",
        }:
            terms = calc_ecpp_terms(
                current_pose=pose,
                current_velocity=np.array([gain_v, 0.0], dtype=float),
                current_idx=projection,
                path=path,
                path_distances=path_distances,
                lookahead_distance=lookahead_m,
                config=config,
            )
            curvature = terms.curvature
            sigma = terms.sigma
        elif bound_kind is not None:
            terms = calc_ecpp_terms(
                current_pose=pose,
                current_velocity=np.array([gain_v, 0.0], dtype=float),
                current_idx=projection,
                path=path,
                path_distances=path_distances,
                lookahead_distance=lookahead_m,
                config=config,
            )
            bounded = bounded_lateral(terms.e_y, bound_ebar, bound_kind)
            curvature = terms.kappa_pp - (terms.dK_y * bounded + terms.dK_psi * terms.sin_e_psi)
            sigma = 1.0 if abs(terms.e_y) <= 1e-12 else bounded / terms.e_y
        else:
            raise ValueError(f"unsupported paper simulation method: {method!r}")

        omega_raw = float(speed * curvature)
        if omega_clip is None:
            omega_cmd = omega_raw
        else:
            omega_cmd = float(np.clip(omega_raw, -omega_clip, omega_clip))
        step_speed = speed
        if speed_regulation and abs(omega_raw) > regulation_limit:
            step_speed = regulation_limit / abs(float(curvature))
            omega_cmd = float(step_speed * curvature)
        speed_cmd_values.append(float(step_speed))
        if plant is None:
            speed_actual_values.append(float(step_speed))
            omega_actual_values.append(float(omega_cmd))
        else:
            speed_actual_values.append(float(plant.speed))
            omega_actual_values.append(float(plant.omega))
        time_values.append(step * dt)
        pose_values.append(pose.copy())
        path_s_values.append(projection.arc_length)
        e_y_values.append(e_y)
        e_psi_values.append(e_psi)
        curvature_values.append(float(curvature))
        omega_raw_values.append(omega_raw)
        omega_cmd_values.append(omega_cmd)
        sigma_values.append(float(sigma))

        if (
            float(np.linalg.norm(pose[:2] - goal_position)) <= goal_tolerance
            and step > 0
        ):
            break
        if float(np.linalg.norm(pose[:2])) > 50.0:
            break

        heading = float(pose[2])
        if plant is not None:
            pose = plant.advance(pose, step, omega_cmd, step_speed)
        elif abs(omega_cmd) <= 1e-12:
            pose = pose + np.array(
                [step_speed * math.cos(heading), step_speed * math.sin(heading), 0.0],
                dtype=float,
            ) * dt
        else:
            radius = step_speed / omega_cmd
            pose = pose + np.array(
                [
                    radius
                    * (math.sin(heading + omega_cmd * dt) - math.sin(heading)),
                    radius
                    * (-math.cos(heading + omega_cmd * dt) + math.cos(heading)),
                    omega_cmd * dt,
                ],
                dtype=float,
            )
        pose[2] = float(normalize_angle(pose[2]))
        projection = project_to_path(
            pose,
            path,
            path_distances,
            minimum_arc_length=projection.arc_length,
        )

    return PaperTrace(
        time=np.asarray(time_values, dtype=float),
        pose=np.asarray(pose_values, dtype=float),
        path_s=np.asarray(path_s_values, dtype=float),
        e_y=np.asarray(e_y_values, dtype=float),
        e_psi=np.asarray(e_psi_values, dtype=float),
        curvature=np.asarray(curvature_values, dtype=float),
        omega_raw=np.asarray(omega_raw_values, dtype=float),
        omega_cmd=np.asarray(omega_cmd_values, dtype=float),
        sigma=np.asarray(sigma_values, dtype=float),
        speed_cmd=np.asarray(speed_cmd_values, dtype=float),
        speed_actual=np.asarray(speed_actual_values, dtype=float),
        omega_actual=np.asarray(omega_actual_values, dtype=float),
    )
