from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


ArrayLike = np.ndarray | list[float] | tuple[float, ...]


@dataclass(frozen=True)
class ConstraintReport:
    obstacle_index: int
    safe: bool
    cos_angle: float
    angle_rad: float
    angle_deg: float
    cos_limit: float
    tilde_q: np.ndarray
    tilde_eta: float
    tilde_eps_norm: float
    eta_limit: float
    eps_limit: float
    boresight_inertial: np.ndarray
    obstacle_direction: np.ndarray


class SpacecraftEnv:
    """Spacecraft attitude environment based on Section 3 of the paper.

    The state is either:
    - 7 states: [q0, q1, q2, q3, wx, wy, wz]
    - 10 states: [q0, q1, q2, q3, wx, wy, wz, hx, hy, hz]

    The quaternion convention is scalar-first, q = [eta, eps^T]^T, consistent
    with Eq. (7) in the paper.
    """

    def __init__(
        self,
        inertia: ArrayLike,
        u_max: float | ArrayLike,
        r_obs: ArrayLike,
        b_s: ArrayLike,
        keep_out_angle_rad: float,
        actuator_map: ArrayLike | None = None,
        disturbance: ArrayLike | Callable[[float, np.ndarray], np.ndarray] | None = None,
    ) -> None:
        self.J = np.asarray(inertia, dtype=float)
        if self.J.shape != (3, 3):
            raise ValueError("inertia must be a 3x3 matrix")
        self.J_inv = np.linalg.inv(self.J)

        self.actuator_map = (
            np.eye(3, dtype=float)
            if actuator_map is None
            else np.asarray(actuator_map, dtype=float)
        )
        if self.actuator_map.ndim != 2 or self.actuator_map.shape[0] != 3:
            raise ValueError("actuator_map must have shape (3, n_actuators)")
        self.n_actuators = self.actuator_map.shape[1]

        self.u_max = self._format_limit(u_max, self.n_actuators)
        self.r_obs = self._normalize_rows(np.atleast_2d(np.asarray(r_obs, dtype=float)))
        self.b_s = self._normalize(np.asarray(b_s, dtype=float).reshape(3))
        self.keep_out_angle_rad = float(keep_out_angle_rad)
        self.cos_keep_out = float(np.cos(self.keep_out_angle_rad))
        self.eta_keep_out = float(np.cos(0.5 * self.keep_out_angle_rad))
        self.eps_keep_out = float(np.sin(0.5 * self.keep_out_angle_rad))
        self.disturbance = disturbance

    @staticmethod
    def _format_limit(limit: float | ArrayLike, size: int) -> np.ndarray:
        arr = np.asarray(limit, dtype=float)
        if arr.ndim == 0:
            return np.full(size, float(arr))
        arr = arr.reshape(-1)
        if arr.size != size:
            raise ValueError(f"u_max must be scalar or have length {size}")
        return arr

    @staticmethod
    def _normalize(vec: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(vec)
        if norm <= 0.0:
            raise ValueError("zero-length vector is not allowed")
        return vec / norm

    @classmethod
    def _normalize_rows(cls, mat: np.ndarray) -> np.ndarray:
        if mat.size == 0:
            return mat.reshape(0, mat.shape[-1] if mat.ndim > 1 else 0)
        return np.vstack([cls._normalize(row) for row in mat])

    @staticmethod
    def skew(vec: ArrayLike) -> np.ndarray:
        """Return the skew-symmetric operator [v x] used in Eq. (7)."""
        vx, vy, vz = np.asarray(vec, dtype=float).reshape(3)
        return np.array(
            [
                [0.0, -vz, vy],
                [vz, 0.0, -vx],
                [-vy, vx, 0.0],
            ],
            dtype=float,
        )

    @classmethod
    def quat_multiply(cls, q1: ArrayLike, q2: ArrayLike) -> np.ndarray:
        """Hamilton quaternion product with scalar-first ordering.

        For q = [eta, eps^T]^T, this implements
        q1 otimes q2 = [eta1*eta2 - eps1^T eps2,
                        eta1*eps2 + eta2*eps1 + eps1 x eps2]^T,
        consistent with the scalar-first convention used in Eq. (7).
        """
        q1 = np.asarray(q1, dtype=float).reshape(4)
        q2 = np.asarray(q2, dtype=float).reshape(4)
        eta1, eps1 = q1[0], q1[1:]
        eta2, eps2 = q2[0], q2[1:]
        eta = eta1 * eta2 - float(eps1 @ eps2)
        eps = eta1 * eps2 + eta2 * eps1 + cls.skew(eps1) @ eps2
        return np.concatenate(([eta], eps))

    @staticmethod
    def quat_conjugate(q: ArrayLike) -> np.ndarray:
        q = np.asarray(q, dtype=float).reshape(4)
        return np.array([q[0], -q[1], -q[2], -q[3]], dtype=float)

    @classmethod
    def normalize_quaternion(cls, q: ArrayLike) -> np.ndarray:
        q_arr = np.asarray(q, dtype=float).reshape(4)
        return cls._normalize(q_arr)

    @classmethod
    def rotation_matrix_body_from_inertial(cls, q: ArrayLike) -> np.ndarray:
        """Passive rotation matrix R(q) from inertial frame to body frame.

        The implementation follows the scalar-first quaternion convention used
        in Section 3.1. For unit q = [eta, eps^T]^T, this is the form
        equivalent to the paper expression used to map body vectors to the
        inertial frame through R(q)^T.
        """
        q_unit = cls.normalize_quaternion(q)
        eta = q_unit[0]
        eps = q_unit[1:]
        eps_x = cls.skew(eps)
        return np.eye(3) + 2.0 * (eps_x @ eps_x) - 2.0 * eta * eps_x

    @classmethod
    def body_to_inertial(cls, q: ArrayLike, vec_body: ArrayLike) -> np.ndarray:
        """Map a body-frame vector to the inertial frame using R(q)^T."""
        return cls.rotation_matrix_body_from_inertial(q).T @ np.asarray(
            vec_body, dtype=float
        ).reshape(3)

    @classmethod
    def shortest_rotation_quaternion(
        cls, vec_from: ArrayLike, vec_to: ArrayLike
    ) -> np.ndarray:
        """Eq. (11): shortest-rotation quaternion between two unit vectors."""
        vf = cls._normalize(np.asarray(vec_from, dtype=float).reshape(3))
        vt = cls._normalize(np.asarray(vec_to, dtype=float).reshape(3))
        a = float(np.clip(vf @ vt, -1.0, 1.0))
        b = cls.skew(vf) @ vt
        denom = np.sqrt(max(2.0 * (1.0 + a), 0.0))

        if denom < 1e-12:
            basis = np.array([1.0, 0.0, 0.0])
            if abs(vf @ basis) > 0.9:
                basis = np.array([0.0, 1.0, 0.0])
            axis = cls._normalize(np.cross(vf, basis))
            return np.array([0.0, axis[0], axis[1], axis[2]], dtype=float)

        tilde_q = np.concatenate(([1.0 + a], b)) / denom
        return cls.normalize_quaternion(tilde_q)

    def actuator_output(self, u_cmd: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """Section 3.2 actuator model with saturation.

        The actuator command is saturated component-wise by u_max. The resulting
        body torque is tau = B u_sat, where B is actuator_map. With the default
        B = I_3, the command is already a body torque.
        """
        u_cmd_arr = np.asarray(u_cmd, dtype=float).reshape(self.n_actuators)
        u_sat = np.clip(u_cmd_arr, -self.u_max, self.u_max)
        tau_body = self.actuator_map @ u_sat
        return tau_body, u_sat

    def external_disturbance(self, t: float, state: np.ndarray) -> np.ndarray:
        if self.disturbance is None:
            return np.zeros(3, dtype=float)
        if callable(self.disturbance):
            value = self.disturbance(t, state)
        else:
            value = self.disturbance
        return np.asarray(value, dtype=float).reshape(3)

    @staticmethod
    def _split_state(state: ArrayLike) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        x = np.asarray(state, dtype=float).reshape(-1)
        if x.size == 7:
            q = x[0:4]
            omega = x[4:7]
            return q, omega, None
        if x.size == 10:
            q = x[0:4]
            omega = x[4:7]
            h = x[7:10]
            return q, omega, h
        raise ValueError("state must have length 7 or 10")

    def derivatives(self, t: float, state: ArrayLike, u: ArrayLike | Callable[[float, np.ndarray], np.ndarray]) -> np.ndarray:
        """Return x_dot for scipy.integrate.solve_ivp.

        Eq. (7):
        - q_dot = 0.5 * q otimes [0, omega^T]^T
        - omega_dot = J^{-1}(-[omega x](J omega + h) + tau + d)
        - h_dot = -tau
        """
        x = np.asarray(state, dtype=float).reshape(-1)
        q, omega, h = self._split_state(x)
        h_body = np.zeros(3, dtype=float) if h is None else h

        u_cmd = u(t, x) if callable(u) else u
        tau_body, _ = self.actuator_output(u_cmd)
        d_body = self.external_disturbance(t, x)

        omega_quat = np.concatenate(([0.0], omega))
        q_dot = 0.5 * self.quat_multiply(q, omega_quat)

        total_angular_momentum = self.J @ omega + h_body
        omega_dot = self.J_inv @ (
            -self.skew(omega) @ total_angular_momentum + tau_body + d_body
        )

        if h is None:
            return np.concatenate((q_dot, omega_dot))

        h_dot = -tau_body
        return np.concatenate((q_dot, omega_dot, h_dot))

    def check_constraints(self, state: ArrayLike, tol: float = 1e-9) -> dict[str, object]:
        """Section 3.3 pointing-constraint monitor.

        The keep-out cone is satisfied when
            b_s^I . r_obs <= cos(theta_keep_out)
        where b_s^I = R(q)^T b_s.

        Eq. (11)-(12) are also reported through the shortest-rotation quaternion
        tilde_q_j from the current boresight direction to each forbidden
        direction.
        """
        q, _, _ = self._split_state(state)
        q_unit = self.normalize_quaternion(q)
        boresight_inertial = self.body_to_inertial(q_unit, self.b_s)

        reports: list[ConstraintReport] = []
        for idx, obs in enumerate(self.r_obs):
            cos_angle = float(np.clip(boresight_inertial @ obs, -1.0, 1.0))
            angle_rad = float(np.arccos(cos_angle))
            tilde_q = self.shortest_rotation_quaternion(boresight_inertial, obs)
            tilde_eta = float(abs(tilde_q[0]))
            tilde_eps_norm = float(np.linalg.norm(tilde_q[1:]))
            safe = cos_angle <= self.cos_keep_out + tol

            reports.append(
                ConstraintReport(
                    obstacle_index=idx,
                    safe=bool(
                        safe
                        and tilde_eta <= self.eta_keep_out + tol
                        and tilde_eps_norm >= self.eps_keep_out - tol
                    ),
                    cos_angle=cos_angle,
                    angle_rad=angle_rad,
                    angle_deg=float(np.degrees(angle_rad)),
                    cos_limit=self.cos_keep_out,
                    tilde_q=tilde_q,
                    tilde_eta=tilde_eta,
                    tilde_eps_norm=tilde_eps_norm,
                    eta_limit=self.eta_keep_out,
                    eps_limit=self.eps_keep_out,
                    boresight_inertial=boresight_inertial.copy(),
                    obstacle_direction=obs.copy(),
                )
            )

        return {
            "all_satisfied": all(report.safe for report in reports),
            "boresight_inertial": boresight_inertial,
            "reports": reports,
        }
