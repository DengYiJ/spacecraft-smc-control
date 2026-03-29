from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np


@dataclass(frozen=True)
class RWOutput:
    tau_w_cmd: np.ndarray
    tau_w_sat: np.ndarray
    tau_w_actual: np.ndarray
    tau_body_actual: np.ndarray
    h_w: np.ndarray
    h_body: np.ndarray


class ReactionWheelCluster:
    """RW cluster with allocation, per-wheel saturation, and H_rw(s) dynamics.

    The controller provides a desired body torque tau_cmd_body. The cluster
    allocates it to wheel torques using the pseudoinverse of Z, saturates each
    wheel by the paper limit tau_w_bar, and filters the command with the
    second-order transfer function H_rw(s) used in Section 5.1.
    """

    def __init__(
        self,
        Z: np.ndarray,
        tau_w_max_nm: float,
        h_w_max_nms: float,
        transfer_num: tuple[float, float] = (1.214, 0.7625),
        transfer_den: tuple[float, float, float] = (1.0, 2.4, 0.7625),
    ) -> None:
        self.Z = np.asarray(Z, dtype=float)
        if self.Z.ndim != 2:
            raise ValueError("Z must be a 2-D matrix")
        self.n_wheels = self.Z.shape[1]
        self.tau_w_max_nm = float(tau_w_max_nm)
        self.h_w_max_nms = float(h_w_max_nms)
        self.tau_w_limit = np.full(self.n_wheels, self.tau_w_max_nm, dtype=float)
        self.h_w_limit = np.full(self.n_wheels, self.h_w_max_nms, dtype=float)
        self.Z_pinv = np.linalg.pinv(self.Z)

        den = np.asarray(transfer_den, dtype=float).reshape(3)
        num = np.asarray(transfer_num, dtype=float).reshape(2)
        if not np.isclose(den[0], 1.0):
            num = num / den[0]
            den = den / den[0]

        self.a1 = float(den[1])
        self.a0 = float(den[2])
        self.b1 = float(num[0])
        self.b0 = float(num[1])

    @classmethod
    def from_arg(cls, arg: SimpleNamespace) -> "ReactionWheelCluster":
        return cls(
            Z=arg.rw.Z,
            tau_w_max_nm=arg.rw.torque_limit_per_wheel_nm,
            h_w_max_nms=arg.rw.momentum_limit_per_wheel_nms,
            transfer_num=tuple(arg.rw.transfer_num),
            transfer_den=tuple(arg.rw.transfer_den),
        )

    @property
    def state_size(self) -> int:
        return 3 * self.n_wheels

    def initial_state(self) -> np.ndarray:
        return np.zeros(self.state_size, dtype=float)

    def allocate_body_to_wheels(self, tau_cmd_body: np.ndarray) -> np.ndarray:
        """Allocate desired body torque to wheel torques.

        The paper uses tau = Z tau_w.
        """
        tau_cmd_body = np.asarray(tau_cmd_body, dtype=float).reshape(3)
        return self.Z_pinv @ tau_cmd_body

    def saturate_wheel_torque(self, tau_w_cmd: np.ndarray) -> np.ndarray:
        tau_w_cmd = np.asarray(tau_w_cmd, dtype=float).reshape(self.n_wheels)
        return np.clip(tau_w_cmd, -self.tau_w_limit, self.tau_w_limit)

    def _raw_wheel_torque_from_filter_state(self, state: np.ndarray) -> np.ndarray:
        x = np.asarray(state, dtype=float).reshape(self.state_size)
        tau_w_actual = np.zeros(self.n_wheels, dtype=float)
        for idx in range(self.n_wheels):
            x1 = x[3 * idx]
            x2 = x[3 * idx + 1]
            tau_w_actual[idx] = self.b0 * x1 + self.b1 * x2
        return tau_w_actual

    def _apply_output_saturation_and_momentum_limit(
        self, h_w: np.ndarray, tau_w_actual_raw: np.ndarray
    ) -> np.ndarray:
        h_w = np.asarray(h_w, dtype=float).reshape(self.n_wheels)
        tau_w = np.clip(
            np.asarray(tau_w_actual_raw, dtype=float).reshape(self.n_wheels),
            -self.tau_w_limit,
            self.tau_w_limit,
        )

        # If a wheel is already at momentum saturation, do not allow torque that
        # would further increase |h_w|. Since h_dot_w = -tau_w, positive h_dot_w
        # corresponds to negative tau_w.
        for idx in range(self.n_wheels):
            if h_w[idx] >= self.h_w_limit[idx] and (-tau_w[idx]) > 0.0:
                tau_w[idx] = 0.0
            elif h_w[idx] <= -self.h_w_limit[idx] and (-tau_w[idx]) < 0.0:
                tau_w[idx] = 0.0
        return tau_w

    def derivatives(self, state: np.ndarray, tau_cmd_body: np.ndarray) -> np.ndarray:
        """Per-wheel second-order actuator dynamics for H_rw(s)."""
        x = np.asarray(state, dtype=float).reshape(self.state_size)
        tau_w_sat = self.saturate_wheel_torque(self.allocate_body_to_wheels(tau_cmd_body))
        x_dot = np.zeros_like(x)
        h_w = np.clip(x[2::3], -self.h_w_limit, self.h_w_limit)
        tau_w_actual = self._apply_output_saturation_and_momentum_limit(
            h_w, self._raw_wheel_torque_from_filter_state(x)
        )

        for idx in range(self.n_wheels):
            x1 = x[3 * idx]
            x2 = x[3 * idx + 1]
            u_i = tau_w_sat[idx]
            x_dot[3 * idx] = x2
            x_dot[3 * idx + 1] = -self.a0 * x1 - self.a1 * x2 + u_i
            x_dot[3 * idx + 2] = -tau_w_actual[idx]

        return x_dot

    def output(self, state: np.ndarray, tau_cmd_body: np.ndarray) -> RWOutput:
        x = np.asarray(state, dtype=float).reshape(self.state_size)
        tau_w_cmd = self.allocate_body_to_wheels(tau_cmd_body)
        tau_w_sat = self.saturate_wheel_torque(tau_w_cmd)
        h_w = np.clip(x[2::3], -self.h_w_limit, self.h_w_limit)
        tau_w_actual = self._apply_output_saturation_and_momentum_limit(
            h_w, self._raw_wheel_torque_from_filter_state(x)
        )

        tau_body_actual = self.Z @ tau_w_actual
        h_body = self.Z @ h_w
        return RWOutput(
            tau_w_cmd=tau_w_cmd,
            tau_w_sat=tau_w_sat,
            tau_w_actual=tau_w_actual,
            tau_body_actual=tau_body_actual,
            h_w=h_w,
            h_body=h_body,
        )
