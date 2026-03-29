from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from spacecraft_env import SpacecraftEnv


@dataclass(frozen=True)
class SMCStepResult:
    q_error: np.ndarray
    omega_error: np.ndarray
    sigma: np.ndarray
    sat_sigma: np.ndarray
    u_normalized: np.ndarray
    tau_cmd_body: np.ndarray


class SMCController:
    """Boundary-layer SMC tracking law from Eq. (32)-(35)."""

    def __init__(
        self,
        inertia_nominal: np.ndarray,
        lambda_gain: float,
        gamma_gain: float,
        sigma_bar: float,
        smc_period_s: float = 0.05,
    ) -> None:
        self.inertia_nominal = np.asarray(inertia_nominal, dtype=float)
        self.lambda_gain = float(lambda_gain)
        self.gamma_gain = float(gamma_gain)
        self.sigma_bar = float(sigma_bar)
        self.smc_period_s = float(smc_period_s)
        self.S = self.sigma_bar / np.sqrt(3.0)
        self.Lambda = np.diag(np.full(3, self.lambda_gain, dtype=float))
        self.Gamma = np.diag(np.full(3, self.gamma_gain, dtype=float))

    @classmethod
    def from_arg(cls, arg: SimpleNamespace) -> "SMCController":
        return cls(
            inertia_nominal=arg.I_star,
            lambda_gain=arg.controller.lambda_,
            gamma_gain=arg.controller.gamma,
            sigma_bar=arg.controller.sigma_bar,
            smc_period_s=arg.controller.smc_period_s,
        )

    def quaternion_error(self, q_ref: np.ndarray, q: np.ndarray) -> np.ndarray:
        """Eq. (32): e_q = conj(q*) otimes q."""
        e_q = SpacecraftEnv.quat_multiply(SpacecraftEnv.quat_conjugate(q_ref), q)
        if e_q[0] < 0.0:
            e_q = -e_q
        return SpacecraftEnv.normalize_quaternion(e_q)

    def boundary_layer_saturation(self, sigma: np.ndarray) -> np.ndarray:
        """Eq. (35): element-wise boundary-layer saturation."""
        sigma = np.asarray(sigma, dtype=float).reshape(3)
        sat_sigma = np.empty(3, dtype=float)
        for idx, value in enumerate(sigma):
            if abs(value) >= self.S:
                sat_sigma[idx] = np.sign(value)
            else:
                sat_sigma[idx] = value / self.S
        return sat_sigma

    def compute(
        self,
        state: np.ndarray,
        q_ref: np.ndarray,
        omega_ref_body: np.ndarray,
    ) -> SMCStepResult:
        """Compute the SMC command for the current tracking errors."""
        x = np.asarray(state, dtype=float).reshape(-1)
        q = SpacecraftEnv.normalize_quaternion(x[0:4])
        omega = x[4:7]
        q_ref = SpacecraftEnv.normalize_quaternion(q_ref)
        omega_ref_body = np.asarray(omega_ref_body, dtype=float).reshape(3)

        e_q = self.quaternion_error(q_ref, q)
        e_eps = e_q[1:]
        e_omega = omega - omega_ref_body

        sigma = e_omega + self.Lambda @ e_eps
        sat_sigma = self.boundary_layer_saturation(sigma)

        # Eq. (34)
        u = -(self.Gamma @ sat_sigma)

        # Section 5.1: the normalized control input is premultiplied by I*.
        tau_cmd_body = self.inertia_nominal @ u

        return SMCStepResult(
            q_error=e_q,
            omega_error=e_omega,
            sigma=sigma,
            sat_sigma=sat_sigma,
            u_normalized=u,
            tau_cmd_body=tau_cmd_body,
        )
