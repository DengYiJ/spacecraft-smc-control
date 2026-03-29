from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from spacecraft_env import SpacecraftEnv


@dataclass(frozen=True)
class APFZoneContribution:
    obstacle_index: int
    tilde_q: np.ndarray
    tilde_eta: float
    tilde_eps: np.ndarray
    tilde_eps_norm: float
    omega_repulsive_inertial: np.ndarray
    angle_rad: float
    angle_deg: float


@dataclass(frozen=True)
class APFStepResult:
    q_error: np.ndarray
    boresight_inertial: np.ndarray
    obstacle_angles_deg: np.ndarray
    obstacle_tilde_eps_norm: np.ndarray
    obstacle_tilde_eta: np.ndarray
    obstacle_repulsive_inertial: np.ndarray
    omega_attractive_inertial: np.ndarray
    omega_repulsive_inertial: np.ndarray
    omega_field_inertial: np.ndarray
    omega_ref_body: np.ndarray
    q_ref_next: np.ndarray
    zone_contributions: list[APFZoneContribution]


class APFGuidance:
    """APF-based outer-loop guidance from Section 4.1 of the paper.

    The class computes the guidance angular-rate command at the APF update rate
    (1 Hz in the paper) and supports zero-order-hold use by the inner-loop
    controller between updates.

    Assumptions explicitly encoded here:
    - The attractive APF follows Eq. (14)-(15).
    - The total guidance field follows Eq. (17).
    - The repulsive contribution uses the shortest-rotation quaternion from
      Eq. (11) and the hyperbolic field described in Section 4.1.2.
    - The reference quaternion q* is propagated continuously according to
      Eq. (31), starting from q*_0 = q_0 as stated in Section 4.1.3.
    """

    def __init__(
        self,
        q_d: np.ndarray,
        forbidden_directions: np.ndarray,
        boresight_body: np.ndarray,
        theta_min_rad: float,
        inertia: np.ndarray,
        tau_bar_nm: float,
        omega_bar_rad_s: float,
        guidance_period_s: float = 1.0,
        repulsion_mode: str = "sum",
        repulsion_eps_floor: float = 1.0e-6,
    ) -> None:
        self.q_d = SpacecraftEnv.normalize_quaternion(q_d)
        forbidden_directions = np.asarray(forbidden_directions, dtype=float)
        if forbidden_directions.size == 0:
            self.forbidden_directions = forbidden_directions.reshape(0, 3)
        else:
            self.forbidden_directions = SpacecraftEnv._normalize_rows(
                np.atleast_2d(forbidden_directions)
            )
        self.boresight_body = SpacecraftEnv._normalize(
            np.asarray(boresight_body, dtype=float).reshape(3)
        )
        self.theta_min_rad = float(theta_min_rad)
        self.theta_min_deg = float(np.degrees(self.theta_min_rad))
        self.inertia = np.asarray(inertia, dtype=float)
        self.inertia_inv_norm = float(np.linalg.norm(np.linalg.inv(self.inertia), 2))
        self.tau_bar_nm = float(tau_bar_nm)
        self.omega_bar_rad_s = float(omega_bar_rad_s)
        self.guidance_period_s = float(guidance_period_s)
        self.repulsion_mode = str(repulsion_mode)
        self.repulsion_eps_floor = float(repulsion_eps_floor)

        # Eq. (15)
        self.alpha2 = 0.5 * self.omega_bar_rad_s
        self.eps_e_bar = (self.alpha2**2) / (self.inertia_inv_norm * self.tau_bar_nm)
        self.alpha1 = self.alpha2 / self.eps_e_bar

        # Proposition 1
        self.eps_tilde_min = float(np.sin(0.5 * self.theta_min_rad))
        self.zeta = self.alpha2 * self.eps_tilde_min**2

        self.last_update_time: float | None = None
        self.segment_start_q_ref: np.ndarray | None = None
        self.omega_ref_body_hold = np.zeros(3, dtype=float)
        self.last_result: APFStepResult | None = None

    @classmethod
    def from_arg(cls, arg: SimpleNamespace) -> "APFGuidance":
        apf_cfg = getattr(arg, "apf", None)
        guidance_period_s = 1.0 if apf_cfg is None else apf_cfg.guidance_period_s
        repulsion_mode = "sum" if apf_cfg is None else apf_cfg.repulsion_mode
        repulsion_eps_floor = 1.0e-6 if apf_cfg is None else apf_cfg.repulsion_eps_floor
        return cls(
            q_d=arg.q_d,
            forbidden_directions=arg.forbidden_zone_dirs,
            boresight_body=arg.boresight_body,
            theta_min_rad=arg.theta_min_rad,
            inertia=arg.I_star,
            tau_bar_nm=arg.rw.tau_bar_nm,
            omega_bar_rad_s=arg.rw.omega_bar_rad_s,
            guidance_period_s=guidance_period_s,
            repulsion_mode=repulsion_mode,
            repulsion_eps_floor=repulsion_eps_floor,
        )

    def reset(self) -> None:
        """Clear held reference data before starting a new simulation run."""
        self.last_update_time = None
        self.segment_start_q_ref = None
        self.omega_ref_body_hold = np.zeros(3, dtype=float)
        self.last_result = None

    @staticmethod
    def sign_plus(value: float) -> float:
        """Positive sign function used in Eq. (14)."""
        return 1.0 if value >= 0.0 else -1.0

    @staticmethod
    def _quaternion_increment(omega_body: np.ndarray, dt: float) -> np.ndarray:
        omega_body = np.asarray(omega_body, dtype=float).reshape(3)
        omega_norm = float(np.linalg.norm(omega_body))
        if omega_norm < 1.0e-15 or dt <= 0.0:
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)

        half_angle = 0.5 * omega_norm * dt
        axis = omega_body / omega_norm
        return np.concatenate(([np.cos(half_angle)], axis * np.sin(half_angle)))

    def propagate_quaternion(
        self, q_ref: np.ndarray, omega_ref_body: np.ndarray, dt: float
    ) -> np.ndarray:
        """Exact constant-rate quaternion propagation over a sample interval."""
        delta_q = self._quaternion_increment(omega_ref_body, dt)
        q_next = SpacecraftEnv.quat_multiply(q_ref, delta_q)
        return SpacecraftEnv.normalize_quaternion(q_next)

    def quaternion_error(self, q: np.ndarray) -> np.ndarray:
        """Eq. (13): attitude error from the current attitude to the goal.

        With the passive quaternion convention of Eq. (7), the shortest
        rotation from the current attitude q to the desired attitude q_d is
        obtained through q_e = q_d otimes q^{-1}. This keeps the attractive APF
        aligned with the eigenaxis driving q toward q_d and reproduces the
        unwinding-free behavior discussed below Proposition 1.
        """
        q_unit = SpacecraftEnv.normalize_quaternion(q)
        return SpacecraftEnv.quat_multiply(self.q_d, SpacecraftEnv.quat_conjugate(q_unit))

    def attractive_rate_inertial(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Eq. (14)-(15): attractive APF angular rate in the inertial frame."""
        q_e = self.quaternion_error(SpacecraftEnv.normalize_quaternion(q))
        eta_e = float(q_e[0])
        eps_e = q_e[1:]
        eps_e_norm = float(np.linalg.norm(eps_e))
        sigma_eta = self.sign_plus(eta_e)

        if eps_e_norm <= self.eps_e_bar:
            omega_a = self.alpha1 * eps_e * sigma_eta
        else:
            omega_a = self.alpha2 * eps_e / eps_e_norm * sigma_eta

        return omega_a, q_e

    def _repulsive_contribution_for_zone(
        self, boresight_inertial: np.ndarray, obstacle_direction: np.ndarray, index: int
    ) -> APFZoneContribution:
        tilde_q = SpacecraftEnv.shortest_rotation_quaternion(
            boresight_inertial, obstacle_direction
        )
        tilde_eta = float(tilde_q[0])
        tilde_eps = tilde_q[1:]
        tilde_eps_norm = float(np.linalg.norm(tilde_eps))
        repulsive_den = max(tilde_eps_norm, self.repulsion_eps_floor) ** 3
        omega_r = -(self.zeta / repulsive_den) * tilde_eps

        cos_angle = float(
            np.clip(boresight_inertial @ obstacle_direction, -1.0, 1.0)
        )
        angle_rad = float(np.arccos(cos_angle))

        return APFZoneContribution(
            obstacle_index=index,
            tilde_q=tilde_q,
            tilde_eta=tilde_eta,
            tilde_eps=tilde_eps,
            tilde_eps_norm=tilde_eps_norm,
            omega_repulsive_inertial=omega_r,
            angle_rad=angle_rad,
            angle_deg=float(np.degrees(angle_rad)),
        )

    def repulsive_rate_inertial(
        self, q: np.ndarray
    ) -> tuple[np.ndarray, list[APFZoneContribution]]:
        """Section 4.1.2: hyperbolic repulsive APF term in the inertial frame."""
        q_unit = SpacecraftEnv.normalize_quaternion(q)
        boresight_inertial = SpacecraftEnv.body_to_inertial(q_unit, self.boresight_body)
        contributions = [
            self._repulsive_contribution_for_zone(boresight_inertial, obs, idx)
            for idx, obs in enumerate(self.forbidden_directions)
        ]

        if not contributions:
            return np.zeros(3, dtype=float), []

        if self.repulsion_mode == "nearest":
            active = min(contributions, key=lambda item: item.angle_rad)
            return active.omega_repulsive_inertial.copy(), [active]

        if self.repulsion_mode != "sum":
            raise ValueError("repulsion_mode must be either 'sum' or 'nearest'")

        omega_r_total = np.sum(
            [item.omega_repulsive_inertial for item in contributions], axis=0
        )
        return omega_r_total, contributions

    def compute_reference_rate(
        self, q: np.ndarray, q_ref_start: np.ndarray | None = None
    ) -> APFStepResult:
        """Eq. (17): combine attractive and repulsive fields into omega*.

        Eq. (31) states that q* is obtained by integrating omega* with the
        initial condition q*_0 = q_0. Accordingly, q_ref_start represents the
        current value of the continuously propagated reference quaternion.
        """
        q_unit = SpacecraftEnv.normalize_quaternion(q)
        q_ref_start = (
            q_unit
            if q_ref_start is None
            else SpacecraftEnv.normalize_quaternion(q_ref_start)
        )
        boresight_inertial = SpacecraftEnv.body_to_inertial(q_unit, self.boresight_body)
        omega_a, q_e = self.attractive_rate_inertial(q_unit)
        omega_r, zone_contributions = self.repulsive_rate_inertial(q_unit)
        omega_field_inertial = omega_a + omega_r
        omega_ref_body = (
            SpacecraftEnv.rotation_matrix_body_from_inertial(q_unit)
            @ omega_field_inertial
        )
        q_ref_next = self.propagate_quaternion(
            q_ref_start, omega_ref_body, self.guidance_period_s
        )

        obstacle_angles_deg = np.array(
            [item.angle_deg for item in zone_contributions], dtype=float
        )
        obstacle_tilde_eps_norm = np.array(
            [item.tilde_eps_norm for item in zone_contributions], dtype=float
        )
        obstacle_tilde_eta = np.array(
            [item.tilde_eta for item in zone_contributions], dtype=float
        )
        obstacle_repulsive = np.array(
            [item.omega_repulsive_inertial for item in zone_contributions], dtype=float
        )

        return APFStepResult(
            q_error=q_e,
            boresight_inertial=boresight_inertial,
            obstacle_angles_deg=obstacle_angles_deg,
            obstacle_tilde_eps_norm=obstacle_tilde_eps_norm,
            obstacle_tilde_eta=obstacle_tilde_eta,
            obstacle_repulsive_inertial=obstacle_repulsive,
            omega_attractive_inertial=omega_a,
            omega_repulsive_inertial=omega_r,
            omega_field_inertial=omega_field_inertial,
            omega_ref_body=omega_ref_body,
            q_ref_next=q_ref_next,
            zone_contributions=zone_contributions,
        )

    def update(self, t: float, state: np.ndarray) -> APFStepResult:
        """Run one APF guidance update, intended at 1 Hz in the paper."""
        q = np.asarray(state, dtype=float).reshape(-1)[0:4]
        if self.last_update_time is None or self.segment_start_q_ref is None:
            q_ref_start = SpacecraftEnv.normalize_quaternion(q)
        else:
            q_ref_start, _ = self.reference_at(t)

        result = self.compute_reference_rate(q, q_ref_start=q_ref_start)
        self.last_update_time = float(t)
        self.segment_start_q_ref = q_ref_start
        self.omega_ref_body_hold = result.omega_ref_body.copy()
        self.last_result = result
        return result

    def reference_at(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Return the held reference pair (q*, omega*) between APF updates."""
        if self.last_update_time is None or self.segment_start_q_ref is None:
            raise RuntimeError("Call update(t, state) before requesting references.")
        dt = float(t) - self.last_update_time
        q_ref = self.propagate_quaternion(self.segment_start_q_ref, self.omega_ref_body_hold, dt)
        return q_ref, self.omega_ref_body_hold.copy()
