from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from spacecraft_env import SpacecraftEnv


def _normalize(vec: np.ndarray) -> np.ndarray:
    vec = np.asarray(vec, dtype=float).reshape(-1)
    return vec / np.linalg.norm(vec)


def corollary1_theta_min(theta_rad: float, n_forbidden: int) -> float:
    """Eq. (21): sufficient minimum angular distance for ||omega*|| <= omega_bar."""
    value = np.sqrt(n_forbidden) * np.sin(0.5 * theta_rad)
    return 2.0 * np.arcsin(np.clip(value, -1.0, 1.0))


def corollary1_theta_hat(theta_rad: float, other_theta_rad: np.ndarray) -> float:
    """Eq. (20): conservative guaranteed keep-out angle under multiple FZs.

    The equation depends on the instantaneous angular distances to the other
    forbidden directions. This helper evaluates the closed-form expression for a
    given set of those distances.
    """
    other_theta_rad = np.asarray(other_theta_rad, dtype=float).reshape(-1)
    sin_sq_theta = np.sin(0.5 * theta_rad) ** 2
    if other_theta_rad.size == 0:
        return float(theta_rad)
    denom = 1.0 + np.sum(
        sin_sq_theta / np.maximum(np.sin(0.5 * other_theta_rad) ** 2, 1.0e-15)
    )
    return 2.0 * np.arcsin(np.sqrt(np.clip(sin_sq_theta / denom, 0.0, 1.0)))


def make_pyramidal_rw_map(alpha_rad: float, beta_rad: float) -> np.ndarray:
    """Eq. (8): 4-wheel pyramidal cluster matrix Z."""
    ca = np.cos(alpha_rad)
    sa = np.sin(alpha_rad)
    cb = np.cos(beta_rad)
    sb = np.sin(beta_rad)
    return np.array(
        [
            [ca * cb, -sa * cb, -ca * cb, sa * cb],
            [sa * cb, ca * cb, -sa * cb, -ca * cb],
            [sb, sb, sb, sb],
        ],
        dtype=float,
    )


def make_orbital_disturbance(arg: SimpleNamespace):
    """Build the disturbance torque d(t) from the paper parameters.

    Assumption:
    the bias and sinusoidal terms act component-wise on the three body axes with
    zero phase shift because the paper excerpt provides magnitudes but not axis
    phases. The controller design bound is kept equal to the quoted value
    arg.d_bar = 8.7e-5 Nm.
    """

    bias = arg.disturbance.bias_body_nm
    amplitude = arg.disturbance.sinusoid_amplitude_body_nm
    omega = arg.disturbance.sinusoid_frequency_rad_s
    phase = arg.disturbance.sinusoid_phase_rad

    def disturbance(t: float, _state: np.ndarray) -> np.ndarray:
        return bias + amplitude * np.sin(omega * t + phase)

    return disturbance


def build_paper_args() -> SimpleNamespace:
    arg = SimpleNamespace()

    arg.I_star = np.array(
        [
            [30.0, -3.0, 0.0],
            [-3.0, 30.0, -2.0],
            [0.0, -2.0, 40.0],
        ],
        dtype=float,
    )
    arg.A_I_bar = 0.20 * arg.I_star

    arg.disturbance = SimpleNamespace(
        bias_scalar_nm=1.0e-6,
        sinusoid_amplitude_scalar_nm=5.0e-5,
        sinusoid_frequency_rad_s=1.0e-3,
        bound_nm=8.7e-5,
        bias_body_nm=np.full(3, 1.0e-6, dtype=float),
        sinusoid_amplitude_body_nm=np.full(3, 5.0e-5, dtype=float),
        sinusoid_phase_rad=np.zeros(3, dtype=float),
    )
    arg.d_bar = arg.disturbance.bound_nm

    arg.rw = SimpleNamespace()
    arg.rw.torque_limit_per_wheel_nm = 5.0e-3
    arg.rw.momentum_limit_per_wheel_nms = 0.12
    arg.rw.alpha_deg = 45.0
    arg.rw.beta_deg = 35.0
    arg.rw.alpha_rad = np.deg2rad(arg.rw.alpha_deg)
    arg.rw.beta_rad = np.deg2rad(arg.rw.beta_deg)
    arg.rw.Z = make_pyramidal_rw_map(arg.rw.alpha_rad, arg.rw.beta_rad)
    arg.rw.wheel_count = arg.rw.Z.shape[1]
    arg.rw.u_max = np.full(arg.rw.wheel_count, arg.rw.torque_limit_per_wheel_nm)
    arg.rw.tau_bar_nm = 8.2e-3
    arg.rw.h_bar_nms = 0.1968
    arg.rw.omega_bar_rad_s = 3.7e-3
    arg.rw.transfer_num = (1.214, 0.7625)
    arg.rw.transfer_den = (1.0, 2.4, 0.7625)
    arg.rw.tau_bar_from_geometry_nm = (
        2.0 * np.cos(arg.rw.beta_rad) * arg.rw.torque_limit_per_wheel_nm
    )
    arg.rw.h_bar_from_geometry_nms = (
        2.0 * np.cos(arg.rw.beta_rad) * arg.rw.momentum_limit_per_wheel_nms
    )

    arg.forbidden_zone_dirs_raw = np.array(
        [
            [-0.497, 0.713, -0.495],
            [0.033, 0.984, -0.177],
            [-0.116, 0.843, 0.528],
        ],
        dtype=float,
    )
    arg.forbidden_zone_dirs = np.vstack(
        [_normalize(row) for row in arg.forbidden_zone_dirs_raw]
    )
    arg.forbidden_zone_count = arg.forbidden_zone_dirs.shape[0]
    arg.theta_min_deg = 15.0
    arg.theta_min_rad = np.deg2rad(arg.theta_min_deg)
    arg.theta_min_sufficient_rad = corollary1_theta_min(
        arg.theta_min_rad, arg.forbidden_zone_count
    )
    arg.theta_min_sufficient_deg = float(np.degrees(arg.theta_min_sufficient_rad))

    arg.controller = SimpleNamespace(
        apf_gain_rule="derive_as_described_in_article",
        k=1.02,
        lambda_=0.01,
        gamma=2.0e-4,
        sigma_bar=5.0e-4,
        smc_period_s=0.05,
    )

    arg.apf = SimpleNamespace()
    arg.apf.guidance_period_s = 1.0
    arg.apf.inertia_inv_norm = float(np.linalg.norm(np.linalg.inv(arg.I_star), 2))
    arg.apf.omega_bar_rad_s = arg.rw.omega_bar_rad_s
    arg.apf.tau_bar_nm = arg.rw.tau_bar_nm
    arg.apf.alpha2 = 0.5 * arg.apf.omega_bar_rad_s
    arg.apf.eps_e_bar = (arg.apf.alpha2**2) / (
        arg.apf.inertia_inv_norm * arg.apf.tau_bar_nm
    )
    arg.apf.alpha1 = arg.apf.alpha2 / arg.apf.eps_e_bar
    arg.apf.eps_tilde_min = float(np.sin(0.5 * arg.theta_min_rad))
    arg.apf.zeta = arg.apf.alpha2 * arg.apf.eps_tilde_min**2
    arg.apf.repulsion_mode = "sum"
    arg.apf.repulsion_eps_floor = 1.0e-6
    arg.apf.theta_hat_fn = corollary1_theta_hat

    arg.q0_raw = np.array([-0.306, 0.530, 0.660, -0.436], dtype=float)
    arg.q0 = _normalize(arg.q0_raw)
    arg.omega0 = np.zeros(3, dtype=float)
    arg.h0_body = np.zeros(3, dtype=float)
    arg.h0_wheels = np.zeros(arg.rw.wheel_count, dtype=float)

    arg.boresight_body_raw = 0.5774 * np.ones(3, dtype=float)
    arg.boresight_body = _normalize(arg.boresight_body_raw)
    arg.reference_direction_raw = 0.5774 * np.ones(3, dtype=float)
    arg.reference_direction = _normalize(arg.reference_direction_raw)
    arg.q_d = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)

    arg.x0 = np.concatenate((arg.q0, arg.omega0, arg.h0_body))

    return arg


def build_paper_env(
    arg: SimpleNamespace | None = None,
    include_disturbance: bool = True,
    body_torque_input: bool = True,
) -> SpacecraftEnv:
    if arg is None:
        arg = build_paper_args()

    disturbance = make_orbital_disturbance(arg) if include_disturbance else None
    actuator_map = np.eye(3, dtype=float) if body_torque_input else arg.rw.Z
    u_max = (
        np.full(3, np.inf, dtype=float)
        if body_torque_input
        else arg.rw.u_max
    )
    return SpacecraftEnv(
        inertia=arg.I_star,
        u_max=u_max,
        r_obs=arg.forbidden_zone_dirs,
        b_s=arg.boresight_body,
        keep_out_angle_rad=arg.theta_min_rad,
        actuator_map=actuator_map,
        disturbance=disturbance,
    )


arg = build_paper_args()
