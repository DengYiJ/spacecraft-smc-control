from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from apf_guidance import APFGuidance
from closed_loop_sim import ClosedLoopSimulator
from paper_args import arg as paper_arg
from result_utils import result_path
from rw_cluster import ReactionWheelCluster
from smc_controller import SMCController
from spacecraft_env import SpacecraftEnv


FIG13_TIME_S = 5000.0
FIG13_OUTPUT_DT_S = 1.0
FIG13_CAMPAIGN_CONTROL_DT_S = 0.5
FIG13_DEFAULT_RUNS = 8
FIG13_DEFAULT_SEED = 13


@dataclass(frozen=True)
class CampaignBand:
    time: np.ndarray
    mean: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    all_runs: np.ndarray


@dataclass(frozen=True)
class SampleScenario:
    actual_inertia: np.ndarray
    forbidden_directions: np.ndarray
    disturbance_delta: np.ndarray
    x0: np.ndarray


def make_uncertain_inertia(
    inertia_nominal: np.ndarray, relative_bound: float, rng: np.random.Generator
) -> np.ndarray:
    """Sample a symmetric inertia matrix with bounded element-wise uncertainty.

    The campaign focuses on inertia uncertainty, so the controller and guidance
    keep the nominal I*, while the plant uses this perturbed matrix.
    """
    I = np.asarray(inertia_nominal, dtype=float)
    for _ in range(200):
        s11, s22, s33 = 1.0 + rng.uniform(-relative_bound, relative_bound, size=3)
        s12 = 1.0 + rng.uniform(-relative_bound, relative_bound)
        s23 = 1.0 + rng.uniform(-relative_bound, relative_bound)
        sample = np.array(
            [
                [I[0, 0] * s11, I[0, 1] * s12, 0.0],
                [I[1, 0] * s12, I[1, 1] * s22, I[1, 2] * s23],
                [0.0, I[2, 1] * s23, I[2, 2] * s33],
            ],
            dtype=float,
        )
        if np.all(np.linalg.eigvalsh(sample) > 1.0e-6):
            return sample
    raise RuntimeError("failed to sample a positive-definite uncertain inertia matrix")


def _rodrigues_rotate(vec: np.ndarray, axis: np.ndarray, angle_rad: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    vec = np.asarray(vec, dtype=float)
    c = np.cos(angle_rad)
    s = np.sin(angle_rad)
    return c * vec + s * np.cross(axis, vec) + (1.0 - c) * axis * (axis @ vec)


def perturb_direction(
    direction: np.ndarray, max_angle_rad: float, rng: np.random.Generator
) -> np.ndarray:
    direction = np.asarray(direction, dtype=float).reshape(3)
    direction = direction / np.linalg.norm(direction)
    while True:
        trial = rng.normal(size=3)
        axis = np.cross(direction, trial)
        axis_norm = np.linalg.norm(axis)
        if axis_norm > 1.0e-12:
            axis = axis / axis_norm
            break
    angle_rad = rng.uniform(-max_angle_rad, max_angle_rad)
    rotated = _rodrigues_rotate(direction, axis, angle_rad)
    return rotated / np.linalg.norm(rotated)


def perturb_quaternion_nominal(
    q_nominal: np.ndarray, relative_bound: float, rng: np.random.Generator
) -> np.ndarray:
    """Sample a small rotation around the nominal quaternion.

    Table 2 states Delta q0 = +/-10% q0. For simulation, a small-angle
    perturbation is more physical than element-wise scaling of quaternion
    components. The rotation angle is scaled with the requested percentage.
    """
    q_nominal = np.asarray(q_nominal, dtype=float).reshape(4)
    axis = rng.normal(size=3)
    axis = axis / np.linalg.norm(axis)
    # A 10% variation of the initial attitude is interpreted as a bounded
    # small-angle perturbation around the nominal attitude, kept deliberately
    # mild so that the campaign remains consistent with the local-robustness
    # setting discussed in Sections 4.3 and 5.3.
    max_angle_rad = relative_bound * (0.5 * np.pi)
    angle_rad = rng.uniform(-max_angle_rad, max_angle_rad)
    delta_q = np.concatenate(
        ([np.cos(0.5 * angle_rad)], axis * np.sin(0.5 * angle_rad))
    )
    q = SpacecraftEnv.quat_multiply(delta_q, q_nominal)
    return SpacecraftEnv.normalize_quaternion(q)


def sample_bounded_disturbance_delta(
    disturbance_bound: float, rng: np.random.Generator
) -> np.ndarray:
    """Sample a constant bounded disturbance offset with ||delta_d|| <= d_bar."""
    direction = rng.normal(size=3)
    direction = direction / np.linalg.norm(direction)
    radius = rng.uniform(0.0, disturbance_bound)
    return radius * direction


def make_sample_scenario(
    relative_bound: float,
    rng: np.random.Generator,
    nonstatic_initial: bool = True,
    common_fz_rotation: bool = False,
    disturbance_scale: float = 1.0,
) -> SampleScenario:
    actual_inertia = make_uncertain_inertia(paper_arg.I_star, relative_bound, rng)

    q0 = perturb_quaternion_nominal(paper_arg.q0, relative_bound=0.10, rng=rng)
    if nonstatic_initial:
        omega0 = rng.uniform(-1.0e-3, 1.0e-3, size=3)
    else:
        omega0 = np.zeros(3, dtype=float)
    x0 = np.concatenate((q0, omega0, paper_arg.h0_body))

    max_fz_rotation = np.deg2rad(15.0)
    if common_fz_rotation:
        axis = rng.normal(size=3)
        axis = axis / np.linalg.norm(axis)
        angle_rad = rng.uniform(-max_fz_rotation, max_fz_rotation)
        forbidden = np.vstack(
            [
                _rodrigues_rotate(direction, axis, angle_rad)
                / np.linalg.norm(_rodrigues_rotate(direction, axis, angle_rad))
                for direction in paper_arg.forbidden_zone_dirs
            ]
        )
    else:
        forbidden = np.vstack(
            [
                perturb_direction(direction, max_fz_rotation, rng)
                for direction in paper_arg.forbidden_zone_dirs
            ]
        )

    disturbance_delta = sample_bounded_disturbance_delta(
        disturbance_scale * paper_arg.d_bar, rng
    )

    return SampleScenario(
        actual_inertia=actual_inertia,
        forbidden_directions=forbidden,
        disturbance_delta=disturbance_delta,
        x0=x0,
    )


def make_campaign_disturbance(scenario: SampleScenario):
    nominal_bias = paper_arg.disturbance.bias_body_nm
    nominal_amplitude = paper_arg.disturbance.sinusoid_amplitude_body_nm
    nominal_phase = paper_arg.disturbance.sinusoid_phase_rad
    omega = paper_arg.disturbance.sinusoid_frequency_rad_s

    def disturbance(t: float, _state: np.ndarray) -> np.ndarray:
        nominal = nominal_bias + nominal_amplitude * np.sin(
            omega * t + nominal_phase
        )
        return nominal + scenario.disturbance_delta

    return disturbance


def make_campaign_env(scenario: SampleScenario) -> SpacecraftEnv:
    return SpacecraftEnv(
        inertia=scenario.actual_inertia,
        u_max=np.full(3, np.inf, dtype=float),
        r_obs=scenario.forbidden_directions,
        b_s=paper_arg.boresight_body,
        keep_out_angle_rad=paper_arg.theta_min_rad,
        actuator_map=np.eye(3, dtype=float),
        disturbance=make_campaign_disturbance(scenario),
    )


def build_campaign_simulator(scenario: SampleScenario) -> ClosedLoopSimulator:
    return ClosedLoopSimulator(
        env=make_campaign_env(scenario),
        guidance=APFGuidance(
            q_d=paper_arg.q_d,
            forbidden_directions=scenario.forbidden_directions,
            boresight_body=paper_arg.boresight_body,
            theta_min_rad=paper_arg.theta_min_rad,
            inertia=paper_arg.I_star,
            tau_bar_nm=paper_arg.rw.tau_bar_nm,
            omega_bar_rad_s=paper_arg.rw.omega_bar_rad_s,
            guidance_period_s=paper_arg.apf.guidance_period_s,
            repulsion_mode=paper_arg.apf.repulsion_mode,
            repulsion_eps_floor=paper_arg.apf.repulsion_eps_floor,
        ),
        controller=SMCController.from_arg(paper_arg),
        rw_cluster=ReactionWheelCluster.from_arg(paper_arg),
        apf_period_s=paper_arg.apf.guidance_period_s,
        control_period_s=FIG13_CAMPAIGN_CONTROL_DT_S,
    )


def desired_error_norm_from_history(history) -> np.ndarray:
    """Fig. 13 quantity.

    The full quaternion 2-norm is always equal to one for unit quaternions.
    Therefore the only meaningful simulation error curve is the 2-norm of the
    vector part of the attitude error quaternion with respect to q_d.
    """
    q_hist = history.spacecraft_state[:, 0:4]
    q_d = paper_arg.q_d
    eps_norm = np.empty(q_hist.shape[0], dtype=float)
    for idx, q in enumerate(q_hist):
        q_e = SpacecraftEnv.quat_multiply(SpacecraftEnv.quat_conjugate(q_d), q)
        q_e = SpacecraftEnv.normalize_quaternion(q_e)
        eps_norm[idx] = np.linalg.norm(q_e[1:4])
    return eps_norm


def run_single_campaign_sample(
    relative_bound: float,
    seed: int,
    t_final: float,
    output_dt_s: float,
    nonstatic_initial: bool = True,
    common_fz_rotation: bool = False,
    disturbance_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    scenario = make_sample_scenario(
        relative_bound,
        rng,
        nonstatic_initial=nonstatic_initial,
        common_fz_rotation=common_fz_rotation,
        disturbance_scale=disturbance_scale,
    )
    simulator = build_campaign_simulator(scenario)
    history = simulator.run(
        t_final=t_final,
        x_sc0=scenario.x0,
        x_rw0=None,
        max_internal_step=FIG13_CAMPAIGN_CONTROL_DT_S,
        integrator="rk4",
    )

    time_grid = np.arange(0.0, t_final + 0.5 * output_dt_s, output_dt_s)
    eps_norm = desired_error_norm_from_history(history)
    eps_interp = np.interp(time_grid, history.time, eps_norm)
    return time_grid, eps_interp


def run_campaign(
    relative_bound: float,
    num_runs: int,
    base_seed: int,
    t_final: float = FIG13_TIME_S,
    output_dt_s: float = FIG13_OUTPUT_DT_S,
    nonstatic_initial: bool = True,
    common_fz_rotation: bool = False,
    disturbance_scale: float = 1.0,
) -> CampaignBand:
    curves = []
    time = None
    for run_idx in range(num_runs):
        seed = base_seed + 1000 * int(round(100 * relative_bound)) + run_idx
        time_i, curve_i = run_single_campaign_sample(
            relative_bound=relative_bound,
            seed=seed,
            t_final=t_final,
            output_dt_s=output_dt_s,
            nonstatic_initial=nonstatic_initial,
            common_fz_rotation=common_fz_rotation,
            disturbance_scale=disturbance_scale,
        )
        if time is None:
            time = time_i
        curves.append(curve_i)

    all_runs = np.asarray(curves, dtype=float)
    return CampaignBand(
        time=time,
        mean=np.mean(all_runs, axis=0),
        lower=np.min(all_runs, axis=0),
        upper=np.max(all_runs, axis=0),
        all_runs=all_runs,
    )


def plot_fig13(campaign_20: CampaignBand, campaign_30: CampaignBand) -> Path:
    fig, ax = plt.subplots(figsize=(8.6, 5.2), constrained_layout=True)

    ax.fill_between(
        campaign_20.time,
        campaign_20.lower,
        campaign_20.upper,
        color="#4f86c6",
        alpha=0.20,
        linewidth=0.0,
        label="Envelope 20% I*",
    )
    ax.plot(
        campaign_20.time,
        campaign_20.mean,
        color="#1f5aa6",
        linewidth=2.2,
        label="20% I*",
    )

    ax.fill_between(
        campaign_30.time,
        campaign_30.lower,
        campaign_30.upper,
        color="#d67b6d",
        alpha=0.20,
        linewidth=0.0,
        label="Envelope 30% I*",
    )
    ax.plot(
        campaign_30.time,
        campaign_30.mean,
        color="#b03a2e",
        linewidth=2.2,
        label="30% I*",
    )

    ax.set_xlim(0.0, FIG13_TIME_S)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(r"$\|\epsilon_e\|_2$")
    ax.set_title("Fig. 13-like Quaternion Error Campaign")
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.45)
    ax.legend(loc="upper right", frameon=True)

    output = result_path("fig13_like_quaternion_error_campaign.png")
    fig.savefig(output, dpi=220)
    plt.close(fig)
    return output


def write_summary(campaign_20: CampaignBand, campaign_30: CampaignBand) -> Path:
    output = result_path("fig13_campaign_summary.txt")
    lines = [
        "Fig. 13-like campaign summary",
        "Plotted quantity: ||epsilon_e||_2",
        f"20% I* final mean: {campaign_20.mean[-1]:.10e}",
        f"20% I* final envelope: [{campaign_20.lower[-1]:.10e}, {campaign_20.upper[-1]:.10e}]",
        f"30% I* final mean: {campaign_30.mean[-1]:.10e}",
        f"30% I* final envelope: [{campaign_30.lower[-1]:.10e}, {campaign_30.upper[-1]:.10e}]",
    ]
    output.write_text("\n".join(lines), encoding="utf-8")
    return output


def main() -> None:
    campaign_20 = run_campaign(
        relative_bound=0.20,
        num_runs=FIG13_DEFAULT_RUNS,
        base_seed=FIG13_DEFAULT_SEED,
    )
    campaign_30 = run_campaign(
        relative_bound=0.30,
        num_runs=FIG13_DEFAULT_RUNS,
        base_seed=FIG13_DEFAULT_SEED + 10000,
    )
    output = plot_fig13(campaign_20, campaign_30)
    summary = write_summary(campaign_20, campaign_30)
    print(f"Saved {output}")
    print(f"Saved {summary}")
    print(
        "Note: the plotted quantity is ||epsilon_e||_2, i.e. the vector-part norm "
        "of the quaternion error. The full quaternion 2-norm would be identically 1."
    )


if __name__ == "__main__":
    main()
