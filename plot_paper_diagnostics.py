from __future__ import annotations

from time import perf_counter

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from apf_guidance import APFGuidance
from closed_loop_sim import ClosedLoopSimulator
from paper_args import arg, build_paper_env
from result_utils import result_path
from rw_cluster import ReactionWheelCluster
from smc_controller import SMCController


FIG9_MAX_TIME_S = 3000.0
FIG_DIAGNOSTIC_TIME_S = 6000.0
FIG9_MAX_INTERNAL_STEP_S = 0.05
FIG9_ALIGNMENT_TOL_DEG = 1.0
FIG9_TRACK_TOL = 1.0e-3
FIG9_OMEGA_TOL = 1.0e-3
FIG9_DWELL_TIME_S = 20.0


def make_no_forbidden_guidance() -> APFGuidance:
    return APFGuidance(
        q_d=arg.q_d,
        forbidden_directions=np.empty((0, 3), dtype=float),
        boresight_body=arg.boresight_body,
        theta_min_rad=arg.theta_min_rad,
        inertia=arg.I_star,
        tau_bar_nm=arg.rw.tau_bar_nm,
        omega_bar_rad_s=arg.rw.omega_bar_rad_s,
        guidance_period_s=arg.apf.guidance_period_s,
        repulsion_mode=arg.apf.repulsion_mode,
        repulsion_eps_floor=arg.apf.repulsion_eps_floor,
    )


def build_simulators() -> tuple[ClosedLoopSimulator, ClosedLoopSimulator]:
    env = build_paper_env(arg, include_disturbance=True, body_torque_input=True)
    full = ClosedLoopSimulator(
        env=env,
        guidance=APFGuidance.from_arg(arg),
        controller=SMCController.from_arg(arg),
        rw_cluster=ReactionWheelCluster.from_arg(arg),
        apf_period_s=arg.apf.guidance_period_s,
        control_period_s=arg.controller.smc_period_s,
    )
    no_fz = ClosedLoopSimulator(
        env=env,
        guidance=make_no_forbidden_guidance(),
        controller=SMCController.from_arg(arg),
        rw_cluster=ReactionWheelCluster.from_arg(arg),
        apf_period_s=arg.apf.guidance_period_s,
        control_period_s=arg.controller.smc_period_s,
    )
    return full, no_fz


def boresight_angle_to_reference_deg(history) -> np.ndarray:
    reference = arg.reference_direction / np.linalg.norm(arg.reference_direction)
    cos_angle = np.clip(history.boresight_inertial @ reference, -1.0, 1.0)
    return np.degrees(np.arccos(cos_angle))


def slice_history(history, last_index: int):
    sliced = {}
    n_time = history.time.shape[0]
    for name in history.__dataclass_fields__:
        value = getattr(history, name)
        if isinstance(value, np.ndarray) and value.shape and value.shape[0] == n_time:
            sliced[name] = value[: last_index + 1].copy()
        else:
            sliced[name] = value
    return history.__class__(**sliced)


def slice_history_to_time(history, t_end: float):
    idx = int(np.searchsorted(history.time, t_end, side="right") - 1)
    idx = max(0, min(idx, history.time.size - 1))
    return slice_history(history, idx)


def convergence_index(
    history,
    angle_tol_deg: float = FIG9_ALIGNMENT_TOL_DEG,
    track_tol: float = FIG9_TRACK_TOL,
    omega_tol: float = FIG9_OMEGA_TOL,
    dwell_time_s: float = FIG9_DWELL_TIME_S,
) -> int | None:
    boresight_angle_deg = boresight_angle_to_reference_deg(history)
    track_error = np.linalg.norm(history.q_error_smc[:, 1:4], axis=1)
    omega_norm = np.linalg.norm(history.spacecraft_state[:, 4:7], axis=1)
    converged_now = (
        (boresight_angle_deg <= angle_tol_deg)
        & (track_error <= track_tol)
        & (omega_norm <= omega_tol)
    )

    if not np.any(converged_now):
        return None

    candidate_indices = np.flatnonzero(converged_now)
    for start_idx in candidate_indices:
        t_stop = history.time[start_idx] + dwell_time_s
        end_idx = int(np.searchsorted(history.time, t_stop, side="right") - 1)
        if end_idx < start_idx:
            continue
        if end_idx >= history.time.size:
            end_idx = history.time.size - 1
        if np.all(converged_now[start_idx : end_idx + 1]):
            return start_idx
    return None


def prepare_fig9_history(history):
    idx = convergence_index(history)
    if idx is None:
        trimmed = history
        converged = False
    else:
        trimmed = slice_history(history, idx)
        converged = True
    final_angle_deg = float(boresight_angle_to_reference_deg(trimmed)[-1])
    return trimmed, {
        "converged": converged,
        "stop_time_s": float(trimmed.time[-1]),
        "final_angle_deg": final_angle_deg,
    }


def cone_circle(direction: np.ndarray, half_angle: float, n_points: int = 240) -> np.ndarray:
    direction = np.asarray(direction, dtype=float).reshape(3)
    direction = direction / np.linalg.norm(direction)
    if abs(direction[0]) < 0.9:
        ref = np.array([1.0, 0.0, 0.0])
    else:
        ref = np.array([0.0, 1.0, 0.0])
    e1 = np.cross(direction, ref)
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(direction, e1)
    phi = np.linspace(0.0, 2.0 * np.pi, n_points)
    circle = (
        np.cos(half_angle) * direction[:, None]
        + np.sin(half_angle)
        * (e1[:, None] * np.cos(phi)[None, :] + e2[:, None] * np.sin(phi)[None, :])
    )
    return circle


def cone_surface(direction: np.ndarray, half_angle: float, n_azimuth: int = 80, n_radial: int = 28) -> np.ndarray:
    direction = np.asarray(direction, dtype=float).reshape(3)
    direction = direction / np.linalg.norm(direction)
    circle = cone_circle(direction, half_angle, n_points=n_azimuth).T
    scales = np.linspace(0.0, 1.0, n_radial)
    return scales[:, None, None] * circle[None, :, :]


def _draw_fig9_scene(ax, history_full, history_no_fz) -> None:
    u = np.linspace(0.0, 2.0 * np.pi, 120)
    v = np.linspace(0.0, np.pi, 60)
    xs = np.outer(np.cos(u), np.sin(v))
    ys = np.outer(np.sin(u), np.sin(v))
    zs = np.outer(np.ones_like(u), np.cos(v))
    ax.plot_surface(
        xs,
        ys,
        zs,
        rstride=2,
        cstride=2,
        color="#d8e6f2",
        alpha=0.22,
        linewidth=0.0,
        shade=True,
        zorder=0,
    )
    ax.plot_wireframe(
        xs,
        ys,
        zs,
        color="#6f89a6",
        linewidth=0.45,
        alpha=0.45,
        zorder=1,
    )

    path_full = history_full.boresight_inertial
    path_no_fz = history_no_fz.boresight_inertial
    ax.plot(
        path_no_fz[:, 0],
        path_no_fz[:, 1],
        path_no_fz[:, 2],
        color="#e0b100",
        linewidth=2.6,
        label="No forbidden zones",
        zorder=5,
    )
    ax.plot(
        path_full[:, 0],
        path_full[:, 1],
        path_full[:, 2],
        color="#0d6d90",
        linewidth=2.8,
        label="With forbidden zones",
        zorder=6,
    )

    ax.scatter(
        path_full[0, 0],
        path_full[0, 1],
        path_full[0, 2],
        color="black",
        s=60,
        label="Start",
        zorder=10,
    )
    ax.scatter(
        path_no_fz[-1, 0],
        path_no_fz[-1, 1],
        path_no_fz[-1, 2],
        color="#e0b100",
        edgecolors="black",
        linewidths=0.6,
        s=62,
        label="End (no FZ)",
        zorder=10,
    )
    ax.scatter(
        path_full[-1, 0],
        path_full[-1, 1],
        path_full[-1, 2],
        color="#0d6d90",
        edgecolors="black",
        linewidths=0.6,
        s=62,
        label="End (with FZ)",
        zorder=10,
    )
    ax.scatter(
        arg.reference_direction[0],
        arg.reference_direction[1],
        arg.reference_direction[2],
        color="#1a8f3c",
        edgecolors="black",
        linewidths=0.7,
        s=115,
        marker="*",
        label="Reference",
        zorder=12,
    )

    for idx, direction in enumerate(arg.forbidden_zone_dirs):
        cone = cone_surface(direction, arg.theta_min_rad)
        ax.plot_surface(
            cone[:, :, 0],
            cone[:, :, 1],
            cone[:, :, 2],
            color="#c44e52",
            alpha=0.18,
            linewidth=0.0,
            shade=False,
            zorder=2,
        )
        circle = cone_circle(direction, arg.theta_min_rad)
        ax.plot(circle[0], circle[1], circle[2], color="#7f1d1d", linewidth=1.3, alpha=0.98, zorder=8)
        ax.plot(
            [0.0, direction[0]],
            [0.0, direction[1]],
            [0.0, direction[2]],
            color="#7f1d1d",
            linewidth=1.0,
            linestyle="--",
            alpha=0.8,
            zorder=7,
        )
        ax.scatter(direction[0], direction[1], direction[2], color="#7f1d1d", marker="x", s=48, zorder=9)
        ax.text(direction[0], direction[1], direction[2], f" n{idx+1}")

    ax.set_title("Fig. 9-like boresight trajectory on the unit sphere")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.set_box_aspect([1, 1, 1])
    ax.set_facecolor("#f5f7fb")
    ax.xaxis.pane.set_facecolor((0.94, 0.96, 0.99, 1.0))
    ax.yaxis.pane.set_facecolor((0.94, 0.96, 0.99, 1.0))
    ax.zaxis.pane.set_facecolor((0.94, 0.96, 0.99, 1.0))
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)
    ax.set_zlim(-1.05, 1.05)


def plot_fig9_like(history_full, history_no_fz) -> None:
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    fig = plt.figure(figsize=(10, 8.5))
    ax = fig.add_subplot(111, projection="3d")
    _draw_fig9_scene(ax, history_full, history_no_fz)
    ax.view_init(elev=22, azim=145)
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(result_path("fig9_like_boresight_paths.png"), dpi=180)
    plt.close(fig)


def save_fig9_rotation(history_full, history_no_fz) -> None:
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(111, projection="3d")
    _draw_fig9_scene(ax, history_full, history_no_fz)
    ax.legend(loc="upper left", fontsize=8)

    n_frames = 120
    azimuths = np.linspace(145.0, 505.0, n_frames, endpoint=False)

    def update(frame_idx: int):
        ax.view_init(elev=22, azim=float(azimuths[frame_idx]))
        return ()

    animation = FuncAnimation(fig, update, frames=n_frames, interval=90, blit=False)
    animation.save(
        result_path("fig9_like_boresight_paths_rotating.gif"),
        writer=PillowWriter(fps=6),
        dpi=140,
    )
    plt.close(fig)


def plot_fig10_like(history) -> None:
    t = history.time
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)

    for idx in range(history.h_w.shape[1]):
        axes[0, 0].plot(t, history.h_w[:, idx], linewidth=1.2, label=fr"$h^w_{idx+1}$")
    axes[0, 0].axhline(arg.rw.momentum_limit_per_wheel_nms, color="k", linestyle="--", linewidth=0.9)
    axes[0, 0].axhline(-arg.rw.momentum_limit_per_wheel_nms, color="k", linestyle="--", linewidth=0.9)
    axes[0, 0].set_title("Wheel angular momentum")
    axes[0, 0].set_ylabel("[Nms]")
    axes[0, 0].set_xlim(0.0, 6000.0)
    axes[0, 0].set_ylim(-0.10, 0.10)
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(ncol=2, fontsize=9)

    for idx in range(history.tau_w_actual.shape[1]):
        axes[0, 1].plot(t, history.tau_w_actual[:, idx], linewidth=1.2, label=fr"$\tau^w_{idx+1}$")
    axes[0, 1].axhline(arg.rw.torque_limit_per_wheel_nm, color="k", linestyle="--", linewidth=0.9)
    axes[0, 1].axhline(-arg.rw.torque_limit_per_wheel_nm, color="k", linestyle="--", linewidth=0.9)
    axes[0, 1].set_title("Wheel torque")
    axes[0, 1].set_ylabel("[Nm]")
    axes[0, 1].set_xlim(0.0, 6000.0)
    axes[0, 1].set_ylim(-5.0e-3, 5.0e-3)
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(ncol=2, fontsize=9)

    for idx, label in enumerate([r"$q_0$", r"$q_1$", r"$q_2$", r"$q_3$"]):
        axes[1, 0].plot(t, history.spacecraft_state[:, idx], linewidth=1.2, label=label)
    axes[1, 0].axhline(0.0, color="k", linestyle=":", linewidth=0.8, alpha=0.5)
    axes[1, 0].set_title("Satellite quaternion evolution")
    axes[1, 0].set_xlabel("Time [s]")
    axes[1, 0].set_ylabel("[-]")
    axes[1, 0].set_xlim(0.0, 6000.0)
    axes[1, 0].set_ylim(-1.0, 1.0)
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(ncol=4, fontsize=9)

    for idx, label in enumerate([r"$\sigma_1$", r"$\sigma_2$", r"$\sigma_3$"]):
        axes[1, 1].plot(t, history.sigma[:, idx], linewidth=1.2, label=label)
    s_bound = arg.controller.sigma_bar / np.sqrt(3.0)
    axes[1, 1].axhline(s_bound, color="k", linestyle="--", linewidth=0.9)
    axes[1, 1].axhline(-s_bound, color="k", linestyle="--", linewidth=0.9)
    axes[1, 1].set_title("Sliding variable")
    axes[1, 1].set_xlabel("Time [s]")
    axes[1, 1].set_ylabel("[-]")
    axes[1, 1].set_xlim(0.0, 6000.0)
    axes[1, 1].set_ylim(-1.5e-3, 5.0e-4)
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend(fontsize=9)

    fig.suptitle("Fig. 10-like closed-loop histories", y=1.02)
    fig.tight_layout()
    fig.savefig(result_path("fig10_like_closed_loop_histories.png"), dpi=180)


def plot_fig11_like(history) -> None:
    t = history.time
    zoom_mask = t <= 100.0
    tail_start = max(t[-1] - 100.0, 0.0)
    tail_mask = t >= tail_start

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    for idx in range(history.tau_w_actual.shape[1]):
        axes[0, 0].plot(t[zoom_mask], history.tau_w_actual[zoom_mask, idx], linewidth=1.2, label=fr"$\tau^w_{idx+1}$")
    axes[0, 0].axhline(arg.rw.torque_limit_per_wheel_nm, color="k", linestyle="--", linewidth=0.9)
    axes[0, 0].axhline(-arg.rw.torque_limit_per_wheel_nm, color="k", linestyle="--", linewidth=0.9)
    axes[0, 0].set_title("Wheel torque zoom-in (0-100 s)")
    axes[0, 0].set_xlabel("Time [s]")
    axes[0, 0].set_ylabel("[Nm]")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(ncol=2, fontsize=9)

    e_eps = history.q_error_smc[:, 1:4]
    for idx, label in enumerate([r"$e_{q1}$", r"$e_{q2}$", r"$e_{q3}$"]):
        axes[0, 1].plot(t, e_eps[:, idx], linewidth=1.2, label=label)
    axes[0, 1].axhline(5.0e-5, color="k", linestyle="--", linewidth=0.9)
    axes[0, 1].axhline(-5.0e-5, color="k", linestyle="--", linewidth=0.9)
    axes[0, 1].set_title("Tracking quaternion error vector part")
    axes[0, 1].set_xlabel("Time [s]")
    axes[0, 1].set_ylabel("[-]")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(fontsize=9)

    for idx, label in enumerate([r"$e_{q1}$", r"$e_{q2}$", r"$e_{q3}$"]):
        axes[1, 0].plot(t[tail_mask], e_eps[tail_mask, idx], linewidth=1.2, label=label)
    axes[1, 0].axhline(5.0e-5, color="k", linestyle="--", linewidth=0.9)
    axes[1, 0].axhline(-5.0e-5, color="k", linestyle="--", linewidth=0.9)
    axes[1, 0].set_title("Tracking error tail window")
    axes[1, 0].set_xlabel("Time [s]")
    axes[1, 0].set_ylabel("[-]")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(fontsize=9)

    for idx, label in enumerate([r"$\sigma_1$", r"$\sigma_2$", r"$\sigma_3$"]):
        axes[1, 1].plot(t[zoom_mask], history.sigma[zoom_mask, idx], linewidth=1.2, label=label)
    s_bound = arg.controller.sigma_bar / np.sqrt(3.0)
    axes[1, 1].axhline(s_bound, color="k", linestyle="--", linewidth=0.9)
    axes[1, 1].axhline(-s_bound, color="k", linestyle="--", linewidth=0.9)
    axes[1, 1].set_title("Sliding variable zoom-in (0-100 s)")
    axes[1, 1].set_xlabel("Time [s]")
    axes[1, 1].set_ylabel("[-]")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend(fontsize=9)

    fig.suptitle("Fig. 11-like zoom and tracking-accuracy plots", y=1.02)
    fig.tight_layout()
    fig.savefig(result_path("fig11_like_zoom_and_tracking.png"), dpi=180)


def plot_apf_diagnostics(history) -> None:
    t = history.time
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), sharex=True)

    axes[0, 0].plot(t, history.q_error_guidance[:, 0], linewidth=1.2, label=r"$\eta_e$")
    for idx, label in enumerate([r"$\epsilon_{e1}$", r"$\epsilon_{e2}$", r"$\epsilon_{e3}$"]):
        axes[0, 0].plot(t, history.q_error_guidance[:, idx + 1], linewidth=1.2, label=label)
    axes[0, 0].set_title("Guidance quaternion error")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(ncol=2, fontsize=9)

    for idx, label in enumerate([r"$\omega_{a1}$", r"$\omega_{a2}$", r"$\omega_{a3}$"]):
        axes[0, 1].plot(t, history.omega_attractive_inertial[:, idx], linewidth=1.2, label=label)
    axes[0, 1].set_title("Attractive APF angular rate")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(fontsize=9)

    for idx, label in enumerate([r"$\omega_{r1}$", r"$\omega_{r2}$", r"$\omega_{r3}$"]):
        axes[1, 0].plot(t, history.omega_repulsive_inertial[:, idx], linewidth=1.2, label=label)
    axes[1, 0].set_title("Repulsive APF angular rate")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(fontsize=9)

    for idx, label in enumerate([r"$\omega^*_{I1}$", r"$\omega^*_{I2}$", r"$\omega^*_{I3}$"]):
        axes[1, 1].plot(t, history.omega_field_inertial[:, idx], linewidth=1.2, label=label)
    axes[1, 1].set_title("Total APF field in inertial frame")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend(fontsize=9)

    for idx in range(history.obstacle_angles_deg.shape[1]):
        axes[2, 0].plot(t, history.obstacle_angles_deg[:, idx], linewidth=1.2, label=fr"$\theta_{idx+1}$")
    axes[2, 0].axhline(arg.theta_min_deg, color="k", linestyle="--", linewidth=0.9, label=r"$\theta_{\min}$")
    axes[2, 0].set_title("Boresight-to-obstacle angles")
    axes[2, 0].set_xlabel("Time [s]")
    axes[2, 0].set_ylabel("[deg]")
    axes[2, 0].grid(True, alpha=0.3)
    axes[2, 0].legend(fontsize=9)

    for idx in range(history.obstacle_tilde_eps_norm.shape[1]):
        axes[2, 1].plot(t, history.obstacle_tilde_eps_norm[:, idx], linewidth=1.2, label=fr"$||\tilde{{\epsilon}}_{idx+1}||$")
        axes[2, 1].plot(t, history.obstacle_tilde_eta[:, idx], "--", linewidth=1.0, alpha=0.8, label=fr"$\tilde{{\eta}}_{idx+1}$")
    axes[2, 1].axhline(arg.apf.eps_tilde_min, color="k", linestyle="--", linewidth=0.9)
    axes[2, 1].set_title("Shortest-rotation quaternion measures")
    axes[2, 1].set_xlabel("Time [s]")
    axes[2, 1].grid(True, alpha=0.3)
    axes[2, 1].legend(ncol=2, fontsize=8)

    fig.suptitle("APF intermediate quantities", y=1.02)
    fig.tight_layout()
    fig.savefig(result_path("apf_diagnostics.png"), dpi=180)


def plot_smc_diagnostics(history) -> None:
    t = history.time
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), sharex=True)

    axes[0, 0].plot(t, history.q_error_smc[:, 0], linewidth=1.2, label=r"$\eta_q$")
    for idx, label in enumerate([r"$e_{q1}$", r"$e_{q2}$", r"$e_{q3}$"]):
        axes[0, 0].plot(t, history.q_error_smc[:, idx + 1], linewidth=1.2, label=label)
    axes[0, 0].set_title("SMC quaternion tracking error")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(ncol=2, fontsize=9)

    for idx, label in enumerate([r"$e_{\omega1}$", r"$e_{\omega2}$", r"$e_{\omega3}$"]):
        axes[0, 1].plot(t, history.omega_error[:, idx], linewidth=1.2, label=label)
    axes[0, 1].set_title("Angular-rate tracking error")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(fontsize=9)

    for idx, label in enumerate([r"$\sigma_1$", r"$\sigma_2$", r"$\sigma_3$"]):
        axes[1, 0].plot(t, history.sigma[:, idx], linewidth=1.2, label=label)
    s_bound = arg.controller.sigma_bar / np.sqrt(3.0)
    axes[1, 0].axhline(s_bound, color="k", linestyle="--", linewidth=0.9)
    axes[1, 0].axhline(-s_bound, color="k", linestyle="--", linewidth=0.9)
    axes[1, 0].set_title("Sliding variable and boundary layer")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(fontsize=9)

    for idx, label in enumerate([r"$\mathrm{sat}_1$", r"$\mathrm{sat}_2$", r"$\mathrm{sat}_3$"]):
        axes[1, 1].plot(t, history.sat_sigma[:, idx], linewidth=1.2, label=label)
    axes[1, 1].set_title("Boundary-layer saturation output")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend(fontsize=9)

    for idx, label in enumerate([r"$u_1$", r"$u_2$", r"$u_3$"]):
        axes[2, 0].plot(t, history.u_normalized[:, idx], linewidth=1.2, label=label)
    axes[2, 0].set_title("Normalized SMC command")
    axes[2, 0].set_xlabel("Time [s]")
    axes[2, 0].grid(True, alpha=0.3)
    axes[2, 0].legend(fontsize=9)

    for idx, label in enumerate([r"$\tau_{c1}$", r"$\tau_{c2}$", r"$\tau_{c3}$"]):
        axes[2, 1].plot(t, history.tau_cmd_body[:, idx], linewidth=1.2, label=label)
        axes[2, 1].plot(t, history.tau_body_actual[:, idx], "--", linewidth=1.0, alpha=0.85)
    axes[2, 1].set_title("Commanded vs actual body torque")
    axes[2, 1].set_xlabel("Time [s]")
    axes[2, 1].set_ylabel("[Nm]")
    axes[2, 1].grid(True, alpha=0.3)
    axes[2, 1].legend(fontsize=9)

    fig.suptitle("SMC and actuator intermediate quantities", y=1.02)
    fig.tight_layout()
    fig.savefig(result_path("smc_diagnostics.png"), dpi=180)


def print_summary(
    history_full,
    history_no_fz,
    fig9_full_info: dict[str, float | bool],
    fig9_no_fz_info: dict[str, float | bool],
    runtime_s: float,
) -> None:
    tail_mask = history_full.time >= max(history_full.time[-1] - 100.0, 0.0)
    steady_error = np.max(np.abs(history_full.q_error_smc[tail_mask, 1:4]))
    initial_min_angle = np.min(history_full.obstacle_angles_deg[0])

    print(f"Diagnostics runtime: {runtime_s:.2f} s")
    print(f"Initial minimum obstacle angle [deg]: {initial_min_angle:.3f}")
    print(
        "Eq. (21) sufficient minimum angle for multiple FZs [deg]: "
        f"{arg.theta_min_sufficient_deg:.3f}"
    )
    print(f"Minimum pointing margin with forbidden zones [deg]: {np.min(history_full.constraint_margin_deg):.3f}")
    print(f"Minimum pointing margin without forbidden zones [deg]: {np.min(history_no_fz.constraint_margin_deg):.3f}")
    print(f"Maximum |tau_w| [Nm]: {np.max(np.abs(history_full.tau_w_actual)):.6f}")
    print(f"Maximum |h_w| [Nms]: {np.max(np.abs(history_full.h_w)):.6f}")
    print(f"Maximum |sigma| [-]: {np.max(np.abs(history_full.sigma)):.6e}")
    print(f"Steady-state max |e_q,vec| over last 100 s [-]: {steady_error:.6e}")
    print(
        "Fig. 9 stop with forbidden zones: "
        f"{fig9_full_info['stop_time_s']:.1f} s "
        f"({'converged' if fig9_full_info['converged'] else 'max time'}), "
        f"final boresight error {fig9_full_info['final_angle_deg']:.3f} deg"
    )
    print(
        "Fig. 9 stop without forbidden zones: "
        f"{fig9_no_fz_info['stop_time_s']:.1f} s "
        f"({'converged' if fig9_no_fz_info['converged'] else 'max time'}), "
        f"final boresight error {fig9_no_fz_info['final_angle_deg']:.3f} deg"
    )
    print("Saved figures:")
    print(f"  {result_path('fig9_like_boresight_paths.png')}")
    print(f"  {result_path('fig9_like_boresight_paths_rotating.gif')}")
    print(f"  {result_path('fig10_like_closed_loop_histories.png')}")
    print(f"  {result_path('fig11_like_zoom_and_tracking.png')}")
    print(f"  {result_path('apf_diagnostics.png')}")
    print(f"  {result_path('smc_diagnostics.png')}")


def main() -> None:
    t0 = perf_counter()
    full_sim, no_fz_sim = build_simulators()
    long_run_time_s = max(FIG9_MAX_TIME_S, FIG_DIAGNOSTIC_TIME_S)
    history_full_long = full_sim.run(
        t_final=long_run_time_s,
        x_sc0=arg.x0,
        max_internal_step=FIG9_MAX_INTERNAL_STEP_S,
        integrator="rk4",
    )
    history_no_fz_long = no_fz_sim.run(
        t_final=long_run_time_s,
        x_sc0=arg.x0,
        max_internal_step=FIG9_MAX_INTERNAL_STEP_S,
        integrator="rk4",
    )

    history_full_fig9, fig9_full_info = prepare_fig9_history(history_full_long)
    history_no_fz_fig9, fig9_no_fz_info = prepare_fig9_history(history_no_fz_long)

    history_full = slice_history_to_time(history_full_long, FIG_DIAGNOSTIC_TIME_S)
    history_no_fz = slice_history_to_time(history_no_fz_long, FIG_DIAGNOSTIC_TIME_S)

    plot_fig9_like(history_full_fig9, history_no_fz_fig9)
    save_fig9_rotation(history_full_fig9, history_no_fz_fig9)
    plot_fig10_like(history_full)
    plot_fig11_like(history_full)
    plot_apf_diagnostics(history_full)
    plot_smc_diagnostics(history_full)

    t1 = perf_counter()
    print_summary(
        history_full,
        history_no_fz,
        fig9_full_info,
        fig9_no_fz_info,
        t1 - t0,
    )


if __name__ == "__main__":
    main()
