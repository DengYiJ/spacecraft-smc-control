from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from result_utils import result_path
from spacecraft_env import SpacecraftEnv


def main() -> None:
    env = SpacecraftEnv(
        inertia=np.diag([12.0, 8.0, 5.0]),
        u_max=np.array([0.08, 0.08, 0.08]),
        r_obs=np.array([[1.0, 0.0, 0.0]]),
        b_s=np.array([1.0, 0.0, 0.0]),
        keep_out_angle_rad=np.deg2rad(25.0),
    )

    q0 = np.array([1.0, 0.0, 0.0, 0.0])
    omega0 = np.array([0.18, -0.12, 0.25])
    h0 = np.zeros(3)
    x0 = np.concatenate((q0, omega0, h0))

    t_span = (0.0, 120.0)
    t_eval = np.linspace(t_span[0], t_span[1], 3000)
    zero_torque = np.zeros(3)

    sol = solve_ivp(
        fun=lambda t, x: env.derivatives(t, x, zero_torque),
        t_span=t_span,
        y0=x0,
        t_eval=t_eval,
        rtol=1e-9,
        atol=1e-9,
        max_step=0.05,
    )

    q_hist = sol.y[0:4].T
    q_norm = np.linalg.norm(q_hist, axis=1, keepdims=True)
    q_hist_normalized = q_hist / q_norm

    fig, ax = plt.subplots(figsize=(10, 6))
    labels = [r"$q_0$", r"$q_1$", r"$q_2$", r"$q_3$"]
    for idx, label in enumerate(labels):
        ax.plot(sol.t, q_hist_normalized[:, idx], linewidth=1.5, label=label)

    ax.set_title("Free-Tumble Quaternion History (u = 0)")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Quaternion component")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    output_path = result_path("free_tumble_quaternion.png")
    fig.savefig(output_path, dpi=180)

    norm_error = np.max(np.abs(q_norm.squeeze() - 1.0))
    print(f"Simulation finished with {sol.t.size} samples.")
    print(f"Maximum quaternion norm drift before post-normalization: {norm_error:.3e}")
    print(f"Figure saved to: {output_path}")


if __name__ == "__main__":
    main()
