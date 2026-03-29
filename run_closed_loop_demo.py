from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from closed_loop_sim import ClosedLoopSimulator
from paper_args import arg
from result_utils import result_path


def main() -> None:
    sim = ClosedLoopSimulator.from_arg(arg)
    history = sim.run(t_final=300.0, x_sc0=arg.x0)

    t = history.time
    q = history.spacecraft_state[:, 0:4]
    q_ref = history.q_ref
    sigma = history.sigma
    tau = history.tau_body_actual

    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)

    for idx, label in enumerate([r"$q_0$", r"$q_1$", r"$q_2$", r"$q_3$"]):
        axes[0].plot(t, q[:, idx], linewidth=1.2, label=label)
        axes[0].plot(t, q_ref[:, idx], "--", linewidth=1.0, alpha=0.7)
    axes[0].set_ylabel("Quaternion")
    axes[0].set_title("Closed-loop attitude response")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(ncol=4, fontsize=9)

    for idx, label in enumerate([r"$\sigma_1$", r"$\sigma_2$", r"$\sigma_3$"]):
        axes[1].plot(t, sigma[:, idx], linewidth=1.3, label=label)
    axes[1].set_ylabel("Sliding variable")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    for idx, label in enumerate([r"$\tau_x$", r"$\tau_y$", r"$\tau_z$"]):
        axes[2].plot(t, tau[:, idx], linewidth=1.3, label=label)
    axes[2].axhline(arg.rw.tau_bar_nm, color="k", linestyle="--", linewidth=0.9)
    axes[2].axhline(-arg.rw.tau_bar_nm, color="k", linestyle="--", linewidth=0.9)
    axes[2].set_xlabel("Time [s]")
    axes[2].set_ylabel("Body torque [Nm]")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()

    fig.tight_layout()
    output_path = result_path("closed_loop_response.png")
    fig.savefig(output_path, dpi=180)

    print(f"Final quaternion: {q[-1]}")
    print(f"Final reference quaternion: {q_ref[-1]}")
    print(
        "Minimum pointing margin [deg]: "
        f"{np.min(history.constraint_margin_deg):.3f}"
    )
    print(f"Saved figure to: {output_path}")


if __name__ == "__main__":
    main()
