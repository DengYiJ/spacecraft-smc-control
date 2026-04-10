from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import argparse

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from plot_fig13_campaign import (
    FIG13_CAMPAIGN_CONTROL_DT_S,
    FIG13_DEFAULT_SEED,
    build_campaign_simulator,
    make_sample_scenario,
)

FIG14_TIME_S = 6000.0
FIG14_OUTPUT_DT_S = 1.0
FIG14_DEFAULT_RUNS = 500


@dataclass(frozen=True)
class EnvelopeStats:
    lower: np.ndarray
    upper: np.ndarray
    mean: np.ndarray


@dataclass(frozen=True)
class Fig14CampaignResult:
    time: np.ndarray
    quaternion: EnvelopeStats
    wheel_momentum: EnvelopeStats
    wheel_torque: EnvelopeStats


def _envelope(data: np.ndarray) -> EnvelopeStats:
    return EnvelopeStats(
        lower=np.min(data, axis=0),
        upper=np.max(data, axis=0),
        mean=np.mean(data, axis=0),
    )


def _stack_stats_from_runs(data: np.ndarray) -> EnvelopeStats:
    return _envelope(np.asarray(data, dtype=float))


def run_single_history(relative_bound: float, seed: int, t_final: float):
    rng = np.random.default_rng(seed)
    scenario = make_sample_scenario(relative_bound, rng)
    simulator = build_campaign_simulator(scenario)
    history = simulator.run(
        t_final=t_final,
        x_sc0=scenario.x0,
        x_rw0=None,
        max_internal_step=FIG13_CAMPAIGN_CONTROL_DT_S,
        integrator="rk4",
    )
    return history


def interpolate_history_to_grid(history, time_grid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q_hist = np.empty((time_grid.size, 4), dtype=float)
    h_hist = np.empty((time_grid.size, history.h_w.shape[1]), dtype=float)
    tau_hist = np.empty((time_grid.size, history.tau_w_actual.shape[1]), dtype=float)

    for idx in range(4):
        q_hist[:, idx] = np.interp(time_grid, history.time, history.spacecraft_state[:, idx])
    for idx in range(history.h_w.shape[1]):
        h_hist[:, idx] = np.interp(time_grid, history.time, history.h_w[:, idx])
        tau_hist[:, idx] = np.interp(time_grid, history.time, history.tau_w_actual[:, idx])
    return q_hist, h_hist, tau_hist


def run_fig14_campaign(
    relative_bound: float = 0.20,
    num_runs: int = FIG14_DEFAULT_RUNS,
    base_seed: int = FIG13_DEFAULT_SEED,
    t_final: float = FIG14_TIME_S,
    output_dt_s: float = FIG14_OUTPUT_DT_S,
) -> Fig14CampaignResult:
    time_grid = np.arange(0.0, t_final + 0.5 * output_dt_s, output_dt_s)
    q_runs = []
    h_runs = []
    tau_runs = []

    for run_idx in range(num_runs):
        seed = base_seed + 20000 + run_idx
        history = run_single_history(relative_bound=relative_bound, seed=seed, t_final=t_final)
        q_i, h_i, tau_i = interpolate_history_to_grid(history, time_grid)
        q_runs.append(q_i)
        h_runs.append(h_i)
        tau_runs.append(tau_i)

    q_runs_arr = np.asarray(q_runs, dtype=float)
    h_runs_arr = np.asarray(h_runs, dtype=float)
    tau_runs_arr = np.asarray(tau_runs, dtype=float)

    return Fig14CampaignResult(
        time=time_grid,
        quaternion=_stack_stats_from_runs(q_runs_arr),
        wheel_momentum=_stack_stats_from_runs(h_runs_arr),
        wheel_torque=_stack_stats_from_runs(tau_runs_arr),
    )


def save_partial_batch(
    output_path: Path,
    relative_bound: float,
    start_index: int,
    num_runs: int,
    base_seed: int,
    t_final: float,
    output_dt_s: float,
) -> Path:
    time_grid = np.arange(0.0, t_final + 0.5 * output_dt_s, output_dt_s)
    q_runs = []
    h_runs = []
    tau_runs = []

    for offset in range(num_runs):
        run_idx = start_index + offset
        seed = base_seed + 20000 + run_idx
        history = run_single_history(relative_bound=relative_bound, seed=seed, t_final=t_final)
        q_i, h_i, tau_i = interpolate_history_to_grid(history, time_grid)
        q_runs.append(q_i)
        h_runs.append(h_i)
        tau_runs.append(tau_i)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        time=time_grid,
        quaternion=np.asarray(q_runs, dtype=float),
        wheel_momentum=np.asarray(h_runs, dtype=float),
        wheel_torque=np.asarray(tau_runs, dtype=float),
    )
    return output_path


def load_partial_batch(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    data = np.load(path)
    return data["time"], data["quaternion"], data["wheel_momentum"], data["wheel_torque"]


def merge_partial_batches(paths: list[Path]) -> Fig14CampaignResult:
    time = None
    q_runs = []
    h_runs = []
    tau_runs = []
    for path in paths:
        time_i, q_i, h_i, tau_i = load_partial_batch(path)
        if time is None:
            time = time_i
        q_runs.append(q_i)
        h_runs.append(h_i)
        tau_runs.append(tau_i)

    q_all = np.concatenate(q_runs, axis=0)
    h_all = np.concatenate(h_runs, axis=0)
    tau_all = np.concatenate(tau_runs, axis=0)

    return Fig14CampaignResult(
        time=time,
        quaternion=_stack_stats_from_runs(q_all),
        wheel_momentum=_stack_stats_from_runs(h_all),
        wheel_torque=_stack_stats_from_runs(tau_all),
    )


def plot_fig14(result: Fig14CampaignResult) -> Path:
    fig, axes = plt.subplots(3, 1, figsize=(9.2, 8.2), sharex=True, constrained_layout=True)

    q_colors = ["#1f5aa6", "#2c7a5c", "#b03a2e", "#7d5ba6"]
    q_labels = [r"$q_0$", r"$q_1$", r"$q_2$", r"$q_3$"]
    for idx, (color, label) in enumerate(zip(q_colors, q_labels, strict=True)):
        axes[0].fill_between(
            result.time,
            result.quaternion.lower[:, idx],
            result.quaternion.upper[:, idx],
            color=color,
            alpha=0.18,
            linewidth=0.0,
        )
        axes[0].plot(
            result.time,
            result.quaternion.mean[:, idx],
            color=color,
            linewidth=1.6,
            label=label,
        )
    axes[0].set_ylabel("Quaternion")
    axes[0].set_title("Quaternion Time Variation (0-6000 s, 500 runs)")
    axes[0].set_ylim(-1.05, 1.05)
    axes[0].grid(True, linestyle="--", linewidth=0.5, alpha=0.4)
    axes[0].legend(loc="upper right", ncol=4, frameon=True)

    hw_colors = ["#1f5aa6", "#2c7a5c", "#b03a2e", "#7d5ba6"]
    hw_labels = [r"$h_{w,1}$", r"$h_{w,2}$", r"$h_{w,3}$", r"$h_{w,4}$"]
    for idx, (color, label) in enumerate(zip(hw_colors, hw_labels, strict=True)):
        axes[1].fill_between(
            result.time,
            result.wheel_momentum.lower[:, idx],
            result.wheel_momentum.upper[:, idx],
            color=color,
            alpha=0.18,
            linewidth=0.0,
        )
        axes[1].plot(
            result.time,
            result.wheel_momentum.mean[:, idx],
            color=color,
            linewidth=1.5,
            label=label,
        )
    axes[1].axhline(0.12, color="black", linestyle=":", linewidth=0.9, alpha=0.7)
    axes[1].axhline(-0.12, color="black", linestyle=":", linewidth=0.9, alpha=0.7)
    axes[1].set_ylabel(r"$h_w$ (Nms)")
    axes[1].set_title("Wheel Angular Momentum")
    axes[1].grid(True, linestyle="--", linewidth=0.5, alpha=0.4)
    axes[1].legend(loc="upper right", ncol=4, frameon=True)

    tw_colors = ["#1f5aa6", "#2c7a5c", "#b03a2e", "#7d5ba6"]
    tw_labels = [r"$\tau_{w,1}$", r"$\tau_{w,2}$", r"$\tau_{w,3}$", r"$\tau_{w,4}$"]
    for idx, (color, label) in enumerate(zip(tw_colors, tw_labels, strict=True)):
        axes[2].fill_between(
            result.time,
            result.wheel_torque.lower[:, idx],
            result.wheel_torque.upper[:, idx],
            color=color,
            alpha=0.18,
            linewidth=0.0,
        )
        axes[2].plot(
            result.time,
            result.wheel_torque.mean[:, idx],
            color=color,
            linewidth=1.5,
            label=label,
        )
    axes[2].axhline(5.0e-3, color="black", linestyle=":", linewidth=0.9, alpha=0.7)
    axes[2].axhline(-5.0e-3, color="black", linestyle=":", linewidth=0.9, alpha=0.7)
    axes[2].set_ylabel(r"$\tau_w$ (Nm)")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_title("Wheel Torque")
    axes[2].grid(True, linestyle="--", linewidth=0.5, alpha=0.4)
    axes[2].legend(loc="upper right", ncol=4, frameon=True)

    for ax in axes:
        ax.set_xlim(0.0, FIG14_TIME_S)

    fig.suptitle("Fig. 14-like Simulation Campaign Envelope (500 simulations)", fontsize=13)

    output = Path("result") / "fig14_like_campaign_envelopes.png"
    fig.savefig(output, dpi=220)
    plt.close(fig)
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-runs", type=int, default=FIG14_DEFAULT_RUNS)
    parser.add_argument("--t-final", type=float, default=FIG14_TIME_S)
    parser.add_argument("--output-dt", type=float, default=FIG14_OUTPUT_DT_S)
    parser.add_argument("--relative-bound", type=float, default=0.20)
    parser.add_argument("--base-seed", type=int, default=FIG13_DEFAULT_SEED)
    parser.add_argument("--partial-output", type=str, default="")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--merge", nargs="*", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.merge:
        paths = [Path(path) for path in args.merge]
        result = merge_partial_batches(paths)
        output = plot_fig14(result)
        print(f"Saved {output}")
        return

    if args.partial_output:
        output = save_partial_batch(
            output_path=Path(args.partial_output),
            relative_bound=args.relative_bound,
            start_index=args.start_index,
            num_runs=args.num_runs,
            base_seed=args.base_seed,
            t_final=args.t_final,
            output_dt_s=args.output_dt,
        )
        print(f"Saved partial batch {output}")
        return

    result = run_fig14_campaign(
        relative_bound=args.relative_bound,
        num_runs=args.num_runs,
        base_seed=args.base_seed,
        t_final=args.t_final,
        output_dt_s=args.output_dt,
    )
    output = plot_fig14(result)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
