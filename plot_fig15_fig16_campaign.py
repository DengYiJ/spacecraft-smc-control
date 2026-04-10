from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from plot_fig13_campaign import (
    FIG13_DEFAULT_SEED,
    build_campaign_simulator,
    make_sample_scenario,
)

FIG15_16_TIME_S = 6000.0
FIG15_16_OUTPUT_DT_S = 1.0
FIG15_16_DEFAULT_RUNS = 16
FIG15_16_CONTROL_DT_S = 1.0
FIG16_NONSTATIC_PROBABILITY = 0.20
FIG16_COMMON_FZ_ROTATION = True
FIG16_DISTURBANCE_SCALE = 0.5


@dataclass(frozen=True)
class EnvelopeStats:
    lower: np.ndarray
    upper: np.ndarray
    mean: np.ndarray


def _envelope(data: np.ndarray) -> EnvelopeStats:
    return EnvelopeStats(
        lower=np.min(data, axis=0),
        upper=np.max(data, axis=0),
        mean=np.mean(data, axis=0),
    )


def run_single_history(relative_bound: float, seed: int, t_final: float, nonstatic_initial: bool):
    rng = np.random.default_rng(seed)
    scenario = make_sample_scenario(
        relative_bound=relative_bound,
        rng=rng,
        nonstatic_initial=nonstatic_initial,
        common_fz_rotation=FIG16_COMMON_FZ_ROTATION,
        disturbance_scale=FIG16_DISTURBANCE_SCALE,
    )
    simulator = build_campaign_simulator(scenario)
    simulator.control_period_s = FIG15_16_CONTROL_DT_S
    history = simulator.run(
        t_final=t_final,
        x_sc0=scenario.x0,
        x_rw0=None,
        max_internal_step=FIG15_16_CONTROL_DT_S,
        integrator="rk4",
    )
    return history


def interpolate_fig15_quantities(history, time_grid: np.ndarray) -> np.ndarray:
    h_hist = np.empty((time_grid.size, history.h_w.shape[1]), dtype=float)
    for idx in range(history.h_w.shape[1]):
        h_hist[:, idx] = np.interp(time_grid, history.time, history.h_w[:, idx])
    return h_hist


def interpolate_fig16_quantity(history, time_grid: np.ndarray) -> np.ndarray:
    angle_hist = np.empty((time_grid.size, history.obstacle_angles_deg.shape[1]), dtype=float)
    for idx in range(history.obstacle_angles_deg.shape[1]):
        angle_hist[:, idx] = np.interp(
            time_grid, history.time, history.obstacle_angles_deg[:, idx]
        )
    return angle_hist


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
    hw_runs = []
    obstacle_angle_runs = []

    for offset in range(num_runs):
        run_idx = start_index + offset
        seed = base_seed + 30000 + run_idx

        history_rest = run_single_history(
            relative_bound=relative_bound,
            seed=seed,
            t_final=t_final,
            nonstatic_initial=False,
        )
        hw_runs.append(interpolate_fig15_quantities(history_rest, time_grid))

        history_general = run_single_history(
            relative_bound=relative_bound,
            seed=seed,
            t_final=t_final,
            nonstatic_initial=(np.random.default_rng(seed + 700000).random() < FIG16_NONSTATIC_PROBABILITY),
        )
        obstacle_angle_runs.append(interpolate_fig16_quantity(history_general, time_grid))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        time=time_grid,
        wheel_momentum=np.asarray(hw_runs, dtype=float),
        obstacle_angles_deg=np.asarray(obstacle_angle_runs, dtype=float),
    )
    return output_path


def load_partial_batch(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = np.load(path)
    return data["time"], data["wheel_momentum"], data["obstacle_angles_deg"]


def merge_partial_batches(paths: list[Path]) -> tuple[np.ndarray, EnvelopeStats, EnvelopeStats]:
    time = None
    hw_runs = []
    obstacle_angle_runs = []
    for path in paths:
        time_i, hw_i, obstacle_angle_i = load_partial_batch(path)
        if time is None:
            time = time_i
        hw_runs.append(hw_i)
        obstacle_angle_runs.append(obstacle_angle_i)

    hw_all = np.concatenate(hw_runs, axis=0)
    obstacle_angle_all = np.concatenate(obstacle_angle_runs, axis=0)
    return time, _envelope(hw_all), _envelope(obstacle_angle_all)


def plot_fig15(time: np.ndarray, wheel_momentum: EnvelopeStats) -> Path:
    fig, ax = plt.subplots(figsize=(8.8, 4.8), constrained_layout=True)
    colors = ["#1f5aa6", "#2c7a5c", "#b03a2e", "#7d5ba6"]
    labels = [r"$h_{w,1}$", r"$h_{w,2}$", r"$h_{w,3}$", r"$h_{w,4}$"]
    for idx, (color, label) in enumerate(zip(colors, labels, strict=True)):
        ax.fill_between(
            time,
            wheel_momentum.lower[:, idx],
            wheel_momentum.upper[:, idx],
            color=color,
            alpha=0.18,
            linewidth=0.0,
        )
        ax.plot(time, wheel_momentum.mean[:, idx], color=color, linewidth=1.5, label=label)

    ax.axhline(0.12, color="black", linestyle=":", linewidth=0.9, alpha=0.7)
    ax.axhline(-0.12, color="black", linestyle=":", linewidth=0.9, alpha=0.7)
    ax.set_xlim(0.0, FIG15_16_TIME_S)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(r"$h_w$ (Nms)")
    ax.set_title("Fig. 15-like Reaction Wheel Angular Momentum in Rest-to-Rest Maneuvers")
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.4)
    ax.legend(loc="upper right", ncol=4, frameon=True)

    output = Path("result") / "fig15_like_rest_to_rest_wheel_momentum.png"
    fig.savefig(output, dpi=220)
    plt.close(fig)
    return output


def plot_fig16(time: np.ndarray, obstacle_angle_deg: EnvelopeStats) -> Path:
    fig, ax = plt.subplots(figsize=(8.8, 4.8), constrained_layout=True)
    colors = ["#1f5aa6", "#b03a2e", "#e0b100"]
    labels = ["FZ1", "FZ2", "FZ3"]
    for idx, (color, label) in enumerate(zip(colors, labels, strict=True)):
        ax.fill_between(
            time,
            obstacle_angle_deg.lower[:, idx],
            obstacle_angle_deg.upper[:, idx],
            color=color,
            alpha=0.18,
            linewidth=0.0,
        )
        ax.plot(
            time,
            obstacle_angle_deg.mean[:, idx],
            color=color,
            linewidth=1.6,
            label=label,
        )
    ax.axhline(15.0, color="black", linestyle="--", linewidth=1.2, label="Keep-out angle")

    ax.set_xlim(0.0, FIG15_16_TIME_S)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Angular distance (deg)")
    ax.set_title("Fig. 16-like Angular Distance from Forbidden Zones")
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.4)
    ax.legend(loc="upper right", frameon=True)

    output = Path("result") / "fig16_like_minimum_fz_distance.png"
    fig.savefig(output, dpi=220)
    plt.close(fig)
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-runs", type=int, default=FIG15_16_DEFAULT_RUNS)
    parser.add_argument("--t-final", type=float, default=FIG15_16_TIME_S)
    parser.add_argument("--output-dt", type=float, default=FIG15_16_OUTPUT_DT_S)
    parser.add_argument("--relative-bound", type=float, default=0.20)
    parser.add_argument("--base-seed", type=int, default=FIG13_DEFAULT_SEED)
    parser.add_argument("--partial-output", type=str, default="")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--merge", nargs="*", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.merge:
        time, hw_stats, min_angle_stats = merge_partial_batches([Path(p) for p in args.merge])
        fig15 = plot_fig15(time, hw_stats)
        fig16 = plot_fig16(time, min_angle_stats)
        print(f"Saved {fig15}")
        print(f"Saved {fig16}")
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

    partial = Path("result") / "fig15_16_single_batch.npz"
    save_partial_batch(
        output_path=partial,
        relative_bound=args.relative_bound,
        start_index=0,
        num_runs=args.num_runs,
        base_seed=args.base_seed,
        t_final=args.t_final,
        output_dt_s=args.output_dt,
    )
    time, hw_stats, min_angle_stats = merge_partial_batches([partial])
    fig15 = plot_fig15(time, hw_stats)
    fig16 = plot_fig16(time, min_angle_stats)
    print(f"Saved {fig15}")
    print(f"Saved {fig16}")


if __name__ == "__main__":
    main()
