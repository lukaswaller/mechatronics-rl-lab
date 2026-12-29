"""Portfolio-grade learning curve & hardware telemetry dashboard plotter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _extract_series(
    snapshots: list[dict[str, Any]], key: str, per_step: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    steps: list[float] = []
    vals: list[float] = []
    for s in snapshots:
        if key in s:
            val = float(s[key])
            steps.append(float(s["timestep"]) / 1e6)
            vals.append(val)
        elif "metrics" in s and key in s["metrics"]:
            val = float(s["metrics"][key])
            if per_step:
                ep_len = float(s["metrics"].get("eval/avg_episode_length", 1.0))
                if ep_len > 1.0:
                    val /= ep_len
            steps.append(float(s["timestep"]) / 1e6)
            vals.append(val)
    return np.asarray(steps, dtype=np.float64), np.asarray(vals, dtype=np.float64)


def plot_learning_curves(
    benchmarks_json_path: str | Path,
    output_path: str | Path,
) -> Path:
    """Generate a 2x2 dark-themed learning & compute telemetry dashboard PNG.

    Panels:
      1. Eval Episode Reward vs. Simulation Steps (M)
      2. Stability & Standing Progress (Tilt Error deg & Upright Reward)
      3. Hardware Realism (Max Flywheel Saturation % vs. 6,000 RPM limit)
      4. GPU Compute Throughput (Instantaneous & Mean Steps/Sec)
    """
    with Path(benchmarks_json_path).open("r", encoding="utf-8") as f:
        data = json.load(f)

    snapshots = data.get("snapshots", [])
    exp_name = data.get("experiment_name", "Experiment")
    accel = data.get("accelerator", "GPU")
    num_envs = int(data.get("num_envs", 0))
    mean_sps = float(data.get("mean_sps", 0.0))

    plt.rcParams.update(
        {
            "figure.facecolor": "#0b1120",
            "axes.facecolor": "#111827",
            "axes.edgecolor": "#334155",
            "axes.labelcolor": "#e2e8f0",
            "xtick.color": "#94a3b8",
            "ytick.color": "#94a3b8",
            "text.color": "#f8fafc",
            "grid.color": "#1e293b",
            "grid.linestyle": "--",
            "grid.alpha": 0.8,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=160)
    fig.suptitle(
        f"{exp_name} — Learning Progression & GPU Telemetry\n"
        f"{accel}  |  {num_envs:,} Parallel Envs  |  Mean {mean_sps:,.0f} SPS",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: Eval Episode Reward
    ax = axes[0, 0]
    x, y = _extract_series(snapshots, "eval_reward")
    if len(x) > 0:
        ax.plot(x, y, color="#38bdf8", linewidth=2.4, marker="o", markersize=4, label="Eval Reward")
        ax.fill_between(x, y, np.min(y), color="#38bdf8", alpha=0.14)
    ax.set_title("1. Policy Return (Episode Reward)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Simulation Steps (Millions)")
    ax.set_ylabel("Mean Episode Reward")
    ax.grid(True)

    # Panel 2: Tilt Error (deg) or Upright Reward
    ax = axes[0, 1]
    xt, yt = _extract_series(snapshots, "eval/episode_hw/tilt_deg", per_step=True)
    if len(xt) == 0:
        xt, yt = _extract_series(snapshots, "hw/tilt_deg")
    if len(xt) > 0:
        ax.plot(xt, yt, color="#22c55e", linewidth=2.2, marker="o", markersize=4, label="Tilt Error (deg)")
        ax.axhline(8.0, color="#f59e0b", linestyle=":", linewidth=1.4, label="Balance Threshold (8 deg)")
        ax.set_ylabel("Mean Tilt Error (deg)")
        ax.legend(facecolor="#0f172a", edgecolor="#334155", fontsize=9)
    else:
        xu, yu = _extract_series(snapshots, "eval/episode_reward/upright")
        if len(xu) > 0:
            ax.plot(xu, yu, color="#22c55e", linewidth=2.2, marker="o", markersize=4)
        ax.set_ylabel("Upright Alignment Score")
    ax.set_title("2. Standing & Corner Stability", fontsize=11, fontweight="bold")
    ax.set_xlabel("Simulation Steps (Millions)")
    ax.grid(True)

    # Panel 3: Flywheel Saturation
    ax = axes[1, 0]
    xs, ys = _extract_series(snapshots, "eval/episode_hw/wheel_saturation_max", per_step=True)
    if len(xs) == 0:
        xs, ys = _extract_series(snapshots, "hw/wheel_saturation_max")
    if len(xs) > 0:
        ax.plot(xs, ys * 100.0, color="#f59e0b", linewidth=2.2, marker="o", markersize=4, label="Peak Wheel RPM %")
        ax.axhline(85.0, color="#ef4444", linestyle=":", linewidth=1.4, label="Saturation Warning (85%)")
        ax.set_ylim(0, max(105.0, float(np.max(ys * 100.0)) * 1.1))
        ax.legend(facecolor="#0f172a", edgecolor="#334155", fontsize=9)
    ax.set_title("3. Actuator Realism (Flywheel Saturation)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Simulation Steps (Millions)")
    ax.set_ylabel("Max Wheel Speed (% of 6,000 RPM)")
    ax.grid(True)

    # Panel 4: GPU Throughput (SPS)
    ax = axes[1, 1]
    xi, yi = _extract_series(snapshots, "instant_sps")
    xa, ya = _extract_series(snapshots, "avg_sps")
    if len(xi) > 0:
        ax.plot(xi, yi / 1e3, color="#a855f7", linewidth=2.0, marker="s", markersize=3.5, label="Instant SPS")
        ax.plot(xa, ya / 1e3, color="#e2e8f0", linewidth=1.8, linestyle="--", label="Running Mean SPS")
        ax.legend(facecolor="#0f172a", edgecolor="#334155", fontsize=9)
    ax.set_title("4. GPU Acceleration Throughput", fontsize=11, fontweight="bold")
    ax.set_xlabel("Simulation Steps (Millions)")
    ax.set_ylabel("Throughput (k steps / sec)")
    ax.grid(True)

    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out
