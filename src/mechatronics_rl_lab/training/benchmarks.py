"""Automated compute benchmarking: wall-clock time, parallel env count, and SPS."""

from __future__ import annotations

import json
import math
import platform
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


def detect_accelerator() -> str:
    """Detect active JAX accelerator (GPU/TPU/CPU) with graceful fallback."""
    try:
        import jax

        devices = jax.devices()
        if devices:
            dev = devices[0]
            kind = getattr(dev, "device_kind", dev.platform)
            return f"{len(devices)}x {kind} ({dev.platform.upper()})"
    except (ImportError, RuntimeError):
        return f"CPU ({platform.processor() or platform.machine()})"
    return f"CPU ({platform.processor() or platform.machine()})"


@dataclass
class EvalSnapshot:
    """Single periodic evaluation and throughput measurement."""

    timestep: int
    wall_time_s: float
    instant_sps: float
    avg_sps: float
    eval_reward: float
    metrics: dict[str, float] = field(default_factory=dict)


@dataclass
class BenchmarkReport:
    """Complete training compute summary for portfolio reporting."""

    experiment_name: str
    accelerator: str
    num_envs: int
    total_timesteps: int
    total_wall_time_s: float
    mean_sps: float
    peak_sps: float
    final_eval_reward: float
    best_eval_reward: float
    snapshots: list[EvalSnapshot] = field(default_factory=list)

    def to_markdown(self) -> str:
        """Render a clean Markdown benchmark table suitable for READMEs."""
        mins = self.total_wall_time_s / 60.0
        lines = [
            f"### Compute Benchmark — `{self.experiment_name}`",
            "",
            "| Metric | Value |",
            "| :--- | :--- |",
            f"| Accelerator | {self.accelerator} |",
            f"| Parallel Environments | {self.num_envs:,} |",
            f"| Total Simulation Steps | {self.total_timesteps:,} |",
            f"| Wall-Clock Time | {self.total_wall_time_s:.1f} s ({mins:.2f} min) |",
            f"| Mean Throughput | {self.mean_sps:,.0f} steps/sec (SPS) |",
            f"| Peak Throughput | {self.peak_sps:,.0f} steps/sec (SPS) |",
            f"| Best Eval Reward | {self.best_eval_reward:.2f} |",
            f"| Final Eval Reward | {self.final_eval_reward:.2f} |",
        ]
        return "\n".join(lines) + "\n"

    def save(self, output_dir: str | Path) -> tuple[Path, Path]:
        """Write `benchmarks.json` and `benchmark_summary.md` to `output_dir`."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        json_path = out / "benchmarks.json"
        md_path = out / "benchmark_summary.md"

        with json_path.open("w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)
        md_path.write_text(self.to_markdown(), encoding="utf-8")
        return json_path, md_path


class BenchmarkTracker:
    """Tracks wall-clock duration, steps-per-second (SPS), and eval progression."""

    def __init__(self, experiment_name: str, num_envs: int) -> None:
        self.experiment_name = experiment_name
        self.num_envs = num_envs
        self.accelerator = detect_accelerator()
        self._start_time: float | None = None
        self._last_time: float | None = None
        self._last_steps: int = 0
        self._snapshots: list[EvalSnapshot] = []

    def start(self) -> None:
        now = time.perf_counter()
        self._start_time = now
        self._last_time = now
        self._last_steps = 0

    def record(
        self,
        timestep: int,
        eval_reward: float,
        metrics: dict[str, Any] | None = None,
    ) -> EvalSnapshot:
        if self._start_time is None:
            self.start()
        assert self._start_time is not None and self._last_time is not None

        now = time.perf_counter()
        elapsed = max(now - self._start_time, 1e-6)
        delta_t = max(now - self._last_time, 1e-6)
        delta_steps = max(timestep - self._last_steps, 0)

        instant_sps = delta_steps / delta_t if delta_steps > 0 else 0.0
        avg_sps = timestep / elapsed

        clean_metrics: dict[str, float] = {}
        for k, v in (metrics or {}).items():
            try:
                val = float(v)
                if math.isfinite(val):
                    clean_metrics[str(k)] = val
            except (TypeError, ValueError):
                continue
        snap = EvalSnapshot(
            timestep=int(timestep),
            wall_time_s=elapsed,
            instant_sps=instant_sps,
            avg_sps=avg_sps,
            eval_reward=float(eval_reward),
            metrics=clean_metrics,
        )
        self._snapshots.append(snap)
        self._last_time = now
        self._last_steps = int(timestep)
        return snap

    def finalize(self) -> BenchmarkReport:
        if not self._snapshots:
            return BenchmarkReport(
                experiment_name=self.experiment_name,
                accelerator=self.accelerator,
                num_envs=self.num_envs,
                total_timesteps=0,
                total_wall_time_s=0.0,
                mean_sps=0.0,
                peak_sps=0.0,
                final_eval_reward=0.0,
                best_eval_reward=0.0,
                snapshots=[],
            )

        last = self._snapshots[-1]
        peak_sps = max(s.instant_sps for s in self._snapshots)
        best_reward = max(s.eval_reward for s in self._snapshots)
        return BenchmarkReport(
            experiment_name=self.experiment_name,
            accelerator=self.accelerator,
            num_envs=self.num_envs,
            total_timesteps=last.timestep,
            total_wall_time_s=last.wall_time_s,
            mean_sps=last.avg_sps,
            peak_sps=peak_sps,
            final_eval_reward=last.eval_reward,
            best_eval_reward=best_reward,
            snapshots=list(self._snapshots),
        )
