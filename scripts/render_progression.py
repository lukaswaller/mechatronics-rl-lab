"""Standalone CLI to render progression & disturbance-rejection MP4s from checkpoints."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from mechatronics_rl_lab.experiments.exp01_reaction_wheel_cube.config import load_exp01_config
from mechatronics_rl_lab.experiments.exp01_reaction_wheel_cube.train import (
    render_experiment_progression,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render progression MP4s with telemetry HUD")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/exp01_reaction_wheel_cube.yaml",
        help="Path to experiment YAML config.",
    )
    parser.add_argument(
        "--run-dir",
        type=str,
        default="runs/exp01_reaction_wheel_cube",
        help="Directory containing checkpoints/.",
    )
    parser.add_argument("--phase", type=int, default=None, help="Override evaluation phase (0, 1, 2).")
    parser.add_argument("--steps", type=int, default=400, help="Control steps per rendered clip.")
    args = parser.parse_args()

    env_cfg, _, render_cfg, _ = load_exp01_config(args.config)
    if args.phase is not None:
        env_cfg = replace(env_cfg, phase=args.phase)

    run_dir = Path(args.run_dir)
    side_mp4, seq_mp4 = render_experiment_progression(
        env_cfg=env_cfg,
        render_cfg=render_cfg,
        checkpoint_dir=run_dir / "checkpoints",
        output_dir=run_dir / "renders",
        rollout_steps=args.steps,
    )
    print(f"Rendered side-by-side comparison: {side_mp4}")
    print(f"Rendered sequential story       : {seq_mp4}")


if __name__ == "__main__":
    main()
