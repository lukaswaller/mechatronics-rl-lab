"""Zero-waste Google Colab GPU runner with auto-tuned batch size & mandatory auto-disconnect.

Wraps training, learning-curve plotting, progression MP4 rendering, and artifact bundling
in a `try...finally` block that ALWAYS unassigns the Colab GPU runtime when done or on error.
"""

from __future__ import annotations

import argparse
import os
import shutil
import time
from pathlib import Path


def detect_optimal_num_envs() -> tuple[str, int]:
    """Select the most compute-efficient parallel env count for the active GPU."""
    try:
        import jax

        dev = jax.devices()[0]
        kind = str(getattr(dev, "device_kind", dev.platform)).upper()
        if "A100" in kind or "H100" in kind:
            return kind, 4096
        if "L4" in kind:
            return kind, 4096
        if "T4" in kind:
            return kind, 2048
        return kind, 1024
    except (ImportError, RuntimeError):
        return "CPU", 128


def sync_and_bundle_outputs(output_dir: Path, drive_dest: str | None = None) -> Path | None:
    """Zip all renders, plots, benchmarks, and checkpoints, and optionally copy to Google Drive."""
    if not output_dir.exists():
        return None
    archive_base = output_dir.parent / f"{output_dir.name}_deliverables"
    zip_path = Path(shutil.make_archive(str(archive_base), "zip", root_dir=str(output_dir)))
    print(f"[sync] Bundled deliverables archive: {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB)")

    if drive_dest:
        dest = Path(drive_dest)
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(zip_path, dest / zip_path.name)
        print(f"[sync] Copied archive to Google Drive: {dest / zip_path.name}")
    return zip_path


def disconnect_colab_runtime() -> None:
    """Immediately unassign the Google Colab runtime so zero compute units are wasted."""
    try:
        from google.colab import runtime  # type: ignore[import-not-found]

        print("[auto-disconnect] Unassigning Colab GPU runtime now...")
        runtime.unassign()
    except ImportError:
        print("[auto-disconnect] Not running inside Google Colab; skipping runtime.unassign().")


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-waste Colab GPU runner for Experiment 01")
    parser.add_argument("--phase", type=int, default=1, help="0=corner_balance, 1=jump_up, 2=locomotion")
    parser.add_argument("--timesteps", type=int, default=25_000_000, help="Total simulation steps")
    parser.add_argument("--num-envs", type=int, default=0, help="0 = auto-tune for active GPU")
    parser.add_argument("--output-dir", type=str, default="runs/exp01_colab")
    parser.add_argument("--drive-dest", type=str, default=None, help="Optional Google Drive sync folder")
    parser.add_argument("--no-disconnect", action="store_true", help="Disable runtime.unassign() for debugging")
    args = parser.parse_args()

    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

    out_dir = Path(args.output_dir)
    t0 = time.perf_counter()

    try:
        gpu_name, auto_envs = detect_optimal_num_envs()
        num_envs = args.num_envs if args.num_envs > 0 else auto_envs
        print(f"[colab_run] Accelerator={gpu_name} | num_envs={num_envs:,} | phase={args.phase} | steps={args.timesteps:,}")

        from dataclasses import replace

        from mechatronics_rl_lab.experiments.exp01_reaction_wheel_cube.config import (
            load_exp01_config,
        )
        from mechatronics_rl_lab.experiments.exp01_reaction_wheel_cube.env import (
            ReactionWheelCubeEnv,
        )
        from mechatronics_rl_lab.experiments.exp01_reaction_wheel_cube.train import (
            render_experiment_progression,
        )
        from mechatronics_rl_lab.training.ppo_trainer import train_ppo
        from mechatronics_rl_lab.visualization.plots import plot_learning_curves

        env_cfg, ppo_cfg, render_cfg, exp_meta = load_exp01_config("configs/exp01_reaction_wheel_cube.yaml")
        env_cfg = replace(env_cfg, phase=args.phase)
        milestones = (
            0,
            max(1, args.timesteps // 6),
            max(1, args.timesteps // 2),
            args.timesteps,
        )
        ppo_cfg = replace(
            ppo_cfg,
            num_envs=num_envs,
            total_timesteps=args.timesteps,
            checkpoint_milestones=milestones,
        )

        env = ReactionWheelCubeEnv(env_cfg)
        # Eval always tests 100% pure flat-face spawns (zero corner-init assist!)
        eval_env = ReactionWheelCubeEnv(replace(env_cfg, mixed_corner_init_prob=0.0))
        make_infer_fn, trained_params, report = train_ppo(
            env=env,
            eval_env=eval_env,
            ppo_cfg=ppo_cfg,
            output_dir=out_dir,
            experiment_name=f"{exp_meta.get('name', 'exp01')}_phase{args.phase}",
        )
        print("\n" + report.to_markdown())

        # Deterministic CPU physics rollout check on final trained policy
        import jax
        import jax.numpy as jnp
        import numpy as np
        from mechatronics_rl_lab.experiments.exp01_reaction_wheel_cube.env import rollout_cube_cpu

        jit_policy = jax.jit(make_infer_fn(trained_params, deterministic=True))
        k0 = jax.random.PRNGKey(0)
        _, check_traj = rollout_cube_cpu(
            cfg=env_cfg,
            policy_fn=lambda obs: np.asarray(jit_policy(jnp.asarray(obs), k0)[0], dtype=np.float32),
            stage_label="Final Verification",
            num_steps=500,
            seed=0,
        )
        tilts = [t.tilt_deg for _, _, t, _ in check_traj]
        heights = [t.cube_height_cm for _, _, t, _ in check_traj]
        rpms = [max(abs(r) for r in t.wheel_rpm) for _, _, t, _ in check_traj]
        print(
            f"[physics_verify] peak_rpm={max(rpms):.0f} RPM | "
            f"max_com_height={max(heights):.2f} cm (corner=12.99 cm) | "
            f"min_tilt={min(tilts):.2f} deg | "
            f"settled_tilt_last_2s={float(np.mean(tilts[-100:])):.2f} deg"
        )

        plot_learning_curves(out_dir / "benchmarks.json", out_dir / "learning_curves.png")
        render_experiment_progression(
            env_cfg=env_cfg,
            render_cfg=render_cfg,
            checkpoint_dir=out_dir / "checkpoints",
            output_dir=out_dir / "renders",
        )
    finally:
        elapsed_min = (time.perf_counter() - t0) / 60.0
        print(f"[colab_run] Total elapsed: {elapsed_min:.2f} min")
        sync_and_bundle_outputs(out_dir, drive_dest=args.drive_dest)
        if not args.no_disconnect:
            disconnect_colab_runtime()


if __name__ == "__main__":
    main()
