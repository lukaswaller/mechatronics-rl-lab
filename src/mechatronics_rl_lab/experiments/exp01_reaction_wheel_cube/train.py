"""CLI & Colab entry point for training and rendering Experiment 01."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from mechatronics_rl_lab.experiments.exp01_reaction_wheel_cube.config import (
    CubeEnvConfig,
    load_exp01_config,
)
from mechatronics_rl_lab.experiments.exp01_reaction_wheel_cube.env import (
    ReactionWheelCubeEnv,
    rollout_cube_cpu,
)
from mechatronics_rl_lab.training.ppo_trainer import (
    build_inference_fn,
    load_policy_checkpoint,
    train_ppo,
)
from mechatronics_rl_lab.visualization.plots import plot_learning_curves
from mechatronics_rl_lab.visualization.progression import (
    build_sequential_progression_mp4,
    build_side_by_side_mp4,
)
from mechatronics_rl_lab.visualization.renderer import RenderConfig, render_rollout_mp4


def render_experiment_progression(
    env_cfg: CubeEnvConfig,
    render_cfg: RenderConfig,
    checkpoint_dir: str | Path,
    output_dir: str | Path,
    rollout_steps: int = 500,
) -> tuple[Path, Path]:
    """Render all saved milestone checkpoints into side-by-side & sequential MP4s."""
    import jax
    import jax.numpy as jnp

    ckpt_dir = Path(checkpoint_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpts = sorted(ckpt_dir.glob("step_*.pkl"))
    final_ckpt = ckpt_dir / "final_policy.pkl"
    if final_ckpt.exists():
        if not ckpts:
            ckpts = [final_ckpt]
        else:
            _, last_meta = load_policy_checkpoint(ckpts[-1])
            _, final_meta = load_policy_checkpoint(final_ckpt)
            if int(final_meta.get("timestep", 0)) > int(last_meta.get("timestep", -1)):
                ckpts.append(final_ckpt)

    side_clips: list[tuple[str, list[np.ndarray]]] = []
    seq_clips: list[tuple[str, str, list[np.ndarray]]] = []

    # Always include an untrained Episode-1 baseline if step_0 isn't present
    if not any("step_000000000" in c.name for c in ckpts):
        rng_np = np.random.default_rng(0)
        mj_model, traj = rollout_cube_cpu(
            cfg=env_cfg,
            policy_fn=lambda _obs: rng_np.uniform(-1.0, 1.0, size=ReactionWheelCubeEnv.ACTION_SIZE),
            stage_label="Episode 1: Untrained Chaos",
            num_steps=rollout_steps,
            seed=0,
        )
        _, frames = render_rollout_mp4(
            mj_model, lambda: traj, out_dir / "stage_00_untrained.mp4", cfg=render_cfg
        )
        side_clips.append(("Episode 1 (Untrained)", frames))
        seq_clips.append(("Stage 1: Episode 1", "Random Motor & Brake Commands", frames))

    for idx, ckpt_path in enumerate(ckpts, start=1):
        params, meta = load_policy_checkpoint(ckpt_path)
        step = int(meta.get("timestep", 0))
        label = f"Step {step / 1e6:.1f}M" if step >= 1_000_000 else f"Step {step:,}"
        infer_fn = build_inference_fn(
            obs_size=int(meta.get("obs_size", ReactionWheelCubeEnv.OBS_SIZE)),
            action_size=int(meta.get("action_size", ReactionWheelCubeEnv.ACTION_SIZE)),
            params=params,
            policy_hidden_layers=meta.get("policy_hidden_layers", (256, 256, 128)),
            value_hidden_layers=meta.get("value_hidden_layers", (256, 256, 128)),
            deterministic=True,
        )
        jit_infer = jax.jit(infer_fn)
        dummy_key = jax.random.PRNGKey(0)

        def _policy(obs: np.ndarray, _fn: Any = jit_infer, _k: Any = dummy_key) -> np.ndarray:
            act, _ = _fn(jnp.asarray(obs), _k)
            return np.asarray(act, dtype=np.float32)

        mj_model, traj = rollout_cube_cpu(
            cfg=env_cfg,
            policy_fn=_policy,
            stage_label=f"Policy @ {label}",
            num_steps=rollout_steps,
            seed=0,
        )
        _, frames = render_rollout_mp4(
            mj_model,
            lambda _traj=traj: _traj,
            out_dir / f"stage_{idx:02d}_{step:09d}.mp4",
            cfg=render_cfg,
        )
        side_clips.append((label, frames))
        seq_clips.append((f"Stage {idx + 1}: {label}", "GPU-Trained PPO Policy", frames))

    # Select up to 3 evenly spaced stages for crisp 1x3 side-by-side comparison
    if len(side_clips) > 3:
        indices = [0, len(side_clips) // 2, len(side_clips) - 1]
        side_clips = [side_clips[i] for i in indices]

    side_path = build_side_by_side_mp4(side_clips, out_dir / "progression_side_by_side.mp4", fps=render_cfg.fps)
    seq_path = build_sequential_progression_mp4(seq_clips, out_dir / "progression_story.mp4", fps=render_cfg.fps)
    return side_path, seq_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Experiment 01: 3D Reaction-Wheel Cube")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/exp01_reaction_wheel_cube.yaml",
        help="Path to YAML experiment config.",
    )
    parser.add_argument("--phase", type=int, default=None, help="Override curriculum phase (0, 1, or 2).")
    parser.add_argument("--num-envs", type=int, default=None, help="Override parallel GPU env count.")
    parser.add_argument("--timesteps", type=int, default=None, help="Override total training timesteps.")
    parser.add_argument("--output-dir", type=str, default=None, help="Override run output directory.")
    parser.add_argument("--render", action="store_true", help="Render progression MP4s after training.")
    args = parser.parse_args()

    env_cfg, ppo_cfg, render_cfg, exp_meta = load_exp01_config(args.config)
    if args.phase is not None:
        env_cfg = replace(env_cfg, phase=args.phase)
    if args.num_envs is not None:
        ppo_cfg = replace(ppo_cfg, num_envs=args.num_envs)
    if args.timesteps is not None:
        ppo_cfg = replace(ppo_cfg, total_timesteps=args.timesteps)

    out_dir = Path(args.output_dir or exp_meta.get("output_dir", "runs/exp01_reaction_wheel_cube"))
    env = ReactionWheelCubeEnv(env_cfg)
    eval_env = ReactionWheelCubeEnv(env_cfg)

    _, _, report = train_ppo(
        env=env,
        eval_env=eval_env,
        ppo_cfg=ppo_cfg,
        output_dir=out_dir,
        experiment_name=str(exp_meta.get("name", "exp01_reaction_wheel_cube")),
    )
    print("\n" + report.to_markdown())

    plot_path = plot_learning_curves(out_dir / "benchmarks.json", out_dir / "learning_curves.png")
    print(f"Saved learning curves dashboard: {plot_path}")

    if args.render:
        side_mp4, seq_mp4 = render_experiment_progression(
            env_cfg=env_cfg,
            render_cfg=render_cfg,
            checkpoint_dir=out_dir / "checkpoints",
            output_dir=out_dir / "renders",
        )
        print(f"Saved progression renders:\n  - {side_mp4}\n  - {seq_mp4}")


if __name__ == "__main__":
    main()
