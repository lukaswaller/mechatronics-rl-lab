"""Offscreen MuJoCo MP4 rollout renderer with live HUD & 3D physics overlays."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np

from mechatronics_rl_lab.visualization.overlays import (
    TelemetryFrame,
    add_mujoco_force_arrows,
    draw_telemetry_hud,
)


@dataclass(frozen=True)
class RenderConfig:
    """Configuration for high-resolution MP4 rendering."""

    width: int = 960
    height: int = 720
    fps: int = 50
    camera: str = "track_cube"
    show_hud: bool = True
    show_force_arrows: bool = True


def ensure_headless_gl() -> None:
    """Default to EGL on headless Linux (e.g. Google Colab) if MUJOCO_GL is unset."""
    if os.name == "posix" and "MUJOCO_GL" not in os.environ and "DISPLAY" not in os.environ:
        os.environ["MUJOCO_GL"] = "egl"


def render_rollout_mp4(
    mj_model: Any,
    rollout_fn: Callable[[], list[tuple[np.ndarray, np.ndarray, TelemetryFrame, np.ndarray]]],
    output_path: str | Path,
    cfg: RenderConfig = RenderConfig(),
) -> tuple[Path, list[np.ndarray]]:
    """Render a sequence of `(qpos, qvel, telemetry, torque_vec)` states into an MP4.

    Args:
        mj_model: CPU `mujoco.MjModel`.
        rollout_fn: Callable returning a list of `(qpos, qvel, TelemetryFrame, net_torque)`
            tuples sampled at `cfg.fps`.
        output_path: Destination `.mp4` path.
        cfg: Render settings.

    Returns:
        (saved_mp4_path, list_of_rgb_frames)
    """
    ensure_headless_gl()
    import mujoco

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    mj_data = mujoco.MjData(mj_model)
    renderer = mujoco.Renderer(mj_model, height=cfg.height, width=cfg.width)

    frames: list[np.ndarray] = []
    trajectory = rollout_fn()

    try:
        for qpos, qvel, telemetry, net_torque in trajectory:
            mj_data.qpos[:] = qpos
            mj_data.qvel[:] = qvel
            mujoco.mj_forward(mj_model, mj_data)

            renderer.update_scene(mj_data, camera=cfg.camera)
            if cfg.show_force_arrows:
                cube_pos = np.array(mj_data.qpos[:3], dtype=np.float64)
                add_mujoco_force_arrows(
                    renderer.scene,
                    cube_pos=cube_pos,
                    poke_force_n=np.array(telemetry.poke_force_n, dtype=np.float64),
                    net_torque_nm=net_torque,
                )

            rgb = renderer.render()
            if cfg.show_hud:
                rgb = draw_telemetry_hud(rgb, telemetry)
            frames.append(rgb)
    finally:
        renderer.close()

    with imageio.get_writer(
        str(out), fps=cfg.fps, codec="libx264", pixelformat="yuv420p", quality=7
    ) as writer:
        for frame in frames:
            writer.append_data(frame)

    return out, frames
