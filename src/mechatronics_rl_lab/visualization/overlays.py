"""Live telemetry HUD overlays (2D) and MuJoCo physics vector arrows (3D)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


@dataclass(frozen=True)
class TelemetryFrame:
    """Instantaneous physics & actuator state rendered on the HUD."""

    step: int
    sim_time_s: float
    stage_label: str
    wheel_rpm: tuple[float, float, float]
    max_wheel_rpm: float
    wheel_torque_nm: tuple[float, float, float]
    max_torque_nm: float
    brake_engagement: tuple[float, float, float]
    tilt_deg: float
    cube_height_cm: float
    target_dist_m: float
    poke_force_n: tuple[float, float, float]
    reward: float


def _load_font(size: int) -> ImageFont.ImageFont:
    for name in ("DejaVuSansMono.ttf", "consola.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _saturation_color(frac: float) -> tuple[int, int, int, int]:
    if frac >= 0.85:
        return (239, 68, 68, 235)   # Red (saturated)
    if frac >= 0.60:
        return (245, 158, 11, 235)  # Amber (high load)
    return (34, 197, 94, 235)       # Green (nominal)


def draw_telemetry_hud(frame_rgb: np.ndarray, telemetry: TelemetryFrame) -> np.ndarray:
    """Composite a crisp dark-glass telemetry HUD onto an RGB frame."""
    base = Image.fromarray(frame_rgb).convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    w, h = base.size
    font_title = _load_font(max(14, w // 56))
    font_body = _load_font(max(12, w // 72))

    # Top-left title & stability panel
    panel_w = min(340, int(w * 0.36))
    panel_h = 152
    draw.rounded_rectangle(
        [(14, 14), (14 + panel_w, 14 + panel_h)],
        radius=10,
        fill=(12, 16, 24, 195),
        outline=(71, 85, 105, 220),
        width=1,
    )
    draw.text((26, 22), telemetry.stage_label, fill=(248, 250, 252, 255), font=font_title)
    draw.text(
        (26, 48),
        f"t = {telemetry.sim_time_s:5.2f}s   step = {telemetry.step:04d}",
        fill=(148, 163, 184, 255),
        font=font_body,
    )
    tilt_color = (34, 197, 94, 255) if telemetry.tilt_deg < 8.0 else (245, 158, 11, 255)
    draw.text(
        (26, 72),
        f"Tilt Error : {telemetry.tilt_deg:5.1f} deg",
        fill=tilt_color,
        font=font_body,
    )
    draw.text(
        (26, 94),
        f"CoM Height : {telemetry.cube_height_cm:5.1f} cm",
        fill=(226, 232, 240, 255),
        font=font_body,
    )
    draw.text(
        (26, 116),
        f"Target Dist: {telemetry.target_dist_m:5.2f} m   r={telemetry.reward:+.2f}",
        fill=(56, 189, 248, 255),
        font=font_body,
    )

    # Top-right flywheel RPM & torque panel
    rw_w = min(330, int(w * 0.35))
    rw_h = 152
    x0 = w - rw_w - 14
    draw.rounded_rectangle(
        [(x0, 14), (w - 14, 14 + rw_h)],
        radius=10,
        fill=(12, 16, 24, 195),
        outline=(71, 85, 105, 220),
        width=1,
    )
    draw.text((x0 + 12, 22), "REACTION WHEELS (RPM / Nm)", fill=(248, 250, 252, 255), font=font_title)

    axes = ("X", "Y", "Z")
    bar_x = x0 + 42
    bar_w = rw_w - 148
    for idx, axis in enumerate(axes):
        y = 52 + idx * 34
        rpm = telemetry.wheel_rpm[idx]
        trq = telemetry.wheel_torque_nm[idx]
        brk = telemetry.brake_engagement[idx]
        sat = min(abs(rpm) / max(telemetry.max_wheel_rpm, 1.0), 1.0)

        draw.text((x0 + 12, y), f"W{axis}", fill=(203, 213, 225, 255), font=font_body)
        draw.rounded_rectangle(
            [(bar_x, y + 2), (bar_x + bar_w, y + 16)],
            radius=4,
            fill=(30, 41, 59, 230),
        )
        fill_w = max(2, int(bar_w * sat))
        draw.rounded_rectangle(
            [(bar_x, y + 2), (bar_x + fill_w, y + 16)],
            radius=4,
            fill=_saturation_color(sat),
        )
        brake_tag = " BRK" if brk > 0.35 else ""
        draw.text(
            (bar_x + bar_w + 8, y),
            f"{rpm:+5.0f} | {trq:+.2f}{brake_tag}",
            fill=(226, 232, 240, 255),
            font=font_body,
        )

    # Bottom disturbance alert banner when external poke is active
    poke_mag = float(np.linalg.norm(telemetry.poke_force_n))
    if poke_mag > 0.1:
        banner_w = 340
        bx0 = (w - banner_w) // 2
        by0 = h - 54
        draw.rounded_rectangle(
            [(bx0, by0), (bx0 + banner_w, by0 + 38)],
            radius=8,
            fill=(220, 38, 38, 220),
            outline=(254, 202, 202, 255),
            width=2,
        )
        draw.text(
            (bx0 + 18, by0 + 10),
            f"EXTERNAL POKE DISTURBANCE: {poke_mag:4.1f} N",
            fill=(255, 255, 255, 255),
            font=font_title,
        )

    composed = Image.alpha_composite(base, overlay).convert("RGB")
    return np.asarray(composed, dtype=np.uint8)


def add_mujoco_force_arrows(
    scene: Any,
    cube_pos: np.ndarray,
    poke_force_n: np.ndarray,
    net_torque_nm: np.ndarray | None = None,
) -> None:
    """Inject 3D MuJoCo arrow geoms for disturbance force and reaction torque vectors."""
    import mujoco

    def _append_arrow(start: np.ndarray, end: np.ndarray, rgba: tuple[float, float, float, float]) -> None:
        if scene.ngeom >= scene.maxgeom:
            return
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            geom,
            mujoco.mjtGeom.mjGEOM_ARROW,
            np.zeros(3, dtype=np.float64),
            np.zeros(3, dtype=np.float64),
            np.eye(3, dtype=np.float64).flatten(),
            np.array(rgba, dtype=np.float32),
        )
        mujoco.mjv_connector(
            geom,
            mujoco.mjtGeom.mjGEOM_ARROW,
            0.012,
            np.asarray(start, dtype=np.float64),
            np.asarray(end, dtype=np.float64),
        )
        scene.ngeom += 1

    poke_mag = float(np.linalg.norm(poke_force_n))
    if poke_mag > 0.1:
        vec = np.asarray(poke_force_n, dtype=np.float64) * 0.06
        _append_arrow(cube_pos - vec, cube_pos, (0.95, 0.22, 0.22, 0.95))

    if net_torque_nm is not None:
        trq_mag = float(np.linalg.norm(net_torque_nm))
        if trq_mag > 0.05:
            vec = np.asarray(net_torque_nm, dtype=np.float64) * 0.12
            _append_arrow(cube_pos, cube_pos + vec, (0.22, 0.74, 0.97, 0.90))
