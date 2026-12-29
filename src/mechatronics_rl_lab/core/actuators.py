"""Hardware-realistic actuator models for brushless reaction wheels.

Models:
- Linear back-EMF speed-torque envelope (torque drops to zero at max RPM in drive direction).
- Asymmetric braking torque (mechanical brake or high-current regenerative braking)
  enabling momentum-transfer jump-ups like ETH Zurich's Cubli.
- First-order electrical/ESC torque lag and viscous bearing damping.

Works seamlessly with both NumPy arrays (CPU / unit tests) and JAX arrays (GPU MJX).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ReactionWheelActuatorConfig:
    """Physical limits for a brushless reaction-wheel actuator (Nidec 24H / Cubli class)."""

    max_motor_torque_nm: float = 0.85
    max_brake_torque_nm: float = 2.80
    max_wheel_rpm: float = 6000.0
    motor_viscous_damping: float = 0.0004
    torque_time_constant_s: float = 0.008

    @property
    def max_wheel_rad_s(self) -> float:
        return self.max_wheel_rpm * (2.0 * math.pi / 60.0)


def _xp(arr: Any) -> Any:
    """Return the array namespace (jax.numpy if JAX array, else numpy)."""
    if type(arr).__module__.startswith("jax"):
        import jax.numpy as jnp

        return jnp
    import numpy as np

    return np


def compute_wheel_torque(
    action_drive: Any,
    action_brake: Any,
    wheel_vel_rad_s: Any,
    prev_torque_nm: Any,
    dt: float,
    cfg: ReactionWheelActuatorConfig,
    motor_strength_scale: Any = 1.0,
) -> tuple[Any, Any]:
    """Compute realistic reaction-wheel torque with saturation, back-EMF, braking, and lag.

    Args:
        action_drive: Normalized motor drive command in [-1, 1], shape (..., 3).
        action_brake: Normalized brake engagement in [0, 1], shape (..., 3).
            When > 0, applies opposing braking torque up to `max_brake_torque_nm`
            to rapidly dump wheel angular momentum into the cube chassis (jump-up).
        wheel_vel_rad_s: Current flywheel angular velocity in rad/s, shape (..., 3).
        prev_torque_nm: Previous applied torque for first-order ESC lag, shape (..., 3).
        dt: Control/physics timestep in seconds.
        cfg: Actuator physical limits.
        motor_strength_scale: Domain-randomization torque multiplier (scalar or (..., 3)).

    Returns:
        (applied_torque_nm, saturation_ratio) where saturation_ratio in [0, 1+] is
        |wheel_vel| / max_wheel_rad_s.
    """
    xp = _xp(wheel_vel_rad_s)
    max_vel = cfg.max_wheel_rad_s

    drive = xp.clip(action_drive, -1.0, 1.0)
    brake = xp.clip(action_brake, 0.0, 1.0)

    # Back-EMF torque envelope: motor cannot accelerate past max_wheel_rad_s in same direction.
    speed_frac = xp.clip(xp.abs(wheel_vel_rad_s) / max_vel, 0.0, 1.5)
    same_dir = (drive * wheel_vel_rad_s) > 0.0
    back_emf_scale = xp.where(same_dir, xp.clip(1.0 - speed_frac, 0.0, 1.0), 1.0)

    raw_drive_torque = drive * cfg.max_motor_torque_nm * back_emf_scale * motor_strength_scale

    # Mechanical / regenerative brake always opposes wheel rotation smoothly around 0 rad/s.
    vel_sign = xp.tanh(wheel_vel_rad_s / 5.0)
    brake_torque = -brake * cfg.max_brake_torque_nm * vel_sign * motor_strength_scale

    # When brake is strongly engaged, it dominates motor drive.
    target_torque = (1.0 - brake) * raw_drive_torque + brake_torque

    # First-order electrical / ESC response lag.
    alpha = dt / (cfg.torque_time_constant_s + dt)
    lagged_torque = prev_torque_nm + alpha * (target_torque - prev_torque_nm)

    # Bearing viscous friction.
    viscous = -cfg.motor_viscous_damping * wheel_vel_rad_s
    applied_torque = lagged_torque + viscous

    # Hard physical clamp so numerical overshoots never exceed peak brake rating.
    hard_limit = cfg.max_brake_torque_nm * 1.15
    applied_torque = xp.clip(applied_torque, -hard_limit, hard_limit)

    saturation_ratio = xp.abs(wheel_vel_rad_s) / max_vel
    return applied_torque, saturation_ratio
