"""Hardware-realistic IMU & wheel-encoder observation models (MPU6050-class)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class IMUSensorConfig:
    """Noise and bias characteristics for an onboard 6-DoF IMU + wheel encoders."""

    accel_noise_std: float = 0.08     # m/s^2
    gyro_noise_std: float = 0.02      # rad/s
    gyro_bias_std: float = 0.01       # rad/s per-episode constant bias
    wheel_enc_noise_std: float = 0.5  # rad/s


def add_imu_noise_np(
    rng: np.random.Generator,
    gravity_body: np.ndarray,
    gyro_body: np.ndarray,
    wheel_vel: np.ndarray,
    gyro_bias: np.ndarray,
    cfg: IMUSensorConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply realistic MPU6050-class sensor noise and bias using NumPy."""
    noisy_gravity = gravity_body + rng.normal(0.0, cfg.accel_noise_std / 9.81, size=gravity_body.shape)
    norm = np.linalg.norm(noisy_gravity, axis=-1, keepdims=True) + 1e-8
    noisy_gravity = noisy_gravity / norm

    noisy_gyro = gyro_body + gyro_bias + rng.normal(0.0, cfg.gyro_noise_std, size=gyro_body.shape)
    noisy_wheel = wheel_vel + rng.normal(0.0, cfg.wheel_enc_noise_std, size=wheel_vel.shape)
    return noisy_gravity, noisy_gyro, noisy_wheel


def add_imu_noise_jax(
    rng_key: Any,
    gravity_body: Any,
    gyro_body: Any,
    wheel_vel: Any,
    gyro_bias: Any,
    cfg: IMUSensorConfig,
) -> tuple[Any, Any, Any]:
    """Apply realistic MPU6050-class sensor noise and bias using JAX."""
    import jax
    import jax.numpy as jnp

    k1, k2, k3 = jax.random.split(rng_key, 3)

    noisy_gravity = gravity_body + jax.random.normal(k1, gravity_body.shape) * (
        cfg.accel_noise_std / 9.81
    )
    noisy_gravity = noisy_gravity / (jnp.linalg.norm(noisy_gravity, axis=-1, keepdims=True) + 1e-8)

    noisy_gyro = gyro_body + gyro_bias + jax.random.normal(k2, gyro_body.shape) * cfg.gyro_noise_std
    noisy_wheel = wheel_vel + jax.random.normal(k3, wheel_vel.shape) * cfg.wheel_enc_noise_std
    return noisy_gravity, noisy_gyro, noisy_wheel
