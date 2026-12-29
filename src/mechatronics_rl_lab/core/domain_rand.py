"""Domain randomization and external disturbance ("poke") impulse models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class PokeConfig:
    """External lateral force impulse applied to test and train disturbance rejection."""

    enabled: bool = True
    interval_steps: int = 180
    duration_steps: int = 6
    force_min_n: float = 1.5
    force_max_n: float = 5.5


@dataclass(frozen=True)
class DomainRandConfig:
    """Randomized physical parameters for sim-to-real robustness."""

    enabled: bool = True
    friction_min: float = 0.45
    friction_max: float = 1.15
    mass_scale_min: float = 0.90
    mass_scale_max: float = 1.10
    com_offset_m: float = 0.004
    motor_strength_min: float = 0.85
    motor_strength_max: float = 1.15
    poke: PokeConfig = PokeConfig()


def compute_poke_force_np(
    step_count: int,
    rng: np.random.Generator,
    current_force: np.ndarray,
    cfg: PokeConfig,
) -> np.ndarray:
    """Return active 3D external poke force (N) at `step_count` using NumPy."""
    if not cfg.enabled or step_count <= 0:
        return np.zeros(3, dtype=np.float32)

    phase = step_count % cfg.interval_steps
    if phase == 0:
        angle = rng.uniform(0.0, 2.0 * np.pi)
        mag = rng.uniform(cfg.force_min_n, cfg.force_max_n)
        return np.array([mag * np.cos(angle), mag * np.sin(angle), 0.0], dtype=np.float32)
    if 0 < phase < cfg.duration_steps:
        return current_force
    return np.zeros(3, dtype=np.float32)


def compute_poke_force_jax(
    step_count: Any,
    rng_key: Any,
    current_force: Any,
    cfg: PokeConfig,
) -> Any:
    """Return active 3D external poke force (N) at `step_count` using JAX (JIT-safe)."""
    import jax
    import jax.numpy as jnp

    if not cfg.enabled:
        return jnp.zeros(3, dtype=jnp.float32)

    k1, k2 = jax.random.split(rng_key)
    angle = jax.random.uniform(k1, (), minval=0.0, maxval=2.0 * jnp.pi)
    mag = jax.random.uniform(k2, (), minval=cfg.force_min_n, maxval=cfg.force_max_n)
    new_force = jnp.array([mag * jnp.cos(angle), mag * jnp.sin(angle), 0.0], dtype=jnp.float32)

    phase = step_count % cfg.interval_steps
    is_start = (step_count > 0) & (phase == 0)
    is_hold = (step_count > 0) & (phase > 0) & (phase < cfg.duration_steps)

    return jnp.where(
        is_start,
        new_force,
        jnp.where(is_hold, current_force, jnp.zeros(3, dtype=jnp.float32)),
    )
