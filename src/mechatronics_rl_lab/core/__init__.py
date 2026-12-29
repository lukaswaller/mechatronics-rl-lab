"""Shared hardware abstractions, sensor models, domain randomization, and env registry."""

from mechatronics_rl_lab.core.actuators import ReactionWheelActuatorConfig, compute_wheel_torque
from mechatronics_rl_lab.core.curriculum import CurriculumConfig, CurriculumState, resolve_phase
from mechatronics_rl_lab.core.domain_rand import (
    DomainRandConfig,
    PokeConfig,
    compute_poke_force_jax,
    compute_poke_force_np,
)
from mechatronics_rl_lab.core.registry import (
    ExperimentSpec,
    get_experiment,
    list_experiments,
    register_experiment,
)
from mechatronics_rl_lab.core.sensors import IMUSensorConfig, add_imu_noise_jax, add_imu_noise_np

__all__ = [
    "CurriculumConfig",
    "CurriculumState",
    "DomainRandConfig",
    "ExperimentSpec",
    "IMUSensorConfig",
    "PokeConfig",
    "ReactionWheelActuatorConfig",
    "add_imu_noise_jax",
    "add_imu_noise_np",
    "compute_poke_force_jax",
    "compute_poke_force_np",
    "compute_wheel_torque",
    "get_experiment",
    "list_experiments",
    "register_experiment",
    "resolve_phase",
]
