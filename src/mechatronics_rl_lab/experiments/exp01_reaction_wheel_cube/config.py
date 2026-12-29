"""Configuration dataclasses and YAML loader for Experiment 01 (Reaction-Wheel Cube)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from mechatronics_rl_lab.core.actuators import ReactionWheelActuatorConfig
from mechatronics_rl_lab.core.curriculum import CurriculumConfig
from mechatronics_rl_lab.core.domain_rand import DomainRandConfig, PokeConfig
from mechatronics_rl_lab.core.sensors import IMUSensorConfig
from mechatronics_rl_lab.training.ppo_trainer import PPOConfig
from mechatronics_rl_lab.visualization.renderer import RenderConfig


@dataclass(frozen=True)
class CubeRewardConfig:
    """Reward shaping weights for multi-phase reaction-wheel cube control."""

    # Corner / upright alignment & height
    upright_weight: float = 2.5
    height_weight: float = 2.0
    ang_vel_penalty: float = 0.08
    # Hardware realism penalties (avoid wheel saturation & chattering)
    wheel_speed_penalty: float = 0.35
    torque_penalty: float = 0.04
    action_rate_penalty: float = 0.03
    # Locomotion (Phase 2)
    target_progress_weight: float = 3.0
    target_reach_bonus: float = 2.0
    # Survival bonus when balanced near corner
    balance_bonus: float = 1.0


@dataclass(frozen=True)
class CubeEnvConfig:
    """Complete environment specification for Experiment 01."""

    sim_dt: float = 0.002
    ctrl_dt: float = 0.01
    episode_length: int = 1000
    cube_side_m: float = 0.15
    phase: int = 0  # 0=corner_balance, 1=jump_up, 2=locomotion
    mixed_corner_init_prob: float = 0.25  # Training-only corner-capture curriculum in Phase 1 (0.0 for eval)
    target_radius_m: float = 1.5
    actuator: ReactionWheelActuatorConfig = field(default_factory=ReactionWheelActuatorConfig)
    imu: IMUSensorConfig = field(default_factory=IMUSensorConfig)
    domain_rand: DomainRandConfig = field(default_factory=DomainRandConfig)
    curriculum: CurriculumConfig = field(default_factory=CurriculumConfig)
    rewards: CubeRewardConfig = field(default_factory=CubeRewardConfig)

    @property
    def half_side_m(self) -> float:
        return self.cube_side_m * 0.5

    @property
    def corner_com_height_m(self) -> float:
        """Height of cube CoM when balanced on a single corner: (L/2) * sqrt(3)."""
        return self.half_side_m * math.sqrt(3.0)


def load_exp01_config(
    yaml_path: str | Path,
) -> tuple[CubeEnvConfig, PPOConfig, RenderConfig, dict[str, Any]]:
    """Load Experiment 01 environment, PPO, and render configs from YAML."""
    with Path(yaml_path).open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    phys = raw.get("physics", {})
    hw = raw.get("hardware", {})
    cur = raw.get("curriculum", {})
    dr = raw.get("domain_randomization", {})
    tr = raw.get("training", {})
    vis = raw.get("visualization", {})
    exp = raw.get("experiment", {})

    actuator = ReactionWheelActuatorConfig(
        max_motor_torque_nm=float(hw.get("max_motor_torque_nm", 0.95)),
        max_brake_torque_nm=float(hw.get("max_brake_torque_nm", 6.50)),
        max_wheel_rpm=float(hw.get("max_wheel_rpm", 6000.0)),
        motor_viscous_damping=float(hw.get("motor_viscous_damping", 0.00008)),
        torque_time_constant_s=float(hw.get("torque_time_constant_s", 0.006)),
    )
    imu = IMUSensorConfig(
        accel_noise_std=float(hw.get("imu_accel_noise_std", 0.08)),
        gyro_noise_std=float(hw.get("imu_gyro_noise_std", 0.02)),
        gyro_bias_std=float(hw.get("imu_gyro_bias_std", 0.01)),
        wheel_enc_noise_std=float(hw.get("wheel_enc_noise_std", 0.5)),
    )
    poke_range = dr.get("poke_force_range_n", [1.5, 5.5])
    poke = PokeConfig(
        enabled=bool(dr.get("poke_enabled", True)),
        interval_steps=int(dr.get("poke_interval_steps", 180)),
        duration_steps=int(dr.get("poke_duration_steps", 6)),
        force_min_n=float(poke_range[0]),
        force_max_n=float(poke_range[1]),
    )
    fric_range = dr.get("friction_range", [0.45, 1.15])
    mass_range = dr.get("mass_scale_range", [0.90, 1.10])
    motor_range = dr.get("motor_strength_range", [0.85, 1.15])
    domain_rand = DomainRandConfig(
        enabled=bool(dr.get("enabled", True)),
        friction_min=float(fric_range[0]),
        friction_max=float(fric_range[1]),
        mass_scale_min=float(mass_range[0]),
        mass_scale_max=float(mass_range[1]),
        com_offset_m=float(dr.get("com_offset_m", 0.004)),
        motor_strength_min=float(motor_range[0]),
        motor_strength_max=float(motor_range[1]),
        poke=poke,
    )
    curriculum = CurriculumConfig(
        initial_phase=int(cur.get("initial_phase", 0)),
        phase_thresholds=tuple(int(x) for x in cur.get("phase_thresholds", [0, 15_000_000, 45_000_000])),
    )

    env_cfg = CubeEnvConfig(
        sim_dt=float(phys.get("sim_dt", 0.002)),
        ctrl_dt=float(phys.get("ctrl_dt", 0.01)),
        episode_length=int(phys.get("episode_length", 1000)),
        cube_side_m=float(hw.get("cube_side_m", 0.15)),
        phase=curriculum.initial_phase,
        target_radius_m=float(cur.get("target_radius_m", 1.5)),
        actuator=actuator,
        imu=imu,
        domain_rand=domain_rand,
        curriculum=curriculum,
    )

    ppo_cfg = PPOConfig(
        num_envs=int(tr.get("num_envs", 2048)),
        total_timesteps=int(tr.get("total_timesteps", 80_000_000)),
        num_evals=int(tr.get("num_evals", 20)),
        episode_length=env_cfg.episode_length,
        unroll_length=int(tr.get("unroll_length", 20)),
        batch_size=int(tr.get("batch_size", 1024)),
        num_minibatches=int(tr.get("num_minibatches", 32)),
        num_updates_per_batch=int(tr.get("num_updates_per_batch", 4)),
        learning_rate=float(tr.get("learning_rate", 3e-4)),
        discounting=float(tr.get("discounting", 0.99)),
        entropy_cost=float(tr.get("entropy_cost", 0.005)),
        clipping_epsilon=float(tr.get("clipping_epsilon", 0.2)),
        policy_hidden_layers=tuple(int(x) for x in tr.get("policy_hidden_layers", [256, 256, 128])),
        value_hidden_layers=tuple(int(x) for x in tr.get("value_hidden_layers", [256, 256, 128])),
        seed=int(exp.get("seed", 42)),
        checkpoint_milestones=tuple(int(x) for x in tr.get("checkpoint_milestones", [0, 5_000_000, 25_000_000, 80_000_000])),
    )

    render_cfg = RenderConfig(
        width=int(vis.get("width", 960)),
        height=int(vis.get("height", 720)),
        fps=int(vis.get("fps", 50)),
        camera=str(vis.get("camera", "track_cube")),
        show_hud=bool(vis.get("show_hud", True)),
        show_force_arrows=bool(vis.get("show_force_arrows", True)),
    )

    return env_cfg, ppo_cfg, render_cfg, exp
