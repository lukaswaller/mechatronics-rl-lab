"""Experiment 01: GPU-Accelerated 3D Reaction-Wheel Cube Environment (MuJoCo MJX + JAX).

Supports three integrated control phases:
  - Phase 0 (`corner_balance`): Inverted equilibrium on a single corner under pokes.
  - Phase 1 (`jump_up`): Spin-up + mechanical/regenerative brake jump from flat face to corner.
  - Phase 2 (`locomotion`): Controlled hopping/rolling toward a 2D target waypoint.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from mechatronics_rl_lab.core.actuators import compute_wheel_torque
from mechatronics_rl_lab.core.domain_rand import compute_poke_force_jax, compute_poke_force_np
from mechatronics_rl_lab.core.env_base import EnvStepResult, MJXEnvBase
from mechatronics_rl_lab.core.registry import register_experiment
from mechatronics_rl_lab.core.sensors import add_imu_noise_jax, add_imu_noise_np
from mechatronics_rl_lab.experiments.exp01_reaction_wheel_cube.config import CubeEnvConfig
from mechatronics_rl_lab.visualization.overlays import TelemetryFrame

ASSETS_DIR = Path(__file__).parent / "assets"
DEFAULT_XML_PATH = ASSETS_DIR / "cube.xml"


def compute_corner_equilibrium_quat() -> np.ndarray:
    """Quaternion (w, x, y, z) rotating body diagonal [1, 1, 1]/sqrt(3) onto world +Z."""
    u = np.array([1.0, 1.0, 1.0], dtype=np.float64) / math.sqrt(3.0)
    z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    axis = np.cross(u, z)
    axis = axis / np.linalg.norm(axis)
    angle = math.acos(float(np.clip(np.dot(u, z), -1.0, 1.0)))
    w = math.cos(angle * 0.5)
    xyz = axis * math.sin(angle * 0.5)
    return np.array([w, xyz[0], xyz[1], xyz[2]], dtype=np.float32)


CORNER_EQUILIBRIUM_QUAT = compute_corner_equilibrium_quat()


def _quat_rotate_inv_np(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate world vector `v` into body frame given quaternion `q = (w, x, y, z)`."""
    w, x, y, z = q[0], q[1], q[2], q[3]
    q_vec = np.array([-x, -y, -z], dtype=np.float32)
    t = 2.0 * np.cross(q_vec, v)
    return v + w * t + np.cross(q_vec, t)


def _quat_rotate_inv_jax(q: Any, v: Any) -> Any:
    """JAX version of rotating world vector `v` into body frame."""
    import jax.numpy as jnp

    w = q[0]
    q_vec = -q[1:4]
    t = 2.0 * jnp.cross(q_vec, v)
    return v + w * t + jnp.cross(q_vec, t)


def _corner_alignment_jax(gravity_body: Any) -> Any:
    """Cosine alignment between world-up and the nearest of the 8 cube body diagonals."""
    import jax.numpy as jnp

    # World up in body frame is -gravity_body (unit vector).
    # For any of the 8 corners (+/-1, +/-1, +/-1)/sqrt(3), max dot product is sum(|up|) / sqrt(3).
    up_body = -gravity_body
    return jnp.sum(jnp.abs(up_body)) / math.sqrt(3.0)


def _corner_alignment_np(gravity_body: np.ndarray) -> float:
    up_body = -gravity_body
    return float(np.sum(np.abs(up_body)) / math.sqrt(3.0))


@register_experiment(
    name="exp01_reaction_wheel_cube",
    description="3D Reaction-Wheel Cube: jump-up, corner stabilization, disturbance rejection & locomotion",
    config_factory=CubeEnvConfig,
    default_config_path="configs/exp01_reaction_wheel_cube.yaml",
)
class ReactionWheelCubeEnv(MJXEnvBase):
    """GPU-parallelizable MuJoCo MJX environment for the 3D reaction-wheel cube."""

    OBS_SIZE = 22
    ACTION_SIZE = 6  # [drive_x, drive_y, drive_z, brake_x, brake_y, brake_z]

    def __init__(self, config: CubeEnvConfig | None = None) -> None:
        self.cfg = config or CubeEnvConfig()
        super().__init__(
            xml_path=DEFAULT_XML_PATH,
            sim_dt=self.cfg.sim_dt,
            ctrl_dt=self.cfg.ctrl_dt,
        )
        self._cube_body_id = int(self._mj_model.body("cube_body").id)

    @property
    def observation_size(self) -> int:
        return self.OBS_SIZE

    @property
    def action_size(self) -> int:
        return self.ACTION_SIZE

    def _make_state(
        self,
        pipeline_state: Any,
        obs: Any,
        reward: Any,
        done: Any,
        metrics: dict[str, Any],
        info: dict[str, Any],
    ) -> Any:
        try:
            from brax.envs.base import State as BraxState

            return BraxState(
                pipeline_state=pipeline_state,
                obs=obs,
                reward=reward,
                done=done,
                metrics=metrics,
                info=info,
            )
        except ImportError:
            return EnvStepResult(
                pipeline_state=pipeline_state,
                obs=obs,
                reward=reward,
                done=done,
                metrics=metrics,
                info=info,
            )

    def reset(self, rng: Any) -> Any:
        import jax
        import jax.numpy as jnp
        from mujoco import mjx

        rng, k_pos, k_ang, k_wheel, k_bias, k_motor, k_target, k_mix = jax.random.split(rng, 8)

        qpos = jnp.zeros(self._mj_model.nq, dtype=jnp.float32)
        qvel = jnp.zeros(self._mj_model.nv, dtype=jnp.float32)

        # Sample an arbitrary corner-near state (covers all 8 corners with jump-arrival tilt/velocity)
        k_c1, k_c2, k_c3, k_c4 = jax.random.split(k_mix, 4)
        base_q = jnp.array(CORNER_EQUILIBRIUM_QUAT, dtype=jnp.float32)
        # Random yaw by multiples of pi/2 + continuous yaw, and random upside-down flip to cover all 8 corners
        flip = jax.random.bernoulli(k_c1, 0.5)
        q_flip = jnp.where(
            flip,
            jnp.array([0.0, 1.0, 0.0, 0.0], dtype=jnp.float32),
            jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32),
        )
        # Quaternion product q_yaw * base_q * q_flip
        def _qmul(a: Any, b: Any) -> Any:
            return jnp.array(
                [
                    a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
                    a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
                    a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
                    a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
                ],
                dtype=jnp.float32,
            )

        c_yaw = jax.random.uniform(k_c2, (), minval=-jnp.pi, maxval=jnp.pi)
        q_cyaw = jnp.array([jnp.cos(c_yaw * 0.5), 0.0, 0.0, jnp.sin(c_yaw * 0.5)], dtype=jnp.float32)
        corner_q = _qmul(q_cyaw, _qmul(base_q, q_flip))
        perturb_scale = 0.04 if self.cfg.phase == 0 else 0.08
        corner_q = corner_q + jax.random.normal(k_c3, (4,)) * perturb_scale
        corner_q = corner_q / (jnp.linalg.norm(corner_q) + 1e-8)
        corner_z = jnp.array(self.cfg.corner_com_height_m + 0.002, dtype=jnp.float32)
        corner_body_vel = jax.random.uniform(k_c4, (3,), minval=-1.2, maxval=1.2)
        corner_wheel_vel = jax.random.uniform(k_wheel, (3,), minval=-60.0, maxval=60.0)

        # Flat-face spawn state
        yaw = jax.random.uniform(k_ang, (), minval=-jnp.pi, maxval=jnp.pi)
        flat_q = jnp.array([jnp.cos(yaw * 0.5), 0.0, 0.0, jnp.sin(yaw * 0.5)], dtype=jnp.float32)
        flat_z = jnp.array(self.cfg.half_side_m + 0.001, dtype=jnp.float32)

        if self.cfg.phase == 0:
            qpos = qpos.at[0:3].set(jnp.array([0.0, 0.0, corner_z], dtype=jnp.float32))
            qpos = qpos.at[3:7].set(corner_q)
            qvel = qvel.at[6:9].set(corner_wheel_vel)
        else:
            use_corner = (self.cfg.phase == 1) & (
                jax.random.uniform(k_pos, ()) < self.cfg.mixed_corner_init_prob
            )
            z_init = jnp.where(use_corner, corner_z, flat_z)
            q_init = jnp.where(use_corner, corner_q, flat_q)
            w_body_init = jnp.where(use_corner, corner_body_vel, jnp.zeros(3, dtype=jnp.float32))
            w_wheel_init = jnp.where(use_corner, corner_wheel_vel, jnp.zeros(3, dtype=jnp.float32))
            qpos = qpos.at[0:3].set(jnp.array([0.0, 0.0, z_init], dtype=jnp.float32))
            qpos = qpos.at[3:7].set(q_init)
            qvel = qvel.at[3:6].set(w_body_init)
            qvel = qvel.at[6:9].set(w_wheel_init)

        data = mjx.make_data(self._mjx_model)
        data = data.replace(qpos=qpos, qvel=qvel)
        data = mjx.forward(self._mjx_model, data)

        # Sample per-episode domain randomization parameters
        if self.cfg.domain_rand.enabled:
            motor_scale = jax.random.uniform(
                k_motor,
                (3,),
                minval=self.cfg.domain_rand.motor_strength_min,
                maxval=self.cfg.domain_rand.motor_strength_max,
            )
            gyro_bias = jax.random.normal(k_bias, (3,)) * self.cfg.imu.gyro_bias_std
        else:
            motor_scale = jnp.ones(3, dtype=jnp.float32)
            gyro_bias = jnp.zeros(3, dtype=jnp.float32)

        # Sample 2D target waypoint for Phase 2 locomotion
        t_angle = jax.random.uniform(k_target, (), minval=0.0, maxval=2.0 * jnp.pi)
        t_rad = jax.random.uniform(k_pos, (), minval=0.4, maxval=self.cfg.target_radius_m)
        target_xy = jnp.where(
            self.cfg.phase >= 2,
            jnp.array([t_rad * jnp.cos(t_angle), t_rad * jnp.sin(t_angle)], dtype=jnp.float32),
            jnp.zeros(2, dtype=jnp.float32),
        )

        prev_torque = jnp.zeros(3, dtype=jnp.float32)
        prev_action = jnp.zeros(self.ACTION_SIZE, dtype=jnp.float32)
        poke_force = jnp.zeros(3, dtype=jnp.float32)

        obs = self._get_obs_jax(
            data=data,
            rng_key=rng,
            gyro_bias=gyro_bias,
            prev_torque=prev_torque,
            prev_action=prev_action,
            target_xy=target_xy,
        )

        info = {
            "rng": rng,
            "step_count": jnp.array(0, dtype=jnp.int32),
            "motor_scale": motor_scale,
            "gyro_bias": gyro_bias,
            "prev_torque": prev_torque,
            "prev_action": prev_action,
            "target_xy": target_xy,
            "poke_force": poke_force,
        }
        metrics = {
            "reward/upright": jnp.array(0.0, dtype=jnp.float32),
            "reward/height": jnp.array(0.0, dtype=jnp.float32),
            "reward/locomotion": jnp.array(0.0, dtype=jnp.float32),
            "hw/wheel_saturation_max": jnp.array(0.0, dtype=jnp.float32),
            "hw/tilt_deg": jnp.array(0.0, dtype=jnp.float32),
        }
        return self._make_state(
            pipeline_state=data,
            obs=obs,
            reward=jnp.array(0.0, dtype=jnp.float32),
            done=jnp.array(0.0, dtype=jnp.float32),
            metrics=metrics,
            info=info,
        )

    def _get_obs_jax(
        self,
        data: Any,
        rng_key: Any,
        gyro_bias: Any,
        prev_torque: Any,
        prev_action: Any,
        target_xy: Any,
    ) -> Any:
        import jax.numpy as jnp

        quat = data.qpos[3:7]
        world_gravity = jnp.array([0.0, 0.0, -1.0], dtype=jnp.float32)
        gravity_body = _quat_rotate_inv_jax(quat, world_gravity)

        # Freejoint qvel: [vx, vy, vz, wx_body, wy_body, wz_body, wheel_x, wheel_y, wheel_z]
        gyro_body = data.qvel[3:6]
        wheel_vel = data.qvel[6:9]

        noisy_g, noisy_gyro, noisy_wheel = add_imu_noise_jax(
            rng_key=rng_key,
            gravity_body=gravity_body,
            gyro_body=gyro_body,
            wheel_vel=wheel_vel,
            gyro_bias=gyro_bias,
            cfg=self.cfg.imu,
        )

        wheel_norm = noisy_wheel / self.cfg.actuator.max_wheel_rad_s
        torque_norm = prev_torque / self.cfg.actuator.max_brake_torque_nm
        raw_delta = jnp.clip(target_xy - data.qpos[0:2], -3.0, 3.0)
        target_delta = jnp.where(self.cfg.phase >= 2, raw_delta, jnp.zeros(2, dtype=jnp.float32))
        phase_vec = jnp.array([float(self.cfg.phase) / 2.0, float(self.cfg.phase >= 2)], dtype=jnp.float32)

        return jnp.clip(
            jnp.nan_to_num(
                jnp.concatenate(
                    [noisy_g, noisy_gyro * 0.1, wheel_norm, torque_norm, prev_action, target_delta, phase_vec]
                ),
                nan=0.0,
                posinf=10.0,
                neginf=-10.0,
            ),
            -10.0,
            10.0,
        )

    def step(self, state: Any, action: Any) -> Any:
        import jax
        import jax.numpy as jnp
        from mujoco import mjx

        rng, k_poke, k_obs = jax.random.split(state.info["rng"], 3)
        step_count = state.info["step_count"] + 1

        action = jnp.clip(jnp.nan_to_num(action, nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0)
        drive_cmd = action[0:3]
        # Mechanical snap brake is completely disengaged (0.0) for action <= 0.25 so wheels spin up freely
        brake_cmd = jnp.clip((action[3:6] - 0.25) / 0.75, 0.0, 1.0)

        # External lateral disturbance ("poke") impulse: disabled in Phase 1 so jump-up is 100% autonomous
        raw_poke = compute_poke_force_jax(
            step_count=step_count,
            rng_key=k_poke,
            current_force=state.info["poke_force"],
            cfg=self.cfg.domain_rand.poke,
        )
        poke_force = jnp.where(self.cfg.phase == 1, jnp.zeros(3, dtype=jnp.float32), raw_poke)

        prev_pos_xy = state.pipeline_state.qpos[0:2]
        prev_torque = state.info["prev_torque"]
        motor_scale = state.info["motor_scale"]

        def _substep(carry: tuple[Any, Any], _: Any) -> tuple[tuple[Any, Any], None]:
            d, trq = carry
            wheel_vel = d.qvel[6:9]
            applied_trq, _ = compute_wheel_torque(
                action_drive=drive_cmd,
                action_brake=brake_cmd,
                wheel_vel_rad_s=wheel_vel,
                prev_torque_nm=trq,
                dt=self.cfg.sim_dt,
                cfg=self.cfg.actuator,
                motor_strength_scale=motor_scale,
            )
            xfrc = d.xfrc_applied.at[self._cube_body_id, 0:3].set(poke_force)
            d = d.replace(ctrl=applied_trq, xfrc_applied=xfrc)
            d = mjx.step(self._mjx_model, d)
            return (d, applied_trq), None

        (data, applied_torque), _ = jax.lax.scan(
            _substep,
            (state.pipeline_state, prev_torque),
            None,
            length=self.n_substeps,
        )

        # Compute physics reward terms
        quat = data.qpos[3:7]
        quat = quat / (jnp.linalg.norm(quat) + 1e-8)
        gravity_body = _quat_rotate_inv_jax(quat, jnp.array([0.0, 0.0, -1.0], dtype=jnp.float32))
        corner_align = _corner_alignment_jax(gravity_body)  # 1.0 when perfectly balanced on a corner
        tilt_rad = jnp.arccos(jnp.clip(corner_align, -0.999999, 0.999999))
        tilt_deg = tilt_rad * (180.0 / jnp.pi)

        com_z = data.qpos[2]
        height_frac = jnp.clip(
            (com_z - self.cfg.half_side_m) / max(self.cfg.corner_com_height_m - self.cfg.half_side_m, 1e-4),
            0.0,
            1.2,
        )

        # Normalize corner alignment so sitting flat on a face (align = 1/sqrt(3)) gives 0.0,
        # edge (align = sqrt(2/3)) gives ~0.566, and balanced on a corner (align = 1.0) gives 1.0.
        flat_align = 1.0 / math.sqrt(3.0)
        corner_prog = jnp.clip((corner_align - flat_align) / (1.0 - flat_align), 0.0, 1.0)

        ang_vel = data.qvel[3:6]
        wheel_vel = data.qvel[6:9]
        wheel_sat = jnp.abs(wheel_vel) / self.cfg.actuator.max_wheel_rad_s

        r_cfg = self.cfg.rewards
        r_height = 3.0 * height_frac
        r_upright = 4.0 * (corner_prog**2)
        # Settled corner-standing reward: peaks at +6.0/step ONLY when standing calmly near a corner (0 on edge or mid-tumble)
        r_stand = 6.0 * jnp.exp(-0.04 * (tilt_deg**2)) * jnp.exp(-0.25 * jnp.sum(ang_vel**2))
        r_balance_bonus = jnp.where(tilt_deg < 8.0, 2.0, 0.0)

        # Gate stabilizing penalties so Phase 1/2 are NOT penalized for spinning up flywheels
        # or generating angular velocity while jumping off a flat face.
        balance_gate = jnp.where(
            self.cfg.phase == 0,
            1.0,
            jnp.clip((height_frac - 0.55) / 0.45, 0.0, 1.0),
        )
        p_ang = r_cfg.ang_vel_penalty * balance_gate * jnp.sum(ang_vel**2)
        p_wheel = r_cfg.wheel_speed_penalty * (0.01 + 0.99 * balance_gate) * jnp.sum(wheel_sat**2)
        p_torque = r_cfg.torque_penalty * (0.03 + 0.97 * balance_gate) * jnp.sum(
            (applied_torque / self.cfg.actuator.max_brake_torque_nm) ** 2
        )
        p_rate = r_cfg.action_rate_penalty * (0.05 + 0.95 * balance_gate) * jnp.sum(
            (action - state.info["prev_action"]) ** 2
        )
        # Once upright near a corner, release mechanical snap brake and balance using smooth motor drive torque
        p_brake_upright = 0.40 * balance_gate * jnp.sum(brake_cmd**2)

        # Horizontal flywheel angular-momentum shaping while flat (safe norm avoids sqrt(0) issues)
        cross_wg = jnp.cross(wheel_vel / self.cfg.actuator.max_wheel_rad_s, gravity_body)
        horiz_wheel_sat = jnp.sqrt(jnp.sum(cross_wg**2) + 1e-8)
        r_spinup = jnp.where(
            (self.cfg.phase >= 1) & (height_frac < 0.15),
            0.25 * jnp.clip(horiz_wheel_sat / 0.45, 0.0, 1.0),
            0.0,
        )

        # Phase 2 locomotion reward: progress toward 2D target waypoint
        target_xy = state.info["target_xy"]
        prev_dist = jnp.linalg.norm(target_xy - prev_pos_xy)
        curr_dist = jnp.linalg.norm(target_xy - data.qpos[0:2])
        progress = prev_dist - curr_dist
        r_loco = jnp.where(
            self.cfg.phase >= 2,
            r_cfg.target_progress_weight * (progress / self.cfg.ctrl_dt)
            + jnp.where(curr_dist < 0.15, r_cfg.target_reach_bonus, 0.0),
            0.0,
        )

        reward = r_upright + r_height + r_stand + r_balance_bonus + r_spinup + r_loco - (
            p_ang + p_wheel + p_torque + p_rate + p_brake_upright
        )

        # Early termination only in Phase 0 if cube falls flat; Phase 1/2 allow recovery & jumping!
        fell_in_phase0 = (self.cfg.phase == 0) & (com_z < self.cfg.half_side_m + 0.015)
        nan_guard = (
            jnp.isnan(data.qpos).any()
            | jnp.isnan(data.qvel).any()
            | jnp.isinf(data.qpos).any()
            | jnp.isinf(data.qvel).any()
            | jnp.isnan(reward)
        )
        done = jnp.where(fell_in_phase0 | nan_guard, 1.0, 0.0)
        reward = jnp.nan_to_num(jnp.where(nan_guard, 0.0, reward), nan=0.0, posinf=0.0, neginf=0.0)
        safe_applied_torque = jnp.nan_to_num(applied_torque, nan=0.0, posinf=0.0, neginf=0.0)

        obs = self._get_obs_jax(
            data=data,
            rng_key=k_obs,
            gyro_bias=state.info["gyro_bias"],
            prev_torque=safe_applied_torque,
            prev_action=action,
            target_xy=target_xy,
        )

        new_info = {
            **state.info,
            "rng": rng,
            "step_count": step_count,
            "prev_torque": safe_applied_torque,
            "prev_action": action,
            "poke_force": poke_force,
        }
        new_metrics = {
            **state.metrics,
            "reward/upright": jnp.nan_to_num(jnp.where(nan_guard, 0.0, r_upright), nan=0.0),
            "reward/height": jnp.nan_to_num(jnp.where(nan_guard, 0.0, r_height), nan=0.0),
            "reward/locomotion": jnp.nan_to_num(jnp.where(nan_guard, 0.0, r_loco), nan=0.0),
            "hw/wheel_saturation_max": jnp.nan_to_num(jnp.where(nan_guard, 0.0, jnp.max(wheel_sat)), nan=0.0),
            "hw/tilt_deg": jnp.nan_to_num(jnp.where(nan_guard, 54.73, tilt_deg), nan=54.73),
        }
        return self._make_state(
            pipeline_state=data,
            obs=obs,
            reward=reward,
            done=done,
            metrics=new_metrics,
            info=new_info,
        )


def rollout_cube_cpu(
    cfg: CubeEnvConfig,
    policy_fn: Callable[[np.ndarray], np.ndarray],
    stage_label: str,
    num_steps: int = 400,
    seed: int = 0,
    target_xy: tuple[float, float] = (0.8, 0.4),
) -> tuple[Any, list[tuple[np.ndarray, np.ndarray, TelemetryFrame, np.ndarray]]]:
    """Run a deterministic CPU MuJoCo rollout with live telemetry for MP4 rendering."""
    import mujoco

    mj_model = mujoco.MjModel.from_xml_path(str(DEFAULT_XML_PATH))
    mj_model.opt.timestep = cfg.sim_dt
    mj_data = mujoco.MjData(mj_model)
    cube_body_id = int(mj_model.body("cube_body").id)

    rng = np.random.default_rng(seed)
    n_substeps = max(1, round(cfg.ctrl_dt / cfg.sim_dt))

    if cfg.phase == 0:
        mj_data.qpos[0:3] = [0.0, 0.0, cfg.corner_com_height_m + 0.002]
        mj_data.qpos[3:7] = CORNER_EQUILIBRIUM_QUAT
    else:
        mj_data.qpos[0:3] = [0.0, 0.0, cfg.half_side_m + 0.001]
        mj_data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(mj_model, mj_data)

    gyro_bias = rng.normal(0.0, cfg.imu.gyro_bias_std, size=3).astype(np.float32)
    prev_torque = np.zeros(3, dtype=np.float32)
    prev_action = np.zeros(ReactionWheelCubeEnv.ACTION_SIZE, dtype=np.float32)
    poke_force = np.zeros(3, dtype=np.float32)
    target_vec = np.array(target_xy if cfg.phase >= 2 else (0.0, 0.0), dtype=np.float32)

    trajectory: list[tuple[np.ndarray, np.ndarray, TelemetryFrame, np.ndarray]] = []
    rad_s_to_rpm = 60.0 / (2.0 * math.pi)

    for step in range(num_steps):
        quat = mj_data.qpos[3:7].astype(np.float32)
        gravity_body = _quat_rotate_inv_np(quat, np.array([0.0, 0.0, -1.0], dtype=np.float32))
        gyro_body = mj_data.qvel[3:6].astype(np.float32)
        wheel_vel = mj_data.qvel[6:9].astype(np.float32)

        noisy_g, noisy_gyro, noisy_wheel = add_imu_noise_np(
            rng, gravity_body, gyro_body, wheel_vel, gyro_bias, cfg.imu
        )
        target_delta_np = (
            np.clip(target_vec - mj_data.qpos[0:2].astype(np.float32), -3.0, 3.0)
            if cfg.phase >= 2
            else np.zeros(2, dtype=np.float32)
        )
        obs = np.concatenate(
            [
                noisy_g,
                noisy_gyro * 0.1,
                noisy_wheel / cfg.actuator.max_wheel_rad_s,
                prev_torque / cfg.actuator.max_brake_torque_nm,
                prev_action,
                target_delta_np,
                np.array([float(cfg.phase) / 2.0, float(cfg.phase >= 2)], dtype=np.float32),
            ]
        ).astype(np.float32)

        action = np.clip(np.asarray(policy_fn(obs), dtype=np.float32), -1.0, 1.0)
        drive_cmd = action[0:3]
        brake_cmd = np.clip((action[3:6] - 0.25) / 0.75, 0.0, 1.0)

        poke_force = (
            np.zeros(3, dtype=np.float32)
            if cfg.phase == 1
            else compute_poke_force_np(step, rng, poke_force, cfg.domain_rand.poke)
        )

        applied_torque = prev_torque
        for _ in range(n_substeps):
            applied_torque, _ = compute_wheel_torque(
                action_drive=drive_cmd,
                action_brake=brake_cmd,
                wheel_vel_rad_s=mj_data.qvel[6:9].astype(np.float32),
                prev_torque_nm=applied_torque,
                dt=cfg.sim_dt,
                cfg=cfg.actuator,
            )
            mj_data.ctrl[:] = applied_torque
            mj_data.xfrc_applied[cube_body_id, 0:3] = poke_force
            mujoco.mj_step(mj_model, mj_data)

        prev_torque = applied_torque
        prev_action = action

        align = _corner_alignment_np(gravity_body)
        tilt_deg = math.degrees(math.acos(float(np.clip(align, -1.0, 1.0))))
        dist_m = float(np.linalg.norm(target_vec - mj_data.qpos[0:2]))
        wheel_rpm = tuple(float(v * rad_s_to_rpm) for v in mj_data.qvel[6:9])

        telemetry = TelemetryFrame(
            step=step,
            sim_time_s=step * cfg.ctrl_dt,
            stage_label=stage_label,
            wheel_rpm=(wheel_rpm[0], wheel_rpm[1], wheel_rpm[2]),
            max_wheel_rpm=cfg.actuator.max_wheel_rpm,
            wheel_torque_nm=(float(applied_torque[0]), float(applied_torque[1]), float(applied_torque[2])),
            max_torque_nm=cfg.actuator.max_brake_torque_nm,
            brake_engagement=(float(brake_cmd[0]), float(brake_cmd[1]), float(brake_cmd[2])),
            tilt_deg=tilt_deg,
            cube_height_cm=float(mj_data.qpos[2] * 100.0),
            target_dist_m=dist_m,
            poke_force_n=(float(poke_force[0]), float(poke_force[1]), float(poke_force[2])),
            reward=float(math.exp(-6.0 * (1.0 - align))),
        )
        # Render at every 2nd control step for 50 FPS when ctrl_dt = 0.01s (100 Hz)
        if step % 2 == 0:
            trajectory.append(
                (
                    mj_data.qpos.copy(),
                    mj_data.qvel.copy(),
                    telemetry,
                    applied_torque.copy(),
                )
            )

    return mj_model, trajectory
