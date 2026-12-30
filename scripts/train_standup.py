"""Train the reaction-wheel cube to do one thing: jump from flat and stay standing on a corner.

GPU:    python scripts/train_standup.py --out runs/standup
Then:   python scripts/standup_report.py --run runs/standup   (independent test, videos, replay)

Uses the existing cube.xml, motor limits and IMU noise, but NOT its integrator: "implicitfast"
does not treat gyroscopic forces implicitly, so fast wheels (~1500 RPM up) add energy until it blows up.
Training uses RK4; the local check uses the fully implicit integrator at 1 kHz as an independent
test. Success means staying within
8 degrees of a perfect corner stand for the last 2 s of a 10 s episode that starts flat.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import pickle
import time
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from mechatronics_rl_lab.core.sensors import add_imu_noise_np
from mechatronics_rl_lab.experiments.exp01_reaction_wheel_cube.config import load_exp01_config
from mechatronics_rl_lab.experiments.exp01_reaction_wheel_cube.env import (
    DEFAULT_XML_PATH,
    ReactionWheelCubeEnv,
    _corner_alignment_jax,
    _quat_rotate_inv_jax,
    _quat_rotate_inv_np,
)

NET = (256, 256, 128)
STAND_DEG = 8.0
METRICS = ("standing", "tilt_deg", "wheel_sat", "crashed")
SIM_DT = 0.005  # RK4 step for training (2 per 100 Hz control step)
WHEEL_INERTIA = 5.0e-4  # wheel relative to the frame, kg m^2


def wheel_torque(xp, drive, brake, wheel, prev, scale, dt, act):
    """Motor (back-EMF limited) plus friction brake, with lag. A brake can stop a wheel, not reverse it."""
    emf = xp.where(drive * wheel > 0, xp.clip(1.0 - xp.abs(wheel) / act.max_wheel_rad_s, 0.0, 1.0), 1.0)
    motor = drive * act.max_motor_torque_nm * emf * scale
    target = (1.0 - brake) * motor - brake * act.max_brake_torque_nm * scale * xp.sign(wheel)
    torque = prev + (1.0 - math.exp(-dt / act.torque_time_constant_s)) * (target - prev)
    limit = act.max_motor_torque_nm + xp.where(
        torque * wheel < 0, 0.8 * WHEEL_INERTIA * xp.abs(wheel) / dt, 0.0
    )
    return xp.clip(torque, -limit, limit)


def stand_reward(tilt_deg, ang_vel, wheel_sat, brake, action, prev_action, horiz_spin):
    """Edge rest (35 deg) earns ~0.3/step; a calm corner stand earns ~7/step."""
    flat = 1.0 / jnp.sqrt(3.0)
    progress = jnp.clip((jnp.cos(jnp.deg2rad(tilt_deg)) - flat) / (1.0 - flat), 0.0, 1.0)
    near = jnp.exp(-((tilt_deg / 12.0) ** 2))
    calm = jnp.exp(-((tilt_deg / 4.0) ** 2)) * jnp.exp(-0.1 * jnp.sum(ang_vel**2))
    spin_up = jnp.where(tilt_deg > 50.0, 0.1 * jnp.clip(horiz_spin / 0.5, 0.0, 1.0), 0.0)
    cost = near * (
        0.5 * jnp.sum(wheel_sat**2)
        + 0.02 * jnp.sum((action - prev_action) ** 2)
        + 0.3 * jnp.sum(brake**2)
    )
    return progress**2 + 2.0 * near + 4.0 * calm + spin_up - cost


class StandUpEnv(ReactionWheelCubeEnv):
    """Stand-up task. `practice=True` mixes in starts near the corner; eval always starts flat."""

    def __init__(self, cfg, practice: bool) -> None:
        import mujoco
        from mujoco import mjx

        super().__init__(
            replace(cfg, phase=1, sim_dt=SIM_DT, mixed_corner_init_prob=0.5 if practice else 0.0)
        )
        self._mj_model.opt.integrator = mujoco.mjtIntegrator.mjINT_RK4
        self._mjx_model = mjx.put_model(self._mj_model)

    def reset(self, rng):
        state = super().reset(rng)
        return state.replace(metrics={k: jnp.zeros(()) for k in METRICS})

    def step(self, state, action):
        from mujoco import mjx

        rng, k_obs = jax.random.split(state.info["rng"])
        action = jnp.clip(jnp.nan_to_num(action), -1.0, 1.0)
        brake = jnp.clip((action[3:6] - 0.25) / 0.75, 0.0, 1.0)

        def substep(carry, _):
            d, trq = carry
            trq = wheel_torque(
                jnp, action[:3], brake, d.qvel[6:9], trq, state.info["motor_scale"],
                self.cfg.sim_dt, self.cfg.actuator,
            )
            return (mjx.step(self._mjx_model, d.replace(ctrl=trq)), trq), None

        (data, torque), _ = jax.lax.scan(
            substep, (state.pipeline_state, state.info["prev_torque"]), None, length=self.n_substeps
        )

        quat = data.qpos[3:7] / (jnp.linalg.norm(data.qpos[3:7]) + 1e-8)
        gravity = _quat_rotate_inv_jax(quat, jnp.array([0.0, 0.0, -1.0]))
        tilt = jnp.rad2deg(jnp.arccos(jnp.clip(_corner_alignment_jax(gravity), -0.999999, 0.999999)))
        wheel = data.qvel[6:9] / self.cfg.actuator.max_wheel_rad_s
        horiz = jnp.sqrt(jnp.sum(jnp.cross(wheel, gravity) ** 2) + 1e-8)
        reward = stand_reward(
            tilt, data.qvel[3:6], wheel, brake, action, state.info["prev_action"], horiz
        )

        bad = ~(jnp.isfinite(data.qpos).all() & jnp.isfinite(data.qvel).all() & jnp.isfinite(reward))
        bad = bad | (jnp.abs(data.qvel[3:6]).max() > 100.0)
        reward = jnp.where(bad, 0.0, jnp.nan_to_num(reward))
        torque = jnp.where(bad, 0.0, jnp.nan_to_num(torque))
        prev_action = jnp.where(bad, 0.0, action)
        obs = self._get_obs_jax(
            data, k_obs, state.info["gyro_bias"], torque, prev_action, state.info["target_xy"]
        )
        info = {
            **state.info,
            "rng": rng,
            "step_count": state.info["step_count"] + 1,
            "prev_torque": torque,
            "prev_action": prev_action,
        }
        metrics = {
            **state.metrics,
            "standing": jnp.where(bad, 0.0, (tilt < STAND_DEG).astype(jnp.float32)),
            "tilt_deg": jnp.where(bad, 54.7, jnp.nan_to_num(tilt, nan=54.7)),
            "crashed": bad.astype(jnp.float32),
            "wheel_sat": jnp.where(bad, 0.0, jnp.nan_to_num(jnp.abs(wheel).max())),
        }
        return state.replace(
            pipeline_state=data, obs=obs, reward=reward, done=bad.astype(jnp.float32),
            metrics=metrics, info=info,
        )


def save_policy(path: Path, params, step: int) -> None:
    host = jax.tree_util.tree_map(np.asarray, (params[0], params[1]))
    with path.open("wb") as f:
        pickle.dump({"params": host, "step": int(step)}, f)


class _Stop(Exception):
    pass


def train(args) -> None:
    from mechatronics_rl_lab.training.ppo_trainer import _ensure_jax_flax_compat

    _ensure_jax_flax_compat()
    from brax.training.agents.ppo import networks as ppo_networks
    from brax.training.agents.ppo import train as ppo

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_exp01_config(args.config)[0]
    t0 = time.time()
    log: list[dict] = []
    print(f"[standup] device={jax.devices()[0].device_kind} envs={args.num_envs}", flush=True)

    def progress(step, m):
        row = {
            "step": int(step),
            "minutes": round((time.time() - t0) / 60, 2),
            "reward": float(m.get("eval/episode_reward", 0.0)),
            "standing_pct": float(m.get("eval/episode_standing", 0.0)) / 10.0,
            "mean_tilt": float(m.get("eval/episode_tilt_deg", 0.0))
            / max(float(m.get("eval/avg_episode_length", 1000.0)), 1.0),
            "crashed_pct": 100.0 * float(m.get("eval/episode_crashed", 0.0)),
            "sps": float(m.get("training/sps", 0.0)),
        }
        log.append(row)
        (out / "log.json").write_text(json.dumps(log, indent=1))
        print(
            f"[standup] {row['minutes']:5.1f} min | {step / 1e6:6.1f}M steps | "
            f"standing {row['standing_pct']:5.1f}% of the time | tilt {row['mean_tilt']:4.1f} deg | "
            f"reward {row['reward']:7.0f} | sim crashes {row['crashed_pct']:.0f}% | {row['sps']:,.0f} steps/s", flush=True,
        )

    def on_params(step, _make_policy, params):
        # Brax calls progress_fn and this callback in version-dependent order, so stopping
        # looks at whatever has been logged by now; at worst it runs one extra round.
        save_policy(out / f"policy_{int(step):010d}.pkl", params, step)
        good = len(log) >= 2 and min(r["standing_pct"] for r in log[-2:]) >= args.target_pct
        if good or (time.time() - t0) / 60 > args.max_minutes:
            print(f"[standup] stopping: {'target reached' if good else 'time limit'}", flush=True)
            raise _Stop

    try:
        ppo.train(
            environment=StandUpEnv(cfg, practice=True),
            eval_env=StandUpEnv(cfg, practice=False),
            num_timesteps=args.steps,
            num_evals=args.evals,
            num_eval_envs=args.eval_envs,
            deterministic_eval=True,
            episode_length=1000,
            num_envs=args.num_envs,
            unroll_length=20,
            batch_size=args.batch_size,
            num_minibatches=32,
            num_updates_per_batch=4,
            learning_rate=3e-4,
            entropy_cost=3e-3,
            discounting=0.99,
            gae_lambda=0.95,
            reward_scaling=0.1,
            clipping_epsilon=0.2,
            max_grad_norm=1.0,
            normalize_observations=True,
            seed=args.seed,
            network_factory=functools.partial(
                ppo_networks.make_ppo_networks,
                policy_hidden_layer_sizes=NET, value_hidden_layer_sizes=NET,
            ),
            progress_fn=progress,
            policy_params_fn=on_params,
        )
    except _Stop:
        pass
    print(f"[standup] DONE in {(time.time() - t0) / 60:.1f} min", flush=True)


def rollout(cfg, policy, label, steps, seed, dt=0.001, start=None):
    """Independent CPU rollout: fully implicit integrator, 5x finer steps, random yaw and motors."""
    import mujoco

    from mechatronics_rl_lab.visualization.overlays import TelemetryFrame

    model = mujoco.MjModel.from_xml_path(str(DEFAULT_XML_PATH))
    model.opt.timestep, model.opt.integrator = dt, mujoco.mjtIntegrator.mjINT_IMPLICIT
    d = mujoco.MjData(model)
    rng = np.random.default_rng(seed)
    yaw = rng.uniform(-np.pi, np.pi)
    d.qpos[:3] = [0, 0, cfg.half_side_m + 0.001]
    d.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    if start is not None:
        d.qpos[:7] = start
    scale = rng.uniform(cfg.domain_rand.motor_strength_min, cfg.domain_rand.motor_strength_max, 3)
    bias = rng.normal(0.0, cfg.imu.gyro_bias_std, 3)
    act, torque, prev = cfg.actuator, np.zeros(3), np.zeros(6)
    traj = []
    for k in range(steps):
        up = _quat_rotate_inv_np(d.qpos[3:7], np.array([0.0, 0.0, -1.0]))
        g, gyro, enc = add_imu_noise_np(rng, up, d.qvel[3:6], d.qvel[6:9], bias, cfg.imu)
        obs = np.concatenate([
            g, gyro * 0.1, enc / act.max_wheel_rad_s, torque / act.max_brake_torque_nm, prev,
            np.zeros(2), [0.5, 0.0],
        ]).astype(np.float32)
        action = np.clip(policy(np.clip(obs, -10, 10)), -1, 1)
        brake = np.clip((action[3:6] - 0.25) / 0.75, 0, 1)
        for _ in range(round(cfg.ctrl_dt / dt)):
            torque = wheel_torque(np, action[:3], brake, d.qvel[6:9], torque, scale, dt, act)
            d.ctrl[:] = torque
            mujoco.mj_step(model, d)
        prev = action
        up = _quat_rotate_inv_np(d.qpos[3:7], np.array([0.0, 0.0, -1.0]))
        align = float(np.abs(up).sum() / math.sqrt(3))
        tilt = math.degrees(math.acos(min(1.0, align)))
        if k % 2 == 0:
            frame = TelemetryFrame(
                step=k, sim_time_s=k * cfg.ctrl_dt, stage_label=label,
                wheel_rpm=tuple(float(v) * 30 / math.pi for v in d.qvel[6:9]),
                max_wheel_rpm=act.max_wheel_rpm,
                wheel_torque_nm=tuple(map(float, torque)), max_torque_nm=act.max_brake_torque_nm,
                brake_engagement=tuple(map(float, brake)), tilt_deg=tilt,
                cube_height_cm=float(d.qpos[2] * 100), target_dist_m=0.0,
                poke_force_n=(0.0, 0.0, 0.0), reward=math.exp(-6 * (1 - align)),
            )
            traj.append((d.qpos.copy(), d.qvel.copy(), frame, torque.copy()))
    return model, traj


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="runs/standup")
    p.add_argument("--config", default="configs/exp01_reaction_wheel_cube.yaml")
    p.add_argument("--num-envs", type=int, default=8192)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--steps", type=int, default=100_000_000)
    p.add_argument("--evals", type=int, default=41, help="snapshots saved, evenly spaced")
    p.add_argument("--eval-envs", type=int, default=128)
    p.add_argument("--max-minutes", type=float, default=30.0)
    p.add_argument("--target-pct", type=float, default=200.0, help="stop early at this standing %%")
    p.add_argument("--seed", type=int, default=0)
    train(p.parse_args())


if __name__ == "__main__":
    main()
