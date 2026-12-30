"""Realistic two-step stand-up: flat -> balance on an edge -> balance on a corner.

    python scripts/cube_real.py --out runs/cube_real          (GPU training)
    python scripts/cube_real_report.py --run runs/cube_real   (test, videos, replay)

Follows how ETH Zurich's Cubli really does it (Muehlebach & D'Andrea, ECC 2013, Fig. 2): spin one
wheel up slowly, brake it hard to pivot onto an edge, then brake two wheels to pivot onto a corner.
The motors are far too weak to tip the cube themselves, so only a proper brake jump can work.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import pickle
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from mechatronics_rl_lab.core.env_base import MJXEnvBase

ROOT = Path(__file__).resolve().parents[1]
XML = ROOT / "src/mechatronics_rl_lab/experiments/exp01_reaction_wheel_cube/assets/cube_real.xml"
RPM = math.pi / 30

HALF = 0.075  # m, half the cube side
SIM_DT, CTRL_DT = 0.005, 0.01
MOTOR_TORQUE = 0.20  # N m, short-time limit (33.5 mNm/A x 6 A); tipping the cube takes ~1.1 N m
NO_LOAD = 6700 * RPM
MAX_WHEEL = 4500 * RPM  # software speed limit
BRAKE_TORQUE = 5.0  # N m, impact-type brake: stops a full-speed wheel in about 40 ms
MOTOR_LAG, BRAKE_LAG = 0.005, 0.005  # s
WHEEL_INERTIA = 4.25e-4
SWITCH_TIME, EPISODE_TIME = 5.0, 12.0  # s: stand on an edge first, then go for the corner

NET = (256, 256, 128)
OBS, ACT = 16, 6
REWARD_SCALE = 0.1
METRICS = ("edge_ok", "corner_ok", "airborne", "wheel_rpm", "crashed")


def wheel_torque(xp, action, wheel, motor, brake, scale, dt):
    """Returns (torque on wheels, motor state, brake state). A brake can stop a wheel, never reverse it."""
    speed = xp.abs(wheel)
    room = xp.minimum(4 * (1 - speed / NO_LOAD), (MAX_WHEEL - speed) / (0.05 * MAX_WHEEL))
    limit = xp.where(action[:3] * wheel > 0, xp.clip(room, 0.0, 1.0), 1.0)
    cmd = xp.clip((action[3:] - 0.25) / 0.75, 0.0, 1.0)
    motor = motor + (1 - math.exp(-dt / MOTOR_LAG)) * (action[:3] * limit * (1 - cmd) - motor)
    brake = brake + (1 - math.exp(-dt / BRAKE_LAG)) * (cmd - brake)
    stop = xp.minimum(brake * BRAKE_TORQUE, 0.8 * WHEEL_INERTIA * speed / dt)
    return motor * MOTOR_TORQUE * scale - xp.sign(wheel) * stop, motor, brake


def body_up(xp, q):
    """World up in body coordinates."""
    w, x, y, z = q[0], q[1], q[2], q[3]
    return xp.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])


def tilts(xp, up):
    """Angle in degrees to the nearest edge stand and the nearest corner stand."""
    a = xp.abs(up)
    edge = (a.sum() - a.min()) / math.sqrt(2)
    corner = a.sum() / math.sqrt(3)
    to_deg = 180 / math.pi
    return xp.arccos(xp.clip(edge, -1, 0.9999999)) * to_deg, xp.arccos(xp.clip(corner, -1, 0.9999999)) * to_deg


def observe(xp, up, gyro, wheel, action, corner_goal):
    return xp.concatenate([up, gyro * 0.2, wheel / MAX_WHEEL, action, xp.reshape(corner_goal, (1,)) * 1.0])


def _quat(axis, angle):
    axis = axis / (jnp.linalg.norm(axis) + 1e-9)
    return jnp.concatenate([jnp.cos(angle / 2)[None], jnp.sin(angle / 2) * axis])


def _qmul(a, b):
    w, v, w2, v2 = a[0], a[1:], b[0], b[1:]
    return jnp.concatenate([(w * w2 - v @ v2)[None], w * v2 + w2 * v + jnp.cross(v, v2)])


class CubeRealEnv(MJXEnvBase):
    def __init__(self, practice: bool):
        super().__init__(XML, SIM_DT, CTRL_DT)
        self.practice = practice
        self.moments = jnp.asarray(np.load(Path(__file__).with_name("cube_real_moments.npz"))["moments"])

    observation_size = OBS
    action_size = ACT

    def reset(self, rng):
        from brax.envs.base import State
        from mujoco import mjx

        k = jax.random.split(rng, 16)
        u = lambda i, lo=0.0, hi=1.0, shape=(): jax.random.uniform(k[i], shape, minval=lo, maxval=hi)
        kind = jax.random.choice(
            k[0], 7, p=jnp.array([0.25, 0.0, 0.08, 0.0, 0.05, 0.07, 0.55] if self.practice else [1.0, 0, 0, 0, 0, 0, 0])
        )
        # 0 flat | 1 flat, one wheel spun up | 2 on edge | 3 on edge, two wheels up | 4 on edge, at rest | 5 corner | 6 a moment from the guide
        axis = jax.random.randint(k[1], (), 0, 3)
        signs = jnp.where(jax.random.bernoulli(k[2], 0.5, (3,)), 1.0, -1.0)
        edge_up = signs * (1 - jax.nn.one_hot(axis, 3)) / math.sqrt(2)
        up = jnp.where(kind < 2, jnp.array([0.0, 0.0, 1.0]),
                       jnp.where(kind < 5, edge_up, signs / math.sqrt(3)))
        rot = _quat(jnp.cross(up, jnp.array([0.0, 0.0, 1.0])) + jnp.array([1e-7, 0, 0]),
                    jnp.arccos(jnp.clip(up[2], -1, 1)))
        lean = _quat(jax.random.normal(k[3], (3,)) * jnp.array([1.0, 1.0, 0.0]),
                     u(4, 0, math.radians(8)) * (kind > 1))
        yaw = _quat(jnp.array([0.0, 0.0, 1.0]), u(5, -math.pi, math.pi))
        q = _qmul(yaw, _qmul(lean, rot))
        now_up = body_up(jnp, q)

        fast = u(6, 1500, 4300) * RPM
        horizontal = jax.nn.one_hot(jax.random.randint(k[7], (), 0, 2), 3) * signs
        tangent = jnp.cross(edge_up, jax.nn.one_hot(axis, 3)) * math.sqrt(2) * jnp.where(u(8) < 0.5, 1, -1)
        wheel = jnp.where(kind == 1, horizontal * fast,
                          jnp.where(kind == 3, tangent * fast * 0.75,
                                    jnp.where(kind > 1, u(9, -300, 300, (3,)) * RPM, 0.0)))
        rate = jnp.where(kind > 1, u(10, -0.5, 0.5, (3,)), 0.0)

        moment = self.moments[jax.random.randint(jax.random.fold_in(rng, 7), (), 0, self.moments.shape[0])]
        guided = kind == 6
        q = jnp.where(guided, _qmul(yaw, moment[1:5]), q)
        now_up = body_up(jnp, q)
        rate, wheel = jnp.where(guided, moment[5:8], rate), jnp.where(guided, moment[8:11], wheel)

        data = mjx.make_data(self._mjx_model)
        qpos = jnp.zeros(self._mj_model.nq).at[2].set(HALF * jnp.abs(now_up).sum() + 0.0005).at[3:7].set(q)
        qvel = jnp.zeros(self._mj_model.nv).at[3:6].set(rate).at[6:9].set(wheel)
        start = jnp.where(guided, moment[11], jnp.where(kind > 2, SWITCH_TIME, 0.0))
        data = mjx.forward(self._mjx_model, data.replace(qpos=qpos, qvel=qvel, time=start))
        rand = {
            "motor": u(11, 0.9, 1.1, (3,)),
            "bias": jax.random.normal(k[12], (3,)) * 0.01,
            "friction": u(13, 0.6, 1.0),
            "mass": u(14, 0.95, 1.05),
            "late": jax.random.bernoulli(k[15], 0.5),
        }
        zero3, zero6 = jnp.zeros(3), jnp.zeros(ACT)
        info = {"rng": rng, "rand": rand, "start": start, "motor": zero3, "brake": zero3, "action": zero6,
                "stored": jnp.zeros(()), "goal": start >= SWITCH_TIME}
        obs = observe(jnp, now_up, rate, wheel, zero6, start >= SWITCH_TIME)
        return State(data, obs, jnp.zeros(()), jnp.zeros(()), {m: jnp.zeros(()) for m in METRICS}, info)

    def step(self, state, action):
        from mujoco import mjx

        info, rand = state.info, state.info["rand"]
        d0 = state.pipeline_state
        fresh = d0.time <= info["start"] + 1e-4  # also true right after an automatic reset
        old = {k: jnp.where(fresh, 0.0, info[k]) for k in ("motor", "brake", "action")}
        rng, kn = jax.random.split(info["rng"])
        action = jnp.clip(jnp.nan_to_num(action), -1, 1)
        model = self._mjx_model.replace(
            geom_friction=self._mjx_model.geom_friction.at[:, 0].set(rand["friction"]),
            body_mass=self._mjx_model.body_mass * rand["mass"],
            body_inertia=self._mjx_model.body_inertia * rand["mass"],
        )

        def sub(carry, i):
            d, motor, brake = carry
            act = jnp.where(rand["late"] & (i == 0), old["action"], action)  # up to 5 ms of command delay
            trq, motor, brake = wheel_torque(jnp, act, d.qvel[6:9], motor, brake, rand["motor"], SIM_DT)
            return (mjx.step(model, d.replace(ctrl=trq)), motor, brake), None

        (d, motor, brake), _ = jax.lax.scan(sub, (d0, old["motor"], old["brake"]), jnp.arange(self.n_substeps))

        q = d.qpos[3:7] / (jnp.linalg.norm(d.qpos[3:7]) + 1e-9)
        up, gyro, wheel = body_up(jnp, q), d.qvel[3:6], d.qvel[6:9]
        low = d.qpos[2] - HALF * jnp.abs(up).sum()  # height of the lowest corner
        edge, corner = tilts(jnp, up)
        goal = d.time >= SWITCH_TIME - 1e-4
        tilt = jnp.where(goal, corner, edge)
        span = jnp.where(goal, 35.26, 45.0)
        spin = wheel / MAX_WHEEL
        rate2 = gyro @ gyro

        near = jnp.exp(-((tilt / 8) ** 2))
        # Credit for useful wheel speed, paid only while it is being built up, so spinning forever earns nothing
        along = jax.nn.one_hot(jnp.argmin(jnp.abs(up)), 3)
        useful = jnp.where(goal, jnp.linalg.norm(jnp.cross(spin * (1 - along), up)), jnp.abs(spin[:2]).max())
        stored = 8.0 * (tilt > 0.6 * span) * jnp.clip(useful / 0.85, 0, 1)
        same_goal = info["goal"] == goal
        build = jnp.where(fresh | ~same_goal, 0.0, 0.995 * stored - info["stored"])
        reward = (
            0.4 * jnp.clip(1 - tilt / span, 0, 1) ** 2
            + 1.0 * near
            + 1.0 * jnp.exp(-((tilt / 3) ** 2)) * jnp.exp(-0.5 * rate2)
            + build
            - near * (1.5 * spin @ spin + 0.2 * brake @ brake)
            - 0.01 * jnp.sum((action - old["action"]) ** 2)
            - 0.004 * jnp.sum(motor**2)
            - 1.5 * jnp.clip((low - 0.002) / 0.01, 0, 1)  # leaving the floor
            - 0.03 * jnp.clip(jnp.sqrt(rate2 + 1e-9) - 9, 0, 20) ** 2  # tumbling
            - 0.05 * (gyro @ up) ** 2  # twisting on the spot
        )
        finite = jnp.isfinite(d.qpos).all() & jnp.isfinite(d.qvel).all() & jnp.isfinite(reward)
        bad = ~finite | (low > 0.03) | (rate2 > 900)
        noise = jax.random.normal(kn, (9,))
        seen = up + noise[:3] * 0.008
        obs = observe(jnp, seen / (jnp.linalg.norm(seen) + 1e-9), gyro + rand["bias"] + noise[3:6] * 0.02,
                      wheel + noise[6:] * 0.5, action, goal)
        clean = lambda x: jnp.where(finite, jnp.nan_to_num(x), 0.0)
        metrics = {
            "edge_ok": clean((~goal & (edge < 5)) * 1.0),
            "corner_ok": clean((goal & (corner < 5)) * 1.0),
            "airborne": clean((low > 0.004) * 1.0),
            "wheel_rpm": clean(jnp.abs(wheel).max() / RPM),
            "crashed": bad * 1.0,
        }
        info = {**info, "rng": rng, "motor": clean(motor), "brake": clean(brake), "action": action,
                "stored": clean(stored), "goal": goal}
        return state.replace(pipeline_state=d, obs=jnp.clip(clean(obs), -10, 10),
                             reward=jnp.where(bad, -5.0, clean(reward)),
                             done=bad * 1.0, metrics={**state.metrics, **metrics}, info=info)


def rollout(policy, seconds=EPISODE_TIME, seed=0, dt=0.0005, switch=SWITCH_TIME):
    """Independent CPU check: fully implicit integrator, 10x finer steps, random parts and noise."""
    import mujoco

    rng = np.random.default_rng(seed)
    m = mujoco.MjModel.from_xml_path(str(XML))
    m.opt.timestep, m.opt.integrator = dt, mujoco.mjtIntegrator.mjINT_IMPLICIT
    m.opt.iterations, m.opt.ls_iterations = 50, 50
    m.geom_friction[:, 0] = rng.uniform(0.6, 1.0)
    scale = rng.uniform(0.95, 1.05)
    m.body_mass *= scale
    m.body_inertia *= scale
    mujoco.mj_setConst(m, mujoco.MjData(m))
    d = mujoco.MjData(m)
    yaw = rng.uniform(-np.pi, np.pi)
    d.qpos[:7] = [0, 0, HALF + 0.0005, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    strength, bias, late = rng.uniform(0.9, 1.1, 3), rng.normal(0, 0.01, 3), rng.integers(0, 2)
    motor, brake, action = np.zeros(3), np.zeros(3), np.zeros(ACT)
    n = round(CTRL_DT / dt)
    log = {k: [] for k in ("t", "qpos", "gyro", "wheel", "edge", "corner", "low", "motor", "brake")}
    for k in range(round(seconds / CTRL_DT)):
        up = body_up(np, d.qpos[3:7])
        seen = up + rng.normal(0, 0.008, 3)
        obs = observe(np, seen / np.linalg.norm(seen), d.qvel[3:6] + bias + rng.normal(0, 0.02, 3),
                      d.qvel[6:9] + rng.normal(0, 0.5, 3), action, np.array(d.time >= switch - 1e-6))
        new = np.clip(policy(obs), -1, 1)
        for i in range(n):
            act = action if late and i < n // 2 else new
            d.ctrl[:], motor, brake = wheel_torque(np, act, d.qvel[6:9], motor, brake, strength, dt)
            mujoco.mj_step(m, d)
        action = new
        up = body_up(np, d.qpos[3:7])
        edge, corner = tilts(np, up)
        row = (d.time, d.qpos.copy(), d.qvel[3:6].copy(), d.qvel[6:9] / RPM, edge, corner,
               d.qpos[2] - HALF * np.abs(up).sum(), motor.copy(), brake.copy())
        for key, value in zip(log, row, strict=True):
            log[key].append(value)
    return m, {k: np.array(v) for k, v in log.items()}


def warm_critic(params, envs, steps=1100, keep=700, rounds=4000):
    """Teach the critic what the starting policy is worth before PPO may change that policy.

    Without this a random critic gives random advice and the first updates destroy the head start.
    """
    import optax
    from brax.training.acme import running_statistics
    from brax.training.agents.ppo import networks

    env = CubeRealEnv(True)
    net = networks.make_ppo_networks(OBS, ACT, preprocess_observations_fn=running_statistics.normalize,
                                     policy_hidden_layer_sizes=NET, value_hidden_layer_sizes=NET)
    act = networks.make_inference_fn(net)((params[0], params[1]), deterministic=False)

    @jax.jit
    def play(key):
        k0, key = jax.random.split(key)
        first = jax.vmap(env.reset)(jax.random.split(k0, envs))

        def one(carry, k):
            state, alive = carry
            action, _ = act(state.obs, k)
            nxt = jax.vmap(env.step)(state, action)
            still = alive * (1 - nxt.done)
            hold = lambda a, b: jnp.where(still.reshape((-1,) + (1,) * (a.ndim - 1)) > 0, a, b)
            return (jax.tree_util.tree_map(hold, nxt, state), still), (state.obs, nxt.reward * alive, alive)

        return jax.lax.scan(one, (first, jnp.ones(envs)), jax.random.split(key, steps))[1]

    obs, rew, alive = play(jax.random.PRNGKey(5))
    _, back = jax.lax.scan(lambda g, x: (x + 0.995 * g,) * 2, jnp.zeros(envs), rew * REWARD_SCALE, reverse=True)
    obs, back, alive = (x[:keep].reshape((-1,) + x.shape[2:]) for x in (obs, back, alive))
    opt = optax.adam(optax.cosine_decay_schedule(1e-3, rounds))

    def loss(v, o, g, a):
        return (a * (net.value_network.apply(params[0], v, o) - g) ** 2).mean()

    @jax.jit
    def fit(v, st, key):
        i = jax.random.randint(key, (4096,), 0, len(back))
        now, g = jax.value_and_grad(loss)(v, obs[i], back[i], alive[i])
        d, st = opt.update(g, st)
        return optax.apply_updates(v, d), st, now

    v, st = params[2], opt.init(params[2])
    for k in jax.random.split(jax.random.PRNGKey(6), rounds):
        v, st, now = fit(v, st, k)
    print(f"[cube] critic ready: typical value {float(back.mean()):.1f} +- {float(back.std()):.1f}, error {float(now) ** 0.5:.1f}", flush=True)
    return params[0], params[1], v


def bake_scaling(params):
    """Fold the input scaling into the first layers and return a neutral scaler.

    Brax keeps re-estimating the scaling from new practice data. For a network trained elsewhere that
    shifts what every input means and wrecks it within a few updates, so resumed runs train without it.
    """
    from brax.training.acme import running_statistics, specs

    norm = params[0]
    mean, std = np.asarray(norm.mean), np.asarray(norm.std)

    def fold(net):
        layers = {k: dict(v) for k, v in net["params"].items()}
        w, b = np.asarray(layers["hidden_0"]["kernel"]), np.asarray(layers["hidden_0"]["bias"])
        layers["hidden_0"] = {"kernel": w / std[:, None], "bias": b - (mean / std) @ w}
        return {**net, "params": layers}

    return running_statistics.init_state(specs.Array((OBS,), jnp.float32)), fold(params[1]), fold(params[2])


class _Stop(Exception):
    pass


def train(a) -> None:
    from brax.training.agents.ppo import networks
    from brax.training.agents.ppo import train as ppo

    from mechatronics_rl_lab.training.ppo_trainer import _ensure_jax_flax_compat

    _ensure_jax_flax_compat()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0, log = time.time(), []
    steps = round(EPISODE_TIME / CTRL_DT)

    def progress(step, m):
        get = lambda k: float(m.get(f"eval/episode_{k}", 0.0))
        length = max(float(m.get("eval/avg_episode_length", steps)), 1.0)
        row = {
            "step": int(step), "minutes": round((time.time() - t0) / 60, 2), "reward": get("reward"),
            "edge_pct": 100 * get("edge_ok") / (SWITCH_TIME / CTRL_DT),
            "corner_pct": 100 * get("corner_ok") / (steps - SWITCH_TIME / CTRL_DT),
            "airborne_pct": 100 * get("airborne") / length, "wheel_rpm": get("wheel_rpm") / length,
            "crashed_pct": 100 * get("crashed"), "sps": float(m.get("training/sps", 0.0)),
        }
        log.append(row)
        (out / "log.json").write_text(json.dumps(log, indent=1))
        print("[cube] " + " | ".join(f"{k} {v:,.1f}" for k, v in row.items()), flush=True)

    def keep(step, _make, params):
        # on a resumed run Brax still updates this scaler without using it, so save the neutral one instead
        host = jax.tree_util.tree_map(np.asarray, (restore[0] if restore else params[0], params[1], params[2]))
        with (out / f"policy_{int(step):010d}.pkl").open("wb") as f:
            pickle.dump({"params": host[:2], "step": int(step)}, f)
        with (out / "resume.pkl").open("wb") as f:
            pickle.dump(host, f)
        if (time.time() - t0) / 60 > a.max_minutes:
            print("[cube] time limit", flush=True)
            raise _Stop

    restore = None
    if a.resume:
        with Path(a.resume).open("rb") as f:
            restore = pickle.load(f)
        if a.warm_critic:
            restore = warm_critic(restore, a.warm_critic)
        restore = bake_scaling(restore)
    try:
        ppo.train(
            environment=CubeRealEnv(True), eval_env=CubeRealEnv(False), num_timesteps=a.steps, num_evals=a.evals,
            num_eval_envs=a.eval_envs, deterministic_eval=True, episode_length=steps, num_envs=a.num_envs,
            unroll_length=20, batch_size=a.batch_size, num_minibatches=32, num_updates_per_batch=4,
            learning_rate=a.lr, entropy_cost=a.entropy, discounting=0.995, gae_lambda=0.95, reward_scaling=REWARD_SCALE,
            clipping_epsilon=a.clip, max_grad_norm=1.0, normalize_observations=restore is None, seed=a.seed,
            network_factory=functools.partial(networks.make_ppo_networks, policy_hidden_layer_sizes=NET,
                                              value_hidden_layer_sizes=NET),
            progress_fn=progress, policy_params_fn=keep, restore_params=restore,
        )
    except _Stop:
        pass
    print(f"[cube] DONE in {(time.time() - t0) / 60:.1f} min", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="runs/cube_real")
    p.add_argument("--steps", type=int, default=300_000_000)
    p.add_argument("--evals", type=int, default=41)
    p.add_argument("--eval-envs", type=int, default=128)
    p.add_argument("--num-envs", type=int, default=8192)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--entropy", type=float, default=3e-3)
    p.add_argument("--max-minutes", type=float, default=45)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--warm-critic", type=int, default=0, metavar="CUBES", help="with --resume: e.g. 2048")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", help="resume.pkl from an earlier run, or cube_real_start.pkl")
    train(p.parse_args())


if __name__ == "__main__":
    main()
