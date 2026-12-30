"""Train one policy that holds position in wind and keeps flying when a motor dies.

    python larc_quadcopter/train.py --out runs/larc

It is never told that a motor failed, or which one. It has to notice from its own gyro and commands.
"""

from __future__ import annotations

import argparse
import functools
import json
import pickle
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from brax.envs.base import Env, State

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1] / "src")]
import sim

NET = (128, 128)
EPISODE = 1500  # 15 s
SUB = 2  # physics steps per command
METRICS = ("near_ok", "near_fail", "time_ok", "time_fail", "crashed", "spin_fail")


class QuadEnv(Env):
    def __init__(self, p, max_wind=10.0, always_fail=False, height_bonus=1.0):
        self.height_bonus = height_bonus
        self.p, self.max_wind, self.always_fail = p, max_wind, always_fail
        self.base = jax.tree_util.tree_map(jnp.asarray, sim.nominal(p))

    action_size = 4
    backend = "jax"

    @property
    def observation_size(self):
        return {"state": (sim.OBS,), "privileged_state": (sim.OBS + 25,)}

    def reset(self, rng):
        k = iter(jax.random.split(rng, 40))
        u = lambda lo, hi, shape=(): jax.random.uniform(next(k), shape, minval=lo, maxval=hi)
        c, b = {}, self.base
        c["mass"] = b["mass"] * u(0.92, 1.08)
        c["inertia"] = b["inertia"] * u(0.85, 1.15, (3,))
        c["kf"] = b["kf"] * u(0.90, 1.08) * u(0.95, 1.05, (4,))  # battery sag, then motor differences
        c["kq"] = b["kq"] * u(0.8, 1.2)
        c["com"] = u(-0.006, 0.006, (3,))
        c["lag_up"], c["lag_down"] = b["lag_up"] * u(0.6, 1.6), b["lag_down"] * u(0.6, 1.6)
        c["rotor_drag"], c["body_drag"] = b["rotor_drag"] * u(0.5, 1.6), b["body_drag"] * u(0.5, 1.6)
        c["yaw_drag"] = b["yaw_drag"] * u(0.4, 2.5)

        roll = u(0, 1)
        full, partial = roll < 0.65, (roll >= 0.65) & (roll < 0.80)  # the other 20% stay healthy
        if self.always_fail:
            full, partial = jnp.array(True), jnp.array(False)
        which = jax.nn.one_hot(jax.random.randint(next(k), (), 0, 4), 4)
        left = jnp.where(full, 0.0, jnp.where(partial, u(0.2, 0.8), 1.0))
        early = (u(0, 1) < 0.35) & ~jnp.array(self.always_fail)
        fail_step = jnp.where(early, 0, jax.random.randint(next(k), (), 100, 700))

        lean = jax.random.normal(next(k), (3,)) * jnp.array([0.25, 0.25, 0.0])
        yaw = u(-jnp.pi, jnp.pi)
        half = jnp.sqrt(lean @ lean + 1e-9) / 2
        qa = jnp.concatenate([jnp.cos(half)[None], jnp.sin(half) * lean / (2 * half)])
        cy, sy = jnp.cos(yaw / 2), jnp.sin(yaw / 2)
        q = jnp.array([cy * qa[0] - sy * qa[3], cy * qa[1] - sy * qa[2], cy * qa[2] + sy * qa[1], cy * qa[3] + sy * qa[0]])
        spinning = early & full & (u(0, 1) < 0.6)
        turn = jnp.where(spinning, u(0, 22) * (sim.SPIN @ which) * 1.0, u(-1, 1))
        s = {
            "pos": u(-1.0, 1.0, (3,)), "vel": u(-1.0, 1.0, (3,)), "quat": q,
            "omega": jnp.concatenate([u(-1.5, 1.5, (2,)), turn[None]]),
            "speed": self.p["rated_speed_rads"] * jnp.sqrt(u(0.2, 0.6, (4,))),
        }
        angle, wind = u(-jnp.pi, jnp.pi), u(0, self.max_wind)
        descend = u(0, 1) < 0.35
        info = {
            "rng": next(k), "c": c, "which": which, "left": left, "fail_step": fail_step,
            "mean": wind * jnp.array([jnp.cos(angle), jnp.sin(angle), 0.0]), "level": u(0.1, 0.3) * wind,
            "gust": jnp.zeros(3), "goal_v": jnp.array([0, 0, -1.0]) * jnp.where(descend, u(0.3, 1.0), 0.0),
            "late": u(0, 1), "bias": jax.random.normal(next(k), (3,)) * 0.02, "drift": jnp.zeros(3),
            "start": s, "last": jnp.zeros(4), "past": jnp.zeros(7 * sim.LOOKBACK), "t": jnp.zeros((), jnp.int32),
        }
        obs = self._see(info, s, info["last"], info["past"], jnp.where(fail_step == 0, left, 1.0), next(k))
        return State(s, obs, jnp.zeros(()), jnp.zeros(()), {m: jnp.zeros(()) for m in METRICS}, info)

    def _see(self, info, s, last, past, left, key):
        n = jax.random.normal(key, (12,))
        rot = sim.matrix(jnp, s["quat"])
        heading = jnp.arctan2(rot[1, 0], rot[0, 0])
        err, verr = -s["pos"], s["vel"] - info["goal_v"]
        limit = self.p["gyro_limit_rads"]
        gyro = jnp.clip(s["omega"] + info["bias"] + n[:3] * 0.05, -limit, limit)
        # about 1.5 degrees of attitude error
        tip = n[3:6] * 0.025
        seen_rot = rot + jnp.stack([sim.cross(jnp, tip, rot[:, i]) for i in range(3)], axis=1)
        state = sim.frame(jnp, err + info["drift"] + n[6:9] * 0.01, verr + n[9:12] * 0.05, seen_rot, gyro, heading,
                          last, past)
        c, b = info["c"], self.base
        true = sim.frame(jnp, err, verr, rot, s["omega"], heading, last, past)
        extra = jnp.concatenate([
            1 - (1 - left) * info["which"], s["speed"] / self.p["rated_speed_rads"],
            rot.T @ (info["mean"] + info["gust"]) * 0.1, rot.T @ info["goal_v"], err * 0.2,
            jnp.array([c["mass"] / b["mass"], c["kf"].mean() / b["kf"].mean(), c["kq"] / b["kq"], c["lag_up"] / b["lag_up"],
                       c["rotor_drag"] / b["rotor_drag"], c["yaw_drag"] / b["yaw_drag"], info["late"], info["t"] / EPISODE]),
        ])
        return {"state": jnp.clip(state, -10, 10), "privileged_state": jnp.clip(jnp.concatenate([true, extra]), -10, 10)}

    def step(self, state, action):
        info, s = state.info, state.pipeline_state
        # brax restores the start state after a crash but not our info, so restart it here
        fresh = (s["pos"] == info["start"]["pos"]).all()
        t = jnp.where(fresh, 0, info["t"])
        last = jnp.where(fresh, 0.0, info["last"])
        past = jnp.where(fresh, 0.0, info["past"])
        rng, k1, k2, k3 = jax.random.split(info["rng"], 4)
        action = jnp.clip(jnp.nan_to_num(action), -1, 1)

        left = jnp.where(t >= info["fail_step"], info["left"], 1.0)
        c = {**info["c"], "health": 1 - (1 - left) * info["which"]}
        keep = jnp.exp(-jnp.maximum(jnp.linalg.norm(info["mean"]), 0.5) / jnp.array([15.0, 15.0, 5.0]) * sim.CTRL_DT)
        gust = keep * info["gust"] + jnp.sqrt(1 - keep**2) * info["level"] * jax.random.normal(k1, (3,))
        shake = jax.random.normal(k2, (3,)) * 0.004 * jnp.linalg.norm(info["mean"] + gust)
        old_goal, goal = sim.target_speed(jnp, self.p, last), sim.target_speed(jnp, self.p, action)
        for i in range(SUB):  # each drone gets 0 to 10 ms of extra delay
            use = jnp.where(info["late"] * SUB > i + 0.5, old_goal, goal)
            s = sim.step(jnp, self.p, c, s, use, info["mean"] + gust, shake, sim.CTRL_DT / SUB)
        s = {**s, "pos": s["pos"] - info["goal_v"] * sim.CTRL_DT}  # position is relative to the goal

        rot = sim.matrix(jnp, s["quat"])
        dist, om = jnp.sqrt(s["pos"] @ s["pos"] + 1e-9), s["omega"]
        verr = s["vel"] - info["goal_v"]
        healthy = left > 0.85
        heading = jnp.arctan2(rot[1, 0], rot[0, 0])
        reward = (
            0.6 * jnp.exp(-((dist / 0.3) ** 2)) + 0.6 * jnp.exp(-((dist / 1.2) ** 2)) + 0.4 * (1 - jnp.clip(dist / 8, 0, 1))
            + 0.3 * jnp.exp(-(verr @ verr))
            + 0.2 * rot[2, 2]
            # keeping height matters most; paid as a bonus, because a penalty made early crashes look cheap
            + self.height_bonus * jnp.exp(-jnp.clip(-s["pos"][2] - 0.1, 0, 10) / 0.7)
            + jnp.where(healthy, 0.3 * jnp.exp(-((heading / 0.4) ** 2)) - 0.03 * jnp.abs(om[2]).clip(0, 10), 0.15)
            - 0.01 * jnp.clip(om[0] ** 2 + om[1] ** 2, 0, 50)
            - 0.05 * jnp.sum((action - last) ** 2)
        )
        finite = jnp.isfinite(dist) & jnp.isfinite(om).all() & jnp.isfinite(s["vel"]).all()
        crash = ~finite | (dist > 8) | (jnp.linalg.norm(verr) > 15) | (rot[2, 2] < -0.3) | (jnp.abs(om[2]) > 45)
        s = jax.tree_util.tree_map(lambda a, b: jnp.where(finite, a, b), s, info["start"])
        past = sim.next_history(jnp, past, state.obs["state"][9:12] * 10, action)
        drift = 0.999 * info["drift"] + 0.0015 * jax.random.normal(k3, (3,))  # slow position-estimate wander
        info = {**info, "rng": rng, "gust": gust, "drift": drift, "last": action, "past": past, "t": t + 1}
        rng2 = jax.random.fold_in(k3, 1)
        obs = self._see(info, s, action, past, left, rng2)
        failed = left < 0.05
        metrics = {
            "time_ok": healthy * 1.0, "time_fail": failed * 1.0,
            "near_ok": (healthy & (dist < 0.5)) * 1.0, "near_fail": (failed & (dist < 1.0)) * 1.0,
            "crashed": crash * 1.0, "spin_fail": jnp.where(failed, jnp.abs(s["omega"][2]), 0.0),
        }
        return state.replace(pipeline_state=s, obs=obs, reward=jnp.where(crash, -40.0, jnp.nan_to_num(reward)),
                             done=crash * 1.0, metrics={**state.metrics, **metrics}, info=info)


class _Stop(Exception):
    pass


def train(a):
    from brax.training.agents.ppo import networks
    from brax.training.agents.ppo import train as ppo

    from mechatronics_rl_lab.training.ppo_trainer import _ensure_jax_flax_compat

    _ensure_jax_flax_compat()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    p = sim.load(a.drone)
    print(f"[larc] {jax.devices()[0].device_kind} | thrust-to-weight {4 * p['max_thrust_n'] / p['mass_kg'] / sim.G:.2f}", flush=True)
    t0, log = time.time(), []

    def progress(step, m):
        g = lambda k: float(m.get(f"eval/episode_{k}", 0.0))
        row = {
            "step": int(step), "minutes": round((time.time() - t0) / 60, 2), "reward": g("reward"),
            "survive_pct": 100 * (1 - min(g("crashed"), 1)),
            "healthy_within_0.5m_pct": 100 * g("near_ok") / max(g("time_ok"), 1),
            "one_dead_within_1m_pct": 100 * g("near_fail") / max(g("time_fail"), 1),
            "one_dead_spin_rads": g("spin_fail") / max(g("time_fail"), 1), "sps": float(m.get("training/sps", 0)),
        }
        log.append(row)
        (out / "log.json").write_text(json.dumps(log, indent=1))
        print("[larc] " + " | ".join(f"{k} {v:,.1f}" for k, v in row.items()), flush=True)

    def keep(step, _make, params):
        host = jax.tree_util.tree_map(np.asarray, params)
        norm = host[0]
        layers = host[1]["params"]
        names = sorted(layers, key=lambda n: int(n.split("_")[1]))
        plain = {"mean": norm.mean["state"], "std": norm.std["state"]}
        for i, n in enumerate(names):
            plain[f"w{i}"], plain[f"b{i}"] = layers[n]["kernel"], layers[n]["bias"]
        np.savez_compressed(out / f"policy_{int(step):010d}.npz", step=int(step), **plain)
        with (out / "resume.pkl").open("wb") as f:
            pickle.dump(tuple(host), f)
        if (time.time() - t0) / 60 > a.max_minutes:
            print("[larc] time limit", flush=True)
            raise _Stop

    restore = None
    if a.resume:
        with Path(a.resume).open("rb") as f:
            restore = pickle.load(f)
    try:
        ppo.train(
            environment=QuadEnv(p, a.max_wind, height_bonus=a.height_bonus), eval_env=QuadEnv(p, 8.0, True, a.height_bonus), num_timesteps=a.steps,
            num_evals=a.evals, num_eval_envs=256, deterministic_eval=True, episode_length=EPISODE, num_envs=a.num_envs,
            unroll_length=32, batch_size=a.batch_size, num_minibatches=16, num_updates_per_batch=4, learning_rate=a.lr,
            entropy_cost=a.entropy, discounting=0.99, gae_lambda=0.95, reward_scaling=0.2, clipping_epsilon=0.2,
            max_grad_norm=1.0, normalize_observations=True, seed=a.seed,
            network_factory=functools.partial(
                networks.make_ppo_networks, policy_hidden_layer_sizes=NET, value_hidden_layer_sizes=(256, 256),
                policy_obs_key="state", value_obs_key="privileged_state"),
            progress_fn=progress, policy_params_fn=keep, restore_params=restore,
        )
    except _Stop:
        pass
    print(f"[larc] DONE in {(time.time() - t0) / 60:.1f} min", flush=True)


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--out", default="runs/larc")
    a.add_argument("--drone", default=str(Path(__file__).with_name("drone.yaml")))
    a.add_argument("--steps", type=int, default=3_000_000_000)
    a.add_argument("--evals", type=int, default=31)
    a.add_argument("--num-envs", type=int, default=8192)
    a.add_argument("--batch-size", type=int, default=512)
    a.add_argument("--lr", type=float, default=3e-4)
    a.add_argument("--entropy", type=float, default=2e-3)
    a.add_argument("--max-wind", type=float, default=10.0)
    a.add_argument("--max-minutes", type=float, default=40)
    a.add_argument("--lookback", type=int, default=sim.LOOKBACK, help="past steps the policy can see")
    a.add_argument("--height-bonus", type=float, default=1.0)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--resume")
    a = a.parse_args()
    sim.LOOKBACK, sim.OBS = a.lookback, 18 + 7 * a.lookback
    train(a)


if __name__ == "__main__":
    main()
