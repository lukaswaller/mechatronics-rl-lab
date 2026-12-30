"""Test a drone policy in a second, independent simulator (MuJoCo with real spinning rotor bodies).

    python larc_quadcopter/evaluate.py --run runs/larc            full test grid, chart, summary
    python larc_quadcopter/evaluate.py --run runs/larc --video    also renders the videos

Pass marks (see PLAN.md): healthy, stays within 1 m; one motor dead, stays within 2 m of the target after
a 3 s recovery, never loses more than 3 m of height, never flips.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import sim

HERE = Path(__file__).parent


def model_xml(p):
    rotors = "".join(
        f'''<body name="r{i}" pos="{p['arms'][i][0]} {p['arms'][i][1]} 0.03">
        <joint name="j{i}" type="hinge" axis="0 0 1"/>
        <inertial pos="0 0 0" mass="0.001" diaginertia="{p['rotor_inertia_kgm2'] / 2} {p['rotor_inertia_kgm2'] / 2} {p['rotor_inertia_kgm2']}"/>
        <geom name="prop{i}" type="box" size="0.127 0.011 0.002" rgba="{'0.95 0.45 0.15' if i in (0, 2) else '0.2 0.22 0.25'} 1" contype="0" conaffinity="0" mass="0"/>
        <geom name="disc{i}" type="cylinder" size="0.127 0.001" rgba="0.5 0.55 0.6 0.25" contype="0" conaffinity="0" mass="0"/>
      </body>''' for i in range(4))
    arms = "".join(f'<geom type="capsule" fromto="0 0 0 {a[0]} {a[1]} 0" size="0.009" rgba="0.18 0.2 0.23 1" contype="0" conaffinity="0" mass="0"/>'
                   f'<geom type="cylinder" pos="{a[0]} {a[1]} 0.012" size="0.016 0.016" rgba="0.3 0.32 0.35 1" contype="0" conaffinity="0" mass="0"/>'
                   for a in p["arms"])
    ix, iy, iz = p["inertia"]
    return f'''<mujoco><compiler angle="radian"/><option timestep="0.001" integrator="implicit" gravity="0 0 -9.81"/>
  <visual><headlight diffuse="0.6 0.6 0.6" ambient="0.4 0.4 0.4"/><global offwidth="1280" offheight="960"/></visual>
  <asset><texture type="skybox" builtin="gradient" rgb1="0.80 0.88 0.96" rgb2="0.55 0.68 0.82" width="256" height="256"/>
  <texture name="g" type="2d" builtin="checker" rgb1="0.62 0.68 0.62" rgb2="0.68 0.74 0.68" width="256" height="256"/>
  <material name="g" texture="g" texrepeat="20 20" texuniform="true"/></asset>
  <worldbody><light directional="true" pos="0 0 12" dir="0.2 0.2 -1" diffuse="0.6 0.6 0.6" castshadow="true"/>
  <geom type="plane" size="60 60 0.1" material="g" contype="0" conaffinity="0"/>
  <site name="goal" type="sphere" size="0.05" pos="0 0 5" rgba="0.1 0.6 0.3 0.6"/>
  <body name="quad" pos="0 0 5"><freejoint/>
    <inertial pos="0 0 0" mass="{p['mass_kg'] - 0.004}" diaginertia="{ix} {iy} {iz - 0 * iz}"/>
    <geom type="box" size="0.07 0.055 0.022" rgba="0.12 0.14 0.17 1" contype="0" conaffinity="0" mass="0"/>
    <geom type="box" size="0.03 0.012 0.012" pos="0.075 0 0.012" rgba="0.95 0.45 0.15 1" contype="0" conaffinity="0" mass="0"/>
    {arms}{rotors}</body></worldbody></mujoco>'''


class NetPolicy:
    def __init__(self, path):
        z = np.load(path)
        self.step = int(z["step"])
        self.mean, self.std = z["mean"], z["std"]
        self.lookback = (len(self.mean) - 18) // 7
        n = sum(k.startswith("w") for k in z.files)
        self.layers = [(z[f"w{i}"], z[f"b{i}"]) for i in range(n)]

    def reset(self):
        pass

    def __call__(self, obs, _truth):
        x = (np.clip(obs, -10, 10) - self.mean) / self.std
        for i, (w, b) in enumerate(self.layers):
            x = x @ w + b
            if i < len(self.layers) - 1:
                x = x / (1 + np.exp(-np.clip(x, -60, 60)))
        return np.tanh(x[: len(x) // 2])


class PidPolicy:
    """Normal cascaded flight controller, like a stock autopilot: assumes all four motors work."""

    lookback = sim.LOOKBACK

    def __init__(self, p):
        self.p = p
        arms, f = p["arms"], np.ones(4)
        mix = np.stack([f, arms[:, 1], -arms[:, 0], -sim.SPIN * p["torque_per_thrust_m"]])
        self.unmix = np.linalg.inv(mix)
        self.reset()

    def reset(self):
        self.i, self.iv = np.zeros(3), np.zeros(3)

    def __call__(self, _obs, t):
        p, rot = self.p, t["rot"]
        v_goal = np.clip(1.2 * t["err"], -3, 3) + t["goal_v"]
        ev = v_goal - t["vel"]
        self.iv = np.clip(self.iv + 1.0 * ev * sim.CTRL_DT, -4, 4)
        acc = np.clip(3.0 * ev + self.iv, -6, 6) + [0, 0, sim.G]
        z = acc / np.linalg.norm(acc)
        x = np.array([1.0, 0, 0]) - z[0] * z
        x /= np.linalg.norm(x)
        want = np.stack([x, np.cross(z, x), z], 1)
        e = 0.5 * (want.T @ rot - rot.T @ want)
        rate = -np.array([8, 8, 3]) * np.array([e[2, 1], e[0, 2], e[1, 0]])
        er = np.clip(rate, -6, 6) - t["gyro"]
        self.i = np.clip(self.i + er * sim.CTRL_DT, -1, 1)
        torque = p["inertia"] * (np.array([18, 18, 6]) * er + np.array([10, 10, 3]) * self.i)
        thrust = p["mass_kg"] * max(acc @ rot[:, 2], 0)
        f = self.unmix @ np.concatenate([[thrust], torque])
        return np.clip(2 * f / p["max_thrust_n"] - 1, -1, 1)


def fly(policy, p, seconds=15.0, wind=0.0, dead=None, fail_at=4.0, seed=0, vary=True, left=0.0, descend=0.0,
        thrust_scale=1.0, record=False, renderer=None):
    import mujoco

    rng = np.random.default_rng(seed)
    c = sim.nominal(p)
    if vary:  # an unknown drone near the nominal one
        c["mass"] *= rng.uniform(0.95, 1.05)
        c["inertia"] = c["inertia"] * rng.uniform(0.9, 1.1, 3)
        c["kf"] = c["kf"] * rng.uniform(0.93, 1.05) * rng.uniform(0.97, 1.03, 4)
        c["kq"] *= rng.uniform(0.85, 1.15)
        c["com"] = rng.uniform(-0.004, 0.004, 3)
        c["lag_up"], c["lag_down"] = c["lag_up"] * rng.uniform(0.7, 1.4), c["lag_down"] * rng.uniform(0.7, 1.4)
        c["rotor_drag"] *= rng.uniform(0.6, 1.4)
        c["body_drag"] *= rng.uniform(0.6, 1.4)
        c["yaw_drag"] *= rng.uniform(0.5, 2.0)
    c["kf"] = c["kf"] * thrust_scale
    m = mujoco.MjModel.from_xml_string(model_xml(p))
    m.body_mass[1] = c["mass"] - 0.004
    m.body_inertia[1] = c["inertia"]
    m.body_ipos[1] = c["com"]
    d = mujoco.MjData(m)
    mujoco.mj_setConst(m, d)
    dt, n = m.opt.timestep, round(sim.CTRL_DT / m.opt.timestep)
    hover = np.sqrt(c["mass"] * sim.G / 4 / c["kf"].mean())
    speed, goal_pos, goal_v = np.full(4, hover), np.array([0.0, 0, 5]), np.array([0.0, 0, -descend])
    d.qpos[:3] = goal_pos
    d.qvel[6:10] = sim.SPIN * speed
    air, bias = sim.Wind(rng, wind), rng.normal(0, 0.02, 3)
    late, drift = rng.integers(0, n + 1), np.zeros(3)
    last, past = np.full(4, 2 * c["mass"] * sim.G / 4 / p["max_thrust_n"] - 1), np.zeros(7 * policy.lookback)
    old = last
    policy.reset()
    log, images = [], []
    for k in range(round(seconds / sim.CTRL_DT)):
        t = k * sim.CTRL_DT
        rot = sim.matrix(np, d.qpos[3:7])
        vel, om = d.qvel[:3].copy(), d.qvel[3:6].copy()
        if descend and t > fail_at + 3:
            goal_pos = goal_pos + goal_v * sim.CTRL_DT
        gv = goal_v if descend and t > fail_at + 3 else np.zeros(3)
        drift = 0.999 * drift + 0.0015 * rng.normal(size=3)
        lim = p["gyro_limit_rads"]
        gyro = np.clip(om + bias + rng.normal(0, 0.05, 3), -lim, lim)
        tip = rng.normal(0, 0.025, 3)
        seen = rot + np.cross(tip, rot.T).T
        err = goal_pos - d.qpos[:3]
        obs = sim.frame(np, err + drift + rng.normal(0, 0.01, 3), vel - gv + rng.normal(0, 0.05, 3), seen, gyro,
                        math.atan2(rot[1, 0], rot[0, 0]), last, past)
        action = policy(obs, {"rot": rot, "vel": vel, "gyro": gyro, "err": err, "goal_v": gv})
        past = sim.next_history(np, past, gyro, action)
        health = np.ones(4)
        if dead is not None and t >= fail_at:
            health[dead] = left
        c["health"] = health
        g_new, g_old = sim.target_speed(np, p, action), sim.target_speed(np, p, old)
        w = air.step(sim.CTRL_DT)
        shake = rng.normal(0, 0.004, 3) * np.linalg.norm(w)
        for i in range(n):
            speed = sim.spin_rotors(np, c, speed, g_old if i < late else g_new, dt)
            live = speed * np.sqrt(health)
            rot = sim.matrix(np, d.qpos[3:7])
            # velocity of the centre of mass; MuJoCo's free joint reports the body origin
            v = d.qvel[:3] + rot @ np.cross(d.qvel[3:6], c["com"])
            force, torque, _ = sim.wrench(np, p, c, rot, v, d.qvel[3:6], speed, w, shake)
            d.xfrc_applied[1, :3], d.xfrc_applied[1, 3:] = force, rot @ torque
            d.qvel[6:10] = sim.SPIN * live - 0 * live  # rotor bodies carry the gyroscopic effect
            mujoco.mj_step(m, d)
        old = last = action
        log.append((t, *(d.qpos[:3] - goal_pos), *d.qpos[3:7], *d.qvel[3:6], *live, rot[2, 2], *w, *action, *goal_pos))
        if renderer is not None and k % 2 == 0:
            images.append(renderer(m, d, log[-1], dead if dead is not None and t >= fail_at else None))
        if not np.isfinite(d.qpos).all() or np.linalg.norm(log[-1][1:4]) > 30 or (d.qpos[2] < 0.1 and not descend):
            break
    a = np.array(log)
    after = a[a[:, 0] >= (fail_at if dead is not None else 1.0)]
    after = after if len(after) else a[-1:]  # crashed before that
    settled = a[a[:, 0] >= (fail_at + 3 if dead is not None else 2.0)]
    dist = np.linalg.norm(settled[:, 1:4], axis=1) if len(settled) else np.array([99.0])
    done = len(a) >= round(seconds / sim.CTRL_DT)
    result = {
        "flipped": bool(after[:, 15].min() < 0), "max_dist": float(dist.max()),
        "rms_dist": float(np.sqrt((dist**2).mean())), "height_lost": float(max(0, -after[:, 3].min())),
        "spin_rads": float(np.median(np.abs(a[-300:, 10]))), "lean_deg": float(np.degrees(np.median(np.arccos(np.clip(a[-300:, 15], -1, 1))))),
        "down_speed": float(np.abs(np.gradient((a[:, 3] + a[:, 25])[-100:], sim.CTRL_DT)).mean()) if len(a) > 200 else 99.0,
        "gyro_max": float(np.abs(a[:, 8:11]).max()), "motor_full_pct": float(100 * (after[:, 19:23] > 0.98).any(1).mean()),
    }
    limit = 1.0 if dead is None else 2.0
    result["pass"] = bool(done and not result["flipped"] and result["max_dist"] < limit and result["height_lost"] < 3)
    return (result, a, images) if record or renderer else (result, None, None)


def _job(j):
    kind, path, kw = j
    p = sim.load()
    return fly(NetPolicy(path) if kind == "net" else PidPolicy(p), p, **kw)[0]


def best_policy(run):
    f = Path(run) / "best.npz"
    return str(f if f.exists() else max(Path(run).glob("policy_*.npz")))


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--run", default="runs/larc")
    a.add_argument("--tries", type=int, default=24)
    a.add_argument("--quick", action="store_true")
    a.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    a.add_argument("--video", action="store_true")
    a = a.parse_args()
    path = best_policy(a.run)
    cases = []
    winds = (0, 4, 8, 12) if a.quick else (0, 2, 4, 6, 8, 10, 12, 14)
    for w in winds:
        for kind in ("net", "pid"):
            cases.append((f"{kind} healthy", w, kind, {"wind": w}, [None]))
            cases.append((f"{kind} one dead", w, kind, {"wind": w}, [0, 1, 2, 3]))
    if not a.quick:
        for left in (0.2, 0.4, 0.6, 0.8):
            cases.append(("net weak motor", left, "net", {"wind": 6, "left": left}, [0, 1, 2, 3]))
        for s in (0.75, 0.80, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2):
            cases.append(("net thrust", s, "net", {"wind": 4, "thrust_scale": s}, [0, 1, 2, 3]))
        cases.append(("net dead then descend 0.7 m/s", 4, "net", {"wind": 4, "descend": 0.7, "seconds": 14.0}, [0, 1, 2, 3]))
        cases.append(("net one dead, 60 s", 6, "net", {"wind": 6, "seconds": 60.0}, [0, 1, 2, 3]))
    jobs, spans = [], []
    for _name, _x, kind, kw, dead in cases:
        spans.append((len(jobs), len(jobs) + a.tries))
        jobs += [(kind, path, {**kw, "dead": dead[i % len(dead)], "seed": 100 + i}) for i in range(a.tries)]
    rows = []
    with ProcessPoolExecutor(a.workers) as pool:
        res = list(pool.map(_job, jobs, chunksize=4))
    for (name, x, _kind, _kw, _dead), (lo, hi) in zip(cases, spans, strict=True):
        r = res[lo:hi]
        row = {"case": name, "x": x, "tries": len(r), "pass_pct": 100 * float(np.mean([q["pass"] for q in r]))}
        row |= {k: float(np.median([q[k] for q in r])) for k in r[0] if k not in ("pass", "flipped")}
        rows.append(row)
        print(f"{name:32s} {x:5} | pass {row['pass_pct']:4.0f}% | rms {row['rms_dist']:5.2f} m | height lost {row['height_lost']:4.2f} m"
              f" | spin {row['spin_rads']:4.1f} rad/s | lean {row['lean_deg']:3.0f} deg | motor at full {row['motor_full_pct']:3.0f}%", flush=True)
    out = Path(a.run) / "report"
    out.mkdir(parents=True, exist_ok=True)
    (out / ("quick.json" if a.quick else "results.json")).write_text(json.dumps({"policy": Path(path).name, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
