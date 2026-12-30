"""Quadcopter physics, wind and motor failure. Shared by training (JAX) and testing (NumPy).

World axes: x, y level, z up. Body axes: x forward, y left, z up.
Motors in PX4 order: 0 front right, 1 rear left, 2 front left, 3 rear right. 0 and 1 turn counter-clockwise.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import yaml

G = 9.81
LOOKBACK = 10  # past control steps the policy can see (it must notice a dead motor by itself)
CTRL_DT = 0.01
OBS = 18 + 7 * LOOKBACK
SPIN = np.array([1.0, 1.0, -1.0, -1.0])


def load(path=None):
    path = path or Path(__file__).with_name("drone.yaml")
    p = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    p["arms"] = np.array([[1, -1, 0], [-1, 1, 0], [1, 1, 0], [-1, -1, 0]]) * [p["arm_x_m"], p["arm_y_m"], 0]
    p["inertia"] = np.array(p["inertia_kgm2"])
    p["kf"] = p["max_thrust_n"] / p["rated_speed_rads"] ** 2
    return p


def nominal(p):
    """One drone's physical constants. Training perturbs these for every simulated drone."""
    return {
        "mass": p["mass_kg"], "inertia": p["inertia"], "kf": np.full(4, p["kf"]), "kq": p["torque_per_thrust_m"],
        "com": np.zeros(3), "lag_up": p["motor_lag_up_s"], "lag_down": p["motor_lag_down_s"],
        "rotor_drag": p["rotor_drag"], "body_drag": p["body_drag"], "yaw_drag": p["yaw_drag"],
        "health": np.ones(4),
    }


def matrix(xp, q):
    w, x, y, z = q[0], q[1], q[2], q[3]
    return xp.stack([
        xp.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)]),
        xp.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)]),
        xp.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]),
    ])


def cross(xp, a, b):
    return xp.stack([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def target_speed(xp, p, action):
    """Policy output in [-1, 1] is a thrust fraction in [0, 1]; thrust grows with speed squared."""
    return p["rated_speed_rads"] * xp.sqrt(xp.clip((action + 1) / 2, 0.0, 1.0))


def spin_rotors(xp, c, speed, goal, dt):
    """Exact first-order motor lag. Health scales thrust, so 0 is a dead motor."""
    lag = xp.where(goal > speed, c["lag_up"], c["lag_down"])
    return goal + (speed - goal) * xp.exp(-dt / lag)


def wrench(xp, p, c, rot, vel, omega, speed, wind, gust_torque):
    """Force (world) and torque (body, about the centre of mass) from rotors and air."""
    air = rot.T @ (vel - wind)
    live = speed * xp.sqrt(c["health"])  # a failed motor loses thrust, torque and drag together
    thrust = c["kf"] * live**2
    force, torque = xp.zeros(3), gust_torque
    for i in range(4):
        r = p["arms"][i] - c["com"]
        v = air + cross(xp, omega, r)
        f = xp.stack([-c["rotor_drag"] * live[i] * v[0], -c["rotor_drag"] * live[i] * v[1], thrust[i]])
        force = force + f
        torque = torque + cross(xp, r, f)
    turn = -(SPIN * c["kq"] * thrust).sum() - c["yaw_drag"] * omega[2] * xp.abs(omega[2])
    torque = torque + xp.stack([0.0 * turn, 0.0 * turn, turn])
    force = force - c["body_drag"] * xp.sqrt((air * air).sum() + 1e-9) * air
    spin = p["rotor_inertia_kgm2"] * (SPIN * live).sum()
    return rot @ force, torque, spin


def step(xp, p, c, s, goal_speed, wind, gust_torque, dt):
    """Advance (pos, vel, quat, omega, rotor speed) by dt with RK4."""
    speed = spin_rotors(xp, c, s["speed"], goal_speed, dt)
    mid = (speed + s["speed"]) / 2

    def rate(vel, q, omega):
        force, torque, spin = wrench(xp, p, c, matrix(xp, q), vel, omega, mid, wind, gust_torque)
        acc = force / c["mass"] - xp.array([0.0, 0.0, G])
        h = c["inertia"] * omega + xp.stack([0.0 * spin, 0.0 * spin, spin])
        w, v = q[0], q[1:]
        dq = 0.5 * xp.concatenate([xp.reshape(-(v @ omega), (1,)), w * omega + cross(xp, v, omega)])
        return acc, dq, (torque - cross(xp, omega, h)) / c["inertia"]

    vel, q, om = s["vel"], s["quat"], s["omega"]
    k1 = rate(vel, q, om)
    k2 = rate(*(x + dt / 2 * k for x, k in zip((vel, q, om), k1, strict=True)))
    k3 = rate(*(x + dt / 2 * k for x, k in zip((vel, q, om), k2, strict=True)))
    k4 = rate(*(x + dt * k for x, k in zip((vel, q, om), k3, strict=True)))
    nv, nq, no = (x + dt / 6 * (a + 2 * b + 2 * e + f)
                  for x, a, b, e, f in zip((vel, q, om), k1, k2, k3, k4, strict=True))
    return {"pos": s["pos"] + dt * (vel + nv) / 2, "vel": nv, "quat": nq / xp.sqrt((nq * nq).sum()),
            "omega": no, "speed": speed}


def frame(xp, pos_err, vel_err, rot, omega, heading_err, last_action, history):
    """What the policy sees. Everything is in body axes so a spinning drone still gets steady signals.

    [0:3] goal - position   [3:6] velocity - goal velocity   [6:9] world up   [9:12] gyro
    [12:14] sin, cos of heading error   [14:18] last command   [18:] past gyro + command, newest first
    """
    dist = xp.sqrt((pos_err * pos_err).sum() + 1e-9)
    near = pos_err * xp.minimum(1.0, 2.0 / dist)  # far goals look 2 m away: no lunging
    return xp.concatenate([
        rot.T @ near, rot.T @ vel_err * 0.5, rot[2], omega * 0.1,
        xp.stack([xp.sin(heading_err), xp.cos(heading_err)]), last_action, history,
    ])


def next_history(xp, history, omega, action):
    return xp.concatenate([omega * 0.1, action, history[:-7]])


class Wind:
    """Test wind: steady flow plus Dryden-like turbulence (first-order gusts), from MIL-F-8785C at low height."""

    def __init__(self, rng, speed, level=0.2, height=5.0):
        a = rng.uniform(-math.pi, math.pi)
        self.rng, self.mean = rng, speed * np.array([math.cos(a), math.sin(a), 0.0])
        shape = (0.177 + 0.0027 * height) ** 0.4
        self.sigma = level * speed * np.array([1 / shape, 1 / shape, 1.0]) * 0.7
        length = np.array([height / shape**3, height / shape**3, height])
        self.rate = max(speed, 0.5) / length
        self.gust = self.sigma * rng.normal(size=3)

    def step(self, dt):
        keep = np.exp(-self.rate * dt)
        self.gust = keep * self.gust + np.sqrt(1 - keep**2) * self.sigma * self.rng.normal(size=3)
        return self.mean + self.gust
