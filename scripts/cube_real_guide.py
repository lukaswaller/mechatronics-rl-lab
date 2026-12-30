"""Hand-written stand-up for the realistic cube.

Proves the design can do the job, and records in-between moments that training starts from, so the
learner sees what comes after a brake jump before it can do one itself.

    python scripts/cube_real_guide.py      writes scripts/cube_real_moments.npz
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from cube_real import ACT, MAX_WHEEL, MOTOR_TORQUE, RPM, rollout, tilts

MOMENTS = Path(__file__).with_name("cube_real_moments.npz")
EDGE = np.array([0.0, 1.0, 1.0]) / 2**0.5


class Guide:
    """Spin X, brake onto the edge, balance, spin Y and Z, brake onto the corner, balance."""

    def __init__(self, edge_rpm=4000, corner_rpm=2650):
        self.edge_rpm, self.corner_rpm, self.stage = edge_rpm * RPM, corner_rpm * RPM, 0

    @staticmethod
    def balance(goal, up, gyro, wheel, kp, kd, kw):
        return np.clip((-(kp * np.cross(goal, up) - kd * gyro) + kw * wheel) / MOTOR_TORQUE, -1, 1)

    def __call__(self, obs):
        up, gyro, wheel = obs[:3], obs[3:6] * 5, obs[6:9] * MAX_WHEEL
        a = np.zeros(ACT)
        a[3:] = -1
        _, corner = tilts(np, up)
        if self.stage == 0:
            a[0] = np.clip((self.edge_rpm - wheel[0]) * 0.05, -1, 1)
            a[1:3] = np.clip(-wheel[1:] * 0.02, -1, 1)
            self.stage += wheel[0] > self.edge_rpm - 3
        elif self.stage == 1:
            a[3] = 1
            self.stage += up @ EDGE > np.cos(np.radians(14)) or wheel[0] < 15
        elif self.stage == 2:
            a[:3] = self.balance(EDGE, up, gyro, wheel, 9, 1.1, 0.0012)
            if obs[15] > 0.5:
                goal = np.array([0, self.corner_rpm, -self.corner_rpm])
                a[1:3] = np.clip((goal - wheel)[1:] * 0.05, -1, 1)
                self.stage += np.abs(goal - wheel)[1:].max() < 4 and abs(gyro[0]) < 0.15
        elif self.stage == 3:
            a[4:] = 1
            a[0] = self.balance(EDGE, up, gyro, wheel, 9, 1.1, 0.0012)[0]
            self.stage += corner < 12
        else:
            a[:3] = self.balance(np.sign(up) / 3**0.5, up, gyro, wheel, 12, 1.6, 0.0015)
        return a


def _run(job):
    edge_rpm, corner_rpm, seed = job
    _, log = rollout(Guide(edge_rpm, corner_rpm), 12.0, seed)
    ok = (log["corner"][-200:] < 5).all() and (log["edge"][400:500] < 5).all()
    keep = np.c_[log["qpos"][:, 2:7], log["gyro"], log["wheel"] * RPM, log["t"]]
    moving = np.linalg.norm(log["gyro"], axis=1) > 0.5
    return ok, keep, moving


def main():
    rng = np.random.default_rng(0)
    jobs = [(rng.uniform(3700, 4350), rng.uniform(2450, 2850), s) for s in range(160)]
    with ProcessPoolExecutor(4) as pool:
        res = list(pool.map(_run, jobs, chunksize=4))
    good = [r for r in res if r[0]]
    print(f"guide succeeded in {len(good)} of {len(res)} random tries")
    calm = np.concatenate([k[~m] for _, k, m in good])
    fast = np.concatenate([k[m] for _, k, m in good])
    pick = np.concatenate([calm[rng.choice(len(calm), 3000)], fast[rng.choice(len(fast), 3000)]])
    np.savez_compressed(MOMENTS, moments=pick.astype(np.float32))
    print(f"wrote {MOMENTS} ({MOMENTS.stat().st_size / 1024:.0f} KB), {len(fast)} moving and {len(calm)} calm moments to pick from")


if __name__ == "__main__":
    main()
