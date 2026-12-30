"""Checks on the LARC drone physics, wind and controllers."""

import sys
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "larc_quadcopter"))

import evaluate as ev
import sim

P = sim.load()


def start(omega=(0.5, -0.3, 12.0)):
    return {"pos": np.zeros(3), "vel": np.array([1.0, 0, 0]), "quat": np.array([1.0, 0, 0, 0]),
            "omega": np.array(omega), "speed": np.array([700.0, 690, 500, 600])}


def test_free_spin_keeps_its_energy():
    c = sim.nominal(P)
    c.update(rotor_drag=0.0, body_drag=0.0, yaw_drag=0.0, kf=np.zeros(4))
    s = start((5.0, 2.0, 30.0))
    energy = lambda s: 0.5 * (P["inertia"] * s["omega"] ** 2).sum()
    before = energy(s)
    for _ in range(2000):
        s = sim.step(np, P, c, s, s["speed"], np.zeros(3), np.zeros(3), 0.005)
    assert energy(s) == pytest.approx(before, rel=1e-3)


def test_both_simulators_agree():
    c = sim.nominal(P)
    c["health"] = np.array([1, 1, 1, 0.0])
    s, wind, goal = start(), np.array([4.0, 2, 0]), np.array([720.0, 720, 450, 600])
    m = mujoco.MjModel.from_xml_string(ev.model_xml(P))
    d = mujoco.MjData(m)
    d.qpos[:3], d.qvel[:3], d.qvel[3:6], speed = 0, s["vel"], s["omega"], s["speed"].copy()
    for _ in range(200):
        s = sim.step(np, P, c, s, goal, wind, np.zeros(3), 0.005)
    for _ in range(1000):
        speed = sim.spin_rotors(np, c, speed, goal, 0.001)
        rot = sim.matrix(np, d.qpos[3:7])
        f, t, _ = sim.wrench(np, P, c, rot, d.qvel[:3], d.qvel[3:6], speed, wind, np.zeros(3))
        d.xfrc_applied[1, :3], d.xfrc_applied[1, 3:] = f, rot @ t
        d.qvel[6:10] = sim.SPIN * speed * np.sqrt(c["health"])
        mujoco.mj_step(m, d)
    assert np.allclose(s["pos"], d.qpos[:3], atol=0.03)
    assert np.allclose(s["omega"], d.qvel[3:6], atol=0.3)


def test_each_motor_pushes_the_right_way():
    c, rot, z = sim.nominal(P), np.eye(3), np.zeros(3)
    for i, (roll, pitch) in enumerate([(-1, -1), (1, 1), (1, -1), (-1, 1)]):  # front right, rear left, front left, rear right
        speed = np.zeros(4)
        speed[i] = 800.0
        _, torque, _ = sim.wrench(np, P, c, rot, z, z, speed, z, z)
        assert np.sign(torque[0]) == roll and np.sign(torque[1]) == pitch and np.sign(torque[2]) == -sim.SPIN[i]


def test_wind_has_the_requested_strength():
    w = sim.Wind(np.random.default_rng(0), 8.0)
    seen = np.array([w.step(0.05) for _ in range(20000)])
    assert np.linalg.norm(seen.mean(0)) == pytest.approx(8.0, rel=0.15)
    assert 0.5 < seen.std(0).max() < 4


def test_standard_autopilot_is_a_fair_baseline():
    assert ev.fly(ev.PidPolicy(P), P, 8.0, wind=6.0, seed=1)[0]["pass"]
    assert not ev.fly(ev.PidPolicy(P), P, 8.0, wind=0.0, dead=1, fail_at=2.0, seed=1)[0]["pass"]
