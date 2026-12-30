"""Physics and task checks for scripts/train_standup.py."""

import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("mujoco.mjx")
pytest.importorskip("brax")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import train_standup as ts

CFG = replace(ts.load_exp01_config(ROOT / "configs/exp01_reaction_wheel_cube.yaml")[0], phase=1)
CORNER = np.ones(3) / math.sqrt(3)


@pytest.mark.parametrize(
    ("integrator", "dt"),
    [(mujoco.mjtIntegrator.mjINT_RK4, ts.SIM_DT), (mujoco.mjtIntegrator.mjINT_IMPLICIT, 0.001)],
)
def test_floating_cube_with_fast_wheels_keeps_its_energy(integrator, dt):
    model = mujoco.MjModel.from_xml_path(str(ts.DEFAULT_XML_PATH))
    model.opt.timestep, model.opt.integrator = dt, integrator
    model.opt.gravity[:] = 0
    model.dof_damping[:] = 0
    model.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
    data = mujoco.MjData(model)
    data.qpos[2] = 5
    data.qvel[3:] = [1, 0.5, -0.8, 262, -262, 262]  # 2,500 RPM
    mujoco.mj_forward(model, data)
    start = data.energy[1]
    for _ in range(round(2 / dt)):
        mujoco.mj_step(model, data)
    assert data.energy[1] == pytest.approx(start, rel=0.02)


def test_brake_stops_a_wheel_without_reversing_it():
    # The limiter always leaves room for normal motor torque, so one step can overshoot by that much.
    slack = CFG.actuator.max_motor_torque_nm * ts.SIM_DT / 6.0e-4
    wheel, torque, dt = np.full(3, 200.0), np.zeros(3), ts.SIM_DT
    for _ in range(100):
        torque = ts.wheel_torque(np, np.zeros(3), np.ones(3), wheel, torque, 1.0, dt, CFG.actuator)
        wheel = wheel + torque / 6.0e-4 * dt
        assert wheel.min() > -slack
    assert np.abs(wheel).max() < slack


def test_reward_prefers_a_corner_stand_to_an_edge():
    def r(tilt):
        z = np.zeros(3)
        return float(ts.stand_reward(tilt, z, z, z, np.zeros(6), np.zeros(6), 0.0))

    assert r(54.7) < 0.01 < r(35.3) < 0.5 < r(12) < r(4) < r(1)


def test_simple_controller_can_jump_up_and_stand():
    """Proves the task is physically possible: spin two wheels, brake, then balance."""
    state = {"mode": "spin"}
    goal = np.array([2200, -2200, 0]) * math.pi / 30

    def policy(obs):
        up, gyro = -obs[:3], obs[3:6] * 10
        wheel = obs[6:9] * CFG.actuator.max_wheel_rad_s
        tilt = math.degrees(math.acos(min(1.0, np.abs(up).sum() / math.sqrt(3))))
        action = np.zeros(6)
        if state["mode"] == "spin":
            action[:3] = 0.02 * (goal - wheel)
            if np.abs(wheel - goal).max() < 6:
                state["mode"] = "brake"
        elif state["mode"] == "brake":
            action[3:5] = 1.0
            if tilt < 22:
                state["mode"] = "balance"
        if state["mode"] == "balance":
            body = 6 * np.cross(np.sign(up) * CORNER, up) - 0.5 * gyro
            action[:3] = (0.001 * wheel - body) / CFG.actuator.max_motor_torque_nm
        return action

    _, traj = ts.rollout(CFG, policy, "hand", 400, seed=0)
    assert np.mean([frame.tilt_deg for _, _, frame, _ in traj][-50:]) < 3.0
