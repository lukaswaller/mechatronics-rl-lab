"""The realistic cube must be buildable, and only a proper brake jump may lift it."""

import sys
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("mujoco.mjx")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import cube_real as cr
from cube_real_guide import Guide


def test_wheels_fit_without_touching():
    offset, radius, half_thick = 0.060, 0.052, 0.004
    assert offset - half_thick > radius  # edge of one wheel clears the face of the next
    assert offset + half_thick < cr.HALF - 0.003  # inside a 3 mm wall
    model = mujoco.MjModel.from_xml_path(str(cr.XML))
    assert np.allclose(model.body("wheel_x_body").pos, [offset, 0, 0])
    assert model.body("wheel_x_body").inertia.max() < model.body("wheel_x_body").mass * radius**2
    assert model.body_mass.sum() == pytest.approx(1.545, abs=0.01)


def test_motors_alone_cannot_tip_it():
    tipping = 1.545 * 9.81 * cr.HALF
    assert cr.MOTOR_TORQUE < tipping / 4

    def full_throttle(_obs):
        return np.array([1.0, -1.0, 1.0, -1, -1, -1])

    _, log = cr.rollout(full_throttle, 4.0, seed=0, dt=0.001)
    assert log["edge"].min() > 44.0


def test_speed_limit_holds():
    _, log = cr.rollout(lambda _o: np.array([1.0, 1, 1, -1, -1, -1]), 6.0, seed=1, dt=0.001)
    assert np.abs(log["wheel"]).max() < 4600


def test_guide_goes_flat_edge_corner_without_flying():
    _, log = cr.rollout(Guide(4000, 2650), 12.0, seed=0, dt=0.001)
    assert (log["edge"][400:500] < 5).all()
    assert (log["corner"][-200:] < 5).all()
    assert log["low"].max() < 0.002
    assert np.linalg.norm(log["gyro"], axis=1).max() < 9
