"""Unit tests for Experiment 01 (3D Reaction-Wheel Cube)."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

import mechatronics_rl_lab.experiments  # noqa: F401
from mechatronics_rl_lab.core.registry import get_experiment
from mechatronics_rl_lab.experiments.exp01_reaction_wheel_cube.config import load_exp01_config
from mechatronics_rl_lab.experiments.exp01_reaction_wheel_cube.env import (
    CORNER_EQUILIBRIUM_QUAT,
    DEFAULT_XML_PATH,
    _corner_alignment_np,
    _quat_rotate_inv_np,
)


def test_experiment_registered() -> None:
    spec = get_experiment("exp01_reaction_wheel_cube")
    assert spec.name == "exp01_reaction_wheel_cube"


def test_yaml_config_loads() -> None:
    cfg_path = Path("configs/exp01_reaction_wheel_cube.yaml")
    env_cfg, ppo_cfg, render_cfg, exp_meta = load_exp01_config(cfg_path)
    assert exp_meta["name"] == "exp01_reaction_wheel_cube"
    assert env_cfg.actuator.max_wheel_rpm == 6000.0
    assert ppo_cfg.num_envs == 2048
    assert render_cfg.fps == 50
    assert math.isclose(env_cfg.corner_com_height_m, 0.075 * math.sqrt(3.0), rel_tol=1e-5)


def test_mjcf_xml_structure() -> None:
    assert DEFAULT_XML_PATH.exists()
    root = ET.parse(DEFAULT_XML_PATH).getroot()
    assert root.tag == "mujoco"
    joints = [j.attrib["name"] for j in root.findall(".//joint")]
    assert {"wheel_x_joint", "wheel_y_joint", "wheel_z_joint"}.issubset(set(joints))
    actuators = [m.attrib["name"] for m in root.findall(".//actuator/motor")]
    assert actuators == ["motor_x", "motor_y", "motor_z"]


def test_corner_equilibrium_quaternion_aligns_diagonal_with_world_up() -> None:
    world_gravity = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    g_body = _quat_rotate_inv_np(CORNER_EQUILIBRIUM_QUAT, world_gravity)
    align = _corner_alignment_np(g_body)
    assert math.isclose(align, 1.0, abs_tol=1e-4)


def test_mujoco_model_loads_if_installed() -> None:
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_XML_PATH))
    data = mujoco.MjData(model)
    assert model.nu == 3
    assert model.nq == 10  # 7 freejoint + 3 wheel hinges
    assert model.nv == 9   # 6 freejoint + 3 wheel hinges
    mujoco.mj_step(model, data)
    assert np.all(np.isfinite(data.qpos))
