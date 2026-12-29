"""Unit tests for shared core hardware, sensor, domain randomization, benchmark, and visual modules."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mechatronics_rl_lab.core.actuators import ReactionWheelActuatorConfig, compute_wheel_torque
from mechatronics_rl_lab.core.curriculum import CurriculumConfig, resolve_phase
from mechatronics_rl_lab.core.domain_rand import PokeConfig, compute_poke_force_np
from mechatronics_rl_lab.core.sensors import IMUSensorConfig, add_imu_noise_np
from mechatronics_rl_lab.training.benchmarks import BenchmarkTracker
from mechatronics_rl_lab.visualization.overlays import TelemetryFrame, draw_telemetry_hud
from mechatronics_rl_lab.visualization.plots import plot_learning_curves


def test_actuator_back_emf_and_braking() -> None:
    cfg = ReactionWheelActuatorConfig(
        max_motor_torque_nm=0.85,
        max_brake_torque_nm=2.80,
        max_wheel_rpm=6000.0,
        torque_time_constant_s=0.0,  # instant response for analytical check
        motor_viscous_damping=0.0,
    )
    # At max wheel speed, driving further in the same direction produces ~0 torque (back-EMF saturation)
    vel_saturated = np.array([cfg.max_wheel_rad_s, 0.0, 0.0], dtype=np.float32)
    torque, sat = compute_wheel_torque(
        action_drive=np.array([1.0, 0.0, 0.0], dtype=np.float32),
        action_brake=np.zeros(3, dtype=np.float32),
        wheel_vel_rad_s=vel_saturated,
        prev_torque_nm=np.zeros(3, dtype=np.float32),
        dt=0.01,
        cfg=cfg,
    )
    assert abs(float(torque[0])) < 1e-4
    assert float(sat[0]) >= 0.999

    # Engaging brake at high speed produces strong opposing torque up to max_brake_torque_nm
    brake_torque, _ = compute_wheel_torque(
        action_drive=np.zeros(3, dtype=np.float32),
        action_brake=np.array([1.0, 0.0, 0.0], dtype=np.float32),
        wheel_vel_rad_s=vel_saturated,
        prev_torque_nm=np.zeros(3, dtype=np.float32),
        dt=0.01,
        cfg=cfg,
    )
    assert float(brake_torque[0]) < -2.5


def test_imu_noise_preserves_gravity_unit_norm() -> None:
    rng = np.random.default_rng(7)
    cfg = IMUSensorConfig()
    g = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    gyro = np.zeros(3, dtype=np.float32)
    wheel = np.array([100.0, -50.0, 25.0], dtype=np.float32)
    bias = np.array([0.01, -0.01, 0.005], dtype=np.float32)

    ng, ngyro, nwheel = add_imu_noise_np(rng, g, gyro, wheel, bias, cfg)
    assert np.isclose(np.linalg.norm(ng), 1.0, atol=1e-5)
    assert ngyro.shape == (3,)
    assert nwheel.shape == (3,)


def test_poke_impulse_schedule() -> None:
    rng = np.random.default_rng(123)
    cfg = PokeConfig(enabled=True, interval_steps=50, duration_steps=5, force_min_n=2.0, force_max_n=4.0)
    force = np.zeros(3, dtype=np.float32)

    # Before interval -> zero
    force = compute_poke_force_np(10, rng, force, cfg)
    assert np.allclose(force, 0.0)

    # At interval -> non-zero lateral force
    force = compute_poke_force_np(50, rng, force, cfg)
    mag = float(np.linalg.norm(force))
    assert 2.0 <= mag <= 4.0
    assert force[2] == 0.0

    # Held during duration
    held = compute_poke_force_np(52, rng, force, cfg)
    assert np.allclose(held, force)

    # Zero after duration expires
    expired = compute_poke_force_np(56, rng, force, cfg)
    assert np.allclose(expired, 0.0)


def test_curriculum_phase_resolution() -> None:
    cfg = CurriculumConfig(initial_phase=0, phase_thresholds=(0, 10_000, 50_000))
    assert resolve_phase(0, cfg) == 0
    assert resolve_phase(12_000, cfg) == 1
    assert resolve_phase(60_000, cfg) == 2


def test_benchmark_tracker_and_save(tmp_path: Path) -> None:
    tracker = BenchmarkTracker(experiment_name="test_exp", num_envs=1024)
    tracker.start()
    tracker.record(timestep=100_000, eval_reward=12.5)
    tracker.record(timestep=250_000, eval_reward=45.0)
    report = tracker.finalize()

    assert report.total_timesteps == 250_000
    assert report.best_eval_reward == 45.0
    json_path, md_path = report.save(tmp_path)
    assert json_path.exists()
    assert md_path.exists()
    assert "test_exp" in md_path.read_text(encoding="utf-8")

    plot_path = plot_learning_curves(json_path, tmp_path / "learning_curves.png")
    assert plot_path.exists()
    assert plot_path.stat().st_size > 1000


def test_telemetry_hud_overlay() -> None:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    tel = TelemetryFrame(
        step=42,
        sim_time_s=0.42,
        stage_label="Converged (80M)",
        wheel_rpm=(1200.0, -5400.0, 300.0),
        max_wheel_rpm=6000.0,
        wheel_torque_nm=(0.4, -2.1, 0.1),
        max_torque_nm=2.8,
        brake_engagement=(0.0, 0.9, 0.0),
        tilt_deg=3.2,
        cube_height_cm=12.9,
        target_dist_m=0.45,
        poke_force_n=(3.5, 0.0, 0.0),
        reward=2.85,
    )
    out = draw_telemetry_hud(frame, tel)
    assert out.shape == frame.shape
    assert out.dtype == np.uint8
    assert out.sum() > 0  # HUD pixels were drawn
