# References & Ecosystem Integrations

## Open-Source Inspirations

1. **MuJoCo & MJX (`google-deepmind/mujoco`)**
   - URL: https://github.com/google-deepmind/mujoco
   - Used for MJCF rigid-body modeling, contact dynamics, and XLA-compiled GPU batching (`mujoco.mjx`).
2. **MuJoCo Playground (`google-deepmind/mujoco_playground`)**
   - URL: https://github.com/google-deepmind/mujoco_playground
   - Architectural inspiration for separating robot MJCF assets, MJX environment wrappers, domain randomization, and Brax PPO training pipelines.
3. **Reaction-Wheel Balancing Cube (`HooligansNext/Balancing-Cube`)**
   - URL: https://github.com/HooligansNext/Balancing-Cube
   - Hardware inspiration for Experiment 01: 3-axis brushless reaction-wheel actuation (Nidec 24H class), weighted flywheels, MPU6050 IMU sensing, and ESP32 real-time control constraints.
4. **ETH Zurich Cubli**
   - Gajamohan et al., *"The Cubli: A Cube that can Jump Up and Balance"* (IROS 2012) and *"The Cubli: A Reaction Wheel Based 3D Inverted Pendulum"* (ECC 2013).
   - Physics inspiration for momentum-exchange jump-up via rapid flywheel braking, corner equilibrium stabilization, and controlled face-to-face locomotion.

## Companion Workspace Repositories

This lab is structured to interoperate cleanly with companion repositories in the author's engineering workspace:

- **`video-studio` (Visual Post-Production & Showcase Pipeline):**
  - `mechatronics-rl-lab` exports clean, high-FPS MP4 rollouts and structured JSON telemetry logs (`runs/<exp>/renders/` and `benchmarks.json`). These assets are designed to drop directly into a dedicated video composition pipeline for portfolio reels, narrated technical breakdowns, and side-by-side overlays.
- **`Node` (Embedded Sensor & Telemetry Contracts):**
  - The IMU observation schema (`core/sensors.py`) and actuator command contracts (`core/actuators.py`) mirror real embedded sensor-node conventions (accelerometer, gyroscope, bias/noise modeling, and fixed-rate control loops) to keep sim-to-real deployment to microcontroller hardware (e.g., ESP32) straightforward.
- **ROS 2 Robotics Workspaces (Control & Visualization Abstractions):**
  - Observation/action interfaces and telemetry frames are cleanly decoupled from the MuJoCo backend so trained policies (exported via ONNX/JAX) can be wrapped as standard robotics control nodes in ROS 2 pipelines without rewriting policy logic.
