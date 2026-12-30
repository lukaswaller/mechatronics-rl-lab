# Mechatronics RL Lab

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![MuJoCo MJX](https://img.shields.io/badge/physics-MuJoCo%20MJX-0f172a.svg)](https://github.com/google-deepmind/mujoco)
[![JAX + Brax](https://img.shields.io/badge/RL-JAX%20%2B%20Brax%20PPO-10b981.svg)](https://github.com/google/brax)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lukaswaller/mechatronics-rl-lab/blob/main/notebooks/exp01_reaction_wheel_cube_colab.ipynb)

A modular, GPU-accelerated physics & reinforcement learning (RL) sandbox for nonlinear mechatronics control. Built on **MuJoCo MJX + JAX + Brax**, every experiment trains across **thousands of parallel environments on a single GPU** (locally or on Google Colab) while enforcing hardware-realistic actuator limits, sensor noise, domain randomization, and built-in visual storytelling.

---

## Flagship Experiment 01: The Jumping & Moving 3D Reaction-Wheel Cube

Inspired by ETH Zurich's **Cubli** and open-source hardware builds like [`HooligansNext/Balancing-Cube`](https://github.com/HooligansNext/Balancing-Cube), Experiment 01 models a **15 cm, 1.2 kg 3D cube** housing **three orthogonal internal flywheels** (reaction wheels) driven by brushless motors.

### The Nonlinear Control Problem

Unlike wheeled robots or articulated manipulators, a reaction-wheel cube has **no external limbs**. It must manipulate its own attitude and position purely through **internal angular momentum exchange**:

1. **Phase 0 — Inverted Corner Stabilization & Disturbance Rejection:** Hold an unstable equilibrium on a single vertex ($z_{\text{CoM}} = \frac{L}{2}\sqrt{3} \approx 13.0\text{ cm}$) while surviving randomized lateral external "poke" impulses ($1.5\text{–}5.5\text{ N}$).
2. **Phase 1 — Momentum-Transfer Jump-Up:** Starting flat on a face, spin up internal flywheels and slam the mechanical/regenerative brakes to transfer angular momentum into the chassis, launching the cube onto an edge or single corner.
3. **Phase 2 — Controlled Locomotion:** Intentionally break equilibrium and hop/roll from face to face or corner to corner to reach arbitrary 2D target waypoints.

### Hardware & Sim-to-Real Realism

To prevent the RL policy from exploiting impossible simulation physics, `core/actuators.py` and `core/sensors.py` enforce realistic Nidec 24H / MPU6050-class constraints:

| Physical Property | Modeled Constraint | Implementation |
| :--- | :--- | :--- |
| **Motor Drive Torque** | $0.85\text{ N}\cdot\text{m}$ peak with linear back-EMF derating to $0$ at max RPM | [`core/actuators.py`](src/mechatronics_rl_lab/core/actuators.py) |
| **Jump-Up Braking Torque** | $2.80\text{ N}\cdot\text{m}$ asymmetric opposing braking impulse | [`core/actuators.py`](src/mechatronics_rl_lab/core/actuators.py) |
| **Flywheel Saturation** | $6{,}000\text{ RPM}$ ($\approx 628.3\text{ rad/s}$) + viscous bearing damping | [`core/actuators.py`](src/mechatronics_rl_lab/core/actuators.py) |
| **ESC Electrical Lag** | First-order torque lag ($\tau = 8\text{ ms}$) | [`core/actuators.py`](src/mechatronics_rl_lab/core/actuators.py) |
| **IMU Observations** | Projected gravity + body gyro + per-episode bias drift + Gaussian noise | [`core/sensors.py`](src/mechatronics_rl_lab/core/sensors.py) |
| **Domain Randomization** | Randomized friction, mass/inertia, CoM offset, motor strength, and pokes | [`core/domain_rand.py`](src/mechatronics_rl_lab/core/domain_rand.py) |

---

## Visual Storytelling & Compute Benchmarking (Built-In)

Visual deliverables and compute metrics are first-class modules in the framework:

- **Automated Progression Renders (`visualization/progression.py`):** Automatically renders saved milestone checkpoints into both a **1×3 side-by-side comparison MP4** (`Episode 1 Chaos` | `Mid-Training` | `Converged Control`) and a **sequential story MP4** with stage title cards.
- **Live Telemetry HUD & 3D Physics Overlays (`visualization/overlays.py`):**
  - 3-axis flywheel RPM gauges with color-coded saturation bars (green → amber → red at >85% max RPM) and braking indicators.
  - Real-time tilt error, CoM height, target distance, and an active `EXTERNAL POKE DISTURBANCE` alert banner.
  - 3D MuJoCo vector arrows showing external disturbance force impulses (red) and reaction torques (cyan).
- **Automated Compute Benchmarks (`training/benchmarks.py`):** Every run exports `benchmarks.json` and a ready-to-embed `benchmark_summary.md` logging accelerator hardware, parallel environment count (`num_envs`), wall-clock time, and mean/peak **Steps Per Second (SPS)**.

---

## Realistic Cube: Flat, Edge, Corner

**Use this version.** It is sized around parts that exist and fit, and stands up the way ETH Zurich's Cubli does: brake one wheel to tip onto an edge, balance, then brake two wheels to tip onto a corner. It pivots on the floor and never jumps clear of it.

| Limit | Value |
| :--- | :--- |
| Cube | 15 cm, 1.55 kg, centre of mass 3 mm off centre |
| Motors (3) | 0.20 N·m short-time, Maxon EC 45 flat class. Tipping the cube directly would take 1.1 N·m |
| Wheels (3) | 205 g steel rings, 104 mm, mounted so they clear each other |
| Wheel speed | limited to 4,500 RPM |
| Brake | 5 N·m impact-type |

| File | Purpose |
| :--- | :--- |
| [`cube_real.xml`](src/mechatronics_rl_lab/experiments/exp01_reaction_wheel_cube/assets/cube_real.xml) | The cube |
| [`scripts/cube_real_guide.py`](scripts/cube_real_guide.py) | Hand-written stand-up that proves the design works |
| [`scripts/cube_real_clone.py`](scripts/cube_real_clone.py) | Step 1: a network learns to copy it |
| [`scripts/cube_real.py`](scripts/cube_real.py), [`notebooks/cube_real_colab.ipynb`](notebooks/cube_real_colab.ipynb) | Step 2: practice on the GPU makes it more reliable |
| [`scripts/cube_real_report.py`](scripts/cube_real_report.py) | Tests, videos and offline replay page |

## LARC Quadcopter: Wind and a Dead Motor

One learned controller that holds position in gusts and keeps flying when a motor stops. The full club plan, results and safety limits are in [`larc_quadcopter/PLAN.md`](larc_quadcopter/PLAN.md).

---

## Older Stand-Up Task: Straight to a Corner

> Kept for comparison. Its motors are far stronger than real ones and its wheels overlap, so the cube tumbles into place.

The first focused version of Phase 1:

| File | Purpose |
| :--- | :--- |
| [`notebooks/standup_colab.ipynb`](notebooks/standup_colab.ipynb) | Trains on a Colab GPU and downloads the results |
| [`scripts/train_standup.py`](scripts/train_standup.py) | The training itself; saves a policy at 41 points along the way |
| [`scripts/standup_report.py`](scripts/standup_report.py) | Tests every saved policy, then makes the chart, videos and offline replay page |
| [`tests/test_standup.py`](tests/test_standup.py) | Physics checks, plus a hand-written controller that proves the task is possible |

Unzip the Colab download into `runs/standup`, then run:

```bash
uv run --no-project --with-editable . --with mujoco --with mujoco-mjx --with brax --with "imageio[ffmpeg]" --with matplotlib python scripts/standup_report.py --run runs/standup
```

The replay page (`runs/standup/report/replay.html`) needs no Python: just open it.

**Physics note:** the `implicitfast` integrator set in `cube.xml` does not treat gyroscopic forces
implicitly. With fast wheels that becomes unstable: from roughly 1,500 RPM the cube gains energy from nothing, and
by 2,500 RPM the simulation blows up. The stand-up task trains with RK4 and is
tested with MuJoCo's fully implicit integrator at 1 kHz. The older `scripts/train.py` and `scripts/colab_run.py`
still use the original setting.

---

## Modular Architecture

Inspired by [`google-deepmind/mujoco_playground`](https://github.com/google-deepmind/mujoco_playground), shared physics utilities, training infrastructure, and visualization pipelines are decoupled from individual experiments:

```text
mechatronics-rl-lab/
├── configs/
│   └── exp01_reaction_wheel_cube.yaml          # Hardware limits, DR, PPO & render presets
├── docs/
│   ├── architecture.md                         # Framework design & adding Experiment 02+
│   └── references.md                           # Open-source & companion workspace references
├── notebooks/
│   └── exp01_reaction_wheel_cube_colab.ipynb   # One-click Google Colab GPU runtime notebook
├── scripts/
│   ├── train.py                                # Unified CLI launcher (`--exp ...`)
│   └── render_progression.py                   # Standalone progression MP4 renderer
├── src/mechatronics_rl_lab/
│   ├── core/                                   # Shared registry, MJXEnvBase, actuators, IMU, DR, curriculum
│   ├── training/                               # JAX/Brax GPU PPO trainer & SPS benchmark tracker
│   ├── visualization/                          # 2D HUD overlays, 3D force arrows, MP4 progression builder
│   └── experiments/
│       └── exp01_reaction_wheel_cube/          # MJCF asset (`cube.xml`), config, MJX env, entry point
└── tests/                                      # Pytest suite for core physics, HUD, config & MJCF
```

Adding **Experiment 02+** (e.g., 3D inverted pendulum, Stewart platform, or quadruped) only requires adding a new folder under `src/mechatronics_rl_lab/experiments/` and registering it with `@register_experiment(...)` — see [`docs/architecture.md`](docs/architecture.md).

---

## Quickstart

### Option A: Google Colab GPU (Recommended for Training)

Click the **Open in Colab** badge at the top of this README, select a **T4 / L4 / A100 GPU** runtime, and run all cells in [`notebooks/exp01_reaction_wheel_cube_colab.ipynb`](notebooks/exp01_reaction_wheel_cube_colab.ipynb).

### Option B: Local Development (`uv` or `pip`)

```bash
git clone https://github.com/lukaswaller/mechatronics-rl-lab.git
cd mechatronics-rl-lab

# Lightweight core + visualization + tests (fast local setup)
uv venv && uv pip install -e ".[dev]"
pytest

# Full GPU simulation stack (Linux / WSL2 with CUDA)
uv pip install -e ".[sim,cuda]"
python scripts/train.py --exp exp01_reaction_wheel_cube --phase 0 --num-envs 2048 --render
```

---

## References & Ecosystem

- **MuJoCo & MJX:** [`google-deepmind/mujoco`](https://github.com/google-deepmind/mujoco)
- **MuJoCo Playground:** [`google-deepmind/mujoco_playground`](https://github.com/google-deepmind/mujoco_playground)
- **Reaction-Wheel Cube Hardware:** [`HooligansNext/Balancing-Cube`](https://github.com/HooligansNext/Balancing-Cube) & ETH Zurich *Cubli*
- **Companion Integrations:** Designed to export clean MP4 rollouts and JSON telemetry for downstream video composition pipelines and embedded/ROS 2 sim-to-real deployment (see [`docs/references.md`](docs/references.md)).
