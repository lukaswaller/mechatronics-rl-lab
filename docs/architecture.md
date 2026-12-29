# Architecture Guide

`mechatronics-rl-lab` is designed as a multi-experiment sandbox inspired by `google-deepmind/mujoco_playground`: **hardware physics, actuator realism, training, benchmarking, and visual storytelling live in shared `core/`, `training/`, and `visualization/` layers**, while each experiment lives in its own self-contained package under `src/mechatronics_rl_lab/experiments/`.

## Layered Design

```mermaid
flowchart TD
    subgraph Core["Shared Core (src/mechatronics_rl_lab/core)"]
        Reg["Experiment Registry"]
        Base["MJXEnvBase (Brax-compatible)"]
        Act["Actuator Models (Saturation, Back-EMF, Braking)"]
        Sen["IMU & Encoder Sensor Models"]
        DR["Domain Randomization & Impulse Pokes"]
        Cur["Multi-Phase Curriculum"]
    end

    subgraph Exp["Experiments (src/mechatronics_rl_lab/experiments)"]
        E1["exp01_reaction_wheel_cube"]
        E2["exp02_<future_system> (e.g., inverted pendulum, quadruped, Stewart platform)"]
    end

    subgraph Infra["Training & Visuals"]
        PPO["JAX/Brax GPU PPO Trainer"]
        Bench["Compute & SPS Benchmark Tracker"]
        Vis["HUD Overlays, 3D Force Arrows & Progression MP4 Pipeline"]
    end

    Core --> E1
    Core --> E2
    E1 --> PPO
    E1 --> Vis
    PPO --> Bench
    PPO --> Vis
```

## How to Add Experiment 02+

1. Create a new package under `src/mechatronics_rl_lab/experiments/exp02_<name>/`:
   - `assets/<model>.xml` — MuJoCo MJCF model.
   - `config.py` — Dataclass config (physics, hardware limits, rewards, randomization).
   - `env.py` — Subclass `MJXEnvBase` and decorate with `@register_experiment("exp02_<name>")`.
   - `train.py` — Thin entry point delegating to `training.ppo_trainer` and `visualization.progression`.
2. Add a YAML preset in `configs/exp02_<name>.yaml`.
3. Add a Google Colab notebook in `notebooks/exp02_<name>_colab.ipynb`.
4. Add unit tests in `tests/test_exp02_<name>.py`.

Because `core/actuators.py`, `core/sensors.py`, `core/domain_rand.py`, `training/benchmarks.py`, and `visualization/` are experiment-agnostic, new experiments automatically inherit GPU benchmarking, disturbance testing, telemetry HUDs, and progression video generation.
