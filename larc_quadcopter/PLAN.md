# LARC quadcopter: flying through wind and a dead motor

**Goal:** one learned controller that holds position in gusty wind, keeps control when one motor stops completely, and can be moved onto our real drone step by step.

**Where we are (Dec 29, 2026): it works in simulation on a stand-in drone. Nothing has flown yet.**

| Test flights that pass | Standard autopilot | Our learned policy |
|---|---|---|
| All motors working, 12 m/s wind | 42% | **98%** |
| One motor dead, 6 m/s wind | 0% | **98%** |
| One motor dead, 10 m/s wind | 0% | **82%** |

> **Read this first.** We could not find a parts list or measurements for the LARC drone, so the simulated drone is a stand-in: the Holybro X500 V2 (2.06 kg, 246 mm centre to motor), because PX4's own neural-network module was built around it. Stronger motors than the X500 model were assumed. Everything about the drone is in one file, [`drone.yaml`](drone.yaml). **Measure ours, edit that file, retrain. Do not fly this exact policy on our drone.**

## What to expect after a motor dies

A quadcopter with three motors cannot hold its heading. The unbalanced propeller torque makes it spin, and nothing can stop that. What can be kept is **height, position and which way is up**. In our simulation it settles into a flat spin of about 21 rad/s (about 3 turns per second) while staying near its target. That is success, not a fault. The aim is a controlled descent and landing, not finishing the mission.

## 1. Simulation and training setup

| Item | Setting |
|---|---|
| Physics | Our own rigid-body model in JAX ([`sim.py`](sim.py)): rotor thrust and torque, motor lag, gyroscopic effects, rotor and body drag, off-centre weight |
| Time steps | 200 Hz physics, 100 Hz commands |
| Training | PPO (Brax), 8,192 drones at once, 15 s flights, 3 billion steps (30 minutes on a Colab L4, about 1.4 credits), then 0.4 billion more at a lower learning rate |
| Network | 88 inputs, two layers of 128, 4 outputs. 111 KB as 32-bit numbers |
| Critic | Sees the true wind, motor health and drone properties during training only. The flying policy never does |
| Wind | Steady 0 to 10 m/s from any direction, plus gusts of 10 to 30% of that, plus random twisting |
| Failures | 65% of flights lose one motor completely, 15% lose part of one, 20% stay healthy. Any motor, any time |
| Goals | Hover, or follow a target descending at 0.3 to 1.0 m/s |
| Test simulator | A second, separate one in MuJoCo with real spinning rotor bodies, 1 kHz, and Dryden-style turbulence ([`evaluate.py`](evaluate.py)) |

**Randomised for every simulated drone**, so the policy tolerates our model being wrong:

| Property | Range |
|---|---|
| Mass | ±8% |
| Inertia | ±15% per axis |
| Thrust | −10% to +8% overall (battery sag), ±5% per motor |
| Propeller torque | ±20% |
| Motor lag | 0.6 to 1.6 times nominal |
| Drag | 0.5 to 1.6 times; yaw drag 0.4 to 2.5 times |
| Centre of mass | up to 6 mm off on each axis |
| Extra command delay | 0 to 10 ms |

## 2. Sensors and inputs

The policy gets 88 numbers every 10 ms, all in the drone's own axes, so they stay steady while it spins.

| Inputs | What | Real source (PX4 topic) | Noise in training |
|---|---|---|---|
| 3 | Target minus position, capped at 2 m | GPS or motion capture through EKF2 (`vehicle_local_position`) | 1 cm jitter plus slow drift |
| 3 | Velocity minus target velocity | `vehicle_local_position` | 0.05 m/s |
| 3 | Which way is up | `vehicle_attitude` | about 1.5° |
| 3 | Rotation rate | `vehicle_angular_velocity` | 0.05 rad/s, small bias, clipped at 2000°/s |
| 2 | Heading error (sine, cosine) | `vehicle_attitude` | as attitude |
| 4 | Last command | the policy itself | none |
| 70 | Rotation rate and command for the last 10 steps (0.1 s) | stored by our module | as above |

It is **not told that a motor failed**. It works it out from the gap between what it commanded and how the drone turned, which is what the last 70 inputs are for. ESC telemetry is not an input, but log it: it is the clearest proof of which motor stopped.

## 3. Motor commands

Four numbers in −1 to 1, one per motor, in PX4 order: **1 front right, 2 rear left, 3 front left, 4 rear right**.

- Thrust fraction = (output + 1) / 2, so −1 is off and 1 is full thrust.
- Thrust grows with speed squared, so rotor speed = maximum speed × √(thrust fraction).
- On the drone these go to PX4's `actuator_motors` topic, replacing PX4's own attitude and rate controllers and its mixer. Set `THR_MDL_FAC` from the thrust-stand curve so PX4's 0 to 1 means thrust.

## 4. Rewards and failure cases

Points per 10 ms step (exact code: `QuadEnv.step` in [`train.py`](train.py)):

| Term | Points | Why |
|---|---|---|
| Close to target (tight, 0.3 m) | up to +0.6 | precise hold |
| Close to target (wide, 1.2 m) | up to +0.6 | pulls it back after a failure |
| Within 8 m | up to +0.4 | always something to gain by returning |
| Speed matches target speed | up to +0.3 | no overshoot, smooth descent |
| Level | up to +0.2 | |
| Heading held, no spin (**healthy only**) | up to +0.3 | not asked for once a motor is dead |
| Not below target height | up to +1.0 | dropping is what hits the ground |
| Roll and pitch rate | −0.01 × rate² | no thrashing |
| Command jumps | −0.05 × change² | kinder to motors and ESCs |
| Crash | −40 and the flight ends | |

One lesson worth keeping: an early version *subtracted* points for losing height, and the policy learned to crash quickly because that cost less. Paying a bonus for keeping height fixed it.

**Counts as a crash in training:** more than 8 m from target, faster than 15 m/s, tipped past about 107°, spinning faster than 45 rad/s, or invalid numbers.

## 5. How progress is measured

Every candidate policy flies the same test grid in the **second** simulator, on drones with random mass, motors and drag it has not seen, with all four motors taking turns to fail.

**Pass mark, healthy:** never more than 1 m from target after the first 2 s.
**Pass mark, one motor dead:** never flips, loses less than 3 m of height, and stays within 2 m of the target from 3 s after the failure.

### Results so far
40 flights per row, one motor dead 4 s into the flight. Full data: `runs/larc/report/results.json`.

| Average wind | Learned, 4 motors | Standard, 4 motors | Learned, 1 dead | Standard, 1 dead | Typical height lost (learned) |
|---|---|---|---|---|---|
| 0 m/s | 100% | 100% | 98% | 0% | 0.6 m |
| 4 m/s | 100% | 100% | 98% | 0% | 0.7 m |
| 6 m/s | 100% | 100% | 98% | 0% | 0.6 m |
| 8 m/s | 100% | 98% | 90% | 0% | 0.6 m |
| 10 m/s | 100% | 85% | 82% | 0% | 0.6 m |
| 12 m/s | 98% | 42% | 60% | 0% | 1.2 m |
| 14 m/s | 85% | 15% | 38% | 0% | 1.8 m |

- Holding for a full minute with a dead motor in 6 m/s wind: 98%.
- Following a 0.7 m/s descent with a dead motor: 98%. Touchdown itself is not simulated.
- One motor weakened to 20–80% instead of dead: 100%.
- 98% means 39 of 40, so treat differences of a few percent as noise.
- "Standard" is our own cascaded controller built like a normal autopilot, not PX4 itself. It is given perfect position and speed readings, so it has the easier job, and it does not know a motor failed.

Track these for each new version: pass rate at 0, 4, 8 and 12 m/s, median height lost, and time spent at full throttle.

## 6. Hardware and safety limits

### The drone must be strong enough
With one motor dead, the motor opposite it must almost switch off to keep the drone level, so **two motors carry nearly all the weight**. That needs a thrust-to-weight ratio of at least 2.0 with zero margin, by simple physics.

We tested the same policy on drones with weaker and stronger motors (one dead, 4 m/s wind):

| Thrust-to-weight | 2.06 | 2.18 | 2.31 | 2.44 | 2.57 | 2.70 | 2.83 and up |
|---|---|---|---|---|---|---|---|
| Flights that pass | 8% | 28% | 57% | 82% | 98% | 98% | 100% |
| Typical height lost | hits the ground | 4.2 m | 1.8 m | 1.3 m | 0.7 m | 0.3 m | 0.1 m |

**Target 2.8 or more on a full battery, and do not go below 2.6 on a part-used one.** This is the most important number in the plan.

**Before anything else, weigh the drone ready to fly and measure one motor on a thrust stand.** If four times that thrust is less than 2.8 times the weight, fit bigger motors or props, use a higher-voltage battery, or cut weight. More training will not fix it. PX4's X500 model works out at about 1.7, which is **too weak**.

### Other limits
| Limit | Value | Why |
|---|---|---|
| Gyro range | 2000°/s (34.9 rad/s) or more | the spin must stay readable; check the IMU setting |
| Flight controller | Pixhawk 6C class (`px4_fmu-v6c`) | PX4 lists a neural build for it. Older boards may lack flash space |
| Battery | no failure tests below 40% charge | thrust falls as voltage drops |
| Position source | motion capture or RTK first, plain GPS last | a GPS off the centre of a spinning drone swings around; compass heading is unreliable in the spin |
| Wind for real tests | half of what simulation passes | margin for what the model gets wrong |
| Height for untethered failure tests | at least 5 m | in simulation 1 in 40 flights still dropped more than 3 m |

### Safety rules
1. Propellers off for all software and motor-order checks.
2. A separate kill switch on the radio, tested before every flight, held by someone who does nothing else.
3. PX4's normal controller stays loaded. Hand over to it when a motor is healthy and any of these happen: tilt over 60°, more than 3 m off target, or an invalid policy output (`larc_policy()` returns −1).
4. **If a motor is really dead, do not hand back to the normal controller.** In our tests it flips every time. Descend on the policy, or cut the motors.
5. Net or tether, and nobody inside the net, until gate 6 is passed. Eye protection for everyone nearby.
6. Geofence and maximum height set in PX4 for every flight.
7. Stop for the day after any unexplained behaviour. Read the log before flying again.
8. **Legal, club to confirm:** our drone is over 250 g, so Transport Canada registration and pilot certification rules apply outdoors. Check the current [drone rules](https://tc.canada.ca/en/aviation/drone-safety) and the [AEAC competition rules](https://www.aerialevolution.ca/student-competition/); we could not load either page to quote them. Ask the university about insurance and indoor space.

## 7. From simulation to the real drone

Each gate must pass before the next one starts.

| Gate | What we do | Pass when |
|---|---|---|
| 1. Measure | Weigh it. Swing test for inertia. Thrust stand for thrust, torque and lag. Hover log with ESC telemetry | `drone.yaml` has no guesses left; simulated hover throttle within 5% of the real one |
| 2. Retrain | Train on our numbers, run the full test grid | at least 95% pass healthy and 90% with one motor dead at 6 m/s |
| 3. PX4 simulation | Put `larc_policy.h` in a copy of PX4's `mc_nn_control` module and run it in PX4's simulator | same behaviour as our tests, including PX4's real position estimator |
| 4. Bench | Props off, drone in hand: tilt it and check the right motors speed up. Time the policy | correct motor order and signs; runs in under 2 ms |
| 5. Tethered, healthy | Short tether over a net, 4 motors, still air, then a fan | 10 flights of 60 s within 0.5 m |
| 6. Tethered, one motor off | Cut one motor by software, height under 2 m | 10 of 10 recover for each motor in turn |
| 7. Free flight in a net | Same, untethered, with descent and landing | 10 of 10 controlled landings |
| 8. Outdoors | Healthy flights in light wind, then failures over soft ground | signed off by the faculty advisor |

**Porting details that will bite:**
- PX4 uses north-east-down and forward-right-down axes. We use up, and forward-left-up. Flip the signs of y and z for body vectors.
- PX4's stock network module takes 15 inputs. Ours takes 88, so `PopulateInputTensor()` must be rewritten and must store the last 10 steps.
- PX4 calls this module experimental and needs Ubuntu 24.04 to build it.
- [`export.py`](export.py) writes the policy as one plain C file with no libraries, which avoids TensorFlow Lite and its flash cost.
- Failsafes that react to spinning or attitude (`FD_FAIL_R`, `FD_FAIL_P`, motor failure detection) can cut the motors in mid-recovery. Review them for gates 6 and 7.

**Has this been done?** Yes, but only in research labs. A 2025 paper reports real flights of a learned controller after complete loss of one rotor, on a Pixhawk 6C mini with an onboard computer and motion capture ([Chen et al.](https://arxiv.org/abs/2503.02649)). Conventional control has flown with rotors removed in wind tunnels at over 8 m/s ([Sun et al.](https://arxiv.org/abs/2002.07837)). Neither was outdoors on plain GPS, so gate 8 is the least proven step.

## 8. Order of work and milestones

Rough estimate for 4 to 6 people working part-time through a term. Parts delays will move it.

| Weeks | Milestone | Who | Done when |
|---|---|---|---|
| 1–2 | Measurements and go/no-go on motor power | Mechanical, electrical | gate 1, plus thrust-to-weight above 2.8 |
| 2–3 | Retrained on our drone | Software | gate 2 |
| 3–5 | Running inside PX4 simulation | Software | gate 3 |
| 4–6 | Net, tether, kill switch, test stand built | Mechanical, safety lead | safety review signed |
| 6–7 | Bench tests | Everyone | gate 4 |
| 7–9 | Healthy tethered flight | Pilot, software | gate 5 |
| 9–11 | One motor off, tethered | Pilot, safety lead | gate 6 |
| 11–13 | Untethered in the net | Pilot, safety lead | gate 7 |
| after | Outdoors, with approvals | Everyone | gate 8 |

**If time is short**, stop after gate 5. A learned controller that beats the standard one in gusts is already a solid result, and it risks far less hardware.

## Running it

```powershell
# train (Colab): open notebooks/larc_quadcopter_colab.ipynb, choose an L4 GPU, run the cells
# then unzip the download into runs/larc and, from the project folder:
uv run --no-project --with-editable . --with mujoco --with matplotlib python larc_quadcopter/evaluate.py --run runs/larc   # about 12 minutes
uv run --no-project --with-editable . --with mujoco --with matplotlib python larc_quadcopter/media.py --run runs/larc
uv run --no-project --with-editable . --with mujoco python larc_quadcopter/export.py --run runs/larc
```

## Sources
- PX4 neural network module: inputs, outputs, supported boards — https://docs.px4.io/main/en/neural_networks/mc_neural_network_control.html
- X500 V2 numbers — https://github.com/PX4/PX4-gazebo-models (`x500_base`, `x500`)
- Learned control after rotor loss, real flights — https://arxiv.org/abs/2503.02649
- Rotor loss in strong wind, conventional control — https://arxiv.org/abs/2002.07837
- Motor delay matters for transfer — https://arxiv.org/abs/2311.13081
