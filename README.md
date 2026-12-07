# ET-GK

Reference implementation for **Computationally Efficient and Safe Urban VTOL
Aircraft Flight Under Wind Disturbances via Event-Triggered gatekeeper**. The
repository combines a Crazyflow-based, 21-state Babyshark lift-plus-cruise VTOL
model with time-triggered (TT-GK) and event-triggered (ET-GK) safety filters,
asynchronous replanning, bounded wind disturbances, urban obstacle fields, and a
reduced-order backup NMPC. A nominal controller and Crazyflie quadrotor models
are included for comparison and general aerial-control experiments.

The [paper website](docs/index.html) contains the method overview, fixed-scenario
MuJoCo recordings, plots, and reported randomized-trial results. Its static
source and media are committed under [`docs/`](docs/).

![ET-GK urban VTOL overview](docs/assets/et-gk-overview.svg)

## Install

Use Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/admenon1/et-gk-vtol.git
cd et-gk-vtol
uv sync --python 3.12 --locked --extra examples
```

This creates `.venv`, installs the local `crazyflow` and `gatekeeper` packages in
editable mode, and installs the plotting and development tools. `uv.lock` records
the dependencies. The numerical examples default to JAX on CPU and include JAX
compilation on startup. MuJoCo viewer and video examples also require a working
OpenGL backend; the randomized benchmark is headless.

For pip instead:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[examples]'
```

For CUDA 12 on Linux, add `--extra gpu` to `uv sync`. JAX is pinned to 0.11.1
and MuJoCo to 3.12.0. Import `crazyflow` before SciPy; if another library imports
SciPy first, set `SCIPY_ARRAY_API=1` before starting Python.

## Run the urban gatekeeper example

The main example executes the full Babyshark dynamics in a city scene with tall
building constraints and bounded, filtered random wind:

```bash
uv run python -m examples.vtol_tt_gk --duration 60 --plot
```

It defaults to asynchronous ET-GK. Set `GATEKEEPER_MODE` near the top of
[`examples/vtol_tt_gk.py`](examples/vtol_tt_gk.py) to `"nominal"`, `"tt"`, or
`"et"`, and set `EXECUTION_MODE` to `"sync"` or `"async"`. The same file
contains the start, goal, buildings, wind, gatekeeper period, compute-time bound,
recording, and camera settings.

The run reports collisions, clearance, loop and gatekeeper computation time,
backup usage, and full-search frequency. It writes the requested trajectory CSV
and optional PNG. With the default `RECORD = True`, it also records a MuJoCo MP4
and periodic vector SVG snapshots at the paths configured in that file. Rendering
requires an available MuJoCo OpenGL backend.

### Compare nominal, TT-GK, and ET-GK

The headless benchmark evaluates paired scenarios with the same initial
condition, goal, buildings, and wind realization for each algorithm:

```bash
uv run python -m examples.benchmark_vtol_gk \
  --n-trials 5 \
  --algorithms nominal tt_gk et_gk \
  --execution-mode async \
  --plot
```

By default it creates jittered urban scenarios balanced between clear and
obstructed direct routes. Use `--scenario-mode fixed --n-trials 1` to reproduce
the demonstrated layout, `--no-wind` to disable disturbances, or
`--execution-mode sync` for blocking searches. Results are saved under
`runs/vtol_benchmark/` as per-run and summary CSVs, scenario JSON, optional PNGs,
and, for a single three-algorithm scenario, trajectory and gatekeeper-time SVGs.
Scenarios without a valid initial gatekeeper plan are discarded for every method
so comparisons remain paired.

Run `--help` for all duration, optimizer, seed, compute-bound, and output options.
The checked-in [`docs/index.html`](docs/index.html) reports the 50-trial study
used by the paper website; it is a recorded result, not regenerated when the site
is opened. In those paired asynchronous trials, the nominal policy collided in
26/50 cases, while TT-GK and ET-GK had no collisions. ET-GK reduced mean full
switching-time searches from 106.96 to 36.96 (65.4%) and mean gatekeeper time per
sample from 56.558 ms to 31.623 ms (44.1%); two TT-GK trials and one ET-GK trial
timed out without violating a safety constraint.

### Calibrate the wind-deviation bound

Candidate validation tightens path clearance linearly in time using an empirical
wind-deviation slope. Re-estimate the slope for the configured wind limits with:

```bash
uv run python -m examples.calibrate_vtol_wind_beta \
  --trials 50 \
  --seed 7 \
  --safety-factor 1.2
```

The script prints the empirical and safety-factored slopes. Apply a newly
calibrated value to `DEVIATION_SLOPE` in the gatekeeper example and benchmark.

## Run the nominal flight examples

```bash
uv run python -m examples.quadrotor_waypoints --plot
uv run python -m examples.vtol_waypoints --plot
```

These examples open a live MuJoCo viewer, save a trajectory CSV, and optionally
save a PNG. The quadrotor follows nearby position targets. The default VTOL run
starts in hover at 30 m, transitions to wingborne forward flight at 21 m/s, then
slows down and hovers at its destination. It runs for 64 simulated seconds:

| Time (s) | Flight phase |
| --- | --- |
| 0–4 | Hover on lift motors |
| 4–16 | Accelerate and transfer lift to the wing |
| 16–28 | Cruise with pusher propulsion and control surfaces |
| 28–48 | Decelerate and return to lift-rotor flight |
| 48–64 | Settle into hover at `(588, 0, 30)` m |

The VTOL run saves `runs/vtol_transition.csv` and, with `--plot`, a PNG showing
position, speed, altitude, and actual lift/pusher motor states. The CSV includes
the full 21-state vehicle state, eight controller commands, reference motion,
and phase IDs `0` through `4` in the table's order. A display and working OpenGL
backend are needed for the live viewer.

The original low-speed VTOL waypoint example remains available:

```bash
uv run python -m examples.vtol_waypoints --maneuver waypoints --plot
```

Use `--variant propwash` or `--variant coupled` to try the other aerodynamic
models. `--duration` changes the simulation end time without rescaling the flight
schedule; omit it to complete the full maneuver. Use `--help` for output options.

## Gatekeeper design

The `gatekeeper` package operates on the same full nonlinear VTOL dynamics used
for execution:

- `ReferenceNMPC` optimizes a bounded acceleration sequence with a reduced
  position/velocity model. It materializes the result as a 10 s maneuver and
  10 s terminal hover reference, then rolls that reference through the full
  controller and 21-state aircraft model.
- `TTGatekeeper` searches candidate nominal-to-backup switching times from latest
  to earliest and commits the latest candidate that passes independent hard
  validation. If no new candidate is valid, the previously committed plan stays
  active.
- Validation checks every 2 ms RK4 state for obstacle clearance, verifies motor
  and surface bounds, and requires the final state to lie in a numerically checked
  local hover terminal set.
- Spherical and axis-aligned cuboid obstacle fields conservatively inflate each
  obstacle by the Babyshark's 1.328 m enclosing radius plus a configurable safety
  margin (0.5 m by default).
- ET-GK uses the remaining committed switching time and a computation-time bound
  to skip unnecessary searches. `AsyncGatekeeper` runs a search in one background
  worker, trims a completed candidate by the elapsed execution time, and validates
  it again before committing it.
- A nonzero `deviation_slope` further tightens path and terminal clearance as a
  function of prediction time to account for bounded wind-model deviation.

The nominal and backup reference trackers both execute at 100 Hz; each control
interval contains five 500 Hz VTOL dynamics steps. The urban examples use a
12 m/s nominal cruise reference and cuboid building geometry.

The principal public types are `TTGatekeeper`, `TTGatekeeperConfig`,
`ReferenceNMPC`, `ReferenceNMPCConfig`, `HoverTerminalSet`,
`SphereObstacleField3D`, and `validate_trajectory`. Cuboid environments and the
asynchronous wrapper are available from `gatekeeper.environment` and
`gatekeeper.async_gatekeeper`, respectively.

## Paper website and comparison media

Serve the static site locally from the repository root:

```bash
uv run python -m http.server 8000 --directory docs
```

Then open `http://localhost:8000`. The website embeds the checked-in nominal,
TT-GK, and ET-GK MuJoCo recordings and their poster images. To render new
fixed-scenario web sources without changing the main example, run:

```bash
uv run python -m examples.render_vtol_web_comparison \
  --mode et \
  --execution-mode async \
  --output runs/web/mujoco-et-gk.mp4
```

`--mode` accepts `nominal`, `tt`, or `et`. The wrapper fixes the paper scenario,
uses a web-resolution renderer, adds the event-status overlay for gatekeeper
runs, and also writes a CSV beside the MP4. Use `--help` to change duration,
optimizer iterations, frame rate, and resolution.

## Dynamics models

Both vehicles use SI units, world coordinates with **z up**, a **forward-left-up
(FLU)** body frame, and quaternions in **xyzw** order. Positions and linear
velocities are in the world frame; angular velocities are in the body frame.

### Quadrotor

The default `Dynamics.first_principles` model uses Newton-Euler rigid-body
equations with gravity, rotor thrust and reaction torque, drag, propeller
gyroscopic effects, and motor dynamics. Its state contains position (3),
quaternion (4), linear velocity (3), body angular velocity (3), and rotor speeds
(4): 17 values in total. The physical input is four rotor speed commands in RPM.

The Crazyflow parameter files retain the `cf21B_500`, `cf2x_L250`, `cf2x_P250`,
and `cf2x_T350` configurations. The fitted `so_rpy`, `so_rpy_rotor`, and
`so_rpy_rotor_drag` models are also available. Physical parameters are in
[`crazyflow/drones/params.toml`](crazyflow/drones/params.toml), with model-specific
parameters under [`crazyflow/dynamics/`](crazyflow/dynamics/).

The waypoint example uses the existing Mellinger position/attitude controller.
Its 13-value state command is
`[x, y, z, vx, vy, vz, ax, ay, az, yaw, roll_rate, pitch_rate, yaw_rate]`.
The current position controller uses position, velocity, and yaw.

### VTOL

The Babyshark model combines four lift rotors, a pusher propeller, and elevator,
aileron, and rudder surfaces. The 21-value state is:

| Indices | Quantity |
| --- | --- |
| `0:3` | World position |
| `3:7` | Body-to-world quaternion, xyzw |
| `7:10` | World linear velocity |
| `10:13` | Body angular velocity |
| `13:21` | Eight actuator states |

The eight commands are `[lift1, lift2, lift3, lift4, pusher, elevator, aileron,
rudder]`. Motor commands lie in `[0, 1]` and represent fractions of maximum
squared propeller speed. Surface commands lie in `[-1, 1]` and represent fractions
of physical travel. First-order actuator lags are included in the state.

The [nominal VTOL controller](crazyflow/control/vtol.py) uses **cascaded geometric
PD feedback with aerodynamic feedforward**. Position/velocity errors set desired
acceleration and attitude; attitude/rate errors set desired moments. A forward-speed
schedule blends hover and cruise attitudes, with lift motors, pusher, and control
surfaces sharing the required forces and moments. Commands respect actuator
bounds. There is no integral term or MPC optimization. The smooth flight schedule
is in [`crazyflow/control/vtol_flight.py`](crazyflow/control/vtol_flight.py).

[`crazyflow/dynamics/vtol/model.py`](crazyflow/dynamics/vtol/model.py) provides
`make_model`, `initial_state`, `derivative`, and an RK4 `step`. The default
`baseline` variant includes lift, drag, side force, aerodynamic moments, gravity,
and propeller forces and moments. Optional `propwash` and `coupled` variants add
assumed interaction effects. The model has a nominal mass of 12.14 kg and a
2.5 m wingspan. Wind, mass, and other parameters can be changed through
`make_model` and the returned model's `_replace` method.

The aerodynamic coefficients reference B. P. Graesdal's
[*Full Nonlinear System Identification for a Vertical-Takeoff-and-Landing
Unmanned Aerial Vehicle*](https://ntnuopen.ntnu.no/ntnu-xmlui/handle/11250/2981320),
NTNU, 2021. Motor lag, speed limits, low-speed regularization, and the optional
interaction effects include modeling assumptions; these are documented in the
model source. The supplied procedural airframe mesh is a reference-driven
schematic with a blended fuselage, swept wing, twin motor booms, raised arch
tail, and landing gear; it is not manufacturer CAD or measured geometry.

## Write a controller

`Sim` keeps the Crazyflow object and functional APIs. Arrays have leading
dimensions `(n_worlds, n_drones, ...)`, including single-vehicle simulations.

For a quadrotor controller that outputs rotor speeds:

```python
from crazyflow import Control, Dynamics, Sim
import jax.numpy as jnp

sim = Sim(
    dynamics=Dynamics.first_principles,
    control=Control.rotor_vel,
    enable_mjx=False,
)
sim.reset()
state = sim.data.states
command_rpm = jnp.zeros((1, 1, 4))  # Replace with your controller output.
sim.rotor_vel_control(command_rpm)
sim.step(1)
sim.close()
```

Use `Control.force_torque` with `sim.force_torque_control(...)` for collective
thrust in N and body torques in N m. `Control.attitude` and `Control.state`
provide the existing nominal control layers.

For the VTOL, create `Sim(drone="babyshark", dynamics=Dynamics.vtol,
control=Control.actuator, enable_mjx=False)`. Read its 21-value state using
`crazyflow.dynamics.vtol.sim.state_vector(sim.data)`, compute an eight-value
command, and call `sim.actuator_control(command)` with shape `(1, 1, 8)`.
The VTOL example shows this loop with the nominal controller and a flight reference.
For standalone differentiable rollouts, use `vtol.derivative` or `vtol.step`
directly and batch them with `jax.vmap`.

With `enable_mjx=False`, simulation uses the dynamics without allocating a
MuJoCo scene. To use `sim.render(mode="human")`, construct the simulator with
`enable_mjx=True` and run with a display. Headless image rendering requires a
working OpenGL backend such as EGL or OSMesa. Ground/contact handling in `Sim`
is separate from the standalone vehicle ODEs.

## Repository layout

```text
crazyflow/
  dynamics/       Vehicle equations and parameters
  drones/         Physical parameters, MuJoCo models, and procedural meshes
  control/        Nominal Mellinger and VTOL controllers and flight references
  sim/            Batched simulation, integration, and rendering
  envs/           Basic Gymnasium flight environments
gatekeeper/
  controllers/    Reduced-order backup reference NMPC
  models/         Closed-loop VTOL rollout and bounded-wind helpers
  environment.py  Inflated sphere and cuboid obstacle fields
  terminal_set.py Local hover terminal set
  validation.py   Independent dense-trajectory validation
  tt_gatekeeper.py, async_gatekeeper.py
                  Switching-time search and asynchronous candidate updates
examples/         Flight demos, urban GK simulation, benchmark, and web renderer
docs/             Static paper website, figures, posters, and comparison videos
tests/            Dynamics, simulation, terminal-set, backup, and GK checks
```

Run the checks with:

```bash
uv run pytest
uv run ruff check .
```

The default test suite includes the full hover → cruise → hover cycle for all
three VTOL variants; full-state rollout consistency; obstacle inflation; dense
collision validation; backup NMPC; terminal-set invariance; maximum-switch-time
commitment; and committed-plan fallback. To run focused groups:

```bash
uv run pytest tests/test_vtol_flight.py -q
uv run pytest \
  tests/test_gatekeeper_vtol.py \
  tests/test_gatekeeper_backup.py \
  tests/test_tt_gatekeeper_vtol.py -q
```

## Acknowledgments

The simulator structure and quadrotor models are based on Martin Schuck's
[Crazyflow](https://github.com/learnsyslab/crazyflow). The original MIT license
is retained in [LICENSE](LICENSE).
