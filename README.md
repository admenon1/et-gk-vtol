# ET-GK

A Crazyflow-based starting point for aerial vehicle control projects. The repository
contains quadrotor and Babyshark lift-plus-cruise VTOL dynamics, a batched JAX
simulator, and basic flight examples. The examples use nominal tracking
controllers that can be replaced with a student's own controller.

## Install

Use Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/tkkim-robot/et-gk.git
cd et-gk
uv sync --python 3.12 --locked --extra examples
```

This creates `.venv`, installs the local `crazyflow` package in editable mode, and
installs the plotting and development tools. `uv.lock` records the dependencies.
The examples run on CPU without a display or GPU and include JAX compilation
on startup.

For pip instead:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[examples]'
```

For CUDA 12 on Linux, add `--extra gpu` to `uv sync`. JAX is pinned to 0.11.1
and MuJoCo to 3.12.0. Import `crazyflow` before SciPy; if another library imports
SciPy first, set `SCIPY_ARRAY_API=1` before starting Python.

## Run the examples

```bash
uv run python -m examples.quadrotor_waypoints --plot
uv run python -m examples.vtol_waypoints --plot
```

The quadrotor follows nearby position targets. The default VTOL run starts in
hover at 30 m, transitions to wingborne forward flight at 21 m/s, then slows down
and hovers at its destination. It runs for 64 simulated seconds:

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
and phase IDs `0` through `4` in the table's order. No display is needed.

The original low-speed VTOL waypoint example remains available:

```bash
uv run python -m examples.vtol_waypoints --maneuver waypoints --plot
```

Use `--variant propwash` or `--variant coupled` to try the other aerodynamic
models. `--duration` changes the simulation end time without rescaling the flight
schedule; omit it to complete the full maneuver. Use `--help` for output options.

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
model source. The supplied airframe mesh is a schematic visualization.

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
  drones/         Physical parameters, MuJoCo models, and meshes
  control/        Nominal Mellinger and VTOL controllers and flight references
  sim/            Batched simulation, integration, and rendering
  envs/           Basic Gymnasium flight environments
examples/         Quadrotor waypoint and VTOL hover/cruise/hover flights
tests/            Dynamics and simulation checks
```

Run the checks with:

```bash
uv run pytest
uv run ruff check .
```

The default test suite includes the full hover → cruise → hover cycle for all
three VTOL variants, checking altitude, wing-supported cruise, bounded commands,
and final stationary hover. To run only those flight checks:

```bash
uv run pytest tests/test_vtol_flight.py -q
```

## Acknowledgments

The simulator structure and quadrotor models are based on Martin Schuck's
[Crazyflow](https://github.com/learnsyslab/crazyflow). The original MIT license
is retained in [LICENSE](LICENSE).
