"""Fly the Babyshark through hover, cruise, and hover, or nearby waypoints."""

import argparse
import os
from pathlib import Path

import numpy as np

from examples._output import save_trajectory
from examples._vtol_output import save_flight


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maneuver", choices=("transition", "waypoints"), default="transition")
    parser.add_argument(
        "--variant", choices=("baseline", "propwash", "coupled"), default="baseline"
    )
    parser.add_argument(
        "--duration", type=float, help="Override total simulation time (default: full maneuver)"
    )
    parser.add_argument("--output", type=Path, help="CSV path (default: runs/vtol_<maneuver>.csv)")
    parser.add_argument("--plot", action="store_true", help="Also save a PNG beside the CSV")
    args = parser.parse_args()
    if args.duration is not None and (not np.isfinite(args.duration) or args.duration < 0.01):
        parser.error("--duration must be at least 0.01 seconds and finite")

    # Set the backend before Crazyflow creates any JAX arrays.
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import jax

    from crazyflow import Control, Dynamics, Sim
    from crazyflow.control.vtol import nominal, point_reference
    from crazyflow.control.vtol_flight import FlightPlan, reference_for_time
    from crazyflow.dynamics.vtol import initial_state, make_model
    from crazyflow.dynamics.vtol.sim import state_vector, with_state_vector

    plan = FlightPlan()
    duration = (
        args.duration
        if args.duration is not None
        else (plan.duration if args.maneuver == "transition" else 60.0)
    )
    output = args.output or Path(f"runs/vtol_{args.maneuver}.csv")
    sim = Sim(
        drone="babyshark",
        dynamics=Dynamics.vtol,
        control=Control.actuator,
        freq=500,
        device="cpu",
        enable_mjx=True,
        vtol_model=make_model(args.variant),
    )
    model = sim.data.params.model
    waypoints = np.array([[0.0, 0.0, 10.0], [2.0, 0.0, 10.0], [2.0, 2.0, 11.0], [0.0, 0.0, 10.0]])
    references = [jax.device_put(point_reference(target), sim.device) for target in waypoints]
    control = jax.jit(nominal)
    flight_reference = jax.jit(reference_for_time)
    # Commands update at 100 Hz; each interval contains five 500 Hz dynamics steps.
    control_freq = 100
    n_steps = round(duration * control_freq)
    times, states, commands, targets, velocities, blends = [], [], [], [], [], []
    try:
        sim.reset()
        start_position = (
            (0.0, 0.0, plan.altitude) if args.maneuver == "transition" else tuple(waypoints[0])
        )
        start = initial_state(position=start_position, model=model)
        sim.data = with_state_vector(sim.data, jax.device_put(start[None, None], sim.device))
        for index in range(n_steps + 1):
            time = index / control_freq
            waypoint = min(index * len(waypoints) // n_steps, len(waypoints) - 1)
            reference = (
                flight_reference(time) if args.maneuver == "transition" else references[waypoint]
            )
            state = state_vector(sim.data)[0, 0]
            command = control(state, model, reference)
            times.append(time)
            states.append(np.asarray(state))
            commands.append(np.asarray(command))
            targets.append(np.asarray(reference.position))
            velocities.append(np.asarray(reference.velocity))
            blends.append(float(reference.transition))
            # Actuator order: four lift motors, pusher, elevator, aileron, rudder.
            if index < n_steps:
                sim.actuator_control(command[None, None])
                sim.step(sim.freq // control_freq)
            sim.render(mode="human", width=3840, height=2160)
            # Configure camera angles and distance
            sim.viewer.viewer.cam.distance = 5.0     # Distance from the lookat target (meters)
            sim.viewer.viewer.cam.azimuth = 130.0      # Rotation around the target (degrees, 0-360)
            sim.viewer.viewer.cam.elevation = -30.0   # Camera tilt angle (degrees, negative looks down)
            sim.viewer.viewer.cam.lookat[:] = state[:3]
    finally:
        sim.close()

    times, states, commands = np.asarray(times), np.asarray(states), np.asarray(commands)
    targets, velocities = np.asarray(targets), np.asarray(velocities)
    if not np.isfinite(states).all() or not np.isfinite(commands).all():
        raise RuntimeError("The VTOL flight contains nonfinite states or commands")
    if args.maneuver == "transition":
        save_flight(
            times,
            states,
            commands,
            targets,
            velocities,
            np.asarray(blends),
            plan,
            output,
            args.plot,
        )
    else:
        samples = np.column_stack((times, states[:, :3], targets, states[:, 7:10]))
        save_trajectory(samples, output, args.plot, "Babyshark point navigation")


if __name__ == "__main__":
    main()
