"""Fly the Babyshark VTOL between nearby positions using its lift motors."""

import argparse
import os
from pathlib import Path

import numpy as np

from examples._output import save_trajectory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--duration", type=float, default=60.0, help="Total simulation time in seconds"
    )
    parser.add_argument("--output", type=Path, default=Path("runs/vtol_waypoints.csv"))
    parser.add_argument("--plot", action="store_true", help="Also save a PNG beside the CSV")
    args = parser.parse_args()
    if not np.isfinite(args.duration) or args.duration < 0.01:
        parser.error("--duration must be at least 0.01 seconds and finite")

    # Set the backend before Crazyflow creates any JAX arrays.
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import jax

    from crazyflow import Control, Dynamics, Sim
    from crazyflow.control.vtol import nominal, point_reference
    from crazyflow.dynamics.vtol import initial_state
    from crazyflow.dynamics.vtol.sim import state_vector, with_state_vector

    sim = Sim(
        drone="babyshark",
        dynamics=Dynamics.vtol,
        control=Control.actuator,
        freq=500,
        device="cpu",
        enable_mjx=False,
    )
    model = sim.data.params.model
    waypoints = np.array([[0.0, 0.0, 10.0], [2.0, 0.0, 10.0], [2.0, 2.0, 11.0], [0.0, 0.0, 10.0]])
    references = [jax.device_put(point_reference(target), sim.device) for target in waypoints]
    control = jax.jit(nominal)
    # Commands update at 100 Hz; each interval contains five 500 Hz dynamics steps.
    control_freq = 100
    n_steps = round(args.duration * control_freq)
    samples = []
    try:
        sim.reset()
        start = initial_state(position=tuple(waypoints[0]), model=model)
        sim.data = with_state_vector(sim.data, jax.device_put(start[None, None], sim.device))
        for index in range(n_steps):
            waypoint = min(index * len(waypoints) // n_steps, len(waypoints) - 1)
            state = state_vector(sim.data)[0, 0]
            command = control(state, model, references[waypoint])
            # Actuator order: four lift motors, pusher, elevator, aileron, rudder.
            sim.actuator_control(command[None, None])
            sim.step(sim.freq // control_freq)
            position = np.asarray(sim.data.states.pos[0, 0])
            velocity = np.asarray(sim.data.states.vel[0, 0])
            samples.append(
                np.r_[(index + 1) / control_freq, position, waypoints[waypoint], velocity]
            )
        if not np.isfinite(np.asarray(state_vector(sim.data))).all():
            raise RuntimeError("The final VTOL state contains nonfinite values")
    finally:
        sim.close()

    save_trajectory(np.asarray(samples), args.output, args.plot, "Babyshark point navigation")


if __name__ == "__main__":
    main()
