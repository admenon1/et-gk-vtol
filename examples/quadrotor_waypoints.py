"""Fly a Crazyflie between four positions using the built-in Mellinger controller."""

import argparse
import os
from pathlib import Path

import numpy as np

from examples._output import save_trajectory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--duration", type=float, default=20.0, help="Total simulation time in seconds"
    )
    parser.add_argument("--output", type=Path, default=Path("runs/quadrotor_waypoints.csv"))
    parser.add_argument("--plot", action="store_true", help="Also save a PNG beside the CSV")
    args = parser.parse_args()
    if not np.isfinite(args.duration) or args.duration < 0.01:
        parser.error("--duration must be at least 0.01 seconds and finite")

    # Set the backend before Crazyflow creates any JAX arrays.
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    from crazyflow import Control, Dynamics, Sim

    sim = Sim(
        drone="cf2x_L250",
        dynamics=Dynamics.first_principles,
        control=Control.state,
        freq=500,
        state_freq=100,
        attitude_freq=500,
        device="cpu",
        enable_mjx=True,
    )
    # Each target is held for one quarter of the requested duration, with zero desired velocity.
    waypoints = np.array([[0.0, 0.0, 1.0], [0.5, 0.0, 1.0], [0.5, 0.5, 1.25], [0.0, 0.5, 1.25]])
    command = np.zeros((1, 1, 13))
    # Command order: position3, velocity3, acceleration3, yaw, body rates3.
    n_steps = round(args.duration * sim.control_freq)
    samples = []
    try:
        sim.reset()
        for index in range(n_steps):
            target = waypoints[min(index * len(waypoints) // n_steps, len(waypoints) - 1)]
            command[..., :3] = target
            sim.state_control(command)
            sim.step(sim.freq // sim.control_freq)
            position = np.asarray(sim.data.states.pos[0, 0])
            velocity = np.asarray(sim.data.states.vel[0, 0])
            samples.append(np.r_[(index + 1) / sim.control_freq, position, target, velocity])
            sim.render(mode="human")
    finally:
        sim.close()

    save_trajectory(np.asarray(samples), args.output, args.plot, "Crazyflie point navigation")


if __name__ == "__main__":
    main()
