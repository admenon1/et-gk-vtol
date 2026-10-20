"""Trajectory output shared by the waypoint examples."""

from pathlib import Path

import numpy as np


def save_trajectory(samples: np.ndarray, output: Path, plot: bool, title: str) -> None:
    """Save time, position, target, and velocity; optionally draw a PNG."""
    if not np.isfinite(samples).all():
        raise RuntimeError("The trajectory contains nonfinite values")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        output,
        samples,
        delimiter=",",
        header="time_s,x_m,y_m,z_m,target_x_m,target_y_m,target_z_m,vx_m_s,vy_m_s,vz_m_s",
        comments="",
    )
    error = np.linalg.norm(samples[-1, 1:4] - samples[-1, 4:7])
    print(f"Simulated {samples[-1, 0]:.2f} s")
    print(f"Final position: {samples[-1, 1:4].round(3)} m")
    print(f"Final target:   {samples[-1, 4:7].round(3)} m")
    print(f"Final tracking error: {error:.4f} m")
    print(f"CSV: {output}")

    if plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        figure = plt.figure(figsize=(11, 4.5), layout="constrained")
        trajectory = figure.add_subplot(1, 2, 1, projection="3d")
        trajectory.plot(*samples[:, 1:4].T, label="Vehicle")
        trajectory.plot(*samples[:, 4:7].T, "--", label="Target")
        targets = np.unique(samples[:, 4:7], axis=0)
        trajectory.scatter(*targets.T, marker="x", color="tab:orange")
        trajectory.set(xlabel="x (m)", ylabel="y (m)", zlabel="z (m)", title=title)
        trajectory.legend()
        coordinates = figure.add_subplot(1, 2, 2)
        for axis, label in enumerate(("x", "y", "z")):
            line = coordinates.plot(samples[:, 0], samples[:, 1 + axis], label=label)[0]
            coordinates.plot(
                samples[:, 0], samples[:, 4 + axis], "--", color=line.get_color(), alpha=0.6
            )
        coordinates.set(
            xlabel="Time (s)", ylabel="Position (m)", title="Solid: vehicle; dashed: target"
        )
        coordinates.grid(alpha=0.3)
        coordinates.legend()
        plot_path = output.with_suffix(".png")
        figure.savefig(plot_path, dpi=160)
        plt.close(figure)
        print(f"Plot: {plot_path}")
