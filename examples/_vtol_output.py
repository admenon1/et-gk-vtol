"""Save and plot the transition example, including actual actuator states."""

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from crazyflow.control.vtol_flight import FlightPlan


def save_flight(
    times: np.ndarray,
    states: np.ndarray,
    commands: np.ndarray,
    targets: np.ndarray,
    velocities: np.ndarray,
    blends: np.ndarray,
    plan: "FlightPlan",
    output: Path,
    plot: bool,
) -> None:
    """Write complete states/commands and plot speed, altitude, and propulsion."""
    boundaries = [plan.initial_hover, plan.cruise_start, plan.deceleration_start, plan.hover_start]
    phases = np.searchsorted(boundaries, times, side="right")
    actuator_names = ("lift1", "lift2", "lift3", "lift4", "pusher", "elevator", "aileron", "rudder")
    header = [
        "time_s",
        "x_m",
        "y_m",
        "z_m",
        "target_x_m",
        "target_y_m",
        "target_z_m",
        "vx_m_s",
        "vy_m_s",
        "vz_m_s",
        "target_vx_m_s",
        "target_vy_m_s",
        "target_vz_m_s",
        "qx",
        "qy",
        "qz",
        "qw",
        "wx_rad_s",
        "wy_rad_s",
        "wz_rad_s",
        *[f"state_{name}" for name in actuator_names],
        *[f"command_{name}" for name in actuator_names],
        "transition",
        "phase_id",
    ]
    samples = np.column_stack(
        (
            times,
            states[:, :3],
            targets,
            states[:, 7:10],
            velocities,
            states[:, 3:7],
            states[:, 10:13],
            states[:, 13:21],
            commands,
            blends,
            phases,
        )
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(output, samples, delimiter=",", header=",".join(header), comments="")
    phase_labels = ["Hover", "Accelerate", "Cruise", "Decelerate", "Hover"]
    segments = list(zip([0, *boundaries], [*boundaries, plan.duration], phase_labels))
    print(
        "Phases: "
        + "; ".join(f"{label.lower()} {start:g}–{end:g} s" for start, end, label in segments)
    )
    print(f"Simulated {times[-1]:.2f} s")
    cruise = (times >= plan.cruise_start + 4) & (times < plan.deceleration_start)
    if np.any(cruise):
        print(f"Cruise forward speed: {np.mean(states[cruise, 7]):.2f} m/s")
        print(f"Cruise mean lift-motor state: {np.mean(states[cruise, 13:17]):.4f}")
        print(f"Cruise mean pusher state: {np.mean(states[cruise, 17]):.4f}")
    print(f"Altitude range: {states[:, 2].min():.2f}–{states[:, 2].max():.2f} m")
    print(f"Final position: {states[-1, :3].round(3)} m")
    print(f"Final target:   {targets[-1].round(3)} m")
    print(f"Final tracking error: {np.linalg.norm(states[-1, :3] - targets[-1]):.4f} m")
    print(f"Final speed: {np.linalg.norm(states[-1, 7:10]):.4f} m/s")
    if times[-1] < plan.duration:
        print("Partial flight: increase --duration or omit it to complete the full cycle.")
    print(f"CSV: {output}")
    if not plot:
        return

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=True, layout="constrained")
    figure.suptitle("Babyshark: hover → cruise → hover")
    axes[0].plot(times, states[:, 0], label="Actual")
    axes[0].plot(times, targets[:, 0], "--", label="Reference")
    axes[0].set(ylabel="Forward position (m)")
    axes[1].plot(times, states[:, 7], label="Actual")
    axes[1].plot(times, velocities[:, 0], "--", label="Reference")
    axes[1].set(ylabel="Forward speed (m/s)")
    axes[2].plot(times, states[:, 2], label="Actual")
    axes[2].plot(times, targets[:, 2], "--", label="Reference")
    axes[2].set(ylabel="Altitude (m)")
    axes[3].plot(times, states[:, 13:17].mean(axis=1), label="Lift motors (mean)")
    axes[3].plot(times, states[:, 17], label="Pusher")
    axes[3].set(ylabel="Normalized motor state", xlabel="Time (s)")
    for axis in axes:
        for boundary in boundaries:
            if boundary < times[-1]:
                axis.axvline(boundary, color="0.5", linestyle=":", linewidth=0.8)
        axis.grid(alpha=0.25)
        axis.legend(loc="best")
    for start, end, label in segments:
        if start < times[-1]:
            axes[0].text(
                (start + min(end, times[-1])) / 2,
                1.02,
                label,
                ha="center",
                transform=axes[0].get_xaxis_transform(),
            )
    plot_path = output.with_suffix(".png")
    figure.savefig(plot_path, dpi=160)
    plt.close(figure)
    print(f"Plot: {plot_path}")
