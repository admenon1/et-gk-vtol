"""Independent hard validation of full-state candidate trajectories."""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
from jax import Array

from gatekeeper.environment import SphereObstacleField3D
from gatekeeper.models.vtol_closed_loop import (
    CONTROL_DT,
    PHYSICS_SUBSTEPS,
    ReferenceSequence,
    Rollout,
)
from gatekeeper.terminal_set import HoverTerminalSet


@dataclass(frozen=True)
class ValidationResult:
    valid: bool
    reason: str
    minimum_clearance: float
    terminal_center_clearance: float
    terminal_metric: float


def _commands_are_valid(commands: np.ndarray) -> bool:
    if commands.ndim != 2 or commands.shape[1] != 8:
        return False

    motors = commands[:, :5]
    surfaces = commands[:, 5:8]

    tolerance = 1e-6
    return bool(
        np.all(motors >= -tolerance)
        and np.all(motors <= 1.0 + tolerance)
        and np.all(np.abs(surfaces) <= 1.0 + tolerance)
    )


def validate_trajectory(
    initial_state: Array,
    references: ReferenceSequence,
    rollout: Rollout,
    environment: SphereObstacleField3D,
    terminal_set: HoverTerminalSet,
    *,
    deviation_slope: float = 0.0,
) -> ValidationResult:
    """Validate collision safety and terminal-set membership.

    Validation is independent of the optimizer objective. Collision clearance
    is checked at every 2 ms RK4 state returned by the rollout.
    """
    if not np.isfinite(deviation_slope) or deviation_slope < 0:
        raise ValueError("deviation_slope must be finite and nonnegative")

    initial = np.asarray(initial_state)
    dense_states = np.asarray(rollout.dense_states)
    commands = np.asarray(rollout.commands)

    if initial.shape != (21,):
        raise ValueError("initial_state must have shape (21,)")
    if dense_states.ndim != 3 or dense_states.shape[1:] != (PHYSICS_SUBSTEPS, 21):
        raise ValueError(
            f"rollout.dense_states must have shape (n_control_steps, {PHYSICS_SUBSTEPS}, 21)"
        )
    if references.position.shape[0] != dense_states.shape[0]:
        raise ValueError("reference and rollout lengths do not match")

    finite = (
        np.isfinite(initial).all()
        and np.isfinite(dense_states).all()
        and np.isfinite(commands).all()
        and np.isfinite(np.asarray(references.terminal_center)).all()
    )
    if not finite:
        return ValidationResult(
            valid=False,
            reason="nonfinite_trajectory",
            minimum_clearance=-np.inf,
            terminal_center_clearance=-np.inf,
            terminal_metric=np.inf,
        )

    flattened = dense_states.reshape((-1, 21))
    physics_dt = CONTROL_DT / PHYSICS_SUBSTEPS
    times = physics_dt * np.arange(1, flattened.shape[0] + 1)

    initial_clearance = float(environment.minimum_clearance(jnp.asarray(initial[:3])))
    path_clearances = np.asarray(environment.minimum_clearance(jnp.asarray(flattened[:, :3])))
    robust_path_clearances = path_clearances - deviation_slope * times

    minimum_clearance = float(min(initial_clearance, np.min(robust_path_clearances)))

    total_time = float(times[-1])
    terminal_center_clearance = float(
        environment.minimum_clearance(references.terminal_center)
        - terminal_set.position_radius
        - deviation_slope * total_time
    )
    terminal_metric = float(
        terminal_set.metric(
            rollout.final_state,
            references.terminal_center,
        )
    )

    if initial_clearance < 0:
        reason = "unsafe_initial_state"
    elif np.any(robust_path_clearances < 0):
        reason = "path_collision"
    elif terminal_center_clearance < 0:
        reason = "unsafe_terminal_center"
    elif not terminal_set.contains(
        rollout.final_state,
        references.terminal_center,
    ):
        reason = "terminal_state_outside_set"
    elif not _commands_are_valid(commands):
        reason = "invalid_actuator_command"
    else:
        reason = "valid"

    return ValidationResult(
        valid=reason == "valid",
        reason=reason,
        minimum_clearance=minimum_clearance,
        terminal_center_clearance=terminal_center_clearance,
        terminal_metric=terminal_metric,
    )
