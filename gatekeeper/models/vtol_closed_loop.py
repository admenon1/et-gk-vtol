"""Shared full-state VTOL transition used by execution and gatekeeper rollouts."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from crazyflow.control.vtol import (
    VtolReference,
    nominal,
    # smooth_step,
)
from crazyflow.dynamics.vtol import VtolModel, step


STATE_SIZE = 21
CONTROL_SIZE = 8
CONTROL_DT = 0.01
PHYSICS_SUBSTEPS = 5
DEFAULT_BANK_LIMIT = 0.65


class ReferenceSequence(NamedTuple):
    """References sampled at the 100 Hz VTOL-controller rate."""

    position: Array
    velocity: Array
    acceleration: Array
    heading: Array
    transition: Array
    bank_limit: Array
    terminal_center: Array
    maneuver_terminal_velocity: Array


class Rollout(NamedTuple):
    """Full-state closed-loop rollout."""

    final_state: Array
    control_states: Array
    dense_states: Array
    commands: Array


def advance_control_interval(
    state: Array,
    model: VtolModel,
    reference: VtolReference,
    *,
    control_dt: float = CONTROL_DT,
    physics_substeps: int = PHYSICS_SUBSTEPS,
) -> tuple[Array, Array, Array]:
    """Advance one controller interval with a held eight-actuator command.

    The VTOL controller is evaluated once. Its actuator command is then held
    across five RK4 substeps by default, giving 500 Hz internal integration.
    """
    if state.shape != (STATE_SIZE,):
        raise ValueError(f"state must have shape ({STATE_SIZE},)")
    if physics_substeps < 1:
        raise ValueError("physics_substeps must be positive")

    command = nominal(
        state,
        model,
        reference,
    )
    physics_dt = control_dt / physics_substeps

    def physics_step(
        current: Array,
        _: None,
    ) -> tuple[Array, Array]:
        following = step(
            current,
            command,
            model,
            physics_dt,
            substeps=1,
        )
        return following, following

    final_state, dense_states = jax.lax.scan(
        physics_step,
        state,
        None,
        length=physics_substeps,
    )

    return (
        final_state,
        dense_states,
        command,
    )


def rollout_reference_sequence(
    state: Array,
    model: VtolModel,
    references: ReferenceSequence,
    *,
    control_dt: float = CONTROL_DT,
    physics_substeps: int = PHYSICS_SUBSTEPS,
) -> Rollout:
    """Roll out a complete reference sequence through the 21-state plant."""
    n_steps = references.position.shape[0]
    expected_vector_shape = (
        n_steps,
        3,
    )

    if references.position.shape != (expected_vector_shape):
        raise ValueError("reference position shape mismatch")
    if references.velocity.shape != (expected_vector_shape):
        raise ValueError("reference velocity shape mismatch")
    if references.acceleration.shape != (expected_vector_shape):
        raise ValueError("reference acceleration shape mismatch")
    if references.heading.shape != (n_steps,):
        raise ValueError("reference heading shape mismatch")
    if references.transition.shape != (n_steps,):
        raise ValueError("reference transition shape mismatch")
    if references.bank_limit.shape != (n_steps,):
        raise ValueError("reference bank_limit shape mismatch")
    if n_steps < 1:
        raise ValueError("reference sequence must contain at least one step")

    def control_step(
        current: Array,
        values: tuple[
            Array,
            Array,
            Array,
            Array,
            Array,
            Array,
        ],
    ) -> tuple[
        Array,
        tuple[Array, Array],
    ]:
        (
            position,
            velocity,
            acceleration,
            heading,
            transition,
            bank_limit,
        ) = values

        reference = VtolReference(
            position,
            velocity,
            acceleration,
            heading,
            transition,
            bank_limit,
        )

        following, dense, command = advance_control_interval(
            current,
            model,
            reference,
            control_dt=control_dt,
            physics_substeps=(physics_substeps),
        )

        return (
            following,
            (dense, command),
        )

    (
        final_state,
        (
            dense_states,
            commands,
        ),
    ) = jax.lax.scan(
        control_step,
        state,
        (
            references.position,
            references.velocity,
            references.acceleration,
            references.heading,
            references.transition,
            references.bank_limit,
        ),
    )

    return Rollout(
        final_state=final_state,
        control_states=(dense_states[:, -1, :]),
        dense_states=dense_states,
        commands=commands,
    )


def point_reference_sequence(
    position: Array,
    n_steps: int,
    *,
    heading: float = 0.0,
) -> ReferenceSequence:
    """Construct a stationary reference held for ``n_steps`` controller ticks."""
    if n_steps < 1:
        raise ValueError("n_steps must be positive")

    position = jnp.asarray(
        position,
        dtype=jnp.float32,
    )

    if position.shape != (3,):
        raise ValueError("position must have shape (3,)")

    positions = jnp.broadcast_to(
        position,
        (n_steps, 3),
    )
    zeros = jnp.zeros_like(positions)

    return ReferenceSequence(
        position=positions,
        velocity=zeros,
        acceleration=zeros,
        heading=jnp.full(
            (n_steps,),
            heading,
            dtype=position.dtype,
        ),
        transition=jnp.zeros(
            (n_steps,),
            dtype=position.dtype,
        ),
        bank_limit=jnp.full(
            (n_steps,),
            DEFAULT_BANK_LIMIT,
            dtype=position.dtype,
        ),
        terminal_center=position,
        maneuver_terminal_velocity=(
            jnp.zeros(
                (3,),
                dtype=position.dtype,
            )
        ),
    )


def goal_reference_sequence(
    state: Array,
    goal: Array,
    n_steps: int,
    *,
    cruise_speed: float,
    capture_distance: float,
) -> ReferenceSequence:
    """Create a simple cruise-then-position-capture reference."""
    if state.shape != (STATE_SIZE,):
        raise ValueError(f"state must have shape ({STATE_SIZE},)")
    if n_steps < 1:
        raise ValueError("n_steps must be positive")
    if cruise_speed <= 0.0:
        raise ValueError("cruise_speed must be positive")
    if capture_distance <= 0.0:
        raise ValueError("capture_distance must be positive")

    goal = jnp.asarray(
        goal,
        dtype=state.dtype,
    )

    if goal.shape != (3,):
        raise ValueError("goal must have shape (3,)")

    displacement = goal - state[:3]
    distance = jnp.linalg.norm(displacement)

    direction = jnp.where(
        distance > 1e-6,
        displacement
        / jnp.maximum(
            distance,
            1e-6,
        ),
        jnp.zeros(
            (3,),
            dtype=state.dtype,
        ),
    )

    def reference_step(
        remaining_distance: Array,
        _: None,
    ) -> tuple[
        Array,
        tuple[Array, Array],
    ]:
        cruise_active = remaining_distance > capture_distance

        moving_position = goal - remaining_distance * direction

        position = jnp.where(
            cruise_active,
            moving_position,
            goal,
        )

        velocity = jnp.where(
            cruise_active,
            cruise_speed * direction,
            jnp.zeros(
                (3,),
                dtype=state.dtype,
            ),
        )

        following_distance = jnp.where(
            cruise_active,
            jnp.maximum(
                remaining_distance - CONTROL_DT * cruise_speed,
                0.0,
            ),
            0.0,
        )

        return (
            following_distance,
            (
                position,
                velocity,
            ),
        )

    (
        _,
        (
            positions,
            velocities,
        ),
    ) = jax.lax.scan(
        reference_step,
        distance,
        None,
        length=n_steps,
    )

    accelerations = jnp.zeros_like(positions)

    forward_speeds = jnp.linalg.norm(
        velocities,
        axis=1,
    )

    transition = jnp.clip(
        forward_speeds / cruise_speed,
        0.0,
        1.0,
    )

    return ReferenceSequence(
        position=positions,
        velocity=velocities,
        acceleration=accelerations,
        heading=jnp.zeros(
            (n_steps,),
            dtype=state.dtype,
        ),
        transition=transition,
        bank_limit=jnp.full(
            (n_steps,),
            DEFAULT_BANK_LIMIT,
            dtype=state.dtype,
        ),
        terminal_center=goal,
        maneuver_terminal_velocity=(velocities[-1]),
    )


def acceleration_reference_sequence(
    state: Array,
    acceleration_knots: Array,
    *,
    knot_steps: int,
    hover_steps: int,
    control_dt: float = CONTROL_DT,
    heading: float = 0.0,
    cruise_speed: float = 12.0,
) -> ReferenceSequence:
    """Integrate acceleration knots into position/velocity references.

    Each acceleration knot is held for ``knot_steps`` controller intervals.
    A stationary terminal reference is appended for ``hover_steps`` intervals.
    """
    if state.shape != (STATE_SIZE,):
        raise ValueError(f"state must have shape ({STATE_SIZE},)")
    if acceleration_knots.ndim != 2 or acceleration_knots.shape[1] != 3:
        raise ValueError("acceleration_knots must have shape (n_knots, 3)")
    if acceleration_knots.shape[0] < 1:
        raise ValueError("at least one acceleration knot is required")
    if knot_steps < 1:
        raise ValueError("knot_steps must be positive")
    if hover_steps < 1:
        raise ValueError("hover_steps must be positive")
    if cruise_speed <= 0.0:
        raise ValueError("cruise_speed must be positive")

    accelerations = jnp.repeat(
        acceleration_knots,
        knot_steps,
        axis=0,
    )

    def integrate_reference(
        carry: tuple[Array, Array],
        acceleration: Array,
    ) -> tuple[
        tuple[Array, Array],
        tuple[Array, Array, Array],
    ]:
        position, velocity = carry

        following_position = position + control_dt * velocity + 0.5 * control_dt**2 * acceleration
        following_velocity = velocity + control_dt * acceleration

        return (
            (
                following_position,
                following_velocity,
            ),
            (
                position,
                velocity,
                acceleration,
            ),
        )

    (
        (
            terminal_center,
            terminal_velocity,
        ),
        (
            positions,
            velocities,
            accelerations,
        ),
    ) = jax.lax.scan(
        integrate_reference,
        (
            state[:3],
            state[7:10],
        ),
        accelerations,
    )

    tail_positions = jnp.broadcast_to(
        terminal_center,
        (hover_steps, 3),
    )
    tail_zeros = jnp.zeros(
        (hover_steps, 3),
        dtype=state.dtype,
    )

    all_positions = jnp.concatenate(
        (
            positions,
            tail_positions,
        ),
        axis=0,
    )
    all_velocities = jnp.concatenate(
        (
            velocities,
            tail_zeros,
        ),
        axis=0,
    )
    all_accelerations = jnp.concatenate(
        (
            accelerations,
            tail_zeros,
        ),
        axis=0,
    )

    forward = jnp.array(
        [
            jnp.cos(heading),
            jnp.sin(heading),
            0.0,
        ],
        dtype=state.dtype,
    )

    forward_speeds = jnp.maximum(
        jnp.sum(
            velocities * forward,
            axis=1,
        ),
        0.0,
    )

    maneuver_transition = jnp.clip(
        forward_speeds / cruise_speed,
        0.0,
        1.0,
    )

    all_transition = jnp.concatenate(
        (
            maneuver_transition,
            jnp.zeros(
                (hover_steps,),
                dtype=state.dtype,
            ),
        )
    )

    return ReferenceSequence(
        position=all_positions,
        velocity=all_velocities,
        acceleration=all_accelerations,
        heading=jnp.full(
            (all_positions.shape[0],),
            heading,
            dtype=state.dtype,
        ),
        transition=all_transition,
        bank_limit=jnp.full(
            (all_positions.shape[0],),
            DEFAULT_BANK_LIMIT,
            dtype=state.dtype,
        ),
        terminal_center=terminal_center,
        maneuver_terminal_velocity=(terminal_velocity),
    )
