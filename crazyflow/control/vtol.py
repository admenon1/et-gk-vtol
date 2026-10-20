"""Geometric position feedback for low-speed Babyshark lift-rotor flight."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax.numpy as jnp
from jax import Array

from crazyflow.dynamics.vtol import (
    VtolModel,
    aerodynamic_forces_moments,
    lift_effectiveness,
    quaternion_to_rotation_matrix,
)


class VtolReference(NamedTuple):
    """World position/velocity/acceleration and heading in radians from world +x."""

    position: Array
    velocity: Array
    acceleration: Array
    heading: Array


@dataclass(frozen=True)
class ControlConfig:
    """Feedback gains for gentle point navigation with the lift rotors."""

    position_gains: tuple[float, float, float] = (0.6, 0.6, 0.8)
    velocity_gains: tuple[float, float, float] = (1.5, 1.5, 1.8)
    attitude_gains: tuple[float, float, float] = (9.0, 10.0, 6.0)
    rate_gains: tuple[float, float, float] = (4.4, 4.8, 3.6)


def point_reference(position: Array, heading: float | Array = 0.0) -> VtolReference:
    """Create a stationary waypoint in metres; world z points up."""
    position = jnp.asarray(position, dtype=jnp.float32)
    if position.shape != (3,):
        raise ValueError("position must have shape (3,)")
    heading = jnp.asarray(heading, dtype=position.dtype)
    if heading.shape != ():
        raise ValueError("heading must be a scalar")
    return VtolReference(position, jnp.zeros_like(position), jnp.zeros_like(position), heading)


def _unit(vector: Array) -> Array:
    return vector / jnp.sqrt(jnp.sum(vector * vector) + 1e-12)


def nominal(
    state: Array,
    model: VtolModel,
    reference: VtolReference,
    config: ControlConfig = ControlConfig(),
) -> Array:
    """Return eight bounded actuator setpoints for hover and nearby waypoints.

    The controller tilts the lift-rotor thrust for horizontal motion, compensates
    aerodynamic moments and vertical force, and allocates rotor thrust with roll
    and pitch priority over yaw. The pusher stays off and control surfaces stay
    at their aerodynamic trim. This example does not perform cruise transitions.
    It has no controller memory and can be JIT compiled or differentiated.
    """
    if state.shape != (21,):
        raise ValueError("state must have shape (21,)")
    rotation = quaternion_to_rotation_matrix(state[3:7])
    velocity, rates = state[7:10], state[10:13]
    acceleration = (
        reference.acceleration
        + jnp.asarray(config.position_gains) * (reference.position - state[:3])
        + jnp.asarray(config.velocity_gains) * (reference.velocity - velocity)
    )
    acceleration = jnp.clip(acceleration, jnp.array([-2.0, -2.0, -4.0]), jnp.array([2.0, 2.0, 4.0]))
    gravity = jnp.array([0.0, 0.0, model.gravity])
    desired_force = model.mass * (acceleration + gravity)
    desired_z = _unit(acceleration + gravity)
    heading_x = jnp.array([jnp.cos(reference.heading), jnp.sin(reference.heading), 0.0])
    desired_y = _unit(jnp.cross(desired_z, heading_x))
    desired_x = jnp.cross(desired_y, desired_z)
    desired_rotation = jnp.stack((desired_x, desired_y, desired_z), axis=1)
    skew = desired_rotation.T @ rotation - rotation.T @ desired_rotation
    attitude_error = 0.5 * jnp.array([skew[2, 1], skew[0, 2], skew[1, 0]])
    angular_acceleration = (
        -jnp.asarray(config.attitude_gains) * attitude_error - jnp.asarray(config.rate_gains) * rates
    )
    torque = model.inertia @ angular_acceleration + jnp.cross(rates, model.inertia @ rates)

    surfaces = jnp.clip(model.surface_trim / model.surface_limits, -1.0, 1.0)
    aero_force, aero_moment = aerodynamic_forces_moments(state, model)
    aero_world = rotation @ aero_force
    collective = (desired_force[2] - aero_world[2]) / jnp.maximum(rotation[2, 2], 0.25)
    moment = torque - aero_moment
    mix = jnp.stack(
        (
            jnp.ones(4),
            model.rotor_positions[:, 1],
            -model.rotor_positions[:, 0],
            model.rotor_yaw_signs * model.rotor_torque_ratio,
        )
    )
    weights = jnp.linalg.solve(mix, jnp.array([1.0, 0.0, 0.0, 0.0]))
    roll_pitch = jnp.linalg.solve(mix, jnp.array([0.0, moment[0], moment[1], 0.0]))
    upper = model.lift_thrust_max * lift_effectiveness(state, model)
    minimum_collective = jnp.maximum(jnp.max(-roll_pitch / weights), 0.0)
    collective = jnp.clip(
        jnp.maximum(collective, minimum_collective), 0.0, jnp.min(upper / weights)
    )
    base = weights * collective

    def feasible_scale(current: Array, change: Array) -> Array:
        available = jnp.where(change > 0, upper - current, current)
        ratios = jnp.where(
            jnp.abs(change) > 1e-8, available / jnp.maximum(jnp.abs(change), 1e-8), jnp.inf
        )
        return jnp.clip(jnp.min(ratios), 0.0, 1.0)

    rotor_forces = base + feasible_scale(base, roll_pitch) * roll_pitch
    yaw = jnp.linalg.solve(mix, jnp.array([0.0, 0.0, 0.0, moment[2]]))
    rotor_forces = rotor_forces + feasible_scale(rotor_forces, yaw) * yaw
    rotor_commands = jnp.clip(rotor_forces / upper, 0.0, 1.0)
    return jnp.concatenate((rotor_commands, jnp.zeros((1,), state.dtype), surfaces))


__all__ = ["ControlConfig", "VtolReference", "nominal", "point_reference"]
