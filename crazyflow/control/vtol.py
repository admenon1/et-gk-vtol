"""Geometric lift-and-cruise tracking with aerodynamic moment compensation."""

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
    """World motion and heading; transition blends rotor (0) and wing (1) attitudes.

    Heading is counterclockwise from world +x; bank_limit is in radians.
    Defaults preserve lift-rotor waypoint flight for four-field references.
    """

    position: Array
    velocity: Array
    acceleration: Array
    heading: Array
    transition: Array | float = 0.0
    bank_limit: Array | float = 0.65


@dataclass(frozen=True)
class ControlConfig:
    """Cascaded position/attitude PD gains and optional modeled wind compensation."""

    position_gains: tuple[float, float, float] = (0.6, 0.6, 0.8)
    velocity_gains: tuple[float, float, float] = (1.5, 1.5, 1.8)
    attitude_gains: tuple[float, float, float] = (9.0, 10.0, 6.0)
    rate_gains: tuple[float, float, float] = (4.4, 4.8, 3.6)
    wind_compensation: bool = False


def smooth_step(value: Array) -> Array:
    """C1 transition from zero to one on the unit interval."""
    x = jnp.clip(value, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _unit(vector: Array) -> Array:
    return vector / jnp.sqrt(jnp.sum(vector * vector) + 1e-12)


def point_reference(position: Array, heading: float | Array = 0.0) -> VtolReference:
    """Create a stationary waypoint in metres; world z points up."""
    position = jnp.asarray(position, dtype=jnp.float32)
    if position.shape != (3,):
        raise ValueError("position must have shape (3,)")
    heading = jnp.asarray(heading, dtype=position.dtype)
    if heading.shape != ():
        raise ValueError("heading must be a scalar")
    return VtolReference(position, jnp.zeros_like(position), jnp.zeros_like(position), heading)


def _wing_pitch(model: VtolModel, speed: Array, lift: Array) -> Array:
    """Approximate force-and-pitch-moment trim, refined by feedback in flight."""
    cl0, cla, claa, cle = model.lift_coefficients
    cm0, cma, _, cme = model.pitch_coefficients
    # Account for elevator needed to zero the static aerodynamic pitching moment.
    constant = cl0 - cle * cm0 / cme
    linear = cla - cle * cma / cme
    pressure_area = 0.5 * model.rho * speed * speed * model.wing_area
    target = lift / jnp.maximum(pressure_area, 1.0)
    discriminant = jnp.maximum(linear * linear - 4.0 * claa * (constant - target), 1e-6)
    alpha = 2.0 * (target - constant) / jnp.maximum(linear + jnp.sqrt(discriminant), 1e-3)
    return jnp.clip(alpha, -0.08, 0.22)


def nominal(
    state: Array,
    model: VtolModel,
    reference: VtolReference,
    config: ControlConfig = ControlConfig(),
) -> Array:
    """Cascaded geometric PD tracking with aerodynamic feedforward and motor allocation.

    The rigid-body and actuator conventions are body FLU and world z-up. Feedforward
    uses the supplied mass/aerodynamics; direct wind cancellation is controlled by
    ``config.wind_compensation``. Position/velocity errors request acceleration;
    attitude/rate errors request moments. Forward speed blends rotor and wing attitudes
    and transfers moment control to the surfaces. The pusher supplies positive
    forward thrust, while rotor tilt provides braking during deceleration.
    Commands are bounded; there is no integral state or horizon optimization.
    """
    if state.shape != (21,):
        raise ValueError("state must have shape (21,)")
    rotation = quaternion_to_rotation_matrix(state[3:7])
    velocity, rates = state[7:10], state[10:13]
    forward = jnp.array([jnp.cos(reference.heading), jnp.sin(reference.heading), 0.0])
    left = jnp.array([-jnp.sin(reference.heading), jnp.cos(reference.heading), 0.0])
    acceleration = (
        reference.acceleration
        + jnp.asarray(config.position_gains) * (reference.position - state[:3])
        + jnp.asarray(config.velocity_gains) * (reference.velocity - velocity)
    )
    acceleration = jnp.clip(acceleration, jnp.array([-3.0, -4.0, -4.0]), jnp.array([3.0, 4.0, 4.0]))
    forward_speed = jnp.maximum(jnp.dot(velocity, forward), 0.0)
    target_speed = jnp.maximum(jnp.dot(reference.velocity, forward), 0.0)
    pusher_enabled = smooth_step(target_speed / 4.0)
    wing_blend = smooth_step((forward_speed - 6.0) / 10.0) * reference.transition
    # The pusher can accelerate forward but cannot provide reverse thrust.
    # Keep braking in the rotor attitude request during the return to hover.
    hover_acceleration = (
        acceleration - pusher_enabled * jnp.maximum(jnp.dot(acceleration, forward), 0.0) * forward
    )
    hover_z = _unit(hover_acceleration + jnp.array([0.0, 0.0, model.gravity]))
    bank = jnp.clip(
        jnp.arctan2(jnp.dot(acceleration, left), model.gravity + acceleration[2]),
        -reference.bank_limit,
        reference.bank_limit,
    )
    lift = model.mass * (model.gravity + acceleration[2]) / jnp.maximum(jnp.cos(bank), 0.5)
    trim_speed = (
        jnp.sqrt(jnp.sum((velocity - model.wind) ** 2) + 1e-9)
        if config.wind_compensation
        else forward_speed
    )
    alpha = _wing_pitch(model, trim_speed, lift)
    gamma = jnp.arctan2(reference.velocity[2], jnp.maximum(target_speed, 4.0))
    pitch_up = jnp.clip(alpha + gamma, -0.18, 0.32)
    cruise_x = jnp.cos(pitch_up) * forward + jnp.array([0.0, 0.0, jnp.sin(pitch_up)])
    unbanked_z = -jnp.sin(pitch_up) * forward + jnp.array([0.0, 0.0, jnp.cos(pitch_up)])
    cruise_z = jnp.cos(bank) * unbanked_z + jnp.sin(bank) * left
    desired_z = _unit((1.0 - wing_blend) * hover_z + wing_blend * cruise_z)
    desired_y = _unit(jnp.cross(desired_z, cruise_x))
    desired_x = jnp.cross(desired_y, desired_z)
    desired_rotation = jnp.stack((desired_x, desired_y, desired_z), axis=1)
    skew = desired_rotation.T @ rotation - rotation.T @ desired_rotation
    error = 0.5 * jnp.array([skew[2, 1], skew[0, 2], skew[1, 0]])
    yaw_rate = jnp.dot(acceleration, left) / jnp.maximum(forward_speed, 5.0) * wing_blend
    desired_rates = rotation.T @ jnp.array([0.0, 0.0, yaw_rate])
    angular_acceleration = -jnp.asarray(config.attitude_gains) * error - jnp.asarray(
        config.rate_gains
    ) * (rates - desired_rates)
    torque = model.inertia @ angular_acceleration + jnp.cross(rates, model.inertia @ rates)

    feedforward_model = model if config.wind_compensation else model._replace(wind=jnp.zeros(3))
    trim = model.surface_trim / model.surface_limits
    aero_state = state.at[13:17].set(0.0).at[18:21].set(trim)
    _, base_moment = aerodynamic_forces_moments(aero_state, feedforward_model)
    air_velocity = rotation.T @ (velocity - feedforward_model.wind)
    pressure = 0.5 * model.rho * jnp.sum(air_velocity * air_velocity)
    scale = pressure * model.wing_area
    exposure = model.propwash_speed_scale**2 / (
        jnp.sum(air_velocity * air_velocity) + model.propwash_speed_scale**2
    )
    wash = jnp.where(
        model.variant >= 1,
        model.propwash_gain
        * model.pusher_thrust_max
        * state[17]
        / model.pusher_disk_area
        * exposure,
        0.0,
    )
    tail_scale = (pressure + wash) * model.wing_area
    # Columns are e/a/r; rows are body FLU roll/pitch/yaw moments.
    effectiveness = jnp.array(
        [
            -tail_scale * model.chord * model.pitch_coefficients[3] * model.surface_limits[0],
            scale * model.span * model.roll_coefficients[4] * model.surface_limits[1],
            -tail_scale * model.span * model.yaw_coefficients[4] * model.surface_limits[2],
        ]
    )
    surface_fraction = smooth_step(
        (jnp.sqrt(jnp.sum(air_velocity * air_velocity) + 1e-9) - 5.0) / 9.0
    )
    correction = (torque - base_moment)[jnp.array([1, 0, 2])]
    surfaces = jnp.clip(
        trim + surface_fraction * correction / jnp.maximum(effectiveness, 0.1), -1.0, 1.0
    )
    aero_state = aero_state.at[18:21].set(surfaces)
    aero_force, aero_moment = aerodynamic_forces_moments(aero_state, feedforward_model)
    desired_force = model.mass * (acceleration + jnp.array([0.0, 0.0, model.gravity]))
    desired_body_force = rotation.T @ desired_force
    pusher = jnp.clip(
        pusher_enabled * (desired_body_force[0] - aero_force[0]), 0.0, model.pusher_thrust_max
    )
    aero_world = rotation @ aero_force
    collective = (desired_force[2] - aero_world[2] - pusher * rotation[2, 0]) / jnp.maximum(
        rotation[2, 2], 0.25
    )
    moment = torque - aero_moment
    mix = jnp.stack(
        (
            jnp.ones(4),
            model.rotor_positions[:, 1],
            -model.rotor_positions[:, 0],
            model.rotor_yaw_signs * model.rotor_torque_ratio,
        )
    )
    # Allocate roll/pitch before yaw. Independent motor clipping can turn a large
    # yaw request into the wrong roll moment on this asymmetric four-rotor frame.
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
    return jnp.concatenate((rotor_commands, (pusher / model.pusher_thrust_max)[None], surfaces))


__all__ = ["ControlConfig", "VtolReference", "nominal", "point_reference"]
