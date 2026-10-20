"""Differentiable lift-plus-cruise dynamics based on the Babyshark 260 model.

The 21 states are ``[position_world, quaternion_xyzw, velocity_world,
angular_velocity_body, actuator_state]``. World z points up and the body frame
is FLU (forward, left, up). The eight normalized actuator states/commands are
``[lift_1, lift_2, lift_3, lift_4, pusher, elevator, aileron, rudder]``. Motor
coordinates are fractions of maximum squared propeller RPS, in [0, 1]; surface
coordinates are fractions of their physical travel, in [-1, 1].

Airframe, aerodynamic, servo, and propeller coefficients come from
``model/BabysharkModel.m`` in ``bernhardpg/babyshark_vtol_model`` at commit
``c14a5a2abaee471dc60e493ad24100fed0b988ea``. The source requests citation of
B. P. Graesdal, "Full Nonlinear System Identification for a
Vertical-Takeoff-and-Landing Unmanned Aerial Vehicle," NTNU master's thesis,
2021. Corrections and extensions are explicit:

* Convert the source's FRD forces, moments, rates, and rotor positions to FLU.
* Sum all four lift motors once; the source total repeats motor 3 and omits 2.
* Recover the inertia tensor from the source's rounded moment-to-acceleration
  coefficients. Use a quaternion instead of the singular Euler kinematics.
* Use smooth low-speed angles instead of the source's discontinuous V < 1 gate.
* Add first-order motor lags (55 ms lift, 120 ms pusher; assumed) alongside the
  source's 28 ms servo lag. Omit servo rate clipping and state-bound freezing:
  those operations destroy affinity in commanded actuator setpoints. Actuator
  command/state limits belong to the controller.
* Assume maximum lift/pusher speeds of 130/160 RPS, respectively, giving about
  55 N per propeller with the source thrust coefficients. No thrust calibration
  or motor-speed limit was supplied upstream.
* ``propwash`` reduces lift-rotor thrust and adds an assumed tail pressure
  increment, both depending on airspeed and the CURRENT pusher state. At full
  pusher the assumed lift loss ranges from 14% at rest to 28% at high airspeed.
  ``coupled`` additionally adds bounded alpha-beta,
  beta-cubed, and post-stall terms. These extensions are stress-test models,
  not identified Babyshark flight-test coefficients.

Only actuator lags depend on the command, so the complete nonlinear ODE is
control affine even when its aerodynamics include propeller/surface products.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

Array = jax.Array
STATE_SIZE = 21
CONTROL_SIZE = 8
VARIANTS = {"baseline": 0, "propwash": 1, "coupled": 2}


class VtolModel(NamedTuple):
    """JAX PyTree of SI-valued physical parameters; variant is 0, 1, or 2."""

    mass: Array
    inertia: Array
    inertia_inv: Array
    wind: Array
    variant: Array
    gravity: Array
    rho: Array
    wing_area: Array
    chord: Array
    span: Array
    trim_airspeed: Array
    trim_alpha: Array
    lift_thrust_max: Array
    pusher_thrust_max: Array
    surface_limits: Array
    surface_trim: Array
    tau: Array
    rotor_positions: Array
    rotor_yaw_signs: Array
    rotor_torque_ratio: Array
    pusher_disk_area: Array
    low_speed: Array
    drag_coefficients: Array
    lift_coefficients: Array
    pitch_coefficients: Array
    side_coefficients: Array
    roll_coefficients: Array
    yaw_coefficients: Array
    rudder_pitch_coefficient: Array
    propwash_gain: Array
    propwash_speed_scale: Array
    lift_interaction_gain: Array
    stall_alpha: Array
    stall_width: Array


def make_model(
    variant: str = "baseline",
    mass_scale: float = 1.0,
    wind: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> VtolModel:
    """Construct a float32 model; mass scaling preserves geometry and scales I."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown VTOL variant {variant!r}; expected {tuple(VARIANTS)}")
    if not math.isfinite(mass_scale) or mass_scale <= 0:
        raise ValueError("mass_scale must be finite and positive")
    wind_array = np.asarray(wind, dtype=np.float32)
    if wind_array.shape != (3,) or not np.isfinite(wind_array).all():
        raise ValueError("wind must contain three finite world-frame velocities")

    # Source gamma_3, gamma_4, gamma_8 are entries of the FRD x/z inverse I.
    inverse_frd = np.array(
        [[1.3851, 0.0, 0.1045], [0.0, 1 / 1.0664, 0.0], [0.1045, 0.0, 0.5990]], dtype=np.float64
    )
    frd_to_flu = np.diag([1.0, -1.0, -1.0])
    inertia = frd_to_flu @ np.linalg.inv(inverse_frd) @ frd_to_flu * mass_scale
    rho, lift_diameter, pusher_diameter = 1.225, 0.4064, 0.3810
    lift_max = rho * lift_diameter**4 * 0.0994 * 130.0**2
    pusher_max = rho * pusher_diameter**4 * 0.0840 * 160.0**2

    def a(value: object) -> Array:
        return jnp.asarray(value, dtype=jnp.float32)

    return VtolModel(
        mass=a(12.14 * mass_scale),
        inertia=a(inertia),
        inertia_inv=a(np.linalg.inv(inertia)),
        wind=a(wind_array),
        variant=jnp.asarray(VARIANTS[variant], dtype=jnp.int32),
        gravity=a(9.81),
        rho=a(rho),
        wing_area=a(0.6617),
        chord=a(0.242),
        span=a(2.5),
        trim_airspeed=a(21.0),
        trim_alpha=a(math.radians(3.0)),
        lift_thrust_max=a([lift_max] * 4),
        pusher_thrust_max=a(pusher_max),
        surface_limits=a(np.deg2rad([25.0, 25.0, 22.0])),
        surface_trim=a([-0.0985, 0.0529, 0.0]),
        tau=a([0.055, 0.055, 0.055, 0.055, 0.12, 0.028, 0.028, 0.028]),
        rotor_positions=a(
            [[0.353, -0.400, 0.0], [-0.447, 0.400, 0.0], [0.353, 0.400, 0.0], [-0.447, -0.400, 0.0]]
        ),
        rotor_yaw_signs=a([-1.0, -1.0, 1.0, 1.0]),
        rotor_torque_ratio=a(lift_diameter * 0.006338 / 0.0994),
        pusher_disk_area=a(math.pi * pusher_diameter**2 / 4),
        low_speed=a(1.0),
        drag_coefficients=a(
            [
                0.082023347170533,
                0.271784759313426,
                1.809716833956921,
                10.102475948666859,
                0.131767698434601,
                0.449628082114063,
            ]
        ),
        lift_coefficients=a(
            [0.460589954781376, 5.325333674058498, -3.969259412355321, 0.521133498717410]
        ),
        pitch_coefficients=a(
            [0.094975972997081, -1.494697885250846, -13.140206987350748, -0.675439877822195]
        ),
        side_coefficients=a(
            [
                0.010753197165620,
                -0.730985927233147,
                1.077758243821209,
                -0.341450055180717,
                0.337147629851735,
            ]
        ),
        roll_coefficients=a(
            [
                0.000410646012381,
                -0.035352240429249,
                -0.241855568589545,
                0.095258856844916,
                0.123591366997565,
            ]
        ),
        yaw_coefficients=a(
            [
                0.001061377644348,
                0.075888061894250,
                -0.082343715008180,
                -0.075229235170663,
                -0.053717237446543,
            ]
        ),
        rudder_pitch_coefficient=a(-0.736842105263158),
        propwash_gain=a(0.22),
        propwash_speed_scale=a(15.0),
        lift_interaction_gain=a(0.28),
        stall_alpha=a(math.radians(16.0)),
        stall_width=a(math.radians(5.0)),
    )


def _unit_quaternion(quaternion: Array) -> Array:
    squared = jnp.sum(quaternion * quaternion)
    denominator = jnp.sqrt(jnp.maximum(squared, 1e-12))
    identity = jnp.asarray([0.0, 0.0, 0.0, 1.0], dtype=quaternion.dtype)
    return jnp.where(squared > 1e-12, quaternion / denominator, identity)


def quaternion_to_rotation_matrix(quaternion: Array) -> Array:
    """Body FLU to world rotation for an xyzw quaternion."""
    x, y, z, w = _unit_quaternion(quaternion)
    return jnp.stack(
        (
            jnp.stack((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w))),
            jnp.stack((2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w))),
            jnp.stack((2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y))),
        )
    )


@jax.custom_jvp
def _speed(vector: Array) -> Array:
    """Euclidean speed with the zero subgradient at rest."""
    return jnp.sqrt(jnp.sum(vector * vector))


@_speed.defjvp
def _speed_jvp(primals: tuple[Array], tangents: tuple[Array]) -> tuple[Array, Array]:
    (vector,), (tangent,) = primals, tangents
    squared = jnp.sum(vector * vector)
    denominator = jnp.sqrt(jnp.where(squared > 0, squared, 1.0))
    return _speed(vector), jnp.where(squared > 0, jnp.sum(vector * tangent) / denominator, 0.0)


def _air_data(state: Array, model: VtolModel) -> tuple[Array, Array, Array, Array]:
    velocity_flu = quaternion_to_rotation_matrix(state[3:7]).T @ (state[7:10] - model.wind)
    # FRD aerodynamic angle definitions: positive alpha = downward relative flow,
    # positive beta = flow toward the aircraft's right side.
    u, v, w = velocity_flu * jnp.asarray([1.0, -1.0, -1.0], dtype=state.dtype)
    speed_squared = jnp.sum(velocity_flu * velocity_flu)
    epsilon_squared = model.low_speed**2
    gate = speed_squared / (speed_squared + epsilon_squared)
    # This smooth extension is intended for forward flight. Unlike atan(w/u),
    # neither angle has a singular derivative at hover or vertical transition.
    alpha = gate * jnp.arctan2(w, jnp.sqrt(u * u + epsilon_squared))
    beta = gate * jnp.arctan2(v, jnp.sqrt(u * u + w * w + epsilon_squared))
    return _speed(velocity_flu), alpha, beta, speed_squared


def aerodynamic_angles(state: Array, model: VtolModel) -> tuple[Array, Array, Array]:
    """Return true relative airspeed (m/s), regularized FRD alpha and beta (rad)."""
    speed, alpha, beta, _ = _air_data(state, model)
    return speed, alpha, beta


def aerodynamic_forces_moments(state: Array, model: VtolModel) -> tuple[Array, Array]:
    """Return aerodynamic FLU force/moment, including state-dependent propwash.

    Lift/pusher thrust, rotor reaction moments, and gravity are excluded. Actual
    surface deflections are normalized actuator states times ``surface_limits``.
    """
    _, alpha, beta, speed_squared = _air_data(state, model)
    dynamic_pressure = 0.5 * model.rho * speed_squared
    p, q, r = state[10:13] * jnp.asarray([1.0, -1.0, -1.0], dtype=state.dtype)
    p_hat = model.span * p / (2 * model.trim_airspeed)
    q_hat = model.chord * q / (2 * model.trim_airspeed)
    r_hat = model.span * r / (2 * model.trim_airspeed)
    elevator, aileron, rudder = state[18:21] * model.surface_limits
    de, da, dr = jnp.stack((elevator, aileron, rudder)) - model.surface_trim
    cd, cl, cm = model.drag_coefficients, model.lift_coefficients, model.pitch_coefficients
    cy, cr, cn = model.side_coefficients, model.roll_coefficients, model.yaw_coefficients

    drag = (
        cd[0] + cd[1] * alpha + cd[2] * alpha**2 + cd[3] * q_hat + cd[4] * de + cd[5] * alpha * de
    )
    lift = cl[0] + cl[1] * alpha + cl[2] * alpha**2 + cl[3] * de
    pitch = (
        cm[0]
        + cm[1] * alpha
        + cm[2] * q_hat
        + cm[3] * de
        + model.rudder_pitch_coefficient * rudder**2
    )
    side = cy[0] + cy[1] * beta + cy[2] * p_hat + cy[3] * da + cy[4] * dr
    roll = cr[0] + cr[1] * beta + cr[2] * p_hat + cr[3] * r_hat + cr[4] * da
    yaw = cn[0] + cn[1] * beta + cn[2] * p_hat + cn[3] * r_hat + cn[4] * dr

    # Assumed pusher wake exposure: local pressure gain fades with forward speed.
    # Its thrust comes from actuator STATE, retaining exact command affinity.
    pusher_thrust = model.pusher_thrust_max * state[17]
    exposure = model.propwash_speed_scale**2 / (speed_squared + model.propwash_speed_scale**2)
    wash = jnp.where(
        model.variant >= 1,
        model.propwash_gain * pusher_thrust / model.pusher_disk_area * exposure,
        0.0,
    )
    tail_pressure = dynamic_pressure + wash

    # Bounded assumed post-stall/cross-axis extension, active only in variant 2.
    abs_alpha = jnp.sqrt(alpha * alpha + 1e-8)
    stall = 0.5 * (1 + jnp.tanh((abs_alpha - model.stall_alpha) / model.stall_width))
    ab = alpha * beta
    b3 = beta**3
    coupled = model.variant == 2
    drag_stall = 0.10 + 1.5 * jnp.sin(alpha) ** 2
    lift_stall = 1.1 * jnp.sin(2 * alpha)
    drag = jnp.where(coupled, (1 - stall) * drag + stall * drag_stall, drag)
    lift = jnp.where(coupled, (1 - stall) * lift + stall * lift_stall, lift)
    side = side + jnp.where(coupled, 0.15 * ab + 0.30 * b3, 0.0)
    roll = roll + jnp.where(coupled, 0.18 * ab + 0.10 * b3 - 2.1 * stall * cr[1] * beta, 0.0)
    yaw = yaw + jnp.where(coupled, -0.14 * ab - 0.12 * b3 - 2.3 * stall * cn[1] * beta, 0.0)

    drag_force = model.wing_area * (
        dynamic_pressure * drag + wash * (cd[4] * de + cd[5] * alpha * de)
    )
    lift_force = model.wing_area * (dynamic_pressure * lift + wash * cl[3] * de)
    side_force = model.wing_area * (dynamic_pressure * side + wash * cy[4] * dr)
    # FRD wind-to-body force conversion, then FRD -> FLU.
    x_force = -jnp.cos(alpha) * drag_force + jnp.sin(alpha) * lift_force
    z_force_frd = -jnp.sin(alpha) * drag_force - jnp.cos(alpha) * lift_force
    force = jnp.stack((x_force, -side_force, -z_force_frd))
    moment = model.wing_area * jnp.stack(
        (
            dynamic_pressure * model.span * roll,
            -tail_pressure * model.chord * pitch,
            -tail_pressure * model.span * yaw,
        )
    )
    return force, moment


def lift_effectiveness(state: Array, model: VtolModel) -> Array:
    """Return four lift thrust multipliers under pusher/freestream interaction.

    The assumed reduction is bounded between 0% and 28% for admissible motor
    states. Pusher STATE (not its commanded setpoint) drives the interaction,
    preserving the affine dependence of the full dynamics on the command.
    """
    speed_squared = jnp.sum((state[7:10] - model.wind) ** 2)
    exposure = 0.5 + 0.5 * speed_squared / (speed_squared + model.propwash_speed_scale**2)
    reduction = jnp.where(
        model.variant >= 1, model.lift_interaction_gain * state[17] * exposure, 0.0
    )
    return jnp.full((4,), 1 - reduction, dtype=state.dtype)


def forces_and_moments(state: Array, model: VtolModel) -> tuple[Array, Array]:
    """Return total nongravitational body FLU force (N) and moment (N m)."""
    force, moment = aerodynamic_forces_moments(state, model)
    thrusts = model.lift_thrust_max * lift_effectiveness(state, model) * state[13:17]
    rotor_force = jnp.stack((jnp.zeros_like(thrusts), jnp.zeros_like(thrusts), thrusts), axis=-1)
    rotor_moment = jnp.sum(jnp.cross(model.rotor_positions, rotor_force), axis=0)
    reaction = model.rotor_torque_ratio * jnp.sum(model.rotor_yaw_signs * thrusts)
    thrust_force = jnp.stack(
        (model.pusher_thrust_max * state[17], jnp.asarray(0.0, dtype=state.dtype), jnp.sum(thrusts))
    )
    return force + thrust_force, moment + rotor_moment.at[2].add(reaction)


def control_affine_terms(state: Array, model: VtolModel) -> tuple[Array, Array]:
    """Return f(x), g(x) with xdot = f(x) + g(x) u; no command clipping."""
    if state.shape != (STATE_SIZE,):
        raise ValueError(f"VTOL state must have shape ({STATE_SIZE},)")
    force, moment = forces_and_moments(state, model)
    quaternion = _unit_quaternion(state[3:7])
    rates = state[10:13]
    q_vector = 0.5 * (quaternion[3] * rates + jnp.cross(quaternion[:3], rates))
    q_scalar = -0.5 * jnp.sum(quaternion[:3] * rates)
    q_dot = jnp.concatenate((q_vector, q_scalar[None]))
    gravity = jnp.stack(
        (jnp.asarray(0.0, state.dtype), jnp.asarray(0.0, state.dtype), -model.gravity)
    )
    acceleration = quaternion_to_rotation_matrix(quaternion) @ force / model.mass + gravity
    rates_dot = model.inertia_inv @ (moment - jnp.cross(rates, model.inertia @ rates))
    f = jnp.concatenate((state[7:10], q_dot, acceleration, rates_dot, -state[13:21] / model.tau))
    g = (
        jnp.zeros((STATE_SIZE, CONTROL_SIZE), dtype=state.dtype)
        .at[13:21]
        .set(jnp.diag(1 / model.tau))
    )
    return f, g


def derivative(state: Array, command: Array, model: VtolModel) -> Array:
    """Evaluate the complete 21-state nonlinear, control-affine ODE."""
    if command.shape != (CONTROL_SIZE,):
        raise ValueError(f"VTOL command must have shape ({CONTROL_SIZE},)")
    f, _ = control_affine_terms(state, model)
    # Difference before division preserves an exactly stationary actuator when
    # state equals command; f + g @ u can lose that property to float32 rounding.
    return f.at[13:21].set((command - state[13:21]) / model.tau)


def step(state: Array, command: Array, model: VtolModel, dt: float, substeps: int = 4) -> Array:
    """Integrate held commands with RK4 and normalize q after each substep.

    ``substeps`` is static when JIT compiling. Four substeps are appropriate for
    a 40 ms control period and the 28 ms servo time constant.
    """
    if isinstance(substeps, bool) or not isinstance(substeps, int) or substeps < 1:
        raise ValueError("substeps must be a positive integer")
    h = dt / substeps

    def integrate(_: int, current: Array) -> Array:
        k1 = derivative(current, command, model)
        k2 = derivative(current + 0.5 * h * k1, command, model)
        k3 = derivative(current + 0.5 * h * k2, command, model)
        k4 = derivative(current + h * k3, command, model)
        updated = current + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
        return updated.at[3:7].set(_unit_quaternion(updated[3:7]))

    return jax.lax.fori_loop(0, substeps, integrate, state)


def initial_state(
    position: tuple[float, float, float] = (0.0, 0.0, 10.0), model: VtolModel | None = None
) -> Array:
    """Return level, calm-air hover with balanced asymmetric front/rear arms.

    A nonzero model wind may require attitude/surface corrections by the
    controller; this initializer deliberately does not solve a wind trim.
    """
    model = make_model() if model is None else model
    position_array = jnp.asarray(position, dtype=model.mass.dtype)
    if position_array.shape != (3,):
        raise ValueError("position must have shape (3,)")
    front_arm, rear_arm = model.rotor_positions[0, 0], -model.rotor_positions[1, 0]
    weight = model.mass * model.gravity
    front = weight * rear_arm / (2 * (front_arm + rear_arm))
    rear = weight * front_arm / (2 * (front_arm + rear_arm))
    lift = jnp.stack((front, rear, front, rear)) / model.lift_thrust_max
    actuators = jnp.concatenate(
        (lift, jnp.zeros((1,), model.mass.dtype), model.surface_trim / model.surface_limits)
    )
    return jnp.concatenate(
        (
            position_array,
            jnp.asarray([0.0, 0.0, 0.0, 1.0], model.mass.dtype),
            jnp.zeros((6,), model.mass.dtype),
            actuators,
        )
    )


__all__ = [
    "STATE_SIZE",
    "CONTROL_SIZE",
    "VARIANTS",
    "VtolModel",
    "make_model",
    "initial_state",
    "aerodynamic_angles",
    "aerodynamic_forces_moments",
    "lift_effectiveness",
    "forces_and_moments",
    "quaternion_to_rotation_matrix",
    "control_affine_terms",
    "derivative",
    "step",
]
