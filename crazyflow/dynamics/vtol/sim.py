"""Babyshark adapters for the batched differentiable simulation pipeline."""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
from flax.struct import dataclass, field
from jax import Array
from jax.scipy.spatial.transform import Rotation

from crazyflow.dynamics.vtol.model import VtolModel, derivative, make_model
from crazyflow.utils import CORE_NDIM_KEY

if TYPE_CHECKING:
    from jax import Device

    from crazyflow.sim.data import SimData


@dataclass
class Params:
    """Shared aerodynamic model and per-vehicle physical conditions.

    ``mass``, ``J``, ``J_inv`` and ``wind`` are the authoritative batched overrides of
    their shared ``model`` defaults. Replace these fields for per-world disturbances
    or use ``create(..., model=make_model(...))`` to select a complete model variant.
    Wind and external force/torque disturbances use the world frame.
    """

    model: VtolModel
    mass: Array = field(metadata={CORE_NDIM_KEY: 1})
    J: Array = field(metadata={CORE_NDIM_KEY: 2})
    J_inv: Array = field(metadata={CORE_NDIM_KEY: 2})
    wind: Array = field(metadata={CORE_NDIM_KEY: 1})
    gravity_vec: Array = field(metadata={CORE_NDIM_KEY: 1})

    @staticmethod
    def create(
        n_worlds: int, n_drones: int, drone: str, device: Device, model: VtolModel | None = None
    ) -> Params:
        """Create Babyshark parameters with independent mass, inertia, and wind per vehicle."""
        if drone != "babyshark":
            raise ValueError("VTOL parameters are only available for drone='babyshark'")
        model = jax.device_put(make_model() if model is None else model, device)
        batch = (n_worlds, n_drones)
        return Params(
            model=model,
            mass=jnp.broadcast_to(model.mass, batch + (1,)),
            J=jnp.broadcast_to(model.inertia, batch + (3, 3)),
            J_inv=jnp.broadcast_to(model.inertia_inv, batch + (3, 3)),
            wind=jnp.broadcast_to(model.wind, batch + (3,)),
            gravity_vec=jnp.stack(
                (jnp.zeros_like(model.gravity), jnp.zeros_like(model.gravity), -model.gravity)
            ),
        )


def state_vector(data: SimData) -> Array:
    """Pack VTOL state as [..., position3, xyzw4, world velocity3, body rates3, actuators8]."""
    if data.states.actuators is None:
        raise ValueError("The simulation does not contain VTOL actuator states")
    state = data.states
    return jnp.concatenate(
        (state.pos, state.quat, state.vel, state.ang_vel, state.actuators), axis=-1
    )


def with_state_vector(data: SimData, state: Array) -> SimData:
    """Replace the batched 21-state vector and invalidate geometry synchronization."""
    expected = (data.core.n_worlds, data.core.n_drones, 21)
    if state.shape != expected:
        raise ValueError(f"VTOL state shape must be {expected}, got {state.shape}")
    if data.states.actuators is None:
        raise ValueError("The simulation does not contain VTOL actuator states")
    return data.replace(
        states=data.states.replace(
            pos=state[..., :3],
            quat=state[..., 3:7],
            vel=state[..., 7:10],
            ang_vel=state[..., 10:13],
            actuators=state[..., 13:21],
        ),
        core=data.core.replace(mjx_synced=False, mjx_collision_synced=False),
    )


def sim_dynamics(data: SimData) -> SimData:
    """Evaluate the same VTOL vector field used by control and standalone rollouts."""
    params: Params = data.params

    def evaluate(
        state: Array, command: Array, mass: Array, J: Array, inv: Array, wind: Array
    ) -> Array:
        model = params.model._replace(mass=mass[0], inertia=J, inertia_inv=inv, wind=wind)
        return derivative(state, command, model)

    result = jax.vmap(jax.vmap(evaluate))(
        state_vector(data),
        data.controls.actuators,
        params.mass,
        params.J,
        params.J_inv,
        params.wind,
    )
    acceleration = result[..., 7:10] + data.states.force / params.mass
    baseline_gravity = jnp.stack(
        (
            jnp.zeros_like(params.model.gravity),
            jnp.zeros_like(params.model.gravity),
            -params.model.gravity,
        )
    )
    acceleration = acceleration + params.gravity_vec - baseline_gravity
    body_torque = Rotation.from_quat(data.states.quat).apply(data.states.torque, inverse=True)
    angular_acceleration = result[..., 10:13] + jnp.einsum(
        "...ij,...j->...i", params.J_inv, body_torque
    )
    return data.replace(
        states_deriv=data.states_deriv.replace(
            vel=result[..., :3],
            ang_vel=data.states.ang_vel,
            acc=acceleration,
            ang_acc=angular_acceleration,
            rotor_acc=jnp.zeros_like(data.states.rotor_vel),
            actuator_rates=result[..., 13:21],
        )
    )
