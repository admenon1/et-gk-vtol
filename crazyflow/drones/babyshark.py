"""Babyshark geometry and visualization in the forward-left-up body frame."""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np

if TYPE_CHECKING:
    import mujoco
    from jax import Array


VISUAL_JOINT_NAMES = (
    "rotor0",
    "rotor1",
    "rotor2",
    "rotor3",
    "rotor4",
    "elevator",
    "aileron_left",
    "aileron_right",
    "rudder",
)
"""Five spinning rotors and the three surface commands (aileron uses two joints)."""

ROTOR_POSITIONS = np.array(
    [[0.353, -0.4, 0.075], [-0.447, 0.4, 0.075], [0.353, 0.4, 0.075], [-0.447, -0.4, 0.075]]
)
PUSHER_POSITION = np.array([-0.47, 0.0, -0.036])

# A conservative union of body-aligned boxes enclosing the airframe and spinning rotors.
# The same boxes are used by the XML collision geometry. Coordinates and half extents are metres.
COLLISION_BOXES = np.array(
    [
        [-0.15, 0.0, 0.035, 0.29, 1.25, 0.055],
        [0.02, 0.0, 0.0, 0.48, 0.115, 0.12],
        [-0.866, 0.0, 0.195, 0.10, 0.44, 0.18],
        [-0.205, -0.4, 0.05, 0.775, 0.21, 0.055],
        [-0.205, 0.4, 0.05, 0.775, 0.21, 0.055],
        [-0.065, 0.0, -0.195, 0.32, 0.30, 0.065],
        [-0.47, 0.0, -0.036, 0.025, 0.195, 0.195],
    ]
)


def airframe_points() -> np.ndarray:
    """Return conservative envelope corners in body FLU metres, relative to the centre of mass.

    Evaluating a convex keep-in region at every point covers the complete visual airframe,
    rotor disks and landing gear. These geometry samples do not alter the rigid-body model.
    """
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    points = COLLISION_BOXES[:, None, :3] + COLLISION_BOXES[:, None, 3:] * signs[None]
    return points.reshape(-1, 3).copy()


def visual_joint_positions(actuators: Array, time: Array) -> Array:
    """Map normalized actuator states to visible propeller phases and surface angles.

    Rotor phase is a deterministic visualization at the requested time; it is not a physical
    rotor phase state. Surface angles use the model's baseline deflection limits.
    """
    actuators = jnp.asarray(actuators)
    time = jnp.asarray(time)
    speed = 450.0 * jnp.sqrt(jnp.clip(actuators[..., :5], 0.0, 1.0))
    direction = jnp.array([1.0, -1.0, -1.0, 1.0, 1.0])
    phase = jnp.mod(time[..., None] * speed * direction, 2.0 * jnp.pi)
    surface = jnp.clip(actuators[..., 5:8], -1.0, 1.0)
    elevator = surface[..., 0:1] * jnp.deg2rad(25.0)
    aileron = surface[..., 1:2] * jnp.deg2rad(25.0)
    rudder = surface[..., 2:3] * jnp.deg2rad(22.0)
    return jnp.concatenate((phase, elevator, aileron, -aileron, rudder), axis=-1)


def update_mujoco_actuators(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    actuators: np.ndarray,
    time: float,
    drone_index: int = 0,
) -> None:
    """Set native MuJoCo visual joints for one aircraft before calling mj_kinematics.

    ``drone_index`` addresses the ``:i`` suffix used by ``Sim``; a standalone XML with
    unsuffixed names is also supported.
    """
    angles = np.asarray(visual_joint_positions(jnp.asarray(actuators), jnp.asarray(time)))
    for name, angle in zip(VISUAL_JOINT_NAMES, angles, strict=True):
        try:
            joint = model.joint(f"{name}:{drone_index}")
        except KeyError:
            joint = model.joint(name)
        data.qpos[joint.qposadr[0]] = angle
