"""Numerically verified local hover terminal set for the Babyshark VTOL."""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from crazyflow.control.vtol import point_reference
from crazyflow.dynamics.vtol import VtolModel, initial_state
from gatekeeper.models.vtol_closed_loop import advance_control_interval

# Import Crazyflow before SciPy. Crazyflow configures SciPy's array backend.
from scipy.linalg import solve_discrete_lyapunov  # noqa: E402


ERROR_SIZE = 20


def _canonical_quaternion(quaternion: Array) -> Array:
    quaternion = quaternion / jnp.sqrt(jnp.maximum(jnp.sum(quaternion**2), 1e-12))
    return jnp.where(quaternion[3] < 0, -quaternion, quaternion)


def hover_error(
    state: Array,
    center: Array,
    hover_actuators: Array,
) -> Array:
    """Return a 20-dimensional local hover error.

    Attitude uses ``2 * q_xyz`` after canonicalizing the quaternion sign.
    This is nonsingular and locally equivalent to a rotation vector.
    """
    quaternion = _canonical_quaternion(state[3:7])

    return jnp.concatenate(
        (
            state[:3] - center,
            2.0 * quaternion[:3],
            state[7:10],
            state[10:13],
            state[13:21] - hover_actuators,
        )
    )


def state_from_hover_error(
    error: Array,
    center: Array,
    hover_actuators: Array,
) -> Array:
    """Map a small local hover error back to a 21-state vector."""
    if error.shape != (ERROR_SIZE,):
        raise ValueError(f"error must have shape ({ERROR_SIZE},)")

    quaternion_vector = 0.5 * error[3:6]
    quaternion_scalar = jnp.sqrt(
        jnp.maximum(
            1.0 - jnp.sum(quaternion_vector**2),
            1e-8,
        )
    )
    quaternion = jnp.concatenate((quaternion_vector, quaternion_scalar[None]))

    return jnp.concatenate(
        (
            center + error[:3],
            quaternion,
            error[6:9],
            error[9:12],
            hover_actuators + error[12:20],
        )
    )


def physical_actuator_state(state: np.ndarray) -> bool:
    motors = state[13:18]
    surfaces = state[18:21]

    return bool(np.all(motors >= 0.0) and np.all(motors <= 1.0) and np.all(np.abs(surfaces) <= 1.0))


@dataclass(frozen=True)
class HoverTerminalSet:
    """Local Lyapunov ellipsoid intersected with physical actuator bounds."""

    p_matrix: Array
    rho: float
    hover_actuators: Array
    position_radius: float

    @classmethod
    def create(
        cls,
        model: VtolModel,
        *,
        rho: float = 100.0,
    ) -> HoverTerminalSet:
        if not np.isfinite(rho) or rho <= 0:
            raise ValueError("rho must be finite and positive")

        center = jnp.zeros((3,), dtype=model.mass.dtype)
        equilibrium = initial_state((0.0, 0.0, 0.0), model)
        hover_actuators = equilibrium[13:21]
        reference = point_reference(center)

        def terminal_error_map(error: Array) -> Array:
            state = state_from_hover_error(
                error,
                center,
                hover_actuators,
            )
            following, _, _ = advance_control_interval(
                state,
                model,
                reference,
            )
            return hover_error(
                following,
                center,
                hover_actuators,
            )

        linearization = np.asarray(
            jax.jacfwd(terminal_error_map)(jnp.zeros((ERROR_SIZE,), dtype=model.mass.dtype)),
            dtype=np.float64,
        )

        if not np.isfinite(linearization).all():
            raise RuntimeError("hover linearization contains nonfinite values")

        spectral_radius = float(np.max(np.abs(np.linalg.eigvals(linearization))))
        if spectral_radius >= 1.0:
            raise RuntimeError(
                "terminal hover controller is not locally stable: "
                f"spectral radius={spectral_radius}"
            )

        scales = np.r_[
            np.full(3, 0.25),
            np.full(3, np.deg2rad(5.0)),
            np.full(3, 0.15),
            np.full(3, 0.10),
            np.full(8, 0.05),
        ]
        q_matrix = np.diag(1.0 / scales**2)

        # Solves A.T P A - P = -Q.
        p_matrix = solve_discrete_lyapunov(
            linearization.T,
            q_matrix,
        )
        p_matrix = 0.5 * (p_matrix + p_matrix.T)

        eigenvalues = np.linalg.eigvalsh(p_matrix)
        if eigenvalues[0] <= 0:
            raise RuntimeError("terminal Lyapunov matrix is not positive definite")

        p_inverse = np.linalg.inv(p_matrix)
        position_projection = p_inverse[:3, :3]
        position_radius = float(np.sqrt(rho * np.max(np.linalg.eigvalsh(position_projection))))

        return cls(
            p_matrix=jnp.asarray(p_matrix, dtype=model.mass.dtype),
            rho=float(rho),
            hover_actuators=hover_actuators,
            position_radius=position_radius,
        )

    def metric(self, state: Array, center: Array) -> Array:
        error = hover_error(
            state,
            center,
            self.hover_actuators,
        )
        return error @ self.p_matrix @ error

    def contains(self, state: Array, center: Array) -> bool:
        state_np = np.asarray(state)
        if not np.isfinite(state_np).all():
            return False
        if not physical_actuator_state(state_np):
            return False

        value = float(self.metric(state, center))
        return value <= self.rho * (1.0 + 1e-6)

    def verify(
        self,
        model: VtolModel,
        *,
        samples: int = 8192,
        seed: int = 7,
    ) -> dict[str, float | int]:
        """Numerically check one-step invariance on the physical boundary."""
        if samples < 100:
            raise ValueError("samples must be at least 100")

        p_matrix = np.asarray(self.p_matrix, dtype=np.float64)
        eigenvalues, eigenvectors = np.linalg.eigh(p_matrix)
        inverse_square_root = eigenvectors @ np.diag(1.0 / np.sqrt(eigenvalues)) @ eigenvectors.T

        rng = np.random.default_rng(seed)
        directions = rng.normal(size=(samples, ERROR_SIZE))
        directions /= np.linalg.norm(
            directions,
            axis=1,
            keepdims=True,
        )
        errors = (np.sqrt(self.rho) * directions @ inverse_square_root.T).astype(np.float32)

        center = jnp.zeros((3,), dtype=model.mass.dtype)
        states = np.asarray(
            jax.vmap(
                lambda error: state_from_hover_error(
                    error,
                    center,
                    self.hover_actuators,
                )
            )(jnp.asarray(errors))
        )

        physical_mask = np.asarray([physical_actuator_state(state) for state in states])
        physical_states = states[physical_mask]

        if physical_states.shape[0] < samples // 4:
            raise RuntimeError("too few physical terminal-boundary samples")

        reference = point_reference(center)

        def advance(state: Array) -> Array:
            following, _, _ = advance_control_interval(
                state,
                model,
                reference,
            )
            return following

        following = np.asarray(jax.jit(jax.vmap(advance))(jnp.asarray(physical_states)))

        following_metrics = np.asarray(
            jax.vmap(lambda state: self.metric(state, center))(jnp.asarray(following))
        )

        following_physical = np.asarray([physical_actuator_state(state) for state in following])

        maximum_ratio = float(np.max(following_metrics / self.rho))

        if not following_physical.all():
            raise RuntimeError("terminal controller left physical actuator bounds")
        if maximum_ratio > 1.0 + 1e-5:
            raise RuntimeError(
                f"terminal set failed numerical invariance check: maximum ratio={maximum_ratio}"
            )

        return {
            "requested_samples": samples,
            "physical_samples": int(physical_states.shape[0]),
            "maximum_next_metric_ratio": maximum_ratio,
            "position_radius": self.position_radius,
        }
