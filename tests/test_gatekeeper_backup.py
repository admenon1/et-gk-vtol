"""Reduced MPC and hard-validation tests."""

import jax.numpy as jnp

from crazyflow.dynamics.vtol import (
    initial_state,
    make_model,
)
from gatekeeper.controllers.reference_nmpc import (
    ReferenceNMPC,
    ReferenceNMPCConfig,
)
from gatekeeper.environment import (
    SphereObstacleField3D,
)
from gatekeeper.models.vtol_closed_loop import (
    point_reference_sequence,
    rollout_reference_sequence,
)
from gatekeeper.terminal_set import HoverTerminalSet
from gatekeeper.validation import validate_trajectory


def _far_environment() -> SphereObstacleField3D:
    return SphereObstacleField3D.from_dicts(
        [
            {
                "cx": 100.0,
                "cy": 0.0,
                "cz": 10.0,
                "r": 1.0,
            }
        ]
    )


def test_validator_accepts_safe_hover_trajectory():
    model = make_model()
    terminal_set = HoverTerminalSet.create(model)
    environment = _far_environment()
    state = initial_state(
        (0.0, 0.0, 10.0),
        model,
    )

    references = point_reference_sequence(
        state[:3],
        n_steps=20,
    )
    rollout = rollout_reference_sequence(
        state,
        model,
        references,
    )

    result = validate_trajectory(
        state,
        references,
        rollout,
        environment,
        terminal_set,
    )

    assert result.valid
    assert result.reason == "valid"
    assert result.minimum_clearance > 0.0
    assert result.terminal_center_clearance > 0.0


def test_validator_rejects_dense_collision():
    model = make_model()
    terminal_set = HoverTerminalSet.create(model)
    environment = SphereObstacleField3D.from_dicts(
        [
            {
                "cx": 5.0,
                "cy": 0.0,
                "cz": 10.0,
                "r": 1.0,
            }
        ]
    )
    state = initial_state(
        (0.0, 0.0, 10.0),
        model,
    )

    references = point_reference_sequence(
        state[:3],
        n_steps=20,
    )
    rollout = rollout_reference_sequence(
        state,
        model,
        references,
    )

    dense_states = rollout.dense_states.at[5, 2, :3].set(jnp.array([5.0, 0.0, 10.0]))
    collided_rollout = rollout._replace(dense_states=dense_states)

    result = validate_trajectory(
        state,
        references,
        collided_rollout,
        environment,
        terminal_set,
    )

    assert not result.valid
    assert result.reason == "path_collision"


def test_small_reduced_mpc_returns_valid_plan():
    model = make_model()
    terminal_set = HoverTerminalSet.create(model)
    environment = _far_environment()
    state = initial_state(
        (0.0, 0.0, 10.0),
        model,
    )
    goal = jnp.array([0.0, 0.0, 10.0])

    config = ReferenceNMPCConfig(
        knot_dt=0.02,
        maneuver_horizon=0.04,
        hover_horizon=0.04,
        max_iterations=2,
    )
    optimizer = ReferenceNMPC(
        model,
        environment,
        terminal_set,
        config,
    )

    optimizer.warm_up(state, goal)
    plan = optimizer.solve(state, goal)

    assert plan is not None
    assert plan.acceleration_knots.shape == (2, 3)
    assert plan.references.position.shape == (8, 3)
    assert plan.rollout.dense_states.shape == (
        8,
        5,
        21,
    )

    validation = validate_trajectory(
        state,
        plan.references,
        plan.rollout,
        environment,
        terminal_set,
    )

    assert validation.valid
