"""Model consistency and terminal-set checks for VTOL gatekeeper."""

import jax.numpy as jnp
import numpy as np

from crazyflow.control.vtol import VtolReference, nominal
from crazyflow.dynamics.vtol import initial_state, make_model, step
from gatekeeper.environment import (
    BABYSHARK_ENCLOSING_RADIUS,
    SphereObstacleField3D,
)
from gatekeeper.models.vtol_closed_loop import (
    acceleration_reference_sequence,
    point_reference_sequence,
    rollout_reference_sequence,
)
from gatekeeper.terminal_set import HoverTerminalSet


def test_body_inflated_sphere_clearance():
    environment = SphereObstacleField3D.from_dicts(
        [{"cx": 5.0, "cy": 0.0, "cz": 0.0, "r": 1.0}],
        safety_margin=0.5,
    )

    clearance = float(environment.minimum_clearance(jnp.array([0.0, 0.0, 0.0])))

    expected = 5.0 - 1.0 - BABYSHARK_ENCLOSING_RADIUS - 0.5
    np.testing.assert_allclose(clearance, expected, atol=1e-6)


def test_reference_rollout_matches_repeated_public_vtol_step():
    model = make_model()
    state = initial_state((0.0, 0.0, 10.0), model)
    references = point_reference_sequence(
        jnp.array([2.0, 1.0, 11.0]),
        n_steps=20,
    )

    rollout = rollout_reference_sequence(
        state,
        model,
        references,
    )

    repeated = state
    for index in range(references.position.shape[0]):
        reference = VtolReference(
            references.position[index],
            references.velocity[index],
            references.acceleration[index],
            references.heading[index],
            references.transition[index],
            references.bank_limit[index],
        )
        command = nominal(repeated, model, reference)
        repeated = step(
            repeated,
            command,
            model,
            0.01,
            substeps=5,
        )

    np.testing.assert_allclose(
        rollout.final_state,
        repeated,
        rtol=2e-6,
        atol=2e-6,
    )
    assert rollout.dense_states.shape == (20, 5, 21)
    assert rollout.commands.shape == (20, 8)


def test_acceleration_references_start_continuously():
    model = make_model()
    state = initial_state((1.0, 2.0, 10.0), model)
    state = state.at[7:10].set(jnp.array([1.0, -0.5, 0.2]))

    references = acceleration_reference_sequence(
        state,
        jnp.zeros((3, 3)),
        knot_steps=20,
        hover_steps=40,
    )

    np.testing.assert_allclose(references.position[0], state[:3])
    np.testing.assert_allclose(references.velocity[0], state[7:10])
    assert references.position.shape == (100, 3)
    assert references.velocity.shape == (100, 3)
    assert references.acceleration.shape == (100, 3)
    assert references.transition.shape == (100,)
    assert references.transition[0] > 0.0
    assert references.transition[-1] == 0.0


def test_full_rollout_contains_actuator_lag():
    model = make_model()
    state = initial_state((0.0, 0.0, 10.0), model)
    references = point_reference_sequence(
        jnp.array([20.0, 0.0, 10.0]),
        n_steps=1,
    )

    rollout = rollout_reference_sequence(
        state,
        model,
        references,
    )

    command = np.asarray(rollout.commands[0])
    following_actuators = np.asarray(rollout.final_state[13:21])

    # The actuator state moves toward, but does not jump to, its command.
    assert not np.allclose(following_actuators, command)
    assert np.linalg.norm(following_actuators - command) < np.linalg.norm(
        np.asarray(state[13:21]) - command
    )


def test_hover_terminal_set_is_numerically_invariant():
    model = make_model()
    terminal_set = HoverTerminalSet.create(model)
    result = terminal_set.verify(model, samples=2048, seed=7)

    assert result["physical_samples"] >= 512
    assert result["maximum_next_metric_ratio"] <= 1.0 + 1e-5
    assert 0.0 < result["position_radius"] < 0.5
