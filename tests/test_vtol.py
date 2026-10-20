"""Hover trim, actuator conventions, differentiability, and point navigation."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from crazyflow.control.vtol import nominal, point_reference
from crazyflow.dynamics.vtol import (
    VARIANTS,
    aerodynamic_angles,
    control_affine_terms,
    derivative,
    forces_and_moments,
    initial_state,
    make_model,
    step,
)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("mass_scale", [1.0, 1.25])
def test_hover_balances_weight_and_asymmetric_arms(variant, mass_scale):
    model = make_model(variant, mass_scale=mass_scale)
    state = initial_state(model=model)
    force, moment = forces_and_moments(state, model)
    np.testing.assert_allclose(force, [0, 0, float(model.mass * model.gravity)], atol=2e-5)
    np.testing.assert_allclose(moment, 0, atol=2e-6)
    np.testing.assert_allclose(derivative(state, state[13:], model), 0, atol=2e-6)
    assert state[13] > state[14]


def test_rotor_order_force_and_moment_signs():
    model = make_model()
    state = initial_state(model=model).at[13:18].set(0)
    for rotor in range(4):
        force, moment = forces_and_moments(state.at[13 + rotor].set(0.5), model)
        thrust = float(model.lift_thrust_max[rotor]) * 0.5
        expected_moment = np.cross(np.asarray(model.rotor_positions[rotor]), [0, 0, thrust])
        expected_moment[2] += float(model.rotor_yaw_signs[rotor] * model.rotor_torque_ratio) * thrust
        np.testing.assert_allclose(force, [0, 0, thrust], rtol=2e-6, atol=2e-6)
        np.testing.assert_allclose(moment, expected_moment, rtol=2e-6, atol=2e-6)


@pytest.mark.parametrize("variant", VARIANTS)
def test_actuator_command_affinity_and_finite_state_gradients(variant):
    model = make_model(variant)
    hover = initial_state(model=model)
    moving = hover.at[7:13].set(jnp.array([15.0, -2.0, -3.0, 0.3, -0.2, 0.1]))
    moving = moving.at[17:21].set(jnp.array([0.5, -0.2, 0.1, 0.3]))
    for state in (hover, moving):
        command = state[13:]
        f, g = control_affine_terms(state, model)
        np.testing.assert_allclose(derivative(state, command, model), f + g @ command, atol=4e-6)
        np.testing.assert_allclose(jax.jacfwd(derivative, 1)(state, command, model), g, atol=0)
        assert np.isfinite(jax.jacfwd(derivative, 0)(state, command, model)).all()
        assert np.isfinite(jax.jacfwd(aerodynamic_angles, 0)(state, model)[0]).all()


def test_rk4_preserves_quaternion_and_actuator_lag():
    model = make_model()
    state = initial_state(model=model).at[10:13].set(jnp.array([0.2, -0.1, 0.15]))
    command = state[13:].at[4].set(0.7).at[5].set(0.2)
    result = jax.jit(step, static_argnames=("substeps",))(state, command, model, 0.04, substeps=8)
    exact = command + (state[13:] - command) * jnp.exp(-0.04 / model.tau)
    np.testing.assert_allclose(result[13:], exact, rtol=3e-5, atol=3e-6)
    np.testing.assert_allclose(jnp.linalg.norm(result[3:7]), 1, atol=2e-7)


@pytest.mark.parametrize("variant", VARIANTS)
def test_nominal_tracks_waypoint_with_bounded_actuators(variant):
    model = make_model(variant)
    state = initial_state((0, 0, 10), model)
    reference = point_reference(jnp.array([2, 1, 11]))

    def advance(current, _):
        command = nominal(current, model, reference)
        following = step(current, command, model, 0.04)
        return following, (following, command)

    final, (states, commands) = jax.jit(
        lambda current: jax.lax.scan(advance, current, None, length=500)
    )(state)
    assert np.isfinite(states).all()
    assert np.isfinite(commands).all()
    assert np.all((np.asarray(commands[:, :5]) >= 0) & (np.asarray(commands[:, :5]) <= 1))
    assert np.all(np.abs(np.asarray(commands[:, 5:])) <= 1)
    np.testing.assert_allclose(final[:3], reference.position, atol=0.04)
    np.testing.assert_allclose(final[7:13], 0, atol=0.02)
    assert np.min(np.asarray(states[:, 2])) > 9.8


def test_nominal_holds_hover_and_has_finite_gradients():
    model = make_model()
    state = initial_state(model=model)
    reference = point_reference(state[:3])
    command = jax.jit(nominal)(state, model, reference)
    np.testing.assert_allclose(command, state[13:], atol=2e-7)
    assert np.isfinite(jax.jacfwd(nominal, 0)(state, model, reference)).all()
    for waypoint in ([100, -100, 100], [-100, 100, -100]):
        saturated = nominal(state, model, point_reference(jnp.array(waypoint)))
        assert np.all((np.asarray(saturated[:5]) >= 0) & (np.asarray(saturated[:5]) <= 1))
        assert np.all(np.abs(np.asarray(saturated[5:])) <= 1)
