"""Check hover-to-wingborne cruise and the complete return to hover."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from crazyflow.control.vtol import nominal
from crazyflow.control.vtol_flight import FlightPlan, reference_for_time
from crazyflow.dynamics.vtol import (
    VARIANTS,
    aerodynamic_forces_moments,
    initial_state,
    make_model,
    quaternion_to_rotation_matrix,
    step,
)


@pytest.mark.parametrize("time", [0.0, 4.0, 9.0, 16.0, 24.0, 28.0, 37.0, 48.0, 64.0])
def test_flight_reference_derivatives_match_through_both_transitions(time):
    time = jnp.asarray(time)
    reference = reference_for_time(time)
    velocity = jax.jacfwd(lambda t: reference_for_time(t).position)(time)
    acceleration = jax.jacfwd(lambda t: reference_for_time(t).velocity)(time)
    np.testing.assert_allclose(velocity, reference.velocity, atol=3e-6)
    np.testing.assert_allclose(acceleration, reference.acceleration, atol=3e-6)


def test_flight_reference_ends_at_a_stationary_forward_position():
    plan = FlightPlan()
    distance = plan.cruise_speed * (
        plan.acceleration_time / 2 + plan.cruise_time + plan.deceleration_time / 2
    )
    for time in (plan.hover_start, plan.duration, plan.duration + 10):
        reference = reference_for_time(time, plan)
        np.testing.assert_allclose(reference.position, [distance, 0, plan.altitude], atol=1e-4)
        np.testing.assert_array_equal(reference.velocity, 0)
        np.testing.assert_array_equal(reference.acceleration, 0)
        assert float(reference.transition) == 0


def test_flight_plan_rejects_invalid_timing_and_speed():
    for argument in ({"deceleration_time": 0}, {"cruise_speed": -1}, {"altitude": float("nan")}):
        with pytest.raises(ValueError):
            FlightPlan(**argument)


@jax.jit
def simulate_flight(model):
    plan = FlightPlan()
    dt = 0.04
    times = jnp.arange(round(plan.duration / dt)) * dt

    def advance(state, time):
        reference = reference_for_time(time, plan)
        command = nominal(state, model, reference)
        following = step(state, command, model, dt)
        target = reference_for_time(time + dt, plan).position
        return following, (following, command, target)

    _, results = jax.lax.scan(advance, initial_state((0, 0, plan.altitude), model), times)
    return times + dt, results


@pytest.mark.parametrize("variant", VARIANTS)
def test_default_flight_cruises_on_the_wing_and_returns_to_hover(variant):
    model, plan = make_model(variant), FlightPlan()
    times, (states, commands, targets) = simulate_flight(model)
    times, states, commands, targets = map(np.asarray, (times, states, commands, targets))
    assert np.isfinite(states).all()
    assert np.isfinite(commands).all()
    assert np.all((commands[:, :5] >= 0) & (commands[:, :5] <= 1))
    assert np.max(np.abs(commands[:, 5:])) <= 1
    np.testing.assert_allclose(np.linalg.norm(states[:, 3:7], axis=1), 1, atol=2e-6)
    assert np.max(np.abs(states[:, 2] - plan.altitude)) < 1.2
    assert np.max(np.linalg.norm(states[:, :3] - targets, axis=1)) < 5

    hovering = times < plan.initial_hover
    np.testing.assert_allclose(
        states[hovering, :3], np.tile([0, 0, plan.altitude], (hovering.sum(), 1)), atol=0.01
    )
    cruising = (times >= plan.deceleration_start - 4) & (times < plan.deceleration_start)
    np.testing.assert_allclose(states[cruising, 7], plan.cruise_speed, atol=0.15)
    assert np.max(states[cruising, 13:17]) < 0.02
    assert np.min(states[cruising, 17]) > 0.1
    cruise_state = jnp.asarray(states[np.flatnonzero(cruising)[-1]])
    wing_force, _ = aerodynamic_forces_moments(cruise_state, model)
    vertical_wing_force = (quaternion_to_rotation_matrix(cruise_state[3:7]) @ wing_force)[2]
    assert float(vertical_wing_force / (model.mass * model.gravity)) > 0.95

    np.testing.assert_allclose(states[-1, :3], targets[-1], atol=0.1)
    assert np.linalg.norm(states[-1, 7:10]) < 0.03
    assert np.linalg.norm(states[-1, 10:13]) < 0.03
    assert states[-1, 17] < 1e-3
    assert np.min(states[-1, 13:17]) > 0.4
