"""Check the quadrotor physics and its nominal flight interface."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from crazyflow import Control, Dynamics, Sim, available_quadrotors
from crazyflow.dynamics import load_params, parametrize
from crazyflow.dynamics.first_principles import dynamics
from crazyflow.sim.integration import Integrator


def hover_rpm(params):
    a, b, c = params["rpm2thrust"]
    force_per_motor = -params["mass"] * params["gravity_vec"][2] / 4.0
    return (-b + np.sqrt(b * b - 4.0 * c * (a - force_per_motor))) / (2.0 * c)


@pytest.mark.parametrize("drone", available_quadrotors)
def test_first_principles_hover_is_an_equilibrium(drone):
    params = load_params(dynamics, drone)
    rpm = np.full(4, hover_rpm(params))
    derivatives = parametrize(dynamics, drone)(
        pos=np.zeros(3),
        quat=np.array([0.0, 0.0, 0.0, 1.0]),
        vel=np.zeros(3),
        ang_vel=np.zeros(3),
        cmd=rpm,
        rotor_vel=rpm,
    )
    for derivative in derivatives:
        np.testing.assert_allclose(derivative, 0.0, atol=1e-10)


def test_batched_rotor_control_preserves_hover():
    drone = "cf21B_500"
    rpm = hover_rpm(load_params(dynamics, drone))
    sim = Sim(
        n_worlds=2,
        n_drones=2,
        drone=drone,
        dynamics=Dynamics.first_principles,
        control=Control.rotor_vel,
        integrator=Integrator.rk4,
        enable_mjx=False,
    )
    try:
        initial_pos = sim.data.states.pos.at[..., 2].set(1.0)
        motors = jnp.full((2, 2, 4), rpm)
        sim.data = sim.data.replace(
            states=sim.data.states.replace(pos=initial_pos, rotor_vel=motors)
        )
        sim.rotor_vel_control(motors)
        sim.step(500)
        np.testing.assert_allclose(sim.data.states.pos, initial_pos, atol=2e-5)
        np.testing.assert_allclose(sim.data.states.vel, 0.0, atol=2e-5)
        np.testing.assert_allclose(jnp.linalg.norm(sim.data.states.quat, axis=-1), 1.0, atol=1e-6)
        np.testing.assert_allclose(sim.time, 1.0)
    finally:
        sim.close()


def test_nominal_state_controller_reaches_a_point():
    sim = Sim(
        drone="cf2x_L250",
        dynamics=Dynamics.first_principles,
        control=Control.state,
        integrator=Integrator.rk4,
        enable_mjx=False,
    )
    try:
        target = jnp.array([0.25, -0.2, 0.8])
        command = jnp.zeros((1, 1, 13)).at[..., :3].set(target)
        sim.state_control(command)
        sim.step(3000)
        np.testing.assert_allclose(sim.data.states.pos[0, 0], target, atol=0.04)
        assert np.all(np.isfinite(np.asarray(sim.data.states.rotor_vel)))
    finally:
        sim.close()


def test_quadrotor_step_has_finite_control_gradients():
    sim = Sim(
        dynamics=Dynamics.first_principles,
        control=Control.rotor_vel,
        integrator=Integrator.rk4,
        enable_mjx=False,
    )
    try:
        rpm = hover_rpm(load_params(dynamics, sim.drone))
        motors = jnp.full((1, 1, 4), rpm)
        initial_data = sim.data.replace(
            states=sim.data.states.replace(
                pos=sim.data.states.pos.at[..., 2].set(1.0), rotor_vel=motors
            )
        )

        def altitude(command):
            data = initial_data.replace(controls=initial_data.controls.replace(rotor_vel=command))
            return sim._step(data, n_steps=20).states.pos[0, 0, 2]

        gradient = jax.grad(altitude)(motors)
        assert gradient.shape == motors.shape
        assert np.all(np.isfinite(np.asarray(gradient)))
        assert np.all(np.asarray(gradient) > 0.0)
    finally:
        sim.close()


@pytest.mark.parametrize("mode", [mode for mode in Dynamics if mode != Dynamics.vtol])
def test_quadrotor_dynamics_modes_step(mode):
    sim = Sim(dynamics=mode, control=Control.state, enable_mjx=False)
    try:
        command = jnp.zeros((1, 1, 13)).at[..., 2].set(0.5)
        sim.state_control(command)
        sim.step(500)
        assert sim.data.states.pos.shape == (1, 1, 3)
        assert np.all(np.isfinite(np.asarray(sim.data.states.pos)))
        assert float(sim.data.states.pos[0, 0, 2]) > 0.2
        np.testing.assert_allclose(jnp.linalg.norm(sim.data.states.quat, axis=-1), 1.0, atol=1e-6)
    finally:
        sim.close()
