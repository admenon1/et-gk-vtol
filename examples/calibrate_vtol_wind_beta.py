"""Estimate an empirical VTOL wind-deviation slope."""

from __future__ import annotations

import argparse
import os

import numpy as np


WIND_LIMITS = (1.0, 1.0, 0.5)

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--safety-factor", type=float, default=1.2)
    args = parser.parse_args()

    if args.trials < 1:
        parser.error("--trials must be positive")
    if args.safety_factor < 1.0:
        parser.error("--safety-factor must be at least 1.0")

    os.environ.setdefault("JAX_PLATFORMS", "cpu")

    import jax
    import jax.numpy as jnp

    from crazyflow.control.vtol_flight import FlightPlan, reference_for_time
    from crazyflow.dynamics.vtol import initial_state, make_model
    from gatekeeper.models.vtol_closed_loop import (
        CONTROL_DT,
        advance_control_interval,
    )
    from gatekeeper.models.wind import bounded_wind_sequence

    plan = FlightPlan(
        altitude=10.0,
        cruise_speed=12.0,
        initial_hover=2.0,
        acceleration_time=5.0,
        cruise_time=8.0,
        deceleration_time=8.0,
        final_hover=5.0,
    )

    model = make_model()
    start = initial_state(
        (0.0, 0.0, plan.altitude),
        model,
    )

    n_steps = round(plan.duration / CONTROL_DT)
    reference_times = CONTROL_DT * jnp.arange(
        n_steps,
        dtype=jnp.float32,
    )
    deviation_times = CONTROL_DT * jnp.arange(
        1,
        n_steps + 1,
        dtype=jnp.float32,
    )

    def simulate(winds):
        def control_step(state, values):
            time, wind = values
            reference = reference_for_time(time, plan)

            following, _, _ = advance_control_interval(
                state,
                model._replace(wind=wind),
                reference,
            )

            return following, following[:3]

        return jax.lax.scan(
            control_step,
            start,
            (reference_times, winds),
        )[1]

    simulate = jax.jit(simulate)

    zero_wind = jnp.zeros(
        (n_steps, 3),
        dtype=jnp.float32,
    )
    nominal_positions = simulate(zero_wind)
    jax.block_until_ready(nominal_positions)

    empirical_beta = 0.0

    for trial in range(args.trials):
        winds = bounded_wind_sequence(
            n_steps,
            control_dt=CONTROL_DT,
            limits=WIND_LIMITS,
            target_period=1.0,
            time_constant=0.5,
            seed=args.seed + trial,
        )

        disturbed_positions = simulate(jnp.asarray(winds))

        position_deviation = jnp.linalg.norm(
            disturbed_positions - nominal_positions,
            axis=1,
        )

        trial_beta = float(jnp.max(position_deviation / deviation_times))

        empirical_beta = max(
            empirical_beta,
            trial_beta,
        )

    recommended_beta = args.safety_factor * empirical_beta

    print(f"Trials: {args.trials}")
    print(f"Wind limits: |wx| <= {WIND_LIMITS[0]} m/s, |wy| <= {WIND_LIMITS[1]} m/s, |wz| <= {WIND_LIMITS[2]} m/s")
    print(f"Empirical beta: {empirical_beta:.6f} m/s")
    print(f"Recommended beta: {recommended_beta:.6f} m/s")
    print()
    print("Set in examples/vtol_tt_gk.py:")
    print(f"DEVIATION_SLOPE = {recommended_beta:.6f}")


if __name__ == "__main__":
    main()
