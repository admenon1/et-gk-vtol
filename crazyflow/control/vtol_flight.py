"""Smooth hover, forward cruise, deceleration, and stationary hover references."""

import math
from dataclasses import dataclass

import jax.numpy as jnp
from jax import Array

from crazyflow.control.vtol import VtolReference, smooth_step


@dataclass(frozen=True)
class FlightPlan:
    """Straight flight along world +x at constant altitude; times are in seconds."""

    altitude: float = 30.0
    cruise_speed: float = 21.0
    initial_hover: float = 4.0
    acceleration_time: float = 12.0
    cruise_time: float = 12.0
    deceleration_time: float = 20.0
    final_hover: float = 16.0

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")

    @property
    def cruise_start(self) -> float:
        """Time at which the commanded speed first reaches cruise speed."""
        return self.initial_hover + self.acceleration_time

    @property
    def deceleration_start(self) -> float:
        """Time at which the commanded speed begins returning to zero."""
        return self.cruise_start + self.cruise_time

    @property
    def hover_start(self) -> float:
        """Time at which the final stationary target is reached."""
        return self.deceleration_start + self.deceleration_time

    @property
    def duration(self) -> float:
        """Total flight time including the final settling period."""
        return self.hover_start + self.final_hover


def reference_for_time(time: Array, plan: FlightPlan = FlightPlan()) -> VtolReference:
    """Return consistent position, velocity, and acceleration through both transitions.

    Velocity is the difference of two smooth ramps. Analytically integrating
    them keeps the final hover position fixed after deceleration, with no
    position reset when the flight mode changes.
    """
    time = jnp.asarray(time, dtype=jnp.float32)

    def ramp(start: float, duration: float) -> tuple[Array, Array, Array]:
        elapsed = time - start
        fraction = jnp.clip(elapsed / duration, 0.0, 1.0)
        speed = smooth_step(fraction)
        acceleration = 6.0 * fraction * (1.0 - fraction) / duration
        distance = duration * (fraction**3 - 0.5 * fraction**4) + jnp.maximum(
            elapsed - duration, 0.0
        )
        return distance, speed, acceleration

    up = ramp(plan.initial_hover, plan.acceleration_time)
    down = ramp(plan.deceleration_start, plan.deceleration_time)
    distance, speed, acceleration = (plan.cruise_speed * (a - b) for a, b in zip(up, down))
    zero = jnp.zeros_like(time)
    return VtolReference(
        jnp.stack((distance, zero, zero + plan.altitude)),
        jnp.stack((speed, zero, zero)),
        jnp.stack((acceleration, zero, zero)),
        zero,
        speed / plan.cruise_speed,
    )


__all__ = ["FlightPlan", "reference_for_time"]
