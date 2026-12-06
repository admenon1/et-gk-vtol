"""Simple bounded wind generation."""

from __future__ import annotations

import numpy as np


def bounded_wind_sequence(
    n_steps: int,
    *,
    control_dt: float = 0.01,
    limits: tuple[float, float, float] = (4.0, 4.0, 1.0),
    target_period: float = 1.0,
    time_constant: float = 0.5,
    seed: int = 0,
) -> np.ndarray:
    """Generate smooth wind that stays inside componentwise bounds."""
    if n_steps < 1:
        raise ValueError("n_steps must be positive")
    if control_dt <= 0.0:
        raise ValueError("control_dt must be positive")
    if target_period <= 0.0:
        raise ValueError("target_period must be positive")
    if time_constant <= 0.0:
        raise ValueError("time_constant must be positive")

    bounds = np.asarray(limits, dtype=np.float32)
    if bounds.shape != (3,) or np.any(bounds <= 0.0):
        raise ValueError("limits must contain three positive values")

    rng = np.random.default_rng(seed)
    update_steps = max(1, round(target_period / control_dt))
    smoothing = 1.0 - np.exp(-control_dt / time_constant)

    wind = np.zeros(3, dtype=np.float32)
    target = np.zeros(3, dtype=np.float32)
    sequence = np.zeros((n_steps, 3), dtype=np.float32)

    for step in range(n_steps):
        if step % update_steps == 0:
            target = rng.uniform(-bounds, bounds).astype(np.float32)

        wind += smoothing * (target - wind)
        sequence[step] = wind

    return sequence
