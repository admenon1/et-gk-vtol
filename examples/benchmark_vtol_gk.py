#!/usr/bin/env python3
"""Benchmark nominal, TT-GK, and ET-GK on randomized urban VTOL scenarios.

The benchmark is headless: it uses the same 21-state Babyshark dynamics,
controller, wind model, cuboid clearances, backup NMPC, and gatekeeper logic as
``examples/vtol_tt_gk.py`` without opening a MuJoCo viewer.
Scenarios without a valid initial gatekeeper plan are discarded for all methods.

Arguments:
    --n-trials [int, default: 5]
        Number of scenarios to evaluate.
    --seed [int, default: 42]
        Seed for scenario randomization and per-scenario wind seeds.
    --scenario-mode [fixed | jittered, default: jittered]
        ``fixed`` repeats the demonstrated urban geometry; ``jittered`` draws
        new initial positions, goals, and building layouts, balanced between
        clear and obstructed direct nominal routes.
    --algorithms [list: nominal | tt_gk | et_gk, default: all]
        Algorithms to compare. ``nominal`` uses the goal-seeking VTOL
        controller without a safety filter. ``tt_gk`` requests gatekeeper
        searches periodically. ``et_gk`` requests searches according to the
        remaining-switching-time event condition.
    --duration [float seconds, default: 60.0]
        Maximum simulated duration of each run.
    --max-iterations [int, default: 60]
        Maximum L-BFGS-B iterations used by the backup reference NMPC.
    --execution-mode [sync | async, default: async]
        Whether gatekeeper searches block execution or run in one background
        worker. This option does not affect the nominal baseline.
    --compute-time-bound [float seconds, default: 1.0]
        Computation-time allowance added to the asynchronous ET-GK trigger.
    --wind / --no-wind [bool, default: wind enabled]
        Enable or disable the bounded random wind disturbance.
    --plot [flag, default: disabled]
        Save one top-down trajectory comparison figure per accepted scenario.
    --output-dir [path, default: runs/vtol_benchmark]
        Directory for trial CSV, summary CSV, scenario JSON, and figures.
    --fail-fast [flag, default: disabled]
        Raise on general run errors instead of recording them and continuing.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

# Set the backend before importing Crazyflow or gatekeeper, both of which import JAX.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from crazyflow.control.vtol import VtolReference  # noqa: E402
from crazyflow.dynamics.vtol import initial_state, make_model  # noqa: E402
from gatekeeper import (  # noqa: E402
    BABYSHARK_ENCLOSING_RADIUS,
    HoverTerminalSet,
    ReferenceNMPC,
    ReferenceNMPCConfig,
    TTGatekeeper,
    TTGatekeeperConfig,
)
from gatekeeper.async_gatekeeper import AsyncGatekeeper  # noqa: E402
from gatekeeper.environment import CuboidObstacleField3D  # noqa: E402
from gatekeeper.models import (  # noqa: E402
    CONTROL_DT,
    advance_control_interval,
    goal_reference_sequence,
)
from gatekeeper.models.wind import bounded_wind_sequence  # noqa: E402


ALGORITHMS = ("nominal", "tt_gk", "et_gk")
INITIAL_PLAN_FAILURE = "could not find a valid initial gatekeeper plan"

BASE_START = np.array([-40.0, 0.0, 10.0], dtype=np.float32)
BASE_GOAL = np.array([100.0, 0.0, 10.0], dtype=np.float32)
BASE_BUILDINGS = (
    {"cx": 15.0, "cy": 7.0, "cz": 9.0, "hx": 3.0, "hy": 3.5, "hz": 15.0},
    {"cx": 17.0, "cy": -8.5, "cz": 9.0, "hx": 3.0, "hy": 2.0, "hz": 15.0},
    {"cx": 36.0, "cy": 2.0, "cz": 9.0, "hx": 3.0, "hy": 3.5, "hz": 15.0},
    {"cx": 39.0, "cy": -11.5, "cz": 9.0, "hx": 3.0, "hy": 2.0, "hz": 15.0},
)

GATEKEEPER_PERIOD = 0.1
CRUISE_SPEED = 12.0
NOMINAL_CAPTURE_DISTANCE = 28.0
DEVIATION_SLOPE = 0.139494
WIND_LIMITS = (1.0, 1.0, 0.5)
WIND_TARGET_PERIOD = 3.0
WIND_TIME_CONSTANT = 0.5
GOAL_POSITION_TOLERANCE = 2.5
GOAL_SPEED_TOLERANCE = 8.0
SCENARIO_INFLATION = BABYSHARK_ENCLOSING_RADIUS + 0.5


Building = dict[str, float]


@dataclass(frozen=True)
class Scenario:
    """One reproducible initial condition, obstacle field, and wind realization."""

    index: int
    name: str
    start: np.ndarray
    goal: np.ndarray
    buildings: tuple[Building, ...]
    wind_seed: int

    def as_json(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "name": self.name,
            "start": self.start.tolist(),
            "goal": self.goal.tolist(),
            "wind_seed": self.wind_seed,
            "buildings": [dict(building) for building in self.buildings],
        }


@dataclass
class RunResult:
    """Metrics from one algorithm on one scenario."""

    scenario_index: int
    scenario_name: str
    algorithm: str
    success: bool
    collision_count: int
    timed_out: bool
    simulated_time_s: float
    minimum_clearance_m: float
    mean_loop_cpu_ms: float
    p95_loop_cpu_ms: float
    mean_gk_cpu_ms: float
    p95_gk_cpu_ms: float
    backup_usage_pct: float
    full_gk_searches: int
    gk_samples: int
    full_search_pct: float
    initial_search_ms: float
    async_updates_accepted: int
    async_updates_rejected: int
    final_position: np.ndarray
    target_position: np.ndarray
    final_tracking_error_m: float
    error: str = ""
    trajectory: np.ndarray = field(
        default_factory=lambda: np.empty((0, 3), dtype=float),
        repr=False,
    )
    gk_sample_times_s: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=float), repr=False)
    gk_cpu_ms_series: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=float), repr=False)

    def csv_row(self) -> dict[str, Any]:
        return {
            "scenario_index": self.scenario_index,
            "scenario_name": self.scenario_name,
            "algorithm": self.algorithm,
            "success": self.success,
            "collision_count": self.collision_count,
            "timed_out": self.timed_out,
            "simulated_time_s": self.simulated_time_s,
            "minimum_clearance_m": self.minimum_clearance_m,
            "mean_loop_cpu_ms": self.mean_loop_cpu_ms,
            "p95_loop_cpu_ms": self.p95_loop_cpu_ms,
            "mean_gk_cpu_ms": self.mean_gk_cpu_ms,
            "p95_gk_cpu_ms": self.p95_gk_cpu_ms,
            "backup_usage_pct": self.backup_usage_pct,
            "full_gk_searches": self.full_gk_searches,
            "gk_samples": self.gk_samples,
            "full_search_pct": self.full_search_pct,
            "initial_search_ms": self.initial_search_ms,
            "async_updates_accepted": self.async_updates_accepted,
            "async_updates_rejected": self.async_updates_rejected,
            "final_x_m": self.final_position[0],
            "final_y_m": self.final_position[1],
            "final_z_m": self.final_position[2],
            "target_x_m": self.target_position[0],
            "target_y_m": self.target_position[1],
            "target_z_m": self.target_position[2],
            "final_tracking_error_m": self.final_tracking_error_m,
            "error": self.error,
        }


def _copy_buildings(buildings: Sequence[Building]) -> tuple[Building, ...]:
    return tuple({key: float(value) for key, value in building.items()} for building in buildings)


def _route_lateral_clearance(
    start: np.ndarray,
    goal: np.ndarray,
    building: Building,
) -> float:
    """Approximate inflated clearance from the direct route to one tall building."""
    x_left = max(float(start[0]), building["cx"] - building["hx"])
    x_right = min(float(goal[0]), building["cx"] + building["hx"])
    if x_left > x_right:
        return np.inf

    route_fraction = np.array([x_left, x_right]) - start[0]
    route_fraction /= max(float(goal[0] - start[0]), 1e-6)
    route_y = start[1] + route_fraction * (goal[1] - start[1])
    route_y_min = float(np.min(route_y))
    route_y_max = float(np.max(route_y))
    lateral_distance = max(
        route_y_min - building["cy"],
        building["cy"] - route_y_max,
        0.0,
    )
    return lateral_distance - building["hy"] - SCENARIO_INFLATION


def _buildings_are_separated(candidate: Building, buildings: Sequence[Building]) -> bool:
    """Keep randomized buildings distinct enough to leave usable urban corridors."""
    for building in buildings:
        overlap_x = abs(candidate["cx"] - building["cx"]) < (
            candidate["hx"] + building["hx"] + 2.0
        )
        overlap_y = abs(candidate["cy"] - building["cy"]) < (
            candidate["hy"] + building["hy"] + 2.0
        )
        if overlap_x and overlap_y:
            return False
    return True


def _random_buildings(
    rng: np.random.Generator,
    start: np.ndarray,
    goal: np.ndarray,
    *,
    direct_route_blocked: bool,
) -> tuple[Building, ...]:
    """Generate a varied tall-building layout with a known direct-route class."""
    n_buildings = int(rng.integers(3, 7))
    buildings: list[Building] = []

    if direct_route_blocked:
        hx = float(rng.uniform(2.2, 4.2))
        hy = float(rng.uniform(2.0, 4.8))
        cx = float(rng.uniform(5.0, 70.0))
        fraction = (cx - float(start[0])) / float(goal[0] - start[0])
        route_y = float(start[1] + fraction * (goal[1] - start[1]))
        buildings.append(
            {
                "cx": cx,
                "cy": route_y + float(rng.uniform(-0.6 * hy, 0.6 * hy)),
                "cz": 9.0,
                "hx": hx,
                "hy": hy,
                "hz": float(rng.uniform(12.0, 18.0)),
            }
        )

    attempts = 0
    while len(buildings) < n_buildings and attempts < 2000:
        attempts += 1
        candidate: Building = {
            "cx": float(rng.uniform(0.0, 75.0)),
            "cy": float(rng.uniform(-28.0, 28.0)),
            "cz": 9.0,
            "hx": float(rng.uniform(2.2, 4.2)),
            "hy": float(rng.uniform(2.0, 4.8)),
            "hz": float(rng.uniform(12.0, 18.0)),
        }

        if not _buildings_are_separated(candidate, buildings):
            continue
        if not direct_route_blocked and _route_lateral_clearance(start, goal, candidate) < 1.0:
            continue
        buildings.append(candidate)

    if len(buildings) != n_buildings:
        raise RuntimeError("could not generate a separated randomized building layout")

    return tuple(buildings)


def make_scenarios(
    rng: np.random.Generator,
    *,
    n_trials: int,
    mode: str,
) -> list[Scenario]:
    """Create fixed trials or broadly randomized clear/blocked urban routes."""
    scenarios: list[Scenario] = []

    for index in range(n_trials):
        if mode == "fixed":
            start = BASE_START.copy()
            goal = BASE_GOAL.copy()
            buildings = _copy_buildings(BASE_BUILDINGS)
            route_class = "fixed"
        else:
            start = np.array(
                [
                    rng.uniform(-55.0, -30.0),
                    rng.uniform(-18.0, 18.0),
                    rng.uniform(8.0, 13.0),
                ],
                dtype=np.float32,
            )
            goal = np.array(
                [
                    rng.uniform(85.0, 115.0),
                    rng.uniform(-18.0, 18.0),
                    rng.uniform(8.0, 13.0),
                ],
                dtype=np.float32,
            )
            direct_route_blocked = index % 2 == 1
            route_class = "blocked" if direct_route_blocked else "clear"
            buildings = _random_buildings(
                rng,
                start,
                goal,
                direct_route_blocked=direct_route_blocked,
            )

        scenarios.append(
            Scenario(
                index=index,
                name=(
                    f"urban_fixed_{index + 1:03d}"
                    if mode == "fixed"
                    else f"urban_jittered_{route_class}_{index + 1:03d}"
                ),
                start=np.asarray(start, dtype=np.float32),
                goal=np.asarray(goal, dtype=np.float32),
                buildings=buildings,
                wind_seed=int(rng.integers(0, np.iinfo(np.int32).max)),
            )
        )

    return scenarios


def _reference_from_sequence(references) -> VtolReference:
    return VtolReference(
        references.position[0],
        references.velocity[0],
        references.acceleration[0],
        references.heading[0],
        references.transition[0],
        references.bank_limit[0],
    )


@jax.jit
def nominal_reference(state, goal) -> VtolReference:
    """Return the first sample of the same nominal reference used by TT-GK."""
    references = goal_reference_sequence(
        state,
        goal,
        n_steps=1,
        cruise_speed=CRUISE_SPEED,
        capture_distance=NOMINAL_CAPTURE_DISTANCE,
    )
    return _reference_from_sequence(references)


def _safe_stats(values: Sequence[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return np.nan, np.nan
    return float(np.mean(array)), float(np.std(array))


def _percentile(values: Sequence[float], percentile: float) -> float:
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return np.nan
    return float(np.percentile(array, percentile))


def run_trial(
    algorithm: str,
    scenario: Scenario,
    *,
    model,
    terminal_set: HoverTerminalSet,
    backup: ReferenceNMPC | None,
    execute_interval,
    duration: float,
    execution_mode: str,
    compute_time_bound: float,
    wind_enabled: bool,
    max_iterations: int,
) -> RunResult:
    """Run one headless closed-loop trial."""
    del max_iterations  # Captured in ``backup``; retained in the signature for explicitness.

    duration_steps = int(round(duration / CONTROL_DT))
    gatekeeper_steps = int(round(GATEKEEPER_PERIOD / CONTROL_DT))
    compute_bound_steps = int(np.ceil(compute_time_bound / CONTROL_DT))

    environment = CuboidObstacleField3D.from_dicts(scenario.buildings)
    goal = jnp.asarray(scenario.goal, dtype=jnp.float32)

    if wind_enabled:
        wind_sequence = bounded_wind_sequence(
            duration_steps,
            control_dt=CONTROL_DT,
            limits=WIND_LIMITS,
            target_period=WIND_TARGET_PERIOD,
            time_constant=WIND_TIME_CONSTANT,
            seed=scenario.wind_seed,
        )
    else:
        wind_sequence = np.zeros((duration_steps, 3), dtype=np.float32)

    gatekeeper = None
    async_gatekeeper = None
    initial_search_ms = np.nan

    if algorithm != "nominal":
        if backup is None:
            raise ValueError("backup controller is required for gatekeeper algorithms")

        gatekeeper = TTGatekeeper(
            model,
            backup,
            environment,
            terminal_set,
            TTGatekeeperConfig(
                nominal_horizon=2.0,
                search_step=0.1,
                deviation_slope=DEVIATION_SLOPE,
                nominal_cruise_speed=CRUISE_SPEED,
                nominal_capture_distance=NOMINAL_CAPTURE_DISTANCE,
            ),
        )

        if execution_mode == "async":
            async_gatekeeper = AsyncGatekeeper(gatekeeper)

    state = jax.device_put(initial_state(tuple(scenario.start), model), jax.devices("cpu")[0])
    trajectory = [np.asarray(state[:3], dtype=float)]
    minimum_clearance = float(environment.minimum_clearance(state[:3]))

    loop_cpu_ms: list[float] = []
    gatekeeper_cpu_ms: list[float] = []
    gatekeeper_samples = 0
    full_gatekeeper_searches = 0
    executed_steps = 0
    backup_steps = 0
    collision_count = 0
    accepted_updates = 0
    rejected_updates = 0
    success = False
    last_position = np.asarray(state[:3], dtype=float)

    # Compile before collecting timing statistics.
    reference = nominal_reference(state, goal)
    warm_state, warm_dense_states, _ = execute_interval(
        state,
        reference,
        jnp.zeros(3, dtype=jnp.float32),
    )
    jax.block_until_ready(warm_state)
    warm_clearance = environment.minimum_clearance(warm_dense_states[:, :3])
    jax.block_until_ready(warm_clearance)
    np.asarray(warm_state)
    float(jnp.min(warm_clearance))

    if gatekeeper is not None:
        gatekeeper.initialize(state, control_step=0)
        gatekeeper.warm_up(state, goal)

        if async_gatekeeper is not None:
            initial_decision = gatekeeper.search_and_commit(state, goal, control_step=0)
            initial_search_ms = initial_decision.search_ms
            if initial_decision.used_fallback:
                async_gatekeeper.close()
                raise RuntimeError("could not find a valid initial gatekeeper plan")

    next_control_time = time.perf_counter()

    try:
        for control_step in range(duration_steps):
            loop_started = time.perf_counter()
            async_requested = False

            if async_gatekeeper is not None:
                async_update = async_gatekeeper.poll(state, control_step=control_step)
                if async_update is not None:
                    sample_index = async_update.request_step // gatekeeper_steps
                    if sample_index < len(gatekeeper_cpu_ms):
                        gatekeeper_cpu_ms[sample_index] = async_update.search_ms
                    if async_update.accepted:
                        accepted_updates += 1
                    else:
                        rejected_updates += 1

            if gatekeeper is None:
                reference = nominal_reference(state, goal)
                phase = "nominal"
            else:
                gatekeeper_sample = control_step % gatekeeper_steps == 0

                if gatekeeper_sample:
                    gatekeeper_samples += 1
                    gatekeeper_cpu_ms.append(0.0)

                    committed = gatekeeper.committed_plan
                    switching_step = (
                        committed.created_control_step + committed.switch_control_steps
                    )
                    remaining_steps = max(switching_step - control_step, 0)

                    trigger_steps = (
                        gatekeeper_steps + compute_bound_steps
                        if execution_mode == "async"
                        else gatekeeper_steps
                    )
                    event_active = (
                        algorithm == "tt_gk"
                        or control_step == 0
                        or remaining_steps <= trigger_steps
                    )

                    if execution_mode == "sync" and event_active:
                        full_gatekeeper_searches += 1
                        decision = gatekeeper.search_and_commit(
                            state,
                            goal,
                            control_step=control_step,
                        )
                        gatekeeper_cpu_ms[-1] = decision.search_ms
                    elif (
                        execution_mode == "async"
                        and event_active
                        and not async_gatekeeper.busy
                    ):
                        async_requested = async_gatekeeper.request(
                            state,
                            goal,
                            control_step=control_step,
                        )
                        if async_requested:
                            full_gatekeeper_searches += 1

                reference = gatekeeper.reference_at(control_step)
                phase = gatekeeper.mode_at(control_step)

            wind = jnp.asarray(wind_sequence[control_step], dtype=jnp.float32)
            following, dense_states, _ = execute_interval(state, reference, wind)
            jax.block_until_ready(following)

            following_np = np.asarray(following)
            if not np.isfinite(following_np).all():
                raise RuntimeError("VTOL state became nonfinite")

            dense_clearance = float(
                jnp.min(environment.minimum_clearance(dense_states[:, :3]))
            )
            minimum_clearance = min(minimum_clearance, dense_clearance)
            collision_detected = dense_clearance < 0.0

            executed_steps += 1
            if phase == "backup":
                backup_steps += 1

            last_position = np.asarray(following_np[:3], dtype=float)
            trajectory.append(last_position.copy())

            position_error = float(np.linalg.norm(last_position - scenario.goal))
            speed = float(np.linalg.norm(following_np[7:10]))

            if collision_detected:
                collision_count += 1
            else:
                state = following
                success = bool(
                    position_error <= GOAL_POSITION_TOLERANCE
                    and speed <= GOAL_SPEED_TOLERANCE
                )

            loop_cpu_ms.append((time.perf_counter() - loop_started) * 1000.0)

            if collision_detected or success:
                break

            # The background worker needs simulation time to progress in wall time.
            if execution_mode == "async" and gatekeeper is not None:
                next_control_time += CONTROL_DT
                remaining_wall_time = next_control_time - time.perf_counter()
                if remaining_wall_time > 0.0:
                    time.sleep(remaining_wall_time)
    finally:
        if async_gatekeeper is not None:
            async_gatekeeper.close()

    loop_array = np.asarray(loop_cpu_ms, dtype=float)
    gatekeeper_array = np.asarray(gatekeeper_cpu_ms, dtype=float)
    steady_gatekeeper_array = gatekeeper_array[1:]
    simulated_time = executed_steps * CONTROL_DT
    final_error = float(np.linalg.norm(last_position - scenario.goal))

    return RunResult(
        scenario_index=scenario.index,
        scenario_name=scenario.name,
        algorithm=algorithm,
        success=success,
        collision_count=collision_count,
        timed_out=not success and collision_count == 0,
        simulated_time_s=simulated_time,
        minimum_clearance_m=minimum_clearance,
        mean_loop_cpu_ms=float(np.mean(loop_array)),
        p95_loop_cpu_ms=_percentile(loop_array, 95),
        mean_gk_cpu_ms=(
            float(np.mean(steady_gatekeeper_array))
            if steady_gatekeeper_array.size
            else np.nan
        ),
        p95_gk_cpu_ms=_percentile(steady_gatekeeper_array, 95),
        backup_usage_pct=(100.0 * backup_steps / max(executed_steps, 1)),
        full_gk_searches=full_gatekeeper_searches,
        gk_samples=gatekeeper_samples,
        full_search_pct=(
            100.0 * full_gatekeeper_searches / gatekeeper_samples
            if gatekeeper_samples
            else np.nan
        ),
        initial_search_ms=initial_search_ms,
        async_updates_accepted=accepted_updates,
        async_updates_rejected=rejected_updates,
        final_position=last_position,
        target_position=np.asarray(scenario.goal, dtype=float),
        final_tracking_error_m=final_error,
        trajectory=np.asarray(trajectory, dtype=float),
        gk_sample_times_s=(
            np.arange(1, gatekeeper_array.size, dtype=float)
            * GATEKEEPER_PERIOD
        ),
        gk_cpu_ms_series=steady_gatekeeper_array.copy(),
    )


def error_result(scenario: Scenario, algorithm: str, error: Exception) -> RunResult:
    nan_position = np.full(3, np.nan, dtype=float)
    return RunResult(
        scenario_index=scenario.index,
        scenario_name=scenario.name,
        algorithm=algorithm,
        success=False,
        collision_count=0,
        timed_out=False,
        simulated_time_s=np.nan,
        minimum_clearance_m=np.nan,
        mean_loop_cpu_ms=np.nan,
        p95_loop_cpu_ms=np.nan,
        mean_gk_cpu_ms=np.nan,
        p95_gk_cpu_ms=np.nan,
        backup_usage_pct=np.nan,
        full_gk_searches=0,
        gk_samples=0,
        full_search_pct=np.nan,
        initial_search_ms=np.nan,
        async_updates_accepted=0,
        async_updates_rejected=0,
        final_position=nan_position,
        target_position=np.asarray(scenario.goal, dtype=float),
        final_tracking_error_m=np.nan,
        error=f"{type(error).__name__}: {error}",
    )


def print_trial_result(result: RunResult) -> None:
    if result.error:
        print(f"    ERROR: {result.error}")
        return

    print(f"    Success: {result.success} | Collisions: {result.collision_count}")
    print(f"    Min clearance: {result.minimum_clearance_m:.3f} m")
    print(
        f"    Mean loop CPU: {result.mean_loop_cpu_ms:.3f} ms | "
        f"p95 loop: {result.p95_loop_cpu_ms:.3f} ms"
    )
    if result.gk_samples:
        print(
            f"    Mean GK CPU: {result.mean_gk_cpu_ms:.3f} ms | "
            f"p95 GK: {result.p95_gk_cpu_ms:.3f} ms"
        )
        print(f"    Backup usage: {result.backup_usage_pct:.1f}%")
        print(
            f"    Full GK searches: {result.full_gk_searches} / "
            f"{result.gk_samples} samples ({result.full_search_pct:.1f}%)"
        )
    print(f"    Simulated {result.simulated_time_s:.2f} s")
    print(f"    Final position: {np.round(result.final_position, 3)} m")
    print(f"    Final target:   {np.round(result.target_position, 3)} m")
    print(f"    Final tracking error: {result.final_tracking_error_m:.4f} m")


def _summary_rows(
    results: Sequence[RunResult],
    algorithms: Sequence[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    for algorithm in algorithms:
        selected = [result for result in results if result.algorithm == algorithm]
        valid = [result for result in selected if not result.error]

        def metric(name: str) -> tuple[float, float]:
            return _safe_stats([float(getattr(result, name)) for result in valid])

        row: dict[str, Any] = {
            "algorithm": algorithm,
            "trials": len(selected),
            "errors": len(selected) - len(valid),
            "successes": sum(result.success for result in valid),
            "success_rate_pct": (
                100.0 * sum(result.success for result in valid) / len(valid)
                if valid
                else np.nan
            ),
            "collision_trials": sum(result.collision_count > 0 for result in valid),
            "collision_rate_pct": (
                100.0 * sum(result.collision_count > 0 for result in valid) / len(valid)
                if valid
                else np.nan
            ),
            "timeouts": sum(result.timed_out for result in valid),
        }

        for name in (
            "minimum_clearance_m",
            "mean_loop_cpu_ms",
            "p95_loop_cpu_ms",
            "mean_gk_cpu_ms",
            "p95_gk_cpu_ms",
            "backup_usage_pct",
            "full_gk_searches",
            "gk_samples",
            "full_search_pct",
            "initial_search_ms",
            "simulated_time_s",
            "final_tracking_error_m",
        ):
            mean, std = metric(name)
            row[f"{name}_mean"] = mean
            row[f"{name}_std"] = std

        finite_clearances = [
            result.minimum_clearance_m
            for result in valid
            if np.isfinite(result.minimum_clearance_m)
        ]
        row["minimum_clearance_m_worst"] = (
            float(np.min(finite_clearances)) if finite_clearances else np.nan
        )

        for axis, label in enumerate(("x", "y", "z")):
            final_mean, final_std = _safe_stats(
                [result.final_position[axis] for result in valid]
            )
            target_mean, target_std = _safe_stats(
                [result.target_position[axis] for result in valid]
            )
            row[f"final_{label}_m_mean"] = final_mean
            row[f"final_{label}_m_std"] = final_std
            row[f"target_{label}_m_mean"] = target_mean
            row[f"target_{label}_m_std"] = target_std
        rows.append(row)

    return rows


def _format_mean_std(row: dict[str, Any], key: str, precision: int = 3) -> str:
    mean = float(row[f"{key}_mean"])
    std = float(row[f"{key}_std"])
    if not np.isfinite(mean):
        return "--"
    return f"{mean:.{precision}f} +/- {std:.{precision}f}"


def print_summary(rows: Sequence[dict[str, Any]]) -> None:
    print("\n" + "=" * 118)
    print("AGGREGATE RESULTS (mean +/- standard deviation across valid trials)")
    print("=" * 118)

    headers = ("Method", "Success", "Collision", "Min clear [m]", "Loop CPU [ms]", "GK CPU [ms]")
    print(
        f"{headers[0]:<12}{headers[1]:>15}{headers[2]:>15}{headers[3]:>22}"
        f"{headers[4]:>27}{headers[5]:>27}"
    )
    print("-" * 118)

    for row in rows:
        valid_trials = int(row["trials"] - row["errors"])
        success = f"{row['successes']}/{valid_trials} ({row['success_rate_pct']:.1f}%)"
        collisions = (
            f"{row['collision_trials']}/{valid_trials} ({row['collision_rate_pct']:.1f}%)"
        )
        print(
            f"{row['algorithm']:<12}{success:>15}{collisions:>15}"
            f"{_format_mean_std(row, 'minimum_clearance_m'):>22}"
            f"{_format_mean_std(row, 'mean_loop_cpu_ms'):>27}"
            f"{_format_mean_std(row, 'mean_gk_cpu_ms'):>27}"
        )

    print("\nGatekeeper-specific averages")
    print("-" * 118)
    print(
        f"{'Method':<12}{'Backup [%]':>22}{'Full searches':>22}{'GK samples':>22}"
        f"{'Search rate [%]':>22}{'p95 GK [ms]':>20}"
    )
    for row in rows:
        print(
            f"{row['algorithm']:<12}"
            f"{_format_mean_std(row, 'backup_usage_pct', 2):>22}"
            f"{_format_mean_std(row, 'full_gk_searches', 2):>22}"
            f"{_format_mean_std(row, 'gk_samples', 2):>22}"
            f"{_format_mean_std(row, 'full_search_pct', 2):>22}"
            f"{_format_mean_std(row, 'p95_gk_cpu_ms'):>20}"
        )

    print("\nAdditional flight averages")
    print("-" * 122)
    print(
        f"{'Method':<12}{'p95 loop [ms]':>22}{'Sim. time [s]':>22}"
        f"{'Final error [m]':>22}{'Worst clear [m]':>20}{'Mean final position [m]':>24}"
    )
    for row in rows:
        final_position = np.array(
            [row[f"final_{axis}_m_mean"] for axis in ("x", "y", "z")],
            dtype=float,
        )
        final_position_text = (
            np.array2string(final_position, precision=2, suppress_small=True)
            if np.isfinite(final_position).all()
            else "--"
        )
        worst_clearance = float(row["minimum_clearance_m_worst"])
        worst_clearance_text = (
            f"{worst_clearance:.3f}" if np.isfinite(worst_clearance) else "--"
        )
        print(
            f"{row['algorithm']:<12}"
            f"{_format_mean_std(row, 'p95_loop_cpu_ms'):>22}"
            f"{_format_mean_std(row, 'simulated_time_s'):>22}"
            f"{_format_mean_std(row, 'final_tracking_error_m'):>22}"
            f"{worst_clearance_text:>20}"
            f"{final_position_text:>24}"
        )
    print("=" * 118 + "\n")


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_trial(
    scenario: Scenario,
    results: Sequence[RunResult],
    output_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    available = [result for result in results if not result.error]
    if not available:
        return

    figure, axes = plt.subplots(
        1,
        len(available),
        figsize=(5.2 * len(available), 5.0),
        squeeze=False,
        layout="constrained",
    )

    colors = {"nominal": "tab:red", "tt_gk": "tab:blue", "et_gk": "tab:green"}

    for axis, result in zip(axes[0], available, strict=True):
        for building in scenario.buildings:
            axis.add_patch(
                Rectangle(
                    (building["cx"] - building["hx"], building["cy"] - building["hy"]),
                    2.0 * building["hx"],
                    2.0 * building["hy"],
                    facecolor="0.35",
                    edgecolor="black",
                    alpha=0.55,
                )
            )

        trajectory = result.trajectory
        axis.plot(
            trajectory[:, 0],
            trajectory[:, 1],
            color=colors[result.algorithm],
            linewidth=2.0,
        )
        axis.scatter(*scenario.start[:2], color="black", marker="o", label="Start")
        axis.scatter(*scenario.goal[:2], color="gold", edgecolor="black", marker="D", label="Goal")
        outcome = "success" if result.success else ("collision" if result.collision_count else "timeout")
        axis.set_title(
            f"{result.algorithm}: {outcome}\n"
            f"clear={result.minimum_clearance_m:.2f} m, "
            f"searches={result.full_gk_searches}"
        )
        axis.set_xlabel("x [m]")
        axis.set_ylabel("y [m]")
        axis.grid(alpha=0.25)
        axis.axis("equal")
        axis.legend(loc="best")

    figure.suptitle(scenario.name)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-trials", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--scenario-mode",
        choices=("fixed", "jittered"),
        default="jittered",
        help="Use the demonstrated city or randomized clear/blocked urban routes.",
    )
    parser.add_argument(
        "--algorithms",
        nargs="+",
        choices=ALGORITHMS,
        default=list(ALGORITHMS),
    )
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--max-iterations", type=int, default=60)
    parser.add_argument(
        "--execution-mode",
        choices=("sync", "async"),
        default="async",
        help="Execution mode for TT-GK and ET-GK; nominal is always direct.",
    )
    parser.add_argument("--compute-time-bound", type=float, default=1.0)
    parser.add_argument(
        "--wind",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--plot", action="store_true")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/vtol_benchmark"),
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Raise immediately instead of recording a failed run and continuing.",
    )
    args = parser.parse_args()

    if args.n_trials < 1:
        parser.error("--n-trials must be positive")
    if not np.isfinite(args.duration) or args.duration < CONTROL_DT:
        parser.error(f"--duration must be finite and at least {CONTROL_DT}")
    if args.max_iterations < 1:
        parser.error("--max-iterations must be positive")
    if not np.isfinite(args.compute_time_bound) or args.compute_time_bound < 0.0:
        parser.error("--compute-time-bound must be finite and nonnegative")

    # Preserve the user's ordering while removing accidental duplicates.
    args.algorithms = list(dict.fromkeys(args.algorithms))
    return args


def _draw_building_3d(axis, building: Building) -> None:
    """Draw one cuboid building as vector faces and edges."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    x0 = building["cx"] - building["hx"]
    x1 = building["cx"] + building["hx"]
    y0 = building["cy"] - building["hy"]
    y1 = building["cy"] + building["hy"]
    z0 = max(0.0, building["cz"] - building["hz"])
    z1 = building["cz"] + building["hz"]

    corners = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ]
    )

    faces = [
        corners[[0, 1, 2, 3]],
        corners[[4, 5, 6, 7]],
        corners[[0, 1, 5, 4]],
        corners[[1, 2, 6, 5]],
        corners[[2, 3, 7, 6]],
        corners[[3, 0, 4, 7]],
    ]

    collection = Poly3DCollection(
        faces,
        facecolor="#59636e",
        edgecolor="#202830",
        linewidth=0.7,
        alpha=0.25,
    )
    axis.add_collection3d(collection)

def save_combined_trajectory_svg(
    scenario: Scenario,
    results: Sequence[RunResult],
    output_path: Path,
) -> None:
    """Save nominal, TT-GK, and ET-GK trajectories on one 3D vector plot."""
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams["svg.fonttype"] = "none"

    import matplotlib.pyplot as plt

    results_by_algorithm = {
        result.algorithm: result
        for result in results
        if not result.error
    }

    if not all(algorithm in results_by_algorithm for algorithm in ALGORITHMS):
        return

    colors = {
        "nominal": "#d62728",
        "tt_gk": "#1f77b4",
        "et_gk": "#2ca02c",
    }
    labels = {
        "nominal": "Nominal",
        "tt_gk": "TT-GK",
        "et_gk": "ET-GK",
    }

    figure = plt.figure(figsize=(11, 7), layout="constrained")
    axis = figure.add_subplot(111, projection="3d")

    for building in scenario.buildings:
        _draw_building_3d(axis, building)

    for algorithm in ALGORITHMS:
        result = results_by_algorithm[algorithm]
        trajectory = result.trajectory

        if result.success:
            outcome = "success"
        elif result.collision_count:
            outcome = "collision"
        else:
            outcome = "timeout"

        axis.plot(
            trajectory[:, 0],
            trajectory[:, 1],
            trajectory[:, 2],
            color=colors[algorithm],
            linewidth=2.2,
            label=f"{labels[algorithm]} ({outcome})",
        )

        # Mark the endpoint of each trajectory.
        axis.scatter(
            trajectory[-1, 0],
            trajectory[-1, 1],
            trajectory[-1, 2],
            color=colors[algorithm],
            s=30,
            marker="o",
        )

    axis.scatter(
        *scenario.start,
        color="black",
        marker="o",
        s=55,
        label="Start",
    )
    axis.scatter(
        *scenario.goal,
        color="gold",
        edgecolor="black",
        marker="D",
        s=65,
        label="Goal",
    )

    maximum_building_height = max(
        building["cz"] + building["hz"]
        for building in scenario.buildings
    )

    axis.set_zlim(0.0, maximum_building_height + 2.0)
    axis.set_xlabel("x [m]")
    axis.set_ylabel("y [m]")
    axis.set_zlabel("z [m]")
    axis.set_title("VTOL trajectory comparison")
    axis.view_init(elev=42.0, azim=-70.0)
    axis.set_box_aspect((2.4, 1.3, 1.0))
    axis.legend(loc="upper left")
    axis.grid(alpha=0.2)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        output_path,
        format="svg",
        bbox_inches="tight",
        transparent=True,
    )
    plt.close(figure)


def save_gk_cpu_time_svg(results: list[RunResult], output_path: Path) -> None:
    """Save TT-GK and ET-GK CPU time per gatekeeper step on one SVG plot."""
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams["svg.fonttype"] = "none"
    import matplotlib.pyplot as plt

    by_algorithm = {
        result.algorithm: result
        for result in results
        if not result.error
    }
    if "tt_gk" not in by_algorithm or "et_gk" not in by_algorithm:
        return

    fig, axis = plt.subplots(figsize=(10.0, 4.8), layout="constrained")
    for algorithm, label, color in (
        ("tt_gk", "TT-GK", "tab:blue"),
        ("et_gk", "ET-GK", "tab:red"),
    ):
        result = by_algorithm[algorithm]
        axis.plot(
            result.gk_sample_times_s,
            result.gk_cpu_ms_series,
            drawstyle="steps-post",
            linewidth=1.6,
            color=color,
            label=label,
        )

    axis.set_xlabel("Simulated time [s]")
    axis.set_ylabel("GK CPU time per step [ms]")
    axis.set_title("Gatekeeper CPU Time")
    axis.set_ylim(bottom=0.0)
    axis.grid(True, alpha=0.3)
    axis.legend()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, format="svg", bbox_inches="tight", transparent=True)
    plt.close(fig)


def main() -> None:
    args = _parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.plot:
        matplotlib_cache = args.output_dir / ".matplotlib"
        matplotlib_cache.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_cache))
        os.environ.setdefault("XDG_CACHE_HOME", str(args.output_dir / ".cache"))

    rng = np.random.default_rng(args.seed)
    scenarios = make_scenarios(
        rng,
        n_trials=args.n_trials,
        mode=args.scenario_mode,
    )

    scenario_path = args.output_dir / "scenarios.json"
    with scenario_path.open("w", encoding="utf-8") as stream:
        json.dump([scenario.as_json() for scenario in scenarios], stream, indent=2)

    model = make_model()
    terminal_set = HoverTerminalSet.create(model)
    execute_interval = jax.jit(
        lambda state, reference, wind: advance_control_interval(
            state,
            model._replace(wind=wind),
            reference,
        )
    )

    all_results: list[RunResult] = []
    skipped_scenarios = 0

    print(
        f"Benchmarking {', '.join(args.algorithms)} on {args.n_trials} "
        f"{args.scenario_mode} scenario(s)"
    )
    print(
        f"Execution={args.execution_mode}, wind={args.wind}, "
        f"duration={args.duration:.2f}s, seed={args.seed}"
    )

    for scenario in scenarios:
        print(f"\n--- Trial {scenario.index + 1}/{len(scenarios)}: {scenario.name} ---")
        print(f"  start={np.round(scenario.start, 2)} goal={np.round(scenario.goal, 2)}")
        print(f"  wind_seed={scenario.wind_seed}")

        environment = CuboidObstacleField3D.from_dicts(scenario.buildings)
        backup = None
        if any(algorithm != "nominal" for algorithm in args.algorithms):
            backup = ReferenceNMPC(
                model,
                environment,
                terminal_set,
                ReferenceNMPCConfig(
                    max_iterations=args.max_iterations,
                    maneuver_horizon=10.0,
                    cruise_speed=CRUISE_SPEED,
                ),
            )

        trial_results: list[RunResult] = []
        skip_scenario = False
        for algorithm in args.algorithms:
            print(f"\n  Running {algorithm} ...", flush=True)
            wall_started = time.perf_counter()
            try:
                result = run_trial(
                    algorithm,
                    scenario,
                    model=model,
                    terminal_set=terminal_set,
                    backup=backup,
                    execute_interval=execute_interval,
                    duration=args.duration,
                    execution_mode=args.execution_mode,
                    compute_time_bound=args.compute_time_bound,
                    wind_enabled=args.wind,
                    max_iterations=args.max_iterations,
                )
            except Exception as error:
                if isinstance(error, RuntimeError) and str(error) == INITIAL_PLAN_FAILURE:
                    elapsed = time.perf_counter() - wall_started
                    print(f"    ERROR: {error}")
                    print(f"    Benchmark wall time: {elapsed:.2f} s")
                    print("    Discarding this scenario for every algorithm (unpaired trial).")
                    skip_scenario = True
                    break
                if args.fail_fast:
                    raise
                result = error_result(scenario, algorithm, error)

            elapsed = time.perf_counter() - wall_started
            print_trial_result(result)
            print(f"    Benchmark wall time: {elapsed:.2f} s")
            trial_results.append(result)

        if skip_scenario:
            skipped_scenarios += 1
            continue

        all_results.extend(trial_results)

        if (
            len(scenarios) == 1
            and set(args.algorithms) == set(ALGORITHMS)
        ):
            save_combined_trajectory_svg(
                scenario,
                trial_results,
                args.output_dir / "trajectory_comparison.svg",
            )
            save_gk_cpu_time_svg(
                trial_results,
                args.output_dir / "gk_cpu_time_comparison.svg",
            )

        if args.plot:
            plot_trial(
                scenario,
                trial_results,
                args.output_dir / "figures" / f"trial_{scenario.index + 1:03d}.png",
            )

        write_csv(
            args.output_dir / "trial_results.csv",
            [result.csv_row() for result in all_results],
        )

    summary_rows = _summary_rows(all_results, args.algorithms)
    print_summary(summary_rows)
    write_csv(args.output_dir / "summary.csv", summary_rows)

    print(f"Raw results: {args.output_dir / 'trial_results.csv'}")
    print(f"Summary:     {args.output_dir / 'summary.csv'}")
    print(f"Scenarios:   {scenario_path}")
    print(f"Discarded unpaired scenarios: {skipped_scenarios}")
    if args.plot:
        print(f"Figures:     {args.output_dir / 'figures'}")


if __name__ == "__main__":
    main()
