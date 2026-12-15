"""Time-triggered gatekeeper using full VTOL rollouts."""

from __future__ import annotations

from dataclasses import dataclass
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from crazyflow.dynamics.vtol import VtolModel
from gatekeeper.controllers.reference_nmpc import (
    ReferenceNMPC,
)
from gatekeeper.environment import (
    SphereObstacleField3D,
)
from gatekeeper.models.vtol_closed_loop import (
    CONTROL_DT,
    PHYSICS_SUBSTEPS,
    ReferenceSequence,
    Rollout,
    goal_reference_sequence,
    point_reference_sequence,
    rollout_reference_sequence,
)
from gatekeeper.terminal_set import (
    HoverTerminalSet,
)
from gatekeeper.types import (
    CandidateTrajectory,
    CommittedPlan,
    GatekeeperDecision,
)
from gatekeeper.validation import (
    ValidationResult,
    validate_trajectory,
)


@dataclass(frozen=True)
class TTGatekeeperConfig:
    """Timing and nominal-reference settings."""

    nominal_horizon: float = 2.0
    search_step: float = 0.1
    deviation_slope: float = 0.0
    nominal_cruise_speed: float = 12.0
    nominal_capture_distance: float = 40.0

    def __post_init__(self) -> None:
        nominal_steps = self.nominal_control_steps
        search_steps = self.search_control_steps

        if nominal_steps % search_steps != 0:
            raise ValueError("nominal_horizon must be an integer multiple of search_step")

        if not np.isfinite(self.deviation_slope) or self.deviation_slope < 0.0:
            raise ValueError("deviation_slope must be finite and nonnegative")

        if not np.isfinite(self.nominal_cruise_speed) or self.nominal_cruise_speed <= 0.0:
            raise ValueError("nominal_cruise_speed must be finite and positive")

        if not np.isfinite(self.nominal_capture_distance) or self.nominal_capture_distance <= 0.0:
            raise ValueError("nominal_capture_distance must be finite and positive")

    @staticmethod
    def _control_steps(
        duration: float,
        name: str,
    ) -> int:
        raw = duration / CONTROL_DT
        rounded = int(round(raw))

        if rounded < 1 or not np.isclose(
            raw,
            rounded,
        ):
            raise ValueError(f"{name} must be a positive integer multiple of {CONTROL_DT}")

        return rounded

    @property
    def nominal_control_steps(
        self,
    ) -> int:
        return self._control_steps(
            self.nominal_horizon,
            "nominal_horizon",
        )

    @property
    def search_control_steps(
        self,
    ) -> int:
        return self._control_steps(
            self.search_step,
            "search_step",
        )


def _combine_references(
    nominal: ReferenceSequence,
    backup: ReferenceSequence,
    nominal_steps: int,
) -> ReferenceSequence:
    """Join a nominal prefix and a backup sequence."""
    if nominal_steps == 0:
        return backup

    return ReferenceSequence(
        position=jnp.concatenate(
            (
                nominal.position[:nominal_steps],
                backup.position,
            ),
            axis=0,
        ),
        velocity=jnp.concatenate(
            (
                nominal.velocity[:nominal_steps],
                backup.velocity,
            ),
            axis=0,
        ),
        acceleration=jnp.concatenate(
            (
                nominal.acceleration[:nominal_steps],
                backup.acceleration,
            ),
            axis=0,
        ),
        heading=jnp.concatenate(
            (
                nominal.heading[:nominal_steps],
                backup.heading,
            ),
            axis=0,
        ),
        transition=jnp.concatenate(
            (
                nominal.transition[:nominal_steps],
                backup.transition,
            ),
            axis=0,
        ),
        bank_limit=jnp.concatenate(
            (
                nominal.bank_limit[:nominal_steps],
                backup.bank_limit,
            ),
            axis=0,
        ),
        terminal_center=(backup.terminal_center),
        maneuver_terminal_velocity=(backup.maneuver_terminal_velocity),
    )


def _combine_rollouts(
    nominal: Rollout,
    backup: Rollout,
    nominal_steps: int,
) -> Rollout:
    """Join nominal and backup rollout segments."""
    if nominal_steps == 0:
        return backup

    return Rollout(
        final_state=(backup.final_state),
        control_states=jnp.concatenate(
            (
                nominal.control_states[:nominal_steps],
                backup.control_states,
            ),
            axis=0,
        ),
        dense_states=jnp.concatenate(
            (
                nominal.dense_states[:nominal_steps],
                backup.dense_states,
            ),
            axis=0,
        ),
        commands=jnp.concatenate(
            (
                nominal.commands[:nominal_steps],
                backup.commands,
            ),
            axis=0,
        ),
    )


class TTGatekeeper:
    """Full-dynamics time-triggered gatekeeper."""

    def __init__(
        self,
        model: VtolModel,
        backup_controller: ReferenceNMPC,
        environment: SphereObstacleField3D,
        terminal_set: HoverTerminalSet,
        config: TTGatekeeperConfig = (TTGatekeeperConfig()),
    ):
        self.model = model
        self.backup = backup_controller
        self.environment = environment
        self.terminal_set = terminal_set
        self.config = config

        self._committed: CommittedPlan | None = None
        self.last_candidate: CandidateTrajectory | None = None

        self._nominal_rollout = jax.jit(
            lambda state, references: rollout_reference_sequence(
                state,
                self.model,
                references,
            )
        )

    @property
    def committed_plan(
        self,
    ) -> CommittedPlan:
        if self._committed is None:
            raise RuntimeError("gatekeeper has not been initialized")

        return self._committed

    def set_committed_plan(self, plan: CommittedPlan) -> None:
        """Replace the committed plan after asynchronous validation."""
        self._committed = plan
        self.last_candidate = None

    def initialize(
        self,
        state: Array,
        *,
        control_step: int = 0,
        require_terminal_membership: bool = True,
    ) -> None:
        """Commit the initial stationary hover."""
        state = jnp.asarray(
            state,
            dtype=jnp.float32,
        )

        if state.shape != (21,):
            raise ValueError("state must have shape (21,)")

        if control_step < 0:
            raise ValueError("control_step must be nonnegative")

        if not np.isfinite(np.asarray(state)).all():
            raise ValueError("state must be finite")

        center = state[:3]

        if (
            require_terminal_membership
            and not self.terminal_set.contains(state, center)
        ):
            raise ValueError("initial state is not inside the hover terminal set")

        center_clearance = float(
            self.environment.minimum_clearance(center) - self.terminal_set.position_radius
        )

        if center_clearance < 0.0:
            raise ValueError("initial hover terminal set intersects an obstacle")

        references = point_reference_sequence(
            center,
            n_steps=1,
        )

        self._committed = CommittedPlan(
            references=references,
            created_control_step=(control_step),
            switch_control_steps=0,
            ts_star=0.0,
        )
        self.last_candidate = None

    def warm_up(
        self,
        state: Array,
        goal: Array,
    ) -> float:
        """Compile fixed-shape computations."""
        state = jnp.asarray(
            state,
            dtype=jnp.float32,
        )
        goal = jnp.asarray(
            goal,
            dtype=jnp.float32,
        )

        references = goal_reference_sequence(
            state,
            goal,
            n_steps=(self.config.nominal_control_steps),
            cruise_speed=(self.config.nominal_cruise_speed),
            capture_distance=(self.config.nominal_capture_distance),
        )

        rollout = self._nominal_rollout(
            state,
            references,
        )
        jax.block_until_ready(rollout.final_state)

        return self.backup.warm_up(
            state,
            goal,
        )

    def reference_at(
        self,
        control_step: int,
    ):
        return self.committed_plan.reference_at(control_step)

    def mode_at(
        self,
        control_step: int,
    ) -> str:
        return self.committed_plan.phase_at(control_step)

    def _nominal_prefix_is_safe(
        self,
        initial_state: Array,
        nominal_rollout: Rollout,
        nominal_steps: int,
    ) -> bool:
        initial_clearance = float(self.environment.minimum_clearance(initial_state[:3]))

        if initial_clearance < 0.0:
            return False

        if nominal_steps == 0:
            return True

        dense_states = np.asarray(nominal_rollout.dense_states[:nominal_steps]).reshape((-1, 21))

        physics_dt = CONTROL_DT / PHYSICS_SUBSTEPS
        times = physics_dt * np.arange(
            1,
            dense_states.shape[0] + 1,
        )

        clearances = np.asarray(
            self.environment.minimum_clearance(jnp.asarray(dense_states[:, :3]))
        )

        robust_clearances = clearances - self.config.deviation_slope * times

        return bool(np.all(robust_clearances >= 0.0))

    @staticmethod
    def _switch_state(
        initial_state: Array,
        nominal_rollout: Rollout,
        nominal_steps: int,
    ) -> Array:
        if nominal_steps == 0:
            return initial_state

        return nominal_rollout.control_states[nominal_steps - 1]

    def _commit(
        self,
        candidate: CandidateTrajectory,
        *,
        control_step: int,
    ) -> None:
        self._committed = CommittedPlan(
            references=(candidate.references),
            created_control_step=(control_step),
            switch_control_steps=(candidate.switch_control_steps),
            ts_star=(candidate.ts_star),
        )
        self.last_candidate = candidate

    def search_and_commit(
        self,
        state: Array,
        goal: Array,
        *,
        control_step: int,
    ) -> GatekeeperDecision:
        """Find and commit the latest valid switching time."""
        state = jnp.asarray(
            state,
            dtype=jnp.float32,
        )
        goal = jnp.asarray(
            goal,
            dtype=jnp.float32,
        )

        if state.shape != (21,):
            raise ValueError("state must have shape (21,)")

        if goal.shape != (3,):
            raise ValueError("goal must have shape (3,)")

        if control_step < 0:
            raise ValueError("control_step must be nonnegative")

        if not np.isfinite(np.asarray(state)).all():
            raise ValueError("state must be finite")

        if not np.isfinite(np.asarray(goal)).all():
            raise ValueError("goal must be finite")

        if self._committed is None:
            self.initialize(
                state,
                control_step=control_step,
            )

        started = time.perf_counter()

        nominal_references = goal_reference_sequence(
            state,
            goal,
            n_steps=(self.config.nominal_control_steps),
            cruise_speed=(self.config.nominal_cruise_speed),
            capture_distance=(self.config.nominal_capture_distance),
        )

        nominal_rollout = self._nominal_rollout(
            state,
            nominal_references,
        )
        jax.block_until_ready(nominal_rollout.final_state)

        total_backup_ms = 0.0
        candidates_tested = 0
        plans_tested = 0
        last_validation: ValidationResult | None = None

        maximum = self.config.nominal_control_steps
        decrement = self.config.search_control_steps

        for switch_steps in range(
            maximum,
            -1,
            -decrement,
        ):
            candidates_tested += 1

            if not self._nominal_prefix_is_safe(
                state,
                nominal_rollout,
                switch_steps,
            ):
                continue

            switch_state = self._switch_state(
                state,
                nominal_rollout,
                switch_steps,
            )

            backup_started = time.perf_counter()

            try:
                backup_plan = self.backup.solve(
                    switch_state,
                    goal,
                )
            except Exception:
                backup_plan = None

            total_backup_ms += (time.perf_counter() - backup_started) * 1000.0

            if backup_plan is None:
                continue

            plans_tested += 1

            references = _combine_references(
                nominal_references,
                backup_plan.references,
                switch_steps,
            )
            rollout = _combine_rollouts(
                nominal_rollout,
                backup_plan.rollout,
                switch_steps,
            )

            validation = validate_trajectory(
                state,
                references,
                rollout,
                self.environment,
                self.terminal_set,
                deviation_slope=(self.config.deviation_slope),
            )
            last_validation = validation

            if not validation.valid:
                continue

            ts_star = switch_steps * CONTROL_DT

            candidate = CandidateTrajectory(
                ts_star=ts_star,
                switch_control_steps=(switch_steps),
                references=references,
                rollout=rollout,
                backup_plan=(backup_plan),
                validation=validation,
            )

            self._commit(
                candidate,
                control_step=control_step,
            )

            search_ms = (time.perf_counter() - started) * 1000.0

            return GatekeeperDecision(
                reference=(self.committed_plan.reference_at(control_step)),
                mode=(self.committed_plan.phase_at(control_step)),
                ts_star=ts_star,
                search_ms=search_ms,
                backup_ms=(total_backup_ms),
                candidates_tested=(candidates_tested),
                plans_tested=(plans_tested),
                used_fallback=False,
                validation=validation,
                failure_reason=None,
            )

        search_ms = (time.perf_counter() - started) * 1000.0

        phase = self.committed_plan.phase_at(control_step)

        return GatekeeperDecision(
            reference=(self.committed_plan.reference_at(control_step)),
            mode=f"committed_{phase}",
            ts_star=None,
            search_ms=search_ms,
            backup_ms=total_backup_ms,
            candidates_tested=(candidates_tested),
            plans_tested=plans_tested,
            used_fallback=True,
            validation=last_validation,
            failure_reason=("no_valid_candidate"),
        )
