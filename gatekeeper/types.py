"""Shared result types for full-dynamics gatekeeper."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from crazyflow.control.vtol import VtolReference
from gatekeeper.models.vtol_closed_loop import (
    ReferenceSequence,
    Rollout,
)
from gatekeeper.validation import ValidationResult


@dataclass(frozen=True)
class BackupPlan:
    """One backup-reference proposal and its full-state rollout."""

    acceleration_knots: np.ndarray
    references: ReferenceSequence
    rollout: Rollout
    objective: float
    solve_ms: float
    solver_success: bool
    solver_message: str


@dataclass(frozen=True)
class CandidateTrajectory:
    """Validated nominal-prefix and backup candidate."""

    ts_star: float
    switch_control_steps: int
    references: ReferenceSequence
    rollout: Rollout
    backup_plan: BackupPlan
    validation: ValidationResult


@dataclass(frozen=True)
class CommittedPlan:
    """Reference sequence retained when a later search fails."""

    references: ReferenceSequence
    created_control_step: int
    switch_control_steps: int
    ts_star: float

    @property
    def n_steps(self) -> int:
        return int(self.references.position.shape[0])

    def local_index(self, control_step: int) -> int:
        if control_step < self.created_control_step:
            raise ValueError("control_step cannot precede the plan creation step")

        elapsed = control_step - self.created_control_step
        return min(elapsed, self.n_steps - 1)

    def phase_at(self, control_step: int) -> str:
        index = self.local_index(control_step)

        if index < self.switch_control_steps:
            return "nominal"

        return "backup"

    def reference_at(
        self,
        control_step: int,
    ) -> VtolReference:
        index = self.local_index(control_step)

        return VtolReference(
            self.references.position[index],
            self.references.velocity[index],
            self.references.acceleration[index],
            self.references.heading[index],
            self.references.transition[index],
            self.references.bank_limit[index],
        )


@dataclass(frozen=True)
class GatekeeperDecision:
    """Output of one TT-GK switching-time search."""

    reference: VtolReference
    mode: str
    ts_star: float | None
    search_ms: float
    backup_ms: float
    candidates_tested: int
    plans_tested: int
    used_fallback: bool
    validation: ValidationResult | None
    failure_reason: str | None
