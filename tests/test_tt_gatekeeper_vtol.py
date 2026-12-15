"""Full-state TT-GK behavior tests."""

import jax.numpy as jnp
import numpy as np

from crazyflow.dynamics.vtol import (
    initial_state,
    make_model,
)
from gatekeeper.environment import (
    SphereObstacleField3D,
)
from gatekeeper.models.vtol_closed_loop import (
    point_reference_sequence,
    rollout_reference_sequence,
)
from gatekeeper.terminal_set import HoverTerminalSet
from gatekeeper.tt_gatekeeper import (
    TTGatekeeper,
    TTGatekeeperConfig,
)
from gatekeeper.types import BackupPlan


def _far_environment() -> SphereObstacleField3D:
    return SphereObstacleField3D.from_dicts(
        [
            {
                "cx": 100.0,
                "cy": 0.0,
                "cz": 10.0,
                "r": 1.0,
            }
        ]
    )


class HoldBackup:
    """Cheap backup used to test TT-GK behavior."""

    def __init__(self, model):
        self.model = model

    def warm_up(self, state, goal) -> float:
        del state, goal
        return 0.0

    def solve(
        self,
        initial_state,
        goal,
    ):
        del goal

        references = point_reference_sequence(
            initial_state[:3],
            n_steps=20,
        )
        rollout = rollout_reference_sequence(
            initial_state,
            self.model,
            references,
        )

        return BackupPlan(
            acceleration_knots=np.zeros(
                (1, 3),
                dtype=np.float32,
            ),
            references=references,
            rollout=rollout,
            objective=0.0,
            solve_ms=0.0,
            solver_success=True,
            solver_message="test backup",
        )


class NoPlanBackup(HoldBackup):
    def solve(
        self,
        initial_state,
        goal,
    ):
        del initial_state, goal
        return None


def test_initialization_commits_hover_fallback():
    model = make_model()
    environment = _far_environment()
    terminal_set = HoverTerminalSet.create(model)
    state = initial_state(
        (0.0, 0.0, 10.0),
        model,
    )

    gatekeeper = TTGatekeeper(
        model,
        HoldBackup(model),
        environment,
        terminal_set,
        TTGatekeeperConfig(
            nominal_horizon=0.1,
            search_step=0.1,
        ),
    )
    gatekeeper.initialize(
        state,
        control_step=0,
    )

    reference = gatekeeper.reference_at(0)

    np.testing.assert_allclose(
        reference.position,
        state[:3],
    )
    np.testing.assert_allclose(
        reference.velocity,
        0.0,
    )
    assert gatekeeper.mode_at(0) == "backup"


def test_search_commits_maximum_switching_time():
    model = make_model()
    environment = _far_environment()
    terminal_set = HoverTerminalSet.create(model)
    state = initial_state(
        (0.0, 0.0, 10.0),
        model,
    )
    goal = jnp.array([0.0, 0.0, 10.0])

    gatekeeper = TTGatekeeper(
        model,
        HoldBackup(model),
        environment,
        terminal_set,
        TTGatekeeperConfig(
            nominal_horizon=0.1,
            search_step=0.1,
        ),
    )
    gatekeeper.initialize(
        state,
        control_step=0,
    )

    decision = gatekeeper.search_and_commit(
        state,
        goal,
        control_step=0,
    )

    assert not decision.used_fallback
    assert decision.ts_star == 0.1
    assert decision.mode == "nominal"
    assert decision.candidates_tested == 1
    assert decision.plans_tested == 1
    assert decision.validation is not None
    assert decision.validation.valid

    assert gatekeeper.committed_plan.switch_control_steps == 10
    assert gatekeeper.mode_at(0) == "nominal"
    assert gatekeeper.mode_at(10) == "backup"


def test_failed_search_keeps_committed_plan():
    model = make_model()
    environment = _far_environment()
    terminal_set = HoverTerminalSet.create(model)
    state = initial_state(
        (0.0, 0.0, 10.0),
        model,
    )
    goal = jnp.array([0.0, 0.0, 10.0])

    gatekeeper = TTGatekeeper(
        model,
        NoPlanBackup(model),
        environment,
        terminal_set,
        TTGatekeeperConfig(
            nominal_horizon=0.1,
            search_step=0.1,
        ),
    )
    gatekeeper.initialize(
        state,
        control_step=0,
    )

    decision = gatekeeper.search_and_commit(
        state,
        goal,
        control_step=0,
    )

    assert decision.used_fallback
    assert decision.ts_star is None
    assert decision.failure_reason == ("no_valid_candidate")
    assert decision.mode == "committed_backup"
    assert decision.candidates_tested == 2
    assert decision.plans_tested == 0

    np.testing.assert_allclose(
        decision.reference.position,
        state[:3],
    )
