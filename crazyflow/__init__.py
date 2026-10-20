"""Batched differentiable quadrotor and VTOL simulation."""

import os
import sys

# SciPy chooses its array backend on its first import.
if "scipy" in sys.modules and os.environ.get("SCIPY_ARRAY_API") != "1":
    raise RuntimeError("Set SCIPY_ARRAY_API=1 before importing SciPy, or import crazyflow first.")
os.environ["SCIPY_ARRAY_API"] = "1"

__version__ = "0.1.0"

import crazyflow.envs  # noqa: E402, F401
from crazyflow.control import Control  # noqa: E402
from crazyflow.drones import available_drones, available_quadrotors  # noqa: E402
from crazyflow.dynamics import Dynamics  # noqa: E402
from crazyflow.sim import Sim  # noqa: E402

__all__ = ["Sim", "Dynamics", "Control", "available_drones", "available_quadrotors", "__version__"]
