class SimulatorError(Exception):
    """Base class for all simulator errors."""


class ConfigError(SimulatorError):
    """Error raised when the configuration is invalid."""


class NotInitializedError(SimulatorError):
    """Error raised when a component is not initialized."""
