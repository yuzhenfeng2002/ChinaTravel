"""Exception types for the TPCAgent V2 OR loop."""


class ORLoopError(Exception):
    """Base class for V2 OR loop errors."""


class ImportSafetyError(ORLoopError):
    """Raised when a lightweight import unexpectedly loads a heavy dependency."""


class TimeBudgetExceeded(ORLoopError):
    """Raised by callers that choose to enforce a hard stage budget."""


class ToolExecutionError(ORLoopError):
    """Raised when a tool cannot produce a structured ToolResult."""


__all__ = [
    "ImportSafetyError",
    "ORLoopError",
    "TimeBudgetExceeded",
    "ToolExecutionError",
]
