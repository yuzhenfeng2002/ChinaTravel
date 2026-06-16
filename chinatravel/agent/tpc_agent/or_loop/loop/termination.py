"""Loop termination helpers."""

import time
from typing import Optional

from ..core.ir import LoopState


def should_terminate(
    state: LoopState,
    max_rounds: int = 2,
    patience: int = 1,
    deadline: Optional[float] = None,
    min_time_left: float = 2.0,
) -> bool:
    if state.round_index >= max(0, int(max_rounds)):
        state.metadata["termination_reason"] = "max_rounds"
        return True
    effective_deadline = deadline if deadline is not None else state.deadline
    if effective_deadline is not None and time.time() >= effective_deadline:
        state.metadata["termination_reason"] = "timeout"
        return True
    if effective_deadline is not None and effective_deadline - time.time() < min_time_left:
        state.metadata["termination_reason"] = "too_little_time"
        return True
    if state.no_improvement_rounds >= max(0, int(patience)):
        state.metadata["termination_reason"] = "patience"
        return True
    if state.best_score and state.best_score.failure_vector:
        vector = state.best_score.failure_vector
        blocking_issues = [issue for issue in state.best_score.issues if int(issue.severity or 3) <= 2]
        if (
            vector.total_failures() == 0
            and vector.solver_failures == 0
            and vector.llm_failures == 0
            and not blocking_issues
        ):
            state.metadata["termination_reason"] = "hard_pass"
            return True
    return False


__all__ = ["should_terminate"]
