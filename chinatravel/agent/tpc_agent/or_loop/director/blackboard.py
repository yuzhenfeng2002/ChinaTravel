"""Blackboard wrapper around LoopState."""

from typing import Iterable, List, Optional

from ..core.ir import CandidatePlan, CandidatePool, Issue, LoopState, RepairIntent, ToolResult
from ..scoring.score_tuple import as_tuple


class Blackboard:
    def __init__(self, state: Optional[LoopState] = None):
        self.state = state or LoopState()

    def add_candidate(self, candidate: CandidatePlan, accepted: bool = False) -> None:
        self.state.candidate_plans.append(candidate)
        if self.state.best_plan is None:
            self.state.best_plan = candidate
            self.state.best_score = candidate.score
            return
        if candidate.score and self.state.best_score and as_tuple(candidate.score) > as_tuple(self.state.best_score):
            self.state.best_plan = candidate
            self.state.best_score = candidate.score
            self.state.no_improvement_rounds = 0
            accepted = True
        elif accepted:
            self.state.best_plan = candidate
            self.state.best_score = candidate.score
        else:
            self.state.rejected_candidates.append(candidate)

    def add_pool(self, pool: CandidatePool) -> None:
        self.state.candidate_pool = self.state.candidate_pool.merge(pool)

    def add_intents(self, intents: Iterable[RepairIntent]) -> None:
        self.state.intents.extend(list(intents))

    def add_issue(self, issue: Issue) -> None:
        self.state.issues.append(issue)

    def add_tool_result(self, result: ToolResult) -> None:
        self.state.tool_results.append(result)
        if result.updated_pool is not None:
            self.add_pool(result.updated_pool)
        if result.error:
            self.state.tool_failures.append({"tool": result.tool_name, "error": result.error})

    def best(self) -> Optional[CandidatePlan]:
        return self.state.best_plan

    def top_k(self, k: int = 4) -> List[CandidatePlan]:
        return sorted(
            self.state.candidate_plans,
            key=lambda candidate: as_tuple(candidate.score) if candidate.score else tuple(),
            reverse=True,
        )[: max(1, int(k))]

    def to_dict(self):
        return self.state.to_dict()


__all__ = ["Blackboard"]
