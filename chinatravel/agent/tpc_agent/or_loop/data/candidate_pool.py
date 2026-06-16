"""CandidatePool helpers for the V2 OR loop."""

from typing import Any, Dict, Mapping

from ..core.ir import CandidatePool


def empty_candidate_pool(**metadata: Any) -> CandidatePool:
    return CandidatePool(metadata=dict(metadata))


def candidate_counts(pool: CandidatePool) -> Dict[str, int]:
    return pool.counts()


def normalize_candidate_pool(value: Any) -> CandidatePool:
    return CandidatePool.from_any(value)


__all__ = ["candidate_counts", "empty_candidate_pool", "normalize_candidate_pool"]
