"""Small stage budget helper for the V2 OR loop."""

import time
from dataclasses import dataclass, field
from typing import Dict, Optional

from . import serialization


DEFAULT_STAGE_FRACTIONS = {
    "parse": 0.10,
    "data": 0.25,
    "initial_plan": 0.40,
    "repair_search": 0.80,
    "final_repair": 1.00,
}


@dataclass
class TimeBudget:
    start_time: float = field(default_factory=time.time)
    total_seconds: float = 300.0
    stage_fractions: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_STAGE_FRACTIONS))

    def deadline(self, stage: Optional[str] = None) -> float:
        if stage is None:
            return self.start_time + max(1.0, float(self.total_seconds or 1.0))
        return self.start_time + max(1.0, float(self.total_seconds or 1.0)) * self.stage_fractions.get(stage, 1.0)

    def time_left(self, stage: Optional[str] = None) -> float:
        return max(0.0, self.deadline(stage) - time.time())

    def expired(self, stage: Optional[str] = None) -> bool:
        return self.time_left(stage) <= 0.0

    def to_dict(self) -> Dict[str, object]:
        return serialization.to_dict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "TimeBudget":
        return serialization.from_dict(cls, data)


__all__ = ["DEFAULT_STAGE_FRACTIONS", "TimeBudget"]
