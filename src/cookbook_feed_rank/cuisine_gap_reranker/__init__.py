"""M4: Multi-channel calibrated score fusion and sliding-window cuisine gap reranker."""

from .contracts import (
    ChannelCalibrationStats,
    GapRelaxationEvent,
    RankedMenuItem,
    RankedMenuResult,
)
from .gap_scheduler import cuisine_slot_cap, zero_violation_completion_feasible
from .service import CuisineGapRerankerService

__all__ = [
    "ChannelCalibrationStats",
    "CuisineGapRerankerService",
    "GapRelaxationEvent",
    "RankedMenuItem",
    "RankedMenuResult",
    "cuisine_slot_cap",
    "zero_violation_completion_feasible",
]
