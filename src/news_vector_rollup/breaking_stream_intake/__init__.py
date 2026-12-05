"""Public facade for breaking news stream ingestion and interval deduplication."""

from news_vector_rollup.breaking_stream_intake.contracts import (
    EffectiveWindow,
    IntakeBatchResult,
    IntervalConflictRecord,
    NormalizedArticle,
    PreparationResult,
    PreparedRecord,
    RawNewsEvent,
)
from news_vector_rollup.breaking_stream_intake.service import BreakingStreamIntakeService

__all__ = [
    "BreakingStreamIntakeService",
    "EffectiveWindow",
    "IntakeBatchResult",
    "IntervalConflictRecord",
    "NormalizedArticle",
    "PreparationResult",
    "PreparedRecord",
    "RawNewsEvent",
]
