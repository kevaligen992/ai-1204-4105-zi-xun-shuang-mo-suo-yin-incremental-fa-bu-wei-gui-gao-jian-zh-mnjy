"""Public facade for dual-index segment compaction rollup and cache invalidation."""

from news_vector_rollup.segment_compactor.contracts import (
    CompactionCacheKey,
    CompactionConfig,
    CompactionOutcome,
    DualIndexSegmentPayload,
)
from news_vector_rollup.segment_compactor.service import SegmentCompactorService

__all__ = [
    "CompactionCacheKey",
    "CompactionConfig",
    "CompactionOutcome",
    "DualIndexSegmentPayload",
    "SegmentCompactorService",
]
