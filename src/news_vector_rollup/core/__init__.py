"""Core storage, configuration, and domain error primitives for news_vector_rollup."""

from news_vector_rollup.core.segment_db import (
    IntervalConflictError,
    PolicyConfig,
    RollbackViolationError,
    RollupError,
    SegmentNotFoundError,
    SegmentStore,
    StaleVersionConflictError,
    ValidationError,
    compute_payload_checksum,
    load_policy,
)

__all__ = [
    "IntervalConflictError",
    "PolicyConfig",
    "RollbackViolationError",
    "RollupError",
    "SegmentNotFoundError",
    "SegmentStore",
    "StaleVersionConflictError",
    "ValidationError",
    "compute_payload_checksum",
    "load_policy",
]
