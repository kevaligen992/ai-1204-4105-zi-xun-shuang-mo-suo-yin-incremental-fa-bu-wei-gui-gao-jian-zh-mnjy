"""Alias module for the M8 batch publish gateway (``batch_publish_gateway``).

Canonical implementation: :mod:`news_vector_rollup.batch_publish`.
"""

from news_vector_rollup.batch_publish import (
    BatchIdConflictError,
    BatchItemReceipt,
    BatchPublishCoordinator,
    BatchPublishFailedError,
    BatchPublishService,
    BatchRecoveryOutcome,
    BatchStateConflictError,
    BatchStatus,
    Decision,
    ItemStatus,
    Outcome,
    PublishGateway,
    PublishReceipt,
    RecoveryReport,
    ReceiptNotFoundError,
    ReceiptStatus,
    batch_segment_id,
    canonical_request_hash,
    safe_identifier,
)

BatchPublishGateway = BatchPublishService

__all__ = [
    "BatchPublishService",
    "BatchPublishCoordinator",
    "BatchPublishGateway",
    "PublishGateway",
    "PublishReceipt",
    "BatchItemReceipt",
    "RecoveryReport",
    "BatchRecoveryOutcome",
    "BatchStatus",
    "ItemStatus",
    "Decision",
    "Outcome",
    "ReceiptStatus",
    "ReceiptNotFoundError",
    "BatchIdConflictError",
    "BatchStateConflictError",
    "BatchPublishFailedError",
    "batch_segment_id",
    "canonical_request_hash",
    "safe_identifier",
]
