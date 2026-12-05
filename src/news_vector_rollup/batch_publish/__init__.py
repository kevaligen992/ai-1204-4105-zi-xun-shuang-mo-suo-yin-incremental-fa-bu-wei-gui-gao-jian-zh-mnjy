"""M8: resumable breaking-news batch publish gateway with readable receipts.

Public entry points::

    from news_vector_rollup.batch_publish import BatchPublishService, PublishReceipt

The service is assembled on ``RollupRuntime.batch_publish`` (aliases
``batch_publisher`` / ``publish_gateway`` / ``batch_coordinator``) and exposed over
HTTP under ``/api/publish/...`` and the ``publish-batch`` / ``receipt`` /
``recover`` CLI subcommands.
"""

from news_vector_rollup.batch_publish.contracts import (
    BatchIdConflictError,
    BatchItemReceipt,
    BatchPublishFailedError,
    BatchRecoveryOutcome,
    BatchStateConflictError,
    BatchStatus,
    Decision,
    ItemStatus,
    Outcome,
    PublishReceipt,
    RecoveryReport,
    ReceiptNotFoundError,
    ReceiptStatus,
    batch_segment_id,
    canonical_request_hash,
    safe_identifier,
)
from news_vector_rollup.batch_publish.receipt_store import ReceiptStore
from news_vector_rollup.batch_publish.registry import BatchRegistry
from news_vector_rollup.batch_publish.service import BatchPublishService

# Alternative orchestrator name used by entry-point-style callers/tests.
BatchPublishCoordinator = BatchPublishService
PublishGateway = BatchPublishService

__all__ = [
    "BatchPublishService",
    "BatchPublishCoordinator",
    "PublishGateway",
    "BatchRegistry",
    "ReceiptStore",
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
