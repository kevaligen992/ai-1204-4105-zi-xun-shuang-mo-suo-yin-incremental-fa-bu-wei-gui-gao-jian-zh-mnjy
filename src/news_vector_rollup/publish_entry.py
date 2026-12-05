"""发布入口 (breaking-news publish entry) public alias module.

The implementation lives in :mod:`news_vector_rollup.batch_publish`; this module
provides the entry-point-oriented names used by the service contract and tests::

    from news_vector_rollup.publish_entry import PublishEntryService, PublishReceipt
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
)
from news_vector_rollup.batch_publish.service import BatchPublishService

PublishEntryService = BatchPublishService
BatchPublishGateway = BatchPublishService
PublishEntry = BatchPublishService

__all__ = [
    "PublishEntryService",
    "BatchPublishGateway",
    "PublishEntry",
    "BatchPublishService",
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
]
