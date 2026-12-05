"""Contracts for the resumable breaking-news batch publish gateway.

The gateway sits at the "突发新闻发布入口" and orchestrates the existing dual-index
services into one idempotent, recoverable batch publication with a readable receipt.

State machine (``publish_batches.status``)::

    received -> registered -> building -> committing -> published
                                      \\-> failed -> (retry) -> building ...
                                      \\-> aborted (safe conditional rollback)

Every terminal batch carries a :class:`PublishReceipt` (persisted both as a SQLite
row and an atomic JSON file) that can be read back by ``batch_id``.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any

from news_vector_rollup.core.segment_db import RollupError


# ---------------------------------------------------------------------------
# Status vocabularies
# ---------------------------------------------------------------------------


class BatchStatus:
    RECEIVED = "received"
    REGISTERED = "registered"
    BUILDING = "building"
    COMMITTING = "committing"
    RECOVERING = "recovering"
    PUBLISHED = "published"
    FAILED = "failed"
    ABORTED = "aborted"

    NON_TERMINAL = frozenset(
        {RECEIVED, REGISTERED, BUILDING, COMMITTING, RECOVERING, FAILED}
    )
    TERMINAL = frozenset({PUBLISHED, ABORTED})


class ItemStatus:
    REGISTERED = "registered"
    PUBLISHED = "published"
    EXCLUDED_TAKEDOWN = "excluded_takedown"
    WITHDRAWN_TAKEDOWN = "withdrawn_takedown"
    SUPERSEDED = "superseded"
    REJECTED = "rejected"
    FAILED = "failed"
    RELEASED = "released"


class Decision:
    ACCEPT = "accept_publish"
    LATE_TAKEDOWN = "filter_latest_takedown"
    POST_COMMIT_TAKEDOWN = "withdraw_post_commit_masked"
    NEWER_VERSION = "superseded_by_newer_version"
    INTERVAL_CONFLICT = "interval_conflict"
    INVALID = "invalid_record"
    DEDUP_WINDOW = "dedup_existing_window"
    ABORT_RELEASE = "abort_release_reservation"


class ReceiptStatus:
    PUBLISHED = "published"
    NOT_PUBLISHED = "not_published"
    ABORTED = "aborted"


class Outcome:
    COMMITTED = "committed"
    ALL_EXCLUDED = "all_excluded_compliance"
    ALL_REJECTED = "all_rejected"
    ABORTED = "aborted"


# ---------------------------------------------------------------------------
# Domain errors
# ---------------------------------------------------------------------------


class ReceiptNotFoundError(RollupError):
    """No publish receipt exists for the requested batch id."""

    error_code = "RECEIPT_NOT_FOUND"
    http_status = 404


class BatchIdConflictError(RollupError):
    """The same batch_id was reused with a different request payload."""

    error_code = "BATCH_ID_CONFLICT"
    http_status = 409


class BatchStateConflictError(RollupError):
    """The batch is in a state that forbids the requested transition."""

    error_code = "BATCH_STATE_CONFLICT"
    http_status = 409


class BatchPublishFailedError(RollupError):
    """A batch attempt failed after its intent was durably registered; retry/recover."""

    error_code = "BATCH_PUBLISH_FAILED"
    http_status = 500


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def safe_identifier(batch_id: str) -> str:
    """Turn a client batch id into a filesystem-safe segment/receipt token."""
    cleaned = _SAFE_ID_RE.sub("_", str(batch_id).strip())
    cleaned = cleaned.strip("._") or "batch"
    if len(cleaned) > 80:
        digest = hashlib.sha256(str(batch_id).encode("utf-8")).hexdigest()[:12]
        cleaned = f"{cleaned[:64]}_{digest}"
    return cleaned


def batch_segment_id(batch_id: str) -> str:
    """Deterministic dual-index segment id for a batch.

    Retries always address the same segment row/snapshot, so a retry can never
    grow an extra segment for the same batch.
    """
    return f"seg_batch_{safe_identifier(batch_id)}"


def canonical_request_hash(records: list[dict[str, Any]]) -> str:
    """Stable SHA-256 fingerprint of the submitted record list."""
    canonical = json.dumps(
        records,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def receipt_digest_of(body: dict[str, Any]) -> str:
    canonical = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


# ---------------------------------------------------------------------------
# Persistence rows
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BatchRecord:
    batch_id: str
    request_hash: str
    records_json: str
    status: str
    outcome: str | None = None
    segment_id: str | None = None
    generation_id: int | None = None
    receipt_path: str | None = None
    receipt_json: str | None = None
    receipt_digest: str | None = None
    registered_watermark: int = 0
    fence_watermark: int = 0
    committed_watermark: int | None = None
    lock_version: int | None = None
    attempt_count: int = 0
    item_count: int = 0
    published_count: int = 0
    excluded_count: int = 0
    rejected_count: int = 0
    last_error_code: str | None = None
    last_error_message: str | None = None
    failure_stage: str | None = None
    failed_at: float | None = None
    created_at: float = 0.0
    updated_at: float = 0.0

    @classmethod
    def from_row(cls, row: Any) -> "BatchRecord":
        return cls(
            batch_id=str(row["batch_id"]),
            request_hash=str(row["request_hash"]),
            records_json=str(row["records_json"]),
            status=str(row["status"]),
            outcome=row["outcome"],
            segment_id=row["segment_id"],
            generation_id=int(row["generation_id"]) if row["generation_id"] is not None else None,
            receipt_path=row["receipt_path"],
            receipt_json=row["receipt_json"],
            receipt_digest=row["receipt_digest"],
            registered_watermark=int(row["registered_watermark"]),
            fence_watermark=int(row["fence_watermark"]),
            committed_watermark=int(row["committed_watermark"])
            if row["committed_watermark"] is not None
            else None,
            lock_version=int(row["lock_version"]) if row["lock_version"] is not None else None,
            attempt_count=int(row["attempt_count"]),
            item_count=int(row["item_count"]),
            published_count=int(row["published_count"]),
            excluded_count=int(row["excluded_count"]),
            rejected_count=int(row["rejected_count"]),
            last_error_code=row["last_error_code"],
            last_error_message=row["last_error_message"],
            failure_stage=row["failure_stage"],
            failed_at=float(row["failed_at"]) if row["failed_at"] is not None else None,
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "request_hash": self.request_hash,
            "status": self.status,
            "outcome": self.outcome,
            "segment_id": self.segment_id,
            "generation_id": self.generation_id,
            "receipt_path": self.receipt_path,
            "receipt_digest": self.receipt_digest,
            "registered_watermark": self.registered_watermark,
            "fence_watermark": self.fence_watermark,
            "committed_watermark": self.committed_watermark,
            "lock_version": self.lock_version,
            "attempt_count": self.attempt_count,
            "item_count": self.item_count,
            "published_count": self.published_count,
            "excluded_count": self.excluded_count,
            "rejected_count": self.rejected_count,
            "last_error_code": self.last_error_code,
            "last_error_message": self.last_error_message,
            "failure_stage": self.failure_stage,
            "failed_at": self.failed_at,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True)
class BatchItemRecord:
    batch_id: str
    item_index: int
    article_id: str
    version: int
    content_hash: str
    status: str = ItemStatus.REGISTERED
    decision: str | None = None
    reason: str = ""
    article_json: str | None = None
    interval_reserved: bool = False
    fence_watermark: int = 0
    change_watermark: int | None = None
    change_detail_json: str | None = None
    updated_at: float = 0.0

    @classmethod
    def from_row(cls, row: Any) -> "BatchItemRecord":
        return cls(
            batch_id=str(row["batch_id"]),
            item_index=int(row["item_index"]),
            article_id=str(row["article_id"]),
            version=int(row["version"]),
            content_hash=str(row["content_hash"]),
            status=str(row["status"]),
            decision=row["decision"],
            reason=str(row["reason"] or ""),
            article_json=row["article_json"],
            interval_reserved=bool(row["interval_reserved"]),
            fence_watermark=int(row["fence_watermark"]),
            change_watermark=int(row["change_watermark"])
            if row["change_watermark"] is not None
            else None,
            change_detail_json=row["change_detail_json"],
            updated_at=float(row["updated_at"]),
        )

    def change_detail(self) -> dict[str, Any]:
        if not self.change_detail_json:
            return {}
        return json.loads(self.change_detail_json)

    def normalized_article(self) -> Any:
        from news_vector_rollup.breaking_stream_intake.contracts import NormalizedArticle

        if not self.article_json:
            return None
        return NormalizedArticle.from_dict(json.loads(self.article_json))


# ---------------------------------------------------------------------------
# Receipts and recovery reports
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BatchItemReceipt:
    index: int
    article_id: str
    version: int
    content_hash: str
    status: str
    decision: str
    reason: str = ""
    change_watermark: int | None = None
    change_detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "article_id": self.article_id,
            "version": self.version,
            "content_hash": self.content_hash,
            "status": self.status,
            "decision": self.decision,
            "reason": self.reason,
            "change_watermark": self.change_watermark,
            "change_detail": dict(self.change_detail),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BatchItemReceipt":
        return cls(
            index=int(data["index"]),
            article_id=str(data["article_id"]),
            version=int(data["version"]),
            content_hash=str(data.get("content_hash", "")),
            status=str(data["status"]),
            decision=str(data.get("decision", "")),
            reason=str(data.get("reason", "")),
            change_watermark=data.get("change_watermark"),
            change_detail=dict(data.get("change_detail") or {}),
        )


@dataclass(frozen=True)
class PublishReceipt:
    """Read-backable, digest-signed delivery receipt for one batch publication."""

    receipt_id: str
    batch_id: str
    status: str
    outcome: str
    published: bool
    request_hash: str
    segment_id: str | None
    generation_id: int | None
    parent_generation_id: int | None
    committed_watermark: int | None
    lock_version: int | None
    created_at: float
    completed_at: float
    attempt_count: int
    submitted_count: int
    published_count: int
    excluded_count: int
    rejected_count: int
    items: list[BatchItemReceipt]
    published_article_ids: list[str]
    excluded_articles: list[dict[str, Any]]
    segment_checksums: dict[str, str]
    readback: dict[str, Any]
    adjudication: dict[str, Any]
    notes: list[str]
    receipt_path: str | None = None
    receipt_digest: str = ""

    def digest_body(self) -> dict[str, Any]:
        data = self.to_dict()
        data.pop("receipt_digest", None)
        return data

    def compute_digest(self) -> str:
        return receipt_digest_of(self.digest_body())

    def verify_digest(self) -> bool:
        return bool(self.receipt_digest) and self.compute_digest() == self.receipt_digest

    def to_dict(self) -> dict[str, Any]:
        return {
            "receipt_id": self.receipt_id,
            "batch_id": self.batch_id,
            "status": self.status,
            "outcome": self.outcome,
            "published": self.published,
            "request_hash": self.request_hash,
            "segment_id": self.segment_id,
            "generation_id": self.generation_id,
            "parent_generation_id": self.parent_generation_id,
            "committed_watermark": self.committed_watermark,
            "lock_version": self.lock_version,
            "created_at": self.created_at,
            "completed_at": self.completed_at,
            "attempt_count": self.attempt_count,
            "submitted_count": self.submitted_count,
            "published_count": self.published_count,
            "excluded_count": self.excluded_count,
            "rejected_count": self.rejected_count,
            "items": [item.to_dict() for item in self.items],
            "published_article_ids": list(self.published_article_ids),
            "excluded_articles": [dict(x) for x in self.excluded_articles],
            "segment_checksums": dict(self.segment_checksums),
            "readback": dict(self.readback),
            "adjudication": dict(self.adjudication),
            "notes": list(self.notes),
            "receipt_path": self.receipt_path,
            "receipt_digest": self.receipt_digest,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PublishReceipt":
        return cls(
            receipt_id=str(data["receipt_id"]),
            batch_id=str(data["batch_id"]),
            status=str(data["status"]),
            outcome=str(data.get("outcome", "")),
            published=bool(data.get("published", False)),
            request_hash=str(data.get("request_hash", "")),
            segment_id=data.get("segment_id"),
            generation_id=int(data["generation_id"]) if data.get("generation_id") is not None else None,
            parent_generation_id=int(data["parent_generation_id"])
            if data.get("parent_generation_id") is not None
            else None,
            committed_watermark=int(data["committed_watermark"])
            if data.get("committed_watermark") is not None
            else None,
            lock_version=int(data["lock_version"]) if data.get("lock_version") is not None else None,
            created_at=float(data.get("created_at", 0.0)),
            completed_at=float(data.get("completed_at", 0.0)),
            attempt_count=int(data.get("attempt_count", 1)),
            submitted_count=int(data.get("submitted_count", 0)),
            published_count=int(data.get("published_count", 0)),
            excluded_count=int(data.get("excluded_count", 0)),
            rejected_count=int(data.get("rejected_count", 0)),
            items=[BatchItemReceipt.from_dict(x) for x in data.get("items", [])],
            published_article_ids=[str(x) for x in data.get("published_article_ids", [])],
            excluded_articles=[dict(x) for x in data.get("excluded_articles", [])],
            segment_checksums={str(k): str(v) for k, v in (data.get("segment_checksums") or {}).items()},
            readback=dict(data.get("readback") or {}),
            adjudication=dict(data.get("adjudication") or {}),
            notes=[str(x) for x in data.get("notes", [])],
            receipt_path=data.get("receipt_path"),
            receipt_digest=str(data.get("receipt_digest", "")),
        )


@dataclass(frozen=True)
class BatchRecoveryOutcome:
    batch_id: str
    result: str  # published | failed | aborted | already_published
    generation_id: int | None = None
    segment_id: str | None = None
    receipt_digest: str | None = None
    error_code: str | None = None
    error_message: str | None = None
    adjudication: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "result": self.result,
            "generation_id": self.generation_id,
            "segment_id": self.segment_id,
            "receipt_digest": self.receipt_digest,
            "error_code": self.error_code,
            "error_message": self.error_message,
            "adjudication": dict(self.adjudication),
        }


@dataclass(frozen=True)
class RecoveryReport:
    status: str
    scanned_count: int
    recovered_count: int
    failed_count: int
    outcomes: list[BatchRecoveryOutcome]

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "scanned_count": self.scanned_count,
            "recovered_count": self.recovered_count,
            "failed_count": self.failed_count,
            "outcomes": [o.to_dict() for o in self.outcomes],
        }
