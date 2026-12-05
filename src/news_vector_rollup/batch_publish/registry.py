"""SQLite persistence for publish batches, per-item state, and ownership-safe release.

The registry shares the core ``SegmentStore`` WAL database so batch state, interval
reservations (``article_intervals``), takedown watermarks, segments, and generations
live in one transactional store.  It only creates its own ``publish_*`` tables; all
index/segment/generation writes still go through the existing domain services.
"""

from __future__ import annotations

import json
import time
from typing import Any, Iterable

from news_vector_rollup.batch_publish.contracts import (
    BatchItemRecord,
    BatchRecord,
    BatchStatus,
)
from news_vector_rollup.core.segment_db import SegmentStore


class BatchRegistry:
    """Durable batch intent + per-item adjudication ledger."""

    def __init__(self, store: SegmentStore) -> None:
        self.store = store
        self._init_schema()

    def _init_schema(self) -> None:
        with self.store.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS publish_batches (
                    batch_id TEXT PRIMARY KEY,
                    request_hash TEXT NOT NULL,
                    records_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    outcome TEXT,
                    segment_id TEXT,
                    generation_id INTEGER,
                    receipt_path TEXT,
                    receipt_json TEXT,
                    receipt_digest TEXT,
                    registered_watermark INTEGER NOT NULL DEFAULT 0,
                    fence_watermark INTEGER NOT NULL DEFAULT 0,
                    committed_watermark INTEGER,
                    lock_version INTEGER,
                    attempt_count INTEGER NOT NULL DEFAULT 0,
                    item_count INTEGER NOT NULL DEFAULT 0,
                    published_count INTEGER NOT NULL DEFAULT 0,
                    excluded_count INTEGER NOT NULL DEFAULT 0,
                    rejected_count INTEGER NOT NULL DEFAULT 0,
                    last_error_code TEXT,
                    last_error_message TEXT,
                    failure_stage TEXT,
                    failed_at REAL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS publish_batch_items (
                    batch_id TEXT NOT NULL,
                    item_index INTEGER NOT NULL,
                    article_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    content_hash TEXT NOT NULL,
                    status TEXT NOT NULL,
                    decision TEXT,
                    reason TEXT NOT NULL DEFAULT '',
                    article_json TEXT,
                    interval_reserved INTEGER NOT NULL DEFAULT 0,
                    fence_watermark INTEGER NOT NULL DEFAULT 0,
                    change_watermark INTEGER,
                    change_detail_json TEXT,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (batch_id, item_index)
                );
                CREATE INDEX IF NOT EXISTS idx_publish_items_article
                    ON publish_batch_items (article_id, version);
                CREATE INDEX IF NOT EXISTS idx_publish_batches_status
                    ON publish_batches (status);
                """
            )

    # ------------------------------------------------------------------ batches

    def insert_batch_with_items(
        self,
        batch: BatchRecord,
        items: list[BatchItemRecord],
        interval_windows: Iterable[dict[str, Any]],
    ) -> None:
        """Atomically persist batch intent, item rows, and owned interval reservations."""
        now = time.time()
        with self.store.connect() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                conn.execute(
                    """
                    INSERT INTO publish_batches (
                        batch_id, request_hash, records_json, status, outcome, segment_id,
                        generation_id, receipt_path, receipt_json, receipt_digest,
                        registered_watermark, fence_watermark, committed_watermark,
                        lock_version, attempt_count, item_count, published_count,
                        excluded_count, rejected_count, last_error_code,
                        last_error_message, failure_stage, failed_at, created_at, updated_at
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    (
                        batch.batch_id,
                        batch.request_hash,
                        batch.records_json,
                        batch.status,
                        batch.outcome,
                        batch.segment_id,
                        batch.generation_id,
                        batch.receipt_path,
                        batch.receipt_json,
                        batch.receipt_digest,
                        batch.registered_watermark,
                        batch.fence_watermark,
                        batch.committed_watermark,
                        batch.lock_version,
                        batch.attempt_count,
                        batch.item_count,
                        batch.published_count,
                        batch.excluded_count,
                        batch.rejected_count,
                        batch.last_error_code,
                        batch.last_error_message,
                        batch.failure_stage,
                        batch.failed_at,
                        batch.created_at or now,
                        batch.updated_at or now,
                    ),
                )
                for item in items:
                    conn.execute(
                        """
                        INSERT INTO publish_batch_items (
                            batch_id, item_index, article_id, version, content_hash, status,
                            decision, reason, article_json, interval_reserved,
                            fence_watermark, change_watermark, change_detail_json, updated_at
                        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                        """,
                        (
                            item.batch_id,
                            item.item_index,
                            item.article_id,
                            item.version,
                            item.content_hash,
                            item.status,
                            item.decision,
                            item.reason,
                            item.article_json,
                            1 if item.interval_reserved else 0,
                            item.fence_watermark,
                            item.change_watermark,
                            item.change_detail_json,
                            item.updated_at or now,
                        ),
                    )
                for win in interval_windows:
                    # The evaluation pass already cleared TRAP-25 conflicts; INSERT keeps the
                    # legacy article_intervals registry as the cross-batch version authority.
                    # Batch-owned rows are stamped with the batch creation instant so the
                    # failure-window adjudication (strictly later recorded_at) never mistakes
                    # the batch's own co-registered versions for external changes.
                    conn.execute(
                        """
                        INSERT INTO article_intervals (
                            article_id, version, effective_from, effective_to, content_hash, recorded_at
                        ) VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            win["article_id"],
                            int(win["version"]),
                            float(win["effective_from"]),
                            float(win["effective_to"]),
                            win["content_hash"],
                            float(batch.created_at or now),
                        ),
                    )
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise

    def get_batch(self, batch_id: str) -> BatchRecord | None:
        with self.store.connect() as conn:
            row = conn.execute(
                "SELECT * FROM publish_batches WHERE batch_id = ?", (batch_id,)
            ).fetchone()
        return BatchRecord.from_row(row) if row is not None else None

    def list_batches(self, statuses: Iterable[str] | None = None) -> list[BatchRecord]:
        with self.store.connect() as conn:
            if statuses is None:
                rows = conn.execute(
                    "SELECT * FROM publish_batches ORDER BY created_at ASC, batch_id ASC"
                ).fetchall()
            else:
                values = list(statuses)
                placeholders = ",".join("?" for _ in values)
                rows = conn.execute(
                    f"SELECT * FROM publish_batches WHERE status IN ({placeholders}) "
                    "ORDER BY created_at ASC, batch_id ASC",
                    values,
                ).fetchall()
        return [BatchRecord.from_row(r) for r in rows]

    def update_batch_fields(self, batch_id: str, **fields: Any) -> None:
        if not fields:
            return
        allowed = {
            "status", "outcome", "segment_id", "generation_id", "receipt_path",
            "receipt_json", "receipt_digest", "registered_watermark", "fence_watermark",
            "committed_watermark", "lock_version", "attempt_count", "item_count",
            "published_count", "excluded_count", "rejected_count", "last_error_code",
            "last_error_message", "failure_stage", "failed_at", "updated_at",
        }
        sets: list[str] = []
        params: list[Any] = []
        for key, value in fields.items():
            if key not in allowed:
                raise ValueError(f"Unknown publish_batches field: {key}")
            sets.append(f"{key} = ?")
            params.append(value)
        sets.append("updated_at = ?")
        params.append(time.time())
        params.append(batch_id)
        with self.store.connect() as conn:
            conn.execute(
                f"UPDATE publish_batches SET {', '.join(sets)} WHERE batch_id = ?",
                params,
            )

    def mark_failure(
        self,
        batch_id: str,
        *,
        stage: str,
        error_code: str,
        message: str,
    ) -> None:
        self.update_batch_fields(
            batch_id,
            status=BatchStatus.FAILED,
            failure_stage=stage,
            last_error_code=error_code,
            last_error_message=message[:2000],
            failed_at=time.time(),
        )

    # ------------------------------------------------------------------- items

    def list_items(self, batch_id: str) -> list[BatchItemRecord]:
        with self.store.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM publish_batch_items WHERE batch_id = ? ORDER BY item_index ASC",
                (batch_id,),
            ).fetchall()
        return [BatchItemRecord.from_row(r) for r in rows]

    def update_item_fields(self, batch_id: str, item_index: int, **fields: Any) -> None:
        allowed = {
            "status", "decision", "reason", "article_json", "interval_reserved",
            "fence_watermark", "change_watermark", "change_detail_json", "updated_at",
        }
        sets: list[str] = []
        params: list[Any] = []
        for key, value in fields.items():
            if key not in allowed:
                raise ValueError(f"Unknown publish_batch_items field: {key}")
            sets.append(f"{key} = ?")
            params.append(value)
        sets.append("updated_at = ?")
        params.append(time.time())
        params.extend([batch_id, item_index])
        with self.store.connect() as conn:
            conn.execute(
                f"UPDATE publish_batch_items SET {', '.join(sets)} "
                "WHERE batch_id = ? AND item_index = ?",
                params,
            )

    # ------------------------------------------------------------- compliance

    def list_takedown_events_since(
        self, article_id: str, since_watermark: int
    ) -> list[dict[str, Any]]:
        with self.store.connect() as conn:
            rows = conn.execute(
                """
                SELECT watermark, article_id, reason, operator_id, severity, created_at
                FROM takedown_events
                WHERE article_id = ? AND watermark > ?
                ORDER BY watermark ASC
                """,
                (article_id, int(since_watermark)),
            ).fetchall()
        return [dict(r) for r in rows]

    def list_latest_interval_rows(self, article_id: str) -> list[dict[str, Any]]:
        with self.store.connect() as conn:
            rows = conn.execute(
                """
                SELECT article_id, version, effective_from, effective_to, content_hash, recorded_at
                FROM article_intervals
                WHERE article_id = ?
                ORDER BY version ASC, effective_from ASC
                """,
                (article_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def count_other_item_owners(
        self,
        article_id: str,
        version: int,
        content_hash: str,
        exclude_batch_id: str,
    ) -> int:
        """Count non-released batch items (other batches) referencing this exact reservation."""
        with self.store.connect() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS cnt FROM publish_batch_items
                WHERE article_id = ? AND version = ? AND content_hash = ?
                  AND batch_id != ? AND status != 'released'
                """,
                (article_id, int(version), content_hash, exclude_batch_id),
            ).fetchone()
        return int(row["cnt"])

    def release_interval_reservation(
        self,
        article_id: str,
        version: int,
        content_hash: str,
        batch_id: str,
    ) -> bool:
        """Conditionally delete one batch-owned interval row.

        The DELETE is guarded by the exact ``content_hash`` (so a divergent row can
        never be removed) and by a cross-batch ownership reference count: if another
        batch's item still occupies the same ``(article_id, version, content_hash)``
        interval, the row is retained.  Returns True when the row was deleted.
        """
        with self.store.connect() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                owner = conn.execute(
                    """
                    SELECT COUNT(*) AS cnt FROM publish_batch_items
                    WHERE article_id = ? AND version = ? AND content_hash = ?
                      AND batch_id != ? AND status != 'released'
                    """,
                    (article_id, int(version), content_hash, batch_id),
                ).fetchone()
                if int(owner["cnt"]) > 0:
                    conn.execute("COMMIT;")
                    return False
                cursor = conn.execute(
                    """
                    DELETE FROM article_intervals
                    WHERE article_id = ? AND version = ? AND content_hash = ?
                    """,
                    (article_id, int(version), content_hash),
                )
                deleted = cursor.rowcount > 0
                conn.execute("COMMIT;")
                return deleted
            except Exception:
                conn.execute("ROLLBACK;")
                raise

    def get_segment_row(self, segment_id: str) -> dict[str, Any] | None:
        with self.store.connect() as conn:
            row = conn.execute(
                "SELECT * FROM segments WHERE segment_id = ?", (segment_id,)
            ).fetchone()
        return dict(row) if row is not None else None

    def set_segment_status(self, segment_id: str, status: str) -> None:
        with self.store.connect() as conn:
            conn.execute(
                "UPDATE segments SET status = ? WHERE segment_id = ?",
                (status, segment_id),
            )

    def generation_references_segment(self, segment_id: str) -> bool:
        with self.store.connect() as conn:
            rows = conn.execute("SELECT active_segment_ids_json FROM generations").fetchall()
        needle = json.dumps(segment_id)
        for row in rows:
            if segment_id in json.loads(row["active_segment_ids_json"]):
                return True
        return False
