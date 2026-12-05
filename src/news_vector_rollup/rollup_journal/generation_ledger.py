"""SQLite WAL generation ledger operations, pointer switching, and rollback verification."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from typing import Any

from news_vector_rollup.core.segment_db import (
    RollbackViolationError,
    SegmentNotFoundError,
    SegmentStore,
    compute_payload_checksum,
)
from news_vector_rollup.rollup_journal.contracts import (
    ComplianceRollbackReceipt,
    GenerationEntry,
)


def _row_to_generation(row: sqlite3.Row) -> GenerationEntry:
    return GenerationEntry(
        generation_id=int(row["generation_id"]),
        parent_generation_id=int(row["parent_generation_id"]),
        action=str(row["action"]),
        active_segment_ids=[str(s) for s in json.loads(row["active_segment_ids_json"])],
        takedown_watermark=int(row["takedown_watermark"]),
        lock_version=int(row["lock_version"]),
        config_hash=str(row["config_hash"]),
        summary=json.loads(row["summary_json"]),
        created_at=float(row["created_at"]),
    )


def insert_generation_record(
    store: SegmentStore,
    *,
    parent_generation_id: int,
    action: str,
    active_segment_ids: list[str],
    takedown_watermark: int,
    lock_version: int,
    config_hash: str,
    summary: dict[str, Any],
) -> GenerationEntry:
    """Append a new generation pointer record into SQLite WAL."""
    now = time.time()
    seg_json = json.dumps(list(active_segment_ids), ensure_ascii=False)
    sum_json = json.dumps(summary, ensure_ascii=False, sort_keys=True)
    with store.connect() as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            cur = conn.execute(
                """
                INSERT INTO generations (
                    parent_generation_id, action, active_segment_ids_json,
                    takedown_watermark, lock_version, config_hash, summary_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    parent_generation_id,
                    action,
                    seg_json,
                    takedown_watermark,
                    lock_version,
                    config_hash,
                    sum_json,
                    now,
                ),
            )
            gen_id = int(cur.lastrowid)
            conn.execute(
                "UPDATE control_state SET active_generation = ?, updated_at = ? WHERE singleton_id = 1",
                (gen_id, now),
            )
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise
    store.update_segment_statuses(active_segment_ids)
    return GenerationEntry(
        generation_id=gen_id,
        parent_generation_id=parent_generation_id,
        action=action,
        active_segment_ids=list(active_segment_ids),
        takedown_watermark=takedown_watermark,
        lock_version=lock_version,
        config_hash=config_hash,
        summary=summary,
        created_at=now,
    )


def fetch_generation(store: SegmentStore, generation_id: int) -> GenerationEntry:
    with store.connect() as conn:
        row = conn.execute(
            "SELECT * FROM generations WHERE generation_id = ?",
            (generation_id,),
        ).fetchone()
    if row is None:
        raise SegmentNotFoundError(
            f"Generation {generation_id} does not exist",
            {"generation_id": generation_id},
        )
    return _row_to_generation(row)


def list_all_generations(store: SegmentStore) -> list[GenerationEntry]:
    with store.connect() as conn:
        rows = conn.execute(
            "SELECT * FROM generations ORDER BY generation_id ASC"
        ).fetchall()
    return [_row_to_generation(r) for r in rows]


def verify_segments_for_rollback(
    store: SegmentStore,
    segment_ids: list[str],
    blocked_article_ids: set[str],
) -> tuple[dict[str, str], list[str]]:
    """Verify snapshot integrity of every segment to restore and identify taken-down docs."""
    if not segment_ids:
        raise RollbackViolationError("Cannot rollback to a generation with zero active segments")
    verified_checksums: dict[str, str] = {}
    masked_taken_down: set[str] = set()

    for sid in segment_ids:
        payload = store.read_snapshot(sid)
        verified_checksums[sid] = compute_payload_checksum(payload)
        inv = payload.get("inverted") or {}
        doc_versions = inv.get("doc_versions") or {}
        for aid in doc_versions:
            if aid in blocked_article_ids:
                masked_taken_down.add(str(aid))

    return verified_checksums, sorted(masked_taken_down)


def compute_rollback_receipt_digest(
    *,
    rollback_generation_id: int,
    from_generation_id: int,
    restored_from_generation_id: int,
    active_segment_ids: list[str],
    current_takedown_watermark: int,
    masked_taken_down_articles: list[str],
    verified_segment_checksums: dict[str, str],
) -> str:
    body = json.dumps(
        {
            "rollback_generation_id": rollback_generation_id,
            "from_generation_id": from_generation_id,
            "restored_from_generation_id": restored_from_generation_id,
            "active_segment_ids": active_segment_ids,
            "current_takedown_watermark": current_takedown_watermark,
            "masked_taken_down_articles": masked_taken_down_articles,
            "verified_segment_checksums": verified_segment_checksums,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(body.encode("utf-8")).hexdigest()[:24]


def build_rollback_receipt(
    *,
    rollback_generation_id: int,
    from_generation_id: int,
    target_entry: GenerationEntry,
    active_segment_ids: list[str],
    current_takedown_watermark: int,
    masked_taken_down_articles: list[str],
    verified_segment_checksums: dict[str, str],
    notes: list[str],
) -> ComplianceRollbackReceipt:
    digest = compute_rollback_receipt_digest(
        rollback_generation_id=rollback_generation_id,
        from_generation_id=from_generation_id,
        restored_from_generation_id=target_entry.generation_id,
        active_segment_ids=active_segment_ids,
        current_takedown_watermark=current_takedown_watermark,
        masked_taken_down_articles=masked_taken_down_articles,
        verified_segment_checksums=verified_segment_checksums,
    )
    return ComplianceRollbackReceipt(
        rollback_generation_id=rollback_generation_id,
        from_generation_id=from_generation_id,
        restored_from_generation_id=target_entry.generation_id,
        active_segment_ids=list(active_segment_ids),
        current_takedown_watermark=current_takedown_watermark,
        target_original_watermark=target_entry.takedown_watermark,
        masked_taken_down_articles=list(masked_taken_down_articles),
        verified_segment_checksums=dict(verified_segment_checksums),
        compliance_passed=True,
        receipt_digest=digest,
        notes=list(notes),
    )
