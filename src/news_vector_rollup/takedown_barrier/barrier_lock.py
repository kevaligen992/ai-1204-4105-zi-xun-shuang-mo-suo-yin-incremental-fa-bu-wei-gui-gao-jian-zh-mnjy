"""SQLite WAL compliance takedown barrier and TRAP-26 optimistic version CAS lock."""

from __future__ import annotations

import sqlite3
import time

from news_vector_rollup.core.segment_db import (
    SegmentStore,
    StaleVersionConflictError,
    ValidationError,
)
from news_vector_rollup.takedown_barrier.contracts import (
    BarrierSnapshot,
    OptimisticLockResult,
    TakedownCommand,
    TakedownRecord,
)

VALID_SEVERITIES = frozenset({"P0", "P1", "P2", "LEGAL"})


def validate_takedown_command(command: TakedownCommand) -> None:
    if not command.article_id:
        raise ValidationError("takedown article_id must be non-empty")
    if not command.reason:
        raise ValidationError("takedown reason must be non-empty")
    if command.severity not in VALID_SEVERITIES:
        raise ValidationError(
            f"Unsupported takedown severity: {command.severity}",
            {"severity": command.severity, "allowed": sorted(VALID_SEVERITIES)},
        )


def append_takedown_transaction(
    conn: sqlite3.Connection,
    commands: list[TakedownCommand],
) -> tuple[list[TakedownRecord], int, int]:
    """Atomically record compliance takedowns and advance takedown_watermark & lock_version."""
    if not commands:
        raise ValidationError("At least one takedown command is required")
    for cmd in commands:
        validate_takedown_command(cmd)

    now = time.time()
    created: list[TakedownRecord] = []
    conn.execute("BEGIN IMMEDIATE;")
    try:
        state_row = conn.execute(
            "SELECT takedown_watermark, lock_version FROM control_state WHERE singleton_id = 1"
        ).fetchone()
        current_lock = int(state_row["lock_version"]) if state_row else 0
        latest_wm = int(state_row["takedown_watermark"]) if state_row else 0

        for cmd in commands:
            cursor = conn.execute(
                """
                INSERT INTO takedown_events (article_id, reason, operator_id, severity, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (cmd.article_id, cmd.reason, cmd.operator_id, cmd.severity, now),
            )
            wm = int(cursor.lastrowid)
            latest_wm = max(latest_wm, wm)
            created.append(
                TakedownRecord(
                    watermark=wm,
                    article_id=cmd.article_id,
                    reason=cmd.reason,
                    operator_id=cmd.operator_id,
                    severity=cmd.severity,
                    created_at=now,
                )
            )

        new_lock = current_lock + 1
        conn.execute(
            """
            UPDATE control_state
            SET takedown_watermark = ?, lock_version = ?, updated_at = ?
            WHERE singleton_id = 1
            """,
            (latest_wm, new_lock, now),
        )
        conn.execute("COMMIT;")
        return created, latest_wm, new_lock
    except Exception:
        conn.execute("ROLLBACK;")
        raise


def compare_and_swap_publish_lock(
    conn: sqlite3.Connection,
    *,
    expected_lock_version: int | None,
    expected_watermark: int | None,
    new_active_generation: int | None = None,
    reason: str = "publish",
) -> OptimisticLockResult:
    """TRAP-26: Optimistic CAS lock rejecting stale publishes or superseded watermarks.

    Verifies expected_lock_version and expected_watermark inside a BEGIN IMMEDIATE SQLite
    transaction before advancing lock_version (and optionally active_generation). Any writer
    carrying an outdated version/watermark receives StaleVersionConflictError (HTTP 409).
    """
    now = time.time()
    conn.execute("BEGIN IMMEDIATE;")
    try:
        row = conn.execute(
            """
            SELECT takedown_watermark, lock_version, active_generation
            FROM control_state
            WHERE singleton_id = 1
            """
        ).fetchone()
        actual_wm = int(row["takedown_watermark"])
        actual_lock = int(row["lock_version"])
        actual_gen = int(row["active_generation"])

        if expected_lock_version is not None and expected_lock_version != actual_lock:
            conn.execute("ROLLBACK;")
            raise StaleVersionConflictError(
                f"Stale lock_version {expected_lock_version}; current lock_version is {actual_lock}",
                {
                    "expected_lock_version": expected_lock_version,
                    "actual_lock_version": actual_lock,
                    "actual_takedown_watermark": actual_wm,
                    "reason": reason,
                },
            )

        if expected_watermark is not None and expected_watermark < actual_wm:
            conn.execute("ROLLBACK;")
            raise StaleVersionConflictError(
                f"Stale takedown_watermark {expected_watermark}; compliance barrier advanced to {actual_wm}",
                {
                    "expected_watermark": expected_watermark,
                    "actual_takedown_watermark": actual_wm,
                    "actual_lock_version": actual_lock,
                    "reason": reason,
                },
            )

        next_lock = actual_lock + 1
        next_gen = actual_gen if new_active_generation is None else int(new_active_generation)
        cursor = conn.execute(
            """
            UPDATE control_state
            SET lock_version = ?, active_generation = ?, updated_at = ?
            WHERE singleton_id = 1 AND lock_version = ?
            """,
            (next_lock, next_gen, now, actual_lock),
        )
        if cursor.rowcount != 1:
            conn.execute("ROLLBACK;")
            raise StaleVersionConflictError(
                "Concurrent state modification detected during CAS commit",
                {"actual_lock_version": actual_lock, "reason": reason},
            )
        conn.execute("COMMIT;")
        return OptimisticLockResult(
            previous_lock_version=actual_lock,
            new_lock_version=next_lock,
            takedown_watermark=actual_wm,
            active_generation=next_gen,
            reason=reason,
        )
    except Exception:
        if conn.in_transaction:
            conn.execute("ROLLBACK;")
        raise


def read_barrier_snapshot(store: SegmentStore, up_to_watermark: int | None = None) -> BarrierSnapshot:
    """Load compliance takedown records and blocked article IDs up to a watermark."""
    with store.connect() as conn:
        state = conn.execute(
            "SELECT takedown_watermark, lock_version, active_generation FROM control_state WHERE singleton_id = 1"
        ).fetchone()
        wm = int(state["takedown_watermark"])
        lock_ver = int(state["lock_version"])
        active_gen = int(state["active_generation"])
        cap = wm if up_to_watermark is None else min(int(up_to_watermark), wm)
        rows = conn.execute(
            """
            SELECT watermark, article_id, reason, operator_id, severity, created_at
            FROM takedown_events
            WHERE watermark <= ?
            ORDER BY watermark ASC
            """,
            (cap,),
        ).fetchall()
    records = [
        TakedownRecord(
            watermark=int(r["watermark"]),
            article_id=str(r["article_id"]),
            reason=str(r["reason"]),
            operator_id=str(r["operator_id"]),
            severity=str(r["severity"]),
            created_at=float(r["created_at"]),
        )
        for r in rows
    ]
    blocked = frozenset(r.article_id for r in records)
    return BarrierSnapshot(
        takedown_watermark=wm,
        lock_version=lock_ver,
        active_generation=active_gen,
        blocked_article_ids=blocked,
        records=records,
    )
