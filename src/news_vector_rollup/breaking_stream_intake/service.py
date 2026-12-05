"""Service orchestration for breaking news stream ingestion and interval persistence."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from news_vector_rollup.breaking_stream_intake.contracts import (
    EffectiveWindow,
    IntakeBatchResult,
    IntervalConflictRecord,
    NormalizedArticle,
    RawNewsEvent,
)
from news_vector_rollup.breaking_stream_intake.interval_dedup import (
    compute_article_content_hash,
    detect_interval_conflict,
    normalize_article,
    validate_raw_event,
)
from news_vector_rollup.core.segment_db import IntervalConflictError, SegmentStore


class BreakingStreamIntakeService:
    """Ingests breaking news batches with persistent effective-interval conflict guards."""

    def __init__(self, store: SegmentStore, embedding_dim: int = 8) -> None:
        self.store = store
        self.embedding_dim = embedding_dim

    def list_article_windows(self, article_id: str) -> list[EffectiveWindow]:
        with self.store.connect() as conn:
            rows = conn.execute(
                """
                SELECT article_id, version, effective_from, effective_to, content_hash
                FROM article_intervals
                WHERE article_id = ?
                ORDER BY version ASC, effective_from ASC
                """,
                (article_id,),
            ).fetchall()
        return [
            EffectiveWindow(
                article_id=row["article_id"],
                version=int(row["version"]),
                effective_from=float(row["effective_from"]),
                effective_to=float(row["effective_to"]),
                content_hash=row["content_hash"],
            )
            for row in rows
        ]

    def _record_windows(self, windows: list[EffectiveWindow]) -> None:
        if not windows:
            return
        now = time.time()
        with self.store.connect() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                for win in windows:
                    conn.execute(
                        """
                        INSERT INTO article_intervals (
                            article_id, version, effective_from, effective_to, content_hash, recorded_at
                        ) VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            win.article_id,
                            win.version,
                            win.effective_from,
                            win.effective_to,
                            win.content_hash,
                            now,
                        ),
                    )
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise

    def ingest_records(
        self,
        records: list[dict[str, Any]],
        *,
        strict_conflicts: bool = False,
        persist_windows: bool = True,
    ) -> IntakeBatchResult:
        accepted: list[NormalizedArticle] = []
        dedup_skipped: list[str] = []
        conflicts: list[IntervalConflictRecord] = []
        invalid_records: list[dict[str, Any]] = []
        staged_windows: dict[str, list[EffectiveWindow]] = {}
        new_windows: list[EffectiveWindow] = []

        for idx, raw in enumerate(records):
            try:
                event = RawNewsEvent.from_dict(raw)
            except (TypeError, ValueError) as exc:
                invalid_records.append({"index": idx, "errors": [str(exc)]})
                continue

            errors = validate_raw_event(event, self.embedding_dim)
            if errors:
                invalid_records.append(
                    {"index": idx, "article_id": event.article_id, "errors": errors}
                )
                continue

            content_hash = compute_article_content_hash(event)
            candidate = EffectiveWindow(
                article_id=event.article_id,
                version=event.version,
                effective_from=event.effective_from,
                effective_to=event.effective_to,
                content_hash=content_hash,
            )
            if event.article_id not in staged_windows:
                staged_windows[event.article_id] = self.list_article_windows(event.article_id)

            decision, conflict = detect_interval_conflict(candidate, staged_windows[event.article_id])
            if decision == "dedup":
                dedup_skipped.append(f"{event.article_id}@v{event.version}")
                continue
            if decision == "conflict" and conflict is not None:
                conflicts.append(conflict)
                if strict_conflicts:
                    raise IntervalConflictError(
                        f"Effective interval conflict for {event.article_id} v{event.version}: {conflict.reason}",
                        conflict.to_dict(),
                    )
                continue

            staged_windows[event.article_id].append(candidate)
            new_windows.append(candidate)
            accepted.append(normalize_article(event, content_hash))

        if persist_windows and new_windows:
            self._record_windows(new_windows)

        return IntakeBatchResult(
            accepted=accepted,
            dedup_skipped=dedup_skipped,
            conflicts=conflicts,
            invalid_records=invalid_records,
        )

    def load_jsonl_file(self, path: str | Path) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            rows.append(json.loads(stripped))
        return rows
