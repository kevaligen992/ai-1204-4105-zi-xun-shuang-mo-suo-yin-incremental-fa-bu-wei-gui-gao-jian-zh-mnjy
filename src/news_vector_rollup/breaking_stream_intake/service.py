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
    PreparationResult,
    PreparedRecord,
    RawNewsEvent,
    PREPARE_ACCEPTED,
    PREPARE_CONFLICT,
    PREPARE_DEDUP,
    PREPARE_INVALID,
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

    def evaluate_records(
        self,
        records: list[dict[str, Any]],
        *,
        strict_conflicts: bool = False,
    ) -> PreparationResult:
        """Evaluate a raw batch (validation + TRAP-25 interval checks) without persisting windows.

        The batch publish gateway uses this read-only pass so that its own registry can
        own the atomic registration transaction and so retries can reuse the normalized
        articles stored on batch items instead of being silently treated as window dedups.
        """
        prepared: list[PreparedRecord] = []
        new_windows: list[EffectiveWindow] = []
        staged_windows: dict[str, list[EffectiveWindow]] = {}

        for idx, raw in enumerate(records):
            try:
                event = RawNewsEvent.from_dict(raw)
            except (TypeError, ValueError) as exc:
                prepared.append(
                    PreparedRecord(
                        index=idx,
                        status=PREPARE_INVALID,
                        errors=[str(exc)],
                    )
                )
                continue

            errors = validate_raw_event(event, self.embedding_dim)
            if errors:
                prepared.append(
                    PreparedRecord(
                        index=idx,
                        status=PREPARE_INVALID,
                        article_id=event.article_id,
                        version=event.version,
                        errors=errors,
                    )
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
            normalized = normalize_article(event, content_hash)
            if decision == PREPARE_DEDUP:
                # Same version + identical window/content already registered: the article is
                # still buildable for this batch's own segment; no new interval row is owned.
                prepared.append(
                    PreparedRecord(
                        index=idx,
                        status=PREPARE_DEDUP,
                        article_id=event.article_id,
                        version=event.version,
                        content_hash=content_hash,
                        article=normalized,
                        window=candidate,
                    )
                )
                continue
            if decision == "conflict" and conflict is not None:
                if strict_conflicts:
                    raise IntervalConflictError(
                        f"Effective interval conflict for {event.article_id} v{event.version}: {conflict.reason}",
                        conflict.to_dict(),
                    )
                prepared.append(
                    PreparedRecord(
                        index=idx,
                        status=PREPARE_CONFLICT,
                        article_id=event.article_id,
                        version=event.version,
                        content_hash=content_hash,
                        window=candidate,
                        conflict=conflict,
                    )
                )
                continue

            staged_windows[event.article_id].append(candidate)
            new_windows.append(candidate)
            prepared.append(
                PreparedRecord(
                    index=idx,
                    status=PREPARE_ACCEPTED,
                    article_id=event.article_id,
                    version=event.version,
                    content_hash=content_hash,
                    article=normalized,
                    window=candidate,
                )
            )

        return PreparationResult(records=prepared, new_windows=new_windows)

    def prepare_records(
        self,
        records: list[dict[str, Any]],
        *,
        strict_conflicts: bool = False,
    ) -> PreparationResult:
        """Public read-only alias of :meth:`evaluate_records` for orchestration layers."""
        return self.evaluate_records(records, strict_conflicts=strict_conflicts)

    def ingest_records(
        self,
        records: list[dict[str, Any]],
        *,
        strict_conflicts: bool = False,
        persist_windows: bool = True,
    ) -> IntakeBatchResult:
        evaluated = self.evaluate_records(records, strict_conflicts=strict_conflicts)

        accepted: list[NormalizedArticle] = []
        dedup_skipped: list[str] = []
        conflicts: list[IntervalConflictRecord] = []
        invalid_records: list[dict[str, Any]] = []

        for prep in evaluated.records:
            if prep.status == PREPARE_ACCEPTED and prep.article is not None:
                accepted.append(prep.article)
            elif prep.status == PREPARE_DEDUP and prep.window is not None:
                dedup_skipped.append(f"{prep.article_id}@v{prep.window.version}")
            elif prep.status == PREPARE_CONFLICT and prep.conflict is not None:
                conflicts.append(prep.conflict)
            elif prep.status == PREPARE_INVALID:
                entry: dict[str, Any] = {"index": prep.index, "errors": list(prep.errors)}
                if prep.article_id:
                    entry["article_id"] = prep.article_id
                invalid_records.append(entry)

        if persist_windows and evaluated.new_windows:
            self._record_windows(evaluated.new_windows)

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
