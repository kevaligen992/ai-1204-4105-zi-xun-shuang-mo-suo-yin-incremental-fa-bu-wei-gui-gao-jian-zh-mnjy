"""Service facade for compliance takedowns, watermark queries, and optimistic locks."""

from __future__ import annotations

from typing import Any

from news_vector_rollup.core.segment_db import SegmentStore
from news_vector_rollup.takedown_barrier.barrier_lock import (
    append_takedown_transaction,
    compare_and_swap_publish_lock,
    read_barrier_snapshot,
)
from news_vector_rollup.takedown_barrier.contracts import (
    BarrierSnapshot,
    OptimisticLockResult,
    TakedownCommand,
    TakedownRecord,
)


class TakedownBarrierService:
    """Coordinates instant compliance takedowns and optimistic version locks over SQLite WAL."""

    def __init__(self, store: SegmentStore) -> None:
        self.store = store

    def record_takedown(
        self,
        article_id: str,
        reason: str = "policy_violation",
        *,
        operator_id: str = "compliance-bot",
        severity: str = "P0",
    ) -> tuple[TakedownRecord, BarrierSnapshot]:
        cmd = TakedownCommand(
            article_id=article_id.strip(),
            reason=reason.strip(),
            operator_id=operator_id.strip(),
            severity=severity.strip(),
        )
        records, snapshot = self.record_takedown_batch([cmd])
        return records[0], snapshot

    def record_takedown_batch(
        self,
        commands: list[TakedownCommand] | list[dict[str, Any]],
    ) -> tuple[list[TakedownRecord], BarrierSnapshot]:
        normalized = [
            cmd if isinstance(cmd, TakedownCommand) else TakedownCommand.from_dict(cmd)
            for cmd in commands
        ]
        with self.store.connect() as conn:
            created, _, _ = append_takedown_transaction(conn, normalized)
        return created, self.get_snapshot()

    def get_snapshot(self, up_to_watermark: int | None = None) -> BarrierSnapshot:
        return read_barrier_snapshot(self.store, up_to_watermark=up_to_watermark)

    def get_blocked_ids(self, up_to_watermark: int | None = None) -> set[str]:
        return set(self.get_snapshot(up_to_watermark=up_to_watermark).blocked_article_ids)

    def is_blocked(self, article_id: str) -> bool:
        return article_id in self.get_snapshot().blocked_article_ids

    def filter_visible_ids(self, article_ids: list[str]) -> tuple[list[str], list[str]]:
        blocked = self.get_snapshot().blocked_article_ids
        visible: list[str] = []
        suppressed: list[str] = []
        for aid in article_ids:
            if aid in blocked:
                suppressed.append(aid)
            else:
                visible.append(aid)
        return visible, suppressed

    def verify_and_advance_lock(
        self,
        *,
        expected_lock_version: int | None = None,
        expected_watermark: int | None = None,
        new_active_generation: int | None = None,
        reason: str = "publish",
    ) -> OptimisticLockResult:
        with self.store.connect() as conn:
            return compare_and_swap_publish_lock(
                conn,
                expected_lock_version=expected_lock_version,
                expected_watermark=expected_watermark,
                new_active_generation=new_active_generation,
                reason=reason,
            )
