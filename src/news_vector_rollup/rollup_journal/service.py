"""Service facade for committing index generations and executing compliance-safe rollbacks."""

from __future__ import annotations

from typing import Any

from news_vector_rollup.core.segment_db import SegmentStore
from news_vector_rollup.rollup_journal.contracts import (
    ComplianceRollbackReceipt,
    GenerationEntry,
    JournalOverview,
)
from news_vector_rollup.rollup_journal.generation_ledger import (
    build_rollback_receipt,
    fetch_generation,
    insert_generation_record,
    list_all_generations,
    verify_segments_for_rollback,
)
from news_vector_rollup.segment_compactor.contracts import DualIndexSegmentPayload
from news_vector_rollup.segment_compactor.service import SegmentCompactorService
from news_vector_rollup.takedown_barrier.service import TakedownBarrierService


class RollupJournalService:
    """Commits incremental/compacted segment generations and switches rollback pointers safely."""

    def __init__(
        self,
        store: SegmentStore,
        barrier_service: TakedownBarrierService,
        compactor_service: SegmentCompactorService | None = None,
    ) -> None:
        self.store = store
        self.barrier_service = barrier_service
        self.compactor_service = compactor_service

    def get_overview(self) -> JournalOverview:
        state = self.store.get_control_state()
        generations = list_all_generations(self.store)
        active_gen_id = int(state["active_generation"])
        active_segments: list[str] = []
        for g in generations:
            if g.generation_id == active_gen_id:
                active_segments = list(g.active_segment_ids)
                break
        return JournalOverview(
            active_generation_id=active_gen_id,
            takedown_watermark=int(state["takedown_watermark"]),
            lock_version=int(state["lock_version"]),
            active_segment_ids=active_segments,
            total_generations=len(generations),
            generations=generations,
        )

    def get_generation(self, generation_id: int) -> GenerationEntry:
        return fetch_generation(self.store, generation_id)

    def commit_delta_segment(
        self,
        payload: DualIndexSegmentPayload,
        *,
        expected_lock_version: int | None = None,
        expected_watermark: int | None = None,
        summary: dict[str, Any] | None = None,
    ) -> GenerationEntry:
        lock_res = self.barrier_service.verify_and_advance_lock(
            expected_lock_version=expected_lock_version,
            expected_watermark=expected_watermark,
            reason="commit_delta",
        )
        overview = self.get_overview()
        next_active = list(overview.active_segment_ids)
        if payload.segment_id not in next_active:
            next_active.append(payload.segment_id)

        self.store.register_segment(
            segment_id=payload.segment_id,
            kind=payload.kind,
            status="active",
            generation_id=overview.active_generation_id + 1,
            takedown_watermark=lock_res.takedown_watermark,
            doc_count=payload.inverted.doc_count,
            config_hash=payload.config_hash,
            payload=payload.to_dict(),
        )
        return insert_generation_record(
            self.store,
            parent_generation_id=overview.active_generation_id,
            action="ingest_delta",
            active_segment_ids=next_active,
            takedown_watermark=lock_res.takedown_watermark,
            lock_version=lock_res.new_lock_version,
            config_hash=payload.config_hash,
            summary=summary or {"segment_id": payload.segment_id, "doc_count": payload.inverted.doc_count},
        )

    def commit_compaction_rollup(
        self,
        compacted_payload: DualIndexSegmentPayload,
        replaced_segment_ids: list[str],
        *,
        expected_lock_version: int | None = None,
        expected_watermark: int | None = None,
        summary: dict[str, Any] | None = None,
    ) -> GenerationEntry:
        lock_res = self.barrier_service.verify_and_advance_lock(
            expected_lock_version=expected_lock_version,
            expected_watermark=expected_watermark,
            reason="commit_compaction",
        )
        overview = self.get_overview()
        replaced = set(replaced_segment_ids)
        remaining = [sid for sid in overview.active_segment_ids if sid not in replaced]
        if compacted_payload.segment_id not in remaining:
            remaining.append(compacted_payload.segment_id)

        self.store.register_segment(
            segment_id=compacted_payload.segment_id,
            kind="compacted",
            status="active",
            generation_id=overview.active_generation_id + 1,
            takedown_watermark=lock_res.takedown_watermark,
            doc_count=compacted_payload.inverted.doc_count,
            config_hash=compacted_payload.config_hash,
            payload=compacted_payload.to_dict(),
        )
        return insert_generation_record(
            self.store,
            parent_generation_id=overview.active_generation_id,
            action="compact_rollup",
            active_segment_ids=remaining,
            takedown_watermark=lock_res.takedown_watermark,
            lock_version=lock_res.new_lock_version,
            config_hash=compacted_payload.config_hash,
            summary=summary
            or {
                "compacted_segment_id": compacted_payload.segment_id,
                "replaced_segment_ids": list(replaced_segment_ids),
                "doc_count": compacted_payload.inverted.doc_count,
            },
        )

    def rollback_to_generation(
        self,
        target_generation_id: int,
        *,
        expected_lock_version: int | None = None,
        sanitize_with_compaction: bool = False,
    ) -> ComplianceRollbackReceipt:
        """Roll back active generation pointer while preserving current compliance watermark."""
        target = fetch_generation(self.store, target_generation_id)
        barrier = self.barrier_service.get_snapshot()
        blocked = set(barrier.blocked_article_ids)
        verified_checksums, masked_articles = verify_segments_for_rollback(
            self.store,
            target.active_segment_ids,
            blocked,
        )

        lock_res = self.barrier_service.verify_and_advance_lock(
            expected_lock_version=expected_lock_version,
            expected_watermark=barrier.takedown_watermark,
            reason=f"rollback_to_gen_{target_generation_id}",
        )
        overview = self.get_overview()
        restored_ids = list(target.active_segment_ids)
        notes = [
            f"restored_pointer_from_generation_{target.generation_id}",
            f"retained_live_takedown_watermark_{barrier.takedown_watermark}",
        ]

        if sanitize_with_compaction and masked_articles and self.compactor_service is not None:
            sanitized_id = f"seg_rollback_clean_g{target.generation_id}_wm{barrier.takedown_watermark}"
            outcome = self.compactor_service.compact_segments(
                restored_ids,
                target_segment_id=sanitized_id,
            )
            self.store.register_segment(
                segment_id=outcome.compacted_segment_id,
                kind="compacted",
                status="active",
                generation_id=overview.active_generation_id + 1,
                takedown_watermark=barrier.takedown_watermark,
                doc_count=outcome.kept_doc_count,
                config_hash=outcome.config_hash,
                payload=outcome.payload.to_dict(),
            )
            restored_ids = [outcome.compacted_segment_id]
            verified_checksums[outcome.compacted_segment_id] = self.store.list_segments(status="active")[-1]["checksum"]
            notes.append(f"physically_sanitized_{len(masked_articles)}_taken_down_articles_during_rollback")
        elif masked_articles:
            notes.append(f"live_barrier_masks_{len(masked_articles)}_taken_down_articles_without_resurrection")

        entry = insert_generation_record(
            self.store,
            parent_generation_id=overview.active_generation_id,
            action="rollback",
            active_segment_ids=restored_ids,
            takedown_watermark=barrier.takedown_watermark,
            lock_version=lock_res.new_lock_version,
            config_hash=target.config_hash,
            summary={
                "restored_from_generation_id": target.generation_id,
                "masked_taken_down_articles": masked_articles,
                "sanitize_with_compaction": sanitize_with_compaction,
            },
        )
        return build_rollback_receipt(
            rollback_generation_id=entry.generation_id,
            from_generation_id=overview.active_generation_id,
            target_entry=target,
            active_segment_ids=restored_ids,
            current_takedown_watermark=barrier.takedown_watermark,
            masked_taken_down_articles=masked_articles,
            verified_segment_checksums=verified_checksums,
            notes=notes,
        )
