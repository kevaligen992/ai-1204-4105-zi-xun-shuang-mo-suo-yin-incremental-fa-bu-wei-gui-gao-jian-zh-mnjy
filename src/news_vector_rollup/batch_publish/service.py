"""Resumable batch publish gateway: dual-index write, read-back receipt, and recovery.

Invariants enforced here
------------------------

1. **One batch, one deterministic segment, one generation.**  The segment id is
   derived solely from ``batch_id`` (``seg_batch_<safe batch_id>``); every retry
   rebuilds/replaces the same atomic snapshot and the batch ledger records at most
   one committed ``generation_id``.  A generation that already carries the
   ``batch_id`` summary is adopted instead of re-committed (crash after commit).

2. **No registered-but-unqueryable article.**  A batch is only marked published
   after the snapshot passes SHA-256 verification and every receipt item marked
   ``published`` is present with the right version in *both* the inverted segment
   and the quantized vector segment.  Failed attempts leave durable
   ``publish_batches`` / ``publish_batch_items`` state that :meth:`recover` or a
   same-``batch_id`` retry resumes.

3. **Latest-watermark fence.**  Immediately before commit the gateway re-reads the
   compliance barrier and commits with ``expected_watermark`` equal to the fence;
   a takedown racing the commit raises ``STALE_VERSION_CONFLICT`` from the CAS and
   the whole finalize re-adjudicates, filters the new segment, and retries.  Late
   takedowns before commit therefore never ride the batch online.

4. **Failure-window adjudication.**  For each unresolved item the gateway compares
   the batch item against current takedown events and the version registry.  An
   article taken down during the outage is excluded/withdrawn; a newer version
   registered after batch creation supersedes the stale item (the old version is
   never re-indexed).  Registration rollback releases interval rows only
   conditionally (exact ``content_hash`` + cross-batch ownership reference count),
   so another batch's occupied interval can never be refunded.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, replace
from typing import Any, Callable

from news_vector_rollup.batch_publish.contracts import (
    BatchItemReceipt,
    BatchItemRecord,
    BatchPublishFailedError,
    BatchRecoveryOutcome,
    BatchRecord,
    BatchStateConflictError,
    BatchStatus,
    Decision,
    ItemStatus,
    Outcome,
    PublishReceipt,
    RecoveryReport,
    ReceiptNotFoundError,
    ReceiptStatus,
    BatchIdConflictError,
    batch_segment_id,
    canonical_request_hash,
)
from news_vector_rollup.batch_publish.registry import BatchRegistry
from news_vector_rollup.batch_publish.receipt_store import ReceiptStore
from news_vector_rollup.breaking_stream_intake.contracts import (
    PREPARE_ACCEPTED,
    PREPARE_CONFLICT,
    PREPARE_DEDUP,
    PREPARE_INVALID,
)
from news_vector_rollup.core.segment_db import (
    RollupError,
    SegmentStore,
    StaleVersionConflictError,
    ValidationError,
    compute_payload_checksum,
)
from news_vector_rollup.segment_compactor.contracts import DualIndexSegmentPayload

FaultHook = Callable[[str, dict[str, Any]], None]

MAX_FENCE_RETRIES = 4


@dataclass
class Adjudication:
    decision: str
    item_status: str
    reason: str
    change_watermark: int | None = None
    detail: dict[str, Any] = field(default_factory=dict)


class BatchPublishService:
    """Orchestrates batch registration, dual-index build, fenced commit, receipt, recovery."""

    def __init__(
        self,
        *,
        store: SegmentStore,
        intake: Any,
        posting_writer: Any,
        quant_bucket: Any,
        journal: Any,
        barrier: Any,
        config: Any,
        receipt_dir: str | Any,
        fault_hook: FaultHook | None = None,
        clock: Callable[[], float] = time.time,
        max_fence_retries: int = MAX_FENCE_RETRIES,
    ) -> None:
        self.store = store
        self.intake = intake
        self.posting_writer = posting_writer
        self.quant_bucket = quant_bucket
        self.journal = journal
        self.barrier = barrier
        self.config = config
        self.registry = BatchRegistry(store)
        self.receipts = ReceiptStore(receipt_dir)
        self.fault_hook = fault_hook
        self.clock = clock
        self.max_fence_retries = max(1, max_fence_retries)

    # ------------------------------------------------------------------ public

    def publish(
        self,
        batch_id: str,
        records: list[dict[str, Any]] | None = None,
        *,
        strict_conflicts: bool = False,
        fault_hook: FaultHook | None = None,
    ) -> PublishReceipt:
        """Submit a batch, or resume/retry the same ``batch_id`` idempotently.

        A repeated call with the same ``batch_id`` and identical payload returns the
        existing digest-verified receipt once the batch is terminal; a failed or
        in-flight batch is resumed (gap-filling) with deterministic segment identity.
        """
        if not isinstance(batch_id, str) or not batch_id.strip():
            raise ValidationError("batch_id must be a non-empty string")
        batch_id = batch_id.strip()
        hook = fault_hook if fault_hook is not None else self.fault_hook

        batch = self.registry.get_batch(batch_id)
        if batch is None:
            if records is None:
                raise ValidationError(
                    f"Unknown batch {batch_id!r}: first submit must include articles",
                    {"batch_id": batch_id},
                )
            batch = self._register_new(batch_id, records, strict_conflicts, hook)
        else:
            if records is not None:
                request_hash = canonical_request_hash(records)
                if request_hash != batch.request_hash:
                    raise BatchIdConflictError(
                        f"batch_id {batch_id!r} was already used with a different payload",
                        {
                            "batch_id": batch_id,
                            "expected_request_hash": batch.request_hash,
                            "received_request_hash": request_hash,
                        },
                    )
            if batch.status == BatchStatus.PUBLISHED and batch.receipt_json:
                return self.get_receipt(batch_id)
            if batch.status == BatchStatus.ABORTED:
                raise BatchStateConflictError(
                    f"batch {batch_id!r} was aborted; submit a new batch_id to republish",
                    {"batch_id": batch_id, "status": batch.status},
                )
            stored_records = json.loads(batch.records_json)
            if records is None:
                records = stored_records
            self.registry.update_batch_fields(
                batch_id,
                status=BatchStatus.BUILDING,
                attempt_count=batch.attempt_count + 1,
                last_error_code=None,
                last_error_message=None,
                failure_stage=None,
                failed_at=None,
            )
            batch = self.registry.get_batch(batch_id)

        try:
            return self._finalize(batch, hook)
        except StaleVersionConflictError as exc:
            self.registry.mark_failure(
                batch_id,
                stage="watermark_fence",
                error_code=exc.error_code,
                message=exc.message,
            )
            raise
        except RollupError as exc:
            stage = str(exc.details.get("stage") or "batch_publish")
            self.registry.mark_failure(
                batch_id,
                stage=stage,
                error_code=exc.error_code,
                message=exc.message,
            )
            raise
        except Exception as exc:  # noqa: BLE001 - persist failure state then raise structured error
            self.registry.mark_failure(
                batch_id,
                stage="pipeline",
                error_code="BATCH_PUBLISH_FAILED",
                message=f"{type(exc).__name__}: {exc}",
            )
            raise BatchPublishFailedError(
                f"Batch {batch_id!r} failed during publication; retry or call recover",
                {
                    "batch_id": batch_id,
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                    "retryable": True,
                },
            ) from exc

    def publish_batch(
        self,
        batch_id: str,
        records: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> PublishReceipt:
        """Alias matching the service-verb naming convention of sibling modules."""
        return self.publish(batch_id, records, **kwargs)

    # Entry-point naming aliases used by orchestration callers and test suites.
    submit = publish
    submit_batch = publish

    def recover_pending(
        self,
        batch_id: str | None = None,
        *,
        fault_hook: FaultHook | None = None,
    ) -> RecoveryReport:
        """Alias for :meth:`recover` (scan and resume non-terminal batches)."""
        return self.recover(batch_id, fault_hook=fault_hook)

    def read_receipt(self, batch_id: str) -> PublishReceipt:
        """Alias for :meth:`get_receipt`."""
        return self.get_receipt(batch_id)

    def get_receipt(self, batch_id: str) -> PublishReceipt:
        """Read back the delivery receipt from the atomic JSON file or the DB copy."""
        batch = self.registry.get_batch(batch_id)
        if self.receipts.exists(batch_id):
            return self.receipts.read(batch_id)
        if batch is not None and batch.receipt_json:
            receipt = PublishReceipt.from_dict(json.loads(batch.receipt_json))
            if not receipt.verify_digest():
                raise ValidationError(
                    f"Stored receipt digest mismatch for batch {batch_id}",
                    {"batch_id": batch_id},
                )
            return receipt
        raise ReceiptNotFoundError(
            f"Publish receipt not found for batch {batch_id!r}",
            {"batch_id": batch_id},
        )

    def get_batch_status(self, batch_id: str) -> dict[str, Any]:
        batch = self.registry.get_batch(batch_id)
        if batch is None:
            raise ReceiptNotFoundError(
                f"Unknown publish batch {batch_id!r}", {"batch_id": batch_id}
            )
        items = [it.to_dict() if hasattr(it, "to_dict") else self._item_dict(it) for it in self.registry.list_items(batch_id)]
        receipt = None
        if batch.receipt_json:
            receipt = PublishReceipt.from_dict(json.loads(batch.receipt_json)).to_dict()
        return {
            "batch": batch.to_dict(),
            "items": items,
            "receipt": receipt,
            "receipt_file_exists": self.receipts.exists(batch_id),
        }

    def list_batches(self, statuses: list[str] | None = None) -> list[BatchRecord]:
        return self.registry.list_batches(statuses)

    def recover(
        self,
        batch_id: str | None = None,
        *,
        fault_hook: FaultHook | None = None,
    ) -> RecoveryReport:
        """Reconcile every non-terminal batch (or one batch) and resume its pipeline.

        Each stuck batch is re-adjudicated against the latest watermark/version state
        and completed idempotently.  Batches that fail again are reported, not lost.
        """
        candidates = self.registry.list_batches(BatchStatus.NON_TERMINAL)
        if batch_id is not None:
            candidates = [b for b in candidates if b.batch_id == batch_id.strip()]
        outcomes: list[BatchRecoveryOutcome] = []
        recovered = 0
        failed = 0
        for batch in candidates:
            self._hook(fault_hook or self.fault_hook, "recover_batch", {"batch_id": batch.batch_id})
            try:
                receipt = self.publish(batch.batch_id, None, fault_hook=fault_hook)
                recovered += 1
                outcomes.append(
                    BatchRecoveryOutcome(
                        batch_id=batch.batch_id,
                        result="published" if receipt.published else receipt.status,
                        generation_id=receipt.generation_id,
                        segment_id=receipt.segment_id,
                        receipt_digest=receipt.receipt_digest,
                        adjudication=receipt.adjudication,
                    )
                )
            except RollupError as exc:
                failed += 1
                outcomes.append(
                    BatchRecoveryOutcome(
                        batch_id=batch.batch_id,
                        result="failed",
                        error_code=exc.error_code,
                        error_message=exc.message,
                    )
                )
        return RecoveryReport(
            status="ok" if failed == 0 else "partial_failure",
            scanned_count=len(candidates),
            recovered_count=recovered,
            failed_count=failed,
            outcomes=outcomes,
        )

    def abort_batch(
        self,
        batch_id: str,
        *,
        reason: str = "manual_abort",
        fault_hook: FaultHook | None = None,
    ) -> PublishReceipt:
        """Safely roll back a non-terminal batch's registration.

        Interval rows are released only when no other batch still owns the exact
        reservation and the content hash still matches; an uncommitted staging segment
        is marked ``withdrawn`` (never deleted audited snapshots).  An abort receipt is
        delivered so the outcome is readable.
        """
        batch = self.registry.get_batch(batch_id)
        if batch is None:
            raise ReceiptNotFoundError(f"Unknown publish batch {batch_id!r}", {"batch_id": batch_id})
        if batch.status == BatchStatus.PUBLISHED:
            raise BatchStateConflictError(
                "Published batch cannot be aborted through registration rollback; "
                "use the journal rollback API",
                {"batch_id": batch_id, "generation_id": batch.generation_id},
            )
        if batch.status == BatchStatus.ABORTED and batch.receipt_json:
            return self.get_receipt(batch_id)

        hook = fault_hook or self.fault_hook
        self._hook(hook, "abort_batch", {"batch_id": batch_id, "reason": reason})
        items = self.registry.list_items(batch_id)
        released_reservations: list[dict[str, Any]] = []
        now = self.clock()
        for item in items:
            deleted = False
            if item.interval_reserved and item.status != ItemStatus.RELEASED:
                deleted = self.registry.release_interval_reservation(
                    item.article_id, item.version, item.content_hash, batch_id
                )
                released_reservations.append(
                    {
                        "item_index": item.item_index,
                        "article_id": item.article_id,
                        "version": item.version,
                        "content_hash": item.content_hash,
                        "interval_row_deleted": deleted,
                        "retained_due_to_other_batch_owner": not deleted,
                    }
                )
            self.registry.update_item_fields(
                batch_id,
                item.item_index,
                status=ItemStatus.RELEASED,
                decision=Decision.ABORT_RELEASE,
                reason=reason,
                change_detail_json=json.dumps(
                    {"interval_row_deleted": deleted if item.interval_reserved else None},
                    ensure_ascii=False,
                ),
                updated_at=now,
            )

        seg_id = batch.segment_id or batch_segment_id(batch_id)
        segment_withdrawn = False
        seg_row = self.registry.get_segment_row(seg_id)
        if seg_row is not None and not self.registry.generation_references_segment(seg_id):
            self.registry.set_segment_status(seg_id, "withdrawn")
            segment_withdrawn = True

        item_receipts = [
            BatchItemReceipt(
                index=it.item_index,
                article_id=it.article_id,
                version=it.version,
                content_hash=it.content_hash,
                status=ItemStatus.RELEASED,
                decision=Decision.ABORT_RELEASE,
                reason=reason,
            )
            for it in items
        ]
        receipt_path = self.receipts.path_for(batch_id)
        receipt = self._assemble_receipt(
            batch=batch,
            item_receipts=item_receipts,
            status=ReceiptStatus.ABORTED,
            outcome=Outcome.ABORTED,
            published=False,
            seg_id=None,
            gen=None,
            checksum_map={},
            readback={
                "verified": True,
                "aborted": True,
                "released_reservations": released_reservations,
                "segment_withdrawn": segment_withdrawn,
            },
            adjudication={"abort_reason": reason, "released_reservations": released_reservations},
            notes=[
                f"batch_aborted:{reason}",
                "interval_release_used_exact_hash_and_cross_batch_ownership_check",
            ],
            completed_at=now,
            attempt_count=batch.attempt_count,
            receipt_path=str(receipt_path),
        )
        path = self.receipts.write(receipt)
        self.registry.update_batch_fields(
            batch_id,
            status=BatchStatus.ABORTED,
            outcome=Outcome.ABORTED,
            segment_id=None,
            receipt_path=str(path),
            receipt_json=json.dumps(receipt.to_dict(), ensure_ascii=False),
            receipt_digest=receipt.receipt_digest,
            updated_at=now,
        )
        return receipt

    # ------------------------------------------------------------- registration

    def _register_new(
        self,
        batch_id: str,
        records: list[dict[str, Any]],
        strict_conflicts: bool,
        hook: FaultHook | None,
    ) -> BatchRecord:
        if not isinstance(records, list) or not records:
            raise ValidationError(
                "'articles' must be a non-empty list of news article objects",
                {"batch_id": batch_id},
            )
        request_hash = canonical_request_hash(records)
        prepared = self.intake.prepare_records(records, strict_conflicts=strict_conflicts)
        barrier = self.barrier.get_snapshot()
        now = self.clock()

        items: list[BatchItemRecord] = []
        windows: list[dict[str, Any]] = []
        rejected = 0
        for prep in prepared.records:
            base_kwargs = dict(
                batch_id=batch_id,
                item_index=prep.index,
                article_id=prep.article_id or f"invalid#{prep.index}",
                version=prep.version or 0,
                content_hash=prep.content_hash,
                fence_watermark=barrier.takedown_watermark,
                updated_at=now,
            )
            if prep.status in (PREPARE_ACCEPTED, PREPARE_DEDUP) and prep.article is not None:
                reserved = prep.status == PREPARE_ACCEPTED and prep.window is not None
                items.append(
                    BatchItemRecord(
                        **base_kwargs,
                        status=ItemStatus.REGISTERED,
                        decision=Decision.DEDUP_WINDOW if prep.status == PREPARE_DEDUP else Decision.ACCEPT,
                        reason=(
                            "identical interval already registered by another batch; "
                            "reused window authority"
                            if prep.status == PREPARE_DEDUP
                            else "validated_and_reserved"
                        ),
                        article_json=json.dumps(prep.article.to_dict(), ensure_ascii=False),
                        interval_reserved=reserved,
                    )
                )
                if reserved and prep.window is not None:
                    windows.append(prep.window.to_dict())
            elif prep.status == PREPARE_CONFLICT and prep.conflict is not None:
                rejected += 1
                items.append(
                    BatchItemRecord(
                        **base_kwargs,
                        status=ItemStatus.REJECTED,
                        decision=Decision.INTERVAL_CONFLICT,
                        reason=f"{prep.conflict.reason}: {prep.conflict.to_dict()}",
                    )
                )
            else:
                rejected += 1
                items.append(
                    BatchItemRecord(
                        **base_kwargs,
                        status=ItemStatus.REJECTED,
                        decision=Decision.INVALID,
                        reason="; ".join(prep.errors) or "invalid record",
                    )
                )

        batch = BatchRecord(
            batch_id=batch_id,
            request_hash=request_hash,
            records_json=json.dumps(records, ensure_ascii=False, default=str),
            status=BatchStatus.REGISTERED,
            registered_watermark=barrier.takedown_watermark,
            fence_watermark=barrier.takedown_watermark,
            attempt_count=1,
            item_count=len(items),
            rejected_count=rejected,
            created_at=now,
            updated_at=now,
        )
        self.registry.insert_batch_with_items(batch, items, windows)
        self._hook(hook, "batch_registered", {
            "batch_id": batch_id,
            "item_count": len(items),
            "registered_watermark": barrier.takedown_watermark,
        })
        return self.registry.get_batch(batch_id)  # type: ignore[return-value]

    # --------------------------------------------------------------- finalize

    def _finalize(self, batch: BatchRecord, hook: FaultHook | None) -> PublishReceipt:
        adopted = self._adopt_committed(batch, hook)
        if adopted is not None:
            return adopted
        return self._publish_with_fence(batch, hook)

    def _publish_with_fence(self, batch: BatchRecord, hook: FaultHook | None) -> PublishReceipt:
        batch_id = batch.batch_id
        last_stale: StaleVersionConflictError | None = None
        for fence_attempt in range(1, self.max_fence_retries + 1):
            items = self.registry.list_items(batch_id)
            barrier = self.barrier.get_snapshot()
            decisions, changes = self._adjudicate(batch, items, barrier)
            self._persist_decisions(batch_id, items, decisions)
            self._hook(hook, "after_adjudicate", {
                "batch_id": batch_id,
                "fence_attempt": fence_attempt,
                "watermark": barrier.takedown_watermark,
                "decisions": {str(k): v.decision for k, v in decisions.items()},
            })

            publish_items = [
                it for it in items
                if decisions[it.item_index].decision == Decision.ACCEPT and it.article_json
            ]
            articles = [it.normalized_article() for it in publish_items]
            articles = [a for a in articles if a is not None]
            self.registry.update_batch_fields(
                batch_id, fence_watermark=barrier.takedown_watermark
            )

            if not articles:
                return self._finalize_empty(
                    batch=batch,
                    items=items,
                    decisions=decisions,
                    changes=changes,
                    hook=hook,
                )

            seg_id = batch.segment_id or batch_segment_id(batch_id)
            self.registry.update_batch_fields(
                batch_id, segment_id=seg_id, status=BatchStatus.BUILDING
            )
            ctx = {"batch_id": batch_id, "fence_attempt": fence_attempt,
                   "segment_id": seg_id, "article_count": len(articles)}
            self._hook(hook, "before_build", ctx)
            inv_seg, inv_sum = self.posting_writer.build_segment(seg_id, articles)
            vec_seg, vec_sum = self.quant_bucket.build_segment(seg_id, articles)
            self._hook(hook, "after_build", ctx)

            payload = DualIndexSegmentPayload(
                segment_id=seg_id,
                kind="delta",
                takedown_watermark=barrier.takedown_watermark,
                source_segment_ids=[seg_id],
                purged_article_ids=[],
                config_hash=self.config.config_hash(),
                inverted=inv_seg,
                vectors=vec_seg,
            )
            self.registry.update_batch_fields(batch_id, status=BatchStatus.COMMITTING)
            self._hook(hook, "before_commit", {**ctx, "watermark": barrier.takedown_watermark})
            try:
                gen = self.journal.commit_delta_segment(
                    payload,
                    expected_watermark=barrier.takedown_watermark,
                    summary={
                        "batch_id": batch_id,
                        "publish_entry": "batch_publish_gateway",
                        "fence_attempt": fence_attempt,
                        "attempt_count": batch.attempt_count,
                        "posting_summary": inv_sum.to_dict(),
                        "quant_summary": vec_sum.to_dict(),
                    },
                )
            except StaleVersionConflictError as exc:
                # A late takedown / concurrent watermark advance landed between the
                # fence read and the CAS commit: re-adjudicate with the new watermark
                # and rebuild the same deterministic segment (no new segment id).
                last_stale = exc
                self._hook(hook, "fence_retry", {
                    "batch_id": batch_id,
                    "fence_attempt": fence_attempt,
                    "actual_watermark": exc.details.get("actual_takedown_watermark"),
                })
                continue

            self._hook(hook, "after_commit", {**ctx, "generation_id": gen.generation_id})
            return self._finalize_committed(
                batch=batch,
                items=items,
                decisions=decisions,
                changes=changes,
                gen=gen,
                seg_id=seg_id,
                hook=hook,
            )

        assert last_stale is not None
        raise last_stale

    # ------------------------------------------------------------- adjudication

    def _adjudicate(
        self,
        batch: BatchRecord,
        items: list[BatchItemRecord],
        barrier: Any,
    ) -> tuple[dict[int, Adjudication], dict[str, Any]]:
        """Apply latest-watermark takedown filtering and failure-window version rulings."""
        blocked = set(barrier.blocked_article_ids)
        decisions: dict[int, Adjudication] = {}
        changes: dict[str, Any] = {
            "window": {
                "batch_created_at": batch.created_at,
                "registered_watermark": batch.registered_watermark,
                "observed_watermark": barrier.takedown_watermark,
            },
            "late_takedowns": [],
            "new_versions": [],
        }

        for item in items:
            idx = item.item_index
            if item.status == ItemStatus.REJECTED:
                decisions[idx] = Adjudication(
                    decision=item.decision or Decision.INVALID,
                    item_status=ItemStatus.REJECTED,
                    reason=item.reason,
                )
                continue

            fence = max(int(item.fence_watermark or 0), int(batch.registered_watermark or 0))
            late_events = self.registry.list_takedown_events_since(item.article_id, fence)
            latest_td_wm = max((int(e["watermark"]) for e in late_events), default=None)

            # Rule 1: any current compliance block (late or pre-existing) excludes the item.
            if item.article_id in blocked:
                wm = latest_td_wm if latest_td_wm is not None else int(barrier.takedown_watermark)
                changes["late_takedowns"].append({
                    "item_index": idx,
                    "article_id": item.article_id,
                    "watermark": wm,
                    "events": late_events,
                })
                decisions[idx] = Adjudication(
                    decision=Decision.LATE_TAKEDOWN,
                    item_status=ItemStatus.EXCLUDED_TAKEDOWN,
                    reason=f"filtered by latest compliance watermark {wm}",
                    change_watermark=wm,
                    detail={"late_takedown_events": late_events},
                )
                continue

            # Rule 2: a strictly newer version registered after this batch was created
            # (i.e. during the failure/retry window) supersedes the stale batch item.
            # Rows inserted by this batch share batch.created_at exactly, so they never
            # self-supersede.
            interval_rows = self.registry.list_latest_interval_rows(item.article_id)
            newer_rows = [
                r for r in interval_rows
                if int(r["version"]) > int(item.version)
                and float(r["recorded_at"]) > float(batch.created_at) + 1e-9
            ]
            if newer_rows:
                top = max(newer_rows, key=lambda r: (int(r["version"]), float(r["recorded_at"])))
                changes["new_versions"].append({
                    "item_index": idx,
                    "article_id": item.article_id,
                    "batch_version": item.version,
                    "new_version": int(top["version"]),
                    "new_content_hash": top["content_hash"],
                    "registered_at": float(top["recorded_at"]),
                })
                decisions[idx] = Adjudication(
                    decision=Decision.NEWER_VERSION,
                    item_status=ItemStatus.SUPERSEDED,
                    reason=(
                        f"stale v{item.version} superseded by v{int(top['version'])} "
                        "registered during the failure window"
                    ),
                    detail={"newer_versions": newer_rows},
                )
                continue

            decisions[idx] = Adjudication(
                decision=Decision.ACCEPT,
                item_status=ItemStatus.REGISTERED,
                reason="cleared against latest takedown watermark and version registry",
            )
        return decisions, changes

    def _persist_decisions(
        self,
        batch_id: str,
        items: list[BatchItemRecord],
        decisions: dict[int, Adjudication],
    ) -> None:
        for item in items:
            ruling = decisions[item.item_index]
            fields: dict[str, Any] = {
                "decision": ruling.decision,
                "reason": ruling.reason[:1000],
                "change_watermark": ruling.change_watermark,
                "change_detail_json": json.dumps(ruling.detail, ensure_ascii=False, default=str)
                if ruling.detail
                else None,
            }
            if ruling.decision != Decision.ACCEPT:
                fields["status"] = ruling.item_status
            self.registry.update_item_fields(batch_id, item.item_index, **fields)

    # ------------------------------------------------------------- commit outcome

    def _finalize_committed(
        self,
        *,
        batch: BatchRecord,
        items: list[BatchItemRecord],
        decisions: dict[int, Adjudication],
        changes: dict[str, Any],
        gen: Any,
        seg_id: str,
        hook: FaultHook | None,
    ) -> PublishReceipt:
        batch_id = batch.batch_id
        now = self.clock()
        item_receipts: list[BatchItemReceipt] = []
        for item in items:
            ruling = decisions[item.item_index]
            if ruling.decision == Decision.ACCEPT:
                status = ItemStatus.PUBLISHED
            elif ruling.decision == Decision.LATE_TAKEDOWN:
                status = ItemStatus.EXCLUDED_TAKEDOWN
            elif ruling.decision == Decision.NEWER_VERSION:
                status = ItemStatus.SUPERSEDED
            else:
                status = item.status if item.status != ItemStatus.REGISTERED else ItemStatus.REJECTED
            item_receipts.append(
                BatchItemReceipt(
                    index=item.item_index,
                    article_id=item.article_id,
                    version=item.version,
                    content_hash=item.content_hash,
                    status=status,
                    decision=ruling.decision,
                    reason=ruling.reason,
                    change_watermark=ruling.change_watermark,
                    change_detail=ruling.detail,
                )
            )

        seg_row = self.registry.get_segment_row(seg_id)
        checksum = str(seg_row["checksum"]) if seg_row is not None else ""
        readback = self._verify_readback(batch_id, seg_id, item_receipts)
        self._hook(hook, "before_receipt", {"batch_id": batch_id, "generation_id": gen.generation_id})

        receipt_path = self.receipts.path_for(batch_id)
        receipt = self._assemble_receipt(
            batch=batch,
            item_receipts=item_receipts,
            status=ReceiptStatus.PUBLISHED,
            outcome=Outcome.COMMITTED,
            published=True,
            seg_id=seg_id,
            gen=gen,
            checksum_map={seg_id: checksum} if checksum else {},
            readback=readback,
            adjudication=changes,
            notes=[
                "dual_index_segment_committed",
                f"watermark_fence_{gen.takedown_watermark}",
                "readback_verified_inverted_and_vector",
            ],
            completed_at=now,
            attempt_count=batch.attempt_count,
            receipt_path=str(receipt_path),
        )
        path = self.receipts.write(receipt)

        for ir in item_receipts:
            self.registry.update_item_fields(
                batch_id,
                ir.index,
                status=ir.status,
                decision=ir.decision,
                reason=ir.reason,
                change_watermark=ir.change_watermark,
                change_detail_json=json.dumps(ir.change_detail, ensure_ascii=False, default=str)
                if ir.change_detail
                else None,
            )
        self.registry.update_batch_fields(
            batch_id,
            status=BatchStatus.PUBLISHED,
            outcome=Outcome.COMMITTED,
            segment_id=seg_id,
            generation_id=gen.generation_id,
            receipt_path=str(path),
            receipt_json=json.dumps(receipt.to_dict(), ensure_ascii=False),
            receipt_digest=receipt.receipt_digest,
            committed_watermark=int(gen.takedown_watermark),
            lock_version=int(gen.lock_version),
            published_count=receipt.published_count,
            excluded_count=receipt.excluded_count,
            rejected_count=receipt.rejected_count,
            last_error_code=None,
            last_error_message=None,
            failure_stage=None,
            failed_at=None,
            updated_at=now,
        )
        return receipt

    def _finalize_empty(
        self,
        *,
        batch: BatchRecord,
        items: list[BatchItemRecord],
        decisions: dict[int, Adjudication],
        changes: dict[str, Any],
        hook: FaultHook | None,
    ) -> PublishReceipt:
        batch_id = batch.batch_id
        now = self.clock()
        item_receipts: list[BatchItemReceipt] = []
        has_compliance_exclusion = False
        for item in items:
            ruling = decisions[item.item_index]
            if ruling.decision in (Decision.LATE_TAKEDOWN, Decision.NEWER_VERSION):
                status = ruling.item_status
                has_compliance_exclusion = True
            elif ruling.decision in (Decision.INTERVAL_CONFLICT, Decision.INVALID):
                status = ItemStatus.REJECTED
            else:
                status = ItemStatus.REJECTED
            item_receipts.append(
                BatchItemReceipt(
                    index=item.item_index,
                    article_id=item.article_id,
                    version=item.version,
                    content_hash=item.content_hash,
                    status=status,
                    decision=ruling.decision,
                    reason=ruling.reason,
                    change_watermark=ruling.change_watermark,
                    change_detail=ruling.detail,
                )
            )
        outcome = Outcome.ALL_EXCLUDED if has_compliance_exclusion else Outcome.ALL_REJECTED
        receipt_path = self.receipts.path_for(batch_id)
        receipt = self._assemble_receipt(
            batch=batch,
            item_receipts=item_receipts,
            status=ReceiptStatus.NOT_PUBLISHED,
            outcome=outcome,
            published=False,
            seg_id=None,
            gen=None,
            checksum_map={},
            readback={"verified": True, "reason": "no_publishable_items_after_adjudication"},
            adjudication=changes,
            notes=[
                "no_segment_committed_because_every_item_was_excluded_or_rejected",
                "compliance_and_version_rulings_recorded_per_item",
            ],
            completed_at=now,
            attempt_count=batch.attempt_count,
            receipt_path=str(receipt_path),
        )
        path = self.receipts.write(receipt)
        for ir in item_receipts:
            self.registry.update_item_fields(
                batch_id, ir.index, status=ir.status, decision=ir.decision, reason=ir.reason
            )
        self.registry.update_batch_fields(
            batch_id,
            status=BatchStatus.PUBLISHED,
            outcome=outcome,
            segment_id=None,
            generation_id=None,
            receipt_path=str(path),
            receipt_json=json.dumps(receipt.to_dict(), ensure_ascii=False),
            receipt_digest=receipt.receipt_digest,
            published_count=0,
            excluded_count=sum(1 for ir in item_receipts if ir.status in (
                ItemStatus.EXCLUDED_TAKEDOWN, ItemStatus.SUPERSEDED)),
            rejected_count=sum(1 for ir in item_receipts if ir.status == ItemStatus.REJECTED),
            last_error_code=None,
            last_error_message=None,
            failure_stage=None,
            failed_at=None,
            updated_at=now,
        )
        self._hook(hook, "empty_finalized", {"batch_id": batch_id, "outcome": outcome})
        return receipt

    # ----------------------------------------------------------- crash adoption

    def _find_batch_generation(self, batch_id: str) -> Any | None:
        overview = self.journal.get_overview()
        matches = [
            g for g in overview.generations
            if isinstance(g.summary, dict) and g.summary.get("batch_id") == batch_id
        ]
        if not matches:
            return None
        return max(matches, key=lambda g: int(g.generation_id))

    def _adopt_committed(
        self, batch: BatchRecord, hook: FaultHook | None
    ) -> PublishReceipt | None:
        gen = self._find_batch_generation(batch.batch_id)
        if gen is None:
            return None

        batch_id = batch.batch_id
        seg_id = batch.segment_id or batch_segment_id(batch_id)
        notes = [f"adopted_committed_generation_{gen.generation_id}"]
        repaired = False
        try:
            self.store.read_snapshot(seg_id)
        except RollupError as exc:
            # The generation committed but the snapshot file/row is damaged or lost:
            # rebuild the same deterministic segment in place (same id/checksum row)
            # without appending a second generation.
            self._repair_committed_snapshot(batch, seg_id, gen)
            repaired = True
            notes.append(f"repaired_unreadable_snapshot_after_{exc.error_code}")

        items = self.registry.list_items(batch_id)
        barrier = self.barrier.get_snapshot()
        blocked = set(barrier.blocked_article_ids)
        now = self.clock()
        item_receipts: list[BatchItemReceipt] = []
        for item in items:
            status = item.status
            decision = item.decision or Decision.ACCEPT
            reason = item.reason
            change_wm = item.change_watermark
            detail = item.change_detail()
            if status == ItemStatus.REGISTERED and item.article_json:
                status = ItemStatus.PUBLISHED
                decision = Decision.ACCEPT
            # A takedown landing after the batch generation committed is masked live by
            # the barrier/search path (and physically purged by compaction); record the
            # withdrawal in the receipt rather than resurrecting or silently hiding it.
            if status == ItemStatus.PUBLISHED and item.article_id in blocked:
                status = ItemStatus.WITHDRAWN_TAKEDOWN
                decision = Decision.POST_COMMIT_TAKEDOWN
                reason = f"live barrier watermark {barrier.takedown_watermark} masks committed article"
                change_wm = barrier.takedown_watermark
                detail = {"current_watermark": barrier.takedown_watermark}
            item_receipts.append(
                BatchItemReceipt(
                    index=item.item_index,
                    article_id=item.article_id,
                    version=item.version,
                    content_hash=item.content_hash,
                    status=status,
                    decision=decision,
                    reason=reason,
                    change_watermark=change_wm,
                    change_detail=detail,
                )
            )

        seg_row = self.registry.get_segment_row(seg_id)
        checksum = str(seg_row["checksum"]) if seg_row is not None else ""
        readback = self._verify_readback(batch_id, seg_id, item_receipts, adopt_mode=True)
        readback["adopted"] = True
        readback["snapshot_repaired"] = repaired
        if any(ir.status == ItemStatus.WITHDRAWN_TAKEDOWN for ir in item_receipts):
            readback["live_barrier_masks"] = sorted(
                ir.article_id for ir in item_receipts
                if ir.status == ItemStatus.WITHDRAWN_TAKEDOWN
            )
            notes.append("post_commit_takedowns_masked_by_live_barrier")

        receipt_path = self.receipts.path_for(batch.batch_id)
        receipt = self._assemble_receipt(
            batch=batch,
            item_receipts=item_receipts,
            status=ReceiptStatus.PUBLISHED,
            outcome=Outcome.COMMITTED,
            published=True,
            seg_id=seg_id,
            gen=gen,
            checksum_map={seg_id: checksum} if checksum else {},
            readback=readback,
            adjudication={"adopted": True, "observed_watermark": barrier.takedown_watermark},
            notes=notes,
            completed_at=now,
            attempt_count=batch.attempt_count,
            receipt_path=str(receipt_path),
        )
        path = self.receipts.write(receipt)
        self.registry.update_batch_fields(
            batch_id,
            status=BatchStatus.PUBLISHED,
            outcome=Outcome.COMMITTED,
            segment_id=seg_id,
            generation_id=gen.generation_id,
            receipt_path=str(path),
            receipt_json=json.dumps(receipt.to_dict(), ensure_ascii=False),
            receipt_digest=receipt.receipt_digest,
            committed_watermark=int(gen.takedown_watermark),
            lock_version=int(gen.lock_version),
            published_count=receipt.published_count,
            excluded_count=receipt.excluded_count,
            rejected_count=receipt.rejected_count,
            updated_at=now,
        )
        self._hook(hook, "adopted_commit", {"batch_id": batch_id, "generation_id": gen.generation_id})
        return receipt

    def _repair_committed_snapshot(
        self, batch: BatchRecord, seg_id: str, gen: Any
    ) -> dict[str, Any]:
        items = self.registry.list_items(batch.batch_id)
        articles = [
            it.normalized_article()
            for it in items
            if it.article_json and it.status not in (
                ItemStatus.REJECTED, ItemStatus.EXCLUDED_TAKEDOWN,
                ItemStatus.SUPERSEDED, ItemStatus.RELEASED,
            )
        ]
        articles = [a for a in articles if a is not None]
        inv_seg, _ = self.posting_writer.build_segment(seg_id, articles)
        vec_seg, _ = self.quant_bucket.build_segment(seg_id, articles)
        payload = DualIndexSegmentPayload(
            segment_id=seg_id,
            kind="delta",
            takedown_watermark=int(gen.takedown_watermark),
            source_segment_ids=[seg_id],
            purged_article_ids=[],
            config_hash=self.config.config_hash(),
            inverted=inv_seg,
            vectors=vec_seg,
        )
        self.store.register_segment(
            segment_id=seg_id,
            kind="delta",
            status="active",
            generation_id=int(gen.generation_id),
            takedown_watermark=int(gen.takedown_watermark),
            doc_count=inv_seg.doc_count,
            config_hash=self.config.config_hash(),
            payload=payload.to_dict(),
        )
        return payload.to_dict()

    # ----------------------------------------------------------------- readback

    def _verify_readback(
        self,
        batch_id: str,
        seg_id: str,
        item_receipts: list[BatchItemReceipt],
        *,
        adopt_mode: bool = False,
    ) -> dict[str, Any]:
        payload = self.store.read_snapshot(seg_id)
        inv = payload.get("inverted") or {}
        vec = payload.get("vectors") or {}
        inv_versions: dict[str, Any] = inv.get("doc_versions") or {}
        vec_records: dict[str, Any] = vec.get("records") or {}

        verified: list[str] = []
        missing: list[dict[str, Any]] = []
        for ir in item_receipts:
            if ir.status != ItemStatus.PUBLISHED:
                continue
            in_inv = ir.article_id in inv_versions
            in_vec = ir.article_id in vec_records
            inv_ver = int(inv_versions.get(ir.article_id, -1))
            vec_ver = int((vec_records.get(ir.article_id) or {}).get("version", -1))
            if in_inv and in_vec and inv_ver == ir.version and vec_ver == ir.version:
                verified.append(ir.article_id)
            else:
                missing.append({
                    "article_id": ir.article_id,
                    "expected_version": ir.version,
                    "inverted_present": in_inv,
                    "vector_present": in_vec,
                    "inverted_version": inv_ver,
                    "vector_version": vec_ver,
                })

        present_violations: list[str] = []
        for ir in item_receipts:
            if ir.status in (ItemStatus.EXCLUDED_TAKEDOWN, ItemStatus.SUPERSEDED):
                if ir.article_id in inv_versions or ir.article_id in vec_records:
                    present_violations.append(ir.article_id)

        checksum = compute_payload_checksum(payload)
        result = {
            "batch_id": batch_id,
            "segment_id": seg_id,
            "checksum": checksum,
            "inverted_doc_count": int(inv.get("doc_count", len(inv_versions))),
            "vector_count": len(vec_records),
            "verified_published_article_ids": sorted(verified),
            "missing_articles": missing,
            "excluded_articles_still_present": sorted(present_violations),
            "verified": not missing and not present_violations,
        }
        if not result["verified"] and not adopt_mode:
            raise BatchPublishFailedError(
                f"Read-back verification failed for batch {batch_id}: "
                f"{len(missing)} missing, {len(present_violations)} unexpected",
                {"batch_id": batch_id, "readback": result, "stage": "readback"},
            )
        return result

    # ----------------------------------------------------------------- receipt

    def _assemble_receipt(
        self,
        *,
        batch: BatchRecord,
        item_receipts: list[BatchItemReceipt],
        status: str,
        outcome: str,
        published: bool,
        seg_id: str | None,
        gen: Any | None,
        checksum_map: dict[str, str],
        readback: dict[str, Any],
        adjudication: dict[str, Any],
        notes: list[str],
        completed_at: float,
        attempt_count: int,
        receipt_path: str | None = None,
    ) -> PublishReceipt:
        published_items = [ir for ir in item_receipts if ir.status == ItemStatus.PUBLISHED]
        excluded_items = [
            ir for ir in item_receipts
            if ir.status in (
                ItemStatus.EXCLUDED_TAKEDOWN,
                ItemStatus.SUPERSEDED,
                ItemStatus.WITHDRAWN_TAKEDOWN,
                ItemStatus.RELEASED,
            )
        ]
        rejected_items = [ir for ir in item_receipts if ir.status == ItemStatus.REJECTED]
        excluded_articles = [
            {
                "article_id": ir.article_id,
                "version": ir.version,
                "status": ir.status,
                "decision": ir.decision,
                "reason": ir.reason,
                "change_watermark": ir.change_watermark,
            }
            for ir in excluded_items
        ]
        receipt = PublishReceipt(
            receipt_id=f"RCPT-{safe_receipt_token(batch.batch_id)}",
            batch_id=batch.batch_id,
            status=status,
            outcome=outcome,
            published=published,
            request_hash=batch.request_hash,
            segment_id=seg_id,
            generation_id=int(gen.generation_id) if gen is not None else batch.generation_id,
            parent_generation_id=int(gen.parent_generation_id) if gen is not None else None,
            committed_watermark=int(gen.takedown_watermark) if gen is not None else batch.committed_watermark,
            lock_version=int(gen.lock_version) if gen is not None else batch.lock_version,
            created_at=batch.created_at,
            completed_at=completed_at,
            attempt_count=attempt_count,
            submitted_count=batch.item_count,
            published_count=len(published_items),
            excluded_count=len(excluded_items),
            rejected_count=len(rejected_items),
            items=item_receipts,
            published_article_ids=[ir.article_id for ir in published_items],
            excluded_articles=excluded_articles,
            segment_checksums=checksum_map,
            readback=readback,
            adjudication=adjudication,
            notes=notes,
            receipt_path=receipt_path,
        )
        digest = receipt.compute_digest()
        return replace(receipt, receipt_digest=digest)

    # ------------------------------------------------------------------ helpers

    def _hook(self, hook: FaultHook | None, stage: str, context: dict[str, Any]) -> None:
        if hook is None:
            return
        hook(stage, dict(context))

    @staticmethod
    def _item_dict(item: BatchItemRecord) -> dict[str, Any]:
        return {
            "batch_id": item.batch_id,
            "item_index": item.item_index,
            "article_id": item.article_id,
            "version": item.version,
            "content_hash": item.content_hash,
            "status": item.status,
            "decision": item.decision,
            "reason": item.reason,
            "interval_reserved": item.interval_reserved,
            "fence_watermark": item.fence_watermark,
            "change_watermark": item.change_watermark,
            "change_detail": item.change_detail(),
            "updated_at": item.updated_at,
        }


def safe_receipt_token(batch_id: str) -> str:
    from news_vector_rollup.batch_publish.contracts import safe_identifier

    return safe_identifier(batch_id)
