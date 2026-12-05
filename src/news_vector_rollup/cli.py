"""Command-line interface and runtime assembly for news_vector_rollup."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

from news_vector_rollup.batch_publish.contracts import BatchPublishFailedError
from news_vector_rollup.batch_publish.service import BatchPublishService
from news_vector_rollup.breaking_stream_intake.service import BreakingStreamIntakeService
from news_vector_rollup.core.segment_db import (
    PolicyConfig,
    RollupError,
    SegmentStore,
    StaleVersionConflictError,
    load_policy,
)
from news_vector_rollup.dual_index_search.contracts import DualSearchQuery, FusionConfig
from news_vector_rollup.dual_index_search.service import DualIndexSearchService
from news_vector_rollup.quant_vector_bucket.service import QuantVectorBucketService
from news_vector_rollup.rollup_journal.service import RollupJournalService
from news_vector_rollup.segment_compactor.contracts import (
    CompactionConfig,
    DualIndexSegmentPayload,
)
from news_vector_rollup.segment_compactor.service import SegmentCompactorService
from news_vector_rollup.takedown_barrier.service import TakedownBarrierService
from news_vector_rollup.term_posting_writer.service import TermPostingWriterService


class RollupRuntime:
    """Assembles the 7 independent domain services over a shared SQLite WAL SegmentStore."""

    def __init__(
        self,
        db_path: str | Path,
        snapshot_dir: str | Path,
        policy: PolicyConfig | None = None,
        receipt_dir: str | Path | None = None,
    ) -> None:
        self.policy = policy or load_policy()
        self.db_path = Path(db_path)
        self.snapshot_dir = Path(snapshot_dir)
        self.receipt_dir = Path(receipt_dir) if receipt_dir is not None else self.db_path.parent / "receipts"
        self.store = SegmentStore(db_path=db_path, snapshot_dir=snapshot_dir)
        self.intake = BreakingStreamIntakeService(
            store=self.store,
            embedding_dim=self.policy.embedding_dim,
        )
        self.posting_writer = TermPostingWriterService(
            bm25_k1=self.policy.bm25_k1,
            bm25_b=self.policy.bm25_b,
            zscore_floor=self.policy.bm25_zscore_floor,
        )
        self.quant_bucket = QuantVectorBucketService(
            dim=self.policy.embedding_dim,
            mode=self.policy.quant_mode,
            scale_floor=self.policy.quant_scale_floor,
            preserve_zero_point=self.policy.preserve_zero_point,
        )
        self.barrier = TakedownBarrierService(store=self.store)
        self.compactor = SegmentCompactorService(
            store=self.store,
            barrier_service=self.barrier,
            posting_service=self.posting_writer,
            quant_service=self.quant_bucket,
            config=CompactionConfig(
                quant_mode=self.policy.quant_mode,
                purge_taken_down=self.policy.purge_taken_down_articles,
                bm25_k1=self.policy.bm25_k1,
                bm25_b=self.policy.bm25_b,
                cache_capacity=self.policy.cache_capacity,
            ),
        )
        self.search = DualIndexSearchService(
            store=self.store,
            barrier_service=self.barrier,
            quant_service=self.quant_bucket,
            fusion_config=FusionConfig(
                strategy=self.policy.fusion_strategy,
                rrf_k=self.policy.rrf_k,
                lexical_weight=self.policy.lexical_weight,
                vector_weight=self.policy.vector_weight,
            ),
        )
        self.journal = RollupJournalService(
            store=self.store,
            barrier_service=self.barrier,
            compactor_service=self.compactor,
        )
        # M8: resumable batch publish gateway with readable receipts and recovery.
        self.batch_publish = BatchPublishService(
            store=self.store,
            intake=self.intake,
            posting_writer=self.posting_writer,
            quant_bucket=self.quant_bucket,
            journal=self.journal,
            barrier=self.barrier,
            config=self.compactor.config,
            receipt_dir=self.receipt_dir,
        )
        # Convenience aliases for callers/tests that prefer a gateway/coordinator name.
        self.batch_publisher = self.batch_publish
        self.publish_gateway = self.batch_publish
        self.batch_coordinator = self.batch_publish
        self.publish_batch_with_receipt = self.publish_release_batch
        self.get_publish_receipt = self.read_publish_receipt

    def publish_release_batch(
        self,
        batch_id: str,
        records: list[dict[str, Any]],
        *,
        strict_conflicts: bool = False,
        fault_hook: Any | None = None,
    ) -> dict[str, Any]:
        """Submit/retry a receipt-backed batch through the M8 publish gateway."""
        receipt = self.batch_publish.publish(
            batch_id,
            records,
            strict_conflicts=strict_conflicts,
            fault_hook=fault_hook,
        )
        return receipt.to_dict()

    def read_publish_receipt(self, batch_id: str) -> dict[str, Any]:
        return self.batch_publish.get_receipt(batch_id).to_dict()

    def recover_publish_batches(self, batch_id: str | None = None) -> dict[str, Any]:
        return self.batch_publish.recover(batch_id).to_dict()

    def abort_publish_batch(self, batch_id: str, reason: str = "manual_abort") -> dict[str, Any]:
        return self.batch_publish.abort_batch(batch_id, reason=reason).to_dict()

    def publish_batch(
        self,
        records: list[dict[str, Any]],
        *,
        segment_id: str | None = None,
        strict_conflicts: bool = False,
        expected_lock_version: int | None = None,
        expected_watermark: int | None = None,
    ) -> dict[str, Any]:
        intake_result = self.intake.ingest_records(
            records,
            strict_conflicts=strict_conflicts,
            persist_windows=True,
        )
        overview = self.journal.get_overview()
        if not intake_result.accepted:
            return {
                "published": False,
                "generation_id": overview.active_generation_id,
                "lock_version": overview.lock_version,
                "takedown_watermark": overview.takedown_watermark,
                "intake": intake_result.to_summary(),
            }

        seg_id = segment_id or f"seg_delta_g{overview.active_generation_id + 1}"
        inv_seg, inv_sum = self.posting_writer.build_segment(seg_id, intake_result.accepted)
        vec_seg, vec_sum = self.quant_bucket.build_segment(seg_id, intake_result.accepted)
        payload = DualIndexSegmentPayload(
            segment_id=seg_id,
            kind="delta",
            takedown_watermark=overview.takedown_watermark,
            source_segment_ids=[seg_id],
            purged_article_ids=[],
            config_hash=self.compactor.config.config_hash(),
            inverted=inv_seg,
            vectors=vec_seg,
        )
        gen_entry = self.journal.commit_delta_segment(
            payload,
            expected_lock_version=expected_lock_version,
            expected_watermark=expected_watermark,
            summary={
                "segment_id": seg_id,
                "posting_summary": inv_sum.to_dict(),
                "quant_summary": vec_sum.to_dict(),
            },
        )
        return {
            "published": True,
            "segment_id": seg_id,
            "generation": gen_entry.to_dict(),
            "intake": intake_result.to_summary(),
            "posting_summary": inv_sum.to_dict(),
            "quant_summary": vec_sum.to_dict(),
        }

    def run_compaction(
        self,
        *,
        source_segment_ids: list[str] | None = None,
        quant_mode: str | None = None,
        expected_lock_version: int | None = None,
        expected_watermark: int | None = None,
    ) -> dict[str, Any]:
        overview = self.journal.get_overview()
        targets = source_segment_ids or overview.active_segment_ids
        cfg_override: CompactionConfig | None = None
        if quant_mode is not None and quant_mode != self.compactor.config.quant_mode:
            cfg_override = CompactionConfig(
                quant_mode=quant_mode,
                purge_taken_down=self.compactor.config.purge_taken_down,
                bm25_k1=self.compactor.config.bm25_k1,
                bm25_b=self.compactor.config.bm25_b,
                cache_capacity=self.compactor.config.cache_capacity,
            )
        outcome = self.compactor.compact_segments(
            targets,
            config_override=cfg_override,
        )
        gen_entry = self.journal.commit_compaction_rollup(
            outcome.payload,
            replaced_segment_ids=targets,
            expected_lock_version=expected_lock_version,
            expected_watermark=expected_watermark,
            summary=outcome.to_summary(),
        )
        return {
            "compaction": outcome.to_summary(),
            "generation": gen_entry.to_dict(),
            "cache_stats": self.compactor.cache_stats(),
        }


def _default_sample_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "sample_data"


def run_demo_scenario(sample_dir: Path | None = None) -> dict[str, Any]:
    """Execute end-to-end incremental publish -> takedown -> compact -> rollback workflow."""
    sdir = sample_dir or _default_sample_dir()
    with tempfile.TemporaryDirectory(prefix="news_rollup_demo_") as tmp:
        runtime = RollupRuntime(
            db_path=Path(tmp) / "demo.db",
            snapshot_dir=Path(tmp) / "snapshots",
        )
        stream_records = runtime.intake.load_jsonl_file(sdir / "breaking_news_stream.jsonl")
        takedowns = json.loads((sdir / "compliance_takedowns.json").read_text(encoding="utf-8"))["takedowns"]
        queries = json.loads((sdir / "rollback_queries.json").read_text(encoding="utf-8"))["queries"]

        pub1 = runtime.publish_batch(stream_records[:4], segment_id="seg_delta_01")
        pub2 = runtime.publish_batch(stream_records[4:], segment_id="seg_delta_02")

        q0 = DualSearchQuery.from_dict(queries[0])
        search_before_takedown = runtime.search.search(q0).to_dict()

        td_records, barrier_snap = runtime.barrier.record_takedown_batch(takedowns)
        search_after_takedown_pre_compact = runtime.search.search(q0).to_dict()

        compacted = runtime.run_compaction()
        search_after_compact = runtime.search.search(q0).to_dict()

        tech_query = DualSearchQuery.from_dict(queries[1])
        tech_search = runtime.search.search(tech_query).to_dict()

        pre_compact_gen = pub2["generation"]["generation_id"]
        rollback_receipt = runtime.journal.rollback_to_generation(pre_compact_gen).to_dict()
        search_after_rollback = runtime.search.search(q0).to_dict()

        return {
            "scenario": "demo",
            "status": "ok",
            "publishes": [pub1["segment_id"], pub2["segment_id"]],
            "takedown_events": [r.to_dict() for r in td_records],
            "barrier_watermark": barrier_snap.takedown_watermark,
            "rumor_visible_before_takedown": any(
                h["article_id"] == "news-20261204-003" for h in search_before_takedown["hits"]
            ),
            "rumor_visible_after_takedown": any(
                h["article_id"] == "news-20261204-003" for h in search_after_takedown_pre_compact["hits"]
            ),
            "compaction": compacted["compaction"],
            "search_after_compact": search_after_compact,
            "tech_search": tech_search,
            "rollback_receipt": rollback_receipt,
            "rumor_visible_after_rollback": any(
                h["article_id"] == "news-20261204-003" for h in search_after_rollback["hits"]
            ),
            "journal_overview": runtime.journal.get_overview().to_dict(),
        }


def run_degraded_scenario(sample_dir: Path | None = None) -> dict[str, Any]:
    """Execute degraded/adversarial scenario exercising all numerical and concurrency guards."""
    sdir = sample_dir or _default_sample_dir()
    with tempfile.TemporaryDirectory(prefix="news_rollup_degraded_") as tmp:
        runtime = RollupRuntime(
            db_path=Path(tmp) / "degraded.db",
            snapshot_dir=Path(tmp) / "snapshots",
        )
        data = json.loads((sdir / "degraded_anomalies.json").read_text(encoding="utf-8"))
        pub = runtime.publish_batch(data["articles"], segment_id="seg_degraded_01", strict_conflicts=False)

        # Verify TRAP-32 Welford stability on offset_metric
        snap = runtime.compactor.load_segment_payload("seg_degraded_01")
        offset_stats = snap.inverted.term_stats["offset_metric"].weight_stats.to_dict()
        zero_rec = snap.vectors.records["deg-001"].to_dict()

        # Verify TRAP-26 stale lock rejection
        stale_lock_rejected = False
        stale_error_code = ""
        try:
            runtime.barrier.verify_and_advance_lock(
                expected_lock_version=0,
                reason="stale_writer_probe",
            )
        except StaleVersionConflictError as exc:
            stale_lock_rejected = True
            stale_error_code = exc.error_code

        # Verify TRAP-54 cache hit then invalidation after takedown watermark bump + mode switch
        first_compact = runtime.compactor.compact_segments(["seg_degraded_01"])
        cached_compact = runtime.compactor.compact_segments(["seg_degraded_01"])
        runtime.barrier.record_takedown("deg-002", reason="anomaly_quarantine", severity="P1")
        post_takedown_compact = runtime.compactor.compact_segments(
            ["seg_degraded_01"],
            config_override=CompactionConfig(quant_mode="symmetric"),
        )

        # Verify TRAP-43 empty-relevant safe evaluation
        empty_q = DualSearchQuery.from_dict(data["empty_relevant_query"])
        empty_eval_response = runtime.search.search(empty_q).to_dict()

        return {
            "scenario": "degraded",
            "status": "ok",
            "interval_conflicts_caught": pub["intake"]["conflict_count"],
            "welford_offset_metric_stats": offset_stats,
            "zero_vector_quant_record": zero_rec,
            "stale_lock_rejected": stale_lock_rejected,
            "stale_error_code": stale_error_code,
            "compaction_cache_lifecycle": {
                "first_cache_hit": first_compact.cache_hit,
                "second_cache_hit": cached_compact.cache_hit,
                "post_watermark_cache_hit": post_takedown_compact.cache_hit,
                "invalidated_entries": post_takedown_compact.invalidated_entries,
                "purged_articles": post_takedown_compact.purged_article_ids,
                "quant_mode_after_switch": post_takedown_compact.payload.vectors.mode,
            },
            "empty_relevant_search": empty_eval_response,
        }


def _batch_article(
    article_id: str,
    title: str,
    body: str,
    embedding: list[float],
    *,
    version: int = 1,
    ts: float = 1764820000.0,
    effective_from: float | None = None,
    effective_to: float | None = None,
    channel: str = "breaking",
    hot_score: float = 90.0,
) -> dict[str, Any]:
    return {
        "article_id": article_id,
        "version": version,
        "title": title,
        "body": body,
        "channel": channel,
        "publish_ts": ts,
        "effective_from": ts if effective_from is None else effective_from,
        "effective_to": ts + 86400.0 if effective_to is None else effective_to,
        "hot_score": hot_score,
        "embedding": embedding,
    }


def run_batch_recovery_scenario() -> dict[str, Any]:
    """Exercise the M8 batch publish gateway: receipt read-back, failure retry idempotency,
    late takedown watermark fencing, failure-window version/takedown adjudication, and
    ownership-safe interval rollback."""
    with tempfile.TemporaryDirectory(prefix="news_batch_recovery_") as tmp:
        root = Path(tmp)
        runtime = RollupRuntime(
            db_path=root / "batch_recovery.db",
            snapshot_dir=root / "snapshots",
            receipt_dir=root / "receipts",
        )
        svc = runtime.batch_publish
        stages: list[str] = []

        def recording_hook(stage: str, ctx: dict[str, Any]) -> None:
            stages.append(f"{ctx.get('batch_id')}:{stage}")

        # ---- Scenario A: build failure -> same batch retry fills gaps, no dup segment/gen
        art_a1 = _batch_article(
            "br-a-001",
            "央行公开市场操作净投放呵护流动性",
            "央行通过逆回购与中期借贷便利工具保持银行体系流动性合理充裕，市场资金面平稳。",
            [0.82, 0.41, -0.15, 0.28, 0.0, 0.64, -0.22, 0.35],
            channel="finance",
        )
        art_a2 = _batch_article(
            "br-a-002",
            "新能源汽车月度销量再创历史新高",
            "行业协会数据显示新能源汽车渗透率持续提升，产业链上下游排产饱满。",
            [0.71, 0.49, -0.18, 0.22, 0.08, 0.57, -0.14, 0.30],
            channel="auto",
        )
        fail_a = {"fired": False}

        def hook_a(stage: str, ctx: dict[str, Any]) -> None:
            recording_hook(stage, ctx)
            if stage == "after_build" and not fail_a["fired"]:
                fail_a["fired"] = True
                raise RuntimeError("injected dual-index build failure (scenario A)")

        first_error_code = ""
        try:
            svc.publish("BATCH-RECOVER-A", [art_a1, art_a2], fault_hook=hook_a)
        except BatchPublishFailedError as exc:
            first_error_code = exc.error_code
        status_a_failed = svc.get_batch_status("BATCH-RECOVER-A")["batch"]["status"] == "failed"

        receipt_a = svc.publish("BATCH-RECOVER-A", [art_a1, art_a2])
        receipt_a_readback = svc.get_receipt("BATCH-RECOVER-A")
        a_seg_id = receipt_a.segment_id or ""
        a_payload = runtime.store.read_snapshot(a_seg_id)
        a_generation_count = sum(
            1 for g in runtime.journal.get_overview().generations
            if isinstance(g.summary, dict) and g.summary.get("batch_id") == "BATCH-RECOVER-A"
        )
        a_search = runtime.search.search(
            DualSearchQuery(
                query_text="央行 公开市场 净投放 流动性",
                query_vector=art_a1["embedding"],
                top_k=5,
            ),
            segment_ids=[a_seg_id],
        )
        a_search_ids = [h.article_id for h in a_search.hits]

        # ---- Scenario B: late takedown races commit -> CAS fence re-adjudicates and filters
        art_b_ok = _batch_article(
            "br-b-ok",
            "交易所优化收盘交易机制提升定价效率",
            "交易所发布收盘交易机制优化安排，扩大收盘价形成机制覆盖范围。",
            [0.66, 0.55, 0.12, -0.21, 0.04, 0.48, 0.18, -0.29],
            channel="finance",
        )
        art_b_bad = _batch_article(
            "br-b-bad",
            "突发传闻某券商系统故障无法交易（待核实）",
            "社交平台流传某券商交易系统故障截图，公司尚未回应，监管已关注。",
            [0.79, 0.43, -0.13, 0.25, 0.01, 0.61, -0.19, 0.32],
            channel="finance",
            hot_score=99.0,
        )
        td_b = {"fired": False}

        def hook_b(stage: str, ctx: dict[str, Any]) -> None:
            recording_hook(stage, ctx)
            if stage == "before_commit" and not td_b["fired"]:
                td_b["fired"] = True
                runtime.barrier.record_takedown(
                    "br-b-bad",
                    reason="late_takedown_during_batch_publish",
                    operator_id="scenario-compliance",
                    severity="P0",
                )

        receipt_b = svc.publish("BATCH-TAKEDOWN-B", [art_b_ok, art_b_bad], fault_hook=hook_b)
        b_payload = runtime.store.read_snapshot(receipt_b.segment_id or "")
        b_generation_count = sum(
            1 for g in runtime.journal.get_overview().generations
            if isinstance(g.summary, dict) and g.summary.get("batch_id") == "BATCH-TAKEDOWN-B"
        )
        b_search = runtime.search.search(
            DualSearchQuery(
                query_text="券商 系统 故障 传闻 交易",
                query_vector=art_b_bad["embedding"],
                top_k=5,
            )
        )
        b_search_ids = [h.article_id for h in b_search.hits]

        # ---- Scenario C: failure window brings takedown + new version -> recover adjudicates
        art_c_keep = _batch_article(
            "br-c-keep",
            "港口集装箱吞吐量同比增长百分之八",
            "沿海主要港口集装箱吞吐量稳步增长，外贸航线运力保持充足。",
            [0.58, 0.62, 0.08, 0.19, -0.05, 0.51, 0.24, 0.11],
            channel="macro",
        )
        art_c_td = _batch_article(
            "br-c-td",
            "网传某港口拥堵停运（未经证实）",
            "网络传言某港口因天气原因全面拥堵，港口集团称作业正常。",
            [0.74, 0.47, -0.09, 0.31, 0.02, 0.58, -0.16, 0.27],
            channel="macro",
        )
        art_c_ver_v1 = _batch_article(
            "br-c-ver",
            "某品牌折叠屏手机初代发布",
            "品牌发布初代折叠屏手机，采用内折方案，售价万元以上。",
            [0.69, 0.52, -0.07, 0.26, 0.03, 0.55, -0.12, 0.24],
            channel="tech",
            ts=1764820000.0,
            effective_from=1764820000.0,
            effective_to=1764906400.0,
        )
        fail_c = {"fired": False}

        def hook_c(stage: str, ctx: dict[str, Any]) -> None:
            recording_hook(stage, ctx)
            if stage == "after_build" and not fail_c["fired"]:
                fail_c["fired"] = True
                raise RuntimeError("injected failure during window-C build")

        c_first_error_code = ""
        try:
            svc.publish(
                "BATCH-WINDOW-C",
                [art_c_keep, art_c_td, art_c_ver_v1],
                fault_hook=hook_c,
            )
        except BatchPublishFailedError as exc:
            c_first_error_code = exc.error_code

        # Changes during the failure window: late takedown + a new version via another batch.
        runtime.barrier.record_takedown(
            "br-c-td",
            reason="takedown_arrived_during_failure_window",
            operator_id="scenario-compliance",
            severity="P0",
        )
        art_c_ver_v2 = _batch_article(
            "br-c-ver",
            "某品牌折叠屏手机二代正式发布 续航与折痕大幅改善",
            "二代折叠屏搭载新一代铰链与大容量电池，售价下调，老用户可享换机补贴。",
            [0.72, 0.55, -0.11, 0.29, 0.06, 0.59, -0.18, 0.28],
            version=2,
            channel="tech",
            ts=1765000000.0,
            effective_from=1765000000.0,
            effective_to=1765086400.0,
            hot_score=97.0,
        )
        other_v2 = runtime.publish_batch([art_c_ver_v2], segment_id="seg_other_c_ver_v2")

        recovery_report = svc.recover()
        receipt_c = svc.get_receipt("BATCH-WINDOW-C")
        c_payload = runtime.store.read_snapshot(receipt_c.segment_id or "")
        c_item_by_id = {it["article_id"]: it for it in receipt_c.to_dict()["items"]}
        c_generation_count = sum(
            1 for g in runtime.journal.get_overview().generations
            if isinstance(g.summary, dict) and g.summary.get("batch_id") == "BATCH-WINDOW-C"
        )
        v2_payload = runtime.store.read_snapshot("seg_other_c_ver_v2")
        c_ver_search = runtime.search.search(
            DualSearchQuery(
                query_text="折叠屏 二代 铰链 续航",
                query_vector=art_c_ver_v2["embedding"],
                top_k=5,
            )
        )

        # ---- Scenario D: conditional rollback must not refund another batch's interval
        art_d_shared = _batch_article(
            "br-d-shared",
            "跨批次共享生效区间的稿件",
            "同一稿件版本被失败批次登记、又被后续批次以相同内容重试占用。",
            [0.63, 0.58, 0.05, -0.17, 0.09, 0.52, 0.21, -0.24],
            channel="breaking",
        )
        fail_d1 = {"fired": False}

        def hook_d1(stage: str, ctx: dict[str, Any]) -> None:
            recording_hook(stage, ctx)
            if stage == "after_build" and not fail_d1["fired"]:
                fail_d1["fired"] = True
                raise RuntimeError("injected failure for abort-D1")

        try:
            svc.publish("BATCH-ABORT-D1", [art_d_shared], fault_hook=hook_d1)
        except BatchPublishFailedError:
            pass
        receipt_d2 = svc.publish("BATCH-SHARED-D2", [art_d_shared])
        shared_rows_before = svc.registry.list_latest_interval_rows("br-d-shared")
        abort_d1 = svc.abort_batch("BATCH-ABORT-D1", reason="scenario_conditional_rollback")
        shared_rows_after = svc.registry.list_latest_interval_rows("br-d-shared")
        receipt_d2_readback = svc.get_receipt("BATCH-SHARED-D2")

        art_d_solo = _batch_article(
            "br-d-solo",
            "仅属于待回滚批次的稿件",
            "该区间没有任何其他批次引用，回滚登记时应被精确释放。",
            [0.61, 0.60, 0.02, -0.15, 0.07, 0.50, 0.19, -0.22],
            channel="breaking",
        )
        fail_d3 = {"fired": False}

        def hook_d3(stage: str, ctx: dict[str, Any]) -> None:
            recording_hook(stage, ctx)
            if stage == "after_build" and not fail_d3["fired"]:
                fail_d3["fired"] = True
                raise RuntimeError("injected failure for abort-D3")

        try:
            svc.publish("BATCH-ABORT-D3", [art_d_solo], fault_hook=hook_d3)
        except BatchPublishFailedError:
            pass
        abort_d3 = svc.abort_batch("BATCH-ABORT-D3", reason="scenario_ownership_free_release")
        solo_rows_after = svc.registry.list_latest_interval_rows("br-d-solo")
        abort_d3_readback = svc.get_receipt("BATCH-ABORT-D3")

        # ---- Global read-back / idempotency checks
        receipt_a_file = (root / "receipts" / "BATCH-RECOVER-A.receipt.json").is_file()
        digest_checks = {
            bid: svc.get_receipt(bid).verify_digest()
            for bid in [
                "BATCH-RECOVER-A", "BATCH-TAKEDOWN-B", "BATCH-WINDOW-C",
                "BATCH-SHARED-D2", "BATCH-ABORT-D1", "BATCH-ABORT-D3",
            ]
        }
        batch_generation_counts = {
            bid: sum(
                1 for g in runtime.journal.get_overview().generations
                if isinstance(g.summary, dict) and g.summary.get("batch_id") == bid
            )
            for bid in [
                "BATCH-RECOVER-A", "BATCH-TAKEDOWN-B", "BATCH-WINDOW-C",
                "BATCH-SHARED-D2",
            ]
        }

        flags = {
            "status": "ok",
            "scenario": "batch_publish_recovery",
            "build_failure_structured": first_error_code == "BATCH_PUBLISH_FAILED",
            "failed_batch_state_persisted": status_a_failed,
            "receipt_a_published_two": receipt_a.published_count == 2,
            "receipt_a_digest_verified": receipt_a_readback.verify_digest(),
            "receipt_a_file_readable": receipt_a_file,
            "receipt_a_readback_verified": bool(receipt_a.readback.get("verified")),
            "retry_a_single_generation": a_generation_count == 1,
            "retry_a_searchable": "br-a-001" in a_search_ids,
            "takedown_cas_fence_retry": any("fence_retry" in s for s in stages),
            "late_takedown_excluded_in_receipt": any(
                it.article_id == "br-b-bad" and it.status == "excluded_takedown"
                for it in receipt_b.items
            ),
            "late_takedown_filtered_out_of_segment": (
                "br-b-bad" not in (b_payload.get("inverted") or {}).get("doc_versions", {})
                and "br-b-bad" not in (b_payload.get("vectors") or {}).get("records", {})
            ),
            "late_takedown_not_in_search": "br-b-bad" not in b_search_ids,
            "batch_b_single_generation": b_generation_count == 1,
            "window_c_first_failure_caught": c_first_error_code == "BATCH_PUBLISH_FAILED",
            "recovery_report_recovered_c": any(
                o.batch_id == "BATCH-WINDOW-C" and o.result == "published"
                for o in recovery_report.outcomes
            ),
            "window_c_keep_published": receipt_c.published_article_ids == ["br-c-keep"],
            "window_c_takedown_adjudicated": (
                c_item_by_id.get("br-c-td", {}).get("status") == "excluded_takedown"
            ),
            "window_c_version_superseded": (
                c_item_by_id.get("br-c-ver", {}).get("status") == "superseded"
            ),
            "window_c_stale_version_absent_from_segment": (
                "br-c-ver" not in (c_payload.get("inverted") or {}).get("doc_versions", {})
                and "br-c-td" not in (c_payload.get("inverted") or {}).get("doc_versions", {})
            ),
            "window_c_single_generation": c_generation_count == 1,
            "new_version_v2_indexed_by_other_batch": (
                (v2_payload.get("inverted") or {}).get("doc_versions", {}).get("br-c-ver") == 2
                and (v2_payload.get("vectors") or {}).get("records", {}).get("br-c-ver", {}).get("version") == 2
            ),
            "new_version_v2_searchable": "br-c-ver" in [h.article_id for h in c_ver_search.hits],
            "shared_interval_retained_for_other_batch": any(
                int(r["version"]) == 1 and r["article_id"] == "br-d-shared"
                for r in shared_rows_after
            ) and len(shared_rows_before) == 1,
            "shared_batch_d2_receipt_ok": receipt_d2_readback.published_count == 1
            and receipt_d2_readback.verify_digest(),
            "solo_interval_released_on_abort": len(solo_rows_after) == 0,
            "abort_receipt_readable": abort_d3_readback.status == "aborted"
            and abort_d3_readback.verify_digest(),
            "all_receipt_digests_valid": all(digest_checks.values()),
            "each_published_batch_single_generation": all(v == 1 for v in batch_generation_counts.values()),
        }

        return {
            **flags,
            "receipt_a": receipt_a.to_dict(),
            "receipt_b": receipt_b.to_dict(),
            "receipt_c": receipt_c.to_dict(),
            "recovery_report": recovery_report.to_dict(),
            "abort_d1": abort_d1.to_dict(),
            "abort_d3": abort_d3.to_dict(),
            "generation_counts_by_batch": batch_generation_counts,
            "scenario_stage_trace": stages,
        }


def _runtime_from_args(args: argparse.Namespace) -> RollupRuntime:
    db_path = args.db or os.environ.get("ROLLUP_DB_PATH", "/tmp/news_vector_rollup.db")
    snap_dir = args.snapshots or os.environ.get("ROLLUP_SNAPSHOT_DIR", "/tmp/news_vector_snapshots")
    receipt_dir = getattr(args, "receipts", None) or os.environ.get("ROLLUP_RECEIPT_DIR")
    return RollupRuntime(db_path=db_path, snapshot_dir=snap_dir, receipt_dir=receipt_dir)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="news-vector-rollup",
        description="Near-realtime dual-index incremental publishing, compliance takedown, and rollback CLI.",
    )
    parser.add_argument("--db", help="Path to SQLite WAL state database")
    parser.add_argument("--snapshots", help="Directory for atomic JSON segment snapshots")
    parser.add_argument("--receipts", help="Directory for atomic batch publish receipts")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run normal end-to-end ingest, takedown, compact, and rollback demo")
    sub.add_parser("degraded", help="Run degraded anomaly verification scenario")
    sub.add_parser(
        "batch-demo",
        help="Run M8 batch publish gateway scenario: receipt, retry recovery, late takedown fence, failure-window adjudication",
    )

    p_pub = sub.add_parser(
        "publish-batch",
        help="Publish one idempotent batch through the receipt-backed breaking-news entry",
    )
    p_pub.add_argument("--batch-id", required=True, help="Client batch idempotency key")
    p_pub.add_argument("--input", required=True, help="Path to JSON ({articles:[...]}) or JSONL articles file")
    p_pub.add_argument("--strict-conflicts", action="store_true")

    p_rcpt = sub.add_parser("receipt", help="Read back a publish receipt by batch id")
    p_rcpt.add_argument("--batch-id", required=True)

    p_rec = sub.add_parser("recover", help="Recover/resume non-terminal publish batches")
    p_rec.add_argument("--batch-id", help="Only recover this batch id")

    p_abort = sub.add_parser("abort-batch", help="Safely roll back a non-terminal batch registration")
    p_abort.add_argument("--batch-id", required=True)
    p_abort.add_argument("--reason", default="cli_abort")

    p_ingest = sub.add_parser("ingest", help="Ingest breaking news JSON/JSONL file as a delta segment")
    p_ingest.add_argument("--input", required=True, help="Path to JSON or JSONL articles file")
    p_ingest.add_argument("--segment-id", help="Optional explicit segment ID")
    p_ingest.add_argument("--strict-conflicts", action="store_true")
    p_ingest.add_argument("--expected-lock-version", type=int)

    p_td = sub.add_parser("takedown", help="Record an immediate compliance takedown")
    p_td.add_argument("--article-id", required=True)
    p_td.add_argument("--reason", default="policy_violation")
    p_td.add_argument("--operator-id", default="cli-operator")
    p_td.add_argument("--severity", default="P0")

    p_cmp = sub.add_parser("compact", help="Compact active segments and purge taken-down articles")
    p_cmp.add_argument("--quant-mode", choices=["asymmetric", "symmetric"])
    p_cmp.add_argument("--expected-lock-version", type=int)

    p_rb = sub.add_parser("rollback", help="Roll back active pointer to a target generation")
    p_rb.add_argument("--generation-id", type=int, required=True)
    p_rb.add_argument("--sanitize", action="store_true")
    p_rb.add_argument("--expected-lock-version", type=int)

    p_q = sub.add_parser("query", help="Execute hybrid BM25 + INT8 cosine search")
    p_q.add_argument("--text", default="")
    p_q.add_argument("--vector", help="JSON float list for query embedding")
    p_q.add_argument("--top-k", type=int, default=5)
    p_q.add_argument("--relevant", help="Comma-separated relevant article IDs for evaluation")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            result = run_demo_scenario()
        elif args.command == "degraded":
            result = run_degraded_scenario()
        elif args.command == "batch-demo":
            result = run_batch_recovery_scenario()
        elif args.command == "publish-batch":
            runtime = _runtime_from_args(args)
            input_path = Path(args.input)
            raw_text = input_path.read_text(encoding="utf-8").strip()
            if raw_text.startswith("[") or raw_text.startswith("{"):
                parsed = json.loads(raw_text)
                records = parsed if isinstance(parsed, list) else parsed.get("articles", [parsed])
            else:
                records = runtime.intake.load_jsonl_file(input_path)
            receipt = runtime.batch_publish.publish(
                args.batch_id,
                records,
                strict_conflicts=args.strict_conflicts,
            )
            result = receipt.to_dict()
        elif args.command == "receipt":
            runtime = _runtime_from_args(args)
            result = runtime.batch_publish.get_receipt(args.batch_id).to_dict()
        elif args.command == "recover":
            runtime = _runtime_from_args(args)
            result = runtime.recover_publish_batches(args.batch_id)
        elif args.command == "abort-batch":
            runtime = _runtime_from_args(args)
            result = runtime.abort_publish_batch(args.batch_id, reason=args.reason)
        elif args.command == "ingest":
            runtime = _runtime_from_args(args)
            input_path = Path(args.input)
            raw_text = input_path.read_text(encoding="utf-8").strip()
            if raw_text.startswith("[") or raw_text.startswith("{"):
                parsed = json.loads(raw_text)
                records = parsed if isinstance(parsed, list) else parsed.get("articles", [parsed])
            else:
                records = runtime.intake.load_jsonl_file(input_path)
            result = runtime.publish_batch(
                records,
                segment_id=args.segment_id,
                strict_conflicts=args.strict_conflicts,
                expected_lock_version=args.expected_lock_version,
            )
        elif args.command == "takedown":
            runtime = _runtime_from_args(args)
            rec, snap = runtime.barrier.record_takedown(
                article_id=args.article_id,
                reason=args.reason,
                operator_id=args.operator_id,
                severity=args.severity,
            )
            result = {"record": rec.to_dict(), "barrier": snap.to_dict()}
        elif args.command == "compact":
            runtime = _runtime_from_args(args)
            result = runtime.run_compaction(
                quant_mode=args.quant_mode,
                expected_lock_version=args.expected_lock_version,
            )
        elif args.command == "rollback":
            runtime = _runtime_from_args(args)
            receipt = runtime.journal.rollback_to_generation(
                args.generation_id,
                expected_lock_version=args.expected_lock_version,
                sanitize_with_compaction=args.sanitize,
            )
            result = receipt.to_dict()
        elif args.command == "query":
            runtime = _runtime_from_args(args)
            qvec = json.loads(args.vector) if args.vector else None
            rel = [x.strip() for x in args.relevant.split(",") if x.strip()] if args.relevant is not None else None
            query = DualSearchQuery(
                query_text=args.text,
                query_vector=qvec,
                top_k=args.top_k,
                relevant_article_ids=rel,
            )
            result = runtime.search.search(query).to_dict()
        else:
            parser.error(f"Unknown command: {args.command}")
            return 2
    except RollupError as exc:
        print(json.dumps(exc.to_dict(), ensure_ascii=False, indent=2), file=sys.stderr)
        return 1

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
