"""Command-line interface and runtime assembly for news_vector_rollup."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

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
    ) -> None:
        self.policy = policy or load_policy()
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


def _runtime_from_args(args: argparse.Namespace) -> RollupRuntime:
    db_path = args.db or os.environ.get("ROLLUP_DB_PATH", "/tmp/news_vector_rollup.db")
    snap_dir = args.snapshots or os.environ.get("ROLLUP_SNAPSHOT_DIR", "/tmp/news_vector_snapshots")
    return RollupRuntime(db_path=db_path, snapshot_dir=snap_dir)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="news-vector-rollup",
        description="Near-realtime dual-index incremental publishing, compliance takedown, and rollback CLI.",
    )
    parser.add_argument("--db", help="Path to SQLite WAL state database")
    parser.add_argument("--snapshots", help="Directory for atomic JSON segment snapshots")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run normal end-to-end ingest, takedown, compact, and rollback demo")
    sub.add_parser("degraded", help="Run degraded anomaly verification scenario")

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
