"""Unit tests for M5 segment_compactor (including TRAP-54 watermark/config cache invalidation)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from news_vector_rollup.breaking_stream_intake.contracts import NormalizedArticle
from news_vector_rollup.core.segment_db import SegmentStore, ValidationError
from news_vector_rollup.quant_vector_bucket import QuantVectorBucketService
from news_vector_rollup.segment_compactor import (
    CompactionConfig,
    DualIndexSegmentPayload,
    SegmentCompactorService,
)
from news_vector_rollup.takedown_barrier import TakedownBarrierService
from news_vector_rollup.term_posting_writer import TermPostingWriterService


def _mk_article(article_id: str, tokens: list[str], embedding: list[float], version: int = 1) -> NormalizedArticle:
    return NormalizedArticle(
        article_id=article_id,
        version=version,
        title=f"News {article_id}",
        body="body",
        channel="finance",
        publish_ts=1764820000.0,
        effective_from=1764820000.0,
        effective_to=1764906400.0,
        tokens=tokens,
        embedding=embedding,
        hot_score=90.0,
        content_hash=f"ch-{article_id}-v{version}",
    )


class TestSegmentCompactor(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.store = SegmentStore(root / "compact.db", root / "snaps")
        self.barrier = TakedownBarrierService(self.store)
        self.posting = TermPostingWriterService()
        self.quant = QuantVectorBucketService(dim=8, mode="asymmetric")
        self.compactor = SegmentCompactorService(
            store=self.store,
            barrier_service=self.barrier,
            posting_service=self.posting,
            quant_service=self.quant,
            config=CompactionConfig(quant_mode="asymmetric", purge_taken_down=True),
        )
        self._register_delta(
            "delta-1",
            [
                _mk_article("a1", ["央行", "降准"], [0.8, 0.2, -0.1, 0.3, 0.0, 0.5, -0.2, 0.1]),
                _mk_article("a2", ["传闻", "房贷"], [0.7, 0.3, -0.2, 0.2, 0.0, 0.4, -0.1, 0.2]),
            ],
        )
        self._register_delta(
            "delta-2",
            [
                _mk_article("a3", ["算力", "芯片"], [-0.3, 0.8, 0.6, -0.1, 0.5, 0.0, 0.4, -0.2]),
            ],
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _register_delta(self, seg_id: str, articles: list[NormalizedArticle]) -> None:
        inv, _ = self.posting.build_segment(seg_id, articles)
        vec, _ = self.quant.build_segment(seg_id, articles)
        payload = DualIndexSegmentPayload(
            segment_id=seg_id,
            kind="delta",
            takedown_watermark=0,
            source_segment_ids=[seg_id],
            purged_article_ids=[],
            config_hash=self.compactor.config.config_hash(),
            inverted=inv,
            vectors=vec,
        )
        self.store.register_segment(
            segment_id=seg_id,
            kind="delta",
            status="active",
            generation_id=1,
            takedown_watermark=0,
            doc_count=inv.doc_count,
            config_hash=payload.config_hash,
            payload=payload.to_dict(),
        )

    def test_compact_merges_segments_and_physically_purges_taken_down(self) -> None:
        self.barrier.record_takedown("a2", reason="confirmed_rumor")
        out = self.compactor.compact_segments(["delta-1", "delta-2"])
        self.assertEqual(out.kept_doc_count, 2)
        self.assertEqual(out.purged_article_ids, ["a2"])
        self.assertNotIn("a2", out.payload.inverted.doc_versions)
        self.assertNotIn("a2", out.payload.vectors.records)
        self.assertNotIn("传闻", out.payload.inverted.postings)

    def test_compact_cache_hits_when_watermark_and_config_unchanged(self) -> None:
        first = self.compactor.compact_segments(["delta-1", "delta-2"])
        second = self.compactor.compact_segments(["delta-1", "delta-2"])
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)
        self.assertEqual(self.compactor.cache_stats()["hits"], 1)

    def test_trap54_takedown_watermark_advance_invalidates_stale_compacted_cache(self) -> None:
        """TRAP-54: Advancing takedown watermark must evict stale compacted cache entries."""
        first = self.compactor.compact_segments(["delta-1", "delta-2"])
        self.assertEqual(first.kept_doc_count, 3)

        self.barrier.record_takedown("a2", reason="late_takedown")
        second = self.compactor.compact_segments(["delta-1", "delta-2"])
        self.assertFalse(second.cache_hit)
        self.assertGreaterEqual(second.invalidated_entries, 1)
        self.assertEqual(second.kept_doc_count, 2)
        self.assertEqual(second.purged_article_ids, ["a2"])

    def test_trap54_config_quant_mode_change_invalidates_compacted_cache(self) -> None:
        """TRAP-54: Changing quantization mode or BM25 config must invalidate compacted cache."""
        first = self.compactor.compact_segments(["delta-1"])
        self.assertEqual(first.payload.vectors.mode, "asymmetric")

        evicted = self.compactor.update_config(CompactionConfig(quant_mode="symmetric"))
        self.assertEqual(evicted, 1)

        second = self.compactor.compact_segments(["delta-1"])
        self.assertFalse(second.cache_hit)
        self.assertEqual(second.payload.vectors.mode, "symmetric")

    def test_deduplicates_duplicate_source_segment_ids_in_request(self) -> None:
        out = self.compactor.compact_segments(["delta-1", "delta-1", "delta-2"])
        self.assertEqual(out.source_segment_ids, ["delta-1", "delta-2"])
        self.assertEqual(out.kept_doc_count, 3)

    def test_empty_source_segment_list_raises_validation_error(self) -> None:
        with self.assertRaises(ValidationError):
            self.compactor.compact_segments([])


if __name__ == "__main__":
    unittest.main()
