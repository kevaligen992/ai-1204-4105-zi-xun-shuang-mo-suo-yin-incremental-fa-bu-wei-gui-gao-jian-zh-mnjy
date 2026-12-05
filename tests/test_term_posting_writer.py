"""Unit tests for M2 term_posting_writer (including TRAP-32 Welford variance stability)."""

from __future__ import annotations

import math
import unittest

from news_vector_rollup.breaking_stream_intake.contracts import NormalizedArticle
from news_vector_rollup.core.segment_db import ValidationError
from news_vector_rollup.term_posting_writer import TermPostingWriterService


def _article(
    article_id: str,
    tokens: list[str],
    version: int = 1,
    term_boosts: dict[str, float] | None = None,
) -> NormalizedArticle:
    return NormalizedArticle(
        article_id=article_id,
        version=version,
        title=f"title-{article_id}",
        body="body",
        channel="finance",
        publish_ts=1764820000.0,
        effective_from=1764820000.0,
        effective_to=1764906400.0,
        tokens=tokens,
        embedding=[0.1] * 8,
        hot_score=80.0,
        content_hash=f"hash-{article_id}-v{version}",
        term_boosts=term_boosts or {},
    )


class TestTermPostingWriter(unittest.TestCase):
    def setUp(self) -> None:
        self.service = TermPostingWriterService(bm25_k1=1.4, bm25_b=0.72, zscore_floor=1e-9)

    def test_build_inverted_segment_and_summary(self) -> None:
        articles = [
            _article("a1", ["央行", "降准", "银行", "流动性"]),
            _article("a2", ["银行", "券商", "成交额"]),
            _article("a3", ["算力", "芯片", "量化"]),
        ]
        seg, summary = self.service.build_segment("seg-01", articles)
        self.assertEqual(seg.doc_count, 3)
        self.assertEqual(summary.doc_count, 3)
        self.assertGreater(summary.unique_terms, 0)
        self.assertEqual(seg.term_stats["银行"].df, 2)
        self.assertGreater(seg.term_stats["降准"].idf, seg.term_stats["银行"].idf)

    def test_trap32_welford_variance_stable_under_huge_constant_offset(self) -> None:
        """TRAP-32: Welford variance must avoid catastrophic cancellation on 1e9 + delta."""
        offset = 1_000_000_000.0
        values = [offset + 1.0, offset + 2.0, offset + 3.0]
        zscores, snap = self.service.normalize_weight_series(values)
        self.assertAlmostEqual(snap.variance, 2.0 / 3.0, places=6)
        self.assertAlmostEqual(snap.stddev, math.sqrt(2.0 / 3.0), places=6)
        self.assertAlmostEqual(zscores[1], 0.0, places=6)
        self.assertAlmostEqual(zscores[0], -zscores[2], places=6)

        articles = [
            _article("huge-1", ["offset_term"], term_boosts={"offset_term": offset + 1.0}),
            _article("huge-2", ["offset_term"], term_boosts={"offset_term": offset + 3.0}),
        ]
        seg, _ = self.service.build_segment("seg-offset", articles)
        stats = seg.term_stats["offset_term"].weight_stats
        self.assertGreater(stats.variance, 0.5)
        self.assertTrue(all(math.isfinite(e.zscore_weight) for e in seg.postings["offset_term"]))

    def test_trap32_constant_tf_vector_yields_zero_zscores_without_nan(self) -> None:
        """TRAP-32: Zero-variance constant weight series must degrade cleanly to 0.0 z-scores."""
        zscores, snap = self.service.normalize_weight_series([5.0, 5.0, 5.0, 5.0])
        self.assertEqual(snap.variance, 0.0)
        self.assertEqual(zscores, [0.0, 0.0, 0.0, 0.0])

    def test_merge_segments_excludes_taken_down_and_prefers_latest_version(self) -> None:
        seg1, _ = self.service.build_segment(
            "s1",
            [
                _article("d1", ["房贷", "传闻"], version=1),
                _article("d2", ["降准", "银行"], version=1),
            ],
        )
        seg2, _ = self.service.build_segment(
            "s2",
            [
                _article("d2", ["降准", "银行", "辟谣"], version=2),
                _article("d3", ["台风", "预警"], version=1),
            ],
        )
        merged, summary = self.service.merge_segments(
            "s-merged", [seg1, seg2], excluded_article_ids={"d1"}
        )
        self.assertEqual(merged.doc_count, 2)
        self.assertNotIn("d1", merged.doc_versions)
        self.assertNotIn("传闻", merged.postings)
        self.assertEqual(merged.doc_versions["d2"], 2)
        self.assertEqual(summary.doc_count, 2)

    def test_snapshot_roundtrip_serialization(self) -> None:
        seg, _ = self.service.build_segment("s-rt", [_article("d1", ["量化", "检索"])])
        raw = seg.to_dict()
        restored = self.service.from_snapshot_dict(raw)
        self.assertEqual(restored.segment_id, "s-rt")
        self.assertEqual(restored.doc_count, 1)
        self.assertEqual(restored.term_stats["量化"].df, 1)

    def test_invalid_bm25_hyperparameters_raise_validation_error(self) -> None:
        with self.assertRaises(ValidationError):
            TermPostingWriterService(bm25_k1=-0.5)
        with self.assertRaises(ValidationError):
            TermPostingWriterService(bm25_b=1.5)


if __name__ == "__main__":
    unittest.main()
