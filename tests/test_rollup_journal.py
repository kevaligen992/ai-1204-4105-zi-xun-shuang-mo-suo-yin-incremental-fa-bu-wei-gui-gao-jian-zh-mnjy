"""Unit tests for M7 rollup_journal (SQLite WAL generation ledger & compliance rollback)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from news_vector_rollup.breaking_stream_intake.contracts import NormalizedArticle
from news_vector_rollup.core.segment_db import (
    SegmentNotFoundError,
    SegmentStore,
    StaleVersionConflictError,
)
from news_vector_rollup.quant_vector_bucket import QuantVectorBucketService
from news_vector_rollup.rollup_journal import RollupJournalService
from news_vector_rollup.segment_compactor import (
    CompactionConfig,
    DualIndexSegmentPayload,
    SegmentCompactorService,
)
from news_vector_rollup.takedown_barrier import TakedownBarrierService
from news_vector_rollup.term_posting_writer import TermPostingWriterService


def _art(article_id: str, tokens: list[str], embedding: list[float]) -> NormalizedArticle:
    return NormalizedArticle(
        article_id=article_id,
        version=1,
        title=f"Title {article_id}",
        body="body",
        channel="breaking",
        publish_ts=1764820000.0,
        effective_from=1764820000.0,
        effective_to=1764906400.0,
        tokens=tokens,
        embedding=embedding,
        hot_score=85.0,
        content_hash=f"h-{article_id}",
    )


class TestRollupJournal(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.store = SegmentStore(root / "journal.db", root / "snaps")
        self.barrier = TakedownBarrierService(self.store)
        self.posting = TermPostingWriterService()
        self.quant = QuantVectorBucketService(dim=8, mode="asymmetric")
        self.compactor = SegmentCompactorService(
            store=self.store,
            barrier_service=self.barrier,
            posting_service=self.posting,
            quant_service=self.quant,
            config=CompactionConfig(),
        )
        self.journal = RollupJournalService(
            store=self.store,
            barrier_service=self.barrier,
            compactor_service=self.compactor,
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _make_payload(self, seg_id: str, articles: list[NormalizedArticle]) -> DualIndexSegmentPayload:
        inv, _ = self.posting.build_segment(seg_id, articles)
        vec, _ = self.quant.build_segment(seg_id, articles)
        return DualIndexSegmentPayload(
            segment_id=seg_id,
            kind="delta",
            takedown_watermark=self.barrier.get_snapshot().takedown_watermark,
            source_segment_ids=[seg_id],
            purged_article_ids=[],
            config_hash=self.compactor.config.config_hash(),
            inverted=inv,
            vectors=vec,
        )

    def test_commit_delta_and_compaction_updates_active_segments(self) -> None:
        p1 = self._make_payload("d1", [_art("a1", ["央行"], [0.5] * 8)])
        p2 = self._make_payload("d2", [_art("a2", ["芯片"], [-0.5] * 8)])
        g1 = self.journal.commit_delta_segment(p1)
        g2 = self.journal.commit_delta_segment(p2)
        self.assertEqual(g1.generation_id, 1)
        self.assertEqual(g2.active_segment_ids, ["d1", "d2"])

        out = self.compactor.compact_segments(["d1", "d2"])
        g3 = self.journal.commit_compaction_rollup(out.payload, replaced_segment_ids=["d1", "d2"])
        self.assertEqual(g3.action, "compact_rollup")
        self.assertEqual(g3.active_segment_ids, [out.compacted_segment_id])

    def test_rollback_preserves_later_takedown_watermark_and_issues_signed_receipt(self) -> None:
        p1 = self._make_payload(
            "d1",
            [
                _art("a1", ["降准"], [0.6] * 8),
                _art("a-bad", ["传闻"], [0.4] * 8),
            ],
        )
        g1 = self.journal.commit_delta_segment(p1)
        self.barrier.record_takedown("a-bad", reason="legal_removal")
        out = self.compactor.compact_segments(["d1"])
        g2 = self.journal.commit_compaction_rollup(out.payload, replaced_segment_ids=["d1"])

        receipt = self.journal.rollback_to_generation(g1.generation_id)
        self.assertTrue(receipt.compliance_passed)
        self.assertEqual(receipt.from_generation_id, g2.generation_id)
        self.assertEqual(receipt.restored_from_generation_id, g1.generation_id)
        self.assertEqual(receipt.current_takedown_watermark, 1)
        self.assertEqual(receipt.masked_taken_down_articles, ["a-bad"])
        self.assertEqual(len(receipt.receipt_digest), 24)
        self.assertIn("d1", receipt.verified_segment_checksums)

    def test_rollback_with_sanitize_compaction_physically_purges_masked_docs(self) -> None:
        p1 = self._make_payload(
            "d1",
            [
                _art("a1", ["降准"], [0.6] * 8),
                _art("a-bad", ["传闻"], [0.4] * 8),
            ],
        )
        g1 = self.journal.commit_delta_segment(p1)
        self.barrier.record_takedown("a-bad", reason="legal_removal")

        receipt = self.journal.rollback_to_generation(g1.generation_id, sanitize_with_compaction=True)
        self.assertEqual(len(receipt.active_segment_ids), 1)
        clean_seg = self.compactor.load_segment_payload(receipt.active_segment_ids[0])
        self.assertNotIn("a-bad", clean_seg.inverted.doc_versions)
        self.assertIn("a1", clean_seg.inverted.doc_versions)

    def test_commit_delta_with_stale_lock_version_raises_conflict(self) -> None:
        p1 = self._make_payload("d1", [_art("a1", ["央行"], [0.5] * 8)])
        self.journal.commit_delta_segment(p1, expected_lock_version=0)
        p2 = self._make_payload("d2", [_art("a2", ["芯片"], [0.3] * 8)])
        with self.assertRaises(StaleVersionConflictError):
            self.journal.commit_delta_segment(p2, expected_lock_version=0)

    def test_rollback_to_missing_generation_raises_not_found(self) -> None:
        with self.assertRaises(SegmentNotFoundError):
            self.journal.rollback_to_generation(999)

    def test_journal_overview_reports_generation_history_accurately(self) -> None:
        p1 = self._make_payload("d1", [_art("a1", ["央行"], [0.5] * 8)])
        self.journal.commit_delta_segment(p1)
        overview = self.journal.get_overview()
        self.assertEqual(overview.active_generation_id, 1)
        self.assertEqual(overview.total_generations, 1)
        self.assertEqual(overview.active_segment_ids, ["d1"])
        fetched = self.journal.get_generation(1)
        self.assertEqual(fetched.action, "ingest_delta")


if __name__ == "__main__":
    unittest.main()
