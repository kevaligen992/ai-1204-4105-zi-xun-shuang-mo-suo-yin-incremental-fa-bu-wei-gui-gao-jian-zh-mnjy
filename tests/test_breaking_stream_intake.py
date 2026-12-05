"""Unit tests for M1 breaking_stream_intake (including TRAP-25 interval conflict checks)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from news_vector_rollup.breaking_stream_intake import (
    BreakingStreamIntakeService,
    RawNewsEvent,
)
from news_vector_rollup.core.segment_db import IntervalConflictError, SegmentStore


def _make_event(
    article_id: str = "art-1",
    version: int = 1,
    effective_from: float = 1000.0,
    effective_to: float = 2000.0,
    title: str = "央行降准支持实体经济",
    body: str = "流动性释放提升市场活跃度",
    embedding: list[float] | None = None,
) -> dict:
    return {
        "article_id": article_id,
        "version": version,
        "title": title,
        "body": body,
        "channel": "finance",
        "publish_ts": effective_from,
        "effective_from": effective_from,
        "effective_to": effective_to,
        "hot_score": 88.0,
        "embedding": embedding if embedding is not None else [0.5, 0.2, -0.1, 0.3, 0.0, 0.4, -0.2, 0.1],
    }


class TestBreakingStreamIntake(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.store = SegmentStore(root / "intake.db", root / "snaps")
        self.service = BreakingStreamIntakeService(self.store, embedding_dim=8)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_ingest_valid_bilingual_article_and_tokenization(self) -> None:
        res = self.service.ingest_records(
            [_make_event(title="INT8 量化检索引擎上线", body="低延迟倒排索引支持突发新闻热榜")]
        )
        self.assertEqual(len(res.accepted), 1)
        self.assertEqual(len(res.conflicts), 0)
        self.assertIn("int8", res.accepted[0].tokens)
        self.assertIn("量化", res.accepted[0].tokens)

    def test_idempotent_duplicate_is_skipped_not_conflicted(self) -> None:
        ev = _make_event()
        r1 = self.service.ingest_records([ev])
        r2 = self.service.ingest_records([ev])
        self.assertEqual(len(r1.accepted), 1)
        self.assertEqual(len(r2.accepted), 0)
        self.assertEqual(r2.dedup_skipped, ["art-1@v1"])
        self.assertEqual(len(r2.conflicts), 0)

    def test_trap25_overlapping_effective_interval_rejected(self) -> None:
        """TRAP-25: Overlapping effective intervals for distinct versions must be rejected."""
        ev1 = _make_event(article_id="art-overlap", version=1, effective_from=1000.0, effective_to=2000.0)
        ev2 = _make_event(
            article_id="art-overlap",
            version=2,
            effective_from=1500.0,
            effective_to=2500.0,
            title="修订版突发公告",
        )
        res = self.service.ingest_records([ev1, ev2], strict_conflicts=False)
        self.assertEqual(len(res.accepted), 1)
        self.assertEqual(len(res.conflicts), 1)
        self.assertEqual(res.conflicts[0].reason, "effective_interval_overlap")

        with self.assertRaises(IntervalConflictError):
            self.service.ingest_records([ev2], strict_conflicts=True)

    def test_trap25_adjacent_non_overlapping_version_window_accepted(self) -> None:
        """TRAP-25: Contiguous half-open intervals [1000, 2000) and [2000, 3000) are valid."""
        ev1 = _make_event(article_id="art-seq", version=1, effective_from=1000.0, effective_to=2000.0)
        ev2 = _make_event(
            article_id="art-seq",
            version=2,
            effective_from=2000.0,
            effective_to=3000.0,
            title="后续官方更新公告",
        )
        res = self.service.ingest_records([ev1, ev2], strict_conflicts=True)
        self.assertEqual(len(res.accepted), 2)
        self.assertEqual(len(res.conflicts), 0)
        windows = self.service.list_article_windows("art-seq")
        self.assertEqual([w.version for w in windows], [1, 2])

    def test_same_version_payload_divergence_raises_conflict(self) -> None:
        ev1 = _make_event(article_id="art-div", version=1, title="初版标题")
        ev2 = _make_event(article_id="art-div", version=1, title="篡改后的同版本标题")
        self.service.ingest_records([ev1])
        res = self.service.ingest_records([ev2], strict_conflicts=False)
        self.assertEqual(len(res.accepted), 0)
        self.assertEqual(len(res.conflicts), 1)
        self.assertEqual(res.conflicts[0].reason, "same_version_payload_or_window_divergence")

    def test_invalid_embedding_dimension_and_nan_quarantined(self) -> None:
        bad_dim = _make_event(article_id="bad-dim", embedding=[0.1, 0.2])
        bad_nan = _make_event(article_id="bad-nan", embedding=[float("nan")] + [0.0] * 7)
        bad_interval = _make_event(article_id="bad-win", effective_from=3000.0, effective_to=2000.0)
        res = self.service.ingest_records([bad_dim, bad_nan, bad_interval])
        self.assertEqual(len(res.accepted), 0)
        self.assertEqual(len(res.invalid_records), 3)
        raw_obj = RawNewsEvent.from_dict(bad_dim)
        self.assertEqual(raw_obj.article_id, "bad-dim")


if __name__ == "__main__":
    unittest.main()
