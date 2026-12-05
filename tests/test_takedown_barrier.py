"""Unit tests for M4 takedown_barrier (including TRAP-26 optimistic version lock)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from news_vector_rollup.core.segment_db import (
    SegmentStore,
    StaleVersionConflictError,
    ValidationError,
)
from news_vector_rollup.takedown_barrier import TakedownBarrierService


class TestTakedownBarrier(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.store = SegmentStore(root / "barrier.db", root / "snaps")
        self.service = TakedownBarrierService(self.store)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_record_takedown_advances_watermark_and_blocks_article(self) -> None:
        rec, snap = self.service.record_takedown(
            "news-003", reason="rumor_retraction", operator_id="ed-1", severity="P0"
        )
        self.assertEqual(rec.watermark, 1)
        self.assertEqual(snap.takedown_watermark, 1)
        self.assertTrue(self.service.is_blocked("news-003"))
        self.assertFalse(self.service.is_blocked("news-001"))

    def test_trap26_stale_lock_version_rejected_with_conflict(self) -> None:
        """TRAP-26: Outdated expected_lock_version must raise StaleVersionConflictError."""
        res1 = self.service.verify_and_advance_lock(expected_lock_version=0, reason="writer_a")
        self.assertEqual(res1.new_lock_version, 1)

        with self.assertRaises(StaleVersionConflictError) as ctx:
            self.service.verify_and_advance_lock(expected_lock_version=0, reason="stale_writer_b")
        self.assertEqual(ctx.exception.http_status, 409)
        self.assertEqual(ctx.exception.details["actual_lock_version"], 1)

    def test_trap26_stale_watermark_publish_rejected_after_takedown(self) -> None:
        """TRAP-26: Publish built before a compliance takedown watermark must be rejected."""
        initial = self.service.get_snapshot()
        self.service.record_takedown("news-illegal", reason="legal_notice", severity="LEGAL")

        with self.assertRaises(StaleVersionConflictError) as ctx:
            self.service.verify_and_advance_lock(
                expected_watermark=initial.takedown_watermark,
                reason="stale_compaction_publish",
            )
        self.assertEqual(ctx.exception.error_code, "STALE_VERSION_CONFLICT")

    def test_batch_takedown_and_point_in_time_watermark_query(self) -> None:
        records, snap = self.service.record_takedown_batch(
            [
                {"article_id": "a1", "reason": "r1", "severity": "P0"},
                {"article_id": "a2", "reason": "r2", "severity": "P1"},
            ]
        )
        self.assertEqual(len(records), 2)
        self.assertEqual(snap.takedown_watermark, 2)
        wm1 = self.service.get_snapshot(up_to_watermark=1)
        self.assertEqual(wm1.blocked_article_ids, frozenset({"a1"}))
        self.assertEqual(snap.blocked_article_ids, frozenset({"a1", "a2"}))

    def test_filter_visible_ids_partitions_cleanly(self) -> None:
        self.service.record_takedown("a2", reason="violation")
        visible, suppressed = self.service.filter_visible_ids(["a1", "a2", "a3"])
        self.assertEqual(visible, ["a1", "a3"])
        self.assertEqual(suppressed, ["a2"])

    def test_invalid_takedown_severity_or_empty_id_raises(self) -> None:
        with self.assertRaises(ValidationError):
            self.service.record_takedown("", reason="empty")
        with self.assertRaises(ValidationError):
            self.service.record_takedown("a1", reason="bad", severity="P9")


if __name__ == "__main__":
    unittest.main()
