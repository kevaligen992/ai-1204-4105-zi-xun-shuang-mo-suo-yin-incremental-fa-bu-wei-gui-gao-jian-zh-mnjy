"""Tests for the M8 receipt-backed resumable batch publish gateway.

Covers the five guarantees from the task brief:
  1. batch writes both indexes and delivers a digest-verified readable receipt;
  2. build/commit failure recovery leaves no registered-but-unqueryable article;
  3. same-batch retry fills gaps without duplicate segments or generations;
  4. late takedown events are fenced by the latest watermark and filtered/withdrawn;
  5. failure-window new-version/takedown changes are adjudicated, and registration
     rollback never refunds intervals still occupied by other batches.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from news_vector_rollup.api import serve_request
from news_vector_rollup.batch_publish.contracts import (
    BatchPublishFailedError,
    BatchIdConflictError,
    BatchStateConflictError,
    PublishReceipt,
    ReceiptNotFoundError,
    batch_segment_id,
)
from news_vector_rollup.cli import RollupRuntime, run_batch_recovery_scenario
from news_vector_rollup.dual_index_search.contracts import DualSearchQuery
import news_vector_rollup.rollup_journal.service as journal_service_module


def make_article(
    article_id: str,
    *,
    title: str = "突发新闻稿件标题",
    body: str = "这是用于双索引发布测试的正文内容，包含可检索的中英文词汇。",
    version: int = 1,
    embedding: list[float] | None = None,
    effective_from: float = 1764820000.0,
    effective_to: float = 1764906400.0,
    channel: str = "breaking",
    hot_score: float = 90.0,
) -> dict:
    return {
        "article_id": article_id,
        "version": version,
        "title": title,
        "body": body,
        "channel": channel,
        "publish_ts": effective_from,
        "effective_from": effective_from,
        "effective_to": effective_to,
        "hot_score": hot_score,
        "embedding": embedding or [0.8, 0.4, -0.1, 0.2, 0.0, 0.5, -0.2, 0.3],
    }


class BatchPublishTestCase(unittest.TestCase):
    """Shared temp-runtime harness (no test methods of its own)."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="batch_publish_test_")
        self.root = Path(self._tmp.name)
        self.runtime = RollupRuntime(
            db_path=self.root / "test.db",
            snapshot_dir=self.root / "snapshots",
            receipt_dir=self.root / "receipts",
        )
        self.svc = self.runtime.batch_publish

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _generation_count_for_batch(self, batch_id: str) -> int:
        return sum(
            1
            for g in self.runtime.journal.get_overview().generations
            if isinstance(g.summary, dict) and g.summary.get("batch_id") == batch_id
        )


class TestHappyPath(BatchPublishTestCase):
    def test_happy_path_delivers_readable_digest_receipt_and_dual_index_readback(self) -> None:
        records = [
            make_article("bp-001", title="央行降准释放长期流动性", body="央行宣布下调存款准备金率"),
            make_article(
                "bp-002",
                title="新能源汽车销量创新高",
                body="新能源汽车产业链排产饱满",
                embedding=[0.7, 0.5, -0.2, 0.1, 0.1, 0.4, -0.1, 0.2],
                channel="auto",
            ),
        ]
        receipt = self.svc.publish("BATCH-HAPPY", records)

        self.assertEqual(receipt.status, "published")
        self.assertTrue(receipt.published)
        self.assertEqual(receipt.published_count, 2)
        self.assertEqual(receipt.published_article_ids, ["bp-001", "bp-002"])
        self.assertTrue(receipt.verify_digest())
        self.assertTrue(receipt.readback["verified"])
        self.assertEqual(receipt.readback["missing_articles"], [])

        # Receipt is readable back from the atomic JSON file and from the service.
        receipt_file = self.root / "receipts" / "BATCH-HAPPY.receipt.json"
        self.assertTrue(receipt_file.is_file())
        self.assertEqual(receipt.receipt_path, str(receipt_file))
        reread = self.svc.get_receipt("BATCH-HAPPY")
        self.assertEqual(reread.generation_id, receipt.generation_id)
        self.assertEqual(reread.receipt_digest, receipt.receipt_digest)
        self.assertEqual(reread.receipt_path, receipt.receipt_path)
        on_disk = json.loads(receipt_file.read_text(encoding="utf-8"))
        self.assertEqual(on_disk["batch_id"], "BATCH-HAPPY")
        self.assertTrue(PublishReceipt.from_dict(on_disk).verify_digest())

        # The committed segment snapshot contains both articles in BOTH indexes.
        payload = self.runtime.store.read_snapshot(receipt.segment_id)
        self.assertIn("bp-001", payload["inverted"]["doc_versions"])
        self.assertIn("bp-002", payload["inverted"]["doc_versions"])
        self.assertIn("bp-001", payload["vectors"]["records"])
        self.assertIn("bp-002", payload["vectors"]["records"])
        self.assertEqual(payload["inverted"]["doc_versions"]["bp-001"], 1)
        self.assertEqual(payload["vectors"]["records"]["bp-002"]["version"], 1)

        # The articles are actually retrievable through the hybrid search path.
        response = self.runtime.search.search(
            DualSearchQuery(
                query_text="央行 降准 流动性",
                query_vector=records[0]["embedding"],
                top_k=5,
            ),
            segment_ids=[receipt.segment_id],
        )
        self.assertIn("bp-001", [h.article_id for h in response.hits])

        # Batch status ledger is terminal and item states are published.
        status = self.svc.get_batch_status("BATCH-HAPPY")
        self.assertEqual(status["batch"]["status"], "published")
        self.assertTrue(all(it["status"] == "published" for it in status["items"]))

    def test_unknown_receipt_raises_404_style_error(self) -> None:
        with self.assertRaises(ReceiptNotFoundError) as ctx:
            self.svc.get_receipt("DOES-NOT-EXIST")
        self.assertEqual(ctx.exception.error_code, "RECEIPT_NOT_FOUND")
        self.assertEqual(ctx.exception.http_status, 404)


class RetryIdempotencyTestCase(BatchPublishTestCase):
    def test_same_batch_retry_after_build_failure_fills_gaps_without_duplicates(self) -> None:
        records = [
            make_article("rt-001", title="重试补齐稿件一 金融市场", body="流动性合理充裕"),
            make_article("rt-002", title="重试补齐稿件二 科技产业", body="芯片与人工智能发展"),
        ]
        seg_id = batch_segment_id("BATCH-RETRY")
        hook_state = {"fired": False}

        def failing_hook(stage: str, ctx: dict) -> None:
            if stage == "after_build" and not hook_state["fired"]:
                hook_state["fired"] = True
                raise RuntimeError("injected build failure")

        with self.assertRaises(BatchPublishFailedError) as ctx:
            self.svc.publish("BATCH-RETRY", records, fault_hook=failing_hook)
        self.assertEqual(ctx.exception.error_code, "BATCH_PUBLISH_FAILED")

        failed = self.svc.registry.get_batch("BATCH-RETRY")
        self.assertEqual(failed.status, "failed")
        self.assertEqual(failed.attempt_count, 1)
        # Build failed before commit: no segment row or generation was created.
        self.assertIsNone(self.svc.registry.get_segment_row(seg_id))
        self.assertEqual(self._generation_count_for_batch("BATCH-RETRY"), 0)

        # Same batch_id + same payload retry -> succeeds and fills both items.
        receipt = self.svc.publish("BATCH-RETRY", records)
        self.assertEqual(receipt.published_count, 2)
        self.assertTrue(receipt.readback["verified"])
        self.assertEqual(self._generation_count_for_batch("BATCH-RETRY"), 1)
        seg_rows = [s for s in self.runtime.store.list_segments() if s["segment_id"] == seg_id]
        self.assertEqual(len(seg_rows), 1)
        self.assertEqual(seg_rows[0]["status"], "active")

        # A further identical replay returns the same receipt/generation, no new attempt.
        replay = self.svc.publish("BATCH-RETRY", records)
        self.assertEqual(replay.generation_id, receipt.generation_id)
        self.assertEqual(replay.receipt_digest, receipt.receipt_digest)
        self.assertEqual(self._generation_count_for_batch("BATCH-RETRY"), 1)
        self.assertEqual(self.svc.registry.get_batch("BATCH-RETRY").attempt_count, 2)

        # Both articles queryable after recovery.
        response = self.runtime.search.search(
            DualSearchQuery(query_text="重试 补齐 金融", query_vector=records[0]["embedding"], top_k=5)
        )
        ids = [h.article_id for h in response.hits]
        self.assertIn("rt-001", ids)
        self.assertIn("rt-002", ids)

    def test_recover_resumes_failed_batch_without_duplicate_generation(self) -> None:
        records = [make_article("rc-001", title="恢复入口稿件", body="故障后由 recover 补齐")]
        state = {"fired": False}

        def hook(stage: str, ctx: dict) -> None:
            if stage == "after_build" and not state["fired"]:
                state["fired"] = True
                raise RuntimeError("boom")

        with self.assertRaises(BatchPublishFailedError):
            self.svc.publish("BATCH-RECOVER", records, fault_hook=hook)

        report = self.svc.recover()
        self.assertEqual(report.scanned_count, 1)
        self.assertEqual(report.recovered_count, 1)
        self.assertEqual(report.failed_count, 0)
        outcome = report.outcomes[0]
        self.assertEqual(outcome.batch_id, "BATCH-RECOVER")
        self.assertEqual(outcome.result, "published")

        receipt = self.svc.get_receipt("BATCH-RECOVER")
        self.assertEqual(receipt.published_article_ids, ["rc-001"])
        self.assertEqual(self._generation_count_for_batch("BATCH-RECOVER"), 1)
        # Nothing pending anymore.
        second = self.svc.recover()
        self.assertEqual(second.scanned_count, 0)

    def test_same_batch_id_with_different_payload_is_conflict(self) -> None:
        self.svc.publish("BATCH-ID", [make_article("id-1")])
        with self.assertRaises(BatchIdConflictError) as ctx:
            self.svc.publish("BATCH-ID", [make_article("id-2", title="不同载荷")])
        self.assertEqual(ctx.exception.http_status, 409)

    def test_receipt_and_state_survive_runtime_restart(self) -> None:
        records = [make_article("rs-001", title="跨进程回读稿件 宏观经济", body="持久化回执与段快照")]
        receipt = self.svc.publish("BATCH-RESTART", records)

        restarted = RollupRuntime(
            db_path=self.root / "test.db",
            snapshot_dir=self.root / "snapshots",
            receipt_dir=self.root / "receipts",
        )
        reread = restarted.batch_publish.get_receipt("BATCH-RESTART")
        self.assertEqual(reread.generation_id, receipt.generation_id)
        self.assertTrue(reread.verify_digest())
        report = restarted.batch_publish.recover()
        self.assertEqual(report.scanned_count, 0)
        response = restarted.search.search(
            DualSearchQuery(query_text="跨进程 回读 宏观", query_vector=records[0]["embedding"], top_k=5)
        )
        self.assertIn("rs-001", [h.article_id for h in response.hits])


class CommitCrashRecoveryTestCase(BatchPublishTestCase):
    def test_failure_between_segment_register_and_generation_insert_is_repaired(self) -> None:
        records = [
            make_article("cg-001", title="代际提交崩溃恢复稿件", body="段已登记但代际未写"),
            make_article("cg-002", title="第二篇崩溃恢复", body="重试补齐"),
        ]
        seg_id = batch_segment_id("BATCH-CRASH-GEN")
        real_insert = journal_service_module.insert_generation_record
        calls = {"n": 0}

        def flaky_insert(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("injected generation ledger commit failure")
            return real_insert(*args, **kwargs)

        with mock.patch.object(
            journal_service_module, "insert_generation_record", side_effect=flaky_insert
        ):
            with self.assertRaises(BatchPublishFailedError):
                self.svc.publish("BATCH-CRASH-GEN", records)

        # Segment snapshot/row are registered but no batch generation exists yet.
        self.assertIsNotNone(self.svc.registry.get_segment_row(seg_id))
        self.assertIsNone(self.svc._find_batch_generation("BATCH-CRASH-GEN"))

        report = self.svc.recover()
        self.assertEqual(report.failed_count, 0, msg=report.to_dict())
        receipt = self.svc.get_receipt("BATCH-CRASH-GEN")
        self.assertTrue(receipt.readback["verified"])
        self.assertEqual(receipt.published_count, 2)
        # Exactly one generation for the batch after recovery (the orphan never had one).
        self.assertEqual(self._generation_count_for_batch("BATCH-CRASH-GEN"), 1)
        self.assertEqual(receipt.generation_id, 1)
        payload = self.runtime.store.read_snapshot(seg_id)
        self.assertEqual(set(payload["inverted"]["doc_versions"]), {"cg-001", "cg-002"})

    def test_crash_after_commit_is_adopted_and_lost_snapshot_repaired_in_place(self) -> None:
        records = [make_article("ca-001", title="提交后崩溃 adoption", body="代际已切换回执未落库")]
        crash = {"fired": False}

        def hook(stage: str, ctx: dict) -> None:
            if stage == "after_commit" and not crash["fired"]:
                crash["fired"] = True
                raise RuntimeError("crash after generation commit")

        with self.assertRaises(BatchPublishFailedError):
            self.svc.publish("BATCH-CRASH-COMMIT", records, fault_hook=hook)

        gen = self.svc._find_batch_generation("BATCH-CRASH-COMMIT")
        self.assertIsNotNone(gen)
        self.assertEqual(self.svc.registry.get_batch("BATCH-CRASH-COMMIT").status, "failed")

        # Simulate a lost/corrupt snapshot file while the generation points at the segment.
        seg_id = batch_segment_id("BATCH-CRASH-COMMIT")
        seg_row = self.svc.registry.get_segment_row(seg_id)
        Path(seg_row["snapshot_path"]).unlink()

        report = self.svc.recover()
        self.assertEqual(report.failed_count, 0, msg=report.to_dict())
        receipt = self.svc.get_receipt("BATCH-CRASH-COMMIT")
        # Adoption reuses the committed generation instead of appending another.
        self.assertEqual(receipt.generation_id, gen.generation_id)
        self.assertEqual(self._generation_count_for_batch("BATCH-CRASH-COMMIT"), 1)
        self.assertTrue(receipt.readback.get("snapshot_repaired"))
        self.assertTrue(receipt.readback["verified"])
        # The repaired snapshot is readable again.
        payload = self.runtime.store.read_snapshot(seg_id)
        self.assertIn("ca-001", payload["inverted"]["doc_versions"])


class LateTakedownFenceTestCase(BatchPublishTestCase):
    def test_late_takedown_during_commit_race_filters_new_segment(self) -> None:
        ok = make_article(
            "lt-ok", title="正常稿件 交易所机制优化", body="收盘交易机制优化安排",
            embedding=[0.66, 0.55, 0.12, -0.21, 0.04, 0.48, 0.18, -0.29],
            channel="finance",
        )
        bad = make_article(
            "lt-bad", title="突发传闻某券商系统故障待核实", body="社交平台流传故障截图",
            embedding=[0.79, 0.43, -0.13, 0.25, 0.01, 0.61, -0.19, 0.32],
            channel="finance",
            hot_score=99.0,
        )
        trace: list[str] = []
        injected = {"done": False}

        def hook(stage: str, ctx: dict) -> None:
            trace.append(stage)
            if stage == "before_commit" and not injected["done"]:
                injected["done"] = True
                self.runtime.barrier.record_takedown(
                    "lt-bad", reason="late_takedown_race", severity="P0"
                )

        receipt = self.svc.publish("BATCH-LATE-TD", [ok, bad], fault_hook=hook)

        # CAS fence detected the advanced watermark and re-adjudicated.
        self.assertIn("fence_retry", trace)
        self.assertEqual(receipt.published_article_ids, ["lt-ok"])
        bad_item = next(i for i in receipt.items if i.article_id == "lt-bad")
        self.assertEqual(bad_item.status, "excluded_takedown")
        self.assertEqual(bad_item.decision, "filter_latest_takedown")
        self.assertIsNotNone(bad_item.change_watermark)

        # The committed segment itself is clean (filtered, not merely masked at query time).
        payload = self.runtime.store.read_snapshot(receipt.segment_id)
        self.assertNotIn("lt-bad", payload["inverted"]["doc_versions"])
        self.assertNotIn("lt-bad", payload["vectors"]["records"])
        self.assertIn("lt-ok", payload["inverted"]["doc_versions"])

        # Search cannot surface the violating article either.
        response = self.runtime.search.search(
            DualSearchQuery(query_text="券商 系统 故障 传闻", query_vector=bad["embedding"], top_k=5)
        )
        self.assertNotIn("lt-bad", [h.article_id for h in response.hits])
        self.assertEqual(self._generation_count_for_batch("BATCH-LATE-TD"), 1)

    def test_pre_existing_takedown_blocks_item_at_first_finalize(self) -> None:
        good = make_article("pt-good", title="正常宏观稿件 港口吞吐", body="吞吐量增长")
        bad = make_article("pt-bad", title="已被摘除的违规稿", body="谣言内容")
        self.runtime.barrier.record_takedown("pt-bad", reason="pre_takedown", severity="P0")
        receipt = self.svc.publish("BATCH-PRE-TD", [good, bad])
        self.assertEqual(receipt.published_article_ids, ["pt-good"])
        self.assertEqual(
            {i.article_id: i.status for i in receipt.items}["pt-bad"],
            "excluded_takedown",
        )
        payload = self.runtime.store.read_snapshot(receipt.segment_id)
        self.assertNotIn("pt-bad", payload["vectors"]["records"])


class FailureWindowAdjudicationTestCase(BatchPublishTestCase):
    def test_takedown_and_new_version_during_failure_are_adjudicated(self) -> None:
        keep = make_article(
            "fw-keep", title="失败窗口期间正常稿件 港口吞吐增长", body="外贸航线运力充足",
            embedding=[0.58, 0.62, 0.08, 0.19, -0.05, 0.51, 0.24, 0.11], channel="macro",
        )
        taken = make_article(
            "fw-td", title="失败窗口后被摘除的拥堵传闻", body="未经证实的港口拥堵传言",
            embedding=[0.74, 0.47, -0.09, 0.31, 0.02, 0.58, -0.16, 0.27], channel="macro",
        )
        stale_v1 = make_article(
            "fw-ver", title="折叠屏手机初代发布", body="初代内折方案售价万元",
            embedding=[0.69, 0.52, -0.07, 0.26, 0.03, 0.55, -0.12, 0.24], channel="tech",
        )
        state = {"fired": False}

        def fail_hook(stage: str, ctx: dict) -> None:
            if stage == "after_build" and not state["fired"]:
                state["fired"] = True
                raise RuntimeError("failure window injection")

        with self.assertRaises(BatchPublishFailedError):
            self.svc.publish(
                "BATCH-WINDOW", [keep, taken, stale_v1], fault_hook=fail_hook
            )

        # --- Changes that arrive while the batch is stuck in failure -----------------
        self.runtime.barrier.record_takedown(
            "fw-td", reason="takedown_during_outage", severity="P0"
        )
        new_v2 = make_article(
            "fw-ver",
            title="折叠屏手机二代发布 续航折痕改善",
            body="新一代铰链与大容量电池，售价下调",
            version=2,
            embedding=[0.72, 0.55, -0.11, 0.29, 0.06, 0.59, -0.18, 0.28],
            effective_from=1765000000.0,
            effective_to=1765086400.0,
            channel="tech",
            hot_score=97.0,
        )
        other = self.runtime.publish_batch([new_v2], segment_id="seg_other_fw_v2")
        self.assertTrue(other["published"])

        # --- Recovery adjudicates against the changes ------------------------------
        report = self.svc.recover()
        self.assertEqual(report.failed_count, 0, msg=report.to_dict())
        receipt = self.svc.get_receipt("BATCH-WINDOW")

        self.assertEqual(receipt.published_article_ids, ["fw-keep"])
        statuses = {i.article_id: i for i in receipt.items}
        self.assertEqual(statuses["fw-td"].status, "excluded_takedown")
        self.assertEqual(statuses["fw-ver"].status, "superseded")
        self.assertEqual(statuses["fw-ver"].decision, "superseded_by_newer_version")
        self.assertTrue(
            any(c["article_id"] == "fw-ver" and c["new_version"] == 2
                for c in receipt.adjudication["new_versions"])
        )
        self.assertTrue(
            any(c["article_id"] == "fw-td"
                for c in receipt.adjudication["late_takedowns"])
        )

        # The stale v1 must not be re-indexed by the resumed batch...
        batch_payload = self.runtime.store.read_snapshot(receipt.segment_id)
        self.assertNotIn("fw-ver", batch_payload["inverted"]["doc_versions"])
        self.assertNotIn("fw-td", batch_payload["inverted"]["doc_versions"])
        # ...while the newer v2 lives in the other batch's segment and is searchable.
        v2_payload = self.runtime.store.read_snapshot("seg_other_fw_v2")
        self.assertEqual(v2_payload["inverted"]["doc_versions"]["fw-ver"], 2)
        self.assertEqual(v2_payload["vectors"]["records"]["fw-ver"]["version"], 2)
        hits = self.runtime.search.search(
            DualSearchQuery(query_text="折叠屏 二代 铰链 续航", query_vector=new_v2["embedding"], top_k=5)
        )
        self.assertIn("fw-ver", [h.article_id for h in hits.hits])
        # The failed-then-recovered batch contributed exactly one generation.
        self.assertEqual(self._generation_count_for_batch("BATCH-WINDOW"), 1)

    def test_abort_rollback_keeps_interval_owned_by_another_batch(self) -> None:
        shared = make_article(
            "own-shared", title="跨批次共享区间稿件", body="失败批次登记后续批次同内容占用"
        )
        state = {"fired": False}

        def fail_hook(stage: str, ctx: dict) -> None:
            if stage == "after_build" and not state["fired"]:
                state["fired"] = True
                raise RuntimeError("abort scenario failure")

        with self.assertRaises(BatchPublishFailedError):
            self.svc.publish("BATCH-ABORT-OWNER", [shared], fault_hook=fail_hook)

        # Another batch submits the identical article/version/content: window is a dedup
        # against the failed batch's registration and the second batch publishes fine.
        d2 = self.svc.publish("BATCH-SHARED-OTHER", [shared])
        self.assertEqual(d2.published_count, 1)
        rows_before = self.svc.registry.list_latest_interval_rows("own-shared")
        self.assertEqual(len(rows_before), 1)

        abort_receipt = self.svc.abort_batch("BATCH-ABORT-OWNER", reason="rollback_test")
        self.assertEqual(abort_receipt.status, "aborted")
        self.assertTrue(abort_receipt.verify_digest())

        # The interval row must survive because BATCH-SHARED-OTHER still occupies it.
        rows_after = self.svc.registry.list_latest_interval_rows("own-shared")
        self.assertEqual(len(rows_after), 1)
        release_info = abort_receipt.readback["released_reservations"][0]
        self.assertFalse(release_info["interval_row_deleted"])
        self.assertTrue(release_info["retained_due_to_other_batch_owner"])

        # The other batch's receipt and search remain intact.
        d2_read = self.svc.get_receipt("BATCH-SHARED-OTHER")
        self.assertTrue(d2_read.verify_digest())
        response = self.runtime.search.search(
            DualSearchQuery(query_text="跨批次 共享 区间", query_vector=shared["embedding"], top_k=5)
        )
        self.assertIn("own-shared", [h.article_id for h in response.hits])

        # Aborting an already published batch is rejected (journal rollback is the path).
        with self.assertRaises(BatchStateConflictError):
            self.svc.abort_batch("BATCH-SHARED-OTHER")

    def test_abort_releases_unowned_interval_and_returns_readable_receipt(self) -> None:
        solo = make_article("own-solo", title="仅属于回滚批次的稿件", body="无其他批次引用")
        state = {"fired": False}

        def fail_hook(stage: str, ctx: dict) -> None:
            if stage == "after_build" and not state["fired"]:
                state["fired"] = True
                raise RuntimeError("solo failure")

        with self.assertRaises(BatchPublishFailedError):
            self.svc.publish("BATCH-ABORT-SOLO", [solo], fault_hook=fail_hook)

        receipt = self.svc.abort_batch("BATCH-ABORT-SOLO", reason="give_up")
        self.assertEqual(receipt.status, "aborted")
        self.assertEqual(len(self.svc.registry.list_latest_interval_rows("own-solo")), 0)
        reread = self.svc.get_receipt("BATCH-ABORT-SOLO")
        self.assertEqual(reread.status, "aborted")
        self.assertTrue(reread.verify_digest())
        status = self.svc.get_batch_status("BATCH-ABORT-SOLO")
        self.assertEqual(status["batch"]["status"], "aborted")
        self.assertTrue(all(it["status"] == "released" for it in status["items"]))

    def test_all_items_excluded_commits_no_segment_but_delivers_receipt(self) -> None:
        bad1 = make_article("empty-td", title="全部被摘除稿件甲", body="违规内容", embedding=[0.1] * 8)
        bad2 = make_article("empty-ver", title="全部被摘除稿件乙", body="违规内容二", embedding=[0.2] * 8)
        self.runtime.barrier.record_takedown("empty-td", reason="takedown_a", severity="P0")
        self.runtime.barrier.record_takedown("empty-ver", reason="takedown_b", severity="P0")
        receipt = self.svc.publish("BATCH-ALL-EXCLUDED", [bad1, bad2])
        self.assertEqual(receipt.status, "not_published")
        self.assertEqual(receipt.outcome, "all_excluded_compliance")
        self.assertFalse(receipt.published)
        self.assertIsNone(receipt.segment_id)
        self.assertIsNone(receipt.generation_id)
        self.assertEqual(receipt.excluded_count, 2)
        self.assertTrue(
            all(i.status == "excluded_takedown" for i in receipt.items)
        )
        # Receipt is still readable back and the terminal batch is not scanned by recovery.
        self.assertTrue(self.svc.get_receipt("BATCH-ALL-EXCLUDED").verify_digest())
        report = self.svc.recover()
        self.assertEqual(report.scanned_count, 0)


class HttpApiTestCase(BatchPublishTestCase):
    def test_http_publish_receipt_status_recover_and_404(self) -> None:
        articles = [
            make_article("http-bp-1", title="HTTP 发布入口稿件 央行", body="降准流动性"),
            make_article("http-bp-2", title="HTTP 第二篇 科技", body="人工智能"),
        ]
        body = json.dumps({"batch_id": "HTTP-BATCH-1", "articles": articles}).encode("utf-8")

        status, resp = serve_request(self.runtime, "POST", "/api/publish/batches", body)
        self.assertEqual(status, 200, msg=resp)
        self.assertEqual(resp["status"], "published")
        self.assertEqual(resp["published_count"], 2)
        gen_id = resp["generation_id"]

        status, receipt = serve_request(
            self.runtime, "GET", "/api/publish/receipt/HTTP-BATCH-1", b""
        )
        self.assertEqual(status, 200)
        self.assertEqual(receipt["receipt_digest"], resp["receipt_digest"])

        # Query-style read-back alias.
        status, receipt_q = serve_request(
            self.runtime, "GET", "/api/publish/receipt?batch_id=HTTP-BATCH-1", b""
        )
        self.assertEqual(status, 200)
        self.assertEqual(receipt_q["batch_id"], "HTTP-BATCH-1")

        status, detail = serve_request(
            self.runtime, "GET", "/api/publish/batches/HTTP-BATCH-1", b""
        )
        self.assertEqual(status, 200)
        self.assertEqual(detail["batch"]["status"], "published")
        self.assertEqual(len(detail["items"]), 2)

        status, missing = serve_request(
            self.runtime, "GET", "/api/publish/receipt/MISSING", b""
        )
        self.assertEqual(status, 404)
        self.assertEqual(missing["error_code"], "RECEIPT_NOT_FOUND")

        status, recovered = serve_request(
            self.runtime, "POST", "/api/publish/recover", b"{}"
        )
        self.assertEqual(status, 200)
        self.assertEqual(recovered["scanned_count"], 0)

        # Idempotent HTTP retry returns the same generation.
        status, replay = serve_request(self.runtime, "POST", "/api/publish/batches", body)
        self.assertEqual(status, 200)
        self.assertEqual(replay["generation_id"], gen_id)

        # Validation: missing batch_id -> 400.
        status, err = serve_request(
            self.runtime,
            "POST",
            "/api/publish/batches",
            json.dumps({"articles": articles}).encode("utf-8"),
        )
        self.assertEqual(status, 400)
        self.assertEqual(err["error_code"], "VALIDATION_ERROR")

        # New routes are advertised.
        status, routes = serve_request(self.runtime, "GET", "/routes", b"")
        paths = {r["path"] for r in routes["routes"]}
        self.assertIn("/api/publish/batches", paths)
        self.assertIn("/api/publish/receipt/{batch_id}", paths)
        self.assertIn("/api/publish/recover", paths)
        self.assertIn("/api/publish/abort", paths)

    def test_http_failure_then_recover_end_to_end(self) -> None:
        articles = [make_article("http-rec-1", title="HTTP 故障恢复稿件", body="重试补齐")]
        # Inject a one-shot build failure by monkeypatching the writer service.
        original_build = self.runtime.posting_writer.build_segment
        state = {"calls": 0}

        def flaky_build(segment_id, arts):
            state["calls"] += 1
            if state["calls"] == 1:
                raise RuntimeError("http injected build failure")
            return original_build(segment_id, arts)

        with mock.patch.object(
            self.runtime.posting_writer, "build_segment", side_effect=flaky_build
        ):
            body = json.dumps({"batch_id": "HTTP-FAIL", "articles": articles}).encode("utf-8")
            status, err = serve_request(self.runtime, "POST", "/api/publish/batches", body)
            self.assertEqual(status, 500)
            self.assertEqual(err["error_code"], "BATCH_PUBLISH_FAILED")

        status, report = serve_request(
            self.runtime, "POST", "/api/publish/recover", b"{}"
        )
        self.assertEqual(status, 200, msg=report)
        self.assertEqual(report["recovered_count"], 1)

        status, receipt = serve_request(
            self.runtime, "GET", "/api/publish/receipt/HTTP-FAIL", b""
        )
        self.assertEqual(status, 200)
        self.assertEqual(receipt["published_article_ids"], ["http-rec-1"])
        self.assertEqual(receipt["readback"]["verified"], True)


class CliScenarioTestCase(unittest.TestCase):
    def test_batch_recovery_scenario_all_guarantee_flags_pass(self) -> None:
        result = run_batch_recovery_scenario()
        self.assertEqual(result["status"], "ok")
        bool_flags = {k: v for k, v in result.items() if isinstance(v, bool)}
        self.assertGreater(len(bool_flags), 20)
        failed = [k for k, v in bool_flags.items() if not v]
        self.assertEqual(failed, [], msg=f"failed scenario flags: {failed}")


if __name__ == "__main__":
    unittest.main()
