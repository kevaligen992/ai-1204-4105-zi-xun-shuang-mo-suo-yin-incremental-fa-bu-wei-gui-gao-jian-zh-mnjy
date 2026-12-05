"""Unit tests for M6 dual_index_search (TRAP-50 heterogeneous fusion & TRAP-43 safe eval)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from news_vector_rollup.breaking_stream_intake.contracts import NormalizedArticle
from news_vector_rollup.core.segment_db import SegmentStore, ValidationError
from news_vector_rollup.dual_index_search import (
    DualIndexSearchService,
    DualSearchQuery,
    FusionConfig,
)
from news_vector_rollup.quant_vector_bucket import QuantVectorBucketService
from news_vector_rollup.segment_compactor.contracts import DualIndexSegmentPayload
from news_vector_rollup.takedown_barrier import TakedownBarrierService
from news_vector_rollup.term_posting_writer import TermPostingWriterService


def _doc(
    article_id: str,
    title: str,
    tokens: list[str],
    embedding: list[float],
    channel: str = "finance",
    term_boosts: dict[str, float] | None = None,
) -> NormalizedArticle:
    return NormalizedArticle(
        article_id=article_id,
        version=1,
        title=title,
        body=title,
        channel=channel,
        publish_ts=1764820000.0,
        effective_from=1764820000.0,
        effective_to=1764906400.0,
        tokens=tokens,
        embedding=embedding,
        hot_score=90.0,
        content_hash=f"h-{article_id}",
        term_boosts=term_boosts or {},
    )


class TestDualIndexSearch(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.store = SegmentStore(root / "search.db", root / "snaps")
        self.barrier = TakedownBarrierService(self.store)
        self.posting = TermPostingWriterService()
        self.quant = QuantVectorBucketService(dim=8, mode="asymmetric")
        self.search = DualIndexSearchService(
            store=self.store,
            barrier_service=self.barrier,
            quant_service=self.quant,
            fusion_config=FusionConfig(strategy="rrf_calibrated", rrf_k=60, lexical_weight=0.48, vector_weight=0.52),
        )
        articles = [
            _doc(
                "fin-1",
                "央行降准释放银行流动性",
                ["央行", "降准", "银行", "流动性"],
                [0.9, 0.4, -0.1, 0.2, 0.0, 0.6, -0.2, 0.3],
            ),
            _doc(
                "fin-rumor",
                "网传某银行暂停房贷业务",
                ["银行", "房贷", "传闻", "暂停"],
                [0.88, 0.42, -0.11, 0.21, 0.0, 0.58, -0.19, 0.29],
            ),
            _doc(
                "tech-1",
                "INT8 量化向量检索引擎发布",
                ["int8", "量化", "向量", "检索"],
                [-0.3, 0.85, 0.7, -0.1, 0.5, 0.0, 0.45, -0.25],
                channel="tech",
            ),
            _doc(
                "bm25-outlier",
                "超长堆砌关键词稿件",
                ["银行", "流动性"],
                [-0.9, -0.4, 0.1, -0.2, 0.0, -0.6, 0.2, -0.3],
                term_boosts={"银行": 200000.0},
            ),
        ]
        inv, _ = self.posting.build_segment("seg-s1", articles)
        vec, _ = self.quant.build_segment("seg-s1", articles)
        payload = DualIndexSegmentPayload(
            segment_id="seg-s1",
            kind="delta",
            takedown_watermark=0,
            source_segment_ids=["seg-s1"],
            purged_article_ids=[],
            config_hash="cfg-test",
            inverted=inv,
            vectors=vec,
        )
        self.store.register_segment(
            segment_id="seg-s1",
            kind="delta",
            status="active",
            generation_id=1,
            takedown_watermark=0,
            doc_count=inv.doc_count,
            config_hash="cfg-test",
            payload=payload.to_dict(),
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_trap50_heterogeneous_bm25_and_vector_fusion_prevents_scale_domination(self) -> None:
        """TRAP-50: Huge unbounded BM25 score must not drown out quantized cosine similarity."""
        query = DualSearchQuery(
            query_text="央行 降准 银行 流动性",
            query_vector=[0.9, 0.4, -0.1, 0.2, 0.0, 0.6, -0.2, 0.3],
            top_k=4,
            relevant_article_ids=["fin-1"],
        )
        resp = self.search.search(query)
        self.assertGreaterEqual(len(resp.hits), 3)
        # bm25-outlier has huge raw BM25 (>100k) but opposite vector (-1.0 cosine).
        # Calibrated + RRF fusion must keep aligned fin-1 ahead of bm25-outlier.
        ranked_ids = [h.article_id for h in resp.hits]
        self.assertLess(ranked_ids.index("fin-1"), ranked_ids.index("bm25-outlier"))
        outlier_hit = next(h for h in resp.hits if h.article_id == "bm25-outlier")
        self.assertGreater(outlier_hit.bm25_raw, 1000.0)
        self.assertLessEqual(outlier_hit.bm25_calibrated, 1.0)

    def test_trap43_empty_relevant_evaluation_returns_safe_guard_without_zero_division(self) -> None:
        """TRAP-43: Empty relevant ground truth must set empty_relevant_guard=True and avoid ZeroDivisionError."""
        query = DualSearchQuery(
            query_text="不存在的冷门词xyz",
            query_vector=[0.0] * 8,
            top_k=5,
            relevant_article_ids=[],
        )
        resp = self.search.search(query)
        self.assertIsNotNone(resp.evaluation)
        assert resp.evaluation is not None
        self.assertTrue(resp.evaluation.empty_relevant_guard)
        self.assertEqual(resp.evaluation.status, "no_relevant_labels")
        self.assertIsNone(resp.evaluation.recall_at_k)
        self.assertIsNone(resp.evaluation.ndcg_at_k)
        self.assertIsNone(resp.evaluation.mrr)

    def test_live_takedown_barrier_filters_hits_before_compaction(self) -> None:
        q = DualSearchQuery(
            query_text="银行 房贷",
            query_vector=[0.88, 0.42, -0.11, 0.21, 0.0, 0.58, -0.19, 0.29],
            top_k=5,
        )
        before = self.search.search(q)
        self.assertIn("fin-rumor", [h.article_id for h in before.hits])

        self.barrier.record_takedown("fin-rumor", reason="rumor_retracted")
        after = self.search.search(q)
        self.assertNotIn("fin-rumor", [h.article_id for h in after.hits])
        self.assertEqual(after.suppressed_takedown_hits, 1)
        self.assertEqual(after.takedown_watermark, 1)

    def test_channel_filter_and_nonempty_evaluation_metrics(self) -> None:
        q = DualSearchQuery(
            query_text="INT8 量化 向量",
            query_vector=[-0.3, 0.85, 0.7, -0.1, 0.5, 0.0, 0.45, -0.25],
            top_k=3,
            channel_filter="tech",
            relevant_article_ids=["tech-1"],
        )
        resp = self.search.search(q)
        self.assertEqual([h.article_id for h in resp.hits], ["tech-1"])
        assert resp.evaluation is not None
        self.assertFalse(resp.evaluation.empty_relevant_guard)
        self.assertAlmostEqual(resp.evaluation.recall_at_k or 0.0, 1.0, places=6)
        self.assertAlmostEqual(resp.evaluation.ndcg_at_k or 0.0, 1.0, places=6)
        self.assertAlmostEqual(resp.evaluation.mrr or 0.0, 1.0, places=6)

    def test_rrf_only_and_calibrated_linear_fusion_modes(self) -> None:
        q = DualSearchQuery(
            query_text="央行 降准",
            query_vector=[0.9, 0.4, -0.1, 0.2, 0.0, 0.6, -0.2, 0.3],
            top_k=3,
        )
        r_rrf = self.search.search(q, fusion_override=FusionConfig(strategy="rrf_only"))
        r_lin = self.search.search(q, fusion_override=FusionConfig(strategy="calibrated_linear"))
        self.assertEqual(r_rrf.fusion_strategy, "rrf_only")
        self.assertEqual(r_lin.fusion_strategy, "calibrated_linear")
        self.assertEqual(r_rrf.hits[0].article_id, "fin-1")

    def test_wrong_query_vector_dimension_raises_validation_error(self) -> None:
        q = DualSearchQuery(query_text="银行", query_vector=[0.1, 0.2], top_k=3)
        with self.assertRaises(ValidationError):
            self.search.search(q)


if __name__ == "__main__":
    unittest.main()
