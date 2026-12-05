"""Service facade for compliance-filtered dual-index hybrid search and evaluation."""

from __future__ import annotations

from news_vector_rollup.core.segment_db import SegmentStore, ValidationError
from news_vector_rollup.dual_index_search.contracts import (
    DualSearchQuery,
    DualSearchResponse,
    EvalMetricsReport,
    FusionConfig,
)
from news_vector_rollup.dual_index_search.hybrid_ranker import (
    evaluate_ranking_safe,
    fuse_heterogeneous_channels,
    score_segments_dual_path,
    tokenize_query_text,
)
from news_vector_rollup.quant_vector_bucket.contracts import QuantVectorSegment
from news_vector_rollup.quant_vector_bucket.service import QuantVectorBucketService
from news_vector_rollup.takedown_barrier.service import TakedownBarrierService
from news_vector_rollup.term_posting_writer.contracts import InvertedSegment


class DualIndexSearchService:
    """Executes BM25 + quantized-cosine fused retrieval respecting the live takedown barrier."""

    def __init__(
        self,
        store: SegmentStore,
        barrier_service: TakedownBarrierService,
        quant_service: QuantVectorBucketService,
        fusion_config: FusionConfig | None = None,
    ) -> None:
        self.store = store
        self.barrier_service = barrier_service
        self.quant_service = quant_service
        self.fusion_config = fusion_config or FusionConfig()

    def _load_active_segments(
        self,
        segment_ids: list[str] | None = None,
    ) -> list[tuple[str, InvertedSegment, QuantVectorSegment]]:
        if segment_ids is None:
            rows = self.store.list_segments(status="active")
            target_ids = [r["segment_id"] for r in rows]
        else:
            target_ids = list(segment_ids)

        loaded: list[tuple[str, InvertedSegment, QuantVectorSegment]] = []
        for sid in target_ids:
            raw = self.store.read_snapshot(sid)
            inv = InvertedSegment.from_dict(raw["inverted"])
            vec = QuantVectorSegment.from_dict(raw["vectors"])
            loaded.append((sid, inv, vec))
        return loaded

    def search(
        self,
        query: DualSearchQuery,
        *,
        segment_ids: list[str] | None = None,
        fusion_override: FusionConfig | None = None,
    ) -> DualSearchResponse:
        if query.query_vector is not None and len(query.query_vector) != self.quant_service.dim:
            raise ValidationError(
                f"query_vector dimension {len(query.query_vector)} != expected {self.quant_service.dim}",
                {"dim": len(query.query_vector), "expected": self.quant_service.dim},
            )
        barrier = self.barrier_service.get_snapshot()
        loaded = self._load_active_segments(segment_ids=segment_ids)
        active_ids = [sid for sid, _, _ in loaded]
        q_tokens = tokenize_query_text(query.query_text)
        active_cfg = fusion_override or self.fusion_config

        bm25_scores, vector_scores, candidate_meta, suppressed = score_segments_dual_path(
            query_tokens=q_tokens,
            query_vector=query.query_vector,
            segments=loaded,
            blocked_article_ids=set(barrier.blocked_article_ids),
            quant_service=self.quant_service,
            channel_filter=query.channel_filter,
        )

        hits = fuse_heterogeneous_channels(
            bm25_scores=bm25_scores,
            vector_scores=vector_scores,
            candidate_meta=candidate_meta,
            config=active_cfg,
            top_k=query.top_k,
        )

        eval_report: EvalMetricsReport | None = None
        if query.relevant_article_ids is not None:
            eval_report = evaluate_ranking_safe(
                ranked_article_ids=[h.article_id for h in hits],
                relevant_article_ids=query.relevant_article_ids,
                k=query.top_k,
            )

        return DualSearchResponse(
            query_text=query.query_text,
            takedown_watermark=barrier.takedown_watermark,
            active_segment_ids=active_ids,
            suppressed_takedown_hits=suppressed,
            fusion_strategy=active_cfg.strategy,
            hits=hits,
            evaluation=eval_report,
        )

    def evaluate_hits(
        self,
        ranked_article_ids: list[str],
        relevant_article_ids: list[str],
        *,
        k: int = 5,
    ) -> EvalMetricsReport:
        return evaluate_ranking_safe(ranked_article_ids, relevant_article_ids, k=k)
