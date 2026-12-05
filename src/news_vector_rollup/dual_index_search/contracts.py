"""Data contracts for heterogeneous dual-index search, rank fusion, and evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class FusionConfig:
    """Configuration for heterogeneous lexical + quantized vector rank fusion."""

    strategy: str = "rrf_calibrated"
    rrf_k: int = 60
    lexical_weight: float = 0.48
    vector_weight: float = 0.52

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "rrf_k": self.rrf_k,
            "lexical_weight": self.lexical_weight,
            "vector_weight": self.vector_weight,
        }


@dataclass(frozen=True)
class DualSearchQuery:
    """Query specification combining lexical text, dense query vector, and top-k limit."""

    query_text: str
    query_vector: list[float] | None = None
    top_k: int = 5
    channel_filter: str | None = None
    relevant_article_ids: list[str] | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DualSearchQuery:
        raw_vec = data.get("query_vector")
        qvec = [float(x) for x in raw_vec] if raw_vec is not None else None
        rel = data.get("relevant_article_ids")
        rel_list = [str(x) for x in rel] if rel is not None else None
        chan = data.get("channel_filter")
        return cls(
            query_text=str(data.get("query_text", "")).strip(),
            query_vector=qvec,
            top_k=max(1, int(data.get("top_k", 5))),
            channel_filter=str(chan).strip() if chan else None,
            relevant_article_ids=rel_list,
        )


@dataclass(frozen=True)
class RankedNewsHit:
    """Single ranked hit with per-channel raw, calibrated, and fused scores."""

    rank: int
    article_id: str
    version: int
    title: str
    channel: str
    segment_id: str
    bm25_raw: float
    bm25_calibrated: float
    vector_cosine_raw: float
    vector_calibrated: float
    fused_score: float
    bm25_rank: int | None
    vector_rank: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "article_id": self.article_id,
            "version": self.version,
            "title": self.title,
            "channel": self.channel,
            "segment_id": self.segment_id,
            "bm25_raw": round(self.bm25_raw, 6),
            "bm25_calibrated": round(self.bm25_calibrated, 6),
            "vector_cosine_raw": round(self.vector_cosine_raw, 6),
            "vector_calibrated": round(self.vector_calibrated, 6),
            "fused_score": round(self.fused_score, 6),
            "bm25_rank": self.bm25_rank,
            "vector_rank": self.vector_rank,
        }


@dataclass(frozen=True)
class EvalMetricsReport:
    """TRAP-43: Ranking evaluation metrics with explicit empty-relevant safety fields."""

    k: int
    relevant_count: int
    retrieved_count: int
    hits_at_k: int
    precision_at_k: float
    recall_at_k: float | None
    ndcg_at_k: float | None
    mrr: float | None
    empty_relevant_guard: bool
    status: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "k": self.k,
            "relevant_count": self.relevant_count,
            "retrieved_count": self.retrieved_count,
            "hits_at_k": self.hits_at_k,
            "precision_at_k": round(self.precision_at_k, 6),
            "recall_at_k": None if self.recall_at_k is None else round(self.recall_at_k, 6),
            "ndcg_at_k": None if self.ndcg_at_k is None else round(self.ndcg_at_k, 6),
            "mrr": None if self.mrr is None else round(self.mrr, 6),
            "empty_relevant_guard": self.empty_relevant_guard,
            "status": self.status,
        }


@dataclass(frozen=True)
class DualSearchResponse:
    """Full dual-index search result including watermark and compliance filter counts."""

    query_text: str
    takedown_watermark: int
    active_segment_ids: list[str]
    suppressed_takedown_hits: int
    fusion_strategy: str
    hits: list[RankedNewsHit] = field(default_factory=list)
    evaluation: EvalMetricsReport | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_text": self.query_text,
            "takedown_watermark": self.takedown_watermark,
            "active_segment_ids": list(self.active_segment_ids),
            "suppressed_takedown_hits": self.suppressed_takedown_hits,
            "fusion_strategy": self.fusion_strategy,
            "hit_count": len(self.hits),
            "hits": [h.to_dict() for h in self.hits],
            "evaluation": None if self.evaluation is None else self.evaluation.to_dict(),
        }
