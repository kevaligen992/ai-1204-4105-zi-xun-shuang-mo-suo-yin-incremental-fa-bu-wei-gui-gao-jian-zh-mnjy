"""Public facade for dual-index BM25 + quantized-vector hybrid search and evaluation."""

from news_vector_rollup.dual_index_search.contracts import (
    DualSearchQuery,
    DualSearchResponse,
    EvalMetricsReport,
    FusionConfig,
    RankedNewsHit,
)
from news_vector_rollup.dual_index_search.service import DualIndexSearchService

__all__ = [
    "DualIndexSearchService",
    "DualSearchQuery",
    "DualSearchResponse",
    "EvalMetricsReport",
    "FusionConfig",
    "RankedNewsHit",
]
