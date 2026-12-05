"""Public facade for pure-stdlib INT8 quantized vector bucketing and similarity scoring."""

from news_vector_rollup.quant_vector_bucket.contracts import (
    QuantBucketBuildSummary,
    QuantizedVectorRecord,
    QuantVectorSegment,
)
from news_vector_rollup.quant_vector_bucket.service import QuantVectorBucketService

__all__ = [
    "QuantBucketBuildSummary",
    "QuantVectorBucketService",
    "QuantVectorSegment",
    "QuantizedVectorRecord",
]
