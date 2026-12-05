"""Service facade for INT8 quantized vector segment building, merging, and scoring."""

from __future__ import annotations

from typing import Any

from news_vector_rollup.breaking_stream_intake.contracts import NormalizedArticle
from news_vector_rollup.core.segment_db import ValidationError
from news_vector_rollup.quant_vector_bucket.contracts import (
    QuantBucketBuildSummary,
    QuantizedVectorRecord,
    QuantVectorSegment,
)
from news_vector_rollup.quant_vector_bucket.int8_quantizer import (
    dequantize_vector_int8,
    quantize_vector_int8,
    quantized_cosine_similarity,
    reconstruction_rmse,
)


class QuantVectorBucketService:
    """Manages pure-stdlib INT8 vector quantization segments and cosine scoring."""

    def __init__(
        self,
        *,
        dim: int = 8,
        mode: str = "asymmetric",
        scale_floor: float = 1e-8,
        preserve_zero_point: bool = True,
    ) -> None:
        if mode not in {"asymmetric", "symmetric"}:
            raise ValidationError(f"Unsupported quantization mode: {mode}", {"mode": mode})
        if dim <= 0:
            raise ValidationError("Embedding dimension must be positive", {"dim": dim})
        self.dim = dim
        self.mode = mode
        self.scale_floor = scale_floor
        self.preserve_zero_point = preserve_zero_point

    def quantize_single(
        self,
        article_id: str,
        version: int,
        vector: list[float],
        *,
        mode: str | None = None,
    ) -> QuantizedVectorRecord:
        if len(vector) != self.dim:
            raise ValidationError(
                f"Vector dimension {len(vector)} != expected {self.dim}",
                {"article_id": article_id, "dim": len(vector), "expected": self.dim},
            )
        return quantize_vector_int8(
            article_id=article_id,
            version=version,
            vector=vector,
            mode=mode or self.mode,
            scale_floor=self.scale_floor,
            preserve_zero_point=self.preserve_zero_point,
        )

    def dequantize_single(self, record: QuantizedVectorRecord) -> list[float]:
        return dequantize_vector_int8(record)

    def score_record(self, query_vector: list[float], record: QuantizedVectorRecord) -> float:
        return quantized_cosine_similarity(query_vector, record, norm_floor=self.scale_floor)

    def build_segment(
        self,
        segment_id: str,
        articles: list[NormalizedArticle],
        *,
        mode: str | None = None,
    ) -> tuple[QuantVectorSegment, QuantBucketBuildSummary]:
        if not segment_id:
            raise ValidationError("segment_id must be non-empty")
        chosen_mode = mode or self.mode
        latest: dict[str, NormalizedArticle] = {}
        for article in articles:
            prev = latest.get(article.article_id)
            if prev is None or article.version >= prev.version:
                latest[article.article_id] = article

        records: dict[str, QuantizedVectorRecord] = {}
        buckets: dict[str, list[str]] = {}
        rmses: list[float] = []
        zero_count = 0

        for aid in sorted(latest):
            article = latest[aid]
            rec = self.quantize_single(aid, article.version, article.embedding, mode=chosen_mode)
            records[aid] = rec
            buckets.setdefault(rec.bucket_id, []).append(aid)
            if rec.is_zero_vector:
                zero_count += 1
            rmses.append(reconstruction_rmse(article.embedding, rec))

        segment = QuantVectorSegment(
            segment_id=segment_id,
            dim=self.dim,
            mode=chosen_mode,
            scale_floor=self.scale_floor,
            preserve_zero_point=self.preserve_zero_point,
            records=records,
            buckets=buckets,
        )
        mean_rmse = (sum(rmses) / len(rmses)) if rmses else 0.0
        summary = QuantBucketBuildSummary(
            segment_id=segment_id,
            mode=chosen_mode,
            dim=self.dim,
            vector_count=len(records),
            zero_vector_count=zero_count,
            bucket_count=len(buckets),
            mean_reconstruction_rmse=mean_rmse,
        )
        return segment, summary

    def merge_segments(
        self,
        target_segment_id: str,
        segments: list[QuantVectorSegment],
        *,
        excluded_article_ids: set[str] | None = None,
        target_mode: str | None = None,
    ) -> tuple[QuantVectorSegment, QuantBucketBuildSummary]:
        """Merge quantized vector segments, dropping taken-down docs and re-quantizing if mode changes."""
        blocked = excluded_article_ids or set()
        chosen_mode = target_mode or self.mode
        latest_records: dict[str, QuantizedVectorRecord] = {}

        for seg in segments:
            for aid, rec in seg.records.items():
                if aid in blocked:
                    continue
                prev = latest_records.get(aid)
                if prev is None or rec.version >= prev.version:
                    latest_records[aid] = rec

        records: dict[str, QuantizedVectorRecord] = {}
        buckets: dict[str, list[str]] = {}
        zero_count = 0
        rmses: list[float] = []

        for aid in sorted(latest_records):
            rec = latest_records[aid]
            if rec.mode != chosen_mode:
                approx = dequantize_vector_int8(rec)
                rec = quantize_vector_int8(
                    article_id=rec.article_id,
                    version=rec.version,
                    vector=approx,
                    mode=chosen_mode,
                    scale_floor=self.scale_floor,
                    preserve_zero_point=self.preserve_zero_point,
                )
                rmses.append(reconstruction_rmse(approx, rec))
            else:
                rmses.append(0.0)
            records[aid] = rec
            buckets.setdefault(rec.bucket_id, []).append(aid)
            if rec.is_zero_vector:
                zero_count += 1

        merged = QuantVectorSegment(
            segment_id=target_segment_id,
            dim=self.dim,
            mode=chosen_mode,
            scale_floor=self.scale_floor,
            preserve_zero_point=self.preserve_zero_point,
            records=records,
            buckets=buckets,
        )
        summary = QuantBucketBuildSummary(
            segment_id=target_segment_id,
            mode=chosen_mode,
            dim=self.dim,
            vector_count=len(records),
            zero_vector_count=zero_count,
            bucket_count=len(buckets),
            mean_reconstruction_rmse=(sum(rmses) / len(rmses)) if rmses else 0.0,
        )
        return merged, summary

    def from_snapshot_dict(self, data: dict[str, Any]) -> QuantVectorSegment:
        return QuantVectorSegment.from_dict(data)
