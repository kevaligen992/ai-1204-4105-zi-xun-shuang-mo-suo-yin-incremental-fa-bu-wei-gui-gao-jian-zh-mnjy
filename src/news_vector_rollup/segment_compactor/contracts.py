"""Data contracts for segment compaction rollup, cache keys, and dual-index snapshots."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

from news_vector_rollup.quant_vector_bucket.contracts import QuantVectorSegment
from news_vector_rollup.term_posting_writer.contracts import InvertedSegment


@dataclass(frozen=True)
class CompactionConfig:
    """Parameters that govern segment merging and quantization re-encoding."""

    quant_mode: str = "asymmetric"
    purge_taken_down: bool = True
    bm25_k1: float = 1.4
    bm25_b: float = 0.72
    cache_capacity: int = 32

    def config_hash(self) -> str:
        canonical = json.dumps(
            {
                "quant_mode": self.quant_mode,
                "purge_taken_down": self.purge_taken_down,
                "bm25_k1": round(self.bm25_k1, 6),
                "bm25_b": round(self.bm25_b, 6),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class CompactionCacheKey:
    """TRAP-54: Composite cache key binding source segments, takedown watermark, and config hash."""

    source_segment_ids: tuple[str, ...]
    takedown_watermark: int
    config_hash: str

    def as_token(self) -> str:
        joined = ",".join(self.source_segment_ids)
        return f"segs=[{joined}]|wm={self.takedown_watermark}|cfg={self.config_hash}"


@dataclass(frozen=True)
class DualIndexSegmentPayload:
    """Combined inverted posting + INT8 quantized vector snapshot payload."""

    segment_id: str
    kind: str
    takedown_watermark: int
    source_segment_ids: list[str]
    purged_article_ids: list[str]
    config_hash: str
    inverted: InvertedSegment
    vectors: QuantVectorSegment

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "kind": self.kind,
            "takedown_watermark": self.takedown_watermark,
            "source_segment_ids": list(self.source_segment_ids),
            "purged_article_ids": list(self.purged_article_ids),
            "config_hash": self.config_hash,
            "inverted": self.inverted.to_dict(),
            "vectors": self.vectors.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DualIndexSegmentPayload:
        return cls(
            segment_id=str(data["segment_id"]),
            kind=str(data.get("kind", "delta")),
            takedown_watermark=int(data.get("takedown_watermark", 0)),
            source_segment_ids=[str(s) for s in data.get("source_segment_ids", [])],
            purged_article_ids=[str(a) for a in data.get("purged_article_ids", [])],
            config_hash=str(data.get("config_hash", "")),
            inverted=InvertedSegment.from_dict(data["inverted"]),
            vectors=QuantVectorSegment.from_dict(data["vectors"]),
        )


@dataclass(frozen=True)
class CompactionOutcome:
    """Result returned by a rollup compaction pass with cache and purge telemetry."""

    compacted_segment_id: str
    source_segment_ids: list[str]
    takedown_watermark: int
    config_hash: str
    kept_doc_count: int
    purged_article_ids: list[str]
    cache_hit: bool
    invalidated_entries: int
    payload: DualIndexSegmentPayload
    notes: list[str] = field(default_factory=list)

    def to_summary(self) -> dict[str, Any]:
        return {
            "compacted_segment_id": self.compacted_segment_id,
            "source_segment_ids": list(self.source_segment_ids),
            "takedown_watermark": self.takedown_watermark,
            "config_hash": self.config_hash,
            "kept_doc_count": self.kept_doc_count,
            "purged_count": len(self.purged_article_ids),
            "purged_article_ids": list(self.purged_article_ids),
            "cache_hit": self.cache_hit,
            "invalidated_entries": self.invalidated_entries,
            "quant_mode": self.payload.vectors.mode,
            "unique_terms": len(self.payload.inverted.postings),
            "notes": list(self.notes),
        }
