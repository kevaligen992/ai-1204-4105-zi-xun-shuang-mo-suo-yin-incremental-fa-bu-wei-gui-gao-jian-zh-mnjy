"""Data contracts for INT8 quantized vector buckets and segment storage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class QuantizedVectorRecord:
    """Single article's INT8 quantized embedding with quantization parameters."""

    article_id: str
    version: int
    mode: str
    qvalues: list[int]
    scale: float
    zero_point: int
    l2_norm: float
    is_zero_vector: bool
    bucket_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "article_id": self.article_id,
            "version": self.version,
            "mode": self.mode,
            "qvalues": list(self.qvalues),
            "scale": self.scale,
            "zero_point": self.zero_point,
            "l2_norm": self.l2_norm,
            "is_zero_vector": self.is_zero_vector,
            "bucket_id": self.bucket_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QuantizedVectorRecord:
        return cls(
            article_id=str(data["article_id"]),
            version=int(data["version"]),
            mode=str(data["mode"]),
            qvalues=[int(x) for x in data["qvalues"]],
            scale=float(data["scale"]),
            zero_point=int(data["zero_point"]),
            l2_norm=float(data["l2_norm"]),
            is_zero_vector=bool(data.get("is_zero_vector", False)),
            bucket_id=str(data.get("bucket_id", "b0")),
        )


@dataclass(frozen=True)
class QuantVectorSegment:
    """Immutable INT8 quantized vector segment partitioned into coarse sign-hash buckets."""

    segment_id: str
    dim: int
    mode: str
    scale_floor: float
    preserve_zero_point: bool
    records: dict[str, QuantizedVectorRecord]
    buckets: dict[str, list[str]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "dim": self.dim,
            "mode": self.mode,
            "scale_floor": self.scale_floor,
            "preserve_zero_point": self.preserve_zero_point,
            "records": {aid: rec.to_dict() for aid, rec in self.records.items()},
            "buckets": {bid: list(aids) for bid, aids in self.buckets.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QuantVectorSegment:
        return cls(
            segment_id=str(data["segment_id"]),
            dim=int(data["dim"]),
            mode=str(data["mode"]),
            scale_floor=float(data.get("scale_floor", 1e-8)),
            preserve_zero_point=bool(data.get("preserve_zero_point", True)),
            records={
                str(aid): QuantizedVectorRecord.from_dict(rec)
                for aid, rec in data.get("records", {}).items()
            },
            buckets={
                str(bid): [str(a) for a in aids]
                for bid, aids in data.get("buckets", {}).items()
            },
        )


@dataclass(frozen=True)
class QuantBucketBuildSummary:
    """Summary metrics emitted when building or re-quantizing a vector segment."""

    segment_id: str
    mode: str
    dim: int
    vector_count: int
    zero_vector_count: int
    bucket_count: int
    mean_reconstruction_rmse: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "mode": self.mode,
            "dim": self.dim,
            "vector_count": self.vector_count,
            "zero_vector_count": self.zero_vector_count,
            "bucket_count": self.bucket_count,
            "mean_reconstruction_rmse": self.mean_reconstruction_rmse,
        }
