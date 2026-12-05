"""Data contracts for inverted term postings and Welford numerical statistics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class WelfordStatsSnapshot:
    """Serializable running mean and sum-of-squares accumulator state."""

    count: int
    mean: float
    m2: float
    variance: float
    stddev: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "mean": self.mean,
            "m2": self.m2,
            "variance": self.variance,
            "stddev": self.stddev,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WelfordStatsSnapshot:
        return cls(
            count=int(data["count"]),
            mean=float(data["mean"]),
            m2=float(data["m2"]),
            variance=float(data["variance"]),
            stddev=float(data["stddev"]),
        )


@dataclass(frozen=True)
class PostingEntry:
    """Single document entry inside a term's inverted posting list."""

    article_id: str
    version: int
    tf: float
    tfidf_raw: float
    zscore_weight: float
    doc_length: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "article_id": self.article_id,
            "version": self.version,
            "tf": self.tf,
            "tfidf_raw": self.tfidf_raw,
            "zscore_weight": self.zscore_weight,
            "doc_length": self.doc_length,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PostingEntry:
        return cls(
            article_id=str(data["article_id"]),
            version=int(data["version"]),
            tf=float(data["tf"]),
            tfidf_raw=float(data["tfidf_raw"]),
            zscore_weight=float(data["zscore_weight"]),
            doc_length=int(data["doc_length"]),
        )


@dataclass(frozen=True)
class TermStatistics:
    """Per-term corpus frequency, IDF, and Welford-stabilized weight stats."""

    term: str
    df: int
    idf: float
    weight_stats: WelfordStatsSnapshot

    def to_dict(self) -> dict[str, Any]:
        return {
            "term": self.term,
            "df": self.df,
            "idf": self.idf,
            "weight_stats": self.weight_stats.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TermStatistics:
        return cls(
            term=str(data["term"]),
            df=int(data["df"]),
            idf=float(data["idf"]),
            weight_stats=WelfordStatsSnapshot.from_dict(data["weight_stats"]),
        )


@dataclass(frozen=True)
class InvertedSegment:
    """Immutable inverted index segment with Welford-normalized postings."""

    segment_id: str
    doc_count: int
    avg_doc_length: float
    doc_lengths: dict[str, int]
    doc_versions: dict[str, int]
    doc_titles: dict[str, str]
    doc_channels: dict[str, str]
    doc_hot_scores: dict[str, float]
    postings: dict[str, list[PostingEntry]]
    term_stats: dict[str, TermStatistics]
    corpus_length_stats: WelfordStatsSnapshot
    bm25_k1: float = 1.4
    bm25_b: float = 0.72

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "doc_count": self.doc_count,
            "avg_doc_length": self.avg_doc_length,
            "doc_lengths": dict(self.doc_lengths),
            "doc_versions": dict(self.doc_versions),
            "doc_titles": dict(self.doc_titles),
            "doc_channels": dict(self.doc_channels),
            "doc_hot_scores": dict(self.doc_hot_scores),
            "postings": {
                term: [entry.to_dict() for entry in entries]
                for term, entries in self.postings.items()
            },
            "term_stats": {
                term: stats.to_dict() for term, stats in self.term_stats.items()
            },
            "corpus_length_stats": self.corpus_length_stats.to_dict(),
            "bm25_k1": self.bm25_k1,
            "bm25_b": self.bm25_b,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> InvertedSegment:
        return cls(
            segment_id=str(data["segment_id"]),
            doc_count=int(data["doc_count"]),
            avg_doc_length=float(data["avg_doc_length"]),
            doc_lengths={str(k): int(v) for k, v in data.get("doc_lengths", {}).items()},
            doc_versions={str(k): int(v) for k, v in data.get("doc_versions", {}).items()},
            doc_titles={str(k): str(v) for k, v in data.get("doc_titles", {}).items()},
            doc_channels={str(k): str(v) for k, v in data.get("doc_channels", {}).items()},
            doc_hot_scores={str(k): float(v) for k, v in data.get("doc_hot_scores", {}).items()},
            postings={
                str(term): [PostingEntry.from_dict(item) for item in items]
                for term, items in data.get("postings", {}).items()
            },
            term_stats={
                str(term): TermStatistics.from_dict(stats)
                for term, stats in data.get("term_stats", {}).items()
            },
            corpus_length_stats=WelfordStatsSnapshot.from_dict(data["corpus_length_stats"]),
            bm25_k1=float(data.get("bm25_k1", 1.4)),
            bm25_b=float(data.get("bm25_b", 0.72)),
        )


@dataclass(frozen=True)
class PostingBuildSummary:
    """Compact telemetry emitted when an inverted segment is built."""

    segment_id: str
    doc_count: int
    unique_terms: int
    total_postings: int
    avg_doc_length: float
    doc_length_stddev: float
    top_terms: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "doc_count": self.doc_count,
            "unique_terms": self.unique_terms,
            "total_postings": self.total_postings,
            "avg_doc_length": self.avg_doc_length,
            "doc_length_stddev": self.doc_length_stddev,
            "top_terms": list(self.top_terms),
        }
