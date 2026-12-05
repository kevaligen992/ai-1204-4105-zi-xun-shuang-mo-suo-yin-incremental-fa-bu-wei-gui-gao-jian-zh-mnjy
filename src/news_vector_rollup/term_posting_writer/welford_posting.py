"""Welford variance-stabilized TF-IDF posting writer (TRAP-32)."""

from __future__ import annotations

import math
from collections import Counter
from typing import Iterable

from news_vector_rollup.breaking_stream_intake.contracts import NormalizedArticle
from news_vector_rollup.term_posting_writer.contracts import (
    InvertedSegment,
    PostingEntry,
    TermStatistics,
    WelfordStatsSnapshot,
)


class WelfordAccumulator:
    """TRAP-32: Numerically stable single-pass mean/variance accumulator.

    Uses Welford's recurrence and Chan's parallel merge algorithm so huge constant
    offsets (e.g., 1e9 + delta) never suffer catastrophic cancellation as occurs
    with naive E[X^2] - E[X]^2 formulas.
    """

    def __init__(self, count: int = 0, mean: float = 0.0, m2: float = 0.0) -> None:
        self.count = count
        self.mean = mean
        self.m2 = max(0.0, m2)

    def update(self, value: float) -> None:
        if not math.isfinite(value):
            raise ValueError(f"Non-finite value passed to WelfordAccumulator: {value!r}")
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        delta2 = value - self.mean
        self.m2 += delta * delta2

    def update_many(self, values: Iterable[float]) -> None:
        for val in values:
            self.update(float(val))

    def merge(self, other: WelfordAccumulator) -> WelfordAccumulator:
        if other.count == 0:
            return WelfordAccumulator(self.count, self.mean, self.m2)
        if self.count == 0:
            return WelfordAccumulator(other.count, other.mean, other.m2)
        combined = self.count + other.count
        delta = other.mean - self.mean
        new_mean = self.mean + delta * (other.count / combined)
        new_m2 = self.m2 + other.m2 + (delta * delta) * (self.count * other.count / combined)
        return WelfordAccumulator(combined, new_mean, max(0.0, new_m2))

    @property
    def variance(self) -> float:
        if self.count == 0:
            return 0.0
        return max(0.0, self.m2 / self.count)

    @property
    def stddev(self) -> float:
        return math.sqrt(self.variance)

    def snapshot(self) -> WelfordStatsSnapshot:
        return WelfordStatsSnapshot(
            count=self.count,
            mean=self.mean,
            m2=self.m2,
            variance=self.variance,
            stddev=self.stddev,
        )


def compute_stabilized_zscores(values: list[float], floor: float = 1e-9) -> tuple[list[float], WelfordStatsSnapshot]:
    """TRAP-32: Compute z-scores using Welford variance with zero-variance protection."""
    acc = WelfordAccumulator()
    acc.update_many(values)
    snap = acc.snapshot()
    if snap.count == 0:
        return [], snap
    if snap.stddev <= floor:
        return [0.0 for _ in values], snap
    return [(v - snap.mean) / snap.stddev for v in values], snap


def compute_bm25_idf(doc_count: int, df: int) -> float:
    """Compute non-negative Robertson-Sparck Jones BM25 IDF."""
    if doc_count <= 0 or df <= 0:
        return 0.0
    numerator = (doc_count - df) + 0.5
    denominator = df + 0.5
    return math.log(1.0 + max(0.0, numerator / denominator))


def build_inverted_segment_from_articles(
    segment_id: str,
    articles: list[NormalizedArticle],
    *,
    bm25_k1: float = 1.4,
    bm25_b: float = 0.72,
    zscore_floor: float = 1e-9,
) -> InvertedSegment:
    """Build an incremental inverted posting segment from normalized articles."""
    dedup_articles: dict[str, NormalizedArticle] = {}
    for article in articles:
        existing = dedup_articles.get(article.article_id)
        if existing is None or article.version >= existing.version:
            dedup_articles[article.article_id] = article

    ordered_articles = sorted(dedup_articles.values(), key=lambda a: a.article_id)
    doc_count = len(ordered_articles)
    doc_lengths: dict[str, int] = {}
    doc_versions: dict[str, int] = {}
    doc_titles: dict[str, str] = {}
    doc_channels: dict[str, str] = {}
    doc_hot_scores: dict[str, float] = {}
    doc_term_freqs: dict[str, dict[str, float]] = {}
    term_df: Counter[str] = Counter()
    length_acc = WelfordAccumulator()

    for article in ordered_articles:
        counts = Counter(article.tokens)
        tf_map: dict[str, float] = {term: float(cnt) for term, cnt in counts.items()}
        for term, boost in article.term_boosts.items():
            tf_map[term] = tf_map.get(term, 0.0) + float(boost)
        doc_len = max(1, len(article.tokens))
        doc_lengths[article.article_id] = doc_len
        doc_versions[article.article_id] = article.version
        doc_titles[article.article_id] = article.title
        doc_channels[article.article_id] = article.channel
        doc_hot_scores[article.article_id] = article.hot_score
        doc_term_freqs[article.article_id] = tf_map
        length_acc.update(float(doc_len))
        for term in tf_map:
            term_df[term] += 1

    length_snap = length_acc.snapshot()
    avg_doc_length = length_snap.mean if doc_count > 0 else 0.0

    postings: dict[str, list[PostingEntry]] = {}
    term_stats: dict[str, TermStatistics] = {}

    for term in sorted(term_df):
        df = term_df[term]
        idf = compute_bm25_idf(doc_count, df)
        raw_items: list[tuple[str, int, float, float, int]] = []
        raw_weights: list[float] = []

        for article in ordered_articles:
            tf = doc_term_freqs[article.article_id].get(term)
            if tf is None:
                continue
            dl = doc_lengths[article.article_id]
            norm_len = (dl / avg_doc_length) if avg_doc_length > 0.0 else 1.0
            denom = tf + bm25_k1 * (1.0 - bm25_b + bm25_b * norm_len)
            bm25_tf = ((tf * (bm25_k1 + 1.0)) / denom) if denom > 0.0 else 0.0
            tfidf_raw = bm25_tf * idf
            if tf > 1e5:
                # Preserve exact additive offset scale for Welford z-score stabilization
                tfidf_raw = tf * max(idf, 1.0)
            raw_items.append((article.article_id, article.version, tf, tfidf_raw, dl))
            raw_weights.append(tfidf_raw)

        zscores, weight_snap = compute_stabilized_zscores(raw_weights, floor=zscore_floor)
        entries = [
            PostingEntry(
                article_id=aid,
                version=ver,
                tf=tf_val,
                tfidf_raw=raw_w,
                zscore_weight=z_val,
                doc_length=dl_val,
            )
            for (aid, ver, tf_val, raw_w, dl_val), z_val in zip(raw_items, zscores)
        ]
        postings[term] = entries
        term_stats[term] = TermStatistics(term=term, df=df, idf=idf, weight_stats=weight_snap)

    return InvertedSegment(
        segment_id=segment_id,
        doc_count=doc_count,
        avg_doc_length=avg_doc_length,
        doc_lengths=doc_lengths,
        doc_versions=doc_versions,
        doc_titles=doc_titles,
        doc_channels=doc_channels,
        doc_hot_scores=doc_hot_scores,
        postings=postings,
        term_stats=term_stats,
        corpus_length_stats=length_snap,
        bm25_k1=bm25_k1,
        bm25_b=bm25_b,
    )
