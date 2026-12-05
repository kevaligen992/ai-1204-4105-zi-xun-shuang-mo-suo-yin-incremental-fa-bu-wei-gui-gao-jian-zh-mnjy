"""Service facade for creating, inspecting, and merging inverted term posting segments."""

from __future__ import annotations

from typing import Any

from news_vector_rollup.breaking_stream_intake.contracts import NormalizedArticle
from news_vector_rollup.core.segment_db import ValidationError
from news_vector_rollup.term_posting_writer.contracts import (
    InvertedSegment,
    PostingBuildSummary,
    PostingEntry,
    TermStatistics,
    WelfordStatsSnapshot,
)
from news_vector_rollup.term_posting_writer.welford_posting import (
    WelfordAccumulator,
    build_inverted_segment_from_articles,
    compute_bm25_idf,
    compute_stabilized_zscores,
)


class TermPostingWriterService:
    """Builds and rebuilds inverted segments with Welford variance stabilization."""

    def __init__(self, *, bm25_k1: float = 1.4, bm25_b: float = 0.72, zscore_floor: float = 1e-9) -> None:
        if bm25_k1 < 0.0:
            raise ValidationError("bm25_k1 must be non-negative", {"bm25_k1": bm25_k1})
        if not (0.0 <= bm25_b <= 1.0):
            raise ValidationError("bm25_b must be within [0, 1]", {"bm25_b": bm25_b})
        self.bm25_k1 = bm25_k1
        self.bm25_b = bm25_b
        self.zscore_floor = zscore_floor

    def build_segment(
        self,
        segment_id: str,
        articles: list[NormalizedArticle],
    ) -> tuple[InvertedSegment, PostingBuildSummary]:
        if not segment_id:
            raise ValidationError("segment_id must be non-empty")
        segment = build_inverted_segment_from_articles(
            segment_id=segment_id,
            articles=articles,
            bm25_k1=self.bm25_k1,
            bm25_b=self.bm25_b,
            zscore_floor=self.zscore_floor,
        )
        return segment, self.summarize(segment)

    def normalize_weight_series(self, values: list[float]) -> tuple[list[float], WelfordStatsSnapshot]:
        return compute_stabilized_zscores(values, floor=self.zscore_floor)

    def merge_segments(
        self,
        target_segment_id: str,
        segments: list[InvertedSegment],
        *,
        excluded_article_ids: set[str] | None = None,
    ) -> tuple[InvertedSegment, PostingBuildSummary]:
        """Merge multiple inverted segments while dropping excluded or superseded articles."""
        blocked = excluded_article_ids or set()
        latest_doc_meta: dict[str, tuple[int, int, str, str, float]] = {}
        doc_term_tfs: dict[str, dict[str, float]] = {}

        for seg in segments:
            for aid, ver in seg.doc_versions.items():
                if aid in blocked:
                    continue
                prev = latest_doc_meta.get(aid)
                if prev is None or ver >= prev[0]:
                    latest_doc_meta[aid] = (
                        ver,
                        seg.doc_lengths.get(aid, 1),
                        seg.doc_titles.get(aid, ""),
                        seg.doc_channels.get(aid, "breaking"),
                        seg.doc_hot_scores.get(aid, 0.0),
                    )
                    doc_term_tfs[aid] = {}

        for seg in segments:
            for term, entries in seg.postings.items():
                for entry in entries:
                    if entry.article_id in blocked:
                        continue
                    meta = latest_doc_meta.get(entry.article_id)
                    if meta is not None and entry.version == meta[0]:
                        doc_term_tfs[entry.article_id][term] = entry.tf

        ordered_ids = sorted(latest_doc_meta)
        doc_count = len(ordered_ids)
        doc_lengths = {aid: latest_doc_meta[aid][1] for aid in ordered_ids}
        doc_versions = {aid: latest_doc_meta[aid][0] for aid in ordered_ids}
        doc_titles = {aid: latest_doc_meta[aid][2] for aid in ordered_ids}
        doc_channels = {aid: latest_doc_meta[aid][3] for aid in ordered_ids}
        doc_hot_scores = {aid: latest_doc_meta[aid][4] for aid in ordered_ids}

        len_acc = WelfordAccumulator()
        len_acc.update_many(float(doc_lengths[aid]) for aid in ordered_ids)
        len_snap = len_acc.snapshot()
        avg_dl = len_snap.mean if doc_count > 0 else 0.0

        all_terms = sorted({t for tf_map in doc_term_tfs.values() for t in tf_map})
        postings: dict[str, list[PostingEntry]] = {}
        term_stats: dict[str, TermStatistics] = {}

        for term in all_terms:
            present_ids = [aid for aid in ordered_ids if term in doc_term_tfs[aid]]
            df = len(present_ids)
            if df == 0:
                continue
            idf = compute_bm25_idf(doc_count, df)
            raw_weights: list[float] = []
            triples: list[tuple[str, float, float]] = []
            for aid in present_ids:
                tf = doc_term_tfs[aid][term]
                dl = doc_lengths[aid]
                norm_len = (dl / avg_dl) if avg_dl > 0.0 else 1.0
                denom = tf + self.bm25_k1 * (1.0 - self.bm25_b + self.bm25_b * norm_len)
                bm25_tf = ((tf * (self.bm25_k1 + 1.0)) / denom) if denom > 0.0 else 0.0
                raw_w = tf * max(idf, 1.0) if tf > 1e5 else bm25_tf * idf
                triples.append((aid, tf, raw_w))
                raw_weights.append(raw_w)

            zscores, weight_snap = compute_stabilized_zscores(raw_weights, floor=self.zscore_floor)
            postings[term] = [
                PostingEntry(
                    article_id=aid,
                    version=doc_versions[aid],
                    tf=tf_val,
                    tfidf_raw=raw_w,
                    zscore_weight=z_val,
                    doc_length=doc_lengths[aid],
                )
                for (aid, tf_val, raw_w), z_val in zip(triples, zscores)
            ]
            term_stats[term] = TermStatistics(term=term, df=df, idf=idf, weight_stats=weight_snap)

        merged = InvertedSegment(
            segment_id=target_segment_id,
            doc_count=doc_count,
            avg_doc_length=avg_dl,
            doc_lengths=doc_lengths,
            doc_versions=doc_versions,
            doc_titles=doc_titles,
            doc_channels=doc_channels,
            doc_hot_scores=doc_hot_scores,
            postings=postings,
            term_stats=term_stats,
            corpus_length_stats=len_snap,
            bm25_k1=self.bm25_k1,
            bm25_b=self.bm25_b,
        )
        return merged, self.summarize(merged)

    def summarize(self, segment: InvertedSegment) -> PostingBuildSummary:
        total_postings = sum(len(entries) for entries in segment.postings.values())
        ranked_terms = sorted(
            segment.term_stats.values(),
            key=lambda ts: (-ts.df, -ts.idf, ts.term),
        )
        return PostingBuildSummary(
            segment_id=segment.segment_id,
            doc_count=segment.doc_count,
            unique_terms=len(segment.postings),
            total_postings=total_postings,
            avg_doc_length=segment.avg_doc_length,
            doc_length_stddev=segment.corpus_length_stats.stddev,
            top_terms=[ts.term for ts in ranked_terms[:8]],
        )

    def from_snapshot_dict(self, data: dict[str, Any]) -> InvertedSegment:
        return InvertedSegment.from_dict(data)
