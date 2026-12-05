"""Heterogeneous BM25 + quantized-vector rank fusion (TRAP-50) and safe eval (TRAP-43)."""

from __future__ import annotations

import math
import re
import unicodedata

from news_vector_rollup.dual_index_search.contracts import (
    EvalMetricsReport,
    FusionConfig,
    RankedNewsHit,
)
from news_vector_rollup.quant_vector_bucket.contracts import QuantVectorSegment
from news_vector_rollup.quant_vector_bucket.service import QuantVectorBucketService
from news_vector_rollup.term_posting_writer.contracts import InvertedSegment

_QUERY_LATIN_RE = re.compile(r"[a-z0-9_]+", re.IGNORECASE)
_QUERY_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")


def tokenize_query_text(query_text: str) -> list[str]:
    """Tokenize bilingual search query consistently with news posting terms."""
    normalized = unicodedata.normalize("NFKC", query_text).lower().strip()
    tokens: list[str] = []
    for m in _QUERY_LATIN_RE.finditer(normalized):
        tok = m.group(0)
        if len(tok) >= 2:
            tokens.append(tok)
    for m in _QUERY_CJK_RE.finditer(normalized):
        run = m.group(0)
        if len(run) == 1:
            tokens.append(run)
        else:
            for idx in range(len(run) - 1):
                tokens.append(run[idx : idx + 2])
            if 2 <= len(run) <= 4:
                tokens.append(run)
    return tokens


def calibrate_channel_scores(scores: dict[str, float]) -> dict[str, float]:
    """TRAP-50: Calibrate unbounded channel scores onto a comparable [0, 1] scale.

    Uses rank-preserving min-max calibration with single-score/constant-score protection
    so unbounded BM25 scores (which can range from 0 to 100+) never overwhelm cosine
    similarities bounded in [-1, 1].
    """
    if not scores:
        return {}
    vals = list(scores.values())
    vmin = min(vals)
    vmax = max(vals)
    span = vmax - vmin
    if span <= 1e-12:
        return {aid: (1.0 if val > 0.0 else 0.0) for aid, val in scores.items()}
    return {aid: (val - vmin) / span for aid, val in scores.items()}


def fuse_heterogeneous_channels(
    *,
    bm25_scores: dict[str, float],
    vector_scores: dict[str, float],
    candidate_meta: dict[str, tuple[int, str, str, str]],
    config: FusionConfig,
    top_k: int,
) -> list[RankedNewsHit]:
    """TRAP-50: Combine heterogeneous BM25 and quantized-cosine channels via RRF + calibration.

    Instead of summing raw unbounded BM25 with bounded cosine similarity, each channel
    is independently ranked (for Reciprocal Rank Fusion) and calibrated to [0, 1].
    """
    all_candidates = set(bm25_scores.keys()) | set(vector_scores.keys())
    if not all_candidates:
        return []

    bm25_positive = {aid: s for aid, s in bm25_scores.items() if s > 0.0}
    vector_valid = {aid: s for aid, s in vector_scores.items() if math.isfinite(s)}

    bm25_order = sorted(bm25_positive.items(), key=lambda item: (-item[1], item[0]))
    vector_order = sorted(vector_valid.items(), key=lambda item: (-item[1], item[0]))

    bm25_ranks = {aid: idx + 1 for idx, (aid, _) in enumerate(bm25_order)}
    vector_ranks = {aid: idx + 1 for idx, (aid, _) in enumerate(vector_order)}

    bm25_cal = calibrate_channel_scores(bm25_positive)
    vector_cal = calibrate_channel_scores(vector_valid)

    w_sum = config.lexical_weight + config.vector_weight
    w_lex = (config.lexical_weight / w_sum) if w_sum > 0.0 else 0.5
    w_vec = (config.vector_weight / w_sum) if w_sum > 0.0 else 0.5
    rrf_k = max(1, config.rrf_k)

    scored: list[tuple[float, str, float, float, float, float, int | None, int | None]] = []
    for aid in sorted(all_candidates):
        b_raw = bm25_scores.get(aid, 0.0)
        v_raw = vector_scores.get(aid, 0.0)
        b_cal = bm25_cal.get(aid, 0.0)
        v_cal = vector_cal.get(aid, 0.0)
        b_rank = bm25_ranks.get(aid)
        v_rank = vector_ranks.get(aid)

        rrf_lex = (1.0 / (rrf_k + b_rank)) if b_rank is not None else 0.0
        rrf_vec = (1.0 / (rrf_k + v_rank)) if v_rank is not None else 0.0
        rrf_max = 1.0 / (rrf_k + 1.0)
        rrf_norm = ((w_lex * rrf_lex) + (w_vec * rrf_vec)) / rrf_max

        if config.strategy == "rrf_only":
            fused = rrf_norm
        elif config.strategy == "calibrated_linear":
            fused = (w_lex * b_cal) + (w_vec * v_cal)
        else:
            cal_blend = (w_lex * b_cal) + (w_vec * v_cal)
            fused = 0.55 * rrf_norm + 0.45 * cal_blend

        scored.append((fused, aid, b_raw, b_cal, v_raw, v_cal, b_rank, v_rank))

    scored.sort(key=lambda item: (-item[0], -item[3], -item[5], item[1]))
    hits: list[RankedNewsHit] = []
    for idx, (fused, aid, b_raw, b_cal, v_raw, v_cal, b_rank, v_rank) in enumerate(scored[:top_k], start=1):
        ver, title, channel, seg_id = candidate_meta[aid]
        hits.append(
            RankedNewsHit(
                rank=idx,
                article_id=aid,
                version=ver,
                title=title,
                channel=channel,
                segment_id=seg_id,
                bm25_raw=b_raw,
                bm25_calibrated=b_cal,
                vector_cosine_raw=v_raw,
                vector_calibrated=v_cal,
                fused_score=fused,
                bm25_rank=b_rank,
                vector_rank=v_rank,
            )
        )
    return hits


def score_segments_dual_path(
    *,
    query_tokens: list[str],
    query_vector: list[float] | None,
    segments: list[tuple[str, InvertedSegment, QuantVectorSegment]],
    blocked_article_ids: set[str],
    quant_service: QuantVectorBucketService,
    channel_filter: str | None = None,
) -> tuple[dict[str, float], dict[str, float], dict[str, tuple[int, str, str, str]], int]:
    """Score active dual-index segments while filtering taken-down articles immediately."""
    latest_doc: dict[str, tuple[int, str, str, str]] = {}
    suppressed_ids: set[str] = set()

    for seg_id, inv_seg, _ in segments:
        for aid, ver in inv_seg.doc_versions.items():
            if aid in blocked_article_ids:
                suppressed_ids.add(aid)
                continue
            chan = inv_seg.doc_channels.get(aid, "breaking")
            if channel_filter and chan != channel_filter:
                continue
            prev = latest_doc.get(aid)
            if prev is None or ver >= prev[0]:
                latest_doc[aid] = (ver, inv_seg.doc_titles.get(aid, ""), chan, seg_id)

    bm25_scores: dict[str, float] = {}
    vector_scores: dict[str, float] = {}

    for seg_id, inv_seg, vec_seg in segments:
        if query_tokens:
            for term in set(query_tokens):
                entries = inv_seg.postings.get(term)
                if not entries:
                    continue
                for entry in entries:
                    meta = latest_doc.get(entry.article_id)
                    if meta is None or meta[0] != entry.version or meta[3] != seg_id:
                        continue
                    bm25_scores[entry.article_id] = bm25_scores.get(entry.article_id, 0.0) + entry.tfidf_raw

        if query_vector is not None:
            for aid, rec in vec_seg.records.items():
                meta = latest_doc.get(aid)
                if meta is None or meta[0] != rec.version or meta[3] != seg_id:
                    continue
                vector_scores[aid] = quant_service.score_record(query_vector, rec)

    return bm25_scores, vector_scores, latest_doc, len(suppressed_ids)


def evaluate_ranking_safe(
    ranked_article_ids: list[str],
    relevant_article_ids: list[str],
    *,
    k: int = 5,
) -> EvalMetricsReport:
    """TRAP-43: Empty-relevant safe Precision@K, Recall@K, NDCG@K, and MRR evaluator.

    When relevant_article_ids is empty (or no labeled positives exist), never divides by
    zero or fabricates 1.0/NaN; instead sets empty_relevant_guard=True, returns None for
    recall/NDCG/MRR, and reports status='no_relevant_labels'.
    """
    cutoff = max(1, k)
    top_ids = ranked_article_ids[:cutoff]
    rel_set = {aid for aid in relevant_article_ids if aid}
    rel_count = len(rel_set)
    retrieved_count = len(top_ids)

    if rel_count == 0:
        return EvalMetricsReport(
            k=cutoff,
            relevant_count=0,
            retrieved_count=retrieved_count,
            hits_at_k=0,
            precision_at_k=0.0,
            recall_at_k=None,
            ndcg_at_k=None,
            mrr=None,
            empty_relevant_guard=True,
            status="no_relevant_labels",
        )

    hits = 0
    dcg = 0.0
    mrr = 0.0
    for idx, aid in enumerate(top_ids, start=1):
        if aid in rel_set:
            hits += 1
            dcg += 1.0 / math.log2(idx + 1.0)
            if mrr == 0.0:
                mrr = 1.0 / float(idx)

    ideal_hits = min(rel_count, cutoff)
    idcg = sum(1.0 / math.log2(idx + 1.0) for idx in range(1, ideal_hits + 1))
    precision = hits / float(cutoff)
    recall = hits / float(rel_count)
    ndcg = (dcg / idcg) if idcg > 0.0 else 0.0

    return EvalMetricsReport(
        k=cutoff,
        relevant_count=rel_count,
        retrieved_count=retrieved_count,
        hits_at_k=hits,
        precision_at_k=precision,
        recall_at_k=recall,
        ndcg_at_k=ndcg,
        mrr=mrr,
        empty_relevant_guard=False,
        status="evaluated",
    )
