"""Bilingual tokenization, embedding sanitization, and TRAP-25 effective-interval conflict checks."""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from typing import Iterable

from news_vector_rollup.breaking_stream_intake.contracts import (
    EffectiveWindow,
    IntervalConflictRecord,
    NormalizedArticle,
    RawNewsEvent,
)

_LATIN_TOKEN_RE = re.compile(r"[a-z0-9_]+", re.IGNORECASE)
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
_STOP_WORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "的", "了", "在", "是", "和", "与", "将", "对", "中", "就",
    }
)


def tokenize_news_text(title: str, body: str) -> list[str]:
    """Tokenize mixed Chinese/English breaking news text with title emphasis."""
    tokens: list[str] = []
    for weight, segment in ((2, title), (1, body)):
        normalized = unicodedata.normalize("NFKC", segment).lower()
        seg_tokens: list[str] = []
        for match in _LATIN_TOKEN_RE.finditer(normalized):
            tok = match.group(0)
            if len(tok) >= 2 and tok not in _STOP_WORDS:
                seg_tokens.append(tok)
        for match in _CJK_RUN_RE.finditer(normalized):
            run = match.group(0)
            if len(run) == 1:
                if run not in _STOP_WORDS:
                    seg_tokens.append(run)
            else:
                for idx in range(len(run) - 1):
                    bigram = run[idx : idx + 2]
                    seg_tokens.append(bigram)
                if 2 <= len(run) <= 4:
                    seg_tokens.append(run)
        for _ in range(weight):
            tokens.extend(seg_tokens)
    return tokens


def compute_article_content_hash(event: RawNewsEvent) -> str:
    """Compute a stable SHA-256 fingerprint for article text, boosts, and vector."""
    canonical = json.dumps(
        {
            "article_id": event.article_id,
            "title": unicodedata.normalize("NFKC", event.title).strip(),
            "body": unicodedata.normalize("NFKC", event.body).strip(),
            "channel": event.channel,
            "embedding": [round(float(x), 6) for x in event.embedding],
            "term_boosts": {k: round(float(v), 6) for k, v in sorted(event.term_boosts.items())},
        },
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


def validate_raw_event(event: RawNewsEvent, expected_dim: int) -> list[str]:
    """Return a list of schema/numerical validation errors for a raw news event."""
    errors: list[str] = []
    if not event.article_id:
        errors.append("missing article_id")
    if event.version < 1:
        errors.append(f"invalid version {event.version}")
    if not event.title and not event.body:
        errors.append("empty title and body")
    if not math.isfinite(event.effective_from) or not math.isfinite(event.effective_to):
        errors.append("non-finite effective interval boundary")
    elif event.effective_from >= event.effective_to:
        errors.append(
            f"invalid effective interval [{event.effective_from}, {event.effective_to}): start >= end"
        )
    if len(event.embedding) != expected_dim:
        errors.append(f"embedding dimension {len(event.embedding)} != expected {expected_dim}")
    elif any(not math.isfinite(v) for v in event.embedding):
        errors.append("embedding contains NaN or Inf")
    if not math.isfinite(event.hot_score):
        errors.append("non-finite hot_score")
    for term, boost in event.term_boosts.items():
        if not term or not math.isfinite(boost):
            errors.append(f"invalid term_boost entry for {term!r}")
    return errors


def detect_interval_conflict(
    candidate: EffectiveWindow,
    existing_windows: Iterable[EffectiveWindow],
) -> tuple[str, IntervalConflictRecord | None]:
    """TRAP-25: Evaluate incoming article version against existing effective intervals.

    Returns ("accept", None), ("dedup", None), or ("conflict", IntervalConflictRecord).
    Overlapping effective intervals [effective_from, effective_to) for distinct versions
    or same-version content divergence are explicitly rejected instead of silently overwritten.
    """
    ordered = sorted(existing_windows, key=lambda w: (w.version, w.effective_from))
    for existing in ordered:
        if (
            existing.version == candidate.version
            and existing.content_hash == candidate.content_hash
            and math.isclose(existing.effective_from, candidate.effective_from, rel_tol=0.0, abs_tol=1e-6)
            and math.isclose(existing.effective_to, candidate.effective_to, rel_tol=0.0, abs_tol=1e-6)
        ):
            return "dedup", None
        if existing.version == candidate.version:
            return "conflict", IntervalConflictRecord(
                article_id=candidate.article_id,
                incoming_version=candidate.version,
                existing_version=existing.version,
                incoming_interval=(candidate.effective_from, candidate.effective_to),
                existing_interval=(existing.effective_from, existing.effective_to),
                reason="same_version_payload_or_window_divergence",
            )
        if existing.overlaps(candidate):
            return "conflict", IntervalConflictRecord(
                article_id=candidate.article_id,
                incoming_version=candidate.version,
                existing_version=existing.version,
                incoming_interval=(candidate.effective_from, candidate.effective_to),
                existing_interval=(existing.effective_from, existing.effective_to),
                reason="effective_interval_overlap",
            )
        if candidate.version > existing.version and candidate.effective_from < existing.effective_to:
            return "conflict", IntervalConflictRecord(
                article_id=candidate.article_id,
                incoming_version=candidate.version,
                existing_version=existing.version,
                incoming_interval=(candidate.effective_from, candidate.effective_to),
                existing_interval=(existing.effective_from, existing.effective_to),
                reason="non_monotonic_version_interval",
            )
        if candidate.version < existing.version and candidate.effective_to > existing.effective_from:
            return "conflict", IntervalConflictRecord(
                article_id=candidate.article_id,
                incoming_version=candidate.version,
                existing_version=existing.version,
                incoming_interval=(candidate.effective_from, candidate.effective_to),
                existing_interval=(existing.effective_from, existing.effective_to),
                reason="stale_version_window_inversion",
            )
    return "accept", None


def normalize_article(event: RawNewsEvent, content_hash: str) -> NormalizedArticle:
    """Build a NormalizedArticle after validation and interval conflict clearance."""
    tokens = tokenize_news_text(event.title, event.body)
    if not tokens:
        tokens = [event.article_id.lower()]
    return NormalizedArticle(
        article_id=event.article_id,
        version=event.version,
        title=unicodedata.normalize("NFKC", event.title).strip(),
        body=unicodedata.normalize("NFKC", event.body).strip(),
        channel=event.channel,
        publish_ts=event.publish_ts,
        effective_from=event.effective_from,
        effective_to=event.effective_to,
        tokens=tokens,
        embedding=[float(x) for x in event.embedding],
        hot_score=float(event.hot_score),
        content_hash=content_hash,
        term_boosts=dict(event.term_boosts),
    )
