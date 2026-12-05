"""Data contracts for breaking news stream parsing, normalization, and interval checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class EffectiveWindow:
    """Half-open effective time interval [effective_from, effective_to) for an article version."""

    article_id: str
    version: int
    effective_from: float
    effective_to: float
    content_hash: str

    def overlaps(self, other: EffectiveWindow) -> bool:
        return self.effective_from < other.effective_to and other.effective_from < self.effective_to

    def to_dict(self) -> dict[str, Any]:
        return {
            "article_id": self.article_id,
            "version": self.version,
            "effective_from": self.effective_from,
            "effective_to": self.effective_to,
            "content_hash": self.content_hash,
        }


@dataclass(frozen=True)
class RawNewsEvent:
    """Raw incoming breaking news event payload prior to normalization."""

    article_id: str
    version: int
    title: str
    body: str
    channel: str
    publish_ts: float
    effective_from: float
    effective_to: float
    embedding: list[float]
    hot_score: float = 0.0
    term_boosts: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> RawNewsEvent:
        publish_ts = float(raw.get("publish_ts", 0.0))
        eff_from = float(raw.get("effective_from", publish_ts))
        eff_to = float(raw.get("effective_to", eff_from + 86400.0))
        boosts = {str(k): float(v) for k, v in (raw.get("term_boosts") or {}).items()}
        return cls(
            article_id=str(raw.get("article_id", "")).strip(),
            version=int(raw.get("version", 1)),
            title=str(raw.get("title", "")).strip(),
            body=str(raw.get("body", "")).strip(),
            channel=str(raw.get("channel", "breaking")).strip() or "breaking",
            publish_ts=publish_ts,
            effective_from=eff_from,
            effective_to=eff_to,
            embedding=[float(x) for x in (raw.get("embedding") or [])],
            hot_score=float(raw.get("hot_score", 0.0)),
            term_boosts=boosts,
        )


@dataclass(frozen=True)
class NormalizedArticle:
    """Validated and tokenized news article ready for dual-index writing."""

    article_id: str
    version: int
    title: str
    body: str
    channel: str
    publish_ts: float
    effective_from: float
    effective_to: float
    tokens: list[str]
    embedding: list[float]
    hot_score: float
    content_hash: str
    term_boosts: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "article_id": self.article_id,
            "version": self.version,
            "title": self.title,
            "body": self.body,
            "channel": self.channel,
            "publish_ts": self.publish_ts,
            "effective_from": self.effective_from,
            "effective_to": self.effective_to,
            "tokens": list(self.tokens),
            "embedding": list(self.embedding),
            "hot_score": self.hot_score,
            "content_hash": self.content_hash,
            "term_boosts": dict(self.term_boosts),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NormalizedArticle:
        return cls(
            article_id=str(data["article_id"]),
            version=int(data["version"]),
            title=str(data["title"]),
            body=str(data["body"]),
            channel=str(data.get("channel", "breaking")),
            publish_ts=float(data.get("publish_ts", 0.0)),
            effective_from=float(data.get("effective_from", 0.0)),
            effective_to=float(data.get("effective_to", 86400.0)),
            tokens=[str(t) for t in data.get("tokens", [])],
            embedding=[float(v) for v in data.get("embedding", [])],
            hot_score=float(data.get("hot_score", 0.0)),
            content_hash=str(data["content_hash"]),
            term_boosts={str(k): float(v) for k, v in (data.get("term_boosts") or {}).items()},
        )


@dataclass(frozen=True)
class IntervalConflictRecord:
    """Diagnostic record describing a rejected effective-interval or version conflict."""

    article_id: str
    incoming_version: int
    existing_version: int
    incoming_interval: tuple[float, float]
    existing_interval: tuple[float, float]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "article_id": self.article_id,
            "incoming_version": self.incoming_version,
            "existing_version": self.existing_version,
            "incoming_interval": list(self.incoming_interval),
            "existing_interval": list(self.existing_interval),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class IntakeBatchResult:
    """Result summary for an ingested breaking news micro-batch."""

    accepted: list[NormalizedArticle]
    dedup_skipped: list[str]
    conflicts: list[IntervalConflictRecord]
    invalid_records: list[dict[str, Any]]

    def to_summary(self) -> dict[str, Any]:
        return {
            "accepted_count": len(self.accepted),
            "dedup_skipped_count": len(self.dedup_skipped),
            "conflict_count": len(self.conflicts),
            "invalid_count": len(self.invalid_records),
            "accepted_article_ids": [a.article_id for a in self.accepted],
            "dedup_skipped": list(self.dedup_skipped),
            "conflicts": [c.to_dict() for c in self.conflicts],
            "invalid_records": list(self.invalid_records),
        }


PREPARE_ACCEPTED = "accepted"
PREPARE_DEDUP = "dedup"
PREPARE_CONFLICT = "conflict"
PREPARE_INVALID = "invalid"


@dataclass(frozen=True)
class PreparedRecord:
    """Per-record evaluation outcome used by the resumable batch publish gateway.

    Unlike ``IntakeBatchResult`` this preserves the original batch index and the
    normalized article (when valid) so a retry can rebuild the same deterministic
    segment without re-running interval persistence and hitting same-window dedup.
    """

    index: int
    status: str
    article_id: str = ""
    version: int = 0
    content_hash: str = ""
    article: NormalizedArticle | None = None
    window: EffectiveWindow | None = None
    conflict: IntervalConflictRecord | None = None
    errors: list[str] = field(default_factory=list)

    @property
    def publishable(self) -> bool:
        return self.status in (PREPARE_ACCEPTED, PREPARE_DEDUP) and self.article is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "status": self.status,
            "article_id": self.article_id,
            "version": self.version,
            "content_hash": self.content_hash,
            "article": self.article.to_dict() if self.article is not None else None,
            "window": self.window.to_dict() if self.window is not None else None,
            "conflict": self.conflict.to_dict() if self.conflict is not None else None,
            "errors": list(self.errors),
        }


@dataclass(frozen=True)
class PreparationResult:
    """Read-only evaluation of a raw batch: per-record decisions plus new windows."""

    records: list[PreparedRecord]
    new_windows: list[EffectiveWindow]

    @property
    def accepted_articles(self) -> list[NormalizedArticle]:
        return [p.article for p in self.records if p.status == PREPARE_ACCEPTED and p.article is not None]

    @property
    def publishable_records(self) -> list[PreparedRecord]:
        return [p for p in self.records if p.publishable]

    def to_summary(self) -> dict[str, Any]:
        return {
            "total": len(self.records),
            "accepted_count": sum(1 for p in self.records if p.status == PREPARE_ACCEPTED),
            "dedup_count": sum(1 for p in self.records if p.status == PREPARE_DEDUP),
            "conflict_count": sum(1 for p in self.records if p.status == PREPARE_CONFLICT),
            "invalid_count": sum(1 for p in self.records if p.status == PREPARE_INVALID),
        }
