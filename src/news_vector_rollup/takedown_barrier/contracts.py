"""Data contracts for compliance takedown watermarks and optimistic publish locks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class TakedownCommand:
    """Operator request to immediately suppress an article from search and future rollups."""

    article_id: str
    reason: str
    operator_id: str = "compliance-bot"
    severity: str = "P0"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TakedownCommand:
        return cls(
            article_id=str(data.get("article_id", "")).strip(),
            reason=str(data.get("reason", "policy_violation")).strip() or "policy_violation",
            operator_id=str(data.get("operator_id", "compliance-bot")).strip() or "compliance-bot",
            severity=str(data.get("severity", "P0")).strip() or "P0",
        )


@dataclass(frozen=True)
class TakedownRecord:
    """Persisted takedown event bound to a monotonically increasing watermark."""

    watermark: int
    article_id: str
    reason: str
    operator_id: str
    severity: str
    created_at: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "watermark": self.watermark,
            "article_id": self.article_id,
            "reason": self.reason,
            "operator_id": self.operator_id,
            "severity": self.severity,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class BarrierSnapshot:
    """Current compliance watermark, lock version, and blocked article set."""

    takedown_watermark: int
    lock_version: int
    active_generation: int
    blocked_article_ids: frozenset[str] = field(default_factory=frozenset)
    records: list[TakedownRecord] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "takedown_watermark": self.takedown_watermark,
            "lock_version": self.lock_version,
            "active_generation": self.active_generation,
            "blocked_count": len(self.blocked_article_ids),
            "blocked_article_ids": sorted(self.blocked_article_ids),
            "records": [r.to_dict() for r in self.records],
        }


@dataclass(frozen=True)
class OptimisticLockResult:
    """Outcome of a CAS version/watermark transition on control_state."""

    previous_lock_version: int
    new_lock_version: int
    takedown_watermark: int
    active_generation: int
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "previous_lock_version": self.previous_lock_version,
            "new_lock_version": self.new_lock_version,
            "takedown_watermark": self.takedown_watermark,
            "active_generation": self.active_generation,
            "reason": self.reason,
        }
