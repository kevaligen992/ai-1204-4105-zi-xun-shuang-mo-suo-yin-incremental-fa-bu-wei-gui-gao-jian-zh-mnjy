"""Data contracts for generation journal ledger and compliance rollback receipts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class GenerationEntry:
    """Immutable SQLite WAL journal record of an active segment set transition."""

    generation_id: int
    parent_generation_id: int
    action: str
    active_segment_ids: list[str]
    takedown_watermark: int
    lock_version: int
    config_hash: str
    summary: dict[str, Any]
    created_at: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "generation_id": self.generation_id,
            "parent_generation_id": self.parent_generation_id,
            "action": self.action,
            "active_segment_ids": list(self.active_segment_ids),
            "takedown_watermark": self.takedown_watermark,
            "lock_version": self.lock_version,
            "config_hash": self.config_hash,
            "summary": dict(self.summary),
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class ComplianceRollbackReceipt:
    """Signed audit receipt issued whenever the active segment generation rolls back."""

    rollback_generation_id: int
    from_generation_id: int
    restored_from_generation_id: int
    active_segment_ids: list[str]
    current_takedown_watermark: int
    target_original_watermark: int
    masked_taken_down_articles: list[str]
    verified_segment_checksums: dict[str, str]
    compliance_passed: bool
    receipt_digest: str
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rollback_generation_id": self.rollback_generation_id,
            "from_generation_id": self.from_generation_id,
            "restored_from_generation_id": self.restored_from_generation_id,
            "active_segment_ids": list(self.active_segment_ids),
            "current_takedown_watermark": self.current_takedown_watermark,
            "target_original_watermark": self.target_original_watermark,
            "masked_taken_down_articles": list(self.masked_taken_down_articles),
            "verified_segment_checksums": dict(self.verified_segment_checksums),
            "compliance_passed": self.compliance_passed,
            "receipt_digest": self.receipt_digest,
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class JournalOverview:
    """High-level status snapshot of the generation journal and active segments."""

    active_generation_id: int
    takedown_watermark: int
    lock_version: int
    active_segment_ids: list[str]
    total_generations: int
    generations: list[GenerationEntry]

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_generation_id": self.active_generation_id,
            "takedown_watermark": self.takedown_watermark,
            "lock_version": self.lock_version,
            "active_segment_ids": list(self.active_segment_ids),
            "total_generations": self.total_generations,
            "generations": [g.to_dict() for g in self.generations],
        }
