"""Compaction cache with TRAP-54 invalidation and takedown-aware dual-index merging."""

from __future__ import annotations

from collections import OrderedDict

from news_vector_rollup.quant_vector_bucket.service import QuantVectorBucketService
from news_vector_rollup.segment_compactor.contracts import (
    CompactionCacheKey,
    CompactionConfig,
    CompactionOutcome,
    DualIndexSegmentPayload,
)
from news_vector_rollup.term_posting_writer.service import TermPostingWriterService


class WatermarkAwareCompactionCache:
    """TRAP-54: LRU cache keyed by (segments, takedown_watermark, config_hash).

    Whenever the takedown watermark advances or compactor/quantization configuration
    changes, all stale entries belonging to superseded watermarks or mismatched config
    hashes are actively evicted so stale rolled-up segments are never served.
    """

    def __init__(self, capacity: int = 32) -> None:
        self.capacity = max(1, capacity)
        self._entries: OrderedDict[CompactionCacheKey, DualIndexSegmentPayload] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def invalidate_stale(self, *, min_watermark: int, active_config_hash: str) -> int:
        stale_keys = [
            key
            for key in self._entries
            if key.takedown_watermark < min_watermark or key.config_hash != active_config_hash
        ]
        for key in stale_keys:
            del self._entries[key]
        self.evictions += len(stale_keys)
        return len(stale_keys)

    def get(self, key: CompactionCacheKey) -> DualIndexSegmentPayload | None:
        item = self._entries.get(key)
        if item is None:
            self.misses += 1
            return None
        self._entries.move_to_end(key)
        self.hits += 1
        return item

    def put(self, key: CompactionCacheKey, payload: DualIndexSegmentPayload) -> None:
        if key in self._entries:
            self._entries.move_to_end(key)
        self._entries[key] = payload
        while len(self._entries) > self.capacity:
            self._entries.popitem(last=False)
            self.evictions += 1

    def clear(self) -> int:
        count = len(self._entries)
        self._entries.clear()
        self.evictions += count
        return count

    def stats(self) -> dict[str, int]:
        return {
            "size": len(self._entries),
            "capacity": self.capacity,
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
        }


def execute_dual_index_merge(
    *,
    target_segment_id: str,
    source_payloads: list[DualIndexSegmentPayload],
    blocked_article_ids: set[str],
    takedown_watermark: int,
    config: CompactionConfig,
    cache: WatermarkAwareCompactionCache,
    posting_service: TermPostingWriterService,
    quant_service: QuantVectorBucketService,
) -> CompactionOutcome:
    """Merge dual-index segments, purge taken-down articles, and maintain cache coherence."""
    source_ids = tuple(p.segment_id for p in source_payloads)
    cfg_hash = config.config_hash()
    invalidated = cache.invalidate_stale(
        min_watermark=takedown_watermark,
        active_config_hash=cfg_hash,
    )
    cache_key = CompactionCacheKey(
        source_segment_ids=source_ids,
        takedown_watermark=takedown_watermark,
        config_hash=cfg_hash,
    )

    cached = cache.get(cache_key)
    if cached is not None:
        return CompactionOutcome(
            compacted_segment_id=cached.segment_id,
            source_segment_ids=list(source_ids),
            takedown_watermark=takedown_watermark,
            config_hash=cfg_hash,
            kept_doc_count=cached.inverted.doc_count,
            purged_article_ids=list(cached.purged_article_ids),
            cache_hit=True,
            invalidated_entries=invalidated,
            payload=cached,
            notes=["served_from_watermark_valid_cache"],
        )

    all_source_docs: set[str] = set()
    for sp in source_payloads:
        all_source_docs.update(sp.inverted.doc_versions.keys())
        all_source_docs.update(sp.vectors.records.keys())

    effective_blocked = blocked_article_ids if config.purge_taken_down else set()
    purged_ids = sorted(all_source_docs & effective_blocked)

    merged_inv, _ = posting_service.merge_segments(
        target_segment_id=target_segment_id,
        segments=[sp.inverted for sp in source_payloads],
        excluded_article_ids=effective_blocked,
    )
    merged_vec, _ = quant_service.merge_segments(
        target_segment_id=target_segment_id,
        segments=[sp.vectors for sp in source_payloads],
        excluded_article_ids=effective_blocked,
        target_mode=config.quant_mode,
    )

    compacted_payload = DualIndexSegmentPayload(
        segment_id=target_segment_id,
        kind="compacted",
        takedown_watermark=takedown_watermark,
        source_segment_ids=list(source_ids),
        purged_article_ids=purged_ids,
        config_hash=cfg_hash,
        inverted=merged_inv,
        vectors=merged_vec,
    )
    cache.put(cache_key, compacted_payload)

    notes = [f"merged_{len(source_payloads)}_segments"]
    if purged_ids:
        notes.append(f"physically_purged_{len(purged_ids)}_takedown_articles")
    if invalidated > 0:
        notes.append(f"invalidated_{invalidated}_stale_cache_entries")

    return CompactionOutcome(
        compacted_segment_id=target_segment_id,
        source_segment_ids=list(source_ids),
        takedown_watermark=takedown_watermark,
        config_hash=cfg_hash,
        kept_doc_count=merged_inv.doc_count,
        purged_article_ids=purged_ids,
        cache_hit=False,
        invalidated_entries=invalidated,
        payload=compacted_payload,
        notes=notes,
    )
