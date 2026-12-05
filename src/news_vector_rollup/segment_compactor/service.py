"""Service facade for compacting incremental segments under compliance watermarks."""

from __future__ import annotations

from news_vector_rollup.core.segment_db import SegmentStore, ValidationError
from news_vector_rollup.quant_vector_bucket.service import QuantVectorBucketService
from news_vector_rollup.segment_compactor.contracts import (
    CompactionConfig,
    CompactionOutcome,
    DualIndexSegmentPayload,
)
from news_vector_rollup.segment_compactor.rollup_merger import (
    WatermarkAwareCompactionCache,
    execute_dual_index_merge,
)
from news_vector_rollup.takedown_barrier.service import TakedownBarrierService
from news_vector_rollup.term_posting_writer.service import TermPostingWriterService


class SegmentCompactorService:
    """Orchestrates segment rollup compaction, physical takedown purge, and cache invalidation."""

    def __init__(
        self,
        store: SegmentStore,
        barrier_service: TakedownBarrierService,
        posting_service: TermPostingWriterService,
        quant_service: QuantVectorBucketService,
        config: CompactionConfig | None = None,
    ) -> None:
        self.store = store
        self.barrier_service = barrier_service
        self.posting_service = posting_service
        self.quant_service = quant_service
        self.config = config or CompactionConfig()
        self.cache = WatermarkAwareCompactionCache(capacity=self.config.cache_capacity)

    def update_config(self, new_config: CompactionConfig) -> int:
        """Replace compaction config and immediately invalidate stale cache entries (TRAP-54)."""
        self.config = new_config
        self.posting_service = TermPostingWriterService(
            bm25_k1=new_config.bm25_k1,
            bm25_b=new_config.bm25_b,
            zscore_floor=self.posting_service.zscore_floor,
        )
        self.quant_service = QuantVectorBucketService(
            dim=self.quant_service.dim,
            mode=new_config.quant_mode,
            scale_floor=self.quant_service.scale_floor,
            preserve_zero_point=self.quant_service.preserve_zero_point,
        )
        snap = self.barrier_service.get_snapshot()
        return self.cache.invalidate_stale(
            min_watermark=snap.takedown_watermark,
            active_config_hash=new_config.config_hash(),
        )

    def load_segment_payload(self, segment_id: str) -> DualIndexSegmentPayload:
        raw = self.store.read_snapshot(segment_id)
        return DualIndexSegmentPayload.from_dict(raw)

    def compact_segments(
        self,
        source_segment_ids: list[str],
        *,
        target_segment_id: str | None = None,
        config_override: CompactionConfig | None = None,
    ) -> CompactionOutcome:
        if not source_segment_ids:
            raise ValidationError("At least one source segment is required for compaction")
        ordered_ids = list(dict.fromkeys(source_segment_ids))
        source_payloads = [self.load_segment_payload(sid) for sid in ordered_ids]

        barrier = self.barrier_service.get_snapshot()
        active_cfg = config_override or self.config
        if config_override is not None and config_override.config_hash() != self.config.config_hash():
            self.update_config(config_override)

        seg_id = target_segment_id or (
            f"seg_rollup_wm{barrier.takedown_watermark}_{active_cfg.config_hash()[:6]}_{len(ordered_ids)}"
        )
        return execute_dual_index_merge(
            target_segment_id=seg_id,
            source_payloads=source_payloads,
            blocked_article_ids=set(barrier.blocked_article_ids),
            takedown_watermark=barrier.takedown_watermark,
            config=active_cfg,
            cache=self.cache,
            posting_service=self.posting_service,
            quant_service=self.quant_service,
        )

    def cache_stats(self) -> dict[str, int]:
        return self.cache.stats()
