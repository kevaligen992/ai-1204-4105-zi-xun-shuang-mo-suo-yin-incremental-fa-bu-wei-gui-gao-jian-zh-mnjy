"""Public facade for compliance takedown watermark barrier and optimistic version locking."""

from news_vector_rollup.takedown_barrier.contracts import (
    BarrierSnapshot,
    OptimisticLockResult,
    TakedownCommand,
    TakedownRecord,
)
from news_vector_rollup.takedown_barrier.service import TakedownBarrierService

__all__ = [
    "BarrierSnapshot",
    "OptimisticLockResult",
    "TakedownBarrierService",
    "TakedownCommand",
    "TakedownRecord",
]
