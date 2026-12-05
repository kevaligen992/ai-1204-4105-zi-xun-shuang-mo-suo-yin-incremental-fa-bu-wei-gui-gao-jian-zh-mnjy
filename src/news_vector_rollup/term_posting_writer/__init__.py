"""Public facade for incremental inverted term posting segment writing."""

from news_vector_rollup.term_posting_writer.contracts import (
    InvertedSegment,
    PostingBuildSummary,
    PostingEntry,
    TermStatistics,
    WelfordStatsSnapshot,
)
from news_vector_rollup.term_posting_writer.service import TermPostingWriterService

__all__ = [
    "InvertedSegment",
    "PostingBuildSummary",
    "PostingEntry",
    "TermPostingWriterService",
    "TermStatistics",
    "WelfordStatsSnapshot",
]
