"""Layer 0 utilities: configs, parameters, data products, timing, and atomic I/O."""

from __future__ import annotations

from redmapper_selfunc.utils.timing import (
    TimingRecord,
    TimingRegistry,
    aggregate_tile_timings,
    format_timing_table,
    get_global_registry,
    merge_timing_snapshot,
    reset_global_timings,
    snapshot_global_timings,
    timed,
    timer_scope,
)

__all__ = [
    "TimingRecord",
    "TimingRegistry",
    "aggregate_tile_timings",
    "format_timing_table",
    "get_global_registry",
    "merge_timing_snapshot",
    "reset_global_timings",
    "snapshot_global_timings",
    "timed",
    "timer_scope",
]
