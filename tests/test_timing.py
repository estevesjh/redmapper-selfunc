"""Tests for @timed inclusive/exclusive accounting, worker merge, and tile aggregation."""

from __future__ import annotations

import time

from redmapper_selfunc.utils.timing import (
    TimingRegistry,
    aggregate_tile_timings,
    format_timing_table,
    timed,
    timer_scope,
)


def test_timed_inclusive_vs_exclusive() -> None:
    reg = TimingRegistry(enabled=True)

    @timed(name="child_fn", registry=reg)
    def child() -> int:
        time.sleep(0.025)
        return 1

    @timed(name="parent_fn", registry=reg)
    def parent() -> int:
        time.sleep(0.010)
        return child() + child()

    assert parent() == 2
    snap = reg.snapshot()
    assert snap["child_fn"]["calls"] == 2
    assert snap["parent_fn"]["calls"] == 1
    assert snap["parent_fn"]["total_s"] >= snap["child_fn"]["total_s"]
    # Exclusive self_s of parent should exclude the two 25ms child calls
    assert snap["parent_fn"]["self_s"] < snap["child_fn"]["total_s"]
    assert snap["child_fn"]["self_s"] > 0.040


def test_worker_snapshot_merge_and_tile_aggregation() -> None:
    parent_reg = TimingRegistry(enabled=True)
    worker_a = TimingRegistry(enabled=True)
    worker_b = TimingRegistry(enabled=True)

    with timer_scope("stage_x", registry=worker_a):
        time.sleep(0.010)
    with timer_scope("stage_x", registry=worker_b):
        time.sleep(0.020)

    snap_a = worker_a.snapshot()
    snap_b = worker_b.snapshot()
    parent_reg.merge_snapshot(snap_a)
    parent_reg.merge_snapshot(snap_b)

    rows = parent_reg.summary_rows()
    assert len(rows) == 1
    assert rows[0]["calls"] == 2
    assert rows[0]["total_s"] >= 0.025

    agg = aggregate_tile_timings([snap_a, snap_b])
    assert agg["stage_x"]["n_tiles"] == 2
    assert agg["stage_x"]["max_total_s"] >= agg["stage_x"]["min_total_s"]

    table = format_timing_table(rows)
    assert "stage_x" in table
