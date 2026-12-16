"""Function-level speed profiling with inclusive/exclusive timing and worker merge.

Provides a typed ``@timed`` decorator and ``timer_scope`` context manager backed by
``time.perf_counter()``. Nested calls subtract child durations from the parent's
exclusive ``self_s`` while preserving inclusive ``total_s``. Worker snapshots can
be returned across ``ProcessPoolExecutor`` boundaries and merged into the parent
registry, and per-tile timings from Slurm array jobs can be aggregated to expose
min, median, p95, and max wall times.
"""

from __future__ import annotations

import functools
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Any, ParamSpec, TypeVar

import numpy as np

P = ParamSpec("P")
R = TypeVar("R")


@dataclass
class TimingRecord:
    """Accumulated runtime statistics for a single timed function or scope.

    Attributes:
        name: Qualified function or scope name (``module.function``).
        calls: Number of invocations.
        total_s: Inclusive elapsed wall time in seconds.
        self_s: Exclusive elapsed wall time in seconds (excluding nested ``@timed`` calls).
        min_ms: Minimum single-call inclusive duration in milliseconds.
        max_ms: Maximum single-call inclusive duration in milliseconds.
    """

    name: str
    calls: int = 0
    total_s: float = 0.0
    self_s: float = 0.0
    min_ms: float = float("inf")
    max_ms: float = 0.0

    @property
    def mean_ms(self) -> float:
        """Mean inclusive duration per call in milliseconds."""
        if self.calls <= 0:
            return 0.0
        return 1000.0 * self.total_s / float(self.calls)

    def add_sample(self, elapsed_s: float, child_s: float) -> None:
        """Record one completed call with inclusive duration and nested child time."""
        self.calls += 1
        self.total_s += elapsed_s
        self.self_s += max(elapsed_s - child_s, 0.0)
        ms = 1000.0 * elapsed_s
        if ms < self.min_ms:
            self.min_ms = ms
        if ms > self.max_ms:
            self.max_ms = ms

    def merge_from(self, other: TimingRecord) -> None:
        """Merge another ``TimingRecord`` (e.g., from a worker process) into this one."""
        if other.calls <= 0:
            return
        self.calls += other.calls
        self.total_s += other.total_s
        self.self_s += other.self_s
        if other.min_ms < self.min_ms:
            self.min_ms = other.min_ms
        if other.max_ms > self.max_ms:
            self.max_ms = other.max_ms

    def to_dict(self, wall_s: float | None = None) -> dict[str, Any]:
        """Serialize record to a JSON-safe dictionary with ``mean_ms`` and ``pct_wall``."""
        d = asdict(self)
        d["min_ms"] = 0.0 if self.calls == 0 or not np.isfinite(self.min_ms) else float(self.min_ms)
        d["max_ms"] = float(self.max_ms)
        d["mean_ms"] = float(self.mean_ms)
        if wall_s is not None and wall_s > 0.0:
            d["pct_wall"] = 100.0 * self.self_s / wall_s
        else:
            d["pct_wall"] = 0.0
        return d

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> TimingRecord:
        """Reconstruct a ``TimingRecord`` from a serialized snapshot dictionary."""
        calls = int(payload.get("calls", 0))
        return cls(
            name=str(payload["name"]),
            calls=calls,
            total_s=float(payload.get("total_s", 0.0)),
            self_s=float(payload.get("self_s", 0.0)),
            min_ms=float(payload.get("min_ms", float("inf"))) if calls > 0 else float("inf"),
            max_ms=float(payload.get("max_ms", 0.0)),
        )


class TimingRegistry:
    """Thread-safe registry tracking nested ``@timed`` call stacks and records."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled: bool = enabled
        self._lock = threading.Lock()
        self._records: dict[str, TimingRecord] = {}
        self._local = threading.local()
        self._t_start: float = time.perf_counter()

    def _stack(self) -> list[float]:
        stack: list[float] | None = getattr(self._local, "child_stack", None)
        if stack is None:
            stack = []
            self._local.child_stack = stack
        return stack

    def reset(self) -> None:
        """Clear all accumulated timing records and reset the wall clock origin."""
        with self._lock:
            self._records.clear()
            self._t_start = time.perf_counter()
        self._local.child_stack = []

    @property
    def wall_elapsed_s(self) -> float:
        """Wall time elapsed since the registry was created or last reset."""
        return max(time.perf_counter() - self._t_start, 1e-12)

    @contextmanager
    def scope(self, name: str) -> Iterator[None]:
        """Time a code block under ``name``, tracking exclusive child subtraction."""
        if not self.enabled:
            yield
            return
        stack = self._stack()
        stack.append(0.0)
        t0 = time.perf_counter()
        try:
            yield
        finally:
            dt = time.perf_counter() - t0
            child_s = stack.pop()
            if stack:
                stack[-1] += dt
            with self._lock:
                rec = self._records.get(name)
                if rec is None:
                    rec = TimingRecord(name=name)
                    self._records[name] = rec
                rec.add_sample(dt, child_s)

    def snapshot(self) -> dict[str, dict[str, Any]]:
        """Return a JSON- and pickle-safe snapshot of all recorded functions."""
        wall = self.wall_elapsed_s
        with self._lock:
            return {k: v.to_dict(wall_s=wall) for k, v in self._records.items()}

    def merge_snapshot(self, snap: dict[str, dict[str, Any]]) -> None:
        """Merge a serialized snapshot (e.g., from a worker process) into this registry."""
        with self._lock:
            for name, payload in snap.items():
                incoming = TimingRecord.from_dict(payload)
                rec = self._records.get(name)
                if rec is None:
                    self._records[name] = incoming
                else:
                    rec.merge_from(incoming)

    def summary_rows(self, wall_s: float | None = None) -> list[dict[str, Any]]:
        """Return timing records sorted descending by exclusive ``self_s``."""
        wall = wall_s if wall_s is not None else self.wall_elapsed_s
        with self._lock:
            rows = [rec.to_dict(wall_s=wall) for rec in self._records.values()]
        rows.sort(key=lambda r: float(r["self_s"]), reverse=True)
        return rows


_GLOBAL_REGISTRY = TimingRegistry(enabled=True)


def get_global_registry() -> TimingRegistry:
    """Return the process-wide ``TimingRegistry``."""
    return _GLOBAL_REGISTRY


def reset_global_timings(enabled: bool = True) -> None:
    """Reset the process-wide timing registry and optionally toggle profiling."""
    _GLOBAL_REGISTRY.enabled = enabled
    _GLOBAL_REGISTRY.reset()


def snapshot_global_timings() -> dict[str, dict[str, Any]]:
    """Capture a pickle/JSON-safe snapshot of the process-wide timing registry."""
    return _GLOBAL_REGISTRY.snapshot()


def merge_timing_snapshot(snap: dict[str, dict[str, Any]]) -> None:
    """Merge a worker timing snapshot into the process-wide timing registry."""
    _GLOBAL_REGISTRY.merge_snapshot(snap)


@contextmanager
def timer_scope(name: str, registry: TimingRegistry | None = None) -> Iterator[None]:
    """Context manager to time a named block in the global or given registry."""
    reg = _GLOBAL_REGISTRY if registry is None else registry
    with reg.scope(name):
        yield


def timed(
    func: Callable[P, R] | None = None,
    *,
    name: str | None = None,
    registry: TimingRegistry | None = None,
) -> Any:
    """Decorator recording inclusive/exclusive wall time for a function.

    Preserves exact type signatures via ``ParamSpec`` and supports pickle for
    top-level functions dispatched through ``ProcessPoolExecutor``.
    """

    def _decorate(fn: Callable[P, R]) -> Callable[P, R]:
        qual = name or f"{fn.__module__}.{fn.__qualname__}"

        @functools.wraps(fn)
        def _wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
            reg = _GLOBAL_REGISTRY if registry is None else registry
            if not reg.enabled:
                return fn(*args, **kwargs)
            with reg.scope(qual):
                return fn(*args, **kwargs)

        return _wrapped

    if func is not None:
        return _decorate(func)
    return _decorate


def aggregate_tile_timings(
    tile_snapshots: list[dict[str, dict[str, Any]]],
) -> dict[str, dict[str, float | int]]:
    """Aggregate per-tile timing snapshots into min, median, p95, and max summaries.

    Args:
        tile_snapshots: List of per-tile ``snapshot_global_timings()`` dicts.

    Returns:
        Dictionary keyed by function name with ``n_tiles``, ``total_calls``,
        ``sum_total_s``, ``sum_self_s``, ``min_total_s``, ``median_total_s``,
        ``p95_total_s``, and ``max_total_s``.
    """
    by_fn: dict[str, list[dict[str, Any]]] = {}
    for snap in tile_snapshots:
        for fn_name, rec in snap.items():
            by_fn.setdefault(fn_name, []).append(rec)

    summary: dict[str, dict[str, float | int]] = {}
    for fn_name, recs in sorted(by_fn.items()):
        totals = np.array([float(r.get("total_s", 0.0)) for r in recs], dtype=np.float64)
        selfs = np.array([float(r.get("self_s", 0.0)) for r in recs], dtype=np.float64)
        calls = int(sum(int(r.get("calls", 0)) for r in recs))
        summary[fn_name] = {
            "n_tiles": len(recs),
            "total_calls": calls,
            "sum_total_s": float(np.sum(totals)),
            "sum_self_s": float(np.sum(selfs)),
            "min_total_s": float(np.min(totals)),
            "median_total_s": float(np.median(totals)),
            "p95_total_s": float(np.percentile(totals, 95.0)),
            "max_total_s": float(np.max(totals)),
        }
    return summary


def format_timing_table(
    rows: list[dict[str, Any]] | None = None,
    *,
    wall_s: float | None = None,
    max_rows: int = 25,
) -> str:
    """Format a compact, human-readable timing breakdown table sorted by ``self_s``."""
    data = _GLOBAL_REGISTRY.summary_rows(wall_s=wall_s) if rows is None else rows
    if not data:
        return "(no @timed functions recorded)"
    shown = data[:max_rows]
    name_w = max(len("Function"), *(len(str(r["name"])) for r in shown))
    header = (
        f"{'Function':<{name_w}} | {'Calls':>6} | {'Total (s)':>9} | "
        f"{'Self (s)':>8} | {'Mean (ms)':>9} | {'% Wall':>6}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for r in shown:
        lines.append(
            f"{str(r['name']):<{name_w}} | {int(r['calls']):>6d} | "
            f"{float(r['total_s']):>9.3f} | {float(r['self_s']):>8.3f} | "
            f"{float(r['mean_ms']):>9.2f} | {float(r['pct_wall']):>5.1f}%"
        )
    return "\n".join(lines)
