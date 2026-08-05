"""Small Linux host-resource guardrails for long Trainium jobs.

The Neuron compiler is a host process.  A graph compile can therefore exhaust
system RAM even when accelerator HBM is healthy.  These helpers intentionally
depend only on the standard library so they can run before importing a model or
starting a compiler.
"""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping


GIB = 1024**3
WATCHDOG_EXIT_CODE = 86


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _read_keyed_bytes(path: Path, *, suffix_multiplier: int = 1) -> dict[str, int]:
    values: dict[str, int] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (FileNotFoundError, PermissionError, OSError):
        return values
    for line in lines:
        key, separator, raw = line.partition(":")
        if not separator:
            continue
        fields = raw.strip().split()
        if not fields:
            continue
        try:
            values[key] = int(fields[0]) * suffix_multiplier
        except ValueError:
            continue
    return values


def _read_int_or_max(path: Path) -> int | str | None:
    try:
        value = path.read_text(encoding="utf-8").strip()
    except (FileNotFoundError, PermissionError, OSError):
        return None
    if value == "max":
        return value
    try:
        return int(value)
    except ValueError:
        return None


def _read_space_ints(path: Path) -> dict[str, int]:
    values: dict[str, int] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (FileNotFoundError, PermissionError, OSError):
        return values
    for line in lines:
        fields = line.split()
        if len(fields) == 2:
            try:
                values[fields[0]] = int(fields[1])
            except ValueError:
                pass
    return values


def host_memory_bytes() -> dict[str, int | None]:
    """Return Linux host memory totals without importing psutil."""
    values = _read_keyed_bytes(Path("/proc/meminfo"), suffix_multiplier=1024)
    return {
        "total": values.get("MemTotal"),
        "available": values.get("MemAvailable"),
    }


def process_rss_bytes() -> int | None:
    """Return current RSS from procfs (not the historical ru_maxrss peak)."""
    values = _read_keyed_bytes(Path("/proc/self/status"), suffix_multiplier=1024)
    return values.get("VmRSS")


def _current_cgroup_v2_dir(
    *,
    proc_cgroup: Path = Path("/proc/self/cgroup"),
    mount: Path = Path("/sys/fs/cgroup"),
) -> Path | None:
    """Resolve this process's unified cgroup rather than the hierarchy root."""
    try:
        lines = proc_cgroup.read_text(encoding="utf-8").splitlines()
    except (FileNotFoundError, PermissionError, OSError):
        return None
    for line in lines:
        fields = line.split(":", 2)
        if len(fields) != 3:
            continue
        hierarchy, controllers, relative = fields
        if hierarchy == "0" and not controllers:
            return mount / relative.lstrip("/")
    return None


def cgroup_memory_bytes() -> dict[str, object]:
    """Return memory controls for this process's cgroup-v2 leaf."""
    directory = _current_cgroup_v2_dir()
    if directory is None:
        return {
            "path": None,
            "resolved": False,
            "current": None,
            "high": None,
            "max": None,
            "swap_max": None,
            "peak": None,
            "oom_group": None,
            "events": {},
        }
    return {
        "path": str(directory),
        "resolved": True,
        "current": _read_int_or_max(directory / "memory.current"),
        "high": _read_int_or_max(directory / "memory.high"),
        "max": _read_int_or_max(directory / "memory.max"),
        "swap_max": _read_int_or_max(directory / "memory.swap.max"),
        "peak": _read_int_or_max(directory / "memory.peak"),
        "oom_group": _read_int_or_max(directory / "memory.oom.group"),
        "events": _read_space_ints(directory / "memory.events"),
    }


def resource_snapshot(paths: Mapping[str, Path] | None = None) -> dict[str, object]:
    memory = host_memory_bytes()
    disks: dict[str, dict[str, int | str]] = {}
    for name, path in (paths or {}).items():
        resolved = Path(path).expanduser().resolve()
        probe = resolved
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        usage = shutil.disk_usage(probe)
        disks[name] = {
            "path": str(resolved),
            "probe_path": str(probe),
            "free_bytes": usage.free,
            "total_bytes": usage.total,
        }
    return {
        "utc": datetime.now(timezone.utc).isoformat(),
        "pid": os.getpid(),
        "process_rss_bytes": process_rss_bytes(),
        "host_memory_total_bytes": memory["total"],
        "host_memory_available_bytes": memory["available"],
        "cgroup_memory": cgroup_memory_bytes(),
        "disk": disks,
    }


def emit_snapshot(
    event: str,
    *,
    rank: int,
    paths: Mapping[str, Path] | None = None,
    extra: Mapping[str, object] | None = None,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "event": event,
        "rank": rank,
        **resource_snapshot(paths),
    }
    if extra:
        payload.update(extra)
    print(json.dumps(payload, sort_keys=True), flush=True)
    return payload


def append_snapshot(
    path: Path,
    event: str,
    *,
    rank: int,
    paths: Mapping[str, Path] | None = None,
    extra: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Append and fsync one durable resource record."""
    payload: dict[str, object] = {
        "event": event,
        "rank": rank,
        **resource_snapshot(paths),
    }
    if extra:
        payload.update(extra)
    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    _fsync_directory(path.parent)
    return payload


def require_resources(
    *,
    min_available_memory_gib: float,
    min_free_disk_gib: float,
    paths: Mapping[str, Path] | None,
    rank: int,
    event: str,
    emit: bool = True,
) -> dict[str, object]:
    """Log and fail before starting another expensive unit of work."""
    snapshot = (
        emit_snapshot(event, rank=rank, paths=paths)
        if emit
        else resource_snapshot(paths)
    )
    errors: list[str] = []
    available = snapshot["host_memory_available_bytes"]
    if (
        min_available_memory_gib > 0
        and isinstance(available, int)
        and available < min_available_memory_gib * GIB
    ):
        errors.append(
            f"host MemAvailable is {available / GIB:.1f} GiB, below the "
            f"{min_available_memory_gib:.1f}-GiB safety floor"
        )
    if min_free_disk_gib > 0:
        for name, disk in snapshot["disk"].items():
            free = disk["free_bytes"]
            if isinstance(free, int) and free < min_free_disk_gib * GIB:
                errors.append(
                    f"{name} disk has {free / GIB:.1f} GiB free, below the "
                    f"{min_free_disk_gib:.1f}-GiB safety floor"
                )
    if errors:
        raise RuntimeError("; ".join(errors))
    return snapshot


def require_guarded_cgroup(
    *,
    guard_token: str | None,
    min_host_reserve_gib: float,
    rank: int,
    emit: bool = True,
) -> dict[str, object]:
    """Fail closed unless a compiled run is inside the launcher's cgroup.

    A finite cgroup limit is the final protection if compiler memory grows
    faster than the polling watchdog can react.
    """
    snapshot = (
        emit_snapshot("guarded_cgroup_preflight", rank=rank)
        if emit
        else resource_snapshot()
    )
    errors: list[str] = []
    if guard_token is None or len(guard_token) < 16:
        errors.append("missing GPN_TRAINIUM_GUARD_TOKEN; use the safe launcher")
    cgroup = snapshot["cgroup_memory"]
    if not isinstance(cgroup, dict) or not cgroup.get("resolved"):
        errors.append("the current cgroup-v2 leaf could not be resolved")
    else:
        high = cgroup.get("high")
        maximum = cgroup.get("max")
        if not isinstance(high, int) or high <= 0:
            errors.append("MemoryHigh is not finite and positive")
        if not isinstance(maximum, int) or maximum <= 0:
            errors.append("MemoryMax is not finite and positive")
        if (
            isinstance(high, int)
            and isinstance(maximum, int)
            and high > maximum
        ):
            errors.append("MemoryHigh exceeds MemoryMax")
        if cgroup.get("swap_max") != 0:
            errors.append("MemorySwapMax is not zero")
        if cgroup.get("oom_group") != 1:
            errors.append("memory.oom.group is not enabled")
        total = snapshot["host_memory_total_bytes"]
        if (
            min_host_reserve_gib > 0
            and isinstance(total, int)
            and isinstance(maximum, int)
            and maximum > total - min_host_reserve_gib * GIB
        ):
            errors.append(
                "MemoryMax leaves less host RAM than the configured safety reserve"
            )
    if errors:
        raise RuntimeError("; ".join(errors))
    return snapshot


class MemoryWatchdog:
    """Exit one rank before global host memory reaches a node-killing level.

    Under ``torchrun``, rank 0 exiting nonzero causes the launcher to terminate
    sibling ranks.  ``os._exit`` is deliberate: an in-flight native compiler
    cannot be interrupted reliably by raising in a Python daemon thread.
    """

    def __init__(
        self,
        *,
        min_available_memory_gib: float,
        interval_seconds: float,
        rank: int,
        enabled: bool,
        paths: Mapping[str, Path] | None = None,
        log_path: Path | None = None,
        heartbeat_seconds: float = 10.0,
    ):
        self.min_available_bytes = int(min_available_memory_gib * GIB)
        self.interval_seconds = interval_seconds
        self.rank = rank
        self.paths = paths
        self.log_path = Path(log_path) if log_path is not None else None
        self.heartbeat_seconds = max(interval_seconds, heartbeat_seconds)
        self.enabled = (
            enabled
            and rank == 0
            and self.min_available_bytes > 0
            and interval_seconds > 0
        )
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if not self.enabled:
            return
        self._thread = threading.Thread(
            target=self._run,
            name="gpn-host-memory-watchdog",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval_seconds + 1.0)

    def _run(self) -> None:
        next_heartbeat = time.monotonic()
        while not self._stop.wait(self.interval_seconds):
            now = time.monotonic()
            if self.log_path is not None and now >= next_heartbeat:
                append_snapshot(
                    self.log_path,
                    "resource_watchdog_heartbeat",
                    rank=self.rank,
                    paths=self.paths,
                )
                next_heartbeat = now + self.heartbeat_seconds
            memory = host_memory_bytes()
            available = memory["available"]
            if isinstance(available, int) and available < self.min_available_bytes:
                extra = {
                    "reason": "host MemAvailable crossed safety floor",
                    "min_available_memory_bytes": self.min_available_bytes,
                    "exit_code": WATCHDOG_EXIT_CODE,
                }
                emit_snapshot(
                    "resource_watchdog_abort",
                    rank=self.rank,
                    paths=self.paths,
                    extra=extra,
                )
                if self.log_path is not None:
                    append_snapshot(
                        self.log_path,
                        "resource_watchdog_abort",
                        rank=self.rank,
                        paths=self.paths,
                        extra=extra,
                    )
                os._exit(WATCHDOG_EXIT_CODE)

    def __enter__(self) -> "MemoryWatchdog":
        self.start()
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.stop()
