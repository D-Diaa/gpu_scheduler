"""
common.py — Shared constants, paths, config validation, SQLite store factory, and IPC utilities.

All components import shared paths and helpers from here so directories,
config schemas, and the SQLite store entry point are defined in one place.
"""

import heapq
import json
import os
import random
import signal
import string
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from ipc import send_ipc_request
from migrate import maybe_auto_migrate, migrate_v1_json_to_sqlite
from proc import (
    alive_processes,
    kill_proc_group,
    kill_process_tree,
    pid_matches_cmdline,
    proc_ppid_map,
    process_alive,
    process_starttime,
    process_tree_pids,
    record_pid_starttimes,
    signal_process_tree,
    terminate_process_group,
)
from store import TaskStore, detect_network_filesystem, resolve_db_path
from tasks import (
    QUEUE_TASK_KEYS,
    age_label,
    failed_without_returncode_record,
    format_duration,
    format_vram_mb,
    is_cpu_task,
    iso_now,
    parse_duration,
    parse_iso,
    parse_tags,
    parse_vram_mb,
    safe_priority,
    slots_by_gpu,
    sorted_queue,
    task_gpu_count,
    task_gpu_indices,
    task_gpu_label,
    task_name,
    task_requires_exclusive_gpus,
    task_resources_label,
    task_retry_label,
    task_slot_usage,
    task_timeout_label,
    task_to_queue_record,
    task_vram_mb,
    used_slots,
    validate_group_id,
    validate_task_for_launch,
    warmup_summary,
)

__version__ = "2.1.0"

# ── Paths ─────────────────────────────────────────────────────────────────────

def _resolve_scheduler_home() -> Path:
    override = os.environ.get("GPU_SCHEDULER_HOME", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".gpu-scheduler"


SCHEDULER_HOME      = _resolve_scheduler_home()
# Legacy v1 JSON state directories (kept for migration/backup references).
QUEUE_DIR           = SCHEDULER_HOME / "queue"
RUNNING_DIR         = SCHEDULER_HOME / "running"
DONE_DIR            = SCHEDULER_HOME / "done"
FAILED_DIR          = SCHEDULER_HOME / "failed"
# Active v2 directories & files.
LOGS_DIR            = SCHEDULER_HOME / "logs"
EXIT_CODES_DIR      = SCHEDULER_HOME / "exit-codes"
REQUESTS_DIR        = SCHEDULER_HOME / "requests"
REQUEST_RESULTS_DIR = SCHEDULER_HOME / "request-results"
LIB_DIR             = SCHEDULER_HOME / "lib"
CONFIG_FILE         = SCHEDULER_HOME / "config.json"
PID_FILE            = SCHEDULER_HOME / "dispatcher.pid"
LOCK_FILE           = SCHEDULER_HOME / "dispatcher.lock"
SOCKET_FILE         = SCHEDULER_HOME / "dispatcher.sock"
DISPATCHER_LOG      = SCHEDULER_HOME / "dispatcher.log"
PAUSED_FILE         = SCHEDULER_HOME / "paused"
DB_FILE             = resolve_db_path(SCHEDULER_HOME)

ALL_DIRS = [
    LOGS_DIR,
    EXIT_CODES_DIR,
    REQUESTS_DIR,
    REQUEST_RESULTS_DIR,
    LIB_DIR,
]

# ── Default config ─────────────────────────────────────────────────────────────

DEFAULT_CONFIG = {
    "gpu_indices":         [],         # List of GPU indices owned by the scheduler
    "warmup_gb":           0.0,        # Warmup target GB; 0 = auto (80 % of free GPU VRAM)
    "warmup_enabled":      True,       # Keep idle GPUs warm with a background matmul
    "poll_interval":       1.0,        # Seconds between dispatcher loop iterations
    "tasks_per_gpu":       1,          # Max concurrent slot tasks per GPU
    "gpu_ready_free_frac": 0.90,       # Required free VRAM fraction before first task on idle GPU
    "gpu_ready_timeout":   30.0,       # Max seconds to wait for VRAM to release
    "metrics_interval":    10.0,       # Seconds between nvidia-smi telemetry samples; 0 disables
    "multi_gpu_drain_sec": 600.0,      # Blocked exclusive/VRAM task drain threshold; 0 disables
    "db_path":             None,       # Optional override path for SQLite state.db
    "gpu_vram_mb":         {},         # Optional {gpu_index: total_vram_mib} override/cap
    "vram_headroom_gb":    0.0,        # Reserved free VRAM headroom per GPU for bin-packing (GiB)
    "vram_placement":      "best-fit", # VRAM bin-packing policy: 'best-fit' or 'spread'
}

DISPATCHER_STOP_TIMEOUT = 60.0

# ── Atomic file writes ────────────────────────────────────────────────────────

def write_file_atomic(path: Path, text: str) -> Path:
    """Write *text* to *path* atomically via a same-directory temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = "".join(random.choices(string.ascii_lowercase + string.digits, k=8))
    tmp = path.parent / f".{path.name}.{os.getpid()}.{suffix}.tmp"
    try:
        tmp.write_text(text)
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return path


def ensure_state_dirs() -> None:
    SCHEDULER_HOME.mkdir(parents=True, exist_ok=True)
    for directory in ALL_DIRS:
        directory.mkdir(parents=True, exist_ok=True)


# ── Task & Group IDs ───────────────────────────────────────────────────────────

def make_task_id() -> str:
    """Generate a unique, sortable task ID: YYYYMMDD_HHMMSS_XXXXXX."""
    ts = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
    suffix = "".join(random.choices(string.ascii_lowercase + string.digits, k=6))
    return f"{ts}_{suffix}"


def make_group_id(prefix: str = "grp") -> str:
    """Generate a unique, sortable group ID: <prefix>_YYYYMMDD_HHMMSS_XXXX."""
    ts = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
    suffix = "".join(random.choices(string.ascii_lowercase + string.digits, k=4))
    return f"{prefix}_{ts}_{suffix}"


# ── Pause / resume ─────────────────────────────────────────────────────────────

def is_paused() -> bool:
    return PAUSED_FILE.exists()


def set_paused(paused: bool) -> None:
    if paused:
        write_file_atomic(PAUSED_FILE, iso_now() + "\n")
    else:
        PAUSED_FILE.unlink(missing_ok=True)


# ── Config I/O ─────────────────────────────────────────────────────────────────

def load_config() -> dict:
    if not CONFIG_FILE.exists():
        raise FileNotFoundError(
            f"Config not found: {CONFIG_FILE}\n"
            "Run: gpu-scheduler init --gpus 0,1,2"
        )
    with open(CONFIG_FILE) as f:
        cfg = json.load(f)
    if not isinstance(cfg, dict):
        raise ValueError("config.json must contain a JSON object")
    for k, v in DEFAULT_CONFIG.items():
        cfg.setdefault(k, dict(v) if isinstance(v, dict) else v)
    return cfg


def validate_config(cfg: dict) -> dict:
    """Validate and normalize scheduler config values."""
    try:
        gpu_indices = [int(x) for x in cfg.get("gpu_indices", [])]
    except (TypeError, ValueError):
        raise ValueError("gpu_indices must be a list of integers")
    if len(gpu_indices) != len(set(gpu_indices)):
        raise ValueError("gpu_indices must not contain duplicates")
    if any(idx < 0 for idx in gpu_indices):
        raise ValueError("gpu_indices must be non-negative integers")

    try:
        poll_interval = float(cfg.get("poll_interval", DEFAULT_CONFIG["poll_interval"]))
        warmup_gb = float(cfg.get("warmup_gb", DEFAULT_CONFIG["warmup_gb"]))
        tasks_per_gpu = int(cfg.get("tasks_per_gpu", DEFAULT_CONFIG["tasks_per_gpu"]))
        ready_frac = float(cfg.get("gpu_ready_free_frac", DEFAULT_CONFIG["gpu_ready_free_frac"]))
        ready_timeout = float(cfg.get("gpu_ready_timeout", DEFAULT_CONFIG["gpu_ready_timeout"]))
        metrics_interval = float(cfg.get("metrics_interval", DEFAULT_CONFIG["metrics_interval"]))
        drain_sec = float(cfg.get("multi_gpu_drain_sec", DEFAULT_CONFIG["multi_gpu_drain_sec"]))
        vram_headroom_gb = float(cfg.get("vram_headroom_gb", DEFAULT_CONFIG["vram_headroom_gb"]))
    except (TypeError, ValueError):
        raise ValueError("numeric config values must be valid numbers")

    if poll_interval <= 0:
        raise ValueError("poll_interval must be > 0")
    if warmup_gb < 0:
        raise ValueError("warmup_gb must be >= 0")
    if tasks_per_gpu < 1:
        raise ValueError("tasks_per_gpu must be >= 1")
    if not 0 <= ready_frac <= 1:
        raise ValueError("gpu_ready_free_frac must be between 0 and 1")
    if ready_timeout < 0:
        raise ValueError("gpu_ready_timeout must be >= 0")
    if metrics_interval < 0:
        raise ValueError("metrics_interval must be >= 0")
    if drain_sec < 0:
        raise ValueError("multi_gpu_drain_sec must be >= 0")
    if vram_headroom_gb < 0:
        raise ValueError("vram_headroom_gb must be >= 0")

    vram_placement = str(cfg.get("vram_placement", DEFAULT_CONFIG["vram_placement"])).strip().lower()
    if vram_placement not in {"best-fit", "spread"}:
        raise ValueError("vram_placement must be 'best-fit' or 'spread'")

    raw_gpu_vram = cfg.get("gpu_vram_mb", {})
    if raw_gpu_vram is None:
        raw_gpu_vram = {}
    if not isinstance(raw_gpu_vram, dict):
        raise ValueError("gpu_vram_mb must be an object mapping GPU index -> MiB")
    gpu_vram_mb: dict[str, int] = {}
    for k, v in raw_gpu_vram.items():
        try:
            idx = int(k)
            mib = int(v)
        except (TypeError, ValueError):
            raise ValueError(f"invalid gpu_vram_mb entry: {k!r}: {v!r}")
        if idx < 0 or mib <= 0:
            raise ValueError(f"gpu_vram_mb entries must have GPU index >= 0 and MiB > 0: {k!r}: {v!r}")
        gpu_vram_mb[str(idx)] = mib

    raw_db_path = cfg.get("db_path", DEFAULT_CONFIG["db_path"])
    if raw_db_path is not None and (not isinstance(raw_db_path, str) or not raw_db_path.strip()):
        raise ValueError("db_path must be a non-empty path string or null")

    normalized = dict(cfg)
    normalized["gpu_indices"] = gpu_indices
    normalized["poll_interval"] = poll_interval
    normalized["warmup_gb"] = warmup_gb
    normalized["warmup_enabled"] = bool(cfg.get("warmup_enabled", DEFAULT_CONFIG["warmup_enabled"]))
    normalized["tasks_per_gpu"] = tasks_per_gpu
    normalized["gpu_ready_free_frac"] = ready_frac
    normalized["gpu_ready_timeout"] = ready_timeout
    normalized["metrics_interval"] = metrics_interval
    normalized["multi_gpu_drain_sec"] = drain_sec
    normalized["db_path"] = raw_db_path.strip() if isinstance(raw_db_path, str) else None
    normalized["gpu_vram_mb"] = gpu_vram_mb
    normalized["vram_headroom_gb"] = vram_headroom_gb
    normalized["vram_placement"] = vram_placement
    return normalized


def save_config(cfg: dict) -> None:
    cfg = validate_config(cfg)
    write_file_atomic(CONFIG_FILE, json.dumps(cfg, indent=2) + "\n")


# ── SQLite Store Factory ───────────────────────────────────────────────────────

def get_db_path(cfg: dict | None = None) -> Path:
    if cfg is None:
        try:
            cfg = load_config()
        except Exception:
            cfg = None
    return resolve_db_path(SCHEDULER_HOME, cfg)


def open_store(
    *,
    cfg: dict | None = None,
    log=None,
    auto_migrate: bool = True,
) -> TaskStore:
    """Open the SQLite TaskStore, auto-migrating legacy v1 JSON dirs once if present."""
    db_path = get_db_path(cfg)
    if auto_migrate:
        maybe_auto_migrate(SCHEDULER_HOME, db_path, log=log)
    return TaskStore(db_path, log=log)


# ── Dispatcher PID ─────────────────────────────────────────────────────────────

def read_dispatcher_pid() -> int | None:
    """Return the dispatcher's PID if the pidfile points to a live dispatcher."""
    if not PID_FILE.exists():
        return None
    try:
        pid = int(PID_FILE.read_text().strip())
        if not process_alive(pid):
            return None
        cmdline = Path(f"/proc/{pid}/cmdline")
        if cmdline.exists():
            if not pid_matches_cmdline(pid, "dispatcher.py"):
                return None
        return pid
    except (ValueError, OSError):
        return None


def is_dispatcher_running() -> bool:
    return read_dispatcher_pid() is not None


# ── Generic JSON file helpers (requests/, migration, tests) ───────────────────

def write_task(directory: Path, task: dict) -> Path:
    """Write JSON dict to <directory>/<id>.json atomically."""
    task_id = str(task["id"])
    if not task_id or "/" in task_id or "\\" in task_id or task_id in {".", ".."}:
        raise ValueError(f"invalid task id: {task_id!r}")
    path = directory / f"{task_id}.json"
    return write_file_atomic(path, json.dumps(task, indent=2) + "\n")


def read_task(path: Path) -> dict | None:
    """Read and parse a JSON file; return None on error."""
    try:
        with open(path) as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def list_tasks(directory: Path) -> list[dict]:
    """Return all valid JSON dicts in a directory, unsorted."""
    tasks = []
    if not directory.exists():
        return tasks
    for p in directory.glob("*.json"):
        if p.name.startswith("."):
            continue
        t = read_task(p)
        if t and isinstance(t.get("id"), str):
            t["_path"] = p
            tasks.append(t)
    return tasks


def probe_task_state(task_id: str, *, store: TaskStore | None = None) -> str:
    """Atomically return a task's state ('queue', 'running', 'done', 'failed', or 'gone')."""
    if store is not None:
        return store.get_task_state(task_id) or "gone"
    with open_store() as st:
        return st.get_task_state(task_id) or "gone"


_COARSE_MTIME_GUARD_NS = 50_000_000  # 50 ms


class TaskDirCache:
    """(mtime_ns, size, ino)-keyed cache of parsed JSON files (retained for compatibility)."""

    def __init__(self):
        self._cache: dict[str, tuple[int, int, int, dict]] = {}
        self._dir_cache: dict[
            str,
            tuple[tuple[int, int, int], list[tuple[str, str, int, int, int]]],
        ] = {}

    @staticmethod
    def _directory_signature(directory: Path) -> tuple[int, int, int] | None:
        try:
            st = directory.stat()
        except OSError:
            return None
        return (st.st_mtime_ns, st.st_ctime_ns, st.st_size)

    def _scan_entries(
        self,
        directory: Path,
        *,
        allow_cached_index: bool,
    ) -> list[tuple[str, str, int, int, int]]:
        directory_key = str(directory)
        signature_before = self._directory_signature(directory)
        cached_dir = self._dir_cache.get(directory_key)
        if (
            allow_cached_index
            and signature_before is not None
            and cached_dir
            and cached_dir[0] == signature_before
        ):
            return cached_dir[1]

        entries: list[tuple[str, str, int, int, int]] = []
        seen: set[str] = set()
        prefix = directory_key + os.sep
        try:
            scanned = os.scandir(directory)
        except OSError:
            self._dir_cache.pop(directory_key, None)
            return entries
        with scanned:
            for entry in scanned:
                if not entry.name.endswith(".json") or entry.name.startswith("."):
                    continue
                try:
                    st = entry.stat()
                except OSError:
                    continue
                seen.add(entry.path)
                entries.append((entry.path, entry.name, st.st_mtime_ns, st.st_size, st.st_ino))

        for key in [k for k in self._cache if k.startswith(prefix) and k not in seen]:
            del self._cache[key]

        signature_after = self._directory_signature(directory)
        now_ns = time.time_ns()
        is_racy = (
            signature_after is None
            or abs(now_ns - signature_after[0]) < _COARSE_MTIME_GUARD_NS
        )
        if (
            signature_before is not None
            and signature_before == signature_after
            and not is_racy
        ):
            self._dir_cache[directory_key] = (signature_after, entries)
        else:
            self._dir_cache.pop(directory_key, None)
        return entries

    def _read_entry(self, entry: tuple[str, str, int, int, int]) -> dict | None:
        path, _name, mtime_ns, size, ino = entry
        cached = self._cache.get(path)
        if cached and cached[0] == mtime_ns and cached[1] == size and cached[2] == ino:
            task = cached[3]
        else:
            task = read_task(Path(path))
            if not task or not isinstance(task.get("id"), str):
                return None
            self._cache[path] = (mtime_ns, size, ino, task)
        result = dict(task)
        result["_path"] = Path(path)
        return result

    def list_tasks(self, directory: Path) -> list[dict]:
        tasks: list[dict] = []
        for entry in self._scan_entries(directory, allow_cached_index=False):
            task = self._read_entry(entry)
            if task is not None:
                tasks.append(task)
        return tasks

    def list_recent_tasks(
        self,
        directory: Path,
        limit: int | None,
        *,
        time_field: str = "end_time",
        include_ids: bool = False,
    ) -> tuple[list[dict], int, set[str]]:
        entries = self._scan_entries(directory, allow_cached_index=True)
        total = len(entries)
        ids = {
            name[:-5] for _path, name, _mtime, _size, _ino in entries
        } if include_ids else set()

        if limit is not None:
            if limit <= 0:
                candidates = []
            else:
                candidates = heapq.nlargest(
                    limit,
                    entries,
                    key=lambda item: (item[2], item[1]),
                )
                if candidates:
                    cutoff_mtime = min(item[2] for item in candidates)
                    selected_paths = {item[0] for item in candidates}
                    candidates.extend(
                        item for item in entries
                        if item[2] == cutoff_mtime and item[0] not in selected_paths
                    )
        else:
            candidates = entries

        tasks = []
        for entry in candidates:
            task = self._read_entry(entry)
            if task is not None:
                tasks.append(task)
        tasks.sort(
            key=lambda task: (task.get(time_field, ""), task.get("id", "")),
            reverse=True,
        )
        if limit is not None:
            tasks = tasks[:max(0, limit)]
            keep_paths = {entry[0] for entry in candidates}
            prefix = str(directory) + os.sep
            for path in [
                path for path in self._cache
                if path.startswith(prefix) and path not in keep_paths
            ]:
                del self._cache[path]
        return tasks, total, ids


def task_ids_in_all_state_dirs(*, store: TaskStore | None = None) -> set[str]:
    if store is not None:
        return store.all_task_ids()
    with open_store() as st:
        return st.all_task_ids()


def resolve_task_id_prefix(
    task_id: str,
    directories=None,
    *,
    states: tuple[str, ...] | None = None,
    store: TaskStore | None = None,
) -> str:
    """Resolve a full task ID or unique prefix via SQLite."""
    if states is None and directories is not None:
        states = tuple(d.name for d in directories)
    if store is not None:
        return store.resolve_task_id_prefix(task_id, states=states)
    with open_store() as st:
        return st.resolve_task_id_prefix(task_id, states=states)


# ── Task state actions (offline / direct SQLite) ──────────────────────────────

def cleanup_exit_code(task_id: str) -> None:
    (EXIT_CODES_DIR / f"{task_id}.rc").unlink(missing_ok=True)


def retry_failed_task(task_ref: str, *, store: TaskStore | None = None) -> tuple[str, dict]:
    """Move a failed task back to queue with a fresh enqueue timestamp and retry budget."""
    if store is not None:
        task_id, queued = store.retry_failed_task(task_ref)
    else:
        with open_store() as st:
            task_id, queued = st.retry_failed_task(task_ref)
    cleanup_exit_code(task_id)
    return task_id, queued


def set_queued_task_priority(
    task_ref: str,
    priority: int,
    *,
    store: TaskStore | None = None,
) -> tuple[str, int, int]:
    """Update a queued task's priority, preserving its FIFO enqueue timestamp."""
    if store is not None:
        return store.set_priority(task_ref, priority)
    with open_store() as st:
        return st.set_priority(task_ref, priority)


def delete_queued_task_direct(
    task_ref: str,
    *,
    store: TaskStore | None = None,
) -> tuple[str, list[tuple[str, str]]]:
    """Delete a queued task offline and transitively cascade-fail dependents."""
    if store is not None:
        return store.delete_queued_task(task_ref)
    with open_store() as st:
        return st.delete_queued_task(task_ref)


def kill_task_direct(
    task_ref: str,
    *,
    note: str | None = None,
    store: TaskStore | None = None,
) -> tuple[str, str, dict]:
    """Move a queued/running task to failed without recording a return code (offline)."""
    def _run(st: TaskStore) -> tuple[str, str, dict]:
        task_id = st.resolve_task_id_prefix(task_ref, states=("running", "queue"))
        task = st.get_task(task_id)
        if not task:
            raise LookupError(f"task not found: {task_id}")
        state = task["_state"]
        if state == "running":
            pid = task.get("pid")
            if pid:
                kill_process_tree(int(pid), expected_starttime=task.get("pid_starttime"))
        kill_note = note
        if kill_note is None:
            kill_note = (
                "killed before start via gpu-scheduler kill"
                if state == "queue"
                else "killed via gpu-scheduler kill"
            )
        result = st.finalize_task(
            task_id,
            returncode=None,
            note=kill_note,
            event="killed",
        )
        cleanup_exit_code(task_id)
        return task_id, state, result or task

    if store is not None:
        return _run(store)
    with open_store() as st:
        return _run(st)


def preempt_running_task_direct(
    task_ref: str,
    *,
    fresh_enqueue_time: bool = True,
    store: TaskStore | None = None,
) -> tuple[str, dict]:
    """Kill a recorded running task and move it back to queue (offline)."""
    def _run(st: TaskStore) -> tuple[str, dict]:
        task_id = st.resolve_task_id_prefix(task_ref, states=("running",))
        task = st.get_task(task_id)
        if not task:
            raise LookupError(f"running task not found: {task_id}")
        pid = task.get("pid")
        if pid:
            kill_process_tree(int(pid), expected_starttime=task.get("pid_starttime"))
        queued = st.requeue_task(
            task_id,
            fresh_enqueue_time=fresh_enqueue_time,
            event="deferred",
            close_open_attempt=True,
            attempt_note="deferred (dispatcher stopped)",
        )
        cleanup_exit_code(task_id)
        return task_id, queued or task

    if store is not None:
        return _run(store)
    with open_store() as st:
        return _run(st)


def delete_queued_by_filter_direct(
    *,
    group: str | None = None,
    tag: str | None = None,
    store: TaskStore | None = None,
) -> tuple[list[str], list[tuple[str, str]]]:
    """Delete all queued tasks matching *group*/*tag* offline and cascade dependents."""
    if store is not None:
        return store.delete_queued_by_filter(group=group, tag=tag)
    with open_store() as st:
        return st.delete_queued_by_filter(group=group, tag=tag)


def kill_by_filter_direct(
    *,
    group: str | None = None,
    tag: str | None = None,
    store: TaskStore | None = None,
) -> tuple[list[str], list[str]]:
    """Kill all queued and running tasks matching *group*/*tag* offline."""
    def _run(st: TaskStore) -> tuple[list[str], list[str]]:
        killed_queued = st.kill_queued_by_filter(group=group, tag=tag)
        running_ids = st.resolve_task_ids_by_filter(group=group, tag=tag, states=("running",))
        killed_running: list[str] = []
        for tid in running_ids:
            task = st.get_task(tid)
            if not task:
                continue
            pid = task.get("pid")
            if pid:
                kill_process_tree(int(pid), expected_starttime=task.get("pid_starttime"))
            st.finalize_task(
                tid,
                returncode=None,
                note="killed via gpu-scheduler kill",
                event="killed",
            )
            cleanup_exit_code(tid)
            killed_running.append(tid)
        return killed_queued, killed_running

    if store is not None:
        return _run(store)
    with open_store() as st:
        return _run(st)


def preempt_by_filter_direct(
    *,
    group: str | None = None,
    tag: str | None = None,
    fresh_enqueue_time: bool = True,
    store: TaskStore | None = None,
) -> list[str]:
    """Defer all running tasks matching *group*/*tag* back to queue offline."""
    def _run(st: TaskStore) -> list[str]:
        running_ids = st.resolve_task_ids_by_filter(group=group, tag=tag, states=("running",))
        deferred: list[str] = []
        for tid in running_ids:
            task = st.get_task(tid)
            if not task:
                continue
            pid = task.get("pid")
            if pid:
                kill_process_tree(int(pid), expected_starttime=task.get("pid_starttime"))
            st.requeue_task(
                tid,
                fresh_enqueue_time=fresh_enqueue_time,
                event="deferred",
                close_open_attempt=True,
                attempt_note="deferred (dispatcher stopped)",
            )
            cleanup_exit_code(tid)
            deferred.append(tid)
        return deferred

    if store is not None:
        return _run(store)
    with open_store() as st:
        return _run(st)


def set_priority_by_filter_direct(
    priority: int,
    *,
    group: str | None = None,
    tag: str | None = None,
    store: TaskStore | None = None,
) -> list[tuple[str, int, int]]:
    """Update priority for all queued tasks matching *group*/*tag* offline."""
    if store is not None:
        return store.set_priority_by_filter(priority, group=group, tag=tag)
    with open_store() as st:
        return st.set_priority_by_filter(priority, group=group, tag=tag)


def retry_failed_by_filter_direct(
    *,
    group: str | None = None,
    tag: str | None = None,
    store: TaskStore | None = None,
) -> list[str]:
    """Retry all failed tasks matching *group*/*tag* offline."""
    if store is not None:
        ids = store.retry_failed_by_filter(group=group, tag=tag)
    else:
        with open_store() as st:
            ids = st.retry_failed_by_filter(group=group, tag=tag)
    for tid in ids:
        cleanup_exit_code(tid)
    return ids


# ── Dispatcher IPC (Unix socket with requests/ fallback) ─────────────────────

def submit_dispatcher_request(action: str, **payload) -> str:
    """Write a request file for the live dispatcher and return the request ID."""
    request_id = make_task_id()
    request = {
        "id": request_id,
        "action": action,
        "created_at": iso_now(),
        **payload,
    }
    write_task(REQUESTS_DIR, request)
    return request_id


def write_dispatcher_request_result(
    request_id: str,
    *,
    ok: bool,
    message: str,
    **payload,
) -> None:
    result = {
        "id": request_id,
        "ok": bool(ok),
        "message": message,
        "created_at": iso_now(),
        **payload,
    }
    write_task(REQUEST_RESULTS_DIR, result)


def wait_dispatcher_request_result(request_id: str, timeout: float = 10.0) -> dict | None:
    deadline = time.monotonic() + max(0.0, timeout)
    result_path = REQUEST_RESULTS_DIR / f"{request_id}.json"
    while time.monotonic() < deadline:
        result = read_task(result_path)
        if result:
            return result
        time.sleep(0.05)
    return read_task(result_path)


def cleanup_dispatcher_request_result(request_id: str) -> None:
    (REQUEST_RESULTS_DIR / f"{request_id}.json").unlink(missing_ok=True)


def signal_dispatcher() -> bool:
    """Poke the dispatcher after writing a request or queue action."""
    pid = read_dispatcher_pid()
    if pid is None:
        return False
    try:
        os.kill(pid, signal.SIGHUP)
        return True
    except ProcessLookupError:
        return False


def dispatcher_action(action: str, *, timeout: float = 15.0, **payload) -> dict | None:
    """Execute a live dispatcher action via Unix socket IPC, falling back to requests/."""
    request_payload = {"action": action, "created_at": iso_now(), **payload}
    status, response = send_ipc_request(SOCKET_FILE, request_payload, timeout=timeout)
    if status == "ok":
        return response
    if status == "timeout":
        return None

    request_id = submit_dispatcher_request(action, **payload)
    signal_dispatcher()
    result = wait_dispatcher_request_result(request_id, timeout=timeout)
    if result is not None:
        cleanup_dispatcher_request_result(request_id)
    return result


# ── ANSI colours for terminal output ──────────────────────────────────────────

RESET  = "\033[0m"
BOLD   = "\033[1m"
RED    = "\033[31m"
GREEN  = "\033[32m"
YELLOW = "\033[33m"
CYAN   = "\033[36m"
GREY   = "\033[90m"


def colour(text: str, *codes: str) -> str:
    return "".join(codes) + text + RESET


def die(msg: str) -> None:
    print(colour(f"error: {msg}", RED), file=sys.stderr)
    sys.exit(1)


_process_alive = process_alive
_cleanup_exit_code = cleanup_exit_code
_failed_without_returncode_record = failed_without_returncode_record
