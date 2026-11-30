"""
common.py — Shared constants, paths, atomic file I/O, caching, and IPC utilities.

All components import shared paths and state helpers from here so directories
and schemas are defined in one place.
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
from tasks import (
    QUEUE_TASK_KEYS,
    age_label,
    failed_without_returncode_record,
    format_duration,
    is_cpu_task,
    iso_now,
    parse_duration,
    parse_iso,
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
    used_slots,
    validate_task_for_launch,
    warmup_summary,
)

__version__ = "0.2.0"

# ── Paths ─────────────────────────────────────────────────────────────────────

def _resolve_scheduler_home() -> Path:
    override = os.environ.get("GPU_SCHEDULER_HOME", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".gpu-scheduler"


SCHEDULER_HOME      = _resolve_scheduler_home()
QUEUE_DIR           = SCHEDULER_HOME / "queue"
RUNNING_DIR         = SCHEDULER_HOME / "running"
DONE_DIR            = SCHEDULER_HOME / "done"
FAILED_DIR          = SCHEDULER_HOME / "failed"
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

ALL_DIRS = [
    QUEUE_DIR,
    RUNNING_DIR,
    DONE_DIR,
    FAILED_DIR,
    LOGS_DIR,
    EXIT_CODES_DIR,
    REQUESTS_DIR,
    REQUEST_RESULTS_DIR,
    LIB_DIR,
]

# ── Default config ─────────────────────────────────────────────────────────────

DEFAULT_CONFIG = {
    "gpu_indices":         [],    # List of GPU indices owned by the scheduler
    "warmup_gb":           0.0,   # Warmup target GB; 0 = auto (80 % of free GPU VRAM)
    "warmup_enabled":      True,  # Keep idle GPUs warm with a background matmul
    "poll_interval":       1.0,   # Seconds between dispatcher loop iterations
    "tasks_per_gpu":       1,     # Max concurrent tasks per GPU (slots per GPU)
    # Before dispatching a task, require the GPU's free VRAM to be at least this
    # fraction of total (after stopping warmup) — i.e. confirm memory is actually
    # released, so a vLLM task can't OOM on a still-occupied GPU. 0 disables the check.
    "gpu_ready_free_frac": 0.90,
    "gpu_ready_timeout":   30.0,  # Max seconds to wait for that memory to release.
    # Seconds between nvidia-smi samples used to record per-task GPU telemetry
    # (peak memory / average utilization) into done/failed task JSON. 0 disables.
    "metrics_interval":    10.0,
    # Anti-starvation: once a ready whole-GPU task has been blocked this many
    # seconds, the GPUs it needs stop accepting same-priority backfill and
    # drain to idle so the task can launch. 0 disables draining (a multi-GPU
    # or --exclusive task can then starve behind shared-GPU tasks).
    "multi_gpu_drain_sec": 600.0,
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


# ── Task ID ────────────────────────────────────────────────────────────────────

def make_task_id() -> str:
    """Generate a unique, sortable task ID: YYYYMMDD_HHMMSS_XXXXXX."""
    ts = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
    suffix = "".join(random.choices(string.ascii_lowercase + string.digits, k=6))
    return f"{ts}_{suffix}"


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
        cfg.setdefault(k, v)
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
    return normalized


def save_config(cfg: dict) -> None:
    cfg = validate_config(cfg)
    write_file_atomic(CONFIG_FILE, json.dumps(cfg, indent=2) + "\n")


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


# ── Task file I/O ──────────────────────────────────────────────────────────────

def write_task(directory: Path, task: dict) -> Path:
    """Write task dict to <directory>/<task_id>.json atomically."""
    task_id = str(task["id"])
    if not task_id or "/" in task_id or "\\" in task_id or task_id in {".", ".."}:
        raise ValueError(f"invalid task id: {task_id!r}")
    path = directory / f"{task_id}.json"
    return write_file_atomic(path, json.dumps(task, indent=2) + "\n")


def read_task(path: Path) -> dict | None:
    """Read and parse a task JSON file; return None on error."""
    try:
        with open(path) as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def list_tasks(directory: Path) -> list[dict]:
    """Return all valid task dicts in a directory, unsorted."""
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


def probe_task_state(task_id: str) -> str:
    """Check which state dir holds *task_id* without false 'gone' TOCTOU races.

    Returns one of ``'done'``, ``'failed'``, ``'running'``, ``'queue'``, or
    ``'gone'``. Re-probing once on a miss handles concurrent atomic transitions
    (``queue -> running`` and ``running -> done/failed``).
    """
    for _ in range(2):
        if (DONE_DIR / f"{task_id}.json").exists():
            return "done"
        if (FAILED_DIR / f"{task_id}.json").exists():
            return "failed"
        if (RUNNING_DIR / f"{task_id}.json").exists():
            return "running"
        if (QUEUE_DIR / f"{task_id}.json").exists():
            return "queue"
    return "gone"


# Minimum age (ns) a directory's mtime must have before we trust its cached
# index. Guards against Linux CLOCK_REALTIME_COARSE (1-4 ms ticks) hiding an
# entry added in the exact same tick as the preceding scan.
_COARSE_MTIME_GUARD_NS = 50_000_000  # 50 ms


class TaskDirCache:
    """(mtime_ns, size, ino)-keyed cache of parsed task JSON files.

    State dirs like done/ grow without bound; re-parsing every file each poll
    is what made frequent status refreshes expensive. Unchanged files are
    served from memory; callers get shallow copies so cached entries stay
    pristine.
    """

    def __init__(self):
        self._cache: dict[str, tuple[int, int, int, dict]] = {}
        # Finished-task directories are append-mostly. Cache their lightweight
        # directory index so a status refresh does not stat thousands of old
        # records again when nothing has changed.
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

        # Evict parsed records for files deleted from this directory.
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
            # Either a writer modified the directory mid-scan, or its mtime is
            # still inside the coarse filesystem timestamp tick; rescan next time.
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
        # Mutable state directories need fresh per-file stats so in-place edits
        # (for example a priority change) are detected even if the directory's
        # own mtime did not change.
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
        """Return recent append-only records without parsing the whole directory.

        Finished records are written when a task ends, so file mtime is a cheap
        candidate index for the newest records. Only those candidates are
        parsed and ordered by the authoritative task timestamp. The returned
        count always covers every JSON record; IDs are collected only when a
        caller needs dependency resolution.
        """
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
                    # Files completed in the same filesystem timestamp tick
                    # are common in arrays. Parse every record tied at the
                    # boundary so embedded end_time remains authoritative.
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


def task_ids_in(directory: Path) -> set[str]:
    """Fast set of task IDs present in a state dir (filename stems, no JSON parse)."""
    if not directory.exists():
        return set()
    return {p.stem for p in directory.glob("*.json") if not p.name.startswith(".")}


def task_ids_in_all_state_dirs() -> set[str]:
    ids: set[str] = set()
    for directory in (QUEUE_DIR, RUNNING_DIR, DONE_DIR, FAILED_DIR):
        ids.update(task_ids_in(directory))
    return ids


def resolve_task_id_prefix(task_id: str, directories=None) -> str:
    """Resolve a full task ID or unique prefix across scheduler state directories."""
    task_id = task_id.strip()
    if not task_id:
        raise ValueError("empty task ID")
    if directories is None:
        directories = (QUEUE_DIR, RUNNING_DIR, DONE_DIR, FAILED_DIR)
    matches = sorted(
        p.stem
        for directory in directories
        if directory.exists()
        for p in directory.glob("*.json")
        if not p.name.startswith(".") and p.stem.startswith(task_id)
    )
    if not matches:
        raise LookupError(f"task not found: {task_id}")
    unique = sorted(set(matches))
    if len(unique) > 1:
        raise ValueError(f"ambiguous task prefix {task_id!r}: {', '.join(unique)}")
    return unique[0]


def resolve_task_file_prefix(task_ref: str, directories) -> tuple[str, Path]:
    task_ref = task_ref.strip()
    if not task_ref:
        raise ValueError("empty task ID")

    matches: list[Path] = []
    for directory in directories:
        if directory.exists():
            matches.extend(
                p for p in directory.glob("*.json")
                if not p.name.startswith(".") and p.stem.startswith(task_ref)
            )

    if not matches:
        raise LookupError(f"task not found: {task_ref}")

    ids = sorted({path.stem for path in matches})
    if len(ids) > 1:
        raise ValueError(f"ambiguous task prefix {task_ref!r}: {', '.join(ids)}")

    for path in matches:
        if path.stem == ids[0]:
            return path.parent.name, path

    raise LookupError(f"task not found: {task_ref}")


# ── Task state actions (offline / direct) ─────────────────────────────────────

def cleanup_exit_code(task_id: str) -> None:
    (EXIT_CODES_DIR / f"{task_id}.rc").unlink(missing_ok=True)


def retry_failed_task(task_ref: str) -> tuple[str, dict]:
    """Move a failed task back to queue/ with a fresh enqueue timestamp and retry budget."""
    task_id = resolve_task_id_prefix(task_ref, directories=(FAILED_DIR,))
    failed_path = FAILED_DIR / f"{task_id}.json"
    task = read_task(failed_path)
    if not task:
        raise LookupError(f"failed task metadata unreadable: {task_id}")

    if (QUEUE_DIR / f"{task_id}.json").exists():
        raise FileExistsError(f"task already exists in queue: {task_id}")
    if (RUNNING_DIR / f"{task_id}.json").exists():
        raise FileExistsError(f"task is already running: {task_id}")

    queued = task_to_queue_record(task, fresh_enqueue_time=True, reset_retries=True)
    write_task(QUEUE_DIR, queued)
    failed_path.unlink(missing_ok=True)
    cleanup_exit_code(task_id)
    return task_id, queued


def set_queued_task_priority(task_ref: str, priority: int) -> tuple[str, int, int]:
    """Update a queued task's priority, preserving its FIFO enqueue timestamp."""
    task_id = resolve_task_id_prefix(task_ref, directories=(QUEUE_DIR,))
    queue_path = QUEUE_DIR / f"{task_id}.json"
    task = read_task(queue_path)
    if not task:
        raise LookupError(f"queued task metadata unreadable: {task_id}")

    old_priority = safe_priority(task)
    task = {k: v for k, v in task.items() if not k.startswith("_")}
    task["priority"] = int(priority)
    write_task(QUEUE_DIR, task)
    return task_id, old_priority, int(priority)


def cascade_fail_dependents(
    seed_ids: set[str] | list[str],
    *,
    reason_prefix: str = "dependency deleted",
) -> list[tuple[str, str]]:
    """Transitively cascade-fail queued tasks depending on *seed_ids*.

    Iterates to a fixed point so multi-hop chains (A -> B -> C) all fail in
    one pass. Returns a list of ``(failed_task_id, note)`` pairs.
    """
    bad_ids = set(seed_ids)
    cascaded: list[tuple[str, str]] = []
    if not bad_ids:
        return cascaded

    while True:
        progress = False
        for task in list_tasks(QUEUE_DIR):
            deps = task.get("depends_on") or []
            hit = [d for d in deps if d in bad_ids]
            if not hit:
                continue
            note = f"{reason_prefix}: {', '.join(hit)}"
            result = {k: v for k, v in task.items() if not k.startswith("_")}
            result["end_time"] = iso_now()
            result["returncode"] = -2
            result["failure_note"] = note
            write_task(FAILED_DIR, result)
            task["_path"].unlink(missing_ok=True)
            tid = task["id"]
            bad_ids.add(tid)
            cascaded.append((tid, note))
            progress = True
        if not progress:
            break
    return cascaded


def delete_queued_task_direct(task_ref: str) -> tuple[str, list[tuple[str, str]]]:
    """Delete a queued task offline and transitively cascade-fail dependents."""
    task_ref = task_ref.strip()
    if not task_ref:
        raise ValueError("empty task ID")
    matches = [
        p for p in QUEUE_DIR.glob("*.json")
        if not p.name.startswith(".") and p.stem.startswith(task_ref)
    ] if QUEUE_DIR.exists() else []
    if not matches:
        running_matches = [
            p for p in RUNNING_DIR.glob("*.json")
            if not p.name.startswith(".") and p.stem.startswith(task_ref)
        ] if RUNNING_DIR.exists() else []
        if running_matches:
            raise PermissionError(f"{task_ref}: task is currently RUNNING – cannot delete.")
        raise LookupError(f"{task_ref}: not found in queue.")
    if len(matches) > 1:
        names = ", ".join(sorted(m.stem for m in matches))
        raise ValueError(f"{task_ref}: ambiguous prefix, matches: {names}")

    path = matches[0]
    task_id = path.stem
    try:
        path.unlink()
    except FileNotFoundError:
        raise LookupError(f"{task_ref}: no longer in queue.")
    cascaded = cascade_fail_dependents({task_id}, reason_prefix="dependency deleted")
    return task_id, cascaded


def kill_task_direct(task_ref: str, *, note: str | None = None) -> tuple[str, str, dict]:
    """Move a queued/running task to failed/ without recording a return code.

    Intended for use only while the dispatcher is stopped. When it is running,
    submit a dispatcher action so the mutation is serialized with scheduling.
    """
    state, path = resolve_task_file_prefix(task_ref, directories=(RUNNING_DIR, QUEUE_DIR))
    task = read_task(path)
    if not task:
        raise LookupError(f"{state} task metadata unreadable: {path.stem}")

    if state == RUNNING_DIR.name:
        pid = task.get("pid")
        if pid:
            kill_process_tree(int(pid), expected_starttime=task.get("pid_starttime"))

    if note is None:
        if state == QUEUE_DIR.name:
            note = "killed before start via gpu-scheduler kill"
        else:
            note = "killed via gpu-scheduler kill"

    result = failed_without_returncode_record(task, note=note)
    write_task(FAILED_DIR, result)
    path.unlink(missing_ok=True)
    cleanup_exit_code(task["id"])
    return task["id"], state, result


def preempt_running_task_direct(task_ref: str, *, fresh_enqueue_time: bool = True) -> tuple[str, dict]:
    """Kill a recorded running task and move it back to queue/.

    Intended for use only while the dispatcher is stopped. When it is running,
    submit a dispatcher action so the mutation is serialized with scheduling.
    """
    task_id = resolve_task_id_prefix(task_ref, directories=(RUNNING_DIR,))
    running_path = RUNNING_DIR / f"{task_id}.json"
    task = read_task(running_path)
    if not task:
        raise LookupError(f"running task metadata unreadable: {task_id}")

    if (QUEUE_DIR / f"{task_id}.json").exists():
        raise FileExistsError(f"task already exists in queue: {task_id}")

    pid = task.get("pid")
    if pid:
        kill_process_tree(int(pid), expected_starttime=task.get("pid_starttime"))

    queued = task_to_queue_record(task, fresh_enqueue_time=fresh_enqueue_time)
    write_task(QUEUE_DIR, queued)
    running_path.unlink(missing_ok=True)
    cleanup_exit_code(task_id)
    return task_id, queued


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

    # Socket unavailable (e.g. long temp path or older dispatcher): fall back to files.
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


# Backwards-compatible private aliases used by tests or older callers
_process_alive = process_alive
_cleanup_exit_code = cleanup_exit_code
_resolve_task_file_prefix = resolve_task_file_prefix
_failed_without_returncode_record = failed_without_returncode_record
