"""
tasks.py — Pure task schema, formatting, slot accounting, and duration helpers.

Has zero internal module dependencies so every component (common, dispatcher,
watch, CLIs) can share one authoritative implementation without duplication.
"""

import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

# Fields preserved when a task is moved back to queue/ (requeue / retry / defer).
QUEUE_TASK_KEYS = (
    "id",
    "script",
    "workdir",
    "env",
    "priority",
    "enqueue_time",
    "depends_on",
    "gpu_count",
    "cpu",
    "exclusive",
    "timeout",
    "max_retries",
    "attempt",
    "last_failure",
    "array_index",
)

_BARE_NUMBER_RE = re.compile(r"^\d+(?:\.\d+)?$")
_DURATION_TOKEN_RE = re.compile(r"(\d+(?:\.\d+)?)\s*([dhms])\s*", re.IGNORECASE)
_DURATION_UNITS = {"s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}


def iso_now() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


def parse_iso(value) -> datetime | None:
    """Parse an ISO-8601 timestamp string into a UTC-aware datetime, or None."""
    if not isinstance(value, str) or not value:
        return None
    try:
        dt = datetime.fromisoformat(value)
    except ValueError:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt


def age_label(iso: str) -> str:
    """Human-readable relative age of an ISO-8601 timestamp."""
    dt = parse_iso(iso)
    if dt is None:
        return iso
    secs = max(0, int((datetime.now(tz=timezone.utc) - dt).total_seconds()))
    if secs < 60:
        return f"{secs}s ago"
    if secs < 3600:
        return f"{secs // 60}m ago"
    if secs < 86400:
        return f"{secs // 3600}h ago"
    return f"{secs // 86400}d ago"


def parse_duration(text: str) -> float:
    """Parse '90', '90s', '15m', '2h', '1h30m', '1h 30m', '1.5h' -> seconds."""
    text = str(text).strip()
    if not text:
        raise ValueError("empty duration")
    if _BARE_NUMBER_RE.match(text):
        total = float(text)
    else:
        pos = 0
        total = 0.0
        for match in _DURATION_TOKEN_RE.finditer(text):
            if match.start() != pos:
                break
            total += float(match.group(1)) * _DURATION_UNITS[match.group(2).lower()]
            pos = match.end()
        if pos != len(text):
            raise ValueError(f"invalid duration: {text!r} (try 90, 90s, 15m, 2h, 1h30m)")
    if total <= 0:
        raise ValueError(f"invalid duration: {text!r} (try 90, 90s, 15m, 2h, 1h30m)")
    return total


def format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        mins, secs = divmod(seconds, 60)
        return f"{mins}m" + (f"{secs}s" if secs else "")
    hours, rem = divmod(seconds, 3600)
    mins = rem // 60
    return f"{hours}h" + (f"{mins}m" if mins else "")


def is_cpu_task(task: dict) -> bool:
    """Return True for tasks explicitly queued to run without a GPU allocation."""
    return task.get("cpu") is True


def safe_priority(task: dict) -> int:
    try:
        return int(task.get("priority", 0))
    except (TypeError, ValueError):
        return 0


def sorted_queue(tasks: list[dict]) -> list[dict]:
    """Sort tasks FIFO within each priority bucket (lower priority int = runs first).

    Task ID is the final tie-break so ordering stays deterministic when two
    tasks share an enqueue timestamp (e.g. array siblings).
    """
    return sorted(
        tasks,
        key=lambda t: (safe_priority(t), str(t.get("enqueue_time", "")), str(t.get("id", ""))),
    )


def task_gpu_indices(task: dict) -> list[int]:
    """Return assigned physical GPU indices recorded on *task*."""
    raw_indices = task.get("gpu_indices")
    if isinstance(raw_indices, list) and raw_indices:
        try:
            return [int(idx) for idx in raw_indices]
        except (TypeError, ValueError):
            return []
    gpu_idx = task.get("gpu_index")
    if gpu_idx is None:
        return []
    try:
        return [int(gpu_idx)]
    except (TypeError, ValueError):
        return []


def task_gpu_count(task: dict) -> int:
    """Return the GPU count requested/used by *task* (0 for CPU tasks)."""
    if is_cpu_task(task):
        return 0
    raw_count = task.get("gpu_count")
    if raw_count is None:
        recorded = task_gpu_indices(task)
        return max(1, len(recorded))
    try:
        return max(1, int(raw_count))
    except (TypeError, ValueError):
        return 1


def task_requires_exclusive_gpus(task: dict, gpu_count: int | None = None) -> bool:
    """Whether a GPU task must reserve every slot on its assigned GPU(s)."""
    if is_cpu_task(task):
        return False
    if task.get("exclusive") is True:
        return True
    if gpu_count is None:
        gpu_count = task_gpu_count(task)
    # Multi-GPU tasks have always been whole-GPU allocations.
    return gpu_count > 1


def task_gpu_label(task: dict, *, pending: bool = False) -> str:
    """Human-readable GPU/CPU label for CLI and TUI views."""
    if is_cpu_task(task):
        return "CPU"
    indices = task_gpu_indices(task)
    excl = " excl" if task.get("exclusive") is True and len(indices) <= 1 else ""
    if indices:
        joined = ",".join(str(idx) for idx in indices)
        return ("GPUs " if len(indices) > 1 else "GPU ") + joined + excl
    count = task_gpu_count(task)
    if pending:
        excl_pending = " excl" if task.get("exclusive") is True and count == 1 else ""
        return f"{count} GPU{'s' if count != 1 else ''}{excl_pending}"
    return "GPU ?"


def task_slot_usage(task: dict, tasks_per_gpu: int) -> int:
    if is_cpu_task(task):
        return 0
    indices = task_gpu_indices(task)
    count = max(task_gpu_count(task), len(indices), 1)
    return count * tasks_per_gpu if count > 1 or task.get("exclusive") is True else 1


def used_slots(tasks: list[dict], tasks_per_gpu: int) -> int:
    return sum(task_slot_usage(task, tasks_per_gpu) for task in tasks)


def slots_by_gpu(tasks: list[dict], tasks_per_gpu: int) -> dict[int, int]:
    by_gpu: dict[int, int] = defaultdict(int)
    for task in tasks:
        indices = task_gpu_indices(task)
        if not indices:
            continue
        usage = tasks_per_gpu if (
            max(task_gpu_count(task), len(indices)) > 1
            or task.get("exclusive") is True
        ) else 1
        for idx in indices:
            by_gpu[idx] += usage
    return by_gpu


def task_name(task: dict) -> str:
    name = Path(str(task.get("script", "?"))).name
    if "array_index" in task and task["array_index"] is not None:
        name += f"[{task['array_index']}]"
    return name


def task_retry_label(task: dict) -> str:
    """' try 2/3' for tasks that have been auto-retried, else ''."""
    try:
        attempt = int(task.get("attempt", 0) or 0)
        max_retries = int(task.get("max_retries", 0) or 0)
    except (TypeError, ValueError):
        return ""
    if attempt <= 0:
        return ""
    return f"  try {attempt}/{max_retries}" if max_retries else f"  try {attempt}"


def task_timeout_label(task: dict) -> str:
    raw = task.get("timeout")
    try:
        timeout = float(raw)
    except (TypeError, ValueError):
        return ""
    if timeout <= 0:
        return ""
    return f"timeout {format_duration(timeout)}"


def task_resources_label(task: dict) -> str:
    """'Resources: peak GPU mem 12.3 GiB · avg util 84% (n samples)' or ''."""
    metrics = task.get("gpu_metrics")
    if not isinstance(metrics, dict):
        return ""
    parts = []
    peak = metrics.get("peak_mem_mib")
    if isinstance(peak, (int, float)):
        parts.append(f"peak GPU mem {peak / 1024:.1f} GiB")
    util = metrics.get("avg_util")
    if isinstance(util, (int, float)):
        parts.append(f"avg util {util:.0f}%")
    if not parts:
        return ""
    samples = metrics.get("samples")
    suffix = f"  ({samples} sample{'s' if samples != 1 else ''})" if samples else ""
    return "Resources: " + " · ".join(parts) + suffix


def warmup_summary(cfg: dict) -> str:
    """Human-readable warmup setting string."""
    if not cfg.get("warmup_enabled", True):
        return "disabled"
    gb = cfg.get("warmup_gb", 0.0)
    if gb and gb > 0:
        return f"{gb:g} GB per idle GPU"
    return "auto (80% free VRAM)"


def task_to_queue_record(
    task: dict,
    *,
    fresh_enqueue_time: bool = False,
    reset_retries: bool = False,
) -> dict:
    """Return only the fields that belong in queue/ for a rerun/requeue."""
    queued = {k: task[k] for k in QUEUE_TASK_KEYS if k in task}
    if reset_retries:
        queued.pop("attempt", None)
        queued.pop("last_failure", None)
    if fresh_enqueue_time or "enqueue_time" not in queued:
        queued["enqueue_time"] = iso_now()
    return queued


def failed_without_returncode_record(task: dict, note: str = "") -> dict:
    result = {k: v for k, v in task.items() if not k.startswith("_")}
    result["end_time"] = iso_now()
    result.pop("returncode", None)
    if note:
        result["failure_note"] = note
    return result


def validate_task_for_launch(task: dict) -> str | None:
    """Return an error string if a queued task JSON is structurally invalid."""
    if not isinstance(task, dict):
        return "task record is not a JSON object"
    task_id = task.get("id")
    if not isinstance(task_id, str) or not task_id or "/" in task_id or "\\" in task_id:
        return f"invalid task id: {task_id!r}"
    script = task.get("script")
    if not isinstance(script, str) or not script.strip():
        return "missing or invalid 'script' field"
    env = task.get("env", {})
    if env is not None and not isinstance(env, dict):
        return "'env' field must be an object"
    if isinstance(env, dict):
        for k, v in env.items():
            if not isinstance(k, str) or not k or "=" in k or "\x00" in k:
                return f"invalid environment variable name: {k!r}"
            if not isinstance(v, str) or "\x00" in v:
                return f"invalid environment variable value for {k!r}"
    return None
