"""
watch.py — Snapshot loader and interactive curses TUI for gpu-status.

Separates data loading, background worker threads, action dispatch, and curses
rendering from the CLI entry point. Actions capture their target task ID at
keypress time on the UI thread, and rendering uses dirty-state tracking to
avoid unnecessary 20 Hz idle redraws.
"""

import os
import queue as queue_mod
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import common as _COMMON_REF
from common import (
    DONE_DIR,
    FAILED_DIR,
    LOGS_DIR,
    QUEUE_DIR,
    RUNNING_DIR,
    SCHEDULER_HOME,
    TaskDirCache,
    age_label,
    dispatcher_action,
    is_cpu_task,
    is_dispatcher_running,
    is_paused,
    kill_task_direct,
    load_config,
    pid_matches_cmdline,
    preempt_running_task_direct,
    process_alive,
    read_dispatcher_pid,
    retry_failed_task,
    set_paused,
    set_queued_task_priority,
    signal_dispatcher,
    slots_by_gpu,
    sorted_queue,
    task_gpu_count,
    task_gpu_indices,
    task_gpu_label,
    task_name,
    task_resources_label,
    task_retry_label,
    task_slot_usage,
    task_timeout_label,
    used_slots,
    validate_config,
)
from nvidia import query_gpu_metrics, unknown_gpu_metric

LOG_TAIL_BYTES = 256 * 1024
LOG_TAIL_LINES = 5000
WATCH_LIST_HELP = (
    "Up/Down/j/k: select  Left/Right: section  Enter/Space: log  "
    "e: expand  r: retry  d: defer  x: kill  p: priority  P: pause/resume  q/Esc: quit"
)
WATCH_LOG_HELP = "Enter/Space: back  Up/Down/j/k/PgUp/PgDn: scroll  End: follow  q/Esc: quit"
GPU_HISTORY_LEN = 60
WATCH_SECTION_LIMIT = 10
_SPARK_CHARS = "▁▂▃▄▅▆▇█"


def gpu_sort_key(value) -> tuple[int, int | str]:
    try:
        return (0, int(value))
    except (TypeError, ValueError):
        return (1, str(value))


def running_sort_key(task: dict) -> tuple[tuple[int, int | str], str, str]:
    return (
        gpu_sort_key(task.get("gpu_index")),
        task.get("start_time", ""),
        task.get("id", ""),
    )


def load_status_snapshot(
    task_cache=None,
    *,
    done_limit: int | None = 5,
    failed_limit: int | None = 5,
    include_gpu_metrics: bool = False,
    query_metrics_fn=query_gpu_metrics,
    script_filter: str | None = None,
    since_iso: str | None = None,
    state_filter: str | None = None,
    group_filter: str | None = None,
    tag_filter: str | None = None,
) -> dict:
    """Collect scheduler state from SQLite in a shape shared by human, JSON, and watch views."""
    pid = read_dispatcher_pid()
    running = pid is not None
    config_error = None

    try:
        cfg = validate_config(load_config())
    except FileNotFoundError:
        cfg = {}
        config_error = "not initialised - run: gpu-scheduler init --gpus ..."
    except ValueError as exc:
        cfg = {"error": str(exc)}
        config_error = f"invalid config: {exc}"

    filter_kw = dict(
        script=script_filter,
        since=since_iso,
        group=group_filter,
        tag=tag_filter,
    )
    with _COMMON_REF.open_store(cfg=cfg if cfg and "error" not in cfg else None) as store:
        counts = store.count_by_state()
        rtasks = (
            sorted(
                store.list_tasks("running", **filter_kw),
                key=running_sort_key,
            )
            if state_filter in (None, "running")
            else []
        )
        qtasks = (
            store.list_tasks("queue", **filter_kw)
            if state_filter in (None, "queue")
            else []
        )
        dtasks = (
            store.list_tasks("done", limit=done_limit, **filter_kw)
            if state_filter in (None, "done")
            else []
        )
        ftasks = (
            store.list_tasks("failed", limit=failed_limit, **filter_kw)
            if state_filter in (None, "failed")
            else []
        )

        dep_ids = {
            dep for task in qtasks for dep in (task.get("depends_on") or [])
        }
        if dep_ids:
            done_ids, failed_ids, known_ids = store.dependency_status_sets(dep_ids)
        else:
            done_ids, failed_ids, known_ids = set(), set(), set()

    gpus = cfg.get("gpu_indices", [])
    tpg = cfg.get("tasks_per_gpu", 1)
    # Slot usage always reflects all actually running tasks even when filtered.
    all_running = rtasks
    if state_filter not in (None, "running") or script_filter or since_iso or group_filter or tag_filter:
        with _COMMON_REF.open_store(cfg=cfg if cfg and "error" not in cfg else None) as store:
            all_running = store.list_tasks("running")
    used = used_slots(all_running, tpg)
    gpu_metrics = {}
    if include_gpu_metrics and gpus:
        gpu_metrics = query_metrics_fn(gpus)

    return {
        "dispatcher": {
            "running": running,
            "pid": pid,
        },
        "config": cfg,
        "config_error": config_error,
        "paused": is_paused(),
        "slots": {
            "total": len(gpus) * tpg,
            "used": used,
            "free": len(gpus) * tpg - used,
        },
        "queue": qtasks,
        "running": rtasks,
        "done": dtasks,
        "failed": ftasks,
        "counts": {
            "running": counts["running"],
            "queue": counts["queue"],
            "done": counts["done"],
            "failed": counts["failed"],
        },
        "done_ids": done_ids,
        "failed_ids": failed_ids,
        "known_ids": known_ids,
        "gpu_metrics": gpu_metrics,
        "timestamp": datetime.now(tz=timezone.utc),
    }


def fit(text: str, width: int) -> str:
    if width <= 0:
        return ""
    text = str(text).replace("\t", "    ")
    if len(text) <= width:
        return text
    if width == 1:
        return "~"
    return text[: width - 1] + "~"


def render_bar(ratio: float | None, width: int = 12) -> str:
    width = max(1, width)
    if ratio is None:
        return "[" + ("?" * width) + "]"
    ratio = min(1.0, max(0.0, ratio))
    filled = int(round(ratio * width))
    return "[" + ("#" * filled) + ("-" * (width - filled)) + "]"


def render_sparkline(values, width: int = 24) -> str:
    """Render a utilization history (0-100 ints, None = unknown) as a sparkline."""
    vals = list(values)[-width:]
    out = []
    for v in vals:
        if v is None:
            out.append("·")
        else:
            v = min(100, max(0, int(v)))
            out.append(_SPARK_CHARS[min(len(_SPARK_CHARS) - 1, v * len(_SPARK_CHARS) // 101)])
    return "".join(out)


def gpu_activity(index: int, slots_used: int, *, dispatcher_running: bool = True) -> str:
    """Return 'busy', 'warm', or 'idle', verifying warmup pidfiles are actually live."""
    if slots_used > 0:
        return "busy"
    if not dispatcher_running:
        return "idle"
    pid_file = SCHEDULER_HOME / f"warmup_{index}.pid"
    if not pid_file.exists():
        return "idle"
    try:
        pid = int(pid_file.read_text().strip())
        if process_alive(pid):
            cmdline = Path(f"/proc/{pid}/cmdline")
            if not cmdline.exists() or pid_matches_cmdline(pid, "warmup.py"):
                return "warm"
    except (ValueError, OSError):
        pass
    return "idle"


def mib_to_gib(value: int | None) -> str:
    if value is None:
        return "--"
    return f"{value / 1024:.1f}"


def queue_dep_label(task: dict, done_ids: set, failed_ids: set, known_ids: set) -> str:
    deps = task.get("depends_on") or []
    if not deps:
        return ""
    pending = [d for d in deps if d not in done_ids]
    missing = [d for d in deps if d not in known_ids]
    if any(d in failed_ids for d in deps):
        return "dep FAILED"
    if missing:
        return "dep missing"
    if pending:
        return f"waiting {len(pending)}/{len(deps)} dep"
    return "deps ready"


def queue_dep_is_waiting(task: dict, done_ids: set, failed_ids: set, known_ids: set) -> bool:
    return queue_dep_label(task, done_ids, failed_ids, known_ids).startswith("waiting")


def format_env_pairs(env: dict) -> str:
    if not env:
        return "(none)"
    return "  ".join(f"{key}={env[key]}" for key in sorted(env))


def returncode_label(task: dict) -> str:
    return str(task["returncode"]) if "returncode" in task else "-"


def find_task_in_snapshot(snapshot: dict, task_id: str) -> tuple[str | None, dict | None]:
    for state_name in ("running", "queue", "done", "failed"):
        for task in snapshot.get(state_name, []):
            if task.get("id") == task_id:
                return state_name, task
    return None, None


def log_detail_lines(snapshot: dict, task_id: str) -> list[str]:
    state_name, task = find_task_in_snapshot(snapshot, task_id)
    if not task:
        return [f"Task metadata unavailable for {task_id}."]

    gpu_indices = task_gpu_indices(task)
    if is_cpu_task(task):
        gpu_value = ""
        first_gpu = ""
    else:
        gpu_value = ",".join(str(idx) for idx in gpu_indices) if gpu_indices else "(assigned at start)"
        first_gpu = str(gpu_indices[0]) if gpu_indices else "(assigned at start)"
    scheduler_env = {
        "CUDA_VISIBLE_DEVICES": "(CUDA ordinals not recorded)" if gpu_indices else gpu_value,
        "GPU_SCHEDULER_GPU_COUNT": str(task_gpu_count(task)),
        "GPU_SCHEDULER_GPU_INDEX": first_gpu,
        "GPU_SCHEDULER_GPU_INDICES": gpu_value,
        "GPU_SCHEDULER_TASK_ID": task.get("id", task_id),
    }
    extra_env = task.get("env") or {}
    if not isinstance(extra_env, dict):
        extra_env = {}

    lines = [
        f"Task: {task.get('id', task_id)}  state={state_name or '?'}  script={task.get('script', '?')}",
        f"Workdir: {task.get('workdir', str(Path.home()))}",
        f"Scheduler env: {format_env_pairs(scheduler_env)}",
        f"Task env: {format_env_pairs(extra_env)}",
    ]
    meta_parts = []
    if task.get("name"):
        meta_parts.append(f"name={task['name']}")
    if task.get("group_id"):
        lim = task.get("max_running")
        meta_parts.append(f"group={task['group_id']}" + (f" (max_running={lim})" if lim else ""))
    if task.get("tags"):
        meta_parts.append("tags=" + ",".join(task["tags"]))
    if meta_parts:
        lines.append("Metadata: " + "  ".join(meta_parts))
    extras = []
    if task.get("exclusive") is True:
        extras.append("exclusive")
    vram_mb = _COMMON_REF.task_vram_mb(task)
    if vram_mb is not None:
        extras.append(f"vram {_COMMON_REF.format_vram_mb(vram_mb)}")
    timeout_text = task_timeout_label(task)
    if timeout_text:
        extras.append(timeout_text)
    retry_text = task_retry_label(task).strip()
    if retry_text:
        extras.append(retry_text)
    if task.get("last_failure"):
        extras.append(f"last failure: {task['last_failure']}")
    if extras:
        lines.append("Limits: " + "  ".join(extras))
    resources = task_resources_label(task)
    if resources:
        lines.append(resources)
    return lines


def read_log_tail(
    task_id: str,
    *,
    max_bytes: int = LOG_TAIL_BYTES,
    max_lines: int = LOG_TAIL_LINES,
) -> tuple[bool, list[str], Path]:
    """Read a bounded tail of a task log, decoding invalid bytes safely."""
    log_path = LOGS_DIR / f"{task_id}.log"
    if not log_path.exists():
        return False, [f"No log yet for task {task_id}.", f"Expected: {log_path}"], log_path

    try:
        with open(log_path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            start = max(0, size - max_bytes)
            fh.seek(start)
            data = fh.read()
    except OSError as exc:
        return False, [f"Could not read log: {exc}"], log_path

    if start > 0:
        first_newline = data.find(b"\n")
        if first_newline != -1:
            data = data[first_newline + 1 :]

    text = data.decode("utf-8", errors="replace")
    lines = text.splitlines()
    if not lines:
        lines = ["(log is empty)"]
    return True, lines[-max_lines:], log_path


def watch_history_limit(value: int | None) -> int:
    return WATCH_SECTION_LIMIT if value is None else value


def watch_refresh_interval(snapshot: dict) -> float:
    cfg = snapshot.get("config") or {}
    try:
        return max(0.5, float(cfg.get("poll_interval", 1.0)))
    except (TypeError, ValueError):
        return 1.0


def watch_task_rows(
    snapshot: dict,
    *,
    expanded_sections: set[str] | None = None,
    section_limits: dict[str, int] | None = None,
) -> list[dict]:
    rows: list[dict] = []
    expanded_sections = expanded_sections or set()
    section_limits = section_limits or {
        "queue": WATCH_SECTION_LIMIT,
        "done": WATCH_SECTION_LIMIT,
        "failed": WATCH_SECTION_LIMIT,
    }
    counts = snapshot.get("counts") or {}

    def section_tasks(state_name: str) -> tuple[list[dict], int]:
        tasks = snapshot[state_name]
        total = counts.get(state_name, len(tasks))
        if state_name == "running":
            return tasks, total
        limit = max(0, section_limits.get(state_name, WATCH_SECTION_LIMIT))
        if state_name in expanded_sections:
            return tasks, total
        return tasks[:limit], total

    def add_header(state_name: str, label: str, tasks: list[dict], total: int) -> None:
        suffix = ""
        if state_name != "running":
            limit = max(0, section_limits.get(state_name, WATCH_SECTION_LIMIT))
            expanded = state_name in expanded_sections
            if expanded and len(tasks) < total:
                suffix = f" — showing {len(tasks)}/{total}, loading all…"
            elif expanded and total > limit:
                suffix = " — all, e: collapse"
            elif total > len(tasks):
                suffix = f" — showing {len(tasks)}/{total}, e: show all"
        rows.append({
            "kind": "header",
            "label": f"{label} ({total}){suffix}",
        })

    def add_task(state: str, task: dict, text: str) -> None:
        rows.append({
            "kind": "task",
            "state": state,
            "task": task,
            "id": task.get("id", ""),
            "text": text,
        })

    running, running_count = section_tasks("running")
    add_header("running", "Running", running, running_count)
    for task in running:
        extras = task_retry_label(task)
        timeout_text = task_timeout_label(task)
        if timeout_text:
            extras += f"  {timeout_text}"
        add_task(
            "running",
            task,
            f"RUN  {task.get('id', '?')}  {task_gpu_label(task)}  "
            f"pid={task.get('pid', '?')}{extras}  {task_name(task)}  {age_label(task.get('start_time', ''))}",
        )

    queue, queue_count = section_tasks("queue")
    done_ids = snapshot["done_ids"]
    failed_ids = snapshot["failed_ids"]
    known_ids = snapshot["known_ids"]
    add_header("queue", "Queue", queue, queue_count)
    for task in queue:
        prio = task.get("priority", 0)
        dep = queue_dep_label(task, done_ids, failed_ids, known_ids)
        dep_text = f"  [{dep}]" if dep else ""
        prio_text = f"p={prio}" if prio != 0 else "p=0"
        gpu_text = task_gpu_label(task, pending=True)
        add_task(
            "queue",
            task,
            f"QUE  {task.get('id', '?')}  {prio_text}{task_retry_label(task)}  {gpu_text}  "
            f"{task_name(task)}  {age_label(task.get('enqueue_time', ''))}{dep_text}",
        )

    done, done_count = section_tasks("done")
    add_header("done", "Done", done, done_count)
    for task in done:
        add_task(
            "done",
            task,
            f"DONE {task.get('id', '?')}  {task_name(task)}  {age_label(task.get('end_time', ''))}",
        )

    failed, failed_count = section_tasks("failed")
    add_header("failed", "Failed", failed, failed_count)
    for task in failed:
        note = task.get("failure_note", "")
        note_text = f"  {note}" if note else ""
        add_task(
            "failed",
            task,
            f"FAIL {task.get('id', '?')}  rc={returncode_label(task)}  "
            f"{task_name(task)}  {age_label(task.get('end_time', ''))}{note_text}",
        )

    return rows


def selectable_rows(rows: list[dict]) -> list[dict]:
    return [row for row in rows if row.get("kind") == "task"]


def selected_display_index(rows: list[dict], selected_task_id: str | None) -> int | None:
    for idx, row in enumerate(rows):
        if row.get("kind") == "task" and row.get("id") == selected_task_id:
            return idx
    return None


def sync_watch_selection(state, rows: list[dict]) -> None:
    selectable = selectable_rows(rows)
    if not selectable:
        state.selected_index = 0
        state.selected_task_id = None
        return

    if state.selected_task_id:
        for idx, row in enumerate(selectable):
            if row.get("id") == state.selected_task_id:
                state.selected_index = idx
                return

    state.selected_index = min(state.selected_index, len(selectable) - 1)
    state.selected_task_id = selectable[state.selected_index].get("id")


class WatchState:
    def __init__(
        self,
        *,
        section_limits: dict[str, int] | None = None,
        expanded_sections: set[str] | None = None,
    ) -> None:
        self._msg_lock = threading.Lock()
        self.mode = "list"
        self.selected_index = 0
        self.selected_task_id: str | None = None
        self.log_task_id: str | None = None
        self.list_scroll = 0
        self.log_scroll = 0
        self.log_follow = True
        self.log_visible_height = 1
        self.log_total_lines = 0
        self.snapshot: dict | None = None
        self.last_running = False
        self.message = ""
        self.message_attr = "muted"
        self.message_until = 0.0
        self.expanding_section: str | None = None
        self.section_limits = {
            "queue": WATCH_SECTION_LIMIT,
            "done": WATCH_SECTION_LIMIT,
            "failed": WATCH_SECTION_LIMIT,
            **(section_limits or {}),
        }
        self.expanded_sections = set(expanded_sections or set())

    def set_message(self, message: str, attr: str = "muted", ttl: float = 4.0) -> None:
        with self._msg_lock:
            self.message = message
            self.message_attr = attr
            self.message_until = time.monotonic() + ttl

    def get_message(self) -> tuple[str, str, bool]:
        with self._msg_lock:
            active = bool(self.message and time.monotonic() < self.message_until)
            return self.message, self.message_attr, active

    def clear_message(self) -> None:
        with self._msg_lock:
            self.message = ""
            self.message_until = 0.0


def watch_rows_for_state(snapshot: dict, state: WatchState) -> list[dict]:
    return watch_task_rows(
        snapshot,
        expanded_sections=state.expanded_sections,
        section_limits=state.section_limits,
    )


def set_watch_message(state: WatchState, message: str, attr: str = "muted", ttl: float = 4.0) -> None:
    state.set_message(message, attr, ttl)


def _curses_attrs(curses):
    attrs = {"normal": 0}
    if curses.has_colors():
        try:
            curses.start_color()
            curses.use_default_colors()
            curses.init_pair(1, curses.COLOR_GREEN, -1)
            curses.init_pair(2, curses.COLOR_YELLOW, -1)
            curses.init_pair(3, curses.COLOR_RED, -1)
            curses.init_pair(4, curses.COLOR_CYAN, -1)
            curses.init_pair(5, curses.COLOR_BLACK, curses.COLOR_CYAN)
            curses.init_pair(6, curses.COLOR_WHITE, -1)
            attrs.update({
                "green": curses.color_pair(1),
                "yellow": curses.color_pair(2),
                "red": curses.color_pair(3),
                "cyan": curses.color_pair(4),
                "selected": curses.color_pair(5) | curses.A_BOLD,
                "muted": curses.color_pair(6),
            })
            attrs["bold"] = curses.A_BOLD
            return attrs
        except curses.error:
            pass
    attrs.update({
        "green": curses.A_BOLD,
        "yellow": curses.A_BOLD,
        "red": curses.A_BOLD,
        "cyan": curses.A_BOLD,
        "selected": curses.A_REVERSE,
        "muted": 0,
    })
    attrs["bold"] = curses.A_BOLD
    return attrs


def _add_text(screen, y: int, x: int, text: str, width: int, attr: int = 0) -> None:
    if width <= 0 or y < 0 or x < 0:
        return
    try:
        screen.addnstr(y, x, fit(text, width), width, attr)
    except Exception:
        pass


def _draw_gpu_line(
    screen, y: int, width: int, gpu_idx: int, slots_used: int, slots_total: int,
    metric: dict, history=None, attrs: dict | None = None, *, dispatcher_running: bool = True,
) -> None:
    util = metric.get("gpu_util")
    mem_used = metric.get("mem_used")
    mem_total = metric.get("mem_total")
    mem_free = metric.get("mem_free")
    util_ratio = None if util is None else util / 100
    mem_ratio = None
    if mem_used is not None and mem_total:
        mem_ratio = mem_used / mem_total

    activity = gpu_activity(gpu_idx, slots_used, dispatcher_running=dispatcher_running)
    util_text = "--%" if util is None else f"{util:3d}%"
    mem_text = f"{mib_to_gib(mem_used)}/{mib_to_gib(mem_total)} GB"
    free_text = f"{mib_to_gib(mem_free)} GB free"
    spark = f" {render_sparkline(history, 24)}" if history else ""
    line = (
        f"GPU {gpu_idx:<3} {activity:<4} slots {slots_used}/{slots_total}  "
        f"util {render_bar(util_ratio, 10)} {util_text}{spark}  "
        f"mem {render_bar(mem_ratio, 14)} {mem_text}  {free_text}"
    )
    attr = 0
    if attrs:
        attr = {"busy": attrs["green"], "warm": attrs["yellow"]}.get(activity, attrs["muted"])
    _add_text(screen, y, 0, line, width, attr)


def _draw_watch_header(screen, snapshot: dict, attrs: dict, width: int) -> int:
    dispatcher = snapshot["dispatcher"]
    cfg = snapshot["config"]
    if dispatcher["running"]:
        status = f"Dispatcher running (PID {dispatcher['pid']})"
        status_attr = attrs["green"] | attrs["bold"]
    else:
        status = "Dispatcher stopped"
        status_attr = attrs["red"] | attrs["bold"]

    stamp = snapshot["timestamp"].astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    stamp_x = max(0, width - len(stamp) - 1)
    left_limit = max(0, stamp_x - 1) if stamp_x > 20 else width

    title = f"gpu-status --watch  {status}"
    _add_text(screen, 0, 0, title, left_limit, status_attr)
    if snapshot.get("paused"):
        paused_x = len(title) + 2
        if paused_x < left_limit:
            _add_text(screen, 0, paused_x, "‖ PAUSED", left_limit - paused_x, attrs["yellow"] | attrs["bold"])
    if stamp_x > 0:
        _add_text(screen, 0, stamp_x, stamp, width - stamp_x, attrs["muted"])

    if snapshot["config_error"]:
        _add_text(screen, 1, 0, snapshot["config_error"], width, attrs["yellow"])
        return 3

    gpus = cfg.get("gpu_indices", [])
    tpg = cfg.get("tasks_per_gpu", 1)
    slots = snapshot["slots"]
    summary = (
        f"GPUs {gpus}  slots {slots['used']}/{slots['total']}  "
        f"tasks_per_gpu {tpg}  refresh {watch_refresh_interval(snapshot):.1f}s"
    )
    _add_text(screen, 1, 0, summary, width, attrs["muted"])

    by_gpu = slots_by_gpu(snapshot["running"], tpg)

    y = 2
    metrics = snapshot.get("gpu_metrics") or {}
    history = snapshot.get("gpu_history") or {}
    for gpu_idx in gpus:
        _draw_gpu_line(
            screen, y, width, gpu_idx, by_gpu.get(gpu_idx, 0), tpg,
            metrics.get(gpu_idx, unknown_gpu_metric(gpu_idx)),
            history.get(gpu_idx), attrs,
            dispatcher_running=dispatcher["running"],
        )
        y += 1
    return y + 1


def _draw_help(screen, height: int, width: int, mode: str, attrs: dict) -> None:
    help_text = WATCH_LOG_HELP if mode == "log" else WATCH_LIST_HELP
    _add_text(screen, height - 1, 0, help_text, width, attrs["muted"])


def _draw_watch_message(screen, height: int, width: int, state: WatchState, attrs: dict) -> None:
    if height < 2:
        return
    msg, attr_name, active = state.get_message()
    if active:
        attr = attrs.get(attr_name, attrs["muted"])
        _add_text(screen, height - 2, 0, msg, width, attr)


def _draw_list_view(screen, snapshot: dict, state: WatchState, attrs: dict, start_y: int, height: int, width: int) -> None:
    rows = watch_rows_for_state(snapshot, state)
    sync_watch_selection(state, rows)
    display_idx = selected_display_index(rows, state.selected_task_id)
    visible_height = max(1, height - start_y - 2)

    if display_idx is not None:
        if display_idx < state.list_scroll:
            state.list_scroll = display_idx
        elif display_idx >= state.list_scroll + visible_height:
            state.list_scroll = display_idx - visible_height + 1
    state.list_scroll = max(0, min(state.list_scroll, max(0, len(rows) - visible_height)))

    y = start_y
    for row in rows[state.list_scroll : state.list_scroll + visible_height]:
        if row["kind"] == "header":
            _add_text(screen, y, 0, row["label"], width, attrs["bold"])
        else:
            attr = 0
            state_name = row.get("state")
            if state_name == "running":
                attr = attrs["green"]
            elif state_name == "queue":
                task = row.get("task") or {}
                if queue_dep_is_waiting(task, snapshot["done_ids"], snapshot["failed_ids"], snapshot["known_ids"]):
                    attr = attrs["yellow"]
            elif state_name == "failed":
                attr = attrs["red"]
            elif state_name == "done":
                attr = attrs["cyan"]
            if row.get("id") == state.selected_task_id:
                attr = attrs["selected"]
            _add_text(screen, y, 0, row["text"], width, attr)
        y += 1

    if not selectable_rows(rows):
        _add_text(screen, start_y, 0, "No tasks in running, queue, failed, or done.", width, attrs["muted"])


def _draw_log_view(screen, snapshot: dict, state: WatchState, attrs: dict, start_y: int, height: int, width: int, log_cache=None) -> None:
    task_id = state.log_task_id or state.selected_task_id
    if not task_id:
        _add_text(screen, start_y, 0, "No task selected.", width, attrs["muted"])
        return

    if log_cache is not None:
        exists, lines, log_path = log_cache.read(task_id)
    else:
        exists, lines, log_path = read_log_tail(task_id)
    detail_lines = log_detail_lines(snapshot, task_id)
    max_detail_lines = max(0, height - start_y - 5)
    if len(detail_lines) > max_detail_lines:
        detail_lines = detail_lines[:max_detail_lines]

    log_start_y = start_y + 2 + len(detail_lines)
    visible_height = max(1, height - log_start_y - 2)
    state.log_visible_height = visible_height
    state.log_total_lines = len(lines)
    max_top = max(0, len(lines) - visible_height)
    if state.log_follow:
        state.log_scroll = max_top
    else:
        state.log_scroll = max(0, min(state.log_scroll, max_top))

    status = "following" if state.log_follow else "paused"
    title_attr = attrs["green"] if exists else attrs["yellow"]
    _add_text(screen, start_y, 0, f"Log: {task_id}  ({status})", width, title_attr | attrs["bold"])
    _add_text(screen, start_y + 1, 0, str(log_path), width, attrs["muted"])

    y = start_y + 2
    for detail in detail_lines:
        _add_text(screen, y, 0, detail, width, attrs["muted"])
        y += 1

    for line in lines[state.log_scroll : state.log_scroll + visible_height]:
        _add_text(screen, y, 0, line, width)
        y += 1


def move_selection(state: WatchState, rows: list[dict], delta: int) -> None:
    selectable = selectable_rows(rows)
    if not selectable:
        state.selected_index = 0
        state.selected_task_id = None
        return
    state.selected_index = min(max(0, state.selected_index + delta), len(selectable) - 1)
    state.selected_task_id = selectable[state.selected_index].get("id")


def jump_selection(state: WatchState, rows: list[dict], index: int) -> None:
    selectable = selectable_rows(rows)
    if not selectable:
        state.selected_index = 0
        state.selected_task_id = None
        return
    state.selected_index = min(max(0, index), len(selectable) - 1)
    state.selected_task_id = selectable[state.selected_index].get("id")


def jump_section(state: WatchState, rows: list[dict], direction: int) -> None:
    selectable = selectable_rows(rows)
    if not selectable:
        state.selected_index = 0
        state.selected_task_id = None
        return

    sync_watch_selection(state, rows)
    current_index = min(max(0, state.selected_index), len(selectable) - 1)
    current_state = selectable[current_index].get("state")
    scan = (
        range(current_index + 1, len(selectable))
        if direction > 0
        else range(current_index - 1, -1, -1)
    )

    target_state = None
    for idx in scan:
        candidate_state = selectable[idx].get("state")
        if candidate_state != current_state:
            target_state = candidate_state
            break
    if target_state is None:
        return

    for idx, row in enumerate(selectable):
        if row.get("state") == target_state:
            state.selected_index = idx
            state.selected_task_id = row.get("id")
            return


def selected_watch_row(snapshot: dict, state: WatchState) -> dict | None:
    if snapshot is None:
        return None
    rows = watch_rows_for_state(snapshot, state)
    sync_watch_selection(state, rows)
    for row in selectable_rows(rows):
        if row.get("id") == state.selected_task_id:
            return row
    return None


def watch_toggle_selected_section(state: WatchState) -> str | None:
    """Expand/collapse the selected bounded section; return its state name."""
    if state.snapshot is None:
        return None
    row = selected_watch_row(state.snapshot, state)
    section = row.get("state") if row else None
    if section not in {"queue", "done", "failed"}:
        set_watch_message(state, "Running tasks are always shown in full.", "muted")
        return None

    if section in state.expanded_sections:
        state.expanded_sections.remove(section)
        state.expanding_section = None
        limit = max(0, state.section_limits[section])
        visible = state.snapshot.get(section, [])[:limit]
        if visible and state.selected_task_id not in {task.get("id") for task in visible}:
            state.selected_task_id = visible[-1].get("id")
        set_watch_message(state, f"{section.title()} collapsed to {limit} tasks.", "muted")
    else:
        state.expanded_sections.add(section)
        total = (state.snapshot.get("counts") or {}).get(section, len(state.snapshot.get(section, [])))
        if len(state.snapshot.get(section, [])) < total:
            state.expanding_section = section
            set_watch_message(state, f"Expanding {section}…", "muted", ttl=20.0)
        else:
            state.expanding_section = None
            set_watch_message(state, f"Showing all {total} {section} tasks.", "muted")
    return section


def watch_retry_selected(
    state: WatchState,
    *,
    task_id: str | None = None,
    row_state: str | None = None,
) -> bool:
    if task_id is None:
        row = selected_watch_row(state.snapshot, state)
        row_state = row.get("state") if row else None
        task_id = row.get("id", "") if row else ""
    if not task_id or row_state != "failed":
        set_watch_message(state, "Select a failed task to retry.", "yellow")
        return False

    try:
        if is_dispatcher_running():
            result = dispatcher_action("retry_task", timeout=10.0, task_ref=task_id)
            if result is None:
                set_watch_message(state, f"Retry requested for {task_id}; waiting for dispatcher.", "yellow")
                return True
            if not result.get("ok"):
                raise RuntimeError(result.get("message", "retry request failed"))
        else:
            retry_failed_task(task_id)
            signal_dispatcher()
    except Exception as exc:
        set_watch_message(state, f"Retry failed: {exc}", "red")
        return False

    set_watch_message(state, f"Retried {task_id}; moved back to queue.", "green")
    return True


def watch_defer_selected(
    state: WatchState,
    *,
    task_id: str | None = None,
    row_state: str | None = None,
) -> bool:
    if task_id is None:
        row = selected_watch_row(state.snapshot, state)
        row_state = row.get("state") if row else None
        task_id = row.get("id", "") if row else ""
    if not task_id or row_state != "running":
        set_watch_message(state, "Select a running task to defer.", "yellow")
        return False

    try:
        if is_dispatcher_running():
            result = dispatcher_action("preempt", timeout=15.0, task_ref=task_id)
            if result is None:
                set_watch_message(state, f"Defer requested for {task_id}; waiting for dispatcher.", "yellow")
                return True
            if not result.get("ok"):
                raise RuntimeError(result.get("message", "defer request failed"))
        else:
            preempt_running_task_direct(task_id, fresh_enqueue_time=True)
    except Exception as exc:
        set_watch_message(state, f"Defer failed: {exc}", "red")
        return False

    set_watch_message(state, f"Deferred {task_id}; moved back to queue.", "green")
    return True


def watch_kill_selected(
    state: WatchState,
    *,
    task_id: str | None = None,
    row_state: str | None = None,
) -> bool:
    if task_id is None:
        row = selected_watch_row(state.snapshot, state)
        row_state = row.get("state") if row else None
        task_id = row.get("id", "") if row else ""
    if not task_id or row_state not in {"running", "queue"}:
        set_watch_message(state, "Select a running or queued task to kill.", "yellow")
        return False

    try:
        if is_dispatcher_running():
            result = dispatcher_action("kill_task", timeout=15.0, task_ref=task_id)
            if result is None:
                set_watch_message(state, f"Kill requested for {task_id}; waiting for dispatcher.", "yellow")
                return True
            if not result.get("ok"):
                raise RuntimeError(result.get("message", "kill request failed"))
        else:
            kill_task_direct(task_id)
    except Exception as exc:
        set_watch_message(state, f"Kill failed: {exc}", "red")
        return False

    set_watch_message(state, f"Killed {task_id}; moved to failed.", "green")
    return True


def _prompt_priority(screen, height: int, width: int, attrs: dict, task_id: str) -> str | None:
    import curses

    prompt = f"New priority for {task_id}: "
    y = max(0, height - 2)
    try:
        screen.timeout(-1)
        screen.move(y, 0)
        screen.clrtoeol()
        _add_text(screen, y, 0, prompt, width, attrs["bold"])
        screen.refresh()
        curses.echo()
        try:
            curses.curs_set(1)
        except curses.error:
            pass
        raw = screen.getstr(y, min(len(prompt), max(0, width - 1)), 20)
    except (KeyboardInterrupt, curses.error):
        return None
    finally:
        screen.timeout(50)
        curses.noecho()
        try:
            curses.curs_set(0)
        except curses.error:
            pass

    return raw.decode("utf-8", errors="replace").strip()


def watch_change_priority_selected(
    state: WatchState,
    priority: int,
    *,
    task_id: str | None = None,
    row_state: str | None = None,
) -> bool:
    if task_id is None:
        row = selected_watch_row(state.snapshot, state)
        row_state = row.get("state") if row else None
        task_id = row.get("id", "") if row else ""
    if not task_id or row_state != "queue":
        set_watch_message(state, "Select a queued task to change priority.", "yellow")
        return False

    try:
        if is_dispatcher_running():
            result = dispatcher_action(
                "set_priority",
                timeout=10.0,
                task_ref=task_id,
                priority=priority,
            )
            if result is None:
                set_watch_message(state, f"Priority change requested for {task_id}.", "yellow")
                return True
            if not result.get("ok"):
                raise RuntimeError(result.get("message", "priority request failed"))
        else:
            set_queued_task_priority(task_id, priority)
    except Exception as exc:
        set_watch_message(state, f"Priority change failed: {exc}", "red")
        return False

    set_watch_message(state, f"Priority for {task_id} set to {priority}.", "green")
    return True


def watch_toggle_pause(state: WatchState) -> None:
    try:
        if is_paused():
            set_paused(False)
            signal_dispatcher()
            set_watch_message(state, "Dispatching resumed.", "green")
        else:
            set_paused(True)
            signal_dispatcher()
            set_watch_message(state, "Dispatching paused — queue will not drain.", "yellow")
    except Exception as exc:
        set_watch_message(state, f"Pause toggle failed: {exc}", "red")


class SnapshotWorker(threading.Thread):
    """Builds status snapshots (disk + nvidia-smi) off the UI thread."""

    def __init__(
        self,
        done_limit: int | None,
        failed_limit: int | None,
        *,
        load_snapshot_fn,
        query_metrics_fn,
    ):
        super().__init__(daemon=True, name="gpu-status-snapshot")
        self._done_limit = done_limit
        self._failed_limit = failed_limit
        self._load_snapshot_fn = load_snapshot_fn
        self._query_metrics_fn = query_metrics_fn
        self._lock = threading.Lock()
        self._snapshot: dict | None = None
        self._seq = 0
        self._last_error: str | None = None
        self._wake = threading.Event()
        self._stopped = threading.Event()
        self._history: dict[int, deque] = {}
        self._metrics: dict[int, dict] = {}

    def run(self) -> None:
        while not self._stopped.is_set():
            interval = 1.0
            try:
                with self._lock:
                    done_limit = self._done_limit
                    failed_limit = self._failed_limit
                snap = self._load_snapshot_fn(
                    done_limit=done_limit,
                    failed_limit=failed_limit,
                    include_gpu_metrics=False,
                )
                # Keep the previous sample visible while nvidia-smi collects
                # the next one so bars never flicker with question marks.
                snap["gpu_metrics"] = dict(self._metrics)
                snap["gpu_history"] = {
                    idx: list(dq) for idx, dq in self._history.items()
                }
                with self._lock:
                    self._snapshot = snap
                    self._seq += 1
                    self._last_error = None

                gpus = (snap.get("config") or {}).get("gpu_indices", [])
                metrics = self._query_metrics_fn(gpus) if gpus else {}
                self._metrics = metrics
                for idx, metric in metrics.items():
                    dq = self._history.setdefault(idx, deque(maxlen=GPU_HISTORY_LEN))
                    dq.append(metric.get("gpu_util"))
                enriched = dict(snap)
                enriched["gpu_metrics"] = metrics
                enriched["gpu_history"] = {
                    idx: list(dq) for idx, dq in self._history.items()
                }
                with self._lock:
                    self._snapshot = enriched
                    self._seq += 1
                    self._last_error = None
                interval = watch_refresh_interval(enriched)
            except Exception as exc:
                with self._lock:
                    self._last_error = str(exc)
            self._wake.wait(timeout=interval)
            self._wake.clear()

    def latest(self) -> dict | None:
        with self._lock:
            return self._snapshot

    def latest_with_meta(self) -> tuple[dict | None, int, str | None]:
        with self._lock:
            return self._snapshot, self._seq, self._last_error

    def force_refresh(self) -> None:
        self._wake.set()

    def set_history_limits(self, done_limit: int | None, failed_limit: int | None) -> None:
        with self._lock:
            self._done_limit = done_limit
            self._failed_limit = failed_limit
        self.force_refresh()

    def stop(self) -> None:
        self._stopped.set()
        self._wake.set()


class ActionWorker(threading.Thread):
    """Runs task actions (retry/defer/kill/priority) off the UI thread."""

    def __init__(self, snapshot_worker: SnapshotWorker):
        super().__init__(daemon=True, name="gpu-status-actions")
        self._queue: queue_mod.Queue = queue_mod.Queue()
        self._snapshot_worker = snapshot_worker

    def run(self) -> None:
        while True:
            fn = self._queue.get()
            if fn is None:
                return
            try:
                fn()
            except Exception:
                pass
            self._snapshot_worker.force_refresh()

    def submit(self, fn) -> None:
        self._queue.put(fn)

    def stop(self) -> None:
        self._queue.put(None)


class LogTailCache:
    """Re-read the displayed log tail only when the file actually changes."""

    def __init__(self):
        self._task_id: str | None = None
        self._sig = None
        self._result = None

    def signature(self, task_id: str | None):
        if not task_id:
            return None
        log_path = LOGS_DIR / f"{task_id}.log"
        try:
            st = log_path.stat()
            return (st.st_mtime_ns, st.st_size, st.st_ino)
        except OSError:
            return None

    def read(self, task_id: str):
        sig = self.signature(task_id)
        if task_id == self._task_id and sig == self._sig and self._result is not None:
            return self._result
        self._task_id = task_id
        self._sig = sig
        self._result = read_log_tail(task_id)
        return self._result


def watch_loop(screen, args, *, worker_factory) -> bool:
    import curses

    try:
        curses.curs_set(0)
    except curses.error:
        pass
    screen.nodelay(False)
    screen.timeout(50)
    attrs = _curses_attrs(curses)

    done_limit = watch_history_limit(args.done)
    failed_limit = watch_history_limit(args.failed)
    state = WatchState(
        section_limits={
            "queue": WATCH_SECTION_LIMIT,
            "done": done_limit,
            "failed": failed_limit,
        },
        expanded_sections={"queue"} if args.queue else set(),
    )

    snapshot_worker = worker_factory(done_limit, failed_limit)
    snapshot_worker.start()
    action_worker = ActionWorker(snapshot_worker)
    action_worker.start()
    log_cache = LogTailCache()

    def run_action(fn, *fn_args, **fn_kwargs) -> None:
        set_watch_message(state, "Working…", "muted", ttl=20.0)
        action_worker.submit(lambda: fn(*fn_args, **fn_kwargs))

    last_render_key = None
    last_render_time = 0.0
    start_y = 0

    try:
        while True:
            snap, snap_seq, snap_err = snapshot_worker.latest_with_meta()
            if snap is not None:
                state.snapshot = snap
                state.last_running = snap["dispatcher"]["running"]
                # Clear "Expanding …" once the background worker has loaded the full section.
                if state.expanding_section is not None:
                    sec = state.expanding_section
                    total = (snap.get("counts") or {}).get(sec, len(snap.get(sec, [])))
                    if len(snap.get(sec, [])) >= total:
                        state.expanding_section = None
                        state.clear_message()

            height, width = screen.getmaxyx()
            msg_text, msg_attr, msg_active = state.get_message()
            log_sig = (
                log_cache.signature(state.log_task_id or state.selected_task_id)
                if state.mode == "log"
                else None
            )
            now = time.monotonic()
            render_key = (
                snap_seq,
                snap_err,
                state.mode,
                state.selected_task_id,
                state.list_scroll,
                state.log_task_id,
                state.log_scroll,
                state.log_follow,
                log_sig,
                msg_text if msg_active else "",
                msg_attr if msg_active else "",
                height,
                width,
                frozenset(state.expanded_sections),
            )
            # Only redraw when state actually changed or 1s elapsed (for relative ages).
            if render_key != last_render_key or (now - last_render_time) >= 1.0:
                screen.erase()
                if state.snapshot is None:
                    if snap_err:
                        _add_text(screen, 0, 0, f"Error loading scheduler state: {snap_err}", width, attrs["red"])
                    else:
                        _add_text(screen, 0, 0, "Loading scheduler state…", width, attrs["muted"])
                    _draw_help(screen, height, width, state.mode, attrs)
                    screen.refresh()
                elif height < 8 or width < 50:
                    _add_text(screen, 0, 0, "Terminal too small for gpu-status --watch.", width, attrs["yellow"])
                    _draw_help(screen, height, width, state.mode, attrs)
                    screen.refresh()
                else:
                    start_y = _draw_watch_header(screen, state.snapshot, attrs, width)
                    if state.mode == "log":
                        _draw_log_view(screen, state.snapshot, state, attrs, start_y, height, width,
                                       log_cache=log_cache)
                    else:
                        _draw_list_view(screen, state.snapshot, state, attrs, start_y, height, width)
                    _draw_watch_message(screen, height, width, state, attrs)
                    _draw_help(screen, height, width, state.mode, attrs)
                    screen.refresh()
                last_render_key = render_key
                last_render_time = now

            try:
                key = screen.getch()
            except KeyboardInterrupt:
                break
            if key == -1:
                continue
            if key == curses.KEY_RESIZE:
                last_render_key = None
                continue
            if key in (ord("q"), 27, 3):
                break
            if state.snapshot is None:
                continue

            if key == ord("P"):
                watch_toggle_pause(state)
                snapshot_worker.force_refresh()
                continue

            if state.mode == "log":
                visible_height = max(1, state.log_visible_height)
                max_top = max(0, state.log_total_lines - visible_height)
                if key in (ord("\n"), ord("\r"), ord(" ")):
                    state.mode = "list"
                    state.log_follow = True
                elif key in (curses.KEY_UP, ord("k")):
                    state.log_follow = False
                    state.log_scroll = max(0, state.log_scroll - 1)
                elif key in (curses.KEY_DOWN, ord("j")):
                    state.log_scroll = min(max_top, state.log_scroll + 1)
                    if state.log_scroll >= max_top:
                        state.log_follow = True
                elif key == curses.KEY_PPAGE:
                    state.log_follow = False
                    state.log_scroll = max(0, state.log_scroll - visible_height)
                elif key == curses.KEY_NPAGE:
                    state.log_scroll = min(max_top, state.log_scroll + visible_height)
                    state.log_follow = state.log_scroll >= max_top
                elif key == curses.KEY_HOME:
                    state.log_follow = False
                    state.log_scroll = 0
                elif key == curses.KEY_END:
                    state.log_follow = True
                continue

            rows = watch_rows_for_state(state.snapshot, state)
            sync_watch_selection(state, rows)
            page = max(1, height - start_y - 2)
            if key in (curses.KEY_DOWN, ord("j")):
                move_selection(state, rows, 1)
            elif key in (curses.KEY_UP, ord("k")):
                move_selection(state, rows, -1)
            elif key == curses.KEY_RIGHT:
                jump_section(state, rows, 1)
            elif key == curses.KEY_LEFT:
                jump_section(state, rows, -1)
            elif key == curses.KEY_NPAGE:
                move_selection(state, rows, page)
            elif key == curses.KEY_PPAGE:
                move_selection(state, rows, -page)
            elif key == curses.KEY_HOME:
                jump_selection(state, rows, 0)
            elif key == curses.KEY_END:
                jump_selection(state, rows, len(selectable_rows(rows)) - 1)
            elif key in (ord("\n"), ord("\r"), ord(" ")):
                if state.selected_task_id:
                    state.log_task_id = state.selected_task_id
                    state.mode = "log"
                    state.log_follow = True
                    state.log_scroll = 0
            elif key == ord("e"):
                section = watch_toggle_selected_section(state)
                if section in {"done", "failed"}:
                    snapshot_worker.set_history_limits(
                        None if "done" in state.expanded_sections else done_limit,
                        None if "failed" in state.expanded_sections else failed_limit,
                    )
            elif key == ord("r"):
                # Capture target task at keypress time so moving the cursor
                # before ActionWorker executes never acts on the wrong task.
                row = selected_watch_row(state.snapshot, state)
                if not row or row.get("state") != "failed":
                    set_watch_message(state, "Select a failed task to retry.", "yellow")
                else:
                    run_action(
                        watch_retry_selected,
                        state,
                        task_id=row.get("id", ""),
                        row_state=row.get("state"),
                    )
            elif key == ord("d"):
                row = selected_watch_row(state.snapshot, state)
                if not row or row.get("state") != "running":
                    set_watch_message(state, "Select a running task to defer.", "yellow")
                else:
                    run_action(
                        watch_defer_selected,
                        state,
                        task_id=row.get("id", ""),
                        row_state=row.get("state"),
                    )
            elif key == ord("x"):
                row = selected_watch_row(state.snapshot, state)
                if not row or row.get("state") not in {"running", "queue"}:
                    set_watch_message(state, "Select a running or queued task to kill.", "yellow")
                else:
                    run_action(
                        watch_kill_selected,
                        state,
                        task_id=row.get("id", ""),
                        row_state=row.get("state"),
                    )
            elif key == ord("p"):
                row = selected_watch_row(state.snapshot, state)
                if not row or row.get("state") != "queue":
                    set_watch_message(state, "Select a queued task to change priority.", "yellow")
                else:
                    target_id = row.get("id", "")
                    raw_priority = _prompt_priority(screen, height, width, attrs, target_id)
                    last_render_key = None
                    if raw_priority is None or raw_priority == "":
                        set_watch_message(state, "Priority change cancelled.", "muted")
                    else:
                        try:
                            priority = int(raw_priority)
                        except ValueError:
                            set_watch_message(state, f"Invalid priority: {raw_priority!r}", "red")
                        else:
                            run_action(
                                watch_change_priority_selected,
                                state,
                                priority,
                                task_id=target_id,
                                row_state="queue",
                            )
    finally:
        snapshot_worker.stop()
        action_worker.stop()

    return state.last_running
