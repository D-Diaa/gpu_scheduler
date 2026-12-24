#!/usr/bin/env python3
"""
dispatcher.py — GPU Scheduler v2 daemon (SQLite WAL + non-blocking event loop).

Responsibilities
----------------
1. Owns a fixed set of GPU indices (from config.json).
2. Keeps each fully idle GPU warm by running warmup.py in a subprocess.
3. Reads and updates task state atomically in SQLite (state.db) while serving
   live CLI control actions over a Unix domain socket (dispatcher.sock) in a
   select()-driven event loop woken immediately via signal.set_wakeup_fd().
4. Dispatches tasks to GPU slots (up to tasks_per_gpu concurrent tasks per
   GPU), spreading load evenly across GPUs.
5. Enforces per-task timeouts, automatic retries, per-attempt history, event
   auditing, and pinned anti-starvation draining for whole-GPU tasks.
6. When a task finishes and a GPU becomes fully idle, restarts warmup.
7. Writes its PID to dispatcher.pid atomically so CLI tools can signal it.
"""

import fcntl
import logging
import logging.handlers
import os
import select
import signal
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

_LIB = Path(__file__).parent
if str(_LIB) not in sys.path:
    sys.path.insert(0, str(_LIB))

from common import (
    CONFIG_FILE,
    DEFAULT_CONFIG,
    DISPATCHER_LOG,
    EXIT_CODES_DIR,
    LOCK_FILE,
    LOGS_DIR,
    PID_FILE,
    REQUEST_RESULTS_DIR,
    REQUESTS_DIR,
    SCHEDULER_HOME,
    SOCKET_FILE,
    cleanup_exit_code,
    ensure_state_dirs,
    format_duration,
    format_vram_mb,
    is_cpu_task,
    is_paused,
    iso_now,
    kill_process_tree,
    list_tasks,
    load_config,
    open_store,
    parse_iso,
    pid_matches_cmdline,
    proc_ppid_map,
    process_alive,
    process_starttime,
    process_tree_pids,
    record_pid_starttimes,
    signal_process_tree,
    task_gpu_indices,
    task_requires_exclusive_gpus,
    task_vram_mb,
    terminate_process_group,
    validate_config,
    validate_task_for_launch,
    write_dispatcher_request_result,
    write_file_atomic,
)
from ipc import IpcServer, send_response
from nvidia import (
    CUDA_DEVICE_ORDER, AsyncSmiProbe, MetricsSampler, query_gpu_vram_totals,
    resolve_gpu_ordinals,
)
from scheduler import (
    GPU,
    Allocation,
    BulkKillGroup,
    DrainTracker,
    PendingKill,
    PendingLaunch,
    Slot,
    find_gpus_for_task,
)

WARMUP_STOP_TIMEOUT  = 8.0    # SIGTERM -> SIGKILL escalation for warmup
GATE_COOLDOWN        = 5.0    # per-GPU pause after a memory-readiness timeout
SMI_PROBE_INTERVAL   = 0.5    # min spacing between gate probes on one GPU
RESULTS_TTL          = 300.0  # request-results/ garbage collection age
REQUEST_TTL          = 120.0  # requests older than this are expired, not executed
FAST_TICK            = 0.05   # loop tick while launches/kills are in flight
DISPATCHER_LOG_BYTES = 10 * 1024 * 1024
DISPATCHER_LOG_KEEP  = 5
WARMUP_LOG_MAX_BYTES = 2 * 1024 * 1024


def _warmup_pid_file(gpu_index: int) -> Path:
    return SCHEDULER_HOME / f"warmup_{gpu_index}.pid"


def _pid_is_warmup(pid: int) -> bool:
    """True only if the PID's command line is actually a warmup.py process."""
    return pid_matches_cmdline(pid, "warmup.py")


def _kill_orphaned_warmups(gpu_indices: list) -> None:
    """Kill warmup processes left over from a previous unclean shutdown."""
    for idx in gpu_indices:
        pid_file = _warmup_pid_file(idx)
        if not pid_file.exists():
            continue
        try:
            pid = int(pid_file.read_text().strip())
            if _pid_is_warmup(pid):
                try:
                    os.killpg(os.getpgid(pid), signal.SIGKILL)
                except (ProcessLookupError, OSError):
                    pass
        except Exception:
            pass
        pid_file.unlink(missing_ok=True)


# ── Logging ───────────────────────────────────────────────────────────────────

def _setup_logging() -> logging.Logger:
    SCHEDULER_HOME.mkdir(parents=True, exist_ok=True)
    fmt = "%(asctime)s [%(levelname)s] %(message)s"
    file_handler = logging.handlers.RotatingFileHandler(
        DISPATCHER_LOG,
        maxBytes=DISPATCHER_LOG_BYTES,
        backupCount=DISPATCHER_LOG_KEEP,
    )
    handlers: list[logging.Handler] = [file_handler]
    try:
        if sys.stdout.isatty():
            handlers.append(logging.StreamHandler(sys.stdout))
    except (ValueError, OSError):
        pass
    logging.basicConfig(level=logging.INFO, format=fmt, handlers=handlers, force=True)
    return logging.getLogger("dispatcher")


# ── Dispatcher ────────────────────────────────────────────────────────────────

class Dispatcher:
    def __init__(self):
        ensure_state_dirs()
        self.log                = _setup_logging()
        self._lock_fh           = None
        self._acquire_singleton_lock()
        self.config             = validate_config(load_config())
        self._config_mtime      = self._read_config_mtime()
        self.store              = open_store(cfg=self.config, log=self.log, auto_migrate=True)
        self.gpus: dict[int, GPU] = {}
        self._running           = True
        self._reload_requested  = False
        self._control_requested = False
        self._lib_dir           = Path(__file__).parent
        self.allocations: dict[str, Allocation] = {}
        self.pending_launches: list[PendingLaunch] = []
        self.pending_kills: list[PendingKill] = []
        # (proc, sigkill_deadline_monotonic)
        self._dying_warmups: list[tuple[subprocess.Popen, float]] = []
        self._was_paused        = is_paused()
        self._next_results_gc   = 0.0
        self._vram_probed_gpus: set[int] = set()
        self._metrics           = MetricsSampler(self.log)
        self._drain             = DrainTracker(self.log)
        self._ipc               = IpcServer(SOCKET_FILE, log=self.log)
        self._wakeup_r: int | None = None
        self._wakeup_w: int | None = None

        self.log.info(
            "State store: %s (journal=%s).",
            self.store.db_path,
            self.store.journal_mode,
        )
        self._probe_worker = ThreadPoolExecutor(max_workers=1)
        self._ordinal_probe = None
        self._gpu_ordinals: dict[int, int] = {}
        self._init_gpus()
        self._recover_running_tasks()

    def _acquire_singleton_lock(self) -> None:
        SCHEDULER_HOME.mkdir(parents=True, exist_ok=True)
        self._lock_fh = open(LOCK_FILE, "a")
        try:
            fcntl.flock(self._lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.log.error("Another dispatcher already holds %s.", LOCK_FILE)
            raise SystemExit(1)
        self._lock_fh.seek(0)
        self._lock_fh.truncate()
        self._lock_fh.write(str(os.getpid()) + "\n")
        self._lock_fh.flush()

    @staticmethod
    def _read_config_mtime() -> int | None:
        try:
            return CONFIG_FILE.stat().st_mtime_ns
        except OSError:
            return None

    # ── Initialisation ────────────────────────────────────────────────────────

    def _vram_headroom_mb(self) -> int:
        return max(0, int(round(float(self.config.get("vram_headroom_gb", 0.0)) * 1024.0)))

    def _configured_vram_mb(self, idx: int) -> int | None:
        raw = self.config.get("gpu_vram_mb") or {}
        val = raw.get(str(idx))
        if val is None:
            val = raw.get(idx)
        return int(val) if val is not None else None

    def _ensure_vram_totals(self) -> None:
        """Lazily discover physical GPU VRAM totals on first VRAM-constrained task."""
        missing = [
            idx for idx, gpu in self.gpus.items()
            if gpu.total_vram_mb is None and idx not in self._vram_probed_gpus
        ]
        if not missing:
            return
        self._vram_probed_gpus.update(missing)
        discovered = query_gpu_vram_totals(missing)
        for idx, total_mib in discovered.items():
            if idx in self.gpus and self.gpus[idx].total_vram_mb is None:
                self.gpus[idx].total_vram_mb = total_mib
                self.log.info("GPU %d: detected total VRAM %s (%d MiB).", idx, format_vram_mb(total_mib), total_mib)

    def _refresh_gpu_ordinals(self) -> None:
        # Keep configured GPUs for recovery and accounting, but don't start
        # work on them until the new mapping has been verified.
        if self._ordinal_probe is not None:
            self._ordinal_probe.cancel()
        for gpu in self.gpus.values():
            if gpu.is_idle:
                gpu.reset_gate()
        self._ordinal_probe = self._probe_worker.submit(resolve_gpu_ordinals, list(self.gpus), self.log)
        for launch in list(self.pending_launches):
            if launch.gpus:
                self._release_allocation(launch.allocation)

    def _poll_gpu_ordinals(self) -> None:
        if self._ordinal_probe is None or not self._ordinal_probe.done():
            return
        probe, self._ordinal_probe = self._ordinal_probe, None
        try:
            mapping = probe.result()
        except Exception:
            self.log.exception("CUDA ordinal discovery failed; GPU dispatch disabled.")
            mapping = {}
        for idx, gpu in self.gpus.items():
            if gpu.warmup_proc is not None and mapping.get(idx) != self._gpu_ordinals.get(idx):
                self._retire_warmup(gpu)
        self._gpu_ordinals = mapping

    def _eligible_gpus(self) -> dict[int, GPU]:
        if self._ordinal_probe is not None:
            return {}
        return {idx: gpu for idx, gpu in self.gpus.items() if idx in self._gpu_ordinals}

    def _init_gpus(self) -> None:
        indices = self.config["gpu_indices"]
        tpg     = self.config.get("tasks_per_gpu", 1)
        headroom_mb = self._vram_headroom_mb()
        _kill_orphaned_warmups(indices)
        for idx in indices:
            self.gpus[idx] = GPU(
                idx,
                tpg,
                total_vram_mb=self._configured_vram_mb(idx),
                vram_headroom_mb=headroom_mb,
            )
        self._refresh_gpu_ordinals()
        self.log.info(
            "Managing GPUs: %s (tasks_per_gpu=%d).", list(self.gpus.keys()), tpg
        )

    def _setup_wakeup_pipe(self) -> None:
        r_fd, w_fd = os.pipe()
        os.set_blocking(r_fd, False)
        os.set_blocking(w_fd, False)
        signal.set_wakeup_fd(w_fd, warn_on_full_buffer=False)
        self._wakeup_r = r_fd
        self._wakeup_w = w_fd

    def _close_wakeup_pipe(self) -> None:
        try:
            signal.set_wakeup_fd(-1)
        except (ValueError, OSError):
            pass
        for fd in (self._wakeup_r, self._wakeup_w):
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
        self._wakeup_r = None
        self._wakeup_w = None

    def _drain_wakeup_pipe(self) -> None:
        if self._wakeup_r is None:
            return
        while True:
            try:
                data = os.read(self._wakeup_r, 1024)
                if not data:
                    break
            except BlockingIOError:
                break
            except OSError:
                break

    # ── Signal handling ───────────────────────────────────────────────────────

    def _handle_shutdown(self, signum, _frame) -> None:
        self.log.info("Signal %s received – initiating graceful shutdown.", signum)
        self._running = False

    def _handle_reload(self, _signum, _frame) -> None:
        self._reload_requested = True
        self._control_requested = True

    def _apply_reload(self) -> None:
        self._reload_requested = False
        mtime = self._read_config_mtime()
        if mtime == self._config_mtime:
            return
        try:
            new_cfg = validate_config(load_config())
        except Exception as e:
            self.log.error("Config reload failed: %s", e)
            return
        self._config_mtime = mtime

        self.config["poll_interval"]       = new_cfg.get("poll_interval", 1.0)
        self.config["warmup_gb"]           = new_cfg.get("warmup_gb", 0.0)
        self.config["warmup_enabled"]      = new_cfg.get("warmup_enabled", True)
        self.config["gpu_ready_free_frac"] = new_cfg.get(
            "gpu_ready_free_frac", DEFAULT_CONFIG["gpu_ready_free_frac"])
        self.config["gpu_ready_timeout"]   = new_cfg.get("gpu_ready_timeout", 30.0)
        self.config["metrics_interval"]    = new_cfg.get(
            "metrics_interval", DEFAULT_CONFIG["metrics_interval"])
        self.config["multi_gpu_drain_sec"] = new_cfg.get(
            "multi_gpu_drain_sec", DEFAULT_CONFIG["multi_gpu_drain_sec"])
        self.config["gpu_vram_mb"]         = new_cfg.get("gpu_vram_mb", {})
        self.config["vram_headroom_gb"]    = new_cfg.get(
            "vram_headroom_gb", DEFAULT_CONFIG["vram_headroom_gb"])
        self.config["vram_placement"]      = new_cfg.get(
            "vram_placement", DEFAULT_CONFIG["vram_placement"])

        headroom_mb = self._vram_headroom_mb()
        for idx, gpu in self.gpus.items():
            gpu.vram_headroom_mb = headroom_mb
            cfg_vram = self._configured_vram_mb(idx)
            if cfg_vram is not None:
                gpu.total_vram_mb = cfg_vram

        new_tpg = new_cfg.get("tasks_per_gpu", 1)
        old_tpg = self.config.get("tasks_per_gpu", 1)
        if new_tpg != old_tpg:
            self.config["tasks_per_gpu"] = new_tpg
            for gpu in self.gpus.values():
                draining = gpu.resize_slots(new_tpg)
                if draining:
                    self.log.warning(
                        "GPU %d: running_count=%d exceeds new tasks_per_gpu=%d; "
                        "will drain before accepting new tasks.",
                        gpu.index, gpu.running_count, new_tpg,
                    )
            self.log.info("tasks_per_gpu updated: %d → %d.", old_tpg, new_tpg)

        if not self.config["warmup_enabled"]:
            for gpu in self.gpus.values():
                if gpu.warmup_proc is not None:
                    self._retire_warmup(gpu)

        new_indices = set(new_cfg.get("gpu_indices", []))
        old_indices = set(self.gpus.keys())

        for idx in sorted(old_indices - new_indices):
            gpu = self.gpus[idx]
            self.log.info("GPU %d: removing from managed list.", idx)
            gpu.reset_gate()
            if gpu.warmup_proc is not None:
                self._retire_warmup(gpu)
            if gpu.running_count > 0:
                self._kill_and_requeue_gpu(gpu)
            del self.gpus[idx]
            self._vram_probed_gpus.discard(idx)

        for idx in sorted(new_indices - old_indices):
            self.log.info("GPU %d: adding to managed list.", idx)
            self.gpus[idx] = GPU(
                idx,
                self.config.get("tasks_per_gpu", 1),
                total_vram_mb=self._configured_vram_mb(idx),
                vram_headroom_mb=headroom_mb,
            )
            self._vram_probed_gpus.discard(idx)

        self._refresh_gpu_ordinals()
        self.log.info(
            "Config reloaded – GPUs: %s, poll=%.1fs, warmup=%s, tasks_per_gpu=%d.",
            sorted(self.gpus.keys()),
            self.config["poll_interval"],
            ("off" if not self.config["warmup_enabled"]
             else (f"{self.config['warmup_gb']:.0f} GB" if self.config["warmup_gb"] else "auto")),
            self.config.get("tasks_per_gpu", 1),
        )

    # ── Durable process state ─────────────────────────────────────────────────

    def _exit_code_file(self, task_id: str) -> Path:
        return EXIT_CODES_DIR / f"{task_id}.rc"

    def _read_exit_code(self, task_id: str) -> int | None:
        try:
            return int(self._exit_code_file(task_id).read_text().strip())
        except Exception:
            return None

    def _cleanup_exit_code(self, task_id: str) -> None:
        cleanup_exit_code(task_id)

    def _finalize_task(
        self,
        task_id: str,
        *,
        returncode: int | None,
        note: str = "",
        gpu_metrics: dict | None = None,
        event: str | None = None,
    ) -> None:
        self.store.finalize_task(
            task_id,
            returncode=returncode,
            note=note,
            gpu_metrics=gpu_metrics,
            event=event,
        )
        self._cleanup_exit_code(task_id)

    # ── Retries ───────────────────────────────────────────────────────────────

    def _maybe_retry(
        self,
        task: dict,
        note: str,
        *,
        attempt_rc: int | None = None,
        gpu_metrics: dict | None = None,
    ) -> bool:
        """Requeue a failed task if it has retries left. Returns True if requeued."""
        try:
            max_retries = int(task.get("max_retries", 0) or 0)
            attempt = int(task.get("attempt", 0) or 0)
        except (TypeError, ValueError):
            return False
        if max_retries <= 0 or attempt >= max_retries:
            return False
        task_id = task["id"]
        self.store.requeue_task(
            task_id,
            fresh_enqueue_time=True,
            attempt=attempt + 1,
            last_failure=note,
            event="auto_retried",
            detail={"attempt": attempt + 1, "max_retries": max_retries, "reason": note},
            close_open_attempt=True,
            attempt_rc=attempt_rc,
            attempt_note=note,
            gpu_metrics=gpu_metrics,
        )
        self._cleanup_exit_code(task_id)
        self.log.warning(
            "Task %s failed (%s); auto-retry %d/%d queued.",
            task_id, note, attempt + 1, max_retries,
        )
        return True

    def _conclude_failure(
        self,
        task: dict,
        *,
        returncode: int | None,
        note: str,
        retry_eligible: bool,
        gpu_metrics: dict | None = None,
        event: str | None = None,
    ) -> None:
        """Fail a finished/killed task, or requeue it when retries remain."""
        retry_note = note or (f"rc={returncode}" if returncode is not None else "killed")
        if retry_eligible and self._maybe_retry(
            task, retry_note, attempt_rc=returncode, gpu_metrics=gpu_metrics
        ):
            return
        self._finalize_task(
            task["id"],
            returncode=returncode,
            note=note,
            gpu_metrics=gpu_metrics,
            event=event,
        )

    # ── Task bookkeeping helpers ──────────────────────────────────────────────

    def _task_gpu_count(self, task: dict) -> int:
        if is_cpu_task(task):
            return 0
        raw_count = task.get("gpu_count")
        if raw_count is None:
            recorded = task_gpu_indices(task)
            return max(1, len(recorded))
        return int(raw_count)

    def _task_timeout(self, task: dict) -> float | None:
        raw = task.get("timeout")
        if raw is None:
            return None
        try:
            timeout = float(raw)
        except (TypeError, ValueError):
            return None
        return timeout if timeout > 0 else None

    def _set_timeout_deadline(self, allocation: Allocation, *, elapsed: float = 0.0) -> None:
        timeout = self._task_timeout(allocation.task)
        if timeout is not None:
            allocation.timeout_deadline = time.monotonic() + max(0.0, timeout - elapsed)

    def _blocked_gpus_from_kills(self) -> set[int]:
        """Physical GPU indices whose removed/killed task tree is still terminating."""
        blocked: set[int] = set()
        for kill in self.pending_kills:
            blocked.update(kill.allocation.gpu_indices)
        return blocked

    def _reserve_recovered_allocation(self, allocation: Allocation) -> None:
        exclusive = task_requires_exclusive_gpus(
            allocation.task, len(allocation.gpu_indices)
        )
        for idx in allocation.gpu_indices:
            gpu = self.gpus[idx]
            if exclusive:
                if not gpu.is_idle:
                    self.log.warning(
                        "GPU %d: recovered overlapping multi-GPU task %s; "
                        "using overflow slots until it drains.",
                        idx, allocation.task.get("id", "?"),
                    )
                while len(gpu.free_slots()) < gpu.tasks_per_gpu:
                    gpu.slots.append(Slot())
                slots = gpu.free_slots()[:gpu.tasks_per_gpu]
            else:
                while gpu.free_slot() is None:
                    gpu.slots.append(Slot())
                slots = [gpu.free_slot()]
            for slot in slots:
                slot.allocation = allocation

    def _release_allocation(self, allocation: Allocation) -> None:
        affected: list[GPU] = []
        for gpu in self.gpus.values():
            for slot in gpu.slots:
                if slot.allocation is allocation:
                    slot.allocation = None
                    affected.append(gpu)
        self.allocations.pop(allocation.task.get("id", ""), None)
        self._drop_pending_launch(allocation)
        for gpu in set(affected):
            gpu.trim_excess_free_slots()
            if gpu.started_count == 0:
                gpu.reset_gate()

    def _drop_pending_launch(self, allocation: Allocation) -> None:
        self.pending_launches = [
            launch for launch in self.pending_launches
            if launch.allocation is not allocation
        ]

    def _attach_recovered_task(self, task: dict) -> bool:
        gpu_indices = task_gpu_indices(task)
        pid = task.get("pid")
        pid_starttime = task.get("pid_starttime")
        if is_cpu_task(task):
            task["gpu_count"] = 0
            task["gpu_indices"] = []
            task.pop("gpu_index", None)
            allocation = Allocation(
                task, [], proc=None, pid=pid, log_fh=None, pid_starttime=pid_starttime
            )
            self.allocations[task["id"]] = allocation
            self._recover_timeout_deadline(allocation)
            return True

        missing = [idx for idx in gpu_indices if idx not in self.gpus]
        if not gpu_indices or missing:
            self.log.warning(
                "Recovered live task %s on unmanaged GPU(s) %s; killing and requeueing.",
                task.get("id", "?"), missing or gpu_indices,
            )
            if pid:
                kill_process_tree(int(pid), expected_starttime=pid_starttime)
            self.store.requeue_task(
                task["id"],
                fresh_enqueue_time=False,
                event="gpu_removed",
                detail={"unmanaged_gpus": missing or gpu_indices},
                close_open_attempt=True,
                attempt_note="assigned GPU is no longer managed",
            )
            self._cleanup_exit_code(task["id"])
            return False

        task["gpu_indices"] = gpu_indices
        task["gpu_index"] = gpu_indices[0]
        try:
            task["gpu_count"] = self._task_gpu_count(task)
        except (TypeError, ValueError):
            task["gpu_count"] = max(1, len(gpu_indices))
        allocation = Allocation(
            task, gpu_indices, proc=None, pid=pid, log_fh=None, pid_starttime=pid_starttime
        )
        self.allocations[task["id"]] = allocation
        self._recover_timeout_deadline(allocation)
        self._reserve_recovered_allocation(allocation)
        for idx in gpu_indices:
            gpu = self.gpus[idx]
            if len(gpu.slots) > gpu.tasks_per_gpu:
                self.log.warning(
                    "GPU %d: recovered %d occupied slots with tasks_per_gpu=%d; draining overflow.",
                    gpu.index, gpu.running_count, gpu.tasks_per_gpu,
                )
        return True

    def _recover_timeout_deadline(self, allocation: Allocation) -> None:
        timeout = self._task_timeout(allocation.task)
        if timeout is None:
            return
        elapsed = 0.0
        start = parse_iso(allocation.task.get("start_time"))
        if start is not None:
            elapsed = max(0.0, (datetime.now(tz=timezone.utc) - start).total_seconds())
        self._set_timeout_deadline(allocation, elapsed=elapsed)

    def _recover_running_tasks(self) -> None:
        """Reattach live running tasks from SQLite or finalize/requeue stale entries."""
        for task in self.store.list_tasks("running"):
            task_id = task["id"]
            pid = task.get("pid")
            expected_starttime = task.get("pid_starttime")

            if not pid:
                self.store.requeue_task(
                    task_id,
                    fresh_enqueue_time=False,
                    event="recovered",
                    detail={"reason": "running record had no pid"},
                    close_open_attempt=True,
                    attempt_note="running record had no pid",
                )
                self.log.warning("Task %s requeued: running record had no pid.", task_id)
                continue

            if process_alive(pid, expected_starttime=expected_starttime):
                if self._attach_recovered_task(task):
                    location = self._allocation_location(self.allocations[task_id])
                    self.log.info(
                        "Recovered running task %s (PID %s) on %s.",
                        task_id, pid, location,
                    )
                continue

            rc = self._read_exit_code(task_id)
            if rc is None:
                self._finalize_task(
                    task_id,
                    returncode=-3,
                    note="process was gone during dispatcher recovery and no exit code was recorded",
                    event="recovered_stale",
                )
                self.log.warning("Recovered stale task %s as failed (exit code unavailable).", task_id)
            else:
                if rc == 0:
                    self._finalize_task(task_id, returncode=0, event="done")
                else:
                    self._conclude_failure(
                        task,
                        returncode=rc,
                        note=task.get("failure_note", ""),
                        retry_eligible=True,
                        event="failed",
                    )
                status = "done" if rc == 0 else f"FAILED (rc={rc})"
                self.log.info("Recovered completed task %s as %s.", task_id, status)

    # ── Task kill / requeue (async) ───────────────────────────────────────────

    def _kill_and_requeue_gpu(self, gpu: GPU) -> None:
        """Kill all running tasks on a GPU and re-enqueue them."""
        allocations: list[Allocation] = []
        for slot in gpu.slots:
            if slot.allocation is not None and slot.allocation not in allocations:
                allocations.append(slot.allocation)
        for allocation in allocations:
            self._kill_allocation(allocation, requeue=True, note="GPU removed from pool")

    def _kill_allocation(
        self,
        allocation: Allocation,
        requeue: bool = True,
        *,
        fresh_enqueue_time: bool = False,
        fail_without_returncode: bool = False,
        note: str = "",
        request_id: str | None = None,
        request_action: str | None = None,
        retry_eligible: bool = False,
        client_conn: socket.socket | None = None,
        bulk_group: BulkKillGroup | None = None,
    ) -> None:
        task = allocation.task
        if task is None or allocation.killing:
            if client_conn is not None and bulk_group is None:
                send_response(client_conn, {"ok": False, "message": "task is already being killed"})
            return

        if allocation.pending:
            self._resolve_pending_kill_now(
                allocation,
                requeue=requeue,
                fresh_enqueue_time=fresh_enqueue_time,
                fail_without_returncode=fail_without_returncode,
                note=note,
                request_id=request_id,
                request_action=request_action,
                client_conn=client_conn,
                bulk_group=bulk_group,
            )
            return

        allocation.killing = True
        kill = PendingKill(
            allocation,
            requeue=requeue,
            fresh_enqueue_time=fresh_enqueue_time,
            note=note,
            request_id=request_id,
            request_action=request_action,
            retry_eligible=retry_eligible,
            client_conn=client_conn,
            bulk_group=bulk_group,
        )
        self.pending_kills.append(kill)
        self._signal_kill(kill, signal.SIGTERM)

    def _complete_bulk_kill_member(self, bulk: BulkKillGroup, task_id: str) -> None:
        bulk.completed_running.append(task_id)
        bulk.remaining = max(0, bulk.remaining - 1)
        if bulk.remaining > 0:
            return
        if bulk.action == "preempt_bulk":
            n = len(bulk.completed_running)
            self._respond_action(
                bulk.request_id,
                bulk.client_conn,
                ok=True,
                message=f"deferred {n} running task{'s' if n != 1 else ''}",
                deferred=bulk.completed_running,
                count=n,
            )
        else:
            nq = len(bulk.queued_ids)
            nr = len(bulk.completed_running)
            self._respond_action(
                bulk.request_id,
                bulk.client_conn,
                ok=True,
                message=f"killed {nq + nr} task{'s' if (nq + nr) != 1 else ''} ({nr} running, {nq} queued)",
                killed_queued=bulk.queued_ids,
                killed_running=bulk.completed_running,
                count=nq + nr,
            )

    def _resolve_pending_kill_now(
        self,
        allocation: Allocation,
        *,
        requeue: bool,
        fresh_enqueue_time: bool,
        fail_without_returncode: bool,
        note: str,
        request_id: str | None,
        request_action: str | None,
        client_conn: socket.socket | None = None,
        bulk_group: BulkKillGroup | None = None,
    ) -> None:
        """A reserved-but-not-launched task: no process to kill, update DB immediately."""
        task = allocation.task
        task_id = task["id"]
        location = self._allocation_location(allocation)
        if requeue:
            self.store.requeue_task(
                task_id,
                fresh_enqueue_time=fresh_enqueue_time,
                event="deferred" if request_action in ("preempt", "preempt_bulk") else "requeued",
            )
            self.log.info("%s: pending task %s returned to queue.", location, task_id)
        elif fail_without_returncode:
            self._finalize_task(task_id, returncode=None, note=note, event="killed")
            self.log.info("%s: pending task %s killed and moved to failed.", location, task_id)
        self._release_allocation(allocation)
        if bulk_group is not None:
            self._complete_bulk_kill_member(bulk_group, task_id)
        else:
            self._respond_kill_action(
                request_id, client_conn, request_action, task_id, location, allocation,
            )

    def _signal_kill(
        self,
        kill: PendingKill,
        sig: int,
        *,
        ppid_map: dict[int, int] | None = None,
    ) -> None:
        if kill.root_pid is None:
            return
        candidates = process_tree_pids(kill.root_pid, kill.known_pids, ppid_map=ppid_map)
        kill.known_pids = record_pid_starttimes(candidates, kill.pid_starttimes)
        if kill.known_pids:
            signal_process_tree(kill.root_pid, kill.known_pids, sig)

    def _advance_pending_kills(self) -> None:
        if not self.pending_kills:
            return
        ppid_map = proc_ppid_map()
        now = time.monotonic()

        for kill in list(self.pending_kills):
            allocation = kill.allocation
            alive: set[int] = set()
            if kill.root_pid is not None:
                candidates = process_tree_pids(
                    kill.root_pid, kill.known_pids, ppid_map=ppid_map
                )
                alive = record_pid_starttimes(candidates, kill.pid_starttimes)
                kill.known_pids = alive

            if alive:
                if now >= kill.hard_deadline:
                    self.log.warning(
                        "Task %s: process tree still alive after SIGKILL; finalizing anyway.",
                        allocation.task.get("id", "?"),
                    )
                elif now >= kill.term_deadline:
                    if not kill.killed:
                        kill.killed = True
                        self.log.warning(
                            "Task %s: SIGTERM timed out; escalating to SIGKILL.",
                            allocation.task.get("id", "?"),
                        )
                    signal_process_tree(kill.root_pid, alive, signal.SIGKILL)
                    continue
                else:
                    signal_process_tree(kill.root_pid, alive, signal.SIGTERM)
                    continue

            self.pending_kills.remove(kill)
            self._finalize_killed_allocation(kill)

    def _finalize_killed_allocation(self, kill: PendingKill) -> None:
        allocation = kill.allocation
        task = allocation.task
        task_id = task["id"]

        if allocation.proc is not None:
            try:
                allocation.proc.poll()
            except Exception:
                pass
        if allocation.log_fh:
            try:
                allocation.log_fh.close()
            except Exception:
                pass

        location = self._allocation_location(allocation)
        metrics = self._build_gpu_metrics(allocation)
        if kill.requeue:
            event_name = "deferred" if kill.request_action in ("preempt", "preempt_bulk") else "gpu_removed"
            self.store.requeue_task(
                task_id,
                fresh_enqueue_time=kill.fresh_enqueue_time,
                event=event_name,
                detail={"location": location, **({"note": kill.note} if kill.note else {})},
                close_open_attempt=True,
                attempt_note=kill.note or event_name,
                gpu_metrics=metrics,
            )
            self.log.info("%s: task %s killed and re-enqueued.", location, task_id)
        else:
            event_name = "timed_out" if kill.retry_eligible else "killed"
            self._conclude_failure(
                task,
                returncode=None,
                note=kill.note,
                retry_eligible=kill.retry_eligible,
                gpu_metrics=metrics,
                event=event_name,
            )
            self.log.info("%s: task %s killed (%s).", location, task_id,
                          kill.note or "moved to failed")
        self._cleanup_exit_code(task_id)
        allocation.killing = False
        self._release_allocation(allocation)

        if kill.bulk_group is not None:
            self._complete_bulk_kill_member(kill.bulk_group, task_id)
        else:
            self._respond_kill_action(
                kill.request_id,
                kill.client_conn,
                kill.request_action,
                task_id,
                location,
                allocation,
            )

    def _respond_action(
        self,
        request_id: str | None,
        client_conn: socket.socket | None,
        *,
        ok: bool,
        message: str,
        **payload,
    ) -> None:
        if client_conn is not None:
            send_response(client_conn, {"ok": bool(ok), "message": message, **payload})
        if request_id is not None:
            write_dispatcher_request_result(request_id, ok=ok, message=message, **payload)

    def _respond_kill_action(
        self,
        request_id: str | None,
        client_conn: socket.socket | None,
        request_action: str | None,
        task_id: str,
        location: str,
        allocation: Allocation,
    ) -> None:
        if request_id is None and client_conn is None:
            return
        if request_action == "preempt":
            payload = {"task_id": task_id, "location": location}
            if allocation.gpu_indices:
                payload["gpu_index"] = allocation.gpu_indices[0]
            self._respond_action(
                request_id,
                client_conn,
                ok=True,
                message=f"deferred {task_id} from {location}",
                **payload,
            )
        else:
            self._respond_action(
                request_id,
                client_conn,
                ok=True,
                message=f"killed running task {task_id}; moved to failed",
                task_id=task_id,
                state="running",
            )

    def _allocation_location(self, allocation: Allocation) -> str:
        if is_cpu_task(allocation.task):
            return "CPU"
        return f"GPU(s) {allocation.gpu_indices}"

    @staticmethod
    def _build_gpu_metrics(allocation: Allocation) -> dict | None:
        if allocation.metric_samples <= 0 and allocation.metric_proc_samples <= 0:
            return None
        metrics: dict = {
            "samples": max(allocation.metric_samples, allocation.metric_proc_samples),
        }
        if allocation.metric_proc_samples > 0 and allocation.metric_peak_proc_mem > 0:
            metrics["peak_mem_mib"] = int(allocation.metric_peak_proc_mem)
            metrics["mem_source"] = "process"
            if allocation.metric_peak_mem > 0:
                metrics["gpu_peak_mem_mib"] = int(allocation.metric_peak_mem)
        else:
            metrics["peak_mem_mib"] = int(allocation.metric_peak_mem)
            metrics["mem_source"] = "gpu"
        if allocation.metric_util_samples:
            metrics["avg_util"] = round(
                allocation.metric_util_sum / allocation.metric_util_samples, 1
            )
        return metrics

    # ── Timeouts ──────────────────────────────────────────────────────────────

    def _check_timeouts(self) -> None:
        now = time.monotonic()
        for allocation in list(self.allocations.values()):
            if allocation.pending or allocation.killing:
                continue
            deadline = allocation.timeout_deadline
            if deadline is None or now < deadline:
                continue
            timeout = self._task_timeout(allocation.task) or 0.0
            note = f"timed out after {format_duration(timeout)}"
            self.log.warning(
                "Task %s exceeded its %s timeout; killing.",
                allocation.task.get("id", "?"), format_duration(timeout),
            )
            self._kill_allocation(
                allocation,
                requeue=False,
                fail_without_returncode=True,
                note=note,
                retry_eligible=True,
            )

    # ── Dispatcher control requests (IPC socket + legacy requests/) ───────────

    def _resolve_running_allocation(self, task_ref: str) -> Allocation:
        task_ref = str(task_ref).strip()
        if not task_ref:
            raise ValueError("empty task ID")

        matches: list[tuple[str, Allocation]] = []
        for allocation in self.allocations.values():
            task_id = allocation.task.get("id", "")
            if task_id.startswith(task_ref):
                matches.append((task_id, allocation))

        if not matches:
            raise LookupError(f"task not found in running: {task_ref}")

        unique_ids = sorted({task_id for task_id, _ in matches})
        if len(unique_ids) > 1:
            if task_ref in unique_ids:
                return self.allocations[task_ref]
            raise ValueError(f"ambiguous task prefix {task_ref!r}: {', '.join(unique_ids)}")

        return matches[0][1]

    def _request_preempt(
        self,
        request_id: str | None,
        task_ref: str,
        *,
        client_conn: socket.socket | None = None,
    ) -> None:
        allocation = self._resolve_running_allocation(task_ref)
        if allocation.killing:
            raise ValueError(f"task {allocation.task.get('id', '?')} is already being killed")
        self._kill_allocation(
            allocation,
            requeue=True,
            fresh_enqueue_time=True,
            request_id=request_id,
            request_action="preempt",
            client_conn=client_conn,
        )

    def _request_preempt_bulk(
        self,
        request_id: str | None,
        *,
        group: str | None = None,
        tag: str | None = None,
        client_conn: socket.socket | None = None,
    ) -> None:
        matching_ids = self.store.resolve_task_ids_by_filter(
            group=group, tag=tag, states=("running",)
        )
        targets = [
            self.allocations[tid]
            for tid in matching_ids
            if tid in self.allocations and not self.allocations[tid].killing
        ]
        if not targets:
            self._respond_action(
                request_id,
                client_conn,
                ok=True,
                message="no matching running tasks to defer",
                deferred=[],
                count=0,
            )
            return
        bulk = BulkKillGroup(
            action="preempt_bulk",
            request_id=request_id,
            client_conn=client_conn,
            running_ids=[a.task["id"] for a in targets],
        )
        for alloc in targets:
            self._kill_allocation(
                alloc,
                requeue=True,
                fresh_enqueue_time=True,
                request_action="preempt_bulk",
                bulk_group=bulk,
            )

    def _request_kill_task(
        self,
        request_id: str | None,
        task_ref: str,
        *,
        client_conn: socket.socket | None = None,
    ) -> None:
        task_ref = str(task_ref).strip()
        if not task_ref:
            raise ValueError("empty task ID")

        task_id = self.store.resolve_task_id_prefix(task_ref, states=("running", "queue"))
        allocation = self.allocations.get(task_id)
        if allocation is not None:
            if allocation.killing:
                raise ValueError(f"task {task_id} is already being killed")
            self._kill_allocation(
                allocation,
                requeue=False,
                fail_without_returncode=True,
                note="killed via gpu-scheduler kill",
                request_id=request_id,
                request_action="kill_task",
                client_conn=client_conn,
            )
            return

        self._finalize_task(
            task_id,
            returncode=None,
            note="killed before start via gpu-scheduler kill",
            event="killed",
        )
        self.log.info("Queued task %s killed and moved to failed.", task_id)
        self._respond_action(
            request_id,
            client_conn,
            ok=True,
            message=f"killed queue task {task_id}; moved to failed",
            task_id=task_id,
            state="queue",
        )

    def _request_kill_bulk(
        self,
        request_id: str | None,
        *,
        group: str | None = None,
        tag: str | None = None,
        client_conn: socket.socket | None = None,
    ) -> None:
        # 1. Fail all queued tasks first so none can slip onto GPUs freed by dying siblings.
        queued_killed = self.store.kill_queued_by_filter(
            group=group,
            tag=tag,
            note="killed before start via gpu-scheduler kill",
        )
        for tid in queued_killed:
            alloc = self.allocations.get(tid)
            if alloc is not None and alloc.pending:
                self._release_allocation(alloc)
            self._drain.clear_task(tid)
            self._cleanup_exit_code(tid)

        # 2. Terminate all matching running tasks in parallel.
        running_ids = self.store.resolve_task_ids_by_filter(
            group=group, tag=tag, states=("running",)
        )
        targets = [
            self.allocations[tid]
            for tid in running_ids
            if tid in self.allocations and not self.allocations[tid].killing
        ]
        if not targets:
            nq = len(queued_killed)
            self._respond_action(
                request_id,
                client_conn,
                ok=True,
                message=(
                    f"killed {nq} queued task{'s' if nq != 1 else ''}"
                    if nq
                    else "no matching queued/running tasks to kill"
                ),
                killed_queued=queued_killed,
                killed_running=[],
                count=nq,
            )
            return

        bulk = BulkKillGroup(
            action="kill_bulk",
            request_id=request_id,
            client_conn=client_conn,
            queued_ids=queued_killed,
            running_ids=[a.task["id"] for a in targets],
        )
        for alloc in targets:
            self._kill_allocation(
                alloc,
                requeue=False,
                fail_without_returncode=True,
                note="killed via gpu-scheduler kill",
                request_action="kill_bulk",
                bulk_group=bulk,
            )

    def _request_delete_task(
        self,
        request_id: str | None,
        task_ref: str,
        *,
        client_conn: socket.socket | None = None,
    ) -> None:
        task_id, cascaded = self.store.delete_queued_task(task_ref)
        # Release any PendingLaunch reservation for the deleted task or its dependents.
        for tid in [task_id, *(dep_id for dep_id, _ in cascaded)]:
            alloc = self.allocations.get(tid)
            if alloc is not None and alloc.pending:
                self._release_allocation(alloc)
            self._drain.clear_task(tid)
        self.log.info("Deleted queued task %s (%d cascaded).", task_id, len(cascaded))
        self._respond_action(
            request_id,
            client_conn,
            ok=True,
            message=f"deleted {task_id}",
            task_id=task_id,
            cascaded=[tid for tid, _ in cascaded],
        )

    def _request_delete_bulk(
        self,
        request_id: str | None,
        *,
        group: str | None = None,
        tag: str | None = None,
        client_conn: socket.socket | None = None,
    ) -> None:
        deleted_ids, cascaded = self.store.delete_queued_by_filter(group=group, tag=tag)
        for tid in [*deleted_ids, *(dep_id for dep_id, _ in cascaded)]:
            alloc = self.allocations.get(tid)
            if alloc is not None and alloc.pending:
                self._release_allocation(alloc)
            self._drain.clear_task(tid)
        self.log.info(
            "Bulk deleted %d queued task(s) (%d cascaded).", len(deleted_ids), len(cascaded)
        )
        self._respond_action(
            request_id,
            client_conn,
            ok=True,
            message=f"deleted {len(deleted_ids)} queued task{'s' if len(deleted_ids) != 1 else ''}",
            deleted=deleted_ids,
            cascaded=[tid for tid, _ in cascaded],
            count=len(deleted_ids),
        )

    def _request_clear_queue(
        self,
        request_id: str | None,
        *,
        client_conn: socket.socket | None = None,
    ) -> None:
        for launch in list(self.pending_launches):
            self._release_allocation(launch.allocation)
        n = self.store.clear_queue()
        self._drain.prune(set(), set(self.gpus.keys()))
        self.log.info("Cleared %d queued task(s).", n)
        self._respond_action(
            request_id,
            client_conn,
            ok=True,
            message=f"Cleared {n} queued task{'s' if n != 1 else ''}.",
            count=n,
        )

    def _request_retry_task(
        self,
        request_id: str | None,
        task_ref: str,
        *,
        client_conn: socket.socket | None = None,
    ) -> None:
        task_id, queued = self.store.retry_failed_task(task_ref)
        self._cleanup_exit_code(task_id)
        self.log.info("Retried failed task %s at priority %s.", task_id, queued.get("priority", 0))
        self._respond_action(
            request_id,
            client_conn,
            ok=True,
            message=f"Retried task {task_id} at priority {queued.get('priority', 0)}.",
            task_id=task_id,
            priority=queued.get("priority", 0),
        )

    def _request_retry_bulk(
        self,
        request_id: str | None,
        *,
        group: str | None = None,
        tag: str | None = None,
        client_conn: socket.socket | None = None,
    ) -> None:
        retried = self.store.retry_failed_by_filter(group=group, tag=tag)
        for tid in retried:
            self._cleanup_exit_code(tid)
        self.log.info("Bulk retried %d failed task(s).", len(retried))
        self._respond_action(
            request_id,
            client_conn,
            ok=True,
            message=f"Retried {len(retried)} failed task{'s' if len(retried) != 1 else ''}.",
            retried=retried,
            count=len(retried),
        )

    def _request_set_priority(
        self,
        request_id: str | None,
        task_ref: str,
        priority: int,
        *,
        client_conn: socket.socket | None = None,
    ) -> None:
        task_id, old_priority, new_priority = self.store.set_priority(task_ref, priority)
        alloc = self.allocations.get(task_id)
        if alloc is not None and alloc.pending:
            self._release_allocation(alloc)
        self._respond_action(
            request_id,
            client_conn,
            ok=True,
            message=f"priority changed for {task_id}: {old_priority} -> {new_priority}",
            task_id=task_id,
            old_priority=old_priority,
            new_priority=new_priority,
        )

    def _request_set_priority_bulk(
        self,
        request_id: str | None,
        priority: int,
        *,
        group: str | None = None,
        tag: str | None = None,
        client_conn: socket.socket | None = None,
    ) -> None:
        updated = self.store.set_priority_by_filter(priority, group=group, tag=tag)
        for tid, _old, _new in updated:
            alloc = self.allocations.get(tid)
            if alloc is not None and alloc.pending:
                self._release_allocation(alloc)
        self._respond_action(
            request_id,
            client_conn,
            ok=True,
            message=f"updated priority to {priority} for {len(updated)} queued task{'s' if len(updated) != 1 else ''}",
            updated=[tid for tid, _o, _n in updated],
            priority=priority,
            count=len(updated),
        )

    def _request_expired(self, request: dict) -> bool:
        created = parse_iso(request.get("created_at"))
        if created is None:
            return False
        age = (datetime.now(tz=timezone.utc) - created).total_seconds()
        return age > REQUEST_TTL

    def _execute_request(
        self,
        request: dict,
        *,
        request_id: str | None = None,
        client_conn: socket.socket | None = None,
    ) -> None:
        action = request.get("action")
        try:
            if self._request_expired(request):
                raise ValueError(
                    f"request expired (older than {REQUEST_TTL:.0f}s); not executing "
                    f"{action} — re-run the command if still wanted"
                )
            if action == "ping":
                self._respond_action(request_id, client_conn, ok=True, message="pong", pid=os.getpid())
            elif action == "preempt":
                self._request_preempt(request_id, request.get("task_ref", ""), client_conn=client_conn)
            elif action == "preempt_bulk":
                self._request_preempt_bulk(
                    request_id,
                    group=request.get("group"),
                    tag=request.get("tag"),
                    client_conn=client_conn,
                )
            elif action == "kill_task":
                self._request_kill_task(request_id, request.get("task_ref", ""), client_conn=client_conn)
            elif action == "kill_bulk":
                self._request_kill_bulk(
                    request_id,
                    group=request.get("group"),
                    tag=request.get("tag"),
                    client_conn=client_conn,
                )
            elif action == "set_priority":
                self._request_set_priority(
                    request_id,
                    request.get("task_ref", ""),
                    int(request.get("priority")),
                    client_conn=client_conn,
                )
            elif action == "set_priority_bulk":
                self._request_set_priority_bulk(
                    request_id,
                    int(request.get("priority")),
                    group=request.get("group"),
                    tag=request.get("tag"),
                    client_conn=client_conn,
                )
            elif action == "delete_task":
                self._request_delete_task(request_id, request.get("task_ref", ""), client_conn=client_conn)
            elif action == "delete_bulk":
                self._request_delete_bulk(
                    request_id,
                    group=request.get("group"),
                    tag=request.get("tag"),
                    client_conn=client_conn,
                )
            elif action == "clear_queue":
                self._request_clear_queue(request_id, client_conn=client_conn)
            elif action == "retry_task":
                self._request_retry_task(request_id, request.get("task_ref", ""), client_conn=client_conn)
            elif action == "retry_bulk":
                self._request_retry_bulk(
                    request_id,
                    group=request.get("group"),
                    tag=request.get("tag"),
                    client_conn=client_conn,
                )
            else:
                raise ValueError(f"unknown dispatcher request action: {action}")
        except Exception as exc:
            self._respond_action(
                request_id,
                client_conn,
                ok=False,
                message=str(exc),
                error_kind=type(exc).__name__,
            )
            self.log.warning("Dispatcher request %s (%s) failed: %s", request_id or "ipc", action, exc)

    def _process_dispatcher_requests(self) -> None:
        self._control_requested = False

        # 1. Process Unix domain socket requests (instant IPC).
        for conn, req in self._ipc.poll_requests():
            self._execute_request(req, request_id=None, client_conn=conn)

        # 2. Process legacy file-based requests/.
        requests = sorted(
            list_tasks(REQUESTS_DIR),
            key=lambda request: (request.get("created_at", ""), request.get("id", "")),
        )
        for request in requests:
            request_id = request.get("id")
            request_path = request.get("_path")
            try:
                if not request_id:
                    self.log.warning("Ignoring malformed request file without id: %s", request_path)
                else:
                    self._execute_request(request, request_id=request_id, client_conn=None)
            finally:
                if request_path:
                    request_path.unlink(missing_ok=True)

    def _gc_request_results(self) -> None:
        now = time.monotonic()
        if now < self._next_results_gc:
            return
        self._next_results_gc = now + 60.0
        cutoff = time.time() - RESULTS_TTL
        try:
            for p in REQUEST_RESULTS_DIR.glob("*.json"):
                try:
                    if p.stat().st_mtime < cutoff:
                        p.unlink()
                except OSError:
                    pass
        except OSError:
            pass

    # ── Warmup management ─────────────────────────────────────────────────────

    def _start_warmup(self, gpu: GPU) -> None:
        warmup_script = self._lib_dir / "warmup.py"
        warmup_gb     = self.config.get("warmup_gb", 0.0)
        env = os.environ.copy()
        env["CUDA_DEVICE_ORDER"] = CUDA_DEVICE_ORDER
        env["CUDA_VISIBLE_DEVICES"] = str(self._gpu_ordinals[gpu.index])

        cmd = [sys.executable, str(warmup_script)]
        if warmup_gb > 0:
            cmd.append(str(warmup_gb))

        warmup_log = LOGS_DIR / f"warmup_gpu{gpu.index}.log"
        mode = "a"
        try:
            if warmup_log.exists() and warmup_log.stat().st_size > WARMUP_LOG_MAX_BYTES:
                mode = "w"
        except OSError:
            pass

        log_fh = None
        try:
            LOGS_DIR.mkdir(parents=True, exist_ok=True)
            log_fh = open(warmup_log, mode)
            proc = subprocess.Popen(
                cmd,
                env=env,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            log_fh.close()
            gpu.warmup_proc = proc
            gpu.warmup_stop_deadline = None
            gpu.reset_gate()
            write_file_atomic(_warmup_pid_file(gpu.index), str(proc.pid) + "\n")
            label = f"{warmup_gb:.0f} GB" if warmup_gb > 0 else "auto (80% free VRAM)"
            self.log.info("GPU %d: warmup started (PID %d, target=%s).",
                          gpu.index, proc.pid, label)
        except Exception as exc:
            if log_fh is not None:
                try:
                    log_fh.close()
                except Exception:
                    pass
            self.log.error("GPU %d: failed to start warmup: %s", gpu.index, exc)

    def _request_warmup_stop(self, gpu: GPU) -> None:
        proc = gpu.warmup_proc
        if proc is None or gpu.warmup_stop_deadline is not None:
            return
        gpu.warmup_stop_deadline = time.monotonic() + WARMUP_STOP_TIMEOUT
        terminate_process_group(proc, signal.SIGTERM)

    def _retire_warmup(self, gpu: GPU) -> None:
        proc = gpu.warmup_proc
        gpu.warmup_proc = None
        gpu.warmup_stop_deadline = None
        _warmup_pid_file(gpu.index).unlink(missing_ok=True)
        if proc is None or proc.poll() is not None:
            return
        terminate_process_group(proc, signal.SIGTERM)
        self._dying_warmups.append((proc, time.monotonic() + WARMUP_STOP_TIMEOUT))

    def _reap_dying_warmups(self) -> None:
        if not self._dying_warmups:
            return
        now = time.monotonic()
        still_dying: list[tuple[subprocess.Popen, float]] = []
        for proc, kill_deadline in self._dying_warmups:
            if proc.poll() is not None:
                continue
            if now >= kill_deadline:
                terminate_process_group(proc, signal.SIGKILL)
            still_dying.append((proc, kill_deadline))
        self._dying_warmups = still_dying

    def _stop_warmup_blocking(self, gpu: GPU) -> None:
        proc = gpu.warmup_proc
        if proc is None:
            return
        if proc.poll() is None:
            terminate_process_group(proc, signal.SIGTERM)
            try:
                proc.wait(timeout=WARMUP_STOP_TIMEOUT)
            except subprocess.TimeoutExpired:
                terminate_process_group(proc, signal.SIGKILL)
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass
        gpu.warmup_proc = None
        gpu.warmup_stop_deadline = None
        _warmup_pid_file(gpu.index).unlink(missing_ok=True)
        self.log.info("GPU %d: warmup stopped.", gpu.index)

    def _ensure_warmups_alive(self) -> None:
        for gpu in self.gpus.values():
            proc = gpu.warmup_proc
            if proc is None or proc.poll() is None:
                continue
            if gpu.warmup_stop_deadline is None:
                self.log.warning(
                    "GPU %d: warmup exited unexpectedly (rc=%d) – will restart.",
                    gpu.index, proc.returncode,
                )
            gpu.warmup_proc = None
            gpu.warmup_stop_deadline = None
            _warmup_pid_file(gpu.index).unlink(missing_ok=True)

    def _start_idle_warmups(self) -> None:
        if not self.config.get("warmup_enabled", True):
            return
        now = time.monotonic()
        blocked = self._blocked_gpus_from_kills()
        for gpu in self._eligible_gpus().values():
            if (
                gpu.is_idle
                and gpu.warmup_proc is None
                and now >= gpu.cooldown_until
                and gpu.index not in blocked
                and self._advance_gpu_gate(gpu) == "ready"
            ):
                # A task must get a fresh reading after this warmup stops.
                gpu.reset_gate()
                self._start_warmup(gpu)

    # ── GPU readiness gate ────────────────────────────────────────────────────

    def _advance_gpu_gate(self, gpu: GPU) -> str:
        now = time.monotonic()

        proc = gpu.warmup_proc
        if proc is not None:
            if proc.poll() is not None:
                gpu.warmup_proc = None
                gpu.warmup_stop_deadline = None
                _warmup_pid_file(gpu.index).unlink(missing_ok=True)
                self.log.info("GPU %d: warmup stopped.", gpu.index)
            else:
                if gpu.warmup_stop_deadline is None:
                    self._request_warmup_stop(gpu)
                elif now >= gpu.warmup_stop_deadline:
                    terminate_process_group(proc, signal.SIGKILL)
                return "wait"

        if gpu.gate_passed:
            return "ready"

        frac_required = self.config.get("gpu_ready_free_frac", 0.0)
        if not frac_required or frac_required <= 0:
            gpu.gate_passed = True
            return "ready"

        if gpu.mem_wait_deadline is None:
            gpu.mem_wait_deadline = now + self.config.get("gpu_ready_timeout", 30.0)

        if gpu.mem_probe is None:
            if now < gpu.mem_probe_next:
                return "wait"
            gpu.mem_probe = AsyncSmiProbe(gpu.index)
        finished, frac = gpu.mem_probe.result()
        if not finished:
            return "wait"
        gpu.mem_probe = None
        gpu.mem_probe_next = now + SMI_PROBE_INTERVAL

        if frac is None:
            self.log.warning("GPU %d: free memory unavailable, deferring launch.", gpu.index)
            gpu.reset_gate()
            gpu.cooldown_until = now + GATE_COOLDOWN
            return "timeout"
        if frac >= frac_required:
            gpu.gate_passed = True
            return "ready"
        if now >= gpu.mem_wait_deadline:
            self.log.warning(
                "GPU %d still occupied (%.0f%% free < %.0f%% required) after %.0fs; "
                "deferring — free GPU memory or check for leaked/other processes.",
                gpu.index, frac * 100, frac_required * 100,
                self.config.get("gpu_ready_timeout", 30.0),
            )
            gpu.reset_gate()
            gpu.cooldown_until = now + GATE_COOLDOWN
            return "timeout"
        if not gpu.mem_wait_announced:
            gpu.mem_wait_announced = True
            self.log.info(
                "GPU %d: waiting for memory to release (%.0f%% free, need %.0f%%).",
                gpu.index, frac * 100, frac_required * 100,
            )
        return "wait"

    def _advance_pending_launches(self) -> None:
        if not self.pending_launches:
            return

        # Release reservations immediately if a task left state='queue' externally.
        for launch in list(self.pending_launches):
            tid = launch.task["id"]
            if self.store.get_task_state(tid) != "queue":
                self.log.info(
                    "Task %s no longer queued while pending launch; releasing reservation.",
                    tid,
                )
                self._release_allocation(launch.allocation)

        if not self.pending_launches:
            return

        gate_results: dict[int, str] = {}
        for launch in self.pending_launches:
            for gpu in launch.gpus:
                if launch.needs_gate.get(gpu.index) and gpu.index not in gate_results:
                    gate_results[gpu.index] = self._advance_gpu_gate(gpu)

        for launch in list(self.pending_launches):
            results = [
                gate_results.get(gpu.index, "ready") if launch.needs_gate.get(gpu.index) else "ready"
                for gpu in launch.gpus
            ]
            if any(result == "timeout" for result in results):
                self.pending_launches.remove(launch)
                self._release_allocation(launch.allocation)
                self.log.warning(
                    "Task %s: launch cancelled (GPU not memory-ready); requeued for "
                    "another attempt.", launch.task.get("id", "?"),
                )
            elif all(result == "ready" for result in results):
                self.pending_launches.remove(launch)
                self._start_task(launch)

    # ── Task selection ────────────────────────────────────────────────────────

    def _gpu_count_failure(self, task: dict) -> tuple[int | None, str | None]:
        if is_cpu_task(task):
            return 0, None
        try:
            gpu_count = self._task_gpu_count(task)
        except (TypeError, ValueError):
            return None, f"invalid gpu_count: {task.get('gpu_count')!r}"
        if gpu_count < 1:
            return None, f"invalid gpu_count: {gpu_count}; must be >= 1"
        return gpu_count, None

    def _capped_groups(self) -> set[str]:
        limits = self.store.get_group_limits()
        if not limits:
            return set()
        active_counts: dict[str, int] = {}
        for alloc in self.allocations.values():
            gid = alloc.task.get("group_id")
            if gid:
                active_counts[gid] = active_counts.get(gid, 0) + 1
        return {
            gid for gid, limit in limits.items()
            if active_counts.get(gid, 0) >= limit
        }

    def _vram_feasibility_error(self, gpu_count: int, vram_mb: int | None) -> str | None:
        if vram_mb is None or gpu_count <= 0 or not self.gpus:
            return None
        self._ensure_vram_totals()
        # Only fail fast when every managed GPU has a known VRAM capacity.
        if any(g.usable_vram_mb is None for g in self.gpus.values()):
            return None
        capable = [g for g in self.gpus.values() if (g.usable_vram_mb or 0) >= vram_mb]
        if len(capable) < gpu_count:
            max_usable = max((g.usable_vram_mb or 0) for g in self.gpus.values())
            return (
                f"requested VRAM ({format_vram_mb(vram_mb)} x {gpu_count} GPU"
                f"{'' if gpu_count == 1 else 's'}) exceeds usable GPU VRAM "
                f"(max usable {format_vram_mb(max_usable)})"
            )
        return None

    def _select_ready_task_and_gpus(self) -> tuple[dict, list[GPU]] | None:
        blocked_gpus = self._blocked_gpus_from_kills()
        eligible = self._eligible_gpus()
        drain_after = self.config.get("multi_gpu_drain_sec", 0.0)
        vram_placement = self.config.get("vram_placement", "best-fit")
        while True:
            capped_groups = self._capped_groups()
            ready_tasks = self.store.highest_ready_priority_tasks(
                exclude_ids=set(self.allocations.keys()),
                exclude_groups=capped_groups,
            )
            if not ready_tasks:
                return None

            failed_invalid = False
            draining: set[int] = set()
            for task in ready_tasks:
                schema_err = validate_task_for_launch(task)
                if schema_err:
                    self._finalize_task(task["id"], returncode=-1, note=schema_err, event="failed")
                    self.log.warning("Task %s failed validation: %s.", task.get("id", "?"), schema_err)
                    failed_invalid = True
                    continue

                gpu_count, failure = self._gpu_count_failure(task)
                if failure:
                    self._finalize_task(task["id"], returncode=-1, note=failure, event="failed")
                    self.log.warning("Task %s failed before dispatch: %s.", task["id"], failure)
                    failed_invalid = True
                    continue

                vram_mb = task_vram_mb(task)
                vram_err = self._vram_feasibility_error(gpu_count, vram_mb)
                if vram_err:
                    self._finalize_task(task["id"], returncode=-1, note=vram_err, event="failed")
                    self.log.warning("Task %s failed before dispatch: %s.", task["id"], vram_err)
                    failed_invalid = True
                    continue

                exclusive = task_requires_exclusive_gpus(task, gpu_count)
                gpus = find_gpus_for_task(
                    eligible,
                    gpu_count,
                    exclusive=exclusive,
                    vram_mb=vram_mb,
                    vram_placement=vram_placement,
                    exclude=draining,
                    blocked_gpus=blocked_gpus,
                )
                if gpus is not None:
                    self._drain.clear_task(task["id"])
                    return task, gpus

                self._drain.maybe_drain(
                    task,
                    gpu_count,
                    exclusive=exclusive,
                    vram_mb=vram_mb,
                    gpus=eligible,
                    drain_after=drain_after,
                    draining=draining,
                )

            if not failed_invalid:
                return None

    # ── Dispatch / launch ─────────────────────────────────────────────────────

    def _dispatch_queued(self) -> None:
        paused = is_paused()
        if paused != self._was_paused:
            self._was_paused = paused
            self.log.info("Dispatching %s.", "paused" if paused else "resumed")
        if paused:
            return

        for tid, note in self.store.reap_dead_deps(exclude_ids=set(self.allocations.keys())):
            self.log.warning("Task %s cascade-failed (%s).", tid, note)

        while self._running:
            selection = self._select_ready_task_and_gpus()
            if selection is None:
                break
            task, gpus = selection
            self._begin_launch(task, gpus)

        queued_ids = self.store.all_task_ids(states=("queue",))
        self._drain.prune(queued_ids, set(self.gpus.keys()))

    def _begin_launch(self, task: dict, gpus: list[GPU]) -> None:
        gpu_indices = [gpu.index for gpu in gpus]
        allocation = Allocation(task, gpu_indices, proc=None, pid=None, log_fh=None)
        allocation.pending = True
        self.allocations[task["id"]] = allocation

        needs_gate = {gpu.index: gpu.started_count == 0 for gpu in gpus}
        self._reserve_new_allocation(allocation)
        launch = PendingLaunch(task, gpus, allocation, needs_gate)
        self.pending_launches.append(launch)
        for gpu in gpus:
            if needs_gate[gpu.index] and gpu.warmup_proc is not None:
                self._request_warmup_stop(gpu)

    def _reserve_new_allocation(self, allocation: Allocation) -> None:
        exclusive = task_requires_exclusive_gpus(
            allocation.task, len(allocation.gpu_indices)
        )
        for idx in allocation.gpu_indices:
            gpu = self.gpus[idx]
            if exclusive:
                slots = gpu.free_slots()
                assert len(slots) == len(gpu.slots)
            else:
                slot = gpu.free_slot()
                if slot is None:
                    # VRAM bin-packing can pack more tasks onto a GPU than tasks_per_gpu.
                    assert allocation.vram_mb is not None
                    slot = Slot()
                    gpu.slots.append(slot)
                slots = [slot]
            for slot in slots:
                slot.allocation = allocation

    def _start_task(self, launch: PendingLaunch) -> None:
        allocation = launch.allocation
        task       = launch.task

        schema_err = validate_task_for_launch(task)
        if schema_err:
            self.log.error("Task %s invalid: %s – moving to failed.", task.get("id", "?"), schema_err)
            self._finalize_task(task["id"], returncode=-1, note=schema_err, event="failed")
            self._release_allocation(allocation)
            return

        task_id     = task["id"]
        script      = task["script"]
        workdir     = task.get("workdir", str(Path.home()))
        extra_env   = task.get("env") or {}
        gpu_indices = [gpu.index for gpu in launch.gpus]
        gpu_count   = len(gpu_indices)

        if self.store.get_task_state(task_id) != "queue":
            self.log.info("Task %s disappeared before it could be claimed.", task_id)
            self._release_allocation(allocation)
            return

        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        EXIT_CODES_DIR.mkdir(parents=True, exist_ok=True)

        log_file = LOGS_DIR / f"{task_id}.log"
        exit_code_file = self._exit_code_file(task_id)

        if not Path(script).is_file():
            self.log.error(
                "Task %s: script not found: %s – moving to failed.", task_id, script
            )
            self._finalize_task(
                task_id, returncode=-1, note=f"script not found: {script}", event="failed"
            )
            self._release_allocation(allocation)
            return

        self._cleanup_exit_code(task_id)

        env = os.environ.copy()
        env.update(extra_env)
        first_gpu = str(gpu_indices[0]) if gpu_indices else ""
        if gpu_indices:
            env["CUDA_DEVICE_ORDER"] = CUDA_DEVICE_ORDER
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(self._gpu_ordinals[idx]) for idx in gpu_indices)
        env["GPU_SCHEDULER_TASK_ID"] = task_id
        env["GPU_SCHEDULER_GPU_COUNT"] = str(gpu_count)
        env["GPU_SCHEDULER_GPU_INDICES"] = ",".join(map(str, gpu_indices))
        env["GPU_SCHEDULER_GPU_INDEX"] = first_gpu
        env["GPU_SCHEDULER_SCRIPT"] = script
        env["GPU_SCHEDULER_EXIT_CODE_FILE"] = str(exit_code_file)
        if task.get("group_id"):
            env["GPU_SCHEDULER_GROUP_ID"] = str(task["group_id"])
        if task.get("name"):
            env["GPU_SCHEDULER_TASK_NAME"] = str(task["name"])
        if task_vram_mb(task) is not None:
            env["GPU_SCHEDULER_VRAM_MB"] = str(task_vram_mb(task))

        launcher = (
            'bash "$GPU_SCHEDULER_SCRIPT"; '
            'rc=$?; '
            'printf "%s\\n" "$rc" > "$GPU_SCHEDULER_EXIT_CODE_FILE"; '
            'exit "$rc"'
        )

        start_time = iso_now()
        attempt = int(task.get("attempt", 0) or 0)
        max_retries = int(task.get("max_retries", 0) or 0)
        log_mode = "a" if attempt > 0 else "w"

        log_fh = None
        try:
            log_fh = open(log_file, log_mode)
            if attempt > 0:
                banner = (
                    f"\n=== gpu-scheduler: retry attempt {attempt}"
                    + (f"/{max_retries}" if max_retries else "")
                    + f" ({start_time}) ===\n"
                )
                log_fh.write(banner)
                log_fh.flush()
            proc = subprocess.Popen(
                ["bash", "-c", launcher],
                cwd=workdir,
                env=env,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except Exception as exc:
            location = "CPU" if is_cpu_task(task) else f"GPU(s) {gpu_indices}"
            self.log.error("%s: failed to start task %s: %s", location, task_id, exc)
            try:
                if log_fh:
                    log_fh.close()
            except Exception:
                pass
            self._finalize_task(task_id, returncode=-1, note=str(exc), event="failed")
            self._release_allocation(allocation)
            return

        pid_starttime = process_starttime(proc.pid)
        running_info = self.store.claim_for_running(
            task_id,
            start_time=start_time,
            gpu_indices=gpu_indices,
            gpu_count=gpu_count,
            cpu=is_cpu_task(task) or not gpu_indices,
            pid=proc.pid,
            pid_starttime=pid_starttime,
        )
        if running_info is None:
            # Extremely rare: task was deleted offline between pre-check and claim.
            terminate_process_group(proc, signal.SIGKILL)
            try:
                log_fh.close()
            except Exception:
                pass
            self._release_allocation(allocation)
            return

        allocation.task = running_info
        allocation.proc = proc
        allocation.pid = proc.pid
        allocation.pid_starttime = pid_starttime
        allocation.log_fh = log_fh
        allocation.pending = False
        self._set_timeout_deadline(allocation)

        if is_cpu_task(running_info):
            self.log.info("CPU: started task %s (PID %d, 0 GPUs requested).", task_id, proc.pid)
        else:
            vram_val = task_vram_mb(running_info)
            vram_note = f", vram={format_vram_mb(vram_val)}" if vram_val else ""
            self.log.info(
                "GPU(s) %s: started task %s (PID %d, %d GPU%s requested%s).",
                gpu_indices, task_id, proc.pid, gpu_count, "" if gpu_count == 1 else "s", vram_note,
            )

    def _check_running_tasks(self) -> None:
        """Collect finished tasks and free their slots."""
        for allocation in list(self.allocations.values()):
            if allocation.pending or allocation.killing:
                continue
            proc = allocation.proc
            task = allocation.task
            pid = allocation.pid or (proc.pid if proc is not None else task.get("pid"))
            if proc is not None:
                if proc.poll() is None:
                    continue
                rc = proc.returncode
            else:
                if process_alive(pid, expected_starttime=allocation.pid_starttime):
                    continue
                recorded_rc = self._read_exit_code(task["id"])
                if recorded_rc is None:
                    rc = -3
                    task["failure_note"] = (
                        "process exited after dispatcher restart and no exit code was recorded"
                    )
                else:
                    rc = recorded_rc
            task_id = task["id"]

            if allocation.log_fh:
                try:
                    allocation.log_fh.close()
                except Exception:
                    pass

            metrics = self._build_gpu_metrics(allocation)
            if rc == 0:
                self._finalize_task(task_id, returncode=0, gpu_metrics=metrics, event="done")
                self.log.info("%s: task %s done.", self._allocation_location(allocation), task_id)
            else:
                self._conclude_failure(
                    task,
                    returncode=rc,
                    note=task.get("failure_note", ""),
                    retry_eligible=True,
                    gpu_metrics=metrics,
                    event="failed",
                )
                self.log.info(
                    "%s: task %s FAILED (rc=%d).",
                    self._allocation_location(allocation), task_id, rc,
                )

            self._release_allocation(allocation)

    # ── Main loop ─────────────────────────────────────────────────────────────

    def _write_pid(self) -> None:
        write_file_atomic(PID_FILE, str(os.getpid()) + "\n")

    def _remove_pid(self) -> None:
        try:
            if PID_FILE.read_text().strip() == str(os.getpid()):
                PID_FILE.unlink(missing_ok=True)
        except FileNotFoundError:
            pass
        except Exception:
            self.log.warning("Could not remove pid file %s.", PID_FILE)

    def _sleep_interruptible(self, seconds: float) -> None:
        if not self._running or self._reload_requested or self._control_requested:
            return
        timeout = max(0.0, seconds)
        if timeout == 0.0:
            return

        rlist: list = []
        if self._wakeup_r is not None:
            rlist.append(self._wakeup_r)
        rlist.extend(self._ipc.select_fds())

        if not rlist:
            time.sleep(min(0.2, timeout))
            return

        deadline = time.monotonic() + timeout
        while (
            self._running
            and not self._reload_requested
            and not self._control_requested
        ):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                ready, _, _ = select.select(rlist, [], [], remaining)
            except InterruptedError:
                self._drain_wakeup_pipe()
                break
            except (OSError, ValueError):
                time.sleep(min(0.05, remaining))
                break
            if ready:
                if self._wakeup_r in ready:
                    self._drain_wakeup_pipe()
                break

    def _tick(self) -> None:
        if self._reload_requested:
            self._apply_reload()

        self._poll_gpu_ordinals()
        self._reap_dying_warmups()
        self._check_running_tasks()
        self._check_timeouts()
        self._advance_pending_kills()
        self._process_dispatcher_requests()
        self._ensure_warmups_alive()
        self._advance_pending_launches()
        self._dispatch_queued()
        self._advance_pending_launches()
        self._start_idle_warmups()

        self._metrics.tick(
            time.monotonic(),
            self.config.get("metrics_interval", 0.0),
            self.allocations.values(),
        )
        self._gc_request_results()

    def run(self) -> None:
        self._setup_wakeup_pipe()
        signal.signal(signal.SIGTERM, self._handle_shutdown)
        signal.signal(signal.SIGINT,  self._handle_shutdown)
        signal.signal(signal.SIGHUP,  self._handle_reload)

        self._ipc.start()
        self._write_pid()
        self.log.info("Dispatcher started (PID %d).", os.getpid())

        try:
            while self._running:
                try:
                    self._tick()
                except Exception:
                    self.log.exception("Unhandled error in dispatcher tick; continuing.")

                in_flight = bool(
                    self._ordinal_probe is not None or self.pending_launches
                    or self.pending_kills or self._dying_warmups
                )
                poll = FAST_TICK if in_flight else self.config.get("poll_interval", 1.0)
                self._sleep_interruptible(poll)

        finally:
            self.log.info("Shutting down – stopping warmup processes.")
            self._probe_worker.shutdown(wait=False, cancel_futures=True)
            self._metrics.cancel()
            for gpu in self.gpus.values():
                gpu.reset_gate()
                if gpu.warmup_proc is not None:
                    self._stop_warmup_blocking(gpu)
            for proc, _deadline in self._dying_warmups:
                if proc.poll() is None:
                    terminate_process_group(proc, signal.SIGKILL)
            seen_bulk: set[int] = set()
            for kill in self.pending_kills:
                if kill.client_conn is not None:
                    send_response(
                        kill.client_conn,
                        {"ok": False, "message": "dispatcher shutting down"},
                    )
                    kill.client_conn = None
                if kill.bulk_group is not None and id(kill.bulk_group) not in seen_bulk:
                    seen_bulk.add(id(kill.bulk_group))
                    if kill.bulk_group.client_conn is not None:
                        send_response(
                            kill.bulk_group.client_conn,
                            {"ok": False, "message": "dispatcher shutting down"},
                        )
                        kill.bulk_group.client_conn = None
            self._ipc.close()
            self._close_wakeup_pipe()
            self.store.close(checkpoint=True)
            self._remove_pid()
            if self._lock_fh is not None:
                try:
                    fcntl.flock(self._lock_fh.fileno(), fcntl.LOCK_UN)
                    self._lock_fh.close()
                except Exception:
                    pass
            self.log.info("Dispatcher stopped.")


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    Dispatcher().run()


if __name__ == "__main__":
    main()
