#!/usr/bin/env python3
"""
dispatcher.py — GPU Scheduler daemon.

Responsibilities
----------------
1. Owns a fixed set of GPU indices (from config.json).
2. Keeps each fully idle GPU warm by running warmup.py in a subprocess.
3. Polls ~/.gpu-scheduler/queue/ for new task JSON files.
4. Dispatches tasks to GPU slots (up to tasks_per_gpu concurrent tasks per GPU),
   spreading load evenly across GPUs.
5. When a task finishes and a GPU becomes fully idle, restarts warmup.
6. Writes its PID to dispatcher.pid so CLI tools can signal it.

Signals
-------
SIGTERM / SIGINT – graceful shutdown: stop all warmup processes, leave
                   running tasks alive for recovery, then exit.
SIGHUP           – reload config (gpu_indices, poll_interval, warmup_gb,
                   tasks_per_gpu).

Only the dispatcher may move files out of queue/ (dequeue).  The enqueue
CLI only writes files into queue/.
"""

import logging
import os
import signal
import subprocess
import sys
import time
import fcntl
from datetime import datetime, timezone
from pathlib import Path

_LIB = Path(__file__).parent
sys.path.insert(0, str(_LIB))
from common import (
    SCHEDULER_HOME, QUEUE_DIR, RUNNING_DIR, DONE_DIR, FAILED_DIR, LOGS_DIR,
    EXIT_CODES_DIR, REQUESTS_DIR, CONFIG_FILE, PID_FILE, LOCK_FILE, DISPATCHER_LOG,
    load_config, validate_config, write_task, read_task, list_tasks, sorted_queue,
    task_ids_in, task_ids_in_all_state_dirs, task_to_queue_record,
    set_queued_task_priority, write_dispatcher_request_result,
    kill_process_tree, is_cpu_task,
)


def _warmup_pid_file(gpu_index: int) -> Path:
    return SCHEDULER_HOME / f"warmup_{gpu_index}.pid"


def _kill_orphaned_warmups(gpu_indices: list) -> None:
    """Kill warmup processes left over from a previous unclean shutdown."""
    for idx in gpu_indices:
        pid_file = _warmup_pid_file(idx)
        if not pid_file.exists():
            continue
        try:
            pid = int(pid_file.read_text().strip())
            try:
                os.killpg(os.getpgid(pid), signal.SIGKILL)
            except (ProcessLookupError, OSError):
                pass
        except Exception:
            pass
        pid_file.unlink(missing_ok=True)


# ── Logging ───────────────────────────────────────────────────────────────────

def _setup_logging() -> logging.Logger:
    fmt = "%(asctime)s [%(levelname)s] %(message)s"
    handlers: list[logging.Handler] = [
        logging.FileHandler(DISPATCHER_LOG),
        logging.StreamHandler(sys.stdout),
    ]
    logging.basicConfig(level=logging.INFO, format=fmt, handlers=handlers)
    return logging.getLogger("dispatcher")


# ── Slot / GPU state ──────────────────────────────────────────────────────────

class Allocation:
    """One task process and any GPU slots it reserves."""

    def __init__(
        self,
        task: dict,
        gpu_indices: list[int],
        proc: subprocess.Popen | None = None,
        pid: int | None = None,
        log_fh=None,
    ):
        self.task = task
        self.gpu_indices = gpu_indices
        self.proc = proc
        self.pid = pid
        self.log_fh = log_fh


class Slot:
    """One execution slot within a GPU."""

    def __init__(self):
        self.allocation: Allocation | None = None

    @property
    def is_free(self) -> bool:
        return self.allocation is None

    @property
    def task(self) -> dict | None:
        return self.allocation.task if self.allocation is not None else None


class GPU:
    def __init__(self, index: int, tasks_per_gpu: int = 1):
        self.index = index
        self.tasks_per_gpu = tasks_per_gpu
        self.slots: list[Slot] = [Slot() for _ in range(tasks_per_gpu)]
        self.warmup_proc: subprocess.Popen | None = None

    @property
    def running_count(self) -> int:
        return sum(1 for s in self.slots if not s.is_free)

    @property
    def free_slot_count(self) -> int:
        return self.tasks_per_gpu - self.running_count

    @property
    def has_free_slot(self) -> bool:
        return self.running_count < self.tasks_per_gpu

    @property
    def is_idle(self) -> bool:
        return self.running_count == 0

    @property
    def is_warming(self) -> bool:
        return self.is_idle and self.warmup_proc is not None

    def free_slot(self) -> "Slot | None":
        for s in self.slots:
            if s.is_free:
                return s
        return None

    def free_slots(self) -> list["Slot"]:
        return [s for s in self.slots if s.is_free]


# ── Dispatcher ────────────────────────────────────────────────────────────────

class Dispatcher:
    def __init__(self):
        self.log               = _setup_logging()
        self._lock_fh          = None
        self._acquire_singleton_lock()
        self.config            = validate_config(load_config())
        self.gpus: dict[int, GPU] = {}
        self._running          = True
        self._reload_requested = False
        self._control_requested = False
        self._lib_dir          = Path(__file__).parent
        self.allocations: dict[str, Allocation] = {}

        self._init_gpus()
        self._recover_running_tasks()

    def _acquire_singleton_lock(self) -> None:
        SCHEDULER_HOME.mkdir(parents=True, exist_ok=True)
        self._lock_fh = open(LOCK_FILE, "w")
        try:
            fcntl.flock(self._lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.log.error("Another dispatcher already holds %s.", LOCK_FILE)
            raise SystemExit(1)
        self._lock_fh.seek(0)
        self._lock_fh.truncate()
        self._lock_fh.write(str(os.getpid()) + "\n")
        self._lock_fh.flush()

    # ── Initialisation ────────────────────────────────────────────────────────

    def _init_gpus(self) -> None:
        indices = self.config["gpu_indices"]
        tpg     = self.config.get("tasks_per_gpu", 1)
        _kill_orphaned_warmups(indices)
        for idx in indices:
            self.gpus[idx] = GPU(idx, tpg)
        self.log.info(
            "Managing GPUs: %s (tasks_per_gpu=%d).", list(self.gpus.keys()), tpg
        )

    # ── Signal handling ───────────────────────────────────────────────────────

    def _handle_shutdown(self, signum, frame) -> None:
        self.log.info("Signal %s received – initiating graceful shutdown.", signum)
        self._running = False

    def _handle_reload(self, signum, frame) -> None:
        self._reload_requested = True
        self._control_requested = True

    def _apply_reload(self) -> None:
        self._reload_requested = False
        try:
            new_cfg = validate_config(load_config())
        except Exception as e:
            self.log.error("Config reload failed: %s", e)
            return

        self.config["poll_interval"]       = new_cfg.get("poll_interval", 1.0)
        self.config["warmup_gb"]           = new_cfg.get("warmup_gb", 0.0)
        self.config["gpu_ready_free_frac"] = new_cfg.get("gpu_ready_free_frac", 0.0)
        self.config["gpu_ready_timeout"]   = new_cfg.get("gpu_ready_timeout", 30.0)

        # tasks_per_gpu: grow slots immediately; shrink is advisory (drain in place)
        new_tpg = new_cfg.get("tasks_per_gpu", 1)
        old_tpg = self.config.get("tasks_per_gpu", 1)
        if new_tpg != old_tpg:
            self.config["tasks_per_gpu"] = new_tpg
            for gpu in self.gpus.values():
                if new_tpg > len(gpu.slots):
                    gpu.slots.extend(Slot() for _ in range(new_tpg - len(gpu.slots)))
                if new_tpg < len(gpu.slots):
                    while len(gpu.slots) > new_tpg and gpu.slots[-1].is_free:
                        gpu.slots.pop()
                if new_tpg < gpu.running_count:
                    self.log.warning(
                        "GPU %d: running_count=%d exceeds new tasks_per_gpu=%d; "
                        "will drain before accepting new tasks.",
                        gpu.index, gpu.running_count, new_tpg,
                    )
                gpu.tasks_per_gpu = new_tpg
            self.log.info("tasks_per_gpu updated: %d → %d.", old_tpg, new_tpg)

        new_indices = set(new_cfg.get("gpu_indices", []))
        old_indices = set(self.gpus.keys())

        for idx in sorted(old_indices - new_indices):
            gpu = self.gpus[idx]
            self.log.info("GPU %d: removing from managed list.", idx)
            if gpu.is_warming:
                self._stop_warmup(gpu)
            if gpu.running_count > 0:
                self._kill_and_requeue_gpu(gpu)
            del self.gpus[idx]

        for idx in sorted(new_indices - old_indices):
            self.log.info("GPU %d: adding to managed list.", idx)
            self.gpus[idx] = GPU(idx, self.config.get("tasks_per_gpu", 1))

        self.log.info(
            "Config reloaded – GPUs: %s, poll=%.1fs, warmup=%s GB, tasks_per_gpu=%d.",
            sorted(self.gpus.keys()),
            self.config["poll_interval"],
            self.config["warmup_gb"] or "auto",
            self.config.get("tasks_per_gpu", 1),
        )

    # ── Durable process state ─────────────────────────────────────────────────

    def _exit_code_file(self, task_id: str) -> Path:
        return EXIT_CODES_DIR / f"{task_id}.rc"

    def _write_exit_code(self, task_id: str, rc: int) -> None:
        EXIT_CODES_DIR.mkdir(parents=True, exist_ok=True)
        self._exit_code_file(task_id).write_text(str(int(rc)) + "\n")

    def _read_exit_code(self, task_id: str) -> int | None:
        try:
            return int(self._exit_code_file(task_id).read_text().strip())
        except Exception:
            return None

    def _cleanup_exit_code(self, task_id: str) -> None:
        self._exit_code_file(task_id).unlink(missing_ok=True)

    def _process_alive(self, pid: int | None) -> bool:
        if not pid:
            return False
        try:
            os.kill(pid, 0)
        except (ProcessLookupError, ValueError):
            return False
        except PermissionError:
            return True
        stat = Path(f"/proc/{pid}/stat")
        if stat.exists():
            try:
                # /proc/<pid>/stat contains "... ) <state> ..."; Z means zombie.
                after_name = stat.read_text().rsplit(")", 1)[1].strip()
                if after_name.startswith("Z"):
                    return False
            except Exception:
                pass
        return True

    def _requeue_task(
        self,
        task: dict,
        source_path: Path | None,
        note: str = "",
        *,
        fresh_enqueue_time: bool = False,
    ) -> None:
        requeue_task = task_to_queue_record(task, fresh_enqueue_time=fresh_enqueue_time)
        write_task(QUEUE_DIR, requeue_task)
        if source_path:
            source_path.unlink(missing_ok=True)
        if note:
            self.log.warning("Task %s requeued: %s.", task.get("id", "?"), note)

    def _finalize_task(
        self,
        task: dict,
        task_path: Path,
        returncode: int | None,
        note: str = "",
    ) -> None:
        task_id = task["id"]
        result = {k: v for k, v in task.items() if not k.startswith("_")}
        result["end_time"] = datetime.now(tz=timezone.utc).isoformat()
        if returncode is None:
            result.pop("returncode", None)
        else:
            result["returncode"] = returncode
        if note:
            result["failure_note"] = note
        dest_dir = DONE_DIR if returncode == 0 else FAILED_DIR
        write_task(dest_dir, result)
        task_path.unlink(missing_ok=True)
        self._cleanup_exit_code(task_id)

    def _task_recorded_gpu_indices(self, task: dict) -> list[int]:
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

    def _task_gpu_count(self, task: dict) -> int:
        if is_cpu_task(task):
            return 0
        raw_count = task.get("gpu_count")
        if raw_count is None:
            recorded = self._task_recorded_gpu_indices(task)
            return max(1, len(recorded))
        return int(raw_count)

    def _reserve_recovered_allocation(self, allocation: Allocation) -> None:
        exclusive = allocation.task.get("gpu_count", len(allocation.gpu_indices)) > 1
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
        for gpu in self.gpus.values():
            for slot in gpu.slots:
                if slot.allocation is allocation:
                    slot.allocation = None
        self.allocations.pop(allocation.task.get("id", ""), None)

    def _attach_recovered_task(self, task: dict) -> bool:
        gpu_indices = self._task_recorded_gpu_indices(task)
        pid = task.get("pid")
        if is_cpu_task(task):
            task["gpu_count"] = 0
            task["gpu_indices"] = []
            task.pop("gpu_index", None)
            allocation = Allocation(task, [], proc=None, pid=pid, log_fh=None)
            self.allocations[task["id"]] = allocation
            return True

        missing = [idx for idx in gpu_indices if idx not in self.gpus]
        if not gpu_indices or missing:
            self.log.warning(
                "Recovered live task %s on unmanaged GPU(s) %s; killing and requeueing.",
                task.get("id", "?"), missing or gpu_indices,
            )
            if pid:
                kill_process_tree(int(pid))
            self._requeue_task(task, task.get("_path"), note="assigned GPU is no longer managed")
            self._cleanup_exit_code(task["id"])
            return False

        task["gpu_indices"] = gpu_indices
        task["gpu_index"] = gpu_indices[0]
        try:
            task["gpu_count"] = self._task_gpu_count(task)
        except (TypeError, ValueError):
            task["gpu_count"] = max(1, len(gpu_indices))
        allocation = Allocation(task, gpu_indices, proc=None, pid=pid, log_fh=None)
        self.allocations[task["id"]] = allocation
        self._reserve_recovered_allocation(allocation)
        for idx in gpu_indices:
            gpu = self.gpus[idx]
            if len(gpu.slots) > gpu.tasks_per_gpu:
                self.log.warning(
                    "GPU %d: recovered %d occupied slots with tasks_per_gpu=%d; draining overflow.",
                    gpu.index, gpu.running_count, gpu.tasks_per_gpu,
                )
        return True

    def _recover_running_tasks(self) -> None:
        """Reattach live running/ tasks or finalize/requeue stale entries."""
        for task in list_tasks(RUNNING_DIR):
            task_path = task["_path"]
            task_id = task["id"]
            pid = task.get("pid")

            if not pid:
                self._requeue_task(task, task_path, note="running file had no pid")
                continue

            if self._process_alive(pid):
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
                    task,
                    task_path,
                    returncode=-3,
                    note="process was gone during dispatcher recovery and no exit code was recorded",
                )
                self.log.warning("Recovered stale task %s as failed (exit code unavailable).", task_id)
            else:
                self._finalize_task(task, task_path, returncode=rc)
                status = "done" if rc == 0 else f"FAILED (rc={rc})"
                self.log.info("Recovered completed task %s as %s.", task_id, status)

    # ── Task kill / requeue ───────────────────────────────────────────────────

    def _kill_and_requeue_gpu(self, gpu: GPU) -> None:
        """Kill all running tasks on a GPU and re-enqueue them."""
        allocations: list[Allocation] = []
        for slot in gpu.slots:
            if slot.allocation is not None and slot.allocation not in allocations:
                allocations.append(slot.allocation)
        for allocation in allocations:
            self._kill_allocation(allocation, requeue=True)

    def _kill_allocation(
        self,
        allocation: Allocation,
        requeue: bool = True,
        *,
        fresh_enqueue_time: bool = False,
        fail_without_returncode: bool = False,
        note: str = "",
    ) -> None:
        """Kill an allocation's task, optionally re-enqueueing or failing it."""
        task = allocation.task
        if task is None:
            return

        task_id = task["id"]
        proc    = allocation.proc
        pid     = allocation.pid or (proc.pid if proc is not None else task.get("pid"))

        if pid:
            kill_process_tree(int(pid))

        if proc is not None:
            try:
                proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                pass

        if allocation.log_fh:
            try:
                allocation.log_fh.close()
            except Exception:
                pass

        t_path = task.get("_path")
        location = self._allocation_location(allocation)
        if requeue:
            self._requeue_task(task, None, fresh_enqueue_time=fresh_enqueue_time)
            self.log.info("%s: task %s killed and re-enqueued.", location, task_id)
            if t_path:
                t_path.unlink(missing_ok=True)
        elif fail_without_returncode:
            if t_path:
                self._finalize_task(task, t_path, returncode=None, note=note)
            else:
                result = {k: v for k, v in task.items() if not k.startswith("_")}
                result["end_time"] = datetime.now(tz=timezone.utc).isoformat()
                result.pop("returncode", None)
                if note:
                    result["failure_note"] = note
                write_task(FAILED_DIR, result)
            self.log.info("%s: task %s killed and moved to failed/.", location, task_id)
        elif t_path:
            t_path.unlink(missing_ok=True)
        self._cleanup_exit_code(task_id)
        self._release_allocation(allocation)

    def _allocation_location(self, allocation: Allocation) -> str:
        if is_cpu_task(allocation.task):
            return "CPU"
        return f"GPU(s) {allocation.gpu_indices}"

    # ── Dispatcher request handling ──────────────────────────────────────────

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
            raise ValueError(f"ambiguous task prefix {task_ref!r}: {', '.join(unique_ids)}")

        return matches[0][1]

    def _preempt_running_task(self, task_ref: str) -> tuple[str, str, int | None]:
        allocation = self._resolve_running_allocation(task_ref)
        task_id = allocation.task["id"]
        location = self._allocation_location(allocation)
        gpu_index = allocation.gpu_indices[0] if allocation.gpu_indices else None
        self._kill_allocation(allocation, requeue=True, fresh_enqueue_time=True)
        return task_id, location, gpu_index

    def _kill_task(self, task_ref: str) -> tuple[str, str]:
        task_ref = str(task_ref).strip()
        if not task_ref:
            raise ValueError("empty task ID")

        running_matches = [
            (allocation.task.get("id", ""), allocation)
            for allocation in self.allocations.values()
            if allocation.task.get("id", "").startswith(task_ref)
        ]
        queued_matches = [
            task
            for task in list_tasks(QUEUE_DIR)
            if task.get("id", "").startswith(task_ref)
        ]
        unique_ids = sorted(
            {task_id for task_id, _ in running_matches}
            | {task.get("id", "") for task in queued_matches}
        )
        if not unique_ids:
            raise LookupError(f"task not found in running or queue: {task_ref}")
        if len(unique_ids) > 1:
            raise ValueError(f"ambiguous task prefix {task_ref!r}: {', '.join(unique_ids)}")

        if running_matches:
            allocation = running_matches[0][1]
            task_id = allocation.task["id"]
            self._kill_allocation(
                allocation,
                requeue=False,
                fail_without_returncode=True,
                note="killed via gpu-scheduler kill",
            )
            return task_id, "running"

        task = queued_matches[0]
        task_id = task["id"]
        self._finalize_task(
            task,
            task["_path"],
            returncode=None,
            note="killed before start via gpu-scheduler kill",
        )
        self.log.info("Queued task %s killed and moved to failed/.", task_id)
        return task_id, "queue"

    def _process_dispatcher_request(self, request: dict) -> None:
        request_id = request["id"]
        action = request.get("action")
        try:
            if action == "preempt":
                task_id, location, gpu_index = self._preempt_running_task(request.get("task_ref", ""))
                payload = {"task_id": task_id, "location": location}
                if gpu_index is not None:
                    payload["gpu_index"] = gpu_index
                write_dispatcher_request_result(
                    request_id,
                    ok=True,
                    message=f"deferred {task_id} from {location}",
                    **payload,
                )
            elif action == "kill_task":
                task_id, state = self._kill_task(request.get("task_ref", ""))
                write_dispatcher_request_result(
                    request_id,
                    ok=True,
                    message=f"killed {state} task {task_id}; moved to failed",
                    task_id=task_id,
                    state=state,
                )
            elif action == "set_priority":
                task_id, old_priority, new_priority = set_queued_task_priority(
                    request.get("task_ref", ""),
                    int(request.get("priority")),
                )
                write_dispatcher_request_result(
                    request_id,
                    ok=True,
                    message=f"priority changed for {task_id}: {old_priority} -> {new_priority}",
                    task_id=task_id,
                    old_priority=old_priority,
                    new_priority=new_priority,
                )
            else:
                raise ValueError(f"unknown dispatcher request action: {action}")
        except Exception as exc:
            write_dispatcher_request_result(
                request_id,
                ok=False,
                message=str(exc),
            )
            self.log.warning("Dispatcher request %s failed: %s", request_id, exc)
        finally:
            request_path = request.get("_path")
            if request_path:
                request_path.unlink(missing_ok=True)

    def _process_dispatcher_requests(self) -> None:
        self._control_requested = False
        requests = sorted(
            list_tasks(REQUESTS_DIR),
            key=lambda request: (request.get("created_at", ""), request.get("id", "")),
        )
        for request in requests:
            self._process_dispatcher_request(request)

    # ── Warmup management ─────────────────────────────────────────────────────

    def _start_warmup(self, gpu: GPU) -> None:
        warmup_script = self._lib_dir / "warmup.py"
        warmup_gb     = self.config.get("warmup_gb", 0.0)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu.index)

        cmd = [sys.executable, str(warmup_script)]
        if warmup_gb > 0:
            cmd.append(str(warmup_gb))

        warmup_log = LOGS_DIR / f"warmup_gpu{gpu.index}.log"
        log_fh = None
        try:
            log_fh = open(warmup_log, "a")
            proc = subprocess.Popen(
                cmd,
                env=env,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            log_fh.close()
            gpu.warmup_proc = proc
            _warmup_pid_file(gpu.index).write_text(str(proc.pid) + "\n")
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

    def _stop_warmup(self, gpu: GPU) -> None:
        proc = gpu.warmup_proc
        if proc is None:
            return
        if proc.poll() is not None:
            gpu.warmup_proc = None
            _warmup_pid_file(gpu.index).unlink(missing_ok=True)
            return

        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
        except Exception:
            try:
                proc.terminate()
            except Exception:
                pass

        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                proc.kill()
            proc.wait()

        gpu.warmup_proc = None
        _warmup_pid_file(gpu.index).unlink(missing_ok=True)
        self.log.info("GPU %d: warmup stopped.", gpu.index)

    def _ensure_warmup_alive(self, gpu: GPU) -> None:
        """Restart warmup if it has crashed (will be restarted in step 3 of main loop)."""
        if not gpu.is_warming:
            return
        if gpu.warmup_proc.poll() is not None:
            self.log.warning(
                "GPU %d: warmup exited unexpectedly (rc=%d) – restarting.",
                gpu.index, gpu.warmup_proc.returncode,
            )
            gpu.warmup_proc = None
            _warmup_pid_file(gpu.index).unlink(missing_ok=True)

    # ── Task management ───────────────────────────────────────────────────────

    def _highest_ready_priority_tasks(self, done_ids: set) -> list[dict]:
        """Ready queued tasks in FIFO order for the best currently-ready priority."""
        ready: list[dict] = []
        target_priority = None
        for task in sorted_queue(list_tasks(QUEUE_DIR)):
            deps = task.get("depends_on") or []
            if not all(d in done_ids for d in deps):
                continue
            priority = task.get("priority", 0)
            if target_priority is None:
                target_priority = priority
            elif priority != target_priority:
                break
            ready.append(task)
        return ready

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

    def _reap_dead_deps(self, failed_ids: set, known_ids: set) -> None:
        """Cascade-fail any queued task that depends on a task which has failed.

        Without this, an attack whose generation job failed would block forever.
        """
        for task in list_tasks(QUEUE_DIR):
            deps = task.get("depends_on") or []
            dead = [d for d in deps if d in failed_ids]
            missing = [d for d in deps if d not in known_ids]
            if dead:
                note = "dependency failed: " + ", ".join(dead)
                self._fail_task(task, task["_path"], returncode=-2, note=note)
                self.log.warning("Task %s cascade-failed (%s).", task["id"], note)
            elif missing:
                note = "dependency missing: " + ", ".join(missing)
                self._fail_task(task, task["_path"], returncode=-2, note=note)
                self.log.warning("Task %s cascade-failed (%s).", task["id"], note)

    def _find_gpus_for_task(self, gpu_count: int, exclude=frozenset()) -> list[GPU] | None:
        """Return a deterministic GPU allocation for a task if one currently fits."""
        if gpu_count == 0:
            return []
        if gpu_count == 1:
            candidates = [
                gpu for gpu in self.gpus.values()
                if gpu.has_free_slot and gpu.index not in exclude
            ]
            if not candidates:
                return None
            return [max(candidates, key=lambda g: (g.free_slot_count, -g.index))]

        candidates = [
            gpu for gpu in sorted(self.gpus.values(), key=lambda g: g.index)
            if gpu.is_idle and gpu.index not in exclude
        ]
        if len(candidates) < gpu_count:
            return None
        return candidates[:gpu_count]

    def _select_ready_task_and_gpus(self, done_ids: set, exclude=frozenset()) -> tuple[dict, list[GPU]] | None:
        """Pick a ready task that fits, allowing backfill only within one priority."""
        while True:
            ready_tasks = self._highest_ready_priority_tasks(done_ids)
            if not ready_tasks:
                return None

            failed_invalid = False
            for task in ready_tasks:
                gpu_count, failure = self._gpu_count_failure(task)
                if failure:
                    self._fail_task(task, task["_path"], returncode=-1, note=failure)
                    self.log.warning("Task %s failed before dispatch: %s.", task["id"], failure)
                    failed_invalid = True
                    continue

                gpus = self._find_gpus_for_task(gpu_count, exclude=exclude)
                if gpus is not None:
                    return task, gpus

            if not failed_invalid:
                return None

    def _gpu_free_fraction(self, index: int, timeout: float = 10.0) -> float | None:
        """free/total VRAM fraction for physical GPU `index` via nvidia-smi, or None."""
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.free,memory.total",
                 "--format=csv,noheader,nounits", "--id=" + str(index)],
                capture_output=True, text=True, timeout=max(0.1, timeout),
            )
            if out.returncode != 0 or not out.stdout.strip():
                return None
            free_s, total_s = out.stdout.strip().splitlines()[0].split(",")
            free, total = float(free_s), float(total_s)
            return (free / total) if total > 0 else None
        except Exception:
            return None

    def _prepare_gpu(self, gpu: GPU) -> bool:
        """Make a GPU ready for dispatch: stop its warmup and confirm its memory has been
        released (free VRAM ≥ gpu_ready_free_frac of total). Returns False on timeout so the
        caller can defer — this prevents starting a vLLM task on a still-occupied GPU."""
        if not gpu.is_idle:
            return True
        if gpu.is_warming:
            self._stop_warmup(gpu)
        frac = self.config.get("gpu_ready_free_frac", 0.0)
        if not frac or frac <= 0:
            return True
        timeout = self.config.get("gpu_ready_timeout", 30.0)
        deadline = time.time() + timeout
        announced = False
        while self._running:
            remaining = max(0.1, deadline - time.time())
            f = self._gpu_free_fraction(gpu.index, timeout=min(5.0, remaining))
            if f is None:
                return True   # cannot query (no nvidia-smi) → don't block dispatch
            if f >= frac:
                return True
            if time.time() >= deadline:
                self.log.warning(
                    "GPU %d still occupied (%.0f%% free < %.0f%% required) after %.0fs; "
                    "deferring — free GPU memory or check for leaked/other processes.",
                    gpu.index, f * 100, frac * 100, timeout,
                )
                return False
            if not announced:
                self.log.info("GPU %d: waiting for memory to release (%.0f%% free, need %.0f%%).",
                              gpu.index, f * 100, frac * 100)
                announced = True
            self._sleep_interruptible(min(2.0, max(0.1, deadline - time.time())))
        return False

    def _prepare_gpus(self, gpus: list[GPU]) -> tuple[bool, int | None]:
        for gpu in gpus:
            if not self._prepare_gpu(gpu):
                return False, gpu.index
        return True, None

    def _reserve_new_allocation(self, allocation: Allocation) -> None:
        exclusive = len(allocation.gpu_indices) > 1
        for idx in allocation.gpu_indices:
            gpu = self.gpus[idx]
            if exclusive:
                slots = gpu.free_slots()
                assert len(slots) == len(gpu.slots)
            else:
                slot = gpu.free_slot()
                assert slot is not None
                slots = [slot]
            for slot in slots:
                slot.allocation = allocation

    def _start_task(self, gpus: list[GPU], task: dict) -> None:
        task_id   = task["id"]
        script    = task["script"]
        workdir   = task.get("workdir", str(Path.home()))
        extra_env = task.get("env", {})
        task_path = task["_path"]
        gpu_indices = [gpu.index for gpu in gpus]
        gpu_count = len(gpu_indices)

        log_file = LOGS_DIR / f"{task_id}.log"
        exit_code_file = self._exit_code_file(task_id)

        if not Path(script).is_file():
            self.log.error(
                "Task %s: script not found: %s – moving to failed/.", task_id, script
            )
            self._fail_task(task, task_path, returncode=-1,
                            note=f"script not found: {script}")
            return

        for gpu in gpus:
            if gpu.is_warming:
                self._stop_warmup(gpu)

        running_info = {k: v for k, v in task.items() if not k.startswith("_")}
        running_info["start_time"] = datetime.now(tz=timezone.utc).isoformat()
        running_info["gpu_count"] = gpu_count
        running_info["gpu_indices"] = gpu_indices
        if gpu_indices:
            running_info["gpu_index"] = gpu_indices[0]
        else:
            running_info["cpu"] = True
            running_info.pop("gpu_index", None)
        running_path = RUNNING_DIR / f"{task_id}.json"
        if running_path.exists():
            self.log.error("Task %s: running file already exists; leaving queued.", task_id)
            return
        try:
            task_path.rename(running_path)
        except FileNotFoundError:
            self.log.info("Task %s disappeared before it could be claimed.", task_id)
            return
        except Exception as exc:
            self.log.error("Task %s: failed to claim queue file: %s", task_id, exc)
            return

        write_task(RUNNING_DIR, running_info)
        self._cleanup_exit_code(task_id)

        env = os.environ.copy()
        env.update(extra_env)
        visible_devices = ",".join(str(idx) for idx in gpu_indices)
        first_gpu = str(gpu_indices[0]) if gpu_indices else ""
        env["CUDA_VISIBLE_DEVICES"] = visible_devices
        env["GPU_SCHEDULER_TASK_ID"] = task_id
        env["GPU_SCHEDULER_GPU_COUNT"] = str(gpu_count)
        env["GPU_SCHEDULER_GPU_INDICES"] = visible_devices
        env["GPU_SCHEDULER_GPU_INDEX"] = first_gpu
        env["GPU_SCHEDULER_SCRIPT"] = script
        env["GPU_SCHEDULER_EXIT_CODE_FILE"] = str(exit_code_file)

        launcher = (
            'bash "$GPU_SCHEDULER_SCRIPT"; '
            'rc=$?; '
            'printf "%s\\n" "$rc" > "$GPU_SCHEDULER_EXIT_CODE_FILE"; '
            'exit "$rc"'
        )

        log_fh = None
        try:
            log_fh = open(log_file, "w")
            proc   = subprocess.Popen(
                ["bash", "-c", launcher],
                cwd=workdir,
                env=env,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except Exception as exc:
            location = "CPU" if is_cpu_task(running_info) else f"GPU(s) {gpu_indices}"
            self.log.error("%s: failed to start task %s: %s", location, task_id, exc)
            try:
                if log_fh:
                    log_fh.close()
            except Exception:
                pass
            failed_info = {k: v for k, v in running_info.items() if not k.startswith("_")}
            self._fail_task(failed_info, running_path, returncode=-1, note=str(exc))
            return

        running_info["pid"]        = proc.pid
        running_path = write_task(RUNNING_DIR, running_info)

        allocation = Allocation(running_info, gpu_indices, proc=proc, pid=proc.pid, log_fh=log_fh)
        allocation.task["_path"] = running_path
        self.allocations[task_id] = allocation
        self._reserve_new_allocation(allocation)

        if is_cpu_task(running_info):
            self.log.info("CPU: started task %s (PID %d, 0 GPUs requested).", task_id, proc.pid)
        else:
            self.log.info(
                "GPU(s) %s: started task %s (PID %d, %d GPU%s requested).",
                gpu_indices, task_id, proc.pid, gpu_count, "" if gpu_count == 1 else "s",
            )

    def _fail_task(self, task: dict, task_path: Path, returncode: int, note: str = "") -> None:
        self._finalize_task(task, task_path, returncode=returncode, note=note)

    def _check_running_tasks(self) -> None:
        """Collect finished tasks and free their slots."""
        for allocation in list(self.allocations.values()):
            proc = allocation.proc
            task = allocation.task
            pid = allocation.pid or (proc.pid if proc is not None else task.get("pid"))
            if proc is not None:
                if proc.poll() is None:
                    continue
                rc = proc.returncode
                self._write_exit_code(task["id"], rc)
            else:
                if self._process_alive(pid):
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
            t_path = task["_path"]

            if allocation.log_fh:
                try:
                    allocation.log_fh.close()
                except Exception:
                    pass

            note = task.get("failure_note", "") if rc != 0 else ""
            self._finalize_task(task, t_path, returncode=rc, note=note)

            status = "done" if rc == 0 else f"FAILED (rc={rc})"
            self.log.info("%s: task %s %s.", self._allocation_location(allocation), task_id, status)

            self._release_allocation(allocation)

    # ── Main loop ─────────────────────────────────────────────────────────────

    def _write_pid(self) -> None:
        PID_FILE.write_text(str(os.getpid()) + "\n")

    def _remove_pid(self) -> None:
        try:
            if PID_FILE.read_text().strip() == str(os.getpid()):
                PID_FILE.unlink(missing_ok=True)
        except FileNotFoundError:
            pass
        except Exception:
            self.log.warning("Could not remove pid file %s.", PID_FILE)

    def _sleep_interruptible(self, seconds: float) -> None:
        deadline = time.time() + max(0.0, seconds)
        while self._running and time.time() < deadline:
            time.sleep(min(0.2, deadline - time.time()))

    def run(self) -> None:
        signal.signal(signal.SIGTERM, self._handle_shutdown)
        signal.signal(signal.SIGINT,  self._handle_shutdown)
        signal.signal(signal.SIGHUP,  self._handle_reload)

        self._write_pid()
        self.log.info("Dispatcher started (PID %d).", os.getpid())

        try:
            while self._running:
                poll = self.config.get("poll_interval", 1.0)

                if self._reload_requested:
                    self._apply_reload()

                # 1. Collect finished tasks
                self._check_running_tasks()

                # 2. Apply user requests before dispatching more queued work.
                if self._control_requested or any(REQUESTS_DIR.glob("*.json")):
                    self._process_dispatcher_requests()

                # 3. Detect crashed warmup processes (will restart below)
                for gpu in self.gpus.values():
                    self._ensure_warmup_alive(gpu)

                # 4. Start warmup on fully idle GPUs with no warmup running
                for gpu in self.gpus.values():
                    if gpu.is_idle and gpu.warmup_proc is None:
                        self._start_warmup(gpu)

                # 5. Dispatch queued tasks to available GPU slots, honouring dependencies.
                done_ids   = task_ids_in(DONE_DIR)
                failed_ids = task_ids_in(FAILED_DIR)
                known_ids = task_ids_in_all_state_dirs()
                self._reap_dead_deps(failed_ids, known_ids)   # cascade-fail tasks whose dep failed
                deferred: set = set()              # GPUs not memory-ready this cycle
                while self._running:
                    selection = self._select_ready_task_and_gpus(done_ids, exclude=deferred)
                    if selection is None:
                        break
                    task, gpus = selection
                    ready, failed_gpu = self._prepare_gpus(gpus)
                    if not ready:
                        if failed_gpu is not None:
                            deferred.add(failed_gpu)  # memory not released yet; retry next loop
                        continue
                    self._start_task(gpus, task)

                self._sleep_interruptible(poll)

        finally:
            self.log.info("Shutting down – stopping warmup processes.")
            for gpu in self.gpus.values():
                if gpu.is_warming:
                    self._stop_warmup(gpu)
            # Running tasks are left alive; they will finish on their own.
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
