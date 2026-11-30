"""
scheduler.py — GPU/slot/VRAM state model, pending state machines, and anti-starvation policy.
"""

import logging
import socket
import subprocess
import time

from nvidia import AsyncSmiProbe
from tasks import format_duration, format_vram_mb, task_requires_exclusive_gpus, task_vram_mb

KILL_TERM_TIMEOUT = 8.0    # SIGTERM -> SIGKILL escalation for task trees
KILL_HARD_TIMEOUT = 4.0    # SIGKILL -> give-up window


class Allocation:
    """One task and any GPU slots/VRAM it reserves.

    pending – slots reserved but the process has not been launched yet
              (the task is still in state='queue').
    killing – a PendingKill owns this allocation; the regular completion
              path must leave it alone.
    """

    def __init__(
        self,
        task: dict,
        gpu_indices: list[int],
        proc: subprocess.Popen | None = None,
        pid: int | None = None,
        log_fh=None,
        pid_starttime: int | None = None,
    ):
        self.task = task
        self.gpu_indices = gpu_indices
        self.vram_mb: int | None = task_vram_mb(task)
        self.proc = proc
        self.pid = pid
        self.pid_starttime = pid_starttime
        self.log_fh = log_fh
        self.pending = False
        self.killing = False
        self.timeout_deadline: float | None = None   # monotonic
        # GPU telemetry accumulated by MetricsSampler while the task runs.
        self.metric_samples = 0
        self.metric_util_samples = 0
        self.metric_util_sum = 0.0
        self.metric_peak_mem = 0
        # Per-process telemetry attributed via --query-compute-apps.
        self.metric_proc_samples = 0
        self.metric_peak_proc_mem = 0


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
    def __init__(
        self,
        index: int,
        tasks_per_gpu: int = 1,
        *,
        total_vram_mb: int | None = None,
        vram_headroom_mb: int = 0,
    ):
        self.index = index
        self.tasks_per_gpu = tasks_per_gpu
        self.total_vram_mb: int | None = total_vram_mb
        self.vram_headroom_mb: int = max(0, int(vram_headroom_mb))
        self.slots: list[Slot] = [Slot() for _ in range(tasks_per_gpu)]
        self.warmup_proc: subprocess.Popen | None = None
        # Readiness-gate state machine (see Dispatcher._advance_gpu_gate)
        self.warmup_stop_deadline: float | None = None
        self.gate_passed = False
        self.mem_probe: AsyncSmiProbe | None = None
        self.mem_probe_next = 0.0
        self.mem_wait_deadline: float | None = None
        self.mem_wait_announced = False
        self.cooldown_until = 0.0

    @property
    def unique_allocations(self) -> list[Allocation]:
        seen: set[int] = set()
        out: list[Allocation] = []
        for s in self.slots:
            if s.allocation is not None and id(s.allocation) not in seen:
                seen.add(id(s.allocation))
                out.append(s.allocation)
        return out

    @property
    def is_exclusive_busy(self) -> bool:
        return any(
            task_requires_exclusive_gpus(a.task, len(a.gpu_indices) or None)
            for a in self.unique_allocations
        )

    @property
    def usable_vram_mb(self) -> int | None:
        if self.total_vram_mb is None:
            return None
        return max(0, int(self.total_vram_mb) - self.vram_headroom_mb)

    @property
    def reserved_vram_mb(self) -> int:
        usable = self.usable_vram_mb
        total = 0
        for alloc in self.unique_allocations:
            if alloc.vram_mb is not None:
                total += alloc.vram_mb
            elif usable is not None:
                if task_requires_exclusive_gpus(alloc.task, len(alloc.gpu_indices) or None) or self.tasks_per_gpu <= 1:
                    total += usable
                else:
                    total += max(1, usable // self.tasks_per_gpu)
        return total

    @property
    def free_vram_mb(self) -> int | None:
        usable = self.usable_vram_mb
        if usable is None:
            return None
        return max(0, usable - self.reserved_vram_mb)

    def can_fit_vram(self, vram_mb: int) -> bool:
        if self.is_exclusive_busy:
            return False
        free = self.free_vram_mb
        if free is None:
            return self.has_free_slot
        return free >= vram_mb

    def can_fit_slot(self) -> bool:
        """Whether a non-VRAM single-GPU task can fit on this GPU."""
        if not self.has_free_slot or self.is_exclusive_busy:
            return False
        usable = self.usable_vram_mb
        if usable is not None and any(a.vram_mb is not None for a in self.unique_allocations):
            needed = usable if self.tasks_per_gpu <= 1 else max(1, usable // self.tasks_per_gpu)
            return (self.free_vram_mb or 0) >= needed
        return True

    @property
    def running_count(self) -> int:
        return sum(1 for s in self.slots if not s.is_free)

    @property
    def started_count(self) -> int:
        """Slots whose task process has actually been launched."""
        return sum(
            1 for s in self.slots
            if s.allocation is not None and not s.allocation.pending
        )

    @property
    def free_slot_count(self) -> int:
        return max(0, self.tasks_per_gpu - self.running_count)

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

    def trim_excess_free_slots(self) -> None:
        """Drop excess free slots whenever len(slots) exceeds tasks_per_gpu.

        Prevents slot-list bloat after VRAM bin-packing, live tasks_per_gpu
        shrinking, or overflow recovery so subsequent exclusive reservations
        match tasks_per_gpu.
        """
        if len(self.slots) <= self.tasks_per_gpu:
            return
        excess = len(self.slots) - self.tasks_per_gpu
        kept: list[Slot] = []
        for slot in self.slots:
            if excess > 0 and slot.is_free:
                excess -= 1
                continue
            kept.append(slot)
        self.slots = kept

    def resize_slots(self, new_tpg: int) -> bool:
        """Resize slot capacity live. Returns True if running_count > new_tpg (draining)."""
        self.tasks_per_gpu = new_tpg
        if new_tpg > len(self.slots):
            self.slots.extend(Slot() for _ in range(new_tpg - len(self.slots)))
            # A live capacity increase must not punch new holes in a whole-GPU
            # allocation (multi-GPU or --exclusive).
            exclusive_allocation = next(
                (
                    slot.allocation for slot in self.slots
                    if slot.allocation is not None
                    and task_requires_exclusive_gpus(slot.allocation.task)
                ),
                None,
            )
            if exclusive_allocation is not None:
                for slot in self.free_slots():
                    slot.allocation = exclusive_allocation
        elif new_tpg < len(self.slots):
            self.trim_excess_free_slots()
        return self.running_count > new_tpg

    def reset_gate(self) -> None:
        self.gate_passed = False
        self.mem_wait_deadline = None
        self.mem_wait_announced = False
        self.mem_probe_next = 0.0
        if self.mem_probe is not None:
            self.mem_probe.cancel()
            self.mem_probe = None


class PendingLaunch:
    """A task whose slots are reserved while its GPUs become ready."""

    def __init__(
        self,
        task: dict,
        gpus: list[GPU],
        allocation: Allocation,
        needs_gate: dict[int, bool],
    ):
        self.task = task
        self.gpus = gpus
        self.allocation = allocation
        self.needs_gate = needs_gate


class BulkKillGroup:
    """Coordinates parallel async kills/defers for a single bulk IPC request."""

    def __init__(
        self,
        *,
        action: str,
        request_id: str | None,
        client_conn: socket.socket | None,
        queued_ids: list[str] | None = None,
        running_ids: list[str] | None = None,
    ):
        self.action = action
        self.request_id = request_id
        self.client_conn = client_conn
        self.queued_ids: list[str] = list(queued_ids or [])
        self.running_ids: list[str] = list(running_ids or [])
        self.remaining: int = len(self.running_ids)
        self.completed_running: list[str] = []


class PendingKill:
    """An in-flight task-tree termination (defer / kill / timeout)."""

    def __init__(
        self,
        allocation: Allocation,
        *,
        requeue: bool,
        fresh_enqueue_time: bool = False,
        note: str = "",
        request_id: str | None = None,
        request_action: str | None = None,
        retry_eligible: bool = False,
        client_conn: socket.socket | None = None,
        bulk_group: BulkKillGroup | None = None,
    ):
        self.allocation = allocation
        self.requeue = requeue
        self.fresh_enqueue_time = fresh_enqueue_time
        self.note = note
        self.request_id = request_id
        self.request_action = request_action
        self.retry_eligible = retry_eligible
        self.client_conn = client_conn
        self.bulk_group = bulk_group
        now = time.monotonic()
        self.term_deadline = now + KILL_TERM_TIMEOUT
        self.hard_deadline = now + KILL_TERM_TIMEOUT + KILL_HARD_TIMEOUT
        self.killed = False
        pid = allocation.pid or (
            allocation.proc.pid if allocation.proc is not None
            else allocation.task.get("pid")
        )
        self.root_pid = int(pid) if pid else None
        self.known_pids: set[int] = set()
        self.pid_starttimes: dict[int, int | None] = {}
        if self.root_pid is not None and allocation.pid_starttime is not None:
            self.pid_starttimes[self.root_pid] = allocation.pid_starttime


class DrainTracker:
    """Anti-starvation bookkeeping for blocked whole-GPU or large-VRAM tasks.

    Once a ready exclusive or VRAM-constrained task has waited
    ``multi_gpu_drain_sec``, pins the GPUs closest to satisfying it so
    smaller backfill stops landing on them and they drain steadily without
    flapping between ticks.
    """

    def __init__(self, log: logging.Logger):
        self.log = log
        self._blocked_since: dict[str, float] = {}
        self._drain_targets: dict[str, list[int]] = {}

    def clear_task(self, task_id: str) -> None:
        self._blocked_since.pop(task_id, None)
        self._drain_targets.pop(task_id, None)

    def maybe_drain(
        self,
        task: dict,
        gpu_count: int,
        *,
        exclusive: bool,
        vram_mb: int | None = None,
        gpus: dict[int, GPU],
        drain_after: float,
        draining: set[int],
    ) -> None:
        task_id = task.get("id", "?")
        if (not exclusive and vram_mb is None) or drain_after <= 0 or gpu_count <= 0:
            return

        eligible = [
            g for g in gpus.values()
            if vram_mb is None or g.usable_vram_mb is None or g.usable_vram_mb >= vram_mb
        ]
        if len(eligible) < gpu_count:
            return   # can never fit; draining would deadlock the pool
        eligible_ids = {g.index for g in eligible}

        now = time.monotonic()
        blocked_since = self._blocked_since.setdefault(task_id, now)
        if now - blocked_since < drain_after:
            return

        # Keep previously pinned GPUs that still exist, remain capable, and are
        # not already claimed by an earlier starving task.
        pinned = [
            idx for idx in self._drain_targets.get(task_id, [])
            if idx in eligible_ids and idx not in draining
        ]
        if len(pinned) < gpu_count:
            extra_needed = gpu_count - len(pinned)
            candidates = sorted(
                (
                    g for g in eligible
                    if g.index not in draining and g.index not in pinned
                ),
                key=lambda g: (
                    g.reserved_vram_mb if vram_mb is not None else 0,
                    g.running_count,
                    g.index,
                ),
            )[:extra_needed]
            pinned.extend(g.index for g in candidates)
            pinned.sort()

        if not pinned:
            return

        announced = task_id in self._drain_targets
        self._drain_targets[task_id] = pinned
        draining.update(pinned)
        if not announced:
            req_desc = f"{gpu_count} GPU{'s' if gpu_count != 1 else ''}"
            if vram_mb is not None:
                req_desc += f", {format_vram_mb(vram_mb)}"
            kind = "Exclusive" if exclusive else "VRAM-constrained"
            self.log.warning(
                "%s task %s (%s) blocked for %s; draining GPU(s) %s for it "
                "(backfill suspended there).",
                kind,
                task_id,
                req_desc,
                format_duration(now - blocked_since),
                pinned,
            )

    def prune(self, queued_ids: set[str], managed_gpu_ids: set[int]) -> None:
        for task_id in list(self._blocked_since):
            if task_id not in queued_ids:
                del self._blocked_since[task_id]
        for task_id in list(self._drain_targets):
            if task_id not in queued_ids:
                del self._drain_targets[task_id]
            else:
                kept = [idx for idx in self._drain_targets[task_id] if idx in managed_gpu_ids]
                if kept:
                    self._drain_targets[task_id] = kept
                else:
                    del self._drain_targets[task_id]


def find_gpus_for_task(
    gpus: dict[int, GPU],
    gpu_count: int,
    *,
    exclusive: bool,
    vram_mb: int | None = None,
    vram_placement: str = "best-fit",
    exclude: set[int] = frozenset(),
    blocked_gpus: set[int] = frozenset(),
) -> list[GPU] | None:
    """Return a deterministic GPU allocation for a task if one currently fits.

    ``exclude`` holds GPUs draining for a blocked whole-GPU or VRAM task.
    ``blocked_gpus`` holds GPUs still terminating a previous removed-GPU kill.
    ``vram_placement`` controls single-GPU VRAM bin-packing: ``'best-fit'``
    packs onto the tightest-fitting GPU to keep idle cards free for large or
    multi-GPU jobs; ``'spread'`` picks the GPU with the most free VRAM.
    """
    if gpu_count == 0:
        return []
    now = time.monotonic()
    available = [
        g for g in gpus.values()
        if g.cooldown_until <= now
        and g.index not in exclude
        and g.index not in blocked_gpus
    ]
    if gpu_count == 1 and not exclusive:
        if vram_mb is not None:
            candidates = [gpu for gpu in available if gpu.can_fit_vram(vram_mb)]
            if not candidates:
                return None
            if vram_placement == "spread":
                return [
                    max(
                        candidates,
                        key=lambda g: (
                            g.free_vram_mb if g.free_vram_mb is not None else g.free_slot_count,
                            -g.index,
                        ),
                    )
                ]
            return [
                min(
                    candidates,
                    key=lambda g: (
                        g.free_vram_mb if g.free_vram_mb is not None else g.free_slot_count,
                        g.index,
                    ),
                )
            ]

        candidates = [gpu for gpu in available if gpu.can_fit_slot()]
        if not candidates:
            return None
        return [max(candidates, key=lambda g: (g.free_slot_count, -g.index))]

    candidates = [
        gpu for gpu in available
        if gpu.is_idle
        and (vram_mb is None or gpu.usable_vram_mb is None or gpu.usable_vram_mb >= vram_mb)
    ]
    if vram_mb is not None:
        candidates.sort(
            key=lambda g: (
                g.usable_vram_mb if g.usable_vram_mb is not None else 0,
                g.index,
            )
        )
    else:
        candidates.sort(key=lambda g: g.index)
    if len(candidates) < gpu_count:
        return None
    return candidates[:gpu_count]
