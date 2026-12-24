"""
nvidia.py — Unified nvidia-smi telemetry queries and async probes.

Shared between the dispatcher (VRAM readiness gates + per-task telemetry)
and gpu-status (live GPU utilization/memory display).
"""

import logging
import os
import re
import subprocess
import sys
import time

from proc import proc_ppid_map, process_tree_pids

SMI_PROBE_TIMEOUT = 5.0


def parse_int(value: str) -> int | None:
    """Parse an nvidia-smi integer/float field, returning None for N/A."""
    value = value.strip()
    if not value or value.lower() in {"n/a", "na", "none", "[not supported]", "[n/a]"}:
        return None
    try:
        return int(float(value))
    except ValueError:
        return None


def unknown_gpu_metric(index: int) -> dict:
    return {
        "index": index,
        "gpu_util": None,
        "mem_used": None,
        "mem_total": None,
        "mem_free": None,
    }


def parse_nvidia_smi_gpu_metrics(output: str) -> dict[int, dict]:
    """Parse ``index,utilization.gpu,memory.used,memory.total,memory.free`` CSV."""
    metrics: dict[int, dict] = {}
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 5:
            continue
        index = parse_int(parts[0])
        if index is None:
            continue
        metrics[index] = {
            "index": index,
            "gpu_util": parse_int(parts[1]),
            "mem_used": parse_int(parts[2]),
            "mem_total": parse_int(parts[3]),
            "mem_free": parse_int(parts[4]),
        }
    return metrics


def parse_nvidia_smi_vram_totals(output: str) -> dict[int, int]:
    """Parse ``index,memory.total`` CSV into ``{gpu_index: total_mib}``."""
    totals: dict[int, int] = {}
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 2:
            continue
        idx = parse_int(parts[0])
        total = parse_int(parts[1])
        if idx is not None and total is not None and total > 0:
            totals[idx] = total
    return totals


# Initialize the driver once in a disposable process. Enumerate the full CUDA
# list: a faulted board may be absent, shifting every later ordinal.
CUDA_DEVICE_ORDER = "PCI_BUS_ID"
_CUDA_PROBE = """
import ctypes as ct
import sys

cuda = ct.CDLL("libcuda.so.1")
count = ct.c_int()
if cuda.cuInit(0) or cuda.cuDeviceGetCount(ct.byref(count)):
    sys.exit(1)
for ordinal in range(count.value):
    device = ct.c_int()
    bus = ct.create_string_buffer(64)
    if cuda.cuDeviceGet(ct.byref(device), ordinal):
        continue
    if cuda.cuDeviceGetPCIBusId(bus, len(bus), device):
        continue
    print(ordinal, bus.value.decode("ascii"), sep=",")
"""


def _pci_devices(output: str) -> dict[int, str]:
    """Normalize 4/8-digit PCI domains and discard ambiguous identities."""
    devices = {}
    seen_indices = set()
    seen_buses = set()
    duplicate_buses = set()
    for line in output.splitlines():
        index, _, address = line.partition(",")
        if not index.strip().isdecimal():
            continue
        idx = int(index)
        match = re.fullmatch(r"([0-9a-f]{4}|[0-9a-f]{8})(:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7])",
                             address.strip().lower())
        if not match:
            continue
        bus = f"{int(match[1], 16):04x}{match[2]}"
        if bus in seen_buses:
            duplicate_buses.add(bus)
        seen_buses.add(bus)
        if idx in seen_indices:
            devices.pop(idx, None)
        else:
            devices[idx] = bus
            seen_indices.add(idx)
    return {idx: bus for idx, bus in devices.items() if bus not in duplicate_buses}


def resolve_gpu_ordinals(indices: list[int], log: logging.Logger) -> dict[int, int]:
    """Join physical nvidia-smi indices to numeric CUDA ordinals by PCI address."""
    if not indices:
        return {}
    env = os.environ.copy()
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env["CUDA_DEVICE_ORDER"] = CUDA_DEVICE_ORDER
    try:
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,pci.bus_id", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=SMI_PROBE_TIMEOUT, check=True,
        )
        probe = subprocess.run(
            [sys.executable, "-c", _CUDA_PROBE], env=env, capture_output=True,
            text=True, timeout=SMI_PROBE_TIMEOUT, check=True,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        log.error("Cannot map CUDA ordinals, GPU dispatch disabled: %s", exc)
        return {}

    physical = _pci_devices(smi.stdout)
    ordinals = {bus: ordinal for ordinal, bus in _pci_devices(probe.stdout).items()}
    mapping = {}
    for idx in indices:
        bus = physical.get(idx)
        if bus not in ordinals:
            log.error("GPU %d: no unique CUDA device for PCI address %s, skipping.", idx, bus)
            continue
        mapping[idx] = ordinals[bus]
        log.info("GPU %d (%s): CUDA ordinal %d.", idx, bus, mapping[idx])
    return mapping


def query_gpu_vram_totals(gpu_indices: list[int], timeout: float = 2.0) -> dict[int, int]:
    """Synchronously query total VRAM (MiB) for *gpu_indices*."""
    if not gpu_indices:
        return {}
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.total",
                "--format=csv,noheader,nounits",
                "--id=" + ",".join(str(idx) for idx in gpu_indices),
            ],
            capture_output=True,
            text=True,
            timeout=max(0.2, timeout),
        )
    except (OSError, subprocess.TimeoutExpired):
        return {}
    if out.returncode != 0:
        return {}
    parsed = parse_nvidia_smi_vram_totals(out.stdout)
    return {idx: parsed[idx] for idx in gpu_indices if idx in parsed}


def parse_nvidia_smi_gpu_uuid_metrics(
    output: str,
) -> tuple[dict[int, tuple[int | None, int | None]], dict[str, int]]:
    """Parse GPU utilization/memory CSV (with or without UUID column).

    Accepts both:
      - 4 columns: ``index,uuid,utilization.gpu,memory.used``
      - 3 columns: ``index,utilization.gpu,memory.used`` (legacy fallback)
    Returns ``(per_gpu, uuid_to_index)``.
    """
    per_gpu: dict[int, tuple[int | None, int | None]] = {}
    uuid_to_index: dict[str, int] = {}
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 4:
            idx = parse_int(parts[0])
            if idx is None:
                continue
            uuid = parts[1]
            if uuid:
                uuid_to_index[uuid] = idx
            per_gpu[idx] = (parse_int(parts[2]), parse_int(parts[3]))
        elif len(parts) == 3:
            idx = parse_int(parts[0])
            if idx is None:
                continue
            per_gpu[idx] = (parse_int(parts[1]), parse_int(parts[2]))
    return per_gpu, uuid_to_index


def parse_nvidia_smi_compute_apps(
    output: str,
    uuid_to_index: dict[str, int],
) -> list[tuple[int, int, int]]:
    """Parse ``pid,gpu_uuid,used_memory`` CSV into ``[(pid, gpu_index, mem_mib), ...]``."""
    entries: list[tuple[int, int, int]] = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 3:
            continue
        pid = parse_int(parts[0])
        gpu_ref = parts[1]
        mem = parse_int(parts[2])
        if pid is None or mem is None or mem < 0:
            continue
        gpu_idx = uuid_to_index.get(gpu_ref)
        if gpu_idx is None:
            gpu_idx = parse_int(gpu_ref)
        if gpu_idx is None:
            continue
        entries.append((pid, gpu_idx, mem))
    return entries


def attribute_compute_apps_to_allocations(
    entries: list[tuple[int, int, int]],
    allocations: list,
    *,
    ppid_map: dict[int, int] | None = None,
) -> dict[str, int]:
    """Map per-process compute-app VRAM samples onto task process trees.

    Returns ``{task_id: peak_gpu_vram_mib}`` for allocations with observed GPU
    process memory (max across assigned GPUs when multi-GPU, summing multiple
    child processes on the same GPU).
    """
    if not entries or not allocations:
        return {}
    if ppid_map is None:
        ppid_map = proc_ppid_map()

    by_pid: dict[int, list[tuple[int, int]]] = {}
    for pid, gpu_idx, mem_mib in entries:
        by_pid.setdefault(pid, []).append((gpu_idx, mem_mib))

    result: dict[str, int] = {}
    for allocation in allocations:
        root_pid = allocation.pid or (
            allocation.proc.pid if allocation.proc is not None
            else allocation.task.get("pid")
        )
        if not root_pid:
            continue
        tree = process_tree_pids(int(root_pid), ppid_map=ppid_map)
        allowed_gpus = set(allocation.gpu_indices)
        per_gpu_sum: dict[int, int] = {}
        for pid in tree:
            for gpu_idx, mem_mib in by_pid.get(pid, ()):
                if not allowed_gpus or gpu_idx in allowed_gpus:
                    per_gpu_sum[gpu_idx] = per_gpu_sum.get(gpu_idx, 0) + mem_mib
        if per_gpu_sum:
            task_id = allocation.task.get("id")
            if task_id:
                result[task_id] = max(per_gpu_sum.values())
    return result


def query_gpu_metrics(gpu_indices: list[int], timeout: float = 1.0) -> dict[int, dict]:
    """Synchronously query utilization and memory for *gpu_indices*."""
    metrics = {idx: unknown_gpu_metric(idx) for idx in gpu_indices}
    if not gpu_indices:
        return metrics

    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,utilization.gpu,memory.used,memory.total,memory.free",
                "--format=csv,noheader,nounits",
                "--id=" + ",".join(str(idx) for idx in gpu_indices),
            ],
            capture_output=True,
            text=True,
            timeout=max(0.1, timeout),
        )
    except (OSError, subprocess.TimeoutExpired):
        return metrics

    if out.returncode != 0:
        return metrics

    parsed = parse_nvidia_smi_gpu_metrics(out.stdout)
    for idx in gpu_indices:
        if idx in parsed:
            metrics[idx] = parsed[idx]
    return metrics


class AsyncSmiProbe:
    """One polled nvidia-smi free-memory query for a single GPU."""

    def __init__(self, index: int):
        self.index = index
        self.started = time.monotonic()
        try:
            self.proc: subprocess.Popen | None = subprocess.Popen(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.free,memory.total",
                    "--format=csv,noheader,nounits",
                    "--id=" + str(index),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )
        except OSError:
            self.proc = None

    def cancel(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.kill()
                self.proc.wait(timeout=1.0)
            except Exception:
                pass
        self.proc = None

    def result(self) -> tuple[bool, float | None]:
        """Return ``(finished, free_fraction)``. ``None`` means unavailable."""
        if self.proc is None:
            return True, None
        if self.proc.poll() is None:
            if time.monotonic() - self.started > SMI_PROBE_TIMEOUT:
                self.cancel()
                return True, None
            return False, None
        try:
            out, _ = self.proc.communicate(timeout=1)
        except Exception:
            return True, None
        if self.proc.returncode != 0 or not (out or "").strip():
            return True, None
        try:
            free_s, total_s = out.strip().splitlines()[0].split(",")
            free, total = float(free_s), float(total_s)
            return True, (free / total) if 0 <= free <= total and total > 0 else None
        except Exception:
            return True, None


class MetricsSampler:
    """Periodic whole-pool + per-process nvidia-smi telemetry attributed to running tasks.

    Runs one non-blocking subprocess at a time:
      1. ``--query-gpu=index,uuid,utilization.gpu,memory.used`` (updates GPU util & GPU mem)
      2. ``--query-compute-apps=pid,gpu_uuid,used_memory`` (when UUIDs are present,
         attributes exact per-task process-tree VRAM so co-located/VRAM-packed tasks
         report accurate individual peak VRAM instead of shared GPU totals).
    """

    def __init__(self, log: logging.Logger):
        self.log = log
        self.proc: subprocess.Popen | None = None
        self.phase: str | None = None   # "gpu" or "apps"
        self.uuid_to_index: dict[str, int] = {}
        self.started = 0.0
        self.next_at = 0.0
        self.unavailable = False        # nvidia-smi binary missing: stop trying
        self.apps_supported = True      # disabled if --query-compute-apps fails

    def cancel(self) -> None:
        """Stop any in-flight telemetry probe (used during shutdown)."""
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.kill()
                self.proc.wait(timeout=1.0)
            except Exception:
                pass
        self.proc = None
        self.phase = None

    def tick(self, now: float, interval: float, allocations) -> None:
        if self.unavailable or interval <= 0:
            return
        active = [
            a for a in allocations
            if not a.pending and not a.killing and a.gpu_indices
        ]
        if self.proc is not None:
            self._collect(now, active)
        elif active and now >= self.next_at:
            self._start_gpu_probe(now, interval, active)

    def _start_gpu_probe(self, now: float, interval: float, active: list) -> None:
        indices = sorted({idx for a in active for idx in a.gpu_indices})
        try:
            self.proc = subprocess.Popen(
                [
                    "nvidia-smi",
                    "--query-gpu=index,uuid,utilization.gpu,memory.used",
                    "--format=csv,noheader,nounits",
                    "--id=" + ",".join(str(i) for i in indices),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            self.phase = "gpu"
            self.started = now
            self.next_at = now + max(0.1, interval)
        except FileNotFoundError:
            self.unavailable = True
            self.log.info("nvidia-smi unavailable; per-task GPU telemetry disabled.")
        except OSError as exc:
            # Transient error (e.g. EMFILE/EAGAIN): back off rather than disabling forever.
            self.next_at = now + max(1.0, interval)
            self.log.warning("nvidia-smi telemetry probe failed: %s", exc)

    def _start_apps_probe(self, now: float) -> None:
        try:
            self.proc = subprocess.Popen(
                [
                    "nvidia-smi",
                    "--query-compute-apps=pid,gpu_uuid,used_memory",
                    "--format=csv,noheader,nounits",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            self.phase = "apps"
            self.started = now
        except OSError:
            self.proc = None
            self.phase = None

    def _collect(self, now: float, active: list) -> None:
        if self.proc.poll() is None:
            if now - self.started > SMI_PROBE_TIMEOUT:
                self.cancel()
            return
        try:
            out, _ = self.proc.communicate(timeout=1)
            rc = self.proc.returncode
        except Exception:
            out, rc = "", -1
        phase = self.phase
        self.proc = None
        self.phase = None

        if phase == "gpu":
            if rc != 0 or not (out or "").strip():
                return
            per_gpu, uuid_to_index = parse_nvidia_smi_gpu_uuid_metrics(out)
            if not per_gpu:
                return
            if uuid_to_index:
                self.uuid_to_index.update(uuid_to_index)
            for allocation in active:
                utils = [
                    per_gpu[i][0] for i in allocation.gpu_indices
                    if i in per_gpu and per_gpu[i][0] is not None
                ]
                mems = [
                    per_gpu[i][1] for i in allocation.gpu_indices
                    if i in per_gpu and per_gpu[i][1] is not None
                ]
                if not utils and not mems:
                    continue
                allocation.metric_samples += 1
                if utils:
                    allocation.metric_util_sum += sum(utils) / len(utils)
                    allocation.metric_util_samples += 1
                if mems:
                    allocation.metric_peak_mem = max(allocation.metric_peak_mem, max(mems))
            if self.apps_supported and uuid_to_index and active:
                self._start_apps_probe(now)
        elif phase == "apps":
            if rc != 0:
                self.apps_supported = False
                return
            if not (out or "").strip() or not active:
                return
            entries = parse_nvidia_smi_compute_apps(out, self.uuid_to_index)
            if not entries:
                return
            attributed = attribute_compute_apps_to_allocations(entries, active)
            for allocation in active:
                tid = allocation.task.get("id")
                if tid in attributed:
                    allocation.metric_proc_samples += 1
                    allocation.metric_peak_proc_mem = max(
                        allocation.metric_peak_proc_mem, attributed[tid]
                    )

    @staticmethod
    def _parse(out: str) -> dict[int, tuple[int | None, int | None]]:
        per_gpu, _ = parse_nvidia_smi_gpu_uuid_metrics(out)
        return per_gpu
