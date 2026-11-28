"""
nvidia.py — Unified nvidia-smi telemetry queries and async probes.

Shared between the dispatcher (VRAM readiness gates + per-task telemetry)
and gpu-status (live GPU utilization/memory display).
"""

import logging
import subprocess
import time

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
        """Return ``(finished, free_fraction)``. ``None`` means unavailable (do not gate)."""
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
            return True, (free / total) if total > 0 else None
        except Exception:
            return True, None


class MetricsSampler:
    """Periodic whole-pool nvidia-smi sample attributed to running tasks.

    One polled subprocess at a time, started at most every *metrics_interval*
    seconds and only while at least one started GPU task exists. Parsed
    samples update each allocation's peak-memory / utilization counters; the
    aggregate is written into the task's done/failed JSON as ``"gpu_metrics"``.
    With ``tasks_per_gpu > 1`` co-located tasks share GPU-level numbers.
    """

    def __init__(self, log: logging.Logger):
        self.log = log
        self.proc: subprocess.Popen | None = None
        self.started = 0.0
        self.next_at = 0.0
        self.unavailable = False   # nvidia-smi binary missing: stop trying

    def cancel(self) -> None:
        """Stop any in-flight telemetry probe (used during shutdown)."""
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.kill()
                self.proc.wait(timeout=1.0)
            except Exception:
                pass
        self.proc = None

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
            self._start(now, interval, active)

    def _start(self, now: float, interval: float, active: list) -> None:
        indices = sorted({idx for a in active for idx in a.gpu_indices})
        try:
            self.proc = subprocess.Popen(
                [
                    "nvidia-smi",
                    "--query-gpu=index,utilization.gpu,memory.used",
                    "--format=csv,noheader,nounits",
                    "--id=" + ",".join(str(i) for i in indices),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            self.started = now
            self.next_at = now + max(0.1, interval)
        except FileNotFoundError:
            self.unavailable = True
            self.log.info("nvidia-smi unavailable; per-task GPU telemetry disabled.")
        except OSError as exc:
            # Transient error (e.g. EMFILE/EAGAIN): back off rather than disabling forever.
            self.next_at = now + max(1.0, interval)
            self.log.warning("nvidia-smi telemetry probe failed: %s", exc)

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
        self.proc = None
        if rc != 0 or not (out or "").strip():
            return
        per_gpu = self._parse(out)
        if not per_gpu:
            return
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

    @staticmethod
    def _parse(out: str) -> dict[int, tuple[int | None, int | None]]:
        per_gpu: dict[int, tuple[int | None, int | None]] = {}
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) != 3:
                continue
            idx = parse_int(parts[0])
            if idx is None:
                continue
            per_gpu[idx] = (parse_int(parts[1]), parse_int(parts[2]))
        return per_gpu
