# gpu-scheduler — Reference for Claude

This file documents the GPU scheduler system for fast, accurate interaction by
an AI agent.  Read this before issuing any commands.

---

## Overview

`gpu-scheduler` is a user-space GPU job scheduler that:

1. **Owns** a fixed set of GPU indices (set at `init` time).
2. **Keeps idle GPUs warm** by running a continuous large matmul
   (`warmup.py`) on each idle/between-job GPU.
3. **Dispatches queued bash scripts** by priority/FIFO to GPU *slots*.
   Each GPU has `tasks_per_gpu` slots (default 1); single-GPU tasks are spread
   evenly across GPUs. Multi-GPU tasks request `gpu_count > 1`, wait for that
   many fully idle GPUs, and reserve all slots on those GPUs. CPU tasks
   (`cpu=true`, `gpu_count=0`) follow the same queue/dependency logic without
   reserving a GPU or slot.
4. **Logs** each task's stdout/stderr to `~/.gpu-scheduler/logs/<task_id>.log`.

---

## Installation paths

State defaults to `~/.gpu-scheduler` (override with `GPU_SCHEDULER_HOME`; override DB path with `GPU_SCHEDULER_DB` or `db_path` in `config.json`).

| Path | Purpose |
|---|---|
| `~/.gpu-scheduler/lib/` | Python modules: `common.py`, `dispatcher.py`, `ipc.py`, `migrate.py`, `nvidia.py`, `proc.py`, `scheduler.py`, `store.py`, `tasks.py`, `warmup.py`, `watch.py` |
| `~/.gpu-scheduler/config.json` | GPU indices, warmup size, poll interval, telemetry/drain/DB settings |
| `~/.gpu-scheduler/state.db` | SQLite (WAL) database: `tasks`, `task_deps`, `task_tags`, `task_groups`, `task_attempts`, `task_events` |
| `~/.gpu-scheduler/logs/` | Per-task stdout/stderr logs |
| `~/.gpu-scheduler/exit-codes/` | Per-task exit-code sidecars used for restart recovery |
| `~/.gpu-scheduler/dispatcher.sock` | Owner-only Unix domain socket for live CLI control actions |
| `~/.gpu-scheduler/requests/` | File-based fallback for live-dispatcher task action requests |
| `~/.gpu-scheduler/request-results/` | Short-lived task action request results (fallback IPC) |
| `~/.gpu-scheduler/dispatcher.log` | Rotating dispatcher daemon log (10 MiB × 5) |
| `~/.gpu-scheduler/dispatcher.pid` | Daemon PID (exists only while running) |
| `~/.gpu-scheduler/dispatcher.lock` | Singleton lock held by the live dispatcher |
| `~/.gpu-scheduler/paused` | Exists while dispatching is paused (`gpu-scheduler pause`) |
| `~/.local/bin/gpu-scheduler` | Main daemon CLI |
| `~/.local/bin/gpu-enqueue` | Enqueue a task |
| `~/.local/bin/gpu-delete` | Delete a queued task |
| `~/.local/bin/gpu-status` | Detailed status |

---

## config.json schema

```json
{
  "gpu_indices":         [0, 1, 2],  // GPU indices owned by the scheduler
  "warmup_enabled":      true,       // false = disable idle-GPU warmup matmul entirely
  "warmup_gb":           0.0,        // Warmup target GB; 0 = auto (80% of free GPU VRAM)
  "poll_interval":       1.0,        // seconds between dispatcher loop ticks
  "tasks_per_gpu":       1,          // max concurrent slot tasks per GPU
  "gpu_ready_free_frac": 0.90,       // required free VRAM before warmup or first task
  "gpu_ready_timeout":   30.0,       // max seconds to wait for warmup memory to release
  "metrics_interval":    10.0,       // seconds between nvidia-smi telemetry samples; 0 disables
  "multi_gpu_drain_sec": 600.0,      // blocked exclusive/VRAM task waits this long before GPUs drain; 0 disables
  "db_path":             null,       // optional custom path for state.db (e.g. local SSD if $HOME is NFS)
  "gpu_vram_mb":         {},         // optional {"0": 40960, ...} per-GPU VRAM total override/cap (MiB)
  "vram_headroom_gb":    0.0,        // reserved free VRAM headroom per GPU for --vram bin-packing (GiB)
  "vram_placement":      "best-fit"  // VRAM bin-packing policy: 'best-fit' or 'spread'
}
```

---

## Task JSON / SQLite schema

All task state is stored in `~/.gpu-scheduler/state.db` (`tasks`, `task_deps`,
`task_tags`, `task_groups`, `task_attempts`, `task_events`) and surfaced via
`gpu-status --json` and `gpu-scheduler inspect --json` in this canonical shape:

### Queued / enqueued fields
```json
{
  "id":           "20240527_123456_abc123",
  "name":         "sweep-4",
  "group_id":     "sweep1",
  "tags":         ["resnet", "v21"],
  "max_running":  2,
  "script":       "/absolute/path/to/script.sh",
  "workdir":      "/absolute/working/directory",
  "env":          { "KEY": "val" },
  "priority":     0,
  "enqueue_time": "2024-05-27T12:34:56.789+00:00",
  "depends_on":   ["20240527_123000_parent"],
  "gpu_count":    1,
  "vram_mb":      12288,
  "timeout":      3600.0,
  "max_retries":  3,
  "attempt":      1,
  "array_index":  4
}
```

`timeout` is seconds; omit or `null` for no limit. `vram_mb` is per-GPU VRAM in
MiB (`--vram 12G` -> `12288`). `max_running` is the concurrency cap for the
task's `group_id`. `max_retries` is the maximum number of automatic requeue
attempts; `attempt` is incremented on each auto-retry (and reset on manual
`gpu-scheduler retry`). `array_index` is present only on tasks enqueued via
`gpu-enqueue --array` and is preserved across requeues; the index is also in
the task's `env` as `GPU_SCHEDULER_ARRAY_INDEX` (with `GPU_SCHEDULER_ARRAY_SIZE`).

### Additional fields added when task starts (`running`)
```json
{
  "start_time":    "2024-05-27T12:35:00.000+00:00",
  "gpu_index":     0,
  "gpu_indices":   [0, 1],
  "gpu_count":     2,
  "pid":           12345,
  "pid_starttime": 1135881
}
```

### Additional fields added when task finishes (`done` or `failed`)
```json
{
  "end_time":     "2024-05-27T12:40:00.000+00:00",
  "returncode":   0,
  "failure_note": "optional: reason if script was never started",
  "gpu_metrics":  { "samples": 12, "peak_mem_mib": 2048, "mem_source": "process", "avg_util": 80.5 }
}
```

`gpu-scheduler kill <task_id>` (or `kill --group`/`--tag`) and `gpu-scheduler nuke`
intentionally move killed tasks to `failed` without a `returncode` field.

---

## Task IDs

Format: `YYYYMMDD_HHMMSS_xxxxxx` (UTC date-time + 6 random alphanumeric chars).

All CLI commands accept either the full ID or any unique prefix.

---

## CLI quick reference

### Setup / daemon management

```bash
# First-time setup (run once)
gpu-scheduler init --gpus 0,1,2

# Init with custom warmup size and poll interval
gpu-scheduler init --gpus 0,1 --warmup-gb 10 --poll 0.5

# Init with 4 concurrent tasks per GPU
gpu-scheduler init --gpus 0,1,2 --tasks-per-gpu 4

# Init with warmup disabled
gpu-scheduler init --gpus 0,1 --no-warmup

# Tune the idle-GPU readiness check
gpu-scheduler init --gpus 0,1 --ready-free-frac 0.85 --ready-timeout 45

# Tune whole-GPU anti-starvation draining (duration or 'off')
gpu-scheduler init --gpus 0,1 --drain-after 5m

# Start daemon (background)
gpu-scheduler start

# Start in foreground (for debugging)
gpu-scheduler start --foreground

# Stop daemon
gpu-scheduler stop

# Restart daemon
gpu-scheduler restart

# Show brief status + queue
gpu-scheduler status

# Show full dispatcher log (last 100 lines)
gpu-scheduler logs

# Follow the dispatcher log (like tail -f)
gpu-scheduler logs -f

# Show a task's stdout/stderr log
gpu-scheduler logs <task_id>

# Follow a task log live
gpu-scheduler logs <task_id> -f

# Pause/resume queue dispatching (running tasks unaffected)
gpu-scheduler pause
gpu-scheduler resume
```

### Enqueueing tasks

```bash
# Enqueue a script (workdir = current directory)
TASK_ID=$(gpu-enqueue /path/to/train.sh)
echo $TASK_ID

# Enqueue with explicit workdir
gpu-enqueue train.sh --workdir /data/experiments/run1

# Enqueue with extra env vars
gpu-enqueue eval.sh --env MODEL=/ckpt/best.pt --env BATCH=64

# High-priority task (runs before default-priority tasks)
gpu-enqueue urgent.sh --priority -1

# Low-priority task
gpu-enqueue batch_sweep.sh --priority 10

# Request two GPUs for one task
gpu-enqueue train_ddp.sh --gpus 2

# Reserve a whole GPU for a single-GPU task
gpu-enqueue memory_hungry_train.sh --exclusive

# Run a CPU-only task through the scheduler queue
gpu-enqueue preprocess.sh --cpu

# Run only after another task succeeds
gpu-enqueue eval.sh --after 20240527_123456_abc123

# Kill the task if it runs longer than 2 hours
gpu-enqueue long_train.sh --timeout 2h

# Auto-requeue up to 3 times on nonzero exit or timeout
gpu-enqueue flaky.sh --retries 3

# Combine timeout and retries
gpu-enqueue long_train.sh --timeout 1h30m --retries 2

# Job array: 8 tasks with indices 0..7; {i} in --env values becomes the index
gpu-enqueue sweep.sh --array 8 --env CONFIG=configs/run_{i}.yaml

# Job array over an inclusive index range (2,3,4,5)
gpu-enqueue sweep.sh --array 2-5
```

`--after` accepts full IDs or unique prefixes. Dependencies are stored as full
IDs; missing or ambiguous dependency IDs are rejected at enqueue time. If a
dependency fails or is deleted, queued dependents are cascade-failed.

`--gpus N` stores `gpu_count=N` on the queued task. `N=1` is the default. A
multi-GPU task runs only when `N` managed GPUs are fully idle and then occupies
all slots on those GPUs. `--exclusive` gives a single-GPU task the same
whole-GPU allocation, reserving every slot on its GPU. If the earliest ready
task at a priority cannot fit, later tasks at the same priority may backfill;
lower-priority tasks cannot. Anti-starvation: once a ready whole-GPU task has
been blocked for `multi_gpu_drain_sec` (default 600 s), the GPUs closest to idle
stop accepting backfill and drain so it can launch.

`--array N` enqueues N independent tasks (indices 0..N-1; `--array A-B` is an
inclusive range). Each subtask shares the script, priority, GPU count, timeout,
retries, and dependencies; gets `GPU_SCHEDULER_ARRAY_INDEX` /
`GPU_SCHEDULER_ARRAY_SIZE` in its env; and the literal token `{i}` in `--env`
values is replaced by its index. One task ID is printed per line, FIFO order
matches index order, and `--follow` is not allowed with `--array`.

`--cpu` stores `cpu=true` and `gpu_count=0`. CPU tasks run without stopping
warmup, choosing a GPU, or reserving slots. They still honor priority/FIFO,
dependencies, retries, defer/kill, and normal task logging. Their GPU scheduler
environment values are empty except `GPU_SCHEDULER_GPU_COUNT=0`.

`--timeout DUR` stores `timeout` (seconds) on the task. Duration formats: bare
seconds (`90`), or with unit suffix (`90s`, `15m`, `2h`, `1h30m`, `1.5h`). The
dispatcher kills the process tree when the deadline is reached. On timeout the
task moves to `failed/` and, if `max_retries` allows, is automatically requeued.

`--retries N` stores `max_retries=N`. On each nonzero exit or timeout, the
dispatcher requeues the task (incrementing `attempt`) until the retry budget is
exhausted. The script, workdir, environment, priority, and timeout are preserved.

### Deleting queued tasks

```bash
# Delete a specific task (full ID or unique prefix)
gpu-delete 20240527_123456_abc123

# Delete multiple
gpu-delete <id1> <id2>
```

Note: running tasks cannot be deleted via `gpu-delete`.

### Clearing the queue

```bash
# Remove all pending tasks from the queue (running tasks are unaffected)
gpu-scheduler clear-queue
```

### Retrying, killing, deferring, and reprioritizing tasks

```bash
# Retry a failed task: move it back to queue/ with the same run parameters
gpu-scheduler retry <failed_task_id>

# Defer/preempt a running task: kill it and move it back to queue/
gpu-scheduler defer <running_task_id>
gpu-scheduler preempt <running_task_id>

# Kill a queued/running task: move it to failed/ with no returncode
gpu-scheduler kill <queued_or_running_task_id>

# Change a queued task's priority without changing enqueue_time
gpu-scheduler priority <queued_task_id> -5
gpu-scheduler set-priority <queued_task_id> 10
```

Retry and defer/preempt preserve the task ID, script, workdir, environment,
priority, and dependencies. They clear runtime/result fields and refresh
`enqueue_time` so the task behaves like a fresh queue entry. If the dispatcher
is live, defer/preempt, kill, and priority changes are serialized through
`requests/`. Kill terminates the process tree for running tasks and records a
failed task without a `returncode`.

### Removing a GPU from the managed pool

```bash
# Remove GPU 2: re-enqueue its running task (if any) and stop managing it
gpu-scheduler kill-gpu 2
```

If the dispatcher is running, it handles the kill and re-enqueue atomically
(via SIGHUP) so the task lands back in the queue with its original
`enqueue_time` and dependencies preserved.  If the dispatcher is stopped, the
CLI kills the process and moves the file directly.

### Adding a GPU to the managed pool

```bash
# Start managing GPU 3 (sends SIGHUP if dispatcher is running)
gpu-scheduler add-gpu 3
```

### Usage statistics and waiting on tasks

```bash
# Usage summary over the last 7 days (or custom window / JSON)
gpu-scheduler stats
gpu-scheduler stats --days 30 --json

# Block until task(s) complete (exit 0 all ok, 1 any failed, 124 timeout)
gpu-scheduler wait <id1> <id2> --timeout 2h
```

### Garbage-collecting old history

```bash
# Remove done/failed records older than 30 days plus their logs,
# orphaned logs, and stale temp files
gpu-scheduler gc

# Custom window / preview only
gpu-scheduler gc --days 7
gpu-scheduler gc --days 7 --dry-run
```

Records that are dependency targets of queued or running tasks are never pruned.

### Nuke (emergency stop)

```bash
# Kill all running tasks, clear the queue, and stop the dispatcher.
# Asks for confirmation unless --yes/-y is passed.
gpu-scheduler nuke
gpu-scheduler nuke --yes    # skip the prompt
```

### Status

```bash
# Human-readable status
gpu-status

# Persistent interactive status display with GPU utilization/memory bars
gpu-status --watch

# Show full queue (no truncation)
gpu-status --queue

# Show more history
gpu-status --done 20 --failed 20

# Machine-readable JSON (for scripting)
gpu-status --json
```

`gpu-status` exits 0 if dispatcher is running, 1 if stopped.

`gpu-status --watch` opens a persistent terminal UI. It shows per-managed-GPU
compute utilization and memory bars (color-coded: green=busy, yellow=warmup
running, dim=idle), a utilization sparkline history, and activity label
(busy/warm/idle). Grouped task lists for running, queued, completed, and failed
tasks. Queue, completed, and failed sections show 10 rows by default while
preserving their full counts; `e` expands or collapses the selected section,
and full completed/failed history is loaded in the background only when
expanded. `--queue` starts with the queue expanded, while `--done` and
`--failed` customize the collapsed history limits. Navigation: Up/Down or
`j`/`k` to select; Left/Right to jump sections; PgUp/PgDn to page. Enter or
Space tails the selected task log; Enter or Space again returns. `r` retries a
failed task, `d` defers a running task, `x` kills a queued or running task, `p`
edits a queued task's priority, and `P` toggles pause/resume dispatching. Queue
rows waiting on dependencies are highlighted;
other queued rows are neutral. The log view shows scheduler-provided environment
variables, task-specific env vars, timeout, and retry attempt count. Snapshot
loading and task actions run on background threads so cursor movement stays
instant. `q` or Esc exits.

---

## Environment variables set on each task

| Variable | Value |
|---|---|
| `CUDA_VISIBLE_DEVICES` | Numeric CUDA ordinals in assignment order, empty for CPU tasks |
| `CUDA_DEVICE_ORDER` | `PCI_BUS_ID` for GPU tasks and warmups |
| `GPU_SCHEDULER_TASK_ID` | Full task ID string |
| `GPU_SCHEDULER_GPU_INDEX` | First assigned physical GPU index (legacy alias), empty for CPU tasks |
| `GPU_SCHEDULER_GPU_INDICES` | Comma-separated assigned physical GPU indices, empty for CPU tasks |
| `GPU_SCHEDULER_GPU_COUNT` | Number of assigned GPUs |

Inside a task script, CUDA frameworks see assigned GPUs as local devices
`0..N-1` because `CUDA_VISIBLE_DEVICES` remaps the physical GPU IDs.

---

## Priority system

Lower integer = higher priority = runs first.

- Default: `0`
- High priority: negative integers (e.g. `-1`, `-10`)
- Low priority: positive integers (e.g. `5`, `100`)

Within the same priority tier, tasks run FIFO (ordered by `enqueue_time`).

---

## Warmup behaviour

- Warmup can be disabled entirely by setting `warmup_enabled: false` in
  `config.json` (or `gpu-scheduler init --no-warmup`).
- When **all slots on a GPU are empty**, the dispatcher checks free VRAM
  before starting `warmup.py` with `CUDA_VISIBLE_DEVICES=<ordinal>`.
  It matches CUDA ordinals to physical GPU indices by PCI bus address at
  startup and on config reload. A failed memory check defers warmup and
  the first task until a retry.
- Warmup does **not** run on a GPU that has any running tasks, even if free
  slots remain.
- By default (when `warmup_gb = 0`), `warmup.py` queries currently free VRAM
  via `torch.cuda.mem_get_info` and allocates **80 % of free VRAM**
  split across three `d × d` float16 matrices (A, B, C = A @ B).
  This means the warmup adapts to how much memory other processes are using.
- If `warmup_gb > 0` in config, that fixed GB value is used instead.
- On OOM the warmup retries with progressively smaller matrices (70 %, 60 %,
  50 %, 40 %, 30 % of the original target).
- If the warmup process crashes it restarts after the readiness check.
- When the first task is assigned to a warming GPU, the dispatcher sends
  `SIGTERM` to the warmup process group and waits up to 8 s for it to exit.
  Multi-GPU tasks do this for every selected GPU before launch.
- Before the first task on an idle GPU, the dispatcher can wait until
  `nvidia-smi` reports at least `gpu_ready_free_frac` free VRAM. This check is
  skipped for additional slots on a GPU that already has running tasks.

---

## Signals to the dispatcher

| Signal | Effect |
|---|---|
| `SIGTERM` | Graceful shutdown (stops warmup processes, exits loop; running tasks continue) |
| `SIGINT` | Same as SIGTERM |
| `SIGHUP` | Wake immediately; reload config if `config.json` changed on disk — reloads `poll_interval`, `warmup_gb`, `warmup_enabled`, `tasks_per_gpu`, `metrics_interval`, `multi_gpu_drain_sec`, and `gpu_indices` (adds/removes GPUs live; removed GPUs have their running tasks killed and re-enqueued; increasing `tasks_per_gpu` takes effect immediately, decreasing drains in place) |

Only one dispatcher can run at a time. A lock file prevents concurrent starts,
and startup reattaches live tasks from `running/` before dispatching more work
or starting warmup on their GPUs.

---

## Operational recipes

### Check if a task succeeded

```bash
ls ~/.gpu-scheduler/done/<task_id>.json   # exists → success
ls ~/.gpu-scheduler/failed/<task_id>.json # exists → failure
cat ~/.gpu-scheduler/logs/<task_id>.log   # stdout/stderr
```

### Watch the queue drain

```bash
watch -n 2 gpu-status
```

### Get structured JSON for scripting

```bash
gpu-status --json | jq '.queue | length'   # pending count
gpu-status --json | jq '.running[].id'     # running task IDs
```

### Enqueue many scripts at once

```bash
for cfg in configs/*.yaml; do
    gpu-enqueue run.sh --env CONFIG=$cfg
done
```

### Change warmup size without restarting

```bash
# Edit config atomically, then send SIGHUP to reload
python3 -c "
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / '.gpu-scheduler/lib'))
import common
c = common.load_config()
c['warmup_gb'] = 10.0
common.save_config(c)
common.signal_dispatcher()
"
# Warmup size takes effect when the current warmup process is next restarted.
```

---

## File layout (after install)

```
~/.gpu-scheduler/
├── config.json
├── state.db                ← SQLite (WAL) tasks, deps, attempts, and events
├── dispatcher.log          ← rotated (10 MiB × 5)
├── dispatcher.pid          ← only while running
├── dispatcher.lock         ← held by live dispatcher
├── dispatcher.sock         ← owner-only Unix domain socket IPC
├── paused                  ← exists while dispatching is paused
├── exit-codes/             ← task return-code sidecars for restart recovery
├── lib/
│   ├── common.py
│   ├── dispatcher.py
│   ├── ipc.py
│   ├── migrate.py
│   ├── nvidia.py
│   ├── proc.py
│   ├── scheduler.py
│   ├── store.py
│   ├── tasks.py
│   ├── warmup.py
│   └── watch.py
├── requests/
│   └── <request_id>.json   ← fallback file-based task action request
├── request-results/
│   └── <request_id>.json   ← fallback task action result
└── logs/
    └── <task_id>.log       ← task stdout+stderr
```

---

## Reinstalling / updating

```bash
cd /path/to/gpu_scheduler_repo
bash install.sh          # copies src/ and bin/ again; no state is lost
gpu-scheduler restart    # pick up new dispatcher code
```
