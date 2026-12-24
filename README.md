# gpu-scheduler

`gpu-scheduler` is a user-space GPU job scheduler for a single Unix user on a
multi-GPU machine. It keeps configured GPUs warm when idle, runs queued Bash
scripts with `CUDA_VISIBLE_DEVICES` pinned to assigned GPU(s), and records task
state, per-attempt history, and lifecycle events in a local SQLite (WAL)
database under `~/.gpu-scheduler/state.db`.

The scheduler is intentionally small: zero third-party daemon dependencies, no
root service, no cluster manager. It is useful when you have a workstation or
shared box where you want FIFO GPU job dispatch, predictable GPU assignment,
task logs, lightweight dependencies, and safe recovery across dispatcher
restarts.

## Features

- FIFO queueing within integer priority buckets.
- Configurable GPU pool and `tasks_per_gpu` slot count.
- **VRAM-aware bin-packing** (`--vram 12G`, `--vram 8192M`): dynamically packs
  multiple tasks onto a GPU based on free VRAM (best-fit or spread placement,
  configurable headroom, heterogeneous GPU support, and VRAM anti-starvation
  draining).
- **Per-process GPU VRAM telemetry** via `nvidia-smi --query-compute-apps` so
  co-located tasks record individual process-tree peak VRAM.
- Per-task GPU counts, with `--exclusive` whole-GPU allocation when needed.
- CPU-only tasks that share the same priority/dependency queue without taking a
  GPU slot.
- Per-task working directory, environment variables, and stdout/stderr logs.
- **Job names, tags, groups, and concurrency caps**: `--name`, `--tag`,
  `--group`, `--max-running N`, `--after-group`, `groups`/`group-limit`, and
  bulk `kill`/`defer`/`retry`/`priority`/`wait`/`gpu-delete` by `--group` or
  `--tag`.
- Dependency support with `gpu-enqueue --after` and `--after-group`.
- Job arrays (`gpu-enqueue --array N`) for parameter sweeps: one command fans
  out into indexed tasks in a shared group with `GPU_SCHEDULER_ARRAY_INDEX` set.
- Per-task wall-clock timeouts (`--timeout`) that kill a task if it runs too long.
- Per-task auto-retry (`--retries N`) that requeues on nonzero exit or timeout.
- Anti-starvation draining: a blocked whole-GPU or large-VRAM task reserves GPUs
  and suspends same-priority backfill on them until it can launch
  (`multi_gpu_drain_sec`).
- History garbage collection (`gpu-scheduler gc`) for old task records and logs.
- Queue pause/resume to stop dispatching without affecting running tasks.
- Idle GPU warmup using a PyTorch matmul loop (can be disabled with `--no-warmup`).
- Optional VRAM readiness checks before dispatching the first task to an idle GPU.
- Live GPU add/remove via config reload; removed GPUs have running tasks killed
  and requeued.
- Failed-task retry, running-task defer/preempt, queued/running task kill, and
  queued-task priority edits (single-task or bulk by `--group`/`--tag`).
- Durable task state across dispatcher restarts.
- Non-blocking dispatcher event loop: enqueue/delete/kill operations wake the
  dispatcher immediately without waiting for the next poll tick.
- Singleton dispatcher lock to prevent double scheduling.
- Human-readable and JSON status output.
- Interactive `gpu-status --watch` view with per-GPU utilization bars, sparkline
  history, activity labels (busy/warm/idle), and selectable task log tailing.

## Requirements

- Linux (recommended — `/proc` is used for process-tree termination, zombie detection, and PID-reuse verification) or another Unix-like system with Bash and Python 3.10+.
- NVIDIA GPUs if you want real GPU scheduling.
- GPU dispatch requires `nvidia-smi` and the CUDA driver (`libcuda.so.1`).
  On startup and config reload, a separate process enumerates CUDA devices.
  The dispatcher matches PCI bus addresses against physical indices from
  `nvidia-smi`. It logs and skips missing or ambiguous matches. Running tasks
  continue through a failed probe. CPU tasks need neither tool.
- PyTorch with CUDA support for warmup. If PyTorch or CUDA is unavailable, the
  warmup worker parks itself and task dispatch still works.

The scheduler does not install Python packages. It uses the standard library for
the daemon and CLIs; only `warmup.py` imports PyTorch at runtime.

## Installation

Clone the repo and run the installer:

```bash
git clone git@github.com:D-Diaa/gpu_scheduler.git
cd gpu_scheduler
bash install.sh
```

The installer copies:

- Python library files (`src/*.py`) to `~/.gpu-scheduler/lib/`
- CLI scripts to `~/.local/bin/`
- scheduler state directories to `~/.gpu-scheduler/`

You can also install via `pip` (`pip install .` or `pip install -e .`), and
override the state directory location with `GPU_SCHEDULER_HOME=/custom/path`.

Make sure `~/.local/bin` is on your `PATH`:

```bash
export PATH="$HOME/.local/bin:$PATH"
```

## Quick Start

Initialize the scheduler with the GPUs it should manage:

```bash
gpu-scheduler init --gpus 0,1,2
```

Start the dispatcher:

```bash
gpu-scheduler start
```

Create a task script:

```bash
cat > train.sh <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
python train.py
EOF
chmod +x train.sh
```

Enqueue it:

```bash
gpu-enqueue ./train.sh
```

Check status:

```bash
gpu-status
gpu-status --watch
gpu-status --json
```

View logs:

```bash
gpu-scheduler logs
gpu-scheduler logs <task_id>
```

Stop the dispatcher:

```bash
gpu-scheduler stop
```

Running tasks are left alive on graceful dispatcher shutdown. On the next start,
the dispatcher reattaches live tasks from `running/` before dispatching more
work.

## Commands

### `gpu-scheduler`

Daemon and pool management:

```bash
gpu-scheduler init --gpus 0,1,2
gpu-scheduler init --gpus 0,1 --warmup-gb 10 --poll 0.5
gpu-scheduler init --gpus 0,1,2 --tasks-per-gpu 4
gpu-scheduler init --gpus 0,1 --ready-free-frac 0.85 --ready-timeout 45
gpu-scheduler init --gpus 0,1 --no-warmup
gpu-scheduler init --gpus 0,1 --metrics-interval 10 # GPU telemetry sampling (0 disables)
gpu-scheduler init --gpus 0,1 --drain-after 5m      # exclusive/VRAM anti-starvation ('off' disables)
gpu-scheduler init --gpus 0,1 --vram-headroom 2 --vram-placement best-fit  # VRAM bin-packing options
gpu-scheduler init --gpus 0,1 --db-path /local/ssd/gpu_sched.db  # custom state.db path (e.g. if $HOME is NFS)

gpu-scheduler start
gpu-scheduler start --foreground
gpu-scheduler stop
gpu-scheduler restart
gpu-scheduler status
gpu-scheduler inspect <task_id>         # metadata, per-attempt history, and event log
gpu-scheduler inspect <task_id> --json  # machine-readable task history
gpu-scheduler groups [--json]           # list task groups, state counts, caps, and tags
gpu-scheduler group-limit <group> <N|off>  # adjust a group's max_running cap live
gpu-scheduler migrate --dry-run         # preview v1 JSON -> v2 SQLite migration

gpu-scheduler logs
gpu-scheduler logs <task_id>
gpu-scheduler logs <task_id> -f      # follow (like tail -f)
gpu-scheduler logs -f                 # follow dispatcher log

gpu-scheduler pause                   # stop draining the queue
gpu-scheduler resume                  # resume draining the queue

gpu-scheduler clear-queue
gpu-scheduler retry <failed_task_id>                  # or: retry --group G / --tag T
gpu-scheduler defer <running_task_id>                 # or: defer --group G / --tag T
gpu-scheduler preempt <running_task_id>
gpu-scheduler kill <queued_or_running_task_id>        # or: kill --group G / --tag T
gpu-scheduler priority <queued_task_id> -5            # or: priority --group G -5 / --tag T -5
gpu-scheduler kill-gpu 2
gpu-scheduler add-gpu 3
gpu-scheduler stats                   # usage stats over the last 7 days
gpu-scheduler stats --days 30 --json  # machine-readable usage stats
gpu-scheduler wait <id1> <id2> --timeout 2h           # or: wait --group G / --tag T
gpu-scheduler gc                      # prune done/failed history older than 30 days
gpu-scheduler gc --days 7 --dry-run   # preview what a 7-day prune would remove
gpu-scheduler nuke
gpu-scheduler nuke --yes
```

`inspect` prints full task metadata, dependencies, a per-attempt execution
table (GPU assignment, duration, return code, peak VRAM, average utilization),
and a chronological lifecycle event timeline (`enqueued`, `started`,
`auto_retried`, `deferred`, `killed`, `done`, etc.).

`migrate` imports legacy v1 JSON directories (`queue/`, `running/`, `done/`,
`failed/`) into `state.db` and archives them to `legacy-json-backup/`. This
also runs automatically on first v2 access when legacy JSON state is present.

`retry` moves a task from `failed/` back to `queue/` with the same script,
workdir, environment, priority, `array_index`, and dependencies. Runtime fields
such as PID, GPU, return code, retry attempt count, and failure notes are
cleared, and `enqueue_time` is refreshed.

`defer` and `preempt` are aliases. They kill a running task and put the same
task ID back in `queue/` with its run parameters preserved and a fresh
`enqueue_time`, so queued peers at the same priority can run first.

`kill` moves a queued or running task to `failed/` without writing a
`returncode`. For running tasks, the scheduler terminates the task process tree
before recording the failure.

`priority` changes the priority of a task still in `queue/` without changing
its FIFO timestamp. Lower integers run first.

`kill-gpu` removes a GPU from the managed pool. If a task is running there, it
is killed and requeued with its original priority, enqueue time, environment,
and dependencies preserved.

`pause` stops the queue from draining. Running tasks and warmup continue
unaffected. `resume` restarts dispatch. Both commands are also available as the
`P` key in `gpu-status --watch`.

`stats` summarizes `done/` and `failed/` history over the last `--days` days
(default 7), reporting success rate, GPU-hours, queue-wait/runtime
distributions, GPU-time weighted utilization, and per-GPU/per-day/per-script
breakdowns.

`wait` blocks until all specified tasks finish. It exits `0` only if every task
succeeded, `1` if any failed or disappeared, and `124` if `--timeout` expires.

`gc` prunes `done/` and `failed/` records older than `--days` (default 30),
along with their task logs and exit-code sidecars, orphaned logs whose task
record is gone, and stale temp files from crashed writers. Records that are
still dependency targets of queued or running tasks are never pruned.
`--dry-run` reports without deleting.

`nuke` is the emergency path: stop the dispatcher, kill running tasks and
warmups, move killed tasks to `failed/`, and clear the pending queue.

### `gpu-enqueue`

Add a Bash script to the queue:

```bash
gpu-enqueue ./train.sh
gpu-enqueue ./train.sh --workdir /data/experiment-a --name resnet-base
gpu-enqueue ./eval.sh --env MODEL=/ckpt/best.pt --env BATCH=64
gpu-enqueue ./urgent.sh --priority -1
gpu-enqueue ./sweep.sh --priority 10
gpu-enqueue ./train_ddp.sh --gpus 2
gpu-enqueue ./small_eval.sh --vram 12G          # bin-pack by VRAM (e.g. 12G, 12.5GiB, 8192M)
gpu-enqueue ./memory_hungry_train.sh --exclusive
gpu-enqueue ./preprocess.sh --cpu
gpu-enqueue ./eval.sh --after <task_id>
gpu-enqueue ./aggregate.sh --after-group sweep1 # wait for every task in group sweep1
gpu-enqueue ./long_train.sh --timeout 2h
gpu-enqueue ./flaky.sh --retries 3
gpu-enqueue ./long_train.sh --timeout 1h30m --retries 2
gpu-enqueue ./train.sh --follow
gpu-enqueue ./sweep.sh --array 8 --group sweep1 --max-running 2 --tag resnet,v21 --name "run-{i}" --env CONFIG=configs/run_{i}.yaml
gpu-enqueue ./sweep.sh --array 2-5      # indices 2,3,4,5 (auto-generates group ID)
```

Lower priority numbers run first. Within the same priority, tasks run FIFO by
`enqueue_time`. `--gpus N` requests multiple GPUs for one task. A multi-GPU task
waits for `N` fully idle managed GPUs, reserves every slot on those GPUs, and
runs with a comma-separated `CUDA_VISIBLE_DEVICES` value. `--exclusive` gives a
single-GPU task the same whole-GPU guarantee; it reserves every slot on its GPU
when `tasks_per_gpu` is greater than one. `--vram SIZE` enables VRAM-aware
bin-packing (`best-fit` by default, or `spread`), allowing multiple VRAM-tagged
tasks to share a GPU up to its usable VRAM capacity (`total - vram_headroom_gb`)
and supporting heterogeneous GPU pools. If an earlier task at the same priority
cannot fit yet, later same-priority tasks may backfill; lower priority tasks do
not jump it. Once a blocked whole-GPU or VRAM-constrained task has waited
`multi_gpu_drain_sec` (default 10 minutes), the GPUs it needs are pinned, stop
accepting backfill, and drain until the task can launch.

`--follow` (`-f`) stays attached after enqueueing, streaming the task's log to
stdout until it finishes and exiting with the task's return code (status lines go
to stderr; Ctrl-C detaches with exit code 130 while leaving the task running).
Not compatible with `--array`.

`--array N` enqueues a job array: `N` independent tasks with indices `0..N-1`
(or `--array A-B` for an inclusive range). Each task carries the same script,
priority, GPU count, VRAM request, timeout, retries, tags, and dependencies; its
environment gets `GPU_SCHEDULER_ARRAY_INDEX` and `GPU_SCHEDULER_ARRAY_SIZE`, and
the literal token `{i}` in `--env` and `--name` values is replaced by the task's
index. An array automatically gets a shared `group_id` (or uses `--group`). One
task ID is printed per line, and array siblings dispatch in index order.

`--max-running N` caps how many tasks in the same `--group` (or `--array`) can
run concurrently. A group at its cap yields cleanly so other groups and
lower-priority tasks are never starved.

`--cpu` runs the task through the same dispatcher queue without reserving a GPU
or GPU slot. CPU tasks still honor priority, FIFO order, dependencies, retries,
defer/kill actions, and task logs. They run with `CUDA_VISIBLE_DEVICES`,
`GPU_SCHEDULER_GPU_INDEX`, and `GPU_SCHEDULER_GPU_INDICES` set to empty strings,
and `GPU_SCHEDULER_GPU_COUNT=0`.

`--timeout DUR` kills the task if it runs longer than `DUR`. Duration formats:
`90` (seconds), `90s`, `15m`, `2h`, `1h30m`, `1h 30m`. On timeout the task is
marked failed, and if `--retries` is set the attempt count is still incremented.

`--retries N` automatically requeues the task (up to `N` times) if it exits
nonzero or is killed by a timeout. Each retry preserves the script, workdir,
environment, `array_index`, and timeout, appending new output to the task log
with an attempt banner; the `attempt` field tracks how many retries have
occurred.

`--after` accepts full IDs or unique prefixes; `--after-group` depends on every
task currently in the referenced group(s). Dependencies are stored as full
task IDs. If any dependency fails or is deleted, queued dependents are
cascade-failed.

Scheduler-managed variables cannot be overridden through `--env`:

- `CUDA_VISIBLE_DEVICES`
- `GPU_SCHEDULER_*`

### `gpu-delete`

Delete pending tasks (by task ID, `--group`, or `--tag`):

```bash
gpu-delete <task_id_or_unique_prefix>
gpu-delete <id1> <id2>
gpu-delete --group sweep1
gpu-delete --tag eval
```

Only queued tasks can be deleted. Running tasks are not stopped by
`gpu-delete`; use `gpu-scheduler kill <task_id>` (or `kill --group`/`--tag`) to
stop queued or running tasks and mark them failed. Deleting a queued task
cascade-fails queued dependents.

### `gpu-status`

Inspect current state:

```bash
gpu-status
gpu-status --watch
gpu-status --queue
gpu-status --done 20 --failed 20
gpu-status --state failed --script train.sh --since 24h
gpu-status --group sweep1
gpu-status --tag resnet --json
gpu-status --json          # done/failed bounded to 100 most recent (+ exact counts)
gpu-status --json --all    # full un-truncated history
```

`gpu-status --watch` opens a persistent terminal UI. It shows compute and memory
bars for each managed GPU (color-coded by activity: green=busy, yellow=warm/idle
warmup running, dim=idle), a per-GPU utilization sparkline history, scheduler
slot usage, and grouped task lists for running, queued, completed, and failed
tasks. Queue, completed, and failed sections show 10 tasks by default while
retaining their full counts; press `e` on a task to expand or collapse its
section (`--queue` starts with the queue expanded, and `--done`/`--failed`
customize the collapsed history limits). Use Up/Down or `j`/`k` to move,
Left/Right to jump between sections,
Enter or Space to tail the selected task log, Enter or Space again to return,
`r` to retry a selected failed task, `d` to defer a selected running task,
`x` to kill a selected queued or running task, `p` to edit a selected queued
task's priority, `P` to toggle pause/resume dispatching, and `q` or Esc to
quit. Queue rows waiting on dependencies are highlighted; other queued rows are
left neutral. The log view supports `Up`/`Down`/`j`/`k`/`PgUp`/`PgDn`/`Home`/`End`
scrolling and shows scheduler-provided environment, task-specific env vars,
timeout, and retry attempt count.

The JSON output is intended for scripting; `done` and `failed` are bounded to
the 100 most recent records by default (with exact totals under `counts`), or
pass `--all` / `--done N` / `--failed N`.

## Runtime Environment

Each task runs as:

```bash
bash /absolute/path/to/script.sh
```

The dispatcher sets:

| Variable | Meaning |
|---|---|
| `CUDA_VISIBLE_DEVICES` | Comma-separated numeric CUDA ordinals in assignment order, or empty for `--cpu` |
| `CUDA_DEVICE_ORDER` | `PCI_BUS_ID` for GPU tasks, matching discovery and warmups |
| `GPU_SCHEDULER_TASK_ID` | Full scheduler task ID |
| `GPU_SCHEDULER_GPU_INDEX` | First assigned physical GPU index, kept for compatibility, or empty for `--cpu` |
| `GPU_SCHEDULER_GPU_INDICES` | Comma-separated assigned physical GPU indices, or empty for `--cpu` |
| `GPU_SCHEDULER_GPU_COUNT` | Number of assigned GPUs |
| `GPU_SCHEDULER_GROUP_ID` | Group ID when `--group` or `--array` is set |
| `GPU_SCHEDULER_TASK_NAME` | Display name when `--name` is set |
| `GPU_SCHEDULER_VRAM_MB` | Requested per-GPU VRAM in MiB when `--vram` is set |

Inside CUDA frameworks, assigned GPUs are usually visible as local devices
`0..N-1` because `CUDA_VISIBLE_DEVICES` remaps the selected physical GPUs.
For example, if CUDA skips a failed board at index 6, physical GPU 7 may
have CUDA ordinal 6. In this case the scheduler sets `CUDA_VISIBLE_DEVICES=6`
and `GPU_SCHEDULER_GPU_INDICES=7`. Use the latter for physical NVML queries.
Libraries that use CUDA ordinals directly as NVML indices can report metadata
for a different board. Keep both CUDA environment variables intact in task scripts.
Restart the dispatcher or reload a changed config after device topology changes.

## Configuration

The config lives at `~/.gpu-scheduler/config.json`:

```json
{
  "gpu_indices": [0, 1, 2],
  "warmup_enabled": true,
  "warmup_gb": 0.0,
  "poll_interval": 1.0,
  "tasks_per_gpu": 1,
  "gpu_ready_free_frac": 0.9,
  "gpu_ready_timeout": 30.0,
  "metrics_interval": 10.0,
  "multi_gpu_drain_sec": 600.0,
  "db_path": null
}
```

Fields:

| Field | Description |
|---|---|
| `gpu_indices` | Physical GPU indices owned by the scheduler |
| `warmup_enabled` | `true` (default) to run the idle-GPU matmul warmup; `false` to disable it |
| `warmup_gb` | Fixed warmup allocation target in GB; `0` means 80% of free VRAM |
| `poll_interval` | Dispatcher loop sleep in seconds |
| `tasks_per_gpu` | Number of concurrent task slots per GPU |
| `gpu_ready_free_frac` | Required free VRAM fraction before warmup or the first task on an idle GPU. Set to `0` to disable |
| `gpu_ready_timeout` | Max seconds to wait for free VRAM before deferring dispatch |
| `metrics_interval` | Seconds between `nvidia-smi` telemetry samples recorded on completed tasks; `0` disables |
| `multi_gpu_drain_sec` | Seconds a blocked whole-GPU task waits before GPUs are drained for it; `0` disables anti-starvation draining |
| `db_path` | Optional path override for `state.db` (overridden by `$GPU_SCHEDULER_DB`; useful when `$HOME` is on NFS) |

`gpu-scheduler add-gpu`, `gpu-scheduler kill-gpu`, and `SIGHUP` reload the live
dispatcher configuration. Increasing `tasks_per_gpu` takes effect immediately;
decreasing it drains existing overflow tasks before accepting more work on that
GPU.

## State Layout

All runtime state is stored under `~/.gpu-scheduler/` (or `$GPU_SCHEDULER_HOME`
when set):

```text
~/.gpu-scheduler/
├── config.json
├── state.db                ← SQLite (WAL) tasks, deps, attempts, and events
├── dispatcher.log
├── dispatcher.pid
├── dispatcher.lock
├── dispatcher.sock
├── logs/
├── exit-codes/
├── requests/
├── request-results/
└── lib/
```

- `state.db`: transactional SQLite database storing `tasks`, `task_deps`,
  `task_attempts`, and `task_events`. Uses WAL mode on local filesystems and
  automatically falls back to rollback journal (`DELETE`) mode with a warning
  if hosted on a network filesystem (NFS/CIFS/9p). Legacy v1 JSON directories
  are automatically migrated on first run and archived to `legacy-json-backup/`.
- `logs/`: per-task stdout/stderr logs
- `exit-codes/`: restart-recovery sidecars written by task launch wrappers
- `dispatcher.sock`: owner-only Unix domain socket for live CLI control actions
- `requests/` & `request-results/`: file-based IPC fallback for live task actions

## Warmup Behavior

When all slots on a GPU are idle, the dispatcher checks the configured free
memory threshold before starting `warmup.py`. With the check enabled, a failed
memory query defers both warmups and new tasks on idle GPUs until a retry.
By default, warmup allocates approximately 80% of currently free VRAM and runs a
repeated float16 matrix multiply. This helps keep clocks and temperature up
between jobs.

Warmup is stopped before the first task starts on an idle GPU. For a multi-GPU
task, this happens on every selected GPU. The dispatcher can then wait for
`nvidia-smi` to report sufficient free memory using `gpu_ready_free_frac` and
`gpu_ready_timeout`. That readiness check is skipped for additional slots on a
GPU that already has running tasks.

## Failure and Recovery Model

The dispatcher uses a lock file so only one dispatcher can schedule at a time,
and rotates `dispatcher.log` automatically (10 MiB × 5 backups). Task state
transitions are atomic on local filesystems:

1. Queued task JSON is claimed into `running/` with its PID and `/proc` start time.
2. The task process is started with an exit-code sidecar path.
3. On completion, the task moves to `done/` or `failed/`.

If the dispatcher exits while tasks are running, task processes continue. On
restart, the dispatcher reads `running/`, verifies live PIDs (including process
start time to guard against PID reuse), and waits for them before scheduling
more work on those GPUs. If a recorded process is gone, the dispatcher uses the
exit-code sidecar when available; otherwise it marks the task failed because the
true exit code cannot be recovered.

## Development

Run syntax checks:

```bash
python -m py_compile src/*.py bin/gpu-* tests/*.py
```

Run the integration tests:

```bash
python -m unittest discover -s tests -v
```

The tests run against a temporary `HOME`, fake scheduler state, and fake
`nvidia-smi` where needed. They do not require real GPUs.

## Limitations

- This is a per-user scheduler, not a multi-user security boundary.
- Tasks are Bash scripts; there is no container isolation.
- Running tasks are not automatically killed on normal dispatcher stop.
- Per-task GPU memory requests are not implemented; only GPU counts.
- State is file-based and intended for local/user-home operation, not high-scale
  cluster scheduling.

## Uninstall

Remove installed CLIs and library files while preserving state:

```bash
bash uninstall.sh
```

Remove all scheduler state as well:

```bash
bash uninstall.sh --purge
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
