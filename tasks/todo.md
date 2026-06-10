# Scheduler overhaul — plan

User ask: dispatching/handling is blocking; TUI laggy (1 s GPU refresh stalls input);
fix bugs; add a couple of impressive features.

## Diagnosis

### Blocking dispatcher (root causes)
- `_prepare_gpu()` busy-waits up to `gpu_ready_timeout` (30 s) **inside the main loop** —
  nothing else dispatches, finishes, or answers requests meanwhile. Worse: a GPU that
  never frees memory re-blocks the loop for 30 s **every tick**.
- `_stop_warmup()` blocks up to 8 s (`proc.wait(timeout=8)`).
- Kill/defer requests run `kill_process_tree` (up to ~10 s) synchronously in the loop.
- Loop order starts warmup on an idle GPU *before* dispatching, so every task → task
  transition does a pointless warmup start → SIGTERM → 8 s wait cycle.
- SIGHUP is overloaded: every CLI request triggers a full config reload.

### Laggy TUI (root causes)
- `_load_status_snapshot(include_gpu_metrics=True)` runs `nvidia-smi` (up to 1 s)
  **on the UI thread** every refresh.
- Every refresh re-reads and re-parses *every* JSON in done/ + failed/ (grows forever).
- Watch actions (`d`/`x`/`p`) block the UI up to 15 s waiting for the dispatcher reply —
  which itself may be stuck in a 30 s memory wait.

### Bugs found
- warmup.py: OOM on first matmul iteration → `del A, B, _` raises NameError (`_` unbound)
  → warmup crash-loops.
- request-results/ entries leak forever when the requester times out.
- Log-view PgUp/PgDn page size mismatch in watch mode.
- `gpu-scheduler logs` slurps entire (potentially GB) log via read_text.
- gpu-delete docstring says returns True/False; returns str|None.

## Design

### Dispatcher: single-threaded, event-loop style, zero blocking waits
- **PendingLaunch state machine**: reserve slots immediately (queue file stays in
  queue/ until real launch = crash-safe), then per-GPU gate:
  warmup SIGTERM → poll exit (deadline 8 s, then SIGKILL) → async `nvidia-smi` probe
  (Popen, polled) until free-frac met or deadline → launch. Timeout ⇒ release
  reservation + 5 s per-GPU cooldown; other GPUs keep dispatching the whole time.
- **PendingKill state machine**: SIGTERM tree → re-signal/poll each tick → SIGKILL at
  +8 s → finalize (requeue/fail) and answer the request when actually dead.
- Loop reorder: collect finished → timeouts → pending kills → requests → pending
  launches → dispatch → *then* warmup on still-idle GPUs (kills the churn).
- Fast ticks (50 ms) only while transitions are in flight; config poll otherwise.
- SIGHUP = cheap wake; config reloaded only when config.json mtime changed.
- gpu-enqueue/gpu-delete/retry poke SIGHUP ⇒ instant dispatch.
- request-results older than 5 min are GC'd.

### TUI: never do IO on the UI thread
- Snapshot worker thread: builds snapshots + nvidia-smi metrics + per-GPU util/mem
  history; UI thread renders latest under a lock.
- Action worker thread: retry/defer/kill/priority run off-thread; toast on completion.
- mtime-based task-JSON cache: unchanged files are never re-parsed.
- New: per-GPU utilization sparklines + warm/busy/idle state, pause indicator.
- Keep every helper the tests pin (`_load_status_snapshot`, `_watch_task_rows`, …).

### Features
1. `--timeout DUR` per task (30s/15m/2h forms) — dispatcher kills overdue tasks.
2. `--retries N` — auto-requeue on nonzero rc or timeout, `attempt` tracked.
3. `gpu-scheduler pause` / `resume` — stop dispatching without killing anything.
4. Instant dispatch (SIGHUP poke on enqueue) — no more poll-interval latency.
5. `gpu-scheduler logs -f` follow mode + streamed (not slurped) log printing.

## Verification
- Existing integration + watch tests must pass (run with CUDA_VISIBLE_DEVICES="").
- New tests: timeout kill, auto-retry, pause/resume, dispatcher stays responsive
  during a memory-wait (the old blocking bug), request-result GC.

## Review

(filled in after implementation)
