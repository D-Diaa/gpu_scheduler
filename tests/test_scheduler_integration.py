import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]


class SchedulerIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)
        self.sched = self.home / ".gpu-scheduler"
        self.lib = self.sched / "lib"
        self.work = self.home / "work"
        self.fakebin = self.home / "fakebin"
        self.work.mkdir()
        self.fakebin.mkdir()
        for name in (
            "queue",
            "running",
            "done",
            "failed",
            "logs",
            "exit-codes",
            "requests",
            "request-results",
            "lib",
        ):
            (self.sched / name).mkdir(parents=True, exist_ok=True)
        for src in (REPO / "src").glob("*.py"):
            shutil.copy2(src, self.lib / src.name)
        self.env = os.environ.copy()
        self.env["HOME"] = str(self.home)
        self.env["PATH"] = f"{self.fakebin}:{self.env.get('PATH', '')}"
        self.env["PYTHONUNBUFFERED"] = "1"
        self.dispatchers: list[subprocess.Popen] = []

    def tearDown(self):
        for proc in self.dispatchers:
            if proc.poll() is None:
                try:
                    os.kill(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=3)
                except Exception:
                    try:
                        os.kill(proc.pid, signal.SIGKILL)
                    except Exception:
                        pass
        for task_file in (self.sched / "running").glob("*.json"):
            try:
                pid = json.loads(task_file.read_text()).get("pid")
                if pid:
                    os.killpg(os.getpgid(pid), signal.SIGKILL)
            except Exception:
                pass
        self.tmp.cleanup()

    def write_config(self, *, tasks_per_gpu=1, ready_free_frac=0.0, ready_timeout=0.2, gpu_indices=None):
        cfg = {
            "gpu_indices": [0] if gpu_indices is None else gpu_indices,
            "warmup_gb": 0.0,
            "poll_interval": 0.05,
            "tasks_per_gpu": tasks_per_gpu,
            "gpu_ready_free_frac": ready_free_frac,
            "gpu_ready_timeout": ready_timeout,
        }
        (self.sched / "config.json").write_text(json.dumps(cfg) + "\n")

    def write_script(self, name: str, body: str) -> Path:
        path = self.work / name
        path.write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + body)
        path.chmod(0o755)
        return path

    def run_cli(self, script: str, *args: str, check=True) -> subprocess.CompletedProcess:
        proc = subprocess.run(
            [sys.executable, str(REPO / "bin" / script), *map(str, args)],
            cwd=self.work,
            env=self.env,
            text=True,
            capture_output=True,
            timeout=10,
        )
        if check and proc.returncode != 0:
            self.fail(f"{script} failed: rc={proc.returncode}\nstdout={proc.stdout}\nstderr={proc.stderr}")
        return proc

    def start_dispatcher(self) -> subprocess.Popen:
        proc = subprocess.Popen(
            [sys.executable, str(self.lib / "dispatcher.py")],
            cwd=self.work,
            env=self.env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        self.dispatchers.append(proc)
        self.wait_for(lambda: (self.sched / "dispatcher.pid").exists(), timeout=5)
        self.assertIsNone(proc.poll(), "dispatcher exited during startup")
        return proc

    def stop_dispatcher(self, proc: subprocess.Popen):
        os.kill(proc.pid, signal.SIGTERM)
        proc.wait(timeout=5)
        self.wait_for(lambda: not (self.sched / "dispatcher.pid").exists(), timeout=5)

    def wait_for(self, predicate, timeout=5):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if predicate():
                return
            time.sleep(0.05)
        self.fail("condition did not become true before timeout")

    def pid_alive(self, pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        stat = Path(f"/proc/{pid}/stat")
        if stat.exists():
            try:
                after_name = stat.read_text().rsplit(")", 1)[1].strip()
                if after_name.startswith("Z"):
                    return False
            except Exception:
                pass
        return True

    def task_json(self, state: str, task_id: str) -> dict:
        return json.loads((self.sched / state / f"{task_id}.json").read_text())

    def test_restart_recovers_live_task_before_dispatching_more_work(self):
        self.write_config(tasks_per_gpu=1)
        first = self.write_script(
            "first.sh",
            'printf start > first.started\nsleep 1.2\nprintf done > first.done\n',
        )
        second = self.write_script(
            "second.sh",
            'printf start > second.started\n',
        )

        d1 = self.start_dispatcher()
        first_id = self.run_cli("gpu-enqueue", first).stdout.strip()
        self.wait_for(lambda: (self.sched / "running" / f"{first_id}.json").exists())
        self.stop_dispatcher(d1)

        d2 = self.start_dispatcher()
        second_id = self.run_cli("gpu-enqueue", second).stdout.strip()
        time.sleep(0.3)
        self.assertFalse((self.work / "second.started").exists())
        self.assertTrue((self.sched / "queue" / f"{second_id}.json").exists())

        self.wait_for(lambda: (self.work / "second.started").exists(), timeout=4)
        self.wait_for(lambda: (self.sched / "done" / f"{first_id}.json").exists(), timeout=4)
        self.wait_for(lambda: (self.sched / "done" / f"{second_id}.json").exists(), timeout=4)
        self.stop_dispatcher(d2)

    def test_second_slot_dispatch_does_not_wait_for_full_free_vram(self):
        self.write_config(tasks_per_gpu=2, ready_free_frac=0.9, ready_timeout=0.2)
        counter = self.home / "nvidia-smi.count"
        fake_smi = self.fakebin / "nvidia-smi"
        fake_smi.write_text(
            "#!/usr/bin/env bash\n"
            f"count_file={counter}\n"
            'n=$(cat "$count_file" 2>/dev/null || echo 0)\n'
            "n=$((n + 1))\n"
            'printf "%s" "$n" > "$count_file"\n'
            'if [ "$n" -eq 1 ]; then echo "950, 1000"; else echo "100, 1000"; fi\n'
        )
        fake_smi.chmod(0o755)
        a = self.write_script("a.sh", "sleep 0.6\n")
        b = self.write_script("b.sh", "sleep 0.6\n")

        d = self.start_dispatcher()
        a_id = self.run_cli("gpu-enqueue", a).stdout.strip()
        b_id = self.run_cli("gpu-enqueue", b).stdout.strip()
        self.wait_for(
            lambda: (self.sched / "running" / f"{a_id}.json").exists()
            and (self.sched / "running" / f"{b_id}.json").exists(),
            timeout=3,
        )
        self.stop_dispatcher(d)

    def test_enqueue_gpu_count_defaults_and_validates(self):
        self.write_config(gpu_indices=[0, 1])
        script = self.write_script("gpu_count.sh", "true\n")

        default_id = self.run_cli("gpu-enqueue", script).stdout.strip()
        two_id = self.run_cli("gpu-enqueue", script, "--gpus", "2").stdout.strip()
        cpu_id = self.run_cli("gpu-enqueue", script, "--cpu").stdout.strip()
        invalid = self.run_cli("gpu-enqueue", script, "--gpus", "0", check=False)
        oversized = self.run_cli("gpu-enqueue", script, "--gpus", "3", check=False)
        mixed = self.run_cli("gpu-enqueue", script, "--cpu", "--gpus", "1", check=False)

        self.assertEqual(self.task_json("queue", default_id)["gpu_count"], 1)
        self.assertEqual(self.task_json("queue", two_id)["gpu_count"], 2)
        cpu_task = self.task_json("queue", cpu_id)
        self.assertTrue(cpu_task["cpu"])
        self.assertEqual(cpu_task["gpu_count"], 0)
        self.assertNotEqual(invalid.returncode, 0)
        self.assertIn("--gpus must be >= 1", invalid.stderr)
        self.assertNotEqual(oversized.returncode, 0)
        self.assertIn("exceeds the managed GPU pool", oversized.stderr)
        self.assertNotEqual(mixed.returncode, 0)
        self.assertIn("not allowed with argument", mixed.stderr)

    def test_cpu_task_runs_without_gpu_assignment_or_slots(self):
        self.write_config(gpu_indices=[])
        cpu = self.write_script(
            "cpu_env.sh",
            'printf "cuda=%s\\nindices=%s\\ncount=%s\\nindex=%s\\n" '
            '"$CUDA_VISIBLE_DEVICES" "$GPU_SCHEDULER_GPU_INDICES" '
            '"$GPU_SCHEDULER_GPU_COUNT" "$GPU_SCHEDULER_GPU_INDEX" > cpu.env\n'
            "sleep 0.6\n",
        )

        d = self.start_dispatcher()
        task_id = self.run_cli("gpu-enqueue", cpu, "--cpu").stdout.strip()
        self.wait_for(lambda: (self.sched / "running" / f"{task_id}.json").exists())

        running = self.task_json("running", task_id)
        self.assertTrue(running["cpu"])
        self.assertEqual(running["gpu_count"], 0)
        self.assertEqual(running["gpu_indices"], [])
        self.assertNotIn("gpu_index", running)

        status = json.loads(self.run_cli("gpu-status", "--json").stdout)
        self.assertEqual(status["slots"], {"total": 0, "used": 0, "free": 0})

        self.wait_for(lambda: (self.sched / "done" / f"{task_id}.json").exists(), timeout=4)
        env_lines = (self.work / "cpu.env").read_text().splitlines()
        self.assertEqual(env_lines, ["cuda=", "indices=", "count=0", "index="])
        self.stop_dispatcher(d)

    def test_cpu_tasks_backfill_same_priority_but_not_lower_priority(self):
        self.write_config(tasks_per_gpu=1, gpu_indices=[0, 1])
        blocker = self.write_script("cpu_prio_blocker.sh", "printf start > blocker.started\nsleep 1.1\n")
        large = self.write_script("cpu_prio_large.sh", "printf start > large.started\nsleep 0.2\n")
        same = self.write_script("cpu_prio_same.sh", "printf start > same_cpu.started\nsleep 0.2\n")
        low = self.write_script("cpu_prio_low.sh", "printf start > low_cpu.started\n")

        d = self.start_dispatcher()
        blocker_id = self.run_cli("gpu-enqueue", blocker, "--priority", "-10").stdout.strip()
        self.wait_for(lambda: (self.sched / "running" / f"{blocker_id}.json").exists())

        large_id = self.run_cli("gpu-enqueue", large, "--gpus", "2").stdout.strip()
        same_id = self.run_cli("gpu-enqueue", same, "--cpu").stdout.strip()
        low_id = self.run_cli("gpu-enqueue", low, "--cpu", "--priority", "1").stdout.strip()

        self.wait_for(lambda: (self.work / "same_cpu.started").exists(), timeout=3)
        self.assertTrue((self.sched / "queue" / f"{large_id}.json").exists())
        time.sleep(0.3)
        self.assertFalse((self.work / "low_cpu.started").exists())
        self.assertTrue((self.sched / "queue" / f"{low_id}.json").exists())

        self.wait_for(lambda: (self.work / "large.started").exists(), timeout=4)
        self.wait_for(lambda: (self.work / "low_cpu.started").exists(), timeout=4)
        for task_id in (blocker_id, large_id, same_id, low_id):
            self.wait_for(lambda task_id=task_id: (self.sched / "done" / f"{task_id}.json").exists(), timeout=4)
        self.stop_dispatcher(d)

    def test_multi_gpu_task_gets_env_and_exclusive_gpus(self):
        self.write_config(tasks_per_gpu=2, gpu_indices=[0, 1])
        multi = self.write_script(
            "multi_env.sh",
            'printf "cuda=%s\\nindices=%s\\ncount=%s\\nindex=%s\\n" '
            '"$CUDA_VISIBLE_DEVICES" "$GPU_SCHEDULER_GPU_INDICES" '
            '"$GPU_SCHEDULER_GPU_COUNT" "$GPU_SCHEDULER_GPU_INDEX" > multi.env\n'
            "sleep 0.7\n",
        )
        single = self.write_script("single_after_multi.sh", "printf start > single.started\n")

        d = self.start_dispatcher()
        multi_id = self.run_cli("gpu-enqueue", multi, "--gpus", "2").stdout.strip()
        self.wait_for(lambda: (self.sched / "running" / f"{multi_id}.json").exists())
        running = self.task_json("running", multi_id)
        self.assertEqual(running["gpu_count"], 2)
        self.assertEqual(running["gpu_indices"], [0, 1])
        self.assertEqual(running["gpu_index"], 0)

        single_id = self.run_cli("gpu-enqueue", single).stdout.strip()
        time.sleep(0.2)
        self.assertFalse((self.work / "single.started").exists())
        self.assertTrue((self.sched / "queue" / f"{single_id}.json").exists())

        self.wait_for(lambda: (self.work / "single.started").exists(), timeout=4)
        env_lines = (self.work / "multi.env").read_text().splitlines()
        self.assertEqual(env_lines, ["cuda=0,1", "indices=0,1", "count=2", "index=0"])
        self.wait_for(lambda: (self.sched / "done" / f"{multi_id}.json").exists(), timeout=4)
        self.wait_for(lambda: (self.sched / "done" / f"{single_id}.json").exists(), timeout=4)
        self.stop_dispatcher(d)

    def test_same_priority_backfill_but_not_lower_priority(self):
        self.write_config(tasks_per_gpu=1, gpu_indices=[0, 1])
        blocker = self.write_script("blocker.sh", "printf start > blocker.started\nsleep 1.2\n")
        large = self.write_script("large.sh", "printf start > large.started\nsleep 0.2\n")
        same = self.write_script("same_priority.sh", "printf start > same.started\nsleep 0.2\n")
        low = self.write_script("low_priority.sh", "printf start > low.started\n")

        d = self.start_dispatcher()
        blocker_id = self.run_cli("gpu-enqueue", blocker, "--priority", "-10").stdout.strip()
        self.wait_for(lambda: (self.sched / "running" / f"{blocker_id}.json").exists())

        large_id = self.run_cli("gpu-enqueue", large, "--gpus", "2").stdout.strip()
        same_id = self.run_cli("gpu-enqueue", same).stdout.strip()
        low_id = self.run_cli("gpu-enqueue", low, "--priority", "1").stdout.strip()

        self.wait_for(lambda: (self.work / "same.started").exists(), timeout=3)
        self.assertTrue((self.sched / "queue" / f"{large_id}.json").exists())
        time.sleep(0.3)
        self.assertFalse((self.work / "low.started").exists())
        self.assertTrue((self.sched / "queue" / f"{low_id}.json").exists())

        self.wait_for(lambda: (self.work / "large.started").exists(), timeout=4)
        self.wait_for(lambda: (self.work / "low.started").exists(), timeout=4)
        for task_id in (blocker_id, large_id, same_id, low_id):
            self.wait_for(lambda task_id=task_id: (self.sched / "done" / f"{task_id}.json").exists(), timeout=4)
        self.stop_dispatcher(d)

    def test_stopped_defer_and_kill_gpu_preserve_multi_gpu_count(self):
        self.write_config(tasks_per_gpu=1, gpu_indices=[0, 1])
        script = self.write_script("multi_control.sh", "sleep 5\n")

        d = self.start_dispatcher()
        task_id = self.run_cli("gpu-enqueue", script, "--gpus", "2").stdout.strip()
        self.wait_for(lambda: (self.sched / "running" / f"{task_id}.json").exists())
        self.stop_dispatcher(d)

        self.run_cli("gpu-scheduler", "defer", task_id[:12])
        queued = self.task_json("queue", task_id)
        self.assertEqual(queued["gpu_count"], 2)
        self.assertFalse((self.sched / "running" / f"{task_id}.json").exists())

        d = self.start_dispatcher()
        self.wait_for(lambda: (self.sched / "running" / f"{task_id}.json").exists())
        self.stop_dispatcher(d)

        self.run_cli("gpu-scheduler", "kill-gpu", "1")
        queued = self.task_json("queue", task_id)
        self.assertEqual(queued["gpu_count"], 2)
        self.assertFalse((self.sched / "running" / f"{task_id}.json").exists())

    def test_live_kill_gpu_requeues_whole_multi_gpu_task(self):
        self.write_config(tasks_per_gpu=1, gpu_indices=[0, 1])
        script = self.write_script("multi_live_kill.sh", "sleep 5\n")

        d = self.start_dispatcher()
        task_id = self.run_cli("gpu-enqueue", script, "--gpus", "2").stdout.strip()
        self.wait_for(lambda: (self.sched / "running" / f"{task_id}.json").exists())

        self.run_cli("gpu-scheduler", "kill-gpu", "1")

        self.wait_for(lambda: (self.sched / "queue" / f"{task_id}.json").exists(), timeout=4)
        queued = self.task_json("queue", task_id)
        self.assertEqual(queued["gpu_count"], 2)
        self.assertFalse((self.sched / "running" / f"{task_id}.json").exists())
        self.stop_dispatcher(d)

    def test_dependencies_resolve_prefixes_and_delete_cascades(self):
        self.write_config()
        parent = self.write_script("parent.sh", "true\n")
        child = self.write_script("child.sh", "true\n")

        parent_id = self.run_cli("gpu-enqueue", parent).stdout.strip()
        child_id = self.run_cli("gpu-enqueue", child, "--after", parent_id[:12]).stdout.strip()
        self.assertEqual(self.task_json("queue", child_id)["depends_on"], [parent_id])

        self.run_cli("gpu-delete", parent_id[:-2])
        self.assertFalse((self.sched / "queue" / f"{child_id}.json").exists())
        failed = self.task_json("failed", child_id)
        self.assertEqual(failed["returncode"], -2)
        self.assertIn("dependency deleted", failed["failure_note"])

    def test_retry_failed_task_moves_clean_task_back_to_queue(self):
        script = self.write_script("retry.sh", "true\n")
        task_id = "20260606_000000_retry1"
        failed_task = {
            "id": task_id,
            "script": str(script),
            "workdir": str(self.work),
            "env": {"MODE": "retry"},
            "priority": 5,
            "gpu_count": 2,
            "enqueue_time": "2026-06-06T00:00:00+00:00",
            "start_time": "2026-06-06T00:01:00+00:00",
            "end_time": "2026-06-06T00:02:00+00:00",
            "gpu_index": 0,
            "gpu_indices": [0, 1],
            "pid": 123,
            "returncode": 2,
            "failure_note": "failed for test",
        }
        (self.sched / "failed" / f"{task_id}.json").write_text(json.dumps(failed_task) + "\n")
        (self.sched / "exit-codes" / f"{task_id}.rc").write_text("2\n")

        self.run_cli("gpu-scheduler", "retry", task_id[:12])

        self.assertFalse((self.sched / "failed" / f"{task_id}.json").exists())
        self.assertFalse((self.sched / "exit-codes" / f"{task_id}.rc").exists())
        queued = self.task_json("queue", task_id)
        self.assertEqual(queued["script"], str(script))
        self.assertEqual(queued["workdir"], str(self.work))
        self.assertEqual(queued["env"], {"MODE": "retry"})
        self.assertEqual(queued["priority"], 5)
        self.assertEqual(queued["gpu_count"], 2)
        self.assertNotEqual(queued["enqueue_time"], failed_task["enqueue_time"])
        for key in ("start_time", "end_time", "gpu_index", "gpu_indices", "pid", "returncode", "failure_note"):
            self.assertNotIn(key, queued)

    def test_priority_change_is_processed_by_running_dispatcher(self):
        self.write_config(gpu_indices=[])
        script = self.write_script("priority.sh", "true\n")
        task_id = self.run_cli("gpu-enqueue", script).stdout.strip()

        d = self.start_dispatcher()
        self.run_cli("gpu-scheduler", "priority", task_id[:12], "-7")

        self.assertEqual(self.task_json("queue", task_id)["priority"], -7)
        self.assertEqual(list((self.sched / "requests").glob("*.json")), [])
        self.assertEqual(list((self.sched / "request-results").glob("*.json")), [])
        self.stop_dispatcher(d)

    def test_defer_running_task_requeues_with_fresh_fifo_position(self):
        self.write_config(tasks_per_gpu=1)
        first = self.write_script(
            "defer_first.sh",
            'printf "%s\\n" "$GPU_SCHEDULER_TASK_ID" >> starts.log\nsleep 5\n',
        )
        second = self.write_script(
            "defer_second.sh",
            'printf "%s\\n" "$GPU_SCHEDULER_TASK_ID" > second.started\nsleep 2\n',
        )

        d = self.start_dispatcher()
        first_id = self.run_cli("gpu-enqueue", first).stdout.strip()
        self.wait_for(lambda: (self.sched / "running" / f"{first_id}.json").exists())
        second_id = self.run_cli("gpu-enqueue", second).stdout.strip()
        self.wait_for(lambda: (self.sched / "queue" / f"{second_id}.json").exists())
        second_enqueue_time = self.task_json("queue", second_id)["enqueue_time"]

        self.run_cli("gpu-scheduler", "defer", first_id[:12])

        self.wait_for(
            lambda: (self.sched / "queue" / f"{first_id}.json").exists()
            and (self.sched / "running" / f"{second_id}.json").exists(),
            timeout=4,
        )
        requeued = self.task_json("queue", first_id)
        self.assertGreater(requeued["enqueue_time"], second_enqueue_time)
        self.assertEqual(requeued["script"], str(first))
        self.assertFalse((self.sched / "failed" / f"{first_id}.json").exists())
        self.stop_dispatcher(d)

    def test_kill_live_queued_task_moves_to_failed_without_returncode(self):
        self.write_config(gpu_indices=[])
        script = self.write_script("queued_kill.sh", "true\n")
        task_id = self.run_cli("gpu-enqueue", script).stdout.strip()

        d = self.start_dispatcher()
        self.run_cli("gpu-scheduler", "kill", task_id[:12])

        self.assertFalse((self.sched / "queue" / f"{task_id}.json").exists())
        failed = self.task_json("failed", task_id)
        self.assertNotIn("returncode", failed)
        self.assertIn("killed before start", failed["failure_note"])
        self.assertIn("end_time", failed)
        self.assertEqual(list((self.sched / "requests").glob("*.json")), [])
        self.assertEqual(list((self.sched / "request-results").glob("*.json")), [])
        self.stop_dispatcher(d)

    def test_kill_stopped_queued_task_moves_to_failed_without_returncode(self):
        self.write_config()
        script = self.write_script("stopped_queued_kill.sh", "true\n")
        task_id = self.run_cli("gpu-enqueue", script).stdout.strip()

        self.run_cli("gpu-scheduler", "kill", task_id[:12])

        self.assertFalse((self.sched / "queue" / f"{task_id}.json").exists())
        failed = self.task_json("failed", task_id)
        self.assertNotIn("returncode", failed)
        self.assertIn("killed before start", failed["failure_note"])

    def test_kill_live_running_task_kills_child_tree_and_failed_has_no_returncode(self):
        self.write_config(tasks_per_gpu=1)
        script = self.write_script(
            "running_kill_tree.sh",
            'printf start > parent.started\n'
            'sleep 60 & echo "$!" > child.pid\n'
            "wait\n",
        )

        d = self.start_dispatcher()
        task_id = self.run_cli("gpu-enqueue", script).stdout.strip()
        self.wait_for(lambda: (self.sched / "running" / f"{task_id}.json").exists())
        self.wait_for(lambda: (self.work / "child.pid").exists())
        child_pid = int((self.work / "child.pid").read_text().strip())
        self.assertTrue(self.pid_alive(child_pid))

        self.run_cli("gpu-scheduler", "kill", task_id[:12])

        self.wait_for(lambda: (self.sched / "failed" / f"{task_id}.json").exists(), timeout=4)
        self.wait_for(lambda: not self.pid_alive(child_pid), timeout=4)
        failed = self.task_json("failed", task_id)
        self.assertNotIn("returncode", failed)
        self.assertIn("killed via gpu-scheduler kill", failed["failure_note"])
        self.assertFalse((self.sched / "running" / f"{task_id}.json").exists())
        self.assertFalse((self.sched / "queue" / f"{task_id}.json").exists())
        self.assertFalse((self.sched / "exit-codes" / f"{task_id}.rc").exists())
        self.stop_dispatcher(d)

    def test_dispatcher_lock_rejects_second_instance(self):
        self.write_config()
        d1 = self.start_dispatcher()
        d2 = subprocess.Popen(
            [sys.executable, str(self.lib / "dispatcher.py")],
            cwd=self.work,
            env=self.env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        d2.wait(timeout=3)
        self.assertNotEqual(d2.returncode, 0)
        self.stop_dispatcher(d1)

    def test_concurrent_enqueue_restart_stress_completes_each_task_once(self):
        self.write_config(tasks_per_gpu=3)
        script = self.write_script(
            "stress.sh",
            'printf "%s\\n" "$GPU_SCHEDULER_TASK_ID" >> starts.log\n'
            "sleep 0.3\n"
            'printf "%s\\n" "$GPU_SCHEDULER_TASK_ID" >> finishes.log\n',
        )

        d = self.start_dispatcher()
        with ThreadPoolExecutor(max_workers=6) as pool:
            task_ids = list(pool.map(lambda _: self.run_cli("gpu-enqueue", script).stdout.strip(), range(18)))

        self.wait_for(lambda: len(list((self.sched / "running").glob("*.json"))) > 0)
        self.stop_dispatcher(d)
        d = self.start_dispatcher()
        time.sleep(0.15)
        self.stop_dispatcher(d)
        d = self.start_dispatcher()

        self.wait_for(lambda: len(list((self.sched / "done").glob("*.json"))) == len(task_ids), timeout=8)
        self.assertEqual(list((self.sched / "failed").glob("*.json")), [])
        self.assertEqual(list((self.sched / "queue").glob("*.json")), [])
        self.assertEqual(list((self.sched / "running").glob("*.json")), [])
        self.assertEqual({p.stem for p in (self.sched / "done").glob("*.json")}, set(task_ids))

        starts = (self.work / "starts.log").read_text().splitlines()
        finishes = (self.work / "finishes.log").read_text().splitlines()
        self.assertEqual(sorted(starts), sorted(task_ids))
        self.assertEqual(sorted(finishes), sorted(task_ids))
        self.stop_dispatcher(d)


if __name__ == "__main__":
    unittest.main()
