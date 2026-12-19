"""Tests for v2.1 Smart Scheduling (VRAM bin-packing, per-process telemetry) and Job Groups."""

import json
import logging
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from fake_gpus import install_fake_gpus

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
BIN_DIR = REPO_ROOT / "bin"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from nvidia import (
    attribute_compute_apps_to_allocations,
    parse_nvidia_smi_compute_apps,
    parse_nvidia_smi_gpu_uuid_metrics,
    parse_nvidia_smi_vram_totals,
)
from scheduler import GPU, Allocation, DrainTracker, Slot, find_gpus_for_task
from store import SCHEMA_VERSION, TaskStore
from tasks import (
    format_vram_mb,
    parse_tags,
    parse_vram_mb,
    task_gpu_label,
    task_name,
    task_resources_label,
    validate_group_id,
)


class VramAndLabelsUnitTests(unittest.TestCase):
    def test_parse_and_format_vram_mb(self):
        self.assertEqual(parse_vram_mb("12G"), 12 * 1024)
        self.assertEqual(parse_vram_mb("12.5GiB"), int(round(12.5 * 1024)))
        self.assertEqual(parse_vram_mb("8192M"), 8192)
        self.assertEqual(parse_vram_mb("512MiB"), 512)
        self.assertEqual(parse_vram_mb("16"), 16 * 1024)
        self.assertEqual(format_vram_mb(12288), "12 GiB")
        self.assertEqual(format_vram_mb(12800), "12.5 GiB")
        self.assertEqual(format_vram_mb(512), "512 MiB")

        for bad in ("", "0", "0G", "-4G", "12T", "abc"):
            with self.assertRaises(ValueError):
                parse_vram_mb(bad)

    def test_parse_tags_and_group_validation(self):
        self.assertEqual(parse_tags(["sweep,resnet", "resnet", "eval"]), ["eval", "resnet", "sweep"])
        self.assertEqual(validate_group_id("exp_2026-01"), "exp_2026-01")
        with self.assertRaises(ValueError):
            parse_tags(["bad tag"])
        with self.assertRaises(ValueError):
            validate_group_id("bad group")

    def test_task_labels_and_names(self):
        t = {"id": "1", "script": "/tmp/train.sh", "name": "resnet-lr1e-3", "gpu_count": 1, "vram_mb": 12288}
        self.assertEqual(task_name(t), "resnet-lr1e-3")
        self.assertIn("12 GiB", task_gpu_label(t, pending=True))
        t_metrics = {"gpu_metrics": {"peak_mem_mib": 4096, "avg_util": 80.0, "samples": 3, "mem_source": "process"}}
        self.assertIn("4.0 GiB proc", task_resources_label(t_metrics))

    def test_vram_bin_packing_best_fit_vs_spread_and_heterogeneous(self):
        # Best-fit packs onto GPU 0 first so GPU 1 stays empty for large/exclusive jobs.
        gpus = {
            0: GPU(0, tasks_per_gpu=1, total_vram_mb=40 * 1024, vram_headroom_mb=0),
            1: GPU(1, tasks_per_gpu=1, total_vram_mb=40 * 1024, vram_headroom_mb=0),
        }
        t1 = {"id": "t1", "gpu_count": 1, "vram_mb": 15 * 1024}
        g1 = find_gpus_for_task(gpus, 1, exclusive=False, vram_mb=15 * 1024, vram_placement="best-fit")
        self.assertEqual([g.index for g in g1], [0])
        gpus[0].slots[0].allocation = Allocation(t1, [0])

        # Second 15G fits best-fit on GPU 0 (25G free < 40G free on GPU 1).
        g2 = find_gpus_for_task(gpus, 1, exclusive=False, vram_mb=15 * 1024, vram_placement="best-fit")
        self.assertEqual([g.index for g in g2], [0])

        # Spread puts the second 15G on GPU 1 instead.
        g2_spread = find_gpus_for_task(gpus, 1, exclusive=False, vram_mb=15 * 1024, vram_placement="spread")
        self.assertEqual([g.index for g in g2_spread], [1])

        # Pack second 15G onto GPU 0 (now 10G free); a 20G task must land on GPU 1.
        s_extra = Slot()
        s_extra.allocation = Allocation({"id": "t2", "gpu_count": 1, "vram_mb": 15 * 1024}, [0])
        gpus[0].slots.append(s_extra)
        self.assertEqual(gpus[0].free_vram_mb, 10 * 1024)
        g3 = find_gpus_for_task(gpus, 1, exclusive=False, vram_mb=20 * 1024, vram_placement="best-fit")
        self.assertEqual([g.index for g in g3], [1])

        # Headroom reduces usable capacity cleanly.
        het = {
            0: GPU(0, tasks_per_gpu=1, total_vram_mb=16 * 1024, vram_headroom_mb=2 * 1024),
            1: GPU(1, tasks_per_gpu=1, total_vram_mb=40 * 1024, vram_headroom_mb=2 * 1024),
        }
        self.assertEqual(het[0].usable_vram_mb, 14 * 1024)
        g_het = find_gpus_for_task(het, 1, exclusive=False, vram_mb=15 * 1024, vram_placement="best-fit")
        self.assertEqual([g.index for g in g_het], [1])

        # Non-VRAM task on tasks_per_gpu=1 GPU reserves the whole card, blocking VRAM packing there.
        gpus_mixed = {
            0: GPU(0, tasks_per_gpu=1, total_vram_mb=40 * 1024),
            1: GPU(1, tasks_per_gpu=1, total_vram_mb=40 * 1024),
        }
        gpus_mixed[0].slots[0].allocation = Allocation({"id": "plain", "gpu_count": 1}, [0])
        self.assertEqual(gpus_mixed[0].free_vram_mb, 0)
        g_mix = find_gpus_for_task(gpus_mixed, 1, exclusive=False, vram_mb=4 * 1024)
        self.assertEqual([g.index for g in g_mix], [1])

    def test_drain_tracker_drains_for_vram_task(self):
        log = logging.getLogger("test_drain_vram")
        tracker = DrainTracker(log)
        gpus = {
            0: GPU(0, tasks_per_gpu=1, total_vram_mb=40 * 1024),
            1: GPU(1, tasks_per_gpu=1, total_vram_mb=40 * 1024),
        }
        gpus[0].slots[0].allocation = Allocation({"id": "a", "gpu_count": 1, "vram_mb": 20 * 1024}, [0])
        gpus[1].slots[0].allocation = Allocation({"id": "b", "gpu_count": 1, "vram_mb": 12 * 1024}, [1])

        big_task = {"id": "big", "gpu_count": 1, "vram_mb": 32 * 1024}
        draining: set[int] = set()
        tracker.maybe_drain(big_task, 1, exclusive=False, vram_mb=32 * 1024, gpus=gpus, drain_after=0.05, draining=draining)
        self.assertEqual(draining, set())
        time.sleep(0.07)
        tracker.maybe_drain(big_task, 1, exclusive=False, vram_mb=32 * 1024, gpus=gpus, drain_after=0.05, draining=draining)
        # GPU 1 has lower reserved VRAM (12G vs 20G), so GPU 1 is pinned for draining.
        self.assertEqual(draining, {1})

    def test_per_process_compute_apps_parsing_and_attribution(self):
        totals = parse_nvidia_smi_vram_totals("0, 40960\n1, 81920\n")
        self.assertEqual(totals, {0: 40960, 1: 81920})

        per_gpu, uuid_map = parse_nvidia_smi_gpu_uuid_metrics(
            "0, GPU-aaaa, 85, 18000\n1, GPU-bbbb, 40, 8000\n"
        )
        self.assertEqual(per_gpu[0], (85, 18000))
        self.assertEqual(uuid_map, {"GPU-aaaa": 0, "GPU-bbbb": 1})

        apps = parse_nvidia_smi_compute_apps(
            "101, GPU-aaaa, 4000\n102, GPU-aaaa, 1500\n201, GPU-aaaa, 12000\n",
            uuid_map,
        )
        self.assertEqual(apps, [(101, 0, 4000), (102, 0, 1500), (201, 0, 12000)])

        a1 = Allocation({"id": "task1", "gpu_count": 1}, [0], pid=100)
        a2 = Allocation({"id": "task2", "gpu_count": 1}, [0], pid=200)
        ppid_map = {100: 1, 101: 100, 102: 101, 200: 1, 201: 200}
        attributed = attribute_compute_apps_to_allocations(apps, [a1, a2], ppid_map=ppid_map)
        # task1 owns PIDs 100->101->102 (4000 + 1500 = 5500 MiB); task2 owns 200->201 (12000 MiB).
        self.assertEqual(attributed, {"task1": 5500, "task2": 12000})

    def test_schema_v1_to_v2_auto_upgrade(self):
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "state.db"
            conn = sqlite3.connect(str(db_path))
            conn.executescript(
                """
                CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL);
                CREATE TABLE tasks (
                    id TEXT PRIMARY KEY,
                    state TEXT NOT NULL,
                    script TEXT NOT NULL,
                    workdir TEXT NOT NULL,
                    env_json TEXT NOT NULL DEFAULT '{}',
                    priority INTEGER NOT NULL DEFAULT 0,
                    enqueue_time TEXT NOT NULL,
                    start_time TEXT,
                    end_time TEXT,
                    gpu_count INTEGER NOT NULL DEFAULT 1,
                    gpu_indices_json TEXT NOT NULL DEFAULT '[]',
                    cpu INTEGER NOT NULL DEFAULT 0,
                    exclusive INTEGER NOT NULL DEFAULT 0,
                    timeout REAL,
                    max_retries INTEGER NOT NULL DEFAULT 0,
                    attempt INTEGER NOT NULL DEFAULT 0,
                    array_index INTEGER,
                    pid INTEGER,
                    pid_starttime INTEGER,
                    returncode INTEGER,
                    failure_note TEXT,
                    last_failure TEXT,
                    gpu_metrics_json TEXT,
                    updated_at TEXT NOT NULL
                );
                INSERT INTO schema_migrations VALUES (1, '2026-01-01T00:00:00+00:00');
                INSERT INTO tasks (id, state, script, workdir, enqueue_time, updated_at)
                VALUES ('old_task_1', 'done', '/tmp/a.sh', '/tmp', '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00');
                """
            )
            conn.commit()
            conn.close()

            with TaskStore(db_path) as store:
                old = store.get_task("old_task_1")
                self.assertIsNotNone(old)
                self.assertEqual(old["_state"], "done")
                versions = [
                    r[0] for r in store._conn.execute("SELECT version FROM schema_migrations ORDER BY version").fetchall()
                ]
                self.assertEqual(versions, [1, SCHEMA_VERSION])
                store.enqueue_tasks([{
                    "id": "new_v21_task",
                    "name": "eval-0",
                    "group_id": "grp1",
                    "tags": ["resnet", "v21"],
                    "vram_mb": 12288,
                    "max_running": 2,
                    "script": "/tmp/b.sh",
                    "workdir": "/tmp",
                    "env": {},
                    "priority": 0,
                    "gpu_count": 1,
                }])
                new = store.get_task("new_v21_task")
                self.assertEqual(new["name"], "eval-0")
                self.assertEqual(new["group_id"], "grp1")
                self.assertEqual(new["tags"], ["resnet", "v21"])
                self.assertEqual(new["vram_mb"], 12288)
                self.assertEqual(new["max_running"], 2)


class V21IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="gs_v21_")
        self.home = Path(self.tmp.name)
        self.sched = self.home / ".gpu-scheduler"
        self.work = self.home / "work"
        self.fakebin = self.home / "fakebin"
        self.work.mkdir()
        self.fakebin.mkdir()
        self.env = os.environ.copy()
        self.env["HOME"] = str(self.home)
        self.env.pop("GPU_SCHEDULER_HOME", None)
        self.env.pop("GPU_SCHEDULER_DB", None)
        install_fake_gpus(self.fakebin, self.env)

    def tearDown(self):
        self.tmp.cleanup()

    def write_config(self, **overrides):
        self.sched.mkdir(parents=True, exist_ok=True)
        cfg = {
            "gpu_indices": [0, 1],
            "warmup_gb": 0.0,
            "warmup_enabled": False,
            "poll_interval": 0.1,
            "tasks_per_gpu": 1,
            "gpu_ready_free_frac": 0.0,
            "gpu_ready_timeout": 1.0,
            "metrics_interval": 0.0,
            "multi_gpu_drain_sec": 600.0,
            "gpu_vram_mb": {},
            "vram_headroom_gb": 0.0,
            "vram_placement": "best-fit",
        }
        cfg.update(overrides)
        (self.sched / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    def write_script(self, name: str, body: str) -> str:
        p = self.work / name
        p.write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + body)
        p.chmod(0o755)
        return str(p)

    def run_cli(self, tool: str, *args, check: bool = True) -> subprocess.CompletedProcess:
        proc = subprocess.run(
            [sys.executable, str(BIN_DIR / tool), *args],
            cwd=str(self.work),
            env=self.env,
            capture_output=True,
            text=True,
        )
        if check and proc.returncode != 0:
            raise AssertionError(
                f"{tool} {args} failed (rc={proc.returncode})\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        return proc

    def start_dispatcher(self) -> subprocess.Popen:
        proc = subprocess.Popen(
            [sys.executable, str(SRC_DIR / "dispatcher.py")],
            cwd=str(self.work),
            env=self.env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        self.wait_for(lambda: (self.sched / "dispatcher.pid").exists(), timeout=5)
        self.wait_for(lambda: (self.sched / "dispatcher.sock").exists(), timeout=5)
        return proc

    def stop_dispatcher(self, proc: subprocess.Popen) -> None:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3)
        if proc.stdout:
            proc.stdout.close()

    def open_store(self) -> TaskStore:
        return TaskStore(self.sched / "state.db")

    def get_task(self, tid: str) -> dict | None:
        with self.open_store() as st:
            return st.get_task(tid)

    def task_state(self, tid: str) -> str | None:
        with self.open_store() as st:
            return st.get_task_state(tid)

    def wait_for(self, predicate, timeout: float = 8.0, step: float = 0.05) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(step)
        raise AssertionError(f"condition not met within {timeout}s")

    def test_vram_bin_packing_packs_beyond_tasks_per_gpu_and_gates_overflow(self):
        # tasks_per_gpu=1, but two 15G jobs pack onto 40G GPU 0 (best-fit),
        # third 25G lands on GPU 1, and fourth 20G waits until VRAM frees up.
        self.write_config(
            gpu_indices=[0, 1],
            tasks_per_gpu=1,
            gpu_vram_mb={"0": 40 * 1024, "1": 40 * 1024},
            vram_placement="best-fit",
        )
        gate = self.work / "release.gate"
        script = self.write_script(
            "hold.sh",
            f'printf "%s:%s\\n" "$GPU_SCHEDULER_TASK_ID" "$CUDA_VISIBLE_DEVICES" >> running.log\n'
            f'while [ ! -f "{gate}" ]; do sleep 0.05; done\n',
        )
        d = self.start_dispatcher()
        try:
            t1 = self.run_cli("gpu-enqueue", script, "--vram", "15G").stdout.strip()
            t2 = self.run_cli("gpu-enqueue", script, "--vram", "15G").stdout.strip()
            t3 = self.run_cli("gpu-enqueue", script, "--vram", "25G").stdout.strip()
            t4 = self.run_cli("gpu-enqueue", script, "--vram", "20G").stdout.strip()

            self.wait_for(
                lambda: all(self.task_state(t) == "running" for t in (t1, t2, t3)),
                timeout=6,
            )
            time.sleep(0.25)
            # t4 needs 20G, but GPU 0 only has 10G free and GPU 1 only has 15G free -> stays queued!
            self.assertEqual(self.task_state(t4), "queue")
            # Best-fit packed t1 and t2 together on GPU 0, leaving GPU 1 for t3.
            self.assertEqual(self.get_task(t1)["gpu_indices"], [0])
            self.assertEqual(self.get_task(t2)["gpu_indices"], [0])
            self.assertEqual(self.get_task(t3)["gpu_indices"], [1])

            gate.write_text("go\n")
            self.wait_for(
                lambda: all(self.task_state(t) == "done" for t in (t1, t2, t3, t4)),
                timeout=8,
            )
        finally:
            self.stop_dispatcher(d)

    def test_vram_exceeding_gpu_capacity_fails_fast(self):
        # 1. Enqueue-time rejection when gpu_vram_mb is configured.
        self.write_config(gpu_indices=[0], gpu_vram_mb={"0": 16 * 1024}, vram_headroom_gb=1.0)
        s = self.write_script("too_big.sh", "true\n")
        res = self.run_cli("gpu-enqueue", s, "--vram", "16G", check=False)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("exceeds usable VRAM", res.stderr)

        # 2. Dispatcher fail-fast when VRAM is discovered lazily from nvidia-smi.
        self.write_config(gpu_indices=[0], gpu_vram_mb={}, vram_headroom_gb=0.0)
        fake_smi = self.fakebin / "nvidia-smi"
        fake_smi.write_text(
            "#!/usr/bin/env bash\n"
            'for arg in "$@"; do\n'
            '  case "$arg" in\n'
            '    *memory.total*) echo "0, 16384"; exit 0;;\n'
            "  esac\n"
            "done\n"
            'echo "16000, 16384"\n'
        )
        fake_smi.chmod(0o755)
        d = self.start_dispatcher()
        try:
            tid = self.run_cli("gpu-enqueue", s, "--vram", "24G").stdout.strip()
            self.wait_for(lambda: self.task_state(tid) == "failed", timeout=5)
            failed = self.get_task(tid)
            self.assertIn("exceeds usable GPU VRAM", failed.get("failure_note", ""))
        finally:
            self.stop_dispatcher(d)

    def test_vram_anti_starvation_draining_end_to_end(self):
        self.write_config(
            gpu_indices=[0],
            tasks_per_gpu=1,
            gpu_vram_mb={"0": 40 * 1024},
            multi_gpu_drain_sec=0.3,
        )
        gate_a = self.work / "gate_a"
        order_file = self.work / "order.log"
        s_a = self.write_script(
            "a.sh",
            f'echo a >> "{order_file}"\nwhile [ ! -f "{gate_a}" ]; do sleep 0.05; done\n',
        )
        s_big = self.write_script("big.sh", f'echo big >> "{order_file}"\n')
        s_small = self.write_script("small.sh", f'echo small >> "{order_file}"\n')

        d = self.start_dispatcher()
        try:
            ta = self.run_cli("gpu-enqueue", s_a, "--vram", "15G").stdout.strip()
            self.wait_for(lambda: self.task_state(ta) == "running", timeout=4)

            # Enqueue a 32G task (blocked by 15G task on 40G GPU).
            tbig = self.run_cli("gpu-enqueue", s_big, "--vram", "32G").stdout.strip()
            time.sleep(0.45)  # exceed multi_gpu_drain_sec=0.3 -> GPU 0 now draining!

            # Now enqueue a small 10G task that WOULD fit alongside 15G,
            # except GPU 0 is pinned for draining for tbig!
            tsmall = self.run_cli("gpu-enqueue", s_small, "--vram", "10G").stdout.strip()
            time.sleep(0.25)
            self.assertEqual(self.task_state(tsmall), "queue")

            gate_a.write_text("go\n")
            self.wait_for(
                lambda: self.task_state(tbig) == "done" and self.task_state(tsmall) == "done",
                timeout=6,
            )
            order = order_file.read_text().splitlines()
            self.assertEqual(order[:2], ["a", "big"])
        finally:
            self.stop_dispatcher(d)

    def test_per_process_vram_telemetry_end_to_end(self):
        self.write_config(
            gpu_indices=[0],
            tasks_per_gpu=1,
            gpu_vram_mb={"0": 40 * 1024},
            metrics_interval=0.15,
        )
        pid_a = self.work / "pid_a"
        pid_b = self.work / "pid_b"
        gate = self.work / "telemetry.gate"

        # Fake nvidia-smi reports distinct per-process VRAM for pid_a (4200 MiB) vs pid_b (9600 MiB).
        fake_smi = self.fakebin / "nvidia-smi"
        fake_smi.write_text(
            "#!/usr/bin/env bash\n"
            'for arg in "$@"; do\n'
            '  case "$arg" in\n'
            '    *--query-compute-apps*)\n'
            f'      [ -f "{pid_a}" ] && echo "$(cat "{pid_a}"), GPU-0000, 4200"\n'
            f'      [ -f "{pid_b}" ] && echo "$(cat "{pid_b}"), GPU-0000, 9600"\n'
            "      exit 0;;\n"
            '    *utilization.gpu*)\n'
            '      echo "0, GPU-0000, 88, 13800"\n'
            "      exit 0;;\n"
            "  esac\n"
            "done\n"
            'echo "40000, 40960"\n'
        )
        fake_smi.chmod(0o755)

        sa = self.write_script(
            "ta.sh",
            f'echo $$ > "{pid_a}"\nwhile [ ! -f "{gate}" ]; do sleep 0.05; done\n',
        )
        sb = self.write_script(
            "tb.sh",
            f'echo $$ > "{pid_b}"\nwhile [ ! -f "{gate}" ]; do sleep 0.05; done\n',
        )

        d = self.start_dispatcher()
        try:
            ta = self.run_cli("gpu-enqueue", sa, "--vram", "8G").stdout.strip()
            tb = self.run_cli("gpu-enqueue", sb, "--vram", "12G").stdout.strip()
            self.wait_for(lambda: pid_a.exists() and pid_b.exists(), timeout=5)
            time.sleep(0.55)  # allow at least two telemetry cycles (gpu + compute-apps)
            gate.write_text("go\n")
            self.wait_for(
                lambda: self.task_state(ta) == "done" and self.task_state(tb) == "done",
                timeout=6,
            )
            ma = self.get_task(ta)["gpu_metrics"]
            mb = self.get_task(tb)["gpu_metrics"]
            self.assertEqual(ma["mem_source"], "process")
            self.assertEqual(ma["peak_mem_mib"], 4200)
            self.assertEqual(mb["mem_source"], "process")
            self.assertEqual(mb["peak_mem_mib"], 9600)
        finally:
            self.stop_dispatcher(d)

    def test_job_groups_names_tags_and_after_group_fan_in(self):
        self.write_config(gpu_indices=[0, 1], tasks_per_gpu=2)
        out_log = self.work / "events.log"
        worker = self.write_script(
            "worker.sh",
            f'echo "work:$GPU_SCHEDULER_GROUP_ID:$GPU_SCHEDULER_TASK_NAME:$GPU_SCHEDULER_ARRAY_INDEX" >> "{out_log}"\n'
            "sleep 0.1\n",
        )
        agg = self.write_script(
            "agg.sh",
            f'echo "agg:$GPU_SCHEDULER_TASK_NAME" >> "{out_log}"\n',
        )

        d = self.start_dispatcher()
        try:
            res = self.run_cli(
                "gpu-enqueue", worker,
                "--array", "3",
                "--group", "sweep1",
                "--name", "run-{i}",
                "--tag", "resnet,v21",
            )
            arr_ids = res.stdout.strip().splitlines()
            self.assertEqual(len(arr_ids), 3)

            agg_id = self.run_cli(
                "gpu-enqueue", agg,
                "--after-group", "sweep1",
                "--name", "aggregate",
                "--tag", "eval",
            ).stdout.strip()

            self.run_cli("gpu-scheduler", "wait", "--group", "sweep1", "--timeout", "10s")
            self.run_cli("gpu-scheduler", "wait", agg_id, "--timeout", "10s")

            lines = out_log.read_text().splitlines()
            self.assertEqual(len(lines), 4)
            # Aggregator ran strictly after all 3 sweep1 workers.
            self.assertEqual(lines[-1], "agg:aggregate")
            self.assertTrue(all(l.startswith("work:sweep1:run-") for l in lines[:3]))

            # Verify gpu-status --group and --tag filters + groups summary + inspect.
            st_grp = json.loads(self.run_cli("gpu-status", "--group", "sweep1", "--json").stdout)
            self.assertEqual(len(st_grp["done"]), 3)
            st_tag = json.loads(self.run_cli("gpu-status", "--tag", "eval", "--json").stdout)
            self.assertEqual([t["id"] for t in st_tag["done"]], [agg_id])

            groups = json.loads(self.run_cli("gpu-scheduler", "groups", "--json").stdout)
            self.assertEqual(len(groups), 1)
            self.assertEqual(groups[0]["group_id"], "sweep1")
            self.assertEqual(groups[0]["done"], 3)
            self.assertEqual(groups[0]["tags"], ["resnet", "v21"])

            insp = self.run_cli("gpu-scheduler", "inspect", arr_ids[0]).stdout
            self.assertIn("Name        : run-0", insp)
            self.assertIn("Group       : sweep1", insp)
            self.assertIn("Tags        : resnet, v21", insp)
        finally:
            self.stop_dispatcher(d)

    def test_max_running_concurrency_cap_and_no_starvation(self):
        self.write_config(gpu_indices=[0, 1, 2, 3], tasks_per_gpu=1)
        gate = self.work / "cap.gate"
        s = self.write_script(
            "cap.sh",
            f'while [ ! -f "{gate}" ]; do sleep 0.05; done\n',
        )
        d = self.start_dispatcher()
        try:
            # 4 high-priority tasks capped at max_running=2, plus 2 lower-priority ungrouped tasks.
            sweep_ids = self.run_cli(
                "gpu-enqueue", s,
                "--array", "4",
                "--group", "capped",
                "--priority", "0",
                "--max-running", "2",
            ).stdout.strip().splitlines()
            other1 = self.run_cli("gpu-enqueue", s, "--priority", "10").stdout.strip()
            other2 = self.run_cli("gpu-enqueue", s, "--priority", "10").stdout.strip()

            self.wait_for(
                lambda: sum(self.task_state(t) == "running" for t in sweep_ids) == 2
                and self.task_state(other1) == "running"
                and self.task_state(other2) == "running",
                timeout=6,
            )
            time.sleep(0.2)
            # Capped group never exceeds 2 while lower-priority work ran on the other 2 GPUs!
            self.assertEqual(sum(self.task_state(t) == "running" for t in sweep_ids), 2)
            self.assertEqual(sum(self.task_state(t) == "queue" for t in sweep_ids), 2)

            # Release lower-priority tasks by killing them, then raise the cap dynamically with group-limit!
            self.run_cli("gpu-scheduler", "kill", other1)
            self.run_cli("gpu-scheduler", "kill", other2)
            self.wait_for(
                lambda: self.task_state(other1) == "failed" and self.task_state(other2) == "failed",
                timeout=5,
            )
            self.run_cli("gpu-scheduler", "group-limit", "capped", "off")
            self.wait_for(
                lambda: all(self.task_state(t) == "running" for t in sweep_ids),
                timeout=5,
            )

            gate.write_text("go\n")
            self.wait_for(
                lambda: all(self.task_state(t) == "done" for t in sweep_ids),
                timeout=6,
            )
        finally:
            self.stop_dispatcher(d)

    def test_bulk_delete_priority_kill_defer_and_retry(self):
        self.write_config(gpu_indices=[0, 1], tasks_per_gpu=1)
        gate = self.work / "bulk.gate"
        s = self.write_script(
            "bulk.sh",
            f'while [ ! -f "{gate}" ]; do sleep 0.05; done\n',
        )
        d = self.start_dispatcher()
        try:
            # 1. Pause dispatcher to test bulk priority & bulk delete cleanly.
            self.run_cli("gpu-scheduler", "pause")
            g1_ids = self.run_cli(
                "gpu-enqueue", s, "--array", "3", "--group", "g_del", "--tag", "t_del"
            ).stdout.strip().splitlines()
            self.run_cli("gpu-scheduler", "priority", "--tag", "t_del", "-5")
            for tid in g1_ids:
                self.assertEqual(self.get_task(tid)["priority"], -5)
            self.run_cli("gpu-delete", "--group", "g_del")
            for tid in g1_ids:
                self.assertIsNone(self.get_task(tid))

            # 2. Resume and enqueue 4 tasks in group g_kill (2 running, 2 queued); bulk kill kills all 4!
            self.run_cli("gpu-scheduler", "resume")
            g2_ids = self.run_cli(
                "gpu-enqueue", s, "--array", "4", "--group", "g_kill", "--tag", "t_kill"
            ).stdout.strip().splitlines()
            self.wait_for(
                lambda: sum(self.task_state(t) == "running" for t in g2_ids) == 2
                and sum(self.task_state(t) == "queue" for t in g2_ids) == 2,
                timeout=6,
            )
            self.run_cli("gpu-scheduler", "kill", "--group", "g_kill")
            self.wait_for(
                lambda: all(self.task_state(t) == "failed" for t in g2_ids),
                timeout=6,
            )

            # 3. Bulk retry --tag t_kill moves all 4 back to queue, then bulk defer pauses & requeues running ones.
            self.run_cli("gpu-scheduler", "retry", "--tag", "t_kill")
            self.wait_for(
                lambda: sum(self.task_state(t) == "running" for t in g2_ids) == 2,
                timeout=6,
            )
            self.run_cli("gpu-scheduler", "pause")
            self.run_cli("gpu-scheduler", "defer", "--tag", "t_kill")
            self.wait_for(
                lambda: all(self.task_state(t) == "queue" for t in g2_ids),
                timeout=6,
            )
        finally:
            self.stop_dispatcher(d)


if __name__ == "__main__":
    unittest.main()
