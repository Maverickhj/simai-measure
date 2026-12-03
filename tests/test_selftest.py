"""CPU-only regression tests for simai-measure v2."""
import json
from pathlib import Path
import sqlite3
import subprocess
import tempfile
import unittest

from simai_measure import __version__
from simai_measure.env_audit import discover_physical_cores, is_bench_cmd, parse_cpulist
from simai_measure.numa_rank_exec import compute_rank_binding, format_cpu_list, parse_cpu_range
from simai_measure.parse_nsys_sym import parse_sqlite, parse_step_range, union_ns

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestSimaiMeasureSelfTest(unittest.TestCase):
    def test_version(self):
        self.assertEqual(__version__, "2.0.0")

    def test_cpulist_and_formatting(self):
        self.assertEqual(parse_cpulist("0-3,8,10-11"), [0, 1, 2, 3, 8, 10, 11])
        self.assertEqual(parse_cpu_range("56-58,60"), [56, 57, 58, 60])
        self.assertEqual(format_cpu_list([3, 1, 2, 0, 8, 10, 11]), "0-3,8,10-11")
        self.assertEqual(format_cpu_list([]), "")

    def test_env_audit_bench_whitelist(self):
        self.assertTrue(is_bench_cmd("python3 /opt/scripts/gpu_tensor_bench.py --gpus 0,1"))
        self.assertTrue(is_bench_cmd("/usr/local/bin/gpu_burn 600"))
        self.assertTrue(is_bench_cmd("/usr/local/bin/gpu_burn"))
        # Must NEVER match watchdog, audit scripts, or real training jobs
        self.assertFalse(is_bench_cmd("python3 /opt/scripts/gpu_tensor_watchdog.py"))
        self.assertFalse(is_bench_cmd("python3 -m simai_measure.env_audit clean-gpu"))
        self.assertFalse(is_bench_cmd("python3 scripts/training/run_recipe.py --recipe qwen35"))

    def test_discover_physical_cores_runs(self):
        cores = discover_physical_cores()
        self.assertGreater(len(cores), 0)
        primaries = [c[0] for c in cores]
        self.assertEqual(len(primaries), len(set(primaries)))

    def test_numa_rank_binding_modes(self):
        node_cores = {0: list(range(0, 56)), 1: list(range(56, 112))}
        # Single-socket GPU0-3 on NUMA 0
        gpu_numas = [(f"gpu{i}@0000:0{i}:00.0", 0) for i in range(4)]

        lw = compute_rank_binding("local_wide", 1, gpu_numas, node_cores)
        self.assertEqual(lw["cpu_spec"], "0-55")
        self.assertEqual(lw["mem_node"], 0)

        loc0 = compute_rank_binding("local", 0, gpu_numas, node_cores)
        loc3 = compute_rank_binding("local", 3, gpu_numas, node_cores)
        self.assertEqual(loc0["cpu_spec"], "0-13")
        self.assertEqual(loc3["cpu_spec"], "42-55")

        ub = compute_rank_binding("unbound", 2, gpu_numas, node_cores)
        self.assertIsNone(ub["cpus"])
        self.assertIn("mode=unbound", ub["binding_str"])

        c1 = compute_rank_binding("cross_r2", 2, gpu_numas, node_cores)
        self.assertEqual(c1["mem_node"], 1)
        self.assertEqual(c1["cpu_spec"], "56-69")

        c2 = compute_rank_binding("split_r2", 2, gpu_numas, node_cores)
        self.assertEqual(c2["mem_node"], 0)
        self.assertEqual(c2["cpu_spec"], "28-41")
        self.assertEqual(c2["split_bwd_cpus"], "56-69")

        # Split-socket GPU2-5 (2 on NUMA 0, 2 on NUMA 1)
        split_gpus = [("gpu2@a", 0), ("gpu3@b", 0), ("gpu4@c", 1), ("gpu5@d", 1)]
        sp2 = compute_rank_binding("local_wide", 2, split_gpus, node_cores)
        self.assertEqual(sp2["cpu_spec"], "56-111")
        self.assertEqual(sp2["mem_node"], 1)

    def test_parse_nsys_sym_helpers_and_synthetic_sqlite(self):
        self.assertEqual(union_ns([(0, 10), (5, 15), (20, 30)]), 25)
        self.assertEqual(parse_step_range("6..10"), [6, 7, 8, 9, 10])
        self.assertEqual(parse_step_range("4,6-8"), [4, 6, 7, 8])

        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "timeline.sqlite"
            con = sqlite3.connect(str(db))
            cur = con.cursor()
            cur.executescript(
                """
                CREATE TABLE StringIds (id INTEGER, value TEXT);
                CREATE TABLE NVTX_EVENTS (text TEXT, start INTEGER, end INTEGER, globalTid INTEGER);
                CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (globalPid INTEGER, start INTEGER, end INTEGER, shortName INTEGER, graphId INTEGER);
                CREATE TABLE CUPTI_ACTIVITY_KIND_GRAPH_TRACE (globalPid INTEGER, start INTEGER, end INTEGER, graphId INTEGER);
                CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (globalPid INTEGER, start INTEGER, end INTEGER, copyKind INTEGER, bytes INTEGER);
                CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (globalTid INTEGER, start INTEGER, end INTEGER, nameId INTEGER);
                """
            )
            cur.executemany(
                "INSERT INTO StringIds VALUES (?, ?)",
                [(1, "gemm_kernel"), (2, "ncclDevKernel_AllReduce"), (3, "cudaGraphLaunch_v10000")],
            )
            for rank in range(4):
                pid = 100 + rank
                gtid = pid << 24
                # Step 6 FB window: [1_000_000, 11_000_000] = 10.0 ms
                cur.execute(
                    "INSERT INTO NVTX_EVENTS VALUES (?, ?, ?, ?)",
                    (f"SIMAI_CLEAN step=6 rank={rank} kind=fb", 1_000_000, 11_000_000, gtid),
                )
                # 2 ms eager compute + 1 ms eager NCCL + 5 ms graph = 8 ms busy (80%)
                cur.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?, ?)", (gtid, 1_000_000, 3_000_000, 1, 0))
                cur.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?, ?)", (gtid, 3_000_000, 4_000_000, 2, 0))
                cur.execute("INSERT INTO CUPTI_ACTIVITY_KIND_GRAPH_TRACE VALUES (?, ?, ?, ?)", (gtid, 5_000_000, 10_000_000, 42))
                cur.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?, ?)", (gtid, 4_900_000, 4_910_000, 3))
                cur.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?, ?, ?, ?, ?)", (gtid, 4_100_000, 4_105_000, 2, 8))
            con.commit()
            con.close()

            res = parse_sqlite(db, steps=[6], world_size=4)
            self.assertAlmostEqual(res["fb_ms"], 10.0, places=3)
            self.assertAlmostEqual(res["busy_pct"], 80.0, places=3)
            self.assertAlmostEqual(res["idle_ms"], 2.0, places=3)
            self.assertEqual(res["graph_cnt"], 1)
            self.assertEqual(res["glaunch_cnt"], 1)
            self.assertEqual(res["eager_comp_cnt"], 1)
            self.assertEqual(res["eager_nccl_cnt"], 1)
            self.assertEqual(res["d2h_cnt"], 1)

    def test_parse_nsys_sym_matches_archived_stage2_trace(self):
        archived_db = (
            REPO_ROOT.parent
            / "runs/q35-cg-ga-seq-replay-20261201T135201Z/results/gsm8k-1024/cg_ga1_nsys_sym/timeline.sqlite"
        )
        archived_summary = (
            REPO_ROOT.parent / "runs/q35-cg-ga-seq-replay-20261201T135201Z/analysis/nsys_sym_summary.json"
        )
        if not (archived_db.exists() and archived_summary.exists()):
            self.skipTest("Archived Stage 2 nsys_sym trace not present")

        expected = next(
            row
            for row in json.loads(archived_summary.read_text(encoding="utf-8"))
            if row["case"] == "gsm8k-1024" and row["ga"] == 1
        )
        got = parse_sqlite(archived_db, steps=[6, 7, 8, 9, 10], world_size=4)
        for key in ("fb_ms", "busy_pct", "idle_ms", "graph_cnt", "glaunch_cnt", "graph_ms", "eager_comp_cnt", "eager_nccl_cnt", "d2h_cnt"):
            self.assertEqual(got[key], expected[key], f"mismatch on {key}: got={got[key]} expected={expected[key]}")

    def test_shell_scripts_syntax(self):
        for sh in [REPO_ROOT / "scripts/run_train.sh"]:
            r = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, f"bash -n failed for {sh}: {r.stderr}")


if __name__ == "__main__":
    unittest.main()
