"""CPU orchestration tests with deliberately synthetic subprocess outputs.

These fixtures test staging, archival, failure propagation and reuse, not SimAI
costs. run_comm_latency_replay_smoke.py separately invokes the real public CLI
and real Analytical binary using the shared measured 14-key fixture.
"""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from simai_measure.profile_workload_gen import cli, replay


class ReplayFixture:
    def __init__(self, root: Path):
        self.root = root
        self.work = root / "replay"
        self.work.mkdir()
        self.workload = self.work / "workload.txt"
        self.workload.write_text(
            replay.HEADER + "\n2\n"
            "first -1 0 ALLREDUCE 1048576 0 NONE 0 0 NONE 0 0\n"
            "second -1 0 ALLGATHER 2097152 0 NONE 0 0 NONE 0 0\n"
        )
        self.bundle = root / "bundle"
        (self.bundle / "bin").mkdir(parents=True)
        for name in ("SimAI_analytical", "SimAI_simulator"):
            (self.bundle / "bin" / name).write_bytes(b"isolated unit-test binary identity\n")
        (self.bundle / "lib").mkdir()
        self.library = self.bundle / "lib/libtest.so"
        self.library.write_bytes(b"isolated unit-test library identity\n")
        self.astra = root / "astra"
        ratio_dir = self.astra / "inputs/ratio"
        ratio_dir.mkdir(parents=True)
        self.ratio = ratio_dir / "nvlink_ratio.csv"
        self.ratio.write_text("fixture ratio contents\n")
        self.table = root / "latency.csv"
        self.table.write_text("group,nranks,op,bytes,latency_ns\nTP,4,AR,1048576,10001\n")
        self.manifest = root / "manifest.json"
        self.manifest.write_text('{"provenance":"isolated unit-test input"}\n')
        self.topology = root / "topology"
        self.topology.write_text("isolated unit-test topology\n")
        self.flow = root / "flow.txt"
        self.flow.write_text("0\n")
        self.trace = root / "trace.txt"
        self.trace.write_text("0\n")
        self.conf = root / "SimAI.conf"
        self.conf.write_text(f"FLOW_FILE {self.flow}\nTRACE_FILE {self.trace}\n")
        self.kwargs = dict(
            analytical_bundle=self.bundle, ns3_bundle=self.bundle,
            astra_dir=self.astra, topology=self.topology, conf_template=self.conf,
        )
        self.calls = []
        self.returncode = 0
        self.partial = False
        self.before_output = None

    def subprocess(self, cmd, *, cwd, env, stdout, stderr):
        """Emulate only the output contract needed by the orchestration layer."""
        self.calls.append((cmd, cwd, env))
        if self.before_output is not None:
            self.before_output(cmd)
        ns3 = Path(cmd[0]).name == "SimAI_simulator"
        result = cwd / ("ncclFlowModel_EndToEnd.csv" if ns3 else "results/case-EndToEnd.csv")
        rows = replay.load_rows(Path(cmd[cmd.index("-w") + 1]))
        if self.partial:
            rows = rows[:1]
        result.write_text("layer_name,fixture_value\n" + "".join(f"{r[0]},1\n" for r in rows) + ("SUM,2\n" if ns3 and not self.partial else ""))
        if ns3:
            (cwd / "ncclFlowModel_detailed_flows.csv").write_text("synthetic flow detail\n")
        stdout.write("isolated orchestration fixture, not real SimAI output\n")
        return subprocess.CompletedProcess(cmd, self.returncode)

    def run(self, **kwargs):
        return replay.run_backend("analytical", self.work, **(self.kwargs | kwargs))

    def metadata(self, backend="analytical"):
        return json.loads((self.work / backend / "metadata.json").read_text())


class TestReplayOrchestration(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.fx = ReplayFixture(Path(self.temp.name))
        patcher = patch.object(replay.subprocess, "run", side_effect=self.fx.subprocess)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_archives_actual_staged_inputs_not_mutated_sources(self):
        table_bytes = self.fx.table.read_bytes()
        workload_hash = replay.sha(self.fx.workload)
        binary_hash = replay.sha(self.fx.bundle / "bin/SimAI_analytical")
        table_hash = replay.sha(self.fx.table)

        def mutate_sources(cmd):
            staged_table = Path(cmd[cmd.index("--comm-latency-table") + 1])
            self.assertNotEqual(staged_table, self.fx.table)
            self.assertEqual(staged_table.read_bytes(), table_bytes)
            self.fx.table.write_text("producer replaced source after staging\n")
            self.fx.workload.write_text("producer replaced source after staging\n")
            (self.fx.bundle / "bin/SimAI_analytical").write_bytes(b"new binary")

        self.fx.before_output = mutate_sources
        result = self.fx.run(comm_latency_table=self.fx.table)
        meta = self.fx.metadata()
        archive = Path(result["archived_at"])
        self.assertEqual((archive / "comm-latency.csv").read_bytes(), table_bytes)
        self.assertEqual(meta["workload_sha256"], workload_hash)
        self.assertEqual(meta["executable_sha256"], binary_hash)
        self.assertEqual(meta["comm_latency_table"]["sha256"], table_hash)
        self.assertEqual(meta["identity"], result["identity"])
        self.assertEqual(meta["mode"], "measured-table")
        self.assertEqual(meta["comm_latency_table"]["source"], str(self.fx.table))
        self.assertEqual((archive / "comm-latency-manifest.json").read_bytes(), self.fx.manifest.read_bytes())
        self.assertEqual(replay.sha(archive / "workload.txt"), workload_hash)
        self.assertFalse(Path(meta["commands"][0][0]).exists())
        self.assertFalse(Path(meta["comm_latency_table"]["local_path"]).exists())
        self.assertIn("--comm-latency-table", (archive / "command.txt").read_text())
        self.assertEqual((archive / "command.txt").read_bytes(), (self.fx.work / "analytical-command.txt").read_bytes())
        for name, digest in meta["files_sha256"].items():
            self.assertEqual(replay.sha(archive / name), digest)

    def test_formula_and_identical_reuse_then_explicit_rerun(self):
        first = self.fx.run()
        self.assertNotIn("--comm-latency-table", self.fx.calls[0][0])
        self.assertEqual(self.fx.metadata()["mode"], "formula")
        self.assertIsNone(first["identity"]["comm_latency_table_sha256"])
        self.assertEqual(self.fx.run(), first)
        self.assertEqual(len(self.fx.calls), 1)
        self.fx.run(skip_if_complete=False)
        self.assertEqual(len(self.fx.calls), 2)

    def test_table_identity_uses_contents_not_source_path(self):
        first = self.fx.run(comm_latency_table=self.fx.table)
        alias = self.fx.root / "another-table.csv"
        alias.write_bytes(self.fx.table.read_bytes())
        self.assertEqual(self.fx.run(comm_latency_table=alias), first)
        self.assertEqual(len(self.fx.calls), 1)

    def test_changed_successful_identities_require_new_directory(self):
        mutations = {
            "table": lambda f: f.table.write_text(f.table.read_text().replace("10001", "20002")),
            "workload": lambda f: f.workload.write_text(f.workload.read_text().replace("first -1 0", "first -1 5")),
            "binary": lambda f: (f.bundle / "bin/SimAI_analytical").write_bytes(b"changed binary"),
            "library": lambda f: f.library.write_bytes(b"changed library"),
            "ratios": lambda f: f.ratio.write_text("changed formula ratios\n"),
            "mode": lambda f: None,
            "bandwidth": lambda f: None,
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name), tempfile.TemporaryDirectory() as td:
                fx = ReplayFixture(Path(td))
                with patch.object(replay.subprocess, "run", side_effect=fx.subprocess):
                    fx.run(comm_latency_table=fx.table)
                    before = (fx.work / "analytical-exit.json").read_bytes()
                    archived_table = (fx.work / "analytical/comm-latency.csv").read_bytes()
                    mutate(fx)
                    kwargs = dict(comm_latency_table=None if name == "mode" else fx.table)
                    if name == "bandwidth":
                        kwargs["nv_gibps"] = 999
                    for skip in (True, False):
                        with self.assertRaisesRegex(FileExistsError, "new replay directory"):
                            fx.run(skip_if_complete=skip, **kwargs)
                    self.assertEqual(len(fx.calls), 1)
                    self.assertEqual((fx.work / "analytical-exit.json").read_bytes(), before)
                    self.assertEqual((fx.work / "analytical/comm-latency.csv").read_bytes(), archived_table)

    def test_changed_ns3_parameters_and_inputs_do_not_reuse(self):
        replay.run_backend("ns3", self.fx.work, **self.fx.kwargs)
        for kwargs in ({"threads": 2}, {"trace_schedule": False}, {"send_lat_ns": 17}):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(FileExistsError, "new replay directory"):
                replay.run_backend("ns3", self.fx.work, **(self.fx.kwargs | kwargs))
        for source in (self.fx.topology, self.fx.conf, self.fx.flow, self.fx.trace):
            contents = source.read_text()
            # All remain syntactically acceptable orchestration inputs.
            source.write_text(contents + "\n")
            with self.subTest(source=source), self.assertRaisesRegex(FileExistsError, "new replay directory"):
                replay.run_backend("ns3", self.fx.work, **self.fx.kwargs)
            source.write_text(contents)
        self.assertEqual(len(self.fx.calls), 1)

    def test_legacy_success_and_orphan_success_are_protected(self):
        exit_file = self.fx.work / "analytical-exit.json"
        exit_file.write_text('{"returncode":0}\n')
        with self.assertRaisesRegex(FileExistsError, "missing input identity"):
            self.fx.run()
        self.assertFalse(self.fx.calls)
        exit_file.unlink()
        self.fx.run()
        exit_file.unlink()
        self.fx.ratio.write_text("changed input\n")
        with self.assertRaisesRegex(FileExistsError, "new replay directory"):
            self.fx.run()
        self.assertEqual(len(self.fx.calls), 1)

    def test_missing_or_corrupted_archive_is_not_reused(self):
        self.fx.run(comm_latency_table=self.fx.table)
        damaged = (
            "results/case-EndToEnd.csv", "sim.log", "comm-latency.csv",
            "workload.txt", "command.txt", "metadata.json",
        )
        for name in damaged:
            with self.subTest(name=name):
                (self.fx.work / "analytical" / name).unlink()
                before = len(self.fx.calls)
                self.fx.run(comm_latency_table=self.fx.table)
                self.assertEqual(len(self.fx.calls), before + 1)
        result_file = self.fx.work / "analytical/results/case-EndToEnd.csv"
        result_file.write_text("layer_name,fixture_value\nfirst,1\n")
        # Even updating its digest must not turn an incomplete result into success.
        meta_file = self.fx.work / "analytical/metadata.json"
        meta = self.fx.metadata()
        meta["files_sha256"]["results/case-EndToEnd.csv"] = replay.sha(result_file)
        meta_file.write_text(json.dumps(meta))
        before = len(self.fx.calls)
        self.fx.run(comm_latency_table=self.fx.table)
        self.assertEqual(len(self.fx.calls), before + 1)

    def test_partial_outputs_fail_and_archive_evidence(self):
        for rc in (0, 43):
            with self.subTest(backend_returncode=rc):
                self.fx.returncode = rc
                self.fx.partial = True
                with self.assertRaisesRegex(RuntimeError, "failed"):
                    self.fx.run(comm_latency_table=self.fx.table)
                exit_rec = json.loads((self.fx.work / "analytical-exit.json").read_text())
                meta = self.fx.metadata()
                self.assertNotEqual(exit_rec["returncode"], 0)
                self.assertEqual(exit_rec["backend_returncode"], rc)
                self.assertEqual(meta["status"], "failed")
                self.assertEqual(meta["backend_returncode"], rc)
                self.assertTrue((self.fx.work / "analytical/comm-latency.csv").is_file())
                self.assertTrue((self.fx.work / "analytical/results/case-EndToEnd.csv").is_file())
        self.fx.returncode = 0
        self.fx.partial = False
        self.assertEqual(self.fx.run(comm_latency_table=self.fx.table)["returncode"], 0)
        self.assertEqual(len(self.fx.calls), 3)

    def test_nonzero_backend_with_complete_csv_is_not_success_or_fallback(self):
        self.fx.returncode = 2
        with self.assertRaisesRegex(RuntimeError, "backend rc=2"):
            self.fx.run(comm_latency_table=self.fx.table)
        self.assertEqual(len(self.fx.calls), 1)
        self.assertEqual(self.fx.metadata()["status"], "failed")
        self.assertEqual(self.fx.metadata()["returncode"], 2)
        self.assertIn("--comm-latency-table", self.fx.calls[0][0])

    def test_missing_table_and_ns3_only_rejected_before_launch(self):
        with self.assertRaises(FileNotFoundError):
            self.fx.run(comm_latency_table=self.fx.root / "absent.csv")
        with self.assertRaisesRegex(ValueError, "requires the analytical"):
            replay.run_backend("ns3", self.fx.work, comm_latency_table=self.fx.table, **self.fx.kwargs)
        with self.assertRaisesRegex(ValueError, "requires the analytical"):
            replay.replay_batch([("ns3", self.fx.work)], comm_latency_table=self.fx.table, **self.fx.kwargs)
        self.assertFalse(self.fx.calls)
        self.assertFalse((self.fx.work / "analytical-exit.json").exists())

    def test_batch_routes_table_only_to_analytical_and_propagates_failure(self):
        jobs = [("analytical", self.fx.work), ("ns3", self.fx.work)]
        result = replay.replay_batch(jobs, workers=2, comm_latency_table=self.fx.table, **self.fx.kwargs)
        self.assertEqual(set(result), {f"{self.fx.work}:analytical", f"{self.fx.work}:ns3"})
        for cmd, _, _ in self.fx.calls:
            self.assertEqual("--comm-latency-table" in cmd, Path(cmd[0]).name == "SimAI_analytical")
        self.assertEqual(self.fx.metadata("ns3")["mode"], "ns3")
        self.assertIsNone(self.fx.metadata("ns3")["identity"]["comm_latency_table_sha256"])
        self.assertFalse((self.fx.work / "ns3/comm-latency.csv").exists())
        # An Analytical failure must still fail the whole batch, not return ns-3's success alone.
        (self.fx.work / "analytical/results/case-EndToEnd.csv").unlink()
        ns3_exit = (self.fx.work / "ns3-exit.json").read_bytes()
        self.fx.returncode = 7
        with self.assertRaisesRegex(RuntimeError, "Replay batch errors"):
            replay.replay_batch(jobs, workers=2, comm_latency_table=self.fx.table, **self.fx.kwargs)
        self.assertEqual((self.fx.work / "ns3-exit.json").read_bytes(), ns3_exit)
        self.assertEqual(len(self.fx.calls), 3)

    def test_cli_dispatches_table_and_rejects_ns3_only(self):
        argv = ["replay", "--replay-dir", str(self.fx.work), "--analytical-bundle", str(self.fx.bundle),
                "--comm-latency-table", str(self.fx.table), "--backends", "analytical"]
        with patch.object(replay, "default_astra_dir", return_value=self.fx.astra), contextlib.redirect_stdout(io.StringIO()):
            cli.main(argv)
        self.assertEqual(self.fx.metadata()["mode"], "measured-table")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            cli.main(argv[:-1] + ["ns3"])
        self.assertEqual(error.exception.code, 2)
        self.assertEqual(len(self.fx.calls), 1)
        with (
            patch.object(replay, "default_astra_dir", return_value=self.fx.astra),
            patch.object(replay, "default_simai_conf", return_value=self.fx.conf),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            cli.main(argv[:-1] + [
                "analytical,ns3", "--ns3-bundle", str(self.fx.bundle),
                "--topology", str(self.fx.topology), "--workers", "1",
            ])
        self.assertEqual(len(self.fx.calls), 2)
        self.assertNotIn("--comm-latency-table", self.fx.calls[-1][0])
        self.assertEqual(self.fx.metadata("ns3")["status"], "complete")

    def test_changed_execution_environment_does_not_reuse(self):
        with patch.dict("os.environ", {"OMP_NUM_THREADS": "1"}):
            self.fx.run()
        with patch.dict("os.environ", {"OMP_NUM_THREADS": "2"}):
            with self.assertRaisesRegex(FileExistsError, "new replay directory"):
                self.fx.run()
        self.assertEqual(len(self.fx.calls), 1)


if __name__ == "__main__":
    unittest.main()
