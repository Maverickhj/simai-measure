"""CPU-only semantic regressions using real torch tensors and a Gloo call."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
from types import SimpleNamespace
import unittest

import torch
import torch.distributed as dist

from simai_measure.collective_measurement.capture import collective_fields
from simai_measure.parse_capture import Issues, meta, reconcile, shape_capture


class TestCollectiveCapture(unittest.TestCase):
    def setUp(self):
        self.group = SimpleNamespace(rank=lambda: 1, size=lambda: 4)

    def test_allreduce_dtype_and_reduction_come_from_arguments(self):
        tensor = torch.empty(7, dtype=torch.float64)
        opts = dist.AllreduceOptions()
        opts.reduceOp = dist.ReduceOp.MAX
        for arguments in (([tensor], opts), (tensor, dist.ReduceOp.MAX)):
            fields = collective_fields("allreduce", self.group, arguments, {})
            normalized = meta(fields)
            self.assertEqual(normalized["reduction"], "MAX")
            self.assertEqual(normalized["dtype"], "fp64")
            self.assertEqual(normalized["logical_bytes"], 56)
            self.assertEqual(normalized["placement"], "in_place")
        fields = collective_fields("allreduce", self.group, ([tensor],), {})
        self.assertEqual(fields["reduction"], "SUM")

    def test_allgather_full_output_bytes_and_keyword_order(self):
        src, dst = torch.empty(3, dtype=torch.bfloat16), torch.empty(12, dtype=torch.bfloat16)
        fields = collective_fields("_allgather_base", self.group, (), {"input_tensor": src, "output_tensor": dst})
        normalized = meta(fields)
        self.assertEqual((normalized["input_numel"], normalized["output_numel"], normalized["logical_bytes"]), (3, 12, 24))
        self.assertEqual(normalized["reduction"], "NONE")
        self.assertEqual(normalized["placement"], "out_of_place")

    def test_rank_slice_alias_is_not_confused_with_arbitrary_overlap(self):
        buffer = torch.empty(12)
        correct_slice, wrong_slice = buffer[3:6], buffer[:3]
        for method, args in (("_allgather_base", (buffer, correct_slice)),
                             ("_reduce_scatter_base", (correct_slice, buffer))):
            fields = collective_fields(method, self.group, args, {})
            self.assertEqual(fields["placement"], "in_place")
            self.assertEqual(fields["placement_evidence"], "contiguous_rank_slice_alias")
        fields = collective_fields("_allgather_base", self.group, (buffer, wrong_slice), {})
        self.assertEqual(fields["placement"], "unknown")

    def test_empty_noncontiguous_and_list_buffers_do_not_claim_native_placement(self):
        for method, args in (
            ("_allgather_base", (torch.empty(0), torch.empty(0))),
            ("_allgather_base", (torch.empty(24)[::2], torch.empty(3))),
            ("allgather", ([[torch.empty(3) for _ in range(4)]], [torch.empty(3)])),
        ):
            with self.subTest(method=method):
                fields = collective_fields(method, self.group, args, {})
                self.assertEqual(fields["placement"], "unknown")
                self.assertEqual(fields["graph_coverage"], "host_calls_only_replay_not_reconstructed")

    def test_mixed_dtypes_are_not_flattened_into_a_false_request(self):
        with self.assertRaisesRegex(ValueError, "mixed collective dtypes"):
            collective_fields("_allgather_base", self.group,
                              (torch.empty(12, dtype=torch.float32), torch.empty(3, dtype=torch.bfloat16)), {})

    def test_shape_parser_retains_evidence_without_fabricating_legacy_fields(self):
        fields = collective_fields("_allgather_base", self.group,
                                   (torch.empty(12), torch.empty(3)), {})
        collective = dict(fields, kind="collective", rank=1, step=6, seq=1,
                          invocation="layer@1", phase="fwd", group="TP", ranks=[0, 1, 2, 3])
        events = [
            dict(ph="X", cat="user_annotation", pid=1, tid=1, ts=0, dur=10,
                 name="SIMAI " + json.dumps(dict(kind="fb", rank=1, step=6))),
            dict(ph="X", cat="user_annotation", pid=1, tid=1, ts=1, dur=8,
                 name="SIMAI " + json.dumps(collective)),
            dict(ph="X", cat="cpu_op", pid=1, tid=1, ts=2, dur=1, name="record_param_comms",
                 args={"Collective name": "all_gather", "Process Group Description": "TP",
                       "Process Group Ranks": [0, 1, 2, 3], "dtype": "float", "In msg nelems": 3,
                       "Out msg nelems": 12}),
        ]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "rank-1.json"
            path.write_text(json.dumps(dict(distributedInfo=dict(rank=1), traceEvents=events)))
            issues = Issues()
            _, calls, _, _ = shape_capture(path, "case", "run", issues)
        self.assertEqual(issues.result(), {})
        self.assertEqual(calls[0]["logical_bytes"], 48)
        self.assertEqual(calls[0]["placement"], "out_of_place")
        self.assertEqual(calls[0]["placement_evidence"], "disjoint_contiguous_tensor_buffers")
        legacy = meta(dict(op="ALLGATHER", input_numel=3, output_numel=12, dtype="float"))
        self.assertEqual(legacy["placement"], "")
        self.assertEqual(legacy["graph_coverage"], "")

    def test_reconcile_rejects_changed_placement_between_captures(self):
        common = dict(meta(dict(op="ALLREDUCE", group="TP", ranks=[0], dtype="float",
                               reduction="SUM", input_numel=3, output_numel=3)),
                      rank=0, step=6, in_fb=1, phase="fwd", invocation="layer@1", seq=1,
                      marker_seq=1, launch_ns=100, gpu_ns=1, shape_event_id=1)
        issues = Issues()
        reconcile([dict(common, placement="in_place")], [dict(common, placement="out_of_place")], issues)
        self.assertEqual(issues.count["logical argument mismatch"], 1)

    def test_real_process_group_call_emits_marker_and_restores_hooks(self):
        # The subprocess isolates PyTorch's global distributed state from the suite.
        code = textwrap.dedent('''
            from contextlib import ExitStack
            import json
            from types import SimpleNamespace
            import torch
            import torch.distributed as dist
            from simai_measure.collective_measurement.capture import install_collective_capture
            from simai_measure.train_capture import Trace
            dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
            try:
                original = dist.ProcessGroup.allreduce
                trace = Trace("shape", 0, 6, "pack", SimpleNamespace(tp=dist.group.WORLD))
                tensor = torch.tensor([3.0, 5.0])
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profiler:
                    with ExitStack() as stack:
                        install_collective_capture(stack, trace)
                        dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
                        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
                assert dist.ProcessGroup.allreduce is original
                assert tensor.tolist() == [3.0, 5.0]
                calls = [json.loads(event.name[len("SIMAI "):]) for event in profiler.events()
                         if event.name.startswith("SIMAI ")]
                print("CAPTURE_RESULT=" + json.dumps(calls))
            finally:
                dist.destroy_process_group()
        ''')
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        rows = json.loads(next(line.removeprefix("CAPTURE_RESULT=") for line in result.stdout.splitlines()
                               if line.startswith("CAPTURE_RESULT=")))
        self.assertEqual([row["seq"] for row in rows], [1, 2])
        self.assertEqual([row["reduction"] for row in rows], ["MAX", "SUM"])
        self.assertEqual([row["input_numel"] for row in rows], [2, 2])
        self.assertTrue(all(row["placement"] == "in_place" for row in rows))


if __name__ == "__main__":
    unittest.main()
