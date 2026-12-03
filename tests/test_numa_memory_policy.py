"""CPU-only tests for independent affinity and inherited memory policy."""
import ctypes
import errno
import json
import os
import unittest
from unittest.mock import Mock, patch

from simai_measure import numa_rank_exec as numa


class TestNumaMemoryPolicy(unittest.TestCase):
    def plan(self, mode="local_wide"):
        return numa.compute_rank_binding(
            mode, 0, [("gpu0", 0)], {0: [2, 3, 4], 1: [5, 6, 7]},
        )

    def test_invalid_or_missing_node_rejected_before_affinity_changes(self):
        plan = self.plan()
        with patch.object(numa.os, "sched_setaffinity") as affinity:
            with self.assertRaisesRegex(ValueError, "expected on or off"):
                numa.exec_rank(plan, "/python", ["train.py"], "yes")
            with self.assertRaisesRegex(ValueError, "explicit nonnegative mem_node"):
                numa.exec_rank(dict(plan, mem_node=None), "/python", ["train.py"], "on")
            affinity.assert_not_called()
        self.assertEqual(numa.plan_memory_policy(dict(plan, mem_node=None), "off")["policy"], "inherit")

    def test_syscall_off_retains_parent_binding_and_cpu_plan(self):
        for mode in ("local", "local_wide", "cross_r2", "split_r2"):
            for switch in ("on", "off"):
                with self.subTest(mode=mode, membind=switch):
                    plan = self.plan(mode)
                    state = dict(policy="bind", nodes=[1])
                    def apply(node):
                        state.update(policy="bind", nodes=[node])
                    with (patch.dict(os.environ, {}, clear=True),
                          patch.object(numa.shutil, "which", return_value=None),
                          patch.object(numa.os, "sched_setaffinity") as affinity,
                          patch.object(numa, "apply_mempolicy_bind", side_effect=apply) as bind,
                          patch.object(numa, "read_memory_policy", side_effect=lambda: dict(state)),
                          patch.object(numa.os, "execv") as execute):
                        numa.exec_rank(plan, "/python", ["train.py"], switch)
                        record = numa.memory_policy_record()
                        affinity.assert_called_once_with(0, {2, 3, 4})
                        execute.assert_called_once_with("/python", ["/python", "train.py"])
                        self.assertEqual(record["effective"]["nodes"], [0] if switch == "on" else [1])
                        self.assertEqual(record["applied"]["policy"], "bind" if switch == "on" else "inherit")
                        if switch == "off":
                            bind.assert_not_called()

    def test_numactl_off_omits_memory_options_but_keeps_cpu_binding(self):
        commands = {}
        for switch in ("on", "off"):
            with (patch.dict(os.environ, {}, clear=True),
                  patch.object(numa.shutil, "which", return_value="/numactl"),
                  patch.object(numa.os, "sched_setaffinity") as affinity,
                  patch.object(numa, "apply_mempolicy_bind") as bind,
                  patch.object(numa.os, "execv") as execute):
                numa.exec_rank(self.plan(), "/python", ["train.py"], switch)
                commands[switch] = execute.call_args.args[1]
                record = json.loads(os.environ["SIMAI_NUMA_MEMORY_POLICY"])
                self.assertEqual(record["applied"]["policy"], "bind" if switch == "on" else "inherit")
                self.assertEqual(record["effective"]["policy"], "unknown")
                affinity.assert_not_called()
                bind.assert_not_called()
        self.assertEqual(commands["off"], ["/numactl", "--physcpubind=2-4", "/python", "train.py"])
        self.assertEqual(commands["on"], ["/numactl", "--physcpubind=2-4", "--membind=0", "/python", "train.py"])

    def test_unbound_preserves_parent_cpu_and_memory_for_both_switches(self):
        for switch in ("on", "off"):
            with (patch.dict(os.environ, {}, clear=True),
                  patch.object(numa.shutil, "which") as which,
                  patch.object(numa.os, "sched_setaffinity") as affinity,
                  patch.object(numa, "apply_mempolicy_bind") as bind,
                  patch.object(numa, "read_memory_policy", return_value=dict(policy="bind", nodes=[1])),
                  patch.object(numa.os, "execv") as execute):
                numa.exec_rank(self.plan("unbound"), "/python", ["train.py"], switch)
                record = numa.memory_policy_record()
                self.assertEqual(record["requested"], switch)
                self.assertEqual(record["applied"]["policy"], "inherit")
                self.assertEqual(record["effective"]["nodes"], [1])
                execute.assert_called_once_with("/python", ["/python", "train.py"])
                which.assert_not_called()
                affinity.assert_not_called()
                bind.assert_not_called()

    def test_binding_failure_never_executes_training(self):
        with (patch.dict(os.environ, {}, clear=True),
              patch.object(numa.shutil, "which", return_value=None),
              patch.object(numa.os, "sched_setaffinity"),
              patch.object(numa, "apply_mempolicy_bind", side_effect=OSError(errno.EPERM, "denied")),
              patch.object(numa.os, "execv") as execute):
            with self.assertRaises(OSError):
                numa.exec_rank(self.plan(), "/python", ["train.py"], "on")
            execute.assert_not_called()
            self.assertNotIn("SIMAI_NUMA_MEMORY_POLICY", os.environ)

    def test_mempolicy_masks_support_nodes_beyond_first_word(self):
        observed = {}
        def syscall(number, mode, mask, maxnode):
            observed.update(number=number.value, mode=mode.value, words=list(mask), maxnode=maxnode.value)
            return 0
        with (patch.object(numa.platform, "machine", return_value="x86_64"),
              patch.object(numa.ctypes, "CDLL", return_value=Mock(syscall=syscall))):
            numa.apply_mempolicy_bind(70)
        self.assertEqual(observed, dict(number=238, mode=2, words=[0, 64], maxnode=128))

    def test_query_failure_is_unknown_not_allowed_nodes_or_default(self):
        with (patch.object(numa.platform, "machine", return_value="x86_64"),
              patch.object(numa.Path, "read_text", return_value="0-1"),
              patch.object(numa.ctypes, "CDLL", return_value=Mock(syscall=Mock(return_value=-1))),
              patch.object(numa.ctypes, "get_errno", return_value=errno.EPERM)):
            record = numa.read_memory_policy()
        self.assertEqual(record["policy"], "unknown")
        self.assertIsNone(record["nodes"])
        self.assertEqual(record["errno"], errno.EPERM)

    def test_effective_query_decodes_actual_policy_and_node_mask(self):
        def syscall(number, mode, mask, maxnode, address, flags):
            self.assertEqual(number.value, 239)
            self.assertEqual(flags.value, 0)
            ctypes.cast(mode, ctypes.POINTER(ctypes.c_int))[0] = 2
            mask[0] = 2
            return 0
        with (patch.object(numa.platform, "machine", return_value="x86_64"),
              patch.object(numa.Path, "read_text", return_value="0-1"),
              patch.object(numa.ctypes, "CDLL", return_value=Mock(syscall=syscall))):
            record = numa.read_memory_policy()
        self.assertEqual(record["policy"], "bind")
        self.assertEqual(record["nodes"], [1])
        self.assertEqual(record["scope"], "calling_thread")


if __name__ == "__main__":
    unittest.main()
