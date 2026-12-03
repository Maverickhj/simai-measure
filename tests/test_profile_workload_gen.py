"""CPU-only regression tests for simai_measure.profile_workload_gen (B3 & B4)."""
import json
from pathlib import Path
import tempfile
import unittest

from simai_measure.profile_workload_gen import (
    T1_SHA256,
    check_control_pair,
    check_one,
    load_rows,
    make_folded,
    make_native,
    sha,
)
from simai_measure.profile_workload_gen.replay import (
    default_analytical_bundle,
    default_ns3_bundle,
    default_simai_conf,
    default_topology,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAIN_SIM_ROOT = REPO_ROOT.parent


class TestProfileWorkloadGen(unittest.TestCase):
    def test_default_b1_assets_present_and_verified(self):
        self.assertTrue((default_ns3_bundle() / "bin/SimAI_simulator").is_file())
        self.assertTrue((default_analytical_bundle() / "bin/SimAI_analytical").is_file())
        topo = default_topology()
        self.assertTrue(topo.is_file())
        self.assertEqual(sha(topo), T1_SHA256)
        self.assertTrue(default_simai_conf().is_file())

    def test_fold_matches_archived_stage2_workload_byte_for_byte(self):
        src = (
            TRAIN_SIM_ROOT
            / "runs/q35-cg-ga-seq-replay-20261201T135201Z/ledgers/gsm8k-4096/replay/diagnostics/rank-0"
        )
        ref_ga4 = (
            TRAIN_SIM_ROOT
            / "runs/q35-cg-ga-seq-replay-20261201T135201Z/replays/gsm8k-4096/ga4/rank-0/workload.txt"
        )
        if not (src.is_dir() and ref_ga4.is_file()):
            self.skipTest("Archived Stage 2 gsm8k-4096 ledger/replay not present")

        with tempfile.TemporaryDirectory() as td:
            out_root = Path(td)
            nat = make_native(src, out_root / "ga1_native", case="gsm8k-4096")
            fld = make_folded(src, out_root / "ga4", ga=4, case="gsm8k-4096")
            self.assertEqual(len(load_rows(nat / "workload.txt")), 1157)
            self.assertEqual(len(load_rows(fld / "workload.txt")), 1157 * 4)
            self.assertEqual(sha(fld / "workload.txt"), sha(ref_ga4))

    def test_check_control_pair_on_archived_stage2_gsm8k_4096(self):
        base = TRAIN_SIM_ROOT / "runs/q35-cg-ga-seq-replay-20261201T135201Z/replays/gsm8k-4096"
        nat = base / "ga1_native/rank-0"
        fld = base / "ga1/rank-0"
        if not (nat.is_dir() and fld.is_dir()):
            self.skipTest("Archived Stage 2 gsm8k-4096 control replays not present")

        res = check_control_pair(nat, fld, backends=("analytical", "ns3"))
        self.assertEqual(res["delta_us"]["analytical"], 0.0)
        self.assertEqual(res["delta_us"]["ns3"], 0.0)
        self.assertTrue(res["folded"]["ns3"]["flow_check"]["one_to_one_completion"])
        self.assertEqual(res["folded"]["ns3"]["streams_injected"], 144)

    def test_check_fifo_4tuple_sport_wrap_on_archived_ga16(self):
        ga16 = (
            TRAIN_SIM_ROOT
            / "runs/q35-cg-ga-seq-replay-20261201T135201Z/replays/geometry3k-4096/ga16/rank-0"
        )
        if not ga16.is_dir():
            self.skipTest("Archived Stage 2 geometry3k-4096 ga16 replay not present")

        st = check_one(ga16, "ns3")
        fc = st["flow_check"]
        self.assertTrue(fc["one_to_one_completion"])
        self.assertEqual(fc["modeled_flows"], 387840)
        self.assertEqual(fc["reused_four_tuple_instances"], 125696)


if __name__ == "__main__":
    unittest.main()
