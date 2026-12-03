"""profile_workload_gen: Profile-based SimAI workload generation, GA folding, replay, and flow checking.

Pipeline:
  1. parse  : Kineto (shape) + nsys SQLite (timing) -> parsed-profile (kernels.csv + collectives.csv)
  2. encode : parsed-profile -> GA=1 SimAI workload.txt + rows.csv + compute/comm-only variants
  3. fold   : GA=1 workload + rows.csv -> GA=1_native control & GA=1/4/8/16 blocking-FWD folded workloads
  4. replay : run Analytical and/or optimized ns-3 in local /tmp overlay with zero NAS library reads
  5. check  : verify layer/compute conservation, stream/byte parity, and FIFO 4-tuple sport-wrap integrity
"""
from .check_ns3_flows import check_control_pair, check_one, check_traffic
from .replay import HEADER, T1_SHA256, load_rows, make_folded, make_native, run_backend, sha

__all__ = [
    "HEADER",
    "T1_SHA256",
    "check_control_pair",
    "check_one",
    "check_traffic",
    "load_rows",
    "make_folded",
    "make_native",
    "run_backend",
    "sha",
]
