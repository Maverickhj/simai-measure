#!/usr/bin/env python3
"""Unified CLI for profile_workload_gen: parse -> encode -> fold -> replay -> check."""
import argparse
import json
from pathlib import Path
import sys

from . import check_ns3_flows
from .replay import (
    DEFAULT_ANALYTICAL_NV_GIBPS,
    T1_SHA256,
    default_analytical_bundle,
    default_ns3_bundle,
    default_topology,
    make_folded,
    make_native,
    replay_batch,
    run_backend,
)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="simai-profile-wlgen",
        description="Profile-based SimAI workload generator (Kineto+nsys -> parsed-profile -> workload -> replay -> check)",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    # 1. parse (delegates to simai_measure.parse_capture)
    sub.add_parser("parse", help="Parse Kineto + nsys captures into parsed-profile (forwards args to parse_capture)")

    # 2. encode (delegates to profile_workload_gen.encode)
    sub.add_parser("encode", help="Encode parsed-profile into GA=1 SimAI workload.txt (forwards args to encode.py)")

    # 3. fold
    p_fold = sub.add_parser("fold", help="Generate GA=1 native control and/or GA-folded blocking-FWD workloads")
    p_fold.add_argument("--src", type=Path, required=True, help="Encoded single-microbatch dir (workload.txt + rows.csv + representability.json + capture.json)")
    p_fold.add_argument("--out-root", type=Path, required=True, help="Output parent directory (writes ga1_native/ and ga<G>/)")
    p_fold.add_argument("--case", default="", help="Optional case label")
    p_fold.add_argument("--gas", default="1,4,8,16", help="Comma-separated GA list (default: 1,4,8,16)")
    p_fold.add_argument("--include-native", action="store_true", help="Also emit ga1_native control directory")

    # 4. replay
    p_rep = sub.add_parser("replay", help="Run SimAI Analytical and/or optimized ns-3 replay in local /tmp overlay")
    p_rep.add_argument("--replay-dir", type=Path, required=True, nargs="+", help="One or more workload directories")
    p_rep.add_argument("--backends", default="analytical,ns3", help="Comma-separated backends (analytical,ns3)")
    p_rep.add_argument("--ns3-bundle", type=Path, default=None, help=f"Relocatable ns-3 bundle dir (default: {default_ns3_bundle()})")
    p_rep.add_argument("--analytical-bundle", type=Path, default=None, help=f"Analytical bundle dir (default: {default_analytical_bundle()})")
    p_rep.add_argument("--topology", type=Path, default=None, help=f"Topology file (default: {default_topology()})")
    p_rep.add_argument("--nv-gibps", type=float, default=DEFAULT_ANALYTICAL_NV_GIBPS, help="Analytical NVLink bandwidth GiB/s")
    p_rep.add_argument("--comm-latency-table", type=Path, help="Measured latency CSV for Analytical only; staged and archived with the replay")
    p_rep.add_argument("--threads", type=int, default=1, help="ns-3 MTP threads (default: 1 for single-node T1)")
    p_rep.add_argument("--workers", type=int, default=4, help="Parallel worker count across replay jobs")
    p_rep.add_argument("--no-skip", action="store_true", help="Rerun instead of reusing; successful results with changed or legacy inputs require a new --replay-dir")

    # 5. check (delegates to check_ns3_flows)
    sub.add_parser("check", help="Verify SimAI Analytical & ns-3 replay integrity (forwards args to check_ns3_flows)")

    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] in ("parse", "encode", "check"):
        cmd, rest = raw_argv[0], raw_argv[1:]
        if cmd == "parse":
            from .. import parse_capture

            sys.argv = ["simai-profile-wlgen parse", *rest]
            parse_capture.main()
            return
        if cmd == "encode":
            from . import encode

            sys.argv = ["simai-profile-wlgen encode", *rest]
            encode.main()
            return
        if cmd == "check":
            check_ns3_flows.main(rest)
            return

    args = ap.parse_args(raw_argv)
    if args.cmd == "fold":
        created = []
        if args.include_native:
            created.append(str(make_native(args.src, args.out_root / "ga1_native", case=args.case)))
        for g in [int(x.strip()) for x in args.gas.split(",") if x.strip()]:
            created.append(str(make_folded(args.src, args.out_root / f"ga{g}", ga=g, case=args.case)))
        print(json.dumps({"created": created}, indent=2))
    elif args.cmd == "replay":
        backends = [x.strip() for x in args.backends.split(",") if x.strip()]
        if not backends or any(b not in ("analytical", "ns3") for b in backends):
            ap.error("--backends must select analytical and/or ns3")
        if args.comm_latency_table is not None and "analytical" not in backends:
            ap.error("--comm-latency-table requires the analytical backend")
        jobs = [(b, d) for b in backends for d in args.replay_dir]
        kwargs = dict(
            ns3_bundle=args.ns3_bundle,
            analytical_bundle=args.analytical_bundle,
            topology=args.topology,
            nv_gibps=args.nv_gibps,
            comm_latency_table=args.comm_latency_table,
            threads=args.threads,
            expected_topo_sha256=T1_SHA256 if args.topology is None else None,
            skip_if_complete=not args.no_skip,
        )
        if len(jobs) == 1:
            b, d = jobs[0]
            res = {f"{d}:{b}": run_backend(b, d, **kwargs)}
        else:
            res = replay_batch(jobs, workers=args.workers, **kwargs)
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
