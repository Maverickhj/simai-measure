"""Explicit CPU planning, allocated-GPU measurement and CPU table construction."""
import argparse
import json
import os
from pathlib import Path
import sys

from .benchmark_requests import build_requests, write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    plan = commands.add_parser('plan', help='Generate deduplicated native benchmark requests from event CSVs')
    plan.add_argument('--events', nargs='+', type=Path, required=True)
    plan.add_argument('--output', type=Path, required=True)
    plan.add_argument('--ar-placement', choices=('in_place', 'out_of_place'))
    plan.add_argument('--ag-placement', choices=('in_place', 'out_of_place'))
    plan.add_argument('--placement-evidence', help='Evidence for explicitly supplied measurement placement when capture lacks it')
    bench = commands.add_parser('bench', help='Run fixed native nccl-tests on explicitly allocated GPUs')
    bench.add_argument('--requests', type=Path, required=True)
    bench.add_argument('--bundle', type=Path, required=True, help='Directory containing binaries and nccl-tests.json')
    bench.add_argument('--output', type=Path, required=True)
    bench.add_argument('--devices', required=True, help='Ordered comma-separated GPU indices or UUIDs')
    bench.add_argument('--allocation', required=True, help='Resource authorization reference; idleness is not authorization')
    bench.add_argument('--numa-mode', choices=('local_wide', 'local', 'unbound'), default='local_wide')
    bench.add_argument('--numa-membind', choices=('on', 'off'), default=os.environ.get('SIMAI_NUMA_MEMBIND', 'on'))
    bench.add_argument('--restarts', type=int, default=5)
    bench.add_argument('--ks', type=int, nargs='+', default=[50, 1])
    bench.add_argument('--cycles', type=int, default=10, help='Cycles per K>1 launch; K1 uses 50')
    bench.add_argument('--warmup', type=int, default=10)
    bench.add_argument('--seed', type=int, default=20261203)
    bench.add_argument('--timeout', type=int, default=120)
    bench.add_argument('--python', default=sys.executable)
    bench.add_argument('--mpi', default='mpirun')
    table = commands.add_parser('summarize', help='Build exact latency table from independently measured native samples')
    table.add_argument('--requests', type=Path, required=True)
    table.add_argument('--measurement', type=Path, required=True)
    table.add_argument('--output', type=Path, required=True)
    table.add_argument('--restarts', type=int, default=5)
    table.add_argument('--primary-k', type=int, default=50)
    table.add_argument('--max-span-pct', type=float, default=5.0)
    args = parser.parse_args(argv)
    if args.command == 'plan':
        placements = {op: placement for op, placement in [('ALLREDUCE', args.ar_placement), ('ALLGATHER', args.ag_placement)] if placement}
        result = build_requests(args.events, placements=placements, placement_evidence=args.placement_evidence)
        write_json(args.output, result)
        print(json.dumps({'output': str(args.output), 'requests': len(result['requests']), 'blocked': len(result['blocked'])}))
        if not result['ready']:
            raise SystemExit(2)
    elif args.command == 'bench':
        from .benchmark import run_benchmarks
        out = run_benchmarks(args.requests, args.bundle, args.output, devices=args.devices.split(','),
                             allocation=args.allocation, numa_mode=args.numa_mode, membind=args.numa_membind,
                             restarts=args.restarts, ks=args.ks, cycles=args.cycles, warmup=args.warmup,
                             seed=args.seed, timeout=args.timeout, python=args.python, mpi=args.mpi)
        print(out)
    else:
        from .latency_table import build_latency_table
        print(build_latency_table(args.requests, args.measurement, args.output,
                                  restarts=args.restarts, primary_k=args.primary_k, max_span_pct=args.max_span_pct))
