"""MPI rank adapter for native nccl-tests; no torch import or GPU initialization."""
import json
import os
from pathlib import Path
import sys
import time

from ..numa_rank_exec import (
    apply_mempolicy_bind, compute_rank_binding, discover_numa_physical_cores,
    plan_memory_policy, read_memory_policy,
)
from .benchmark_requests import write_json


def main():
    context = Path(os.environ['SIMAI_BENCH_CONTEXT'])
    spec = json.loads((context / 'launch.json').read_text())
    rank = int(os.environ['OMPI_COMM_WORLD_RANK'])
    world = int(os.environ['OMPI_COMM_WORLD_SIZE'])
    if world != len(spec['devices']) or int(os.environ['OMPI_COMM_WORLD_LOCAL_RANK']) != rank:
        raise ValueError('benchmark currently requires a single-host MPI communicator')
    devices = spec['devices']
    if os.environ['CUDA_VISIBLE_DEVICES'].split(',') != [d['uuid'] for d in devices]:
        raise ValueError('MPI rank GPU mapping differs from launch configuration')
    gpu_numas = []
    for device in devices:
        node = int(Path('/sys/bus/pci/devices', device['pci'], 'numa_node').read_text())
        if node < 0:
            raise ValueError(f"unknown GPU NUMA locality: {device['uuid']}")
        gpu_numas.append((device['uuid'], node))
    plan = compute_rank_binding(spec['numa_mode'], rank, gpu_numas, discover_numa_physical_cores())
    memory = plan_memory_policy(plan, spec['membind'])
    if plan['cpus'] is not None:
        os.sched_setaffinity(0, set(plan['cpus']))
    if memory['policy'] == 'bind':
        apply_mempolicy_bind(memory['nodes'][0])
    pid = os.getpid()
    write_json(context / f'rank{rank}.json', dict(
        rank=rank, pid=pid, gpu=devices[rank], world=world, binding=plan,
        cpus=sorted(os.sched_getaffinity(0)), memory_requested=memory,
        memory_applied=memory['policy'], memory_effective=read_memory_policy()))
    # A short-lived observer records the actual loaded library, not ldd's prediction.
    if os.fork() == 0:
        for _ in range(500):
            try:
                libraries = sorted({line.split()[-1] for line in Path(f'/proc/{pid}/maps').read_text().splitlines() if '/libnccl.so' in line})
            except FileNotFoundError:
                break
            if libraries:
                write_json(context / f'rank{rank}-libraries.json', libraries)
                os._exit(0)
            time.sleep(.01)
        os._exit(1)
    os.execv(sys.argv[1], sys.argv[1:])


if __name__ == '__main__':
    main()
