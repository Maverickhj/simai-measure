"""torchrun --standalone --nproc_per_node=4 bench_nvlink.py --out RUN/calibration"""
import argparse
import csv
import json
import os
from pathlib import Path
from statistics import median

import torch
import torch.distributed as dist


# Sizes are the logical tensor (full output for gather, full input for scatter).
# Keep calibration/validation assignments fixed before measuring training.
MIB = 1 << 20
CASES = {
    ('allreduce', 'bfloat16'): ((8*MIB, 64*MIB), (32*MIB,)),
    ('allreduce', 'float32'): ((4, 4096, 32768), (8192, 16384)),
    ('allgather', 'bfloat16'): ((8*MIB, 64*MIB), (32*MIB,)),
    ('allgather', 'int64'): ((32, 32768), (16384,)),
    ('reducescatter', 'bfloat16'): ((8*MIB, 64*MIB), (32*MIB,)),
}


def measure(op, dtype, size, n, group_size):
    unit = torch.empty((), dtype=dtype).element_size()
    count = size // unit
    if count * unit != size or (op != 'allreduce' and count % group_size):
        raise ValueError((op, size, dtype))
    full = torch.zeros(count, dtype=dtype, device='cuda')
    if op == 'allreduce':
        call = lambda: dist.all_reduce(full)
    else:
        shard = torch.zeros(count // group_size, dtype=dtype, device='cuda')
        if op == 'allgather':
            call = lambda: dist.all_gather_into_tensor(full, shard)
        else:
            call = lambda: dist.reduce_scatter_tensor(shard, full)
    for _ in range(10):
        call()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record(); end.record(); end.synchronize()
    times = []
    for _ in range(n):
        # Align ranks outside measured interval. NCCL's sync op enqueues a wait
        # on the current stream; the end event therefore includes completion.
        dist.barrier(device_ids=[torch.cuda.current_device()]); torch.cuda.synchronize()
        start.record(); call(); end.record(); end.synchronize()
        times.append(start.elapsed_time(end) * 1000)
    t = torch.tensor(times, device='cuda', dtype=torch.float64)
    ranks = torch.empty(group_size*n, device='cuda', dtype=t.dtype)
    dist.all_gather_into_tensor(ranks, t)
    return ranks.reshape(group_size,n).cpu().tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    rank = int(os.environ['LOCAL_RANK']); torch.cuda.set_device(rank)
    dist.init_process_group('nccl', device_id=torch.device('cuda', rank))
    try:
        world = dist.get_world_size()
        if world != 4:
            raise ValueError('TP4 requires four ranks')
        records = []; stats = []
        for (op, dtype), (fit, hold) in CASES.items():
            for size in (*fit, *hold):
                times = measure(op, getattr(torch, dtype), size, 50, world)
                if dist.get_rank() != 0:
                    continue
                maxima = list(map(max, zip(*times)))
                us = median(maxima)
                factor = (2 if op=='allreduce' else 1)*(world-1)/world
                stats.append(dict(op=op, dtype=dtype, bytes=size, role='fit' if size in fit else 'holdout', median_us=us, busbw_GiBps=size*factor/(us*1e-6)/(1<<30)))
                records.extend((op,dtype,size,r,i,x) for r,ts in enumerate(times) for i,x in enumerate(ts))
        if dist.get_rank()==0:
            args.out.mkdir(parents=True, exist_ok=True)
            with (args.out/'rank_times.csv').open('x') as f:
                writer=csv.writer(f); writer.writerow(('op','dtype','bytes','rank','sample','us')); writer.writerows(records)
            bw = median(s['busbw_GiBps'] for s in stats if s['role']=='fit' and s['op']=='allreduce' and s['dtype']=='bfloat16')
            with (args.out/'bench.json').open('x') as f:
                json.dump(dict(world=world, warmup=10, samples=50, analytical_nv_GiBps=bw, sizes=stats), f, indent=2)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
