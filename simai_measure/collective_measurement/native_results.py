"""Validate native nccl-tests v2.17.9 JSON and retain launch grouping."""
import math
import statistics
from .benchmark_requests import DTYPES


def validate_native(data, request, k, cycles, nccl_version=None):
    config = data['config']
    expected = {'nthreads': 1, 'ngpus': 1, 'iterations': k,
                'aggregated_iterations': 1, 'graph': 0, 'validation': 1}
    for field, value in expected.items():
        if config.get(field) != value:
            raise ValueError(f'native config {field} is not {value}')
    if config.get('blocking_collectives') not in (False, 'false'):
        raise ValueError('native benchmark used blocking collectives')
    argv = data['args']
    for flag, value in (('-a', '3'), ('-C', '0'), ('-m', '1'), ('-z', '0')):
        positions = [i for i, arg in enumerate(argv) if arg == flag]
        if len(positions) != 1 or argv[positions[0] + 1:positions[0] + 2] != [value]:
            raise ValueError(f'native timing contract requires {flag} {value}')
    if not data.get('out_of_bounds', {}).get('okay'):
        raise ValueError('native out-of-bounds check failed')
    if nccl_version is not None and data['nccl_version'] != nccl_version:
        raise ValueError('native NCCL runtime version mismatch')
    devices = config['devices']
    if sorted(d['rank'] for d in devices) != list(range(request['nranks'])) or len({d['pid'] for d in devices}) != request['nranks'] or len({d['group'] for d in devices}) != 1:
        raise ValueError('native rank/process group identity mismatch')
    rows = [row for row in data['results'] if row['size'] == request['bytes']]
    if len(rows) != cycles:
        raise ValueError('wrong cycle count or requested exact size was rounded')
    count = request['input_numel']
    dtype = DTYPES[request['dtype']][0]
    values = {'in_place': [], 'out_of_place': []}
    for row in rows:
        if row['type'] != dtype or row['count'] != count or row['actual_iterations'] != k or row['redop'] != request['reduction'].lower():
            raise ValueError('native dtype/count/reduction/iteration mismatch')
        for placement in values:
            sample = row[placement]
            if sample['nwrong'] != 0 or not math.isfinite(sample['time']) or sample['time'] <= 0:
                raise ValueError('incorrect collective result or invalid native duration')
            values[placement].append(sample['time'])
    return {placement: {'p50_us': statistics.median(times), 'cycles': len(times),
                        'min_us': min(times), 'max_us': max(times)}
            for placement, times in values.items()}
