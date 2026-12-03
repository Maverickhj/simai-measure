"""Run exact native AR/AG benchmarks on explicitly allocated single-host GPUs."""
import csv
import ctypes
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time

from .benchmark_requests import DTYPES, load_plan, sha256, write_json
from .native_results import validate_native


def query(*args):
    return subprocess.check_output(args, text=True)


def discover_devices(selectors):
    fields = ('index', 'uuid', 'pci', 'name', 'driver')
    text = query('nvidia-smi', '--query-gpu=index,uuid,pci.bus_id,name,driver_version', '--format=csv,noheader')
    devices = [dict(zip(fields, (part.strip() for part in row))) for row in csv.reader(text.splitlines())]
    chosen = []
    for selector in selectors:
        matches = [d for d in devices if selector in (d['index'], d['uuid'])]
        if len(matches) != 1 or matches[0] in chosen:
            raise ValueError(f'GPU selector is missing, ambiguous or repeated: {selector}')
        chosen.append(matches[0])
    for device in chosen:
        domain, rest = device['pci'].lower().split(':', 1)
        device['pci'] = f'{int(domain, 16):04x}:{rest}'
    if not chosen:
        raise ValueError('explicit GPU allocation is required')
    return chosen


def check_idle(devices):
    apps = query('nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name', '--format=csv,noheader')
    if any(d['uuid'] in apps for d in devices):
        raise RuntimeError('allocated GPU occupied; refusing to stop or share unknown work')
    return apps


def runtime_info(bundle):
    manifest = json.loads((bundle / 'nccl-tests.json').read_text())
    if manifest.get('version') != '2.17.9':
        raise ValueError('only the verified nccl-tests v2.17.9 timing contract is supported')
    deps, libraries = {}, set()
    for name in ('all_reduce_perf', 'all_gather_perf'):
        binary = bundle / name
        if sha256(binary) != manifest['binaries'][name]:
            raise ValueError(f'nccl-tests binary checksum mismatch: {name}')
        deps[name] = query('ldd', str(binary))
        match = re.search(r'libnccl\.so\S* => (\S+)', deps[name])
        if not match:
            raise ValueError('cannot resolve native NCCL runtime library')
        libraries.add(str(Path(match.group(1)).resolve(strict=True)))
    if len(libraries) != 1:
        raise ValueError('AR and AG binaries load different NCCL libraries')
    library = libraries.pop()
    version = ctypes.c_int()
    if ctypes.CDLL(library).ncclGetVersion(ctypes.byref(version)) != 0:
        raise RuntimeError('ncclGetVersion failed')
    return dict(tests=manifest, ldd=deps, libnccl=library, libnccl_sha256=sha256(library),
                nccl_version=version.value, topology=query('nvidia-smi', 'topo', '-m'),
                config_files={str(p): p.read_text() for p in (Path('/etc/nccl.conf'), Path.home() / '.nccl.conf') if p.is_file()})


def command(binary, requests, k, cycles, warmup, result_path):
    first = requests[0]
    sizes = [r['bytes'] for r in requests]
    return [str(binary), '-t', '1', '-g', '1', '-b', str(sizes[0]), '-e', str(sizes[-1]),
            '-f', '2', '-d', DTYPES[first['dtype']][0], '-o', 'sum', '-z', '0', '-m', '1',
            '-n', str(k), '-a', '3', '-N', str(cycles), '-w', str(warmup), '-c', '1',
            '-C', '0', '-J', str(result_path)]


def request_groups(requests):
    """Combine only exact doubling sequences with identical native semantics."""
    groups = {}
    for req in requests:
        key = tuple(json.dumps(req[k], sort_keys=True) for k in ('group', 'ranks', 'dtype', 'op', 'reduction', 'placement'))
        groups.setdefault(key, []).append(req)
    result = []
    for rows in groups.values():
        remaining = {r['bytes']: r for r in rows}
        while remaining:
            size = min(remaining)
            chain = [remaining.pop(size)]
            while size * 2 in remaining:
                size *= 2
                chain.append(remaining.pop(size))
            result.append(chain)
    return result


def run_benchmarks(plan_path, bundle, output, *, devices, allocation, numa_mode='local_wide',
                   membind='on', restarts=5, ks=(50, 1), cycles=10, warmup=10, seed=20261203,
                   timeout=120, python=sys.executable, mpi='mpirun'):
    if not allocation.strip():
        raise ValueError('record explicit resource allocation; GPU idleness is not authorization')
    if numa_mode not in ('local_wide', 'local', 'unbound') or membind not in ('on', 'off'):
        raise ValueError('invalid CPU or memory policy')
    if min(restarts, cycles, warmup, timeout) < 1 or not ks or any(k < 1 for k in ks) or len(set(ks)) != len(ks):
        raise ValueError('measurement counts must be positive and K values distinct')
    plan = load_plan(plan_path)
    if not plan['requests']:
        raise ValueError('no large-message measurement requests')
    selected = discover_devices(devices)
    if any(r['nranks'] != len(selected) for r in plan['requests']):
        raise ValueError('allocated GPU count differs from request communicator size')
    bundle = Path(bundle).resolve(strict=True)
    runtime = runtime_info(bundle)
    check_idle(selected)
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'per-run').mkdir()
    shutil.copyfile(plan_path, out / 'requests.json')
    write_json(out / 'devices.json', dict(selected=selected))
    write_json(out / 'runtime.json', runtime)
    settings = dict(allocation=allocation, numa_mode=numa_mode, membind=membind,
                    restarts=restarts, ks=list(ks), cycles=cycles, warmup=warmup, seed=seed,
                    plan_sha256=sha256(out / 'requests.json'))
    write_json(out / 'settings.json', settings)
    schedule = []
    for rep in range(1, restarts + 1):
        batch = [(group, rep, k) for group in request_groups(plan['requests']) for k in ks]
        random.Random(seed + rep).shuffle(batch)
        schedule.extend(batch)
    write_json(out / 'schedule.json', schedule)
    count = 0
    try:
        with (out / 'per-run.csv').open('x', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['request_id', 'rep', 'op', 'bytes', 'k', 'placement', 'cycles', 'p50_us', 'min_us', 'max_us', 'run'])
            writer.writeheader()
            for index, (requests, rep, k) in enumerate(schedule):
                name = f'{index:04d}-r{rep}-k{k}'
                dest = out / 'per-run' / name
                dest.mkdir()
                check_idle(selected)
                started = time.monotonic()
                status = None
                sample_cycles = 50 if k == 1 else cycles
                with tempfile.TemporaryDirectory(prefix='simai-collective-') as temp:
                    local = Path(temp)
                    launch = dict(devices=selected, numa_mode=numa_mode, membind=membind)
                    write_json(local / 'launch.json', launch)
                    binary = bundle / ('all_reduce_perf' if requests[0]['op'] == 'ALLREDUCE' else 'all_gather_perf')
                    cmd = [mpi, '--bind-to', 'none', '--oversubscribe', '-np', str(len(selected)),
                           python, '-m', 'simai_measure.collective_measurement.benchmark_rank',
                           *command(binary, requests, k, sample_cycles, warmup, local / 'cycles.json')]
                    env = dict(os.environ)
                    env.update(CUDA_VISIBLE_DEVICES=','.join(d['uuid'] for d in selected),
                               NCCL_DEBUG='WARN', SIMAI_BENCH_CONTEXT=str(local),
                               OMPI_ALLOW_RUN_AS_ROOT='1', OMPI_ALLOW_RUN_AS_ROOT_CONFIRM='1')
                    package_root = str(Path(__file__).resolve().parents[2])
                    env['PYTHONPATH'] = package_root + os.pathsep + env.get('PYTHONPATH', '')
                    selected_env = {key: value for key, value in env.items() if key.startswith(('NCCL_', 'CUDA_', 'OMP_', 'LD_', 'SIMAI_', 'OMPI_ALLOW_')) or key == 'PYTHONPATH'}
                    write_json(dest / 'command.json', dict(argv=cmd, environment=selected_env, requests=[r['request_id'] for r in requests], rep=rep, k=k, cycles=sample_cycles))
                    try:
                        with (local / 'stdout.log').open('w') as log:
                            proc = subprocess.run(cmd, env=env, cwd=local, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
                        status = proc.returncode
                        proc.check_returncode()
                    finally:
                        for path in local.iterdir():
                            if path.is_file():
                                shutil.copyfile(path, dest / path.name)
                        write_json(dest / 'exit.json', dict(returncode=status, elapsed_seconds=time.monotonic()-started))
                data = json.loads((dest / 'cycles.json').read_text())
                if {row['size'] for row in data['results']} != {r['bytes'] for r in requests}:
                    raise ValueError('native benchmark emitted unexpected payload sizes')
                for rank, device in enumerate(selected):
                    identity = json.loads((dest / f'rank{rank}.json').read_text())
                    libs = json.loads((dest / f'rank{rank}-libraries.json').read_text())
                    actual = next(d for d in data['config']['devices'] if d['rank'] == rank)
                    if identity['gpu']['uuid'] != device['uuid'] or identity['pid'] != actual['pid'] or actual['device_hex'].lower() != device['pci'].split('.')[0]:
                        raise ValueError('native rank/device execution identity mismatch')
                    if {str(Path(lib).resolve()) for lib in libs} != {runtime['libnccl']}:
                        raise ValueError('actual loaded NCCL library differs from recorded library')
                for req in requests:
                    for placement, stats in validate_native(data, req, k, sample_cycles, runtime['nccl_version']).items():
                        writer.writerow(dict(request_id=req['request_id'], rep=rep, op=req['op'], bytes=req['bytes'], k=k, placement=placement, run=name, **stats))
                stream.flush()
                write_json(dest / 'validation.json', dict(passed=True))
                count += 1
        write_json(out / 'success.json', dict(all_correct=True, launches=count, independent_restarts_per_key_per_k=restarts))
    except Exception as exc:
        write_json(out / 'failure.json', dict(error=str(exc), completed_launches=count))
        raise
    return out
