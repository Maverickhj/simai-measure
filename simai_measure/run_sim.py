"""Replay one TP4 workload in isolated backend directories (dev container, no GPU)."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ASTRA = ROOT / 'SimAI/astra-sim-alibabacloud'
HEADER = ('HYBRID_TRANSFORMER_FWD_IN_BCKWD model_parallel_NPU_group: 4 ep: 1 pp: 1 '
          'vpp: 1 ga: 1 all_gpus: 4 checkpoints: 0 checkpoint_initiates: 0')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def load_rows(w):
    lines = w.read_text().splitlines()
    if lines[0].split() != HEADER.split() or len(lines) < 3 or int(lines[1]) != len(lines)-2:
        raise ValueError('expected TP4/EP1/PP1/VPP1/GA1/4 GPUs and exact workload row count')
    rows = [line.split() for line in lines[2:]]
    for i, row in enumerate(rows):
        if len(row) != 12:
            raise ValueError(f'{w}: expected 12 columns on row {i}')
    return rows


def prepare(out):
    out = out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    if any(out.iterdir()):
        raise FileExistsError(f'output directory must be new/empty: {out}')
    return out


def save_config(out, custom):
    template = ASTRA / 'inputs/config/SimAI.conf'
    refs, lines = {}, []
    for line in template.read_text().splitlines():
        words = line.split()
        if words and words[0] in custom:
            key, orig = words
            source = custom[key] or Path(orig)
            dest = out / Path(orig).name
            if custom[key] or source.exists():
                shutil.copyfile(source, dest)
                provenance = str(source.resolve())
            else:
                # The image ships SimAI.conf but not the /etc flow1/trace1 files.
                # Workload-created RDMA traffic needs zero external flows and no
                # per-node packet tracing. Never rely on a failed stream read.
                dest.write_text('0\n')
                provenance = f'explicit zero count; image input absent: {orig}'
            tokens = dest.read_text().split()
            if not tokens or int(tokens[0]) < 0 or (key == 'TRACE_FILE' and int(tokens[0]) != len(tokens)-1):
                raise ValueError(f'invalid {key} input: {dest}')
            refs[key] = dict(source=provenance, path=str(dest), sha256=sha(dest), count=int(tokens[0]))
            line = f'{key} {dest}'
        elif words and words[0].endswith(('_OUTPUT_FILE', '_MON_FILE')):
            key, orig = words
            line = f'{key} {out/Path(orig).name}'
        lines.append(line)
    if refs.keys() != custom.keys():
        raise ValueError('missing upstream FLOW_FILE/TRACE_FILE configuration')
    dest = out/'SimAI.conf'
    dest.write_text('\n'.join(lines)+'\n')
    return dest, refs


def completed(csv_file, rows, ns):
    # Both backends can exit 0 on partial output. Analytical ends after the
    # layer rows; ns-3 also has a SUM footer. Layer labels need not be unique.
    with csv_file.open(newline='') as f:
        it = csv.reader(f)
        next(r for r in it if r and r[0]=='layer_name')
        for row in rows:
            r = next(it)
            if r[0] != row[0]:
                raise ValueError(f'{csv_file}: got {r[0]!r}, expected {row[0]!r}')
        tail = next(it, None)
        if (ns and (not tail or tail[0] != 'SUM')) or (not ns and tail):
            raise ValueError(f'{csv_file}: unexpected footer: {tail}')


def simulate(backend, a, workload, rows):
    ns = backend == 'ns3'
    out = prepare(a.ns3_dir if ns else a.analytical_dir)
    rt = a.run.resolve()/'gate/runtime'
    exe = rt/'bin'/('SimAI_simulator' if ns else 'SimAI_analytical')
    # Preserve the loader/toolchain environment, not arbitrary model controls
    # from an interactive shell. The two clock probes use explicit switches.
    env = {k:v for k,v in os.environ.items() if not k.startswith(('AS_', 'SIMAI_', 'NCCL_'))}
    env['AS_LOG_NAME'] = str(out/'simccl.log')
    meta = dict(backend=backend, cwd=str(out), executable=str(exe), executable_sha256=sha(exe),
                workload=str(workload), workload_sha256=sha(workload), commands=[])

    def command(args, log):
        cmd = list(map(str,args)); meta['commands'].append(cmd)
        with (out/log).open('w') as f:
            subprocess.run(cmd, cwd=out, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)

    if ns:
        gen = ASTRA/'inputs/topo/gen_Topo_Template.py'
        topo = out/'Rail_Opti_SingleToR_4g_4gps_400Gbps_L20Y'
        command([sys.executable,gen,'--ro','-g',4,'-gps',4,'-gt','L20Y','-bw','400Gbps',
                 '-nvbw', f'{a.link_gbps:g}Gbps'], 'topology.log')
        lines = topo.read_text().splitlines(); n, gps, nvs, sw, edges = map(int, lines[0].split()[:5])
        if (n-nvs-sw, gps, nvs, len(lines)-2) != (4, 4, 1, edges):
            raise ValueError(f'malformed TP4 topology: {topo}')
        conf, refs = save_config(out, dict(FLOW_FILE=a.flow_file, TRACE_FILE=a.trace_file))
        meta.update(link_gbps=a.link_gbps, config_inputs=refs, topology_generator_sha256=sha(gen))
        env['SIMAI_DUMP_DETAILED_FLOWS'] = '1'
        if a.send_lat_ns is not None: env['AS_SEND_LAT'] = str(a.send_lat_ns)
        if a.trace_schedule: env['AS_TRACE_FLOW_SCHEDULE'] = '1'
        sim_cmd = [exe, '-t', 4, '-w', workload, '-n', topo, '-c', conf]
        result = out/'ncclFlowModel_EndToEnd.csv'
    else:
        (out/'results').mkdir()
        (out/'astra-sim-alibabacloud').symlink_to(ASTRA, target_is_directory=True)
        meta.update(nv_gibps=a.nv_gibps, ratios_sha256={p.name:sha(p) for p in (ASTRA/'inputs/ratio').glob('*.csv')})
        sim_cmd = [exe, '-w', workload, '-g', 4, '-g_p_s', 4, '-nv', a.nv_gibps, '-nic', 50,
                   '-n_p_s', 1, '-r','case-']
        result = out/'results/case-EndToEnd.csv'
    meta['environment'] = {k:v for k,v in env.items() if k.startswith(('AS_', 'LD_', 'SIMAI_', 'HEADER_PROBE_')) or k in ('PATH','LC_ALL','LANG','OMP_NUM_THREADS')}
    try:
        command(sim_cmd, 'sim.log')
        completed(result, rows, ns)
        if ns and any(row[j]!='NONE' for row in rows for j in (3,6,9)):
            flows = out/'ncclFlowModel_detailed_flows.csv'
            if not flows.is_file() or flows.stat().st_size == 0:
                raise ValueError(f'{flows}: missing collective details')
        if sha(workload)!=meta['workload_sha256']:
            raise ValueError(f'workload changed during replay: {workload}')
        meta['status']='complete'
    finally:
        meta['files_sha256']={str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()}
        (out/'metadata.json').write_text(json.dumps(meta, indent=2)+'\n')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True); p.add_argument('--workload', type=Path, required=True)
    p.add_argument('--analytical-dir', type=Path); p.add_argument('--ns3-dir', type=Path)
    p.add_argument('--nv-gibps', type=float); p.add_argument('--link-gbps', type=float)
    p.add_argument('--send-lat-ns', type=int); p.add_argument('--trace-schedule', action='store_true')
    p.add_argument('--flow-file', type=Path); p.add_argument('--trace-file', type=Path)
    a = p.parse_args(); workload = a.workload.resolve(strict=True); rows = load_rows(workload)
    if not (a.analytical_dir or a.ns3_dir): p.error('select a backend output directory')
    if a.send_lat_ns is not None and not 0 <= a.send_lat_ns <= 2**31-1: p.error('invalid --send-lat-ns')
    for backend, directory, rate in [('analytical', a.analytical_dir, a.nv_gibps), ('ns3', a.ns3_dir, a.link_gbps)]:
        if directory:
            if rate is None or not math.isfinite(rate) or rate<=0: p.error(f'{backend} needs a positive finite bandwidth')
            print(simulate(backend, a, workload, rows), flush=True)


if __name__ == '__main__':
    main()
