"""Run the CPU-only clock/AR gate against RUN/gate/runtime; fail closed."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from run_sim import HEADER, sha

HERE = Path(__file__).resolve().parent
DIMS = ['tp', 'ep', 'pp', 'vpp', 'ga', 'all_gpus']
EXPECTED = [4, 1, 1, 1, 1, 4]
AR_BYTES = 8388608


def require(ok, message):
    if not ok:
        raise ValueError(message)


def header_env(gate, module):
    text = subprocess.check_output(['nm','-C','-S','--defined-only', module], text=True)
    sym = re.search(r'^([a-f0-9]+) ([a-f0-9]+) T AstraSim::Workload::initialize_workload\(', text, re.M)
    if not sym: raise ValueError(f'no native workload parser in {module}')
    addr, size = (int(v,16) for v in sym.groups())
    return dict(os.environ, LD_PRELOAD=str(gate/'header_probe.so'), HEADER_PROBE_MODULE=module.name,
                HEADER_PROBE_RANGE=f'{addr:x}:{addr+size:x}')


def values(out, backend):
    filename = 'results/case-EndToEnd.csv' if backend=='analytical' else 'ncclFlowModel_EndToEnd.csv'
    with (out/filename).open() as f:
        rd = csv.reader(f); cols = next(r for r in rd if r[0]=='layer_name'); return dict(zip(cols, next(rd)))


def clock(out, backend):
    row = values(out, backend)
    for stage, expected in [('fwd',1000),('wg',0),('ig',0)]:
        require(float(row[f'{stage} compute'])==expected, f'{backend} {stage} compute')
        for kind in ('total','exposed'):
            require(float(row[f'{stage} {kind} comm'])==0, f'{backend} {stage} {kind} comm')
    log = (out/'sim.log').read_text()
    readback = [int(x) for x in re.findall(r'header_probe module=\S+ pc=\w+ value=(-?\d+)',log)]
    # Each native workload instance parses 6 dimensions, two checkpoint counts,
    # then the row count. Neither backend has to print dimensions itself.
    batch = EXPECTED + [0,0,1]
    require(readback and readback == batch * (len(readback)//len(batch)), f'{backend}: native parser {readback}')
    return dict(fwd_compute_us=float(row['fwd compute']), fwd_comm_us=float(row['fwd total comm']),
                parsed_fields=dict(zip(DIMS,readback[:6])), native_parser_instances=len(readback)//len(batch),
                workload_sha256=json.loads((out/'metadata.json').read_text())['workload_sha256'])


def flow_probe(out, latency):
    with (out/'ncclFlowModel_detailed_flows.csv').open() as f:
        model = list(csv.DictReader(f))
    key = f'TP_0_0_0_3_{AR_BYTES}'
    require({(r['collective'],r['op'],r['data_size'],r['algorithm'],r['protocol'],r['conn_type']) for r in model} ==
            {(key,'3',str(AR_BYTES),'1','1','RING')}, f'{out}: logical group/op/bytes/algorithm/protocol mismatch')
    ranks = set(range(4))
    require({int(r['src']) for r in model}==ranks=={int(r['dest']) for r in model}, f'{out}: TP ranks')
    log = (out/'sim.log').read_text()
    require('fwd pass comm collective for layer: ar8m is finished' in log and
            'Total collectives issued for this layer: 1' in log, f'{out}: missing collective completion')
    sent = dict((int(a),int(b)) for a,b in re.findall(r'All data sent from node (\d+) is (\d+)',log))
    recv = dict((int(a),int(b)) for a,b in re.findall(r'All data received by node (\d+) is (\d+)',log))
    require(sent == recv == dict.fromkeys(range(4), AR_BYTES*3//2), f'{out}: nonconserving ring bytes')
    pattern = r'flow_schedule id=(\d+) sip=(\w+) dip=(\w+) sport=(\d+) dport=(\d+) ns=(\d+)'
    schedule = {int(fid): ((sip,dip,sport,dport),int(ns)) for fid,sip,dip,sport,dport,ns in re.findall(pattern,log)}
    actual = {}
    for line in (out/'llama_hpn7_fct.txt').read_text().splitlines():
        sip,dip,sport,dport,size,start,dur,_ = line.split()
        actual[sip,dip,sport,dport] = (int(size),int(start),int(dur))
    require(len(actual)==len(schedule)==len(model), f'{out}: model/scheduled/completed flow counts differ')
    first = None
    for r in model:
        fid=int(r['flow_id']); tup, when = schedule[fid]; size, start, dur = actual[tup]
        require(size==int(r['flow_size']) and dur>0 and start-when==latency, f'{out}: flow {fid}: start={start}, schedule={when}, duration={dur}, bytes={size}')
        require([int(s,16)>>8 & 0xffff for s in tup[:2]] == [int(r['src']),int(r['dest'])], 'rank/IP mismatch')
        item = dict(id=fid, src=int(r['src']), dst=int(r['dest']), channel=int(r['channel_id']), chunk=int(r['chunk_id']),
                    sport=int(tup[2]), bytes=size, schedule_ns=when, start_ns=start, end_ns=start+dur, delay_ns=start-when)
        if first is None or (when,fid)<(first['schedule_ns'],first['id']): first=item
    return dict(collective=key, ranks=sorted(ranks), bytes=AR_BYTES, algorithm='Ring',protocol='LL128',
                completed_flows=len(actual), first_flow=first, sent_bytes_per_rank=sent,
                fwd_comm_us=float(values(out,'ns3')['fwd total comm']),
                workload_sha256=json.loads((out/'metadata.json').read_text())['workload_sha256'])


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--run',required=True,type=Path)
    run=p.parse_args().run.resolve(); gate=run/'gate'; rt=gate/'runtime'
    gate.mkdir(exist_ok=True,parents=True)
    report={}
    def workload(name,row):
        dest=gate/f'{name}.txt'
        with dest.open('x') as f: f.write(f'{HEADER}\n1\n{row}\n')
        return dest
    def replay(backend,w,out,env=None,extra=()):
        rate=['--nv-gibps','128'] if backend=='analytical' else ['--link-gbps','1600']
        subprocess.run([sys.executable,HERE/'run_sim.py','--run',run,'--workload',w,
                        f'--{backend}-dir',out,*rate,*extra],check=True,env=env)
    try:
        cw=workload('compute','probe -1 1000000 NONE 0 0 NONE 0 0 NONE 0 0')
        aw=workload('ar8m','ar8m -1 0 ALLREDUCE 8388608 0 NONE 0 0 NONE 0 0')
        shutil.copyfile(HERE/'header_probe.c',gate/'header_probe.c')
        subprocess.run(['cc','-O2','-shared','-fPIC',gate/'header_probe.c','-o',gate/'header_probe.so','-ldl'],check=True)
        report['compute']={}
        for b,module in [('analytical',rt/'bin/SimAI_analytical'),('ns3',next((rt/'lib').glob('*applications*.so')))]:
            out=gate/'compute'/b; replay(b,cw,out,header_env(gate,module)); report['compute'][b]=clock(out,b)
            require(report['compute'][b]['workload_sha256']==sha(cw),'compute workload mismatch')
        out=gate/'ar8m/analytical'; replay('analytical',aw,out)
        row=values(out,'analytical'); pred=2*3/4*AR_BYTES/2**30/128*1e6
        report['analytical_ar'] = dict(csv_us=float(row['fwd total comm']), expected_us=pred, nv_GiBps=128,
                                       workload_sha256=json.loads((out/'metadata.json').read_text())['workload_sha256'])
        require(float(row['fwd total comm'])==round(pred) and row['fwd exposed comm']==row['fwd total comm'], 'analytical AR differs from rounded ring formula')
        require(report['analytical_ar']['workload_sha256']==sha(aw),'AR workload mismatch')
        report['ns3_ar']={}
        for name,delay in [('lat1000',1000),('lat2000',2000),('default',15900)]:
            out=gate/'ar8m'/name
            opts=['--trace-schedule'] if name=='default' else ['--trace-schedule','--send-lat-ns',str(delay)]
            replay('ns3',aw,out,extra=opts); report['ns3_ar'][name]=flow_probe(out,delay)
            require(report['ns3_ar'][name]['workload_sha256']==sha(aw),'AR workload mismatch')
        first=[probe['first_flow'] for probe in report['ns3_ar'].values()]
        for k in ('id','src','dst','channel','chunk','bytes','schedule_ns'):
            require(len({f[k] for f in first})==1, f'different first flows for {k}')
        report['override_delta_ns']=first[1]['delay_ns']-first[0]['delay_ns']
        require(report['override_delta_ns']==1000, 'first flow delta')
        report['status']='PASS'
    except Exception as e:
        report.update(status='FAIL', error=str(e)); raise
    finally:
        (gate/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__': main()
