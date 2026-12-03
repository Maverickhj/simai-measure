"""Compare one formal replay with its simulator outputs and raw measurements."""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from statistics import median


def result(path):
    with path.open() as f:
        rows=csv.reader(f,skipinitialspace=True); header=next(rows); summary=next(rows)
        total=float(summary[header.index('Total time')]); columns=next(rows)
        data={}
        for row in rows:
            if len(row)!=len(columns) or row[0] in ('SUM','total exposed comm'):
                continue
            if row[0] in data: raise ValueError(f'{path}: duplicate workload name {row[0]}')
            data[row[0]]=dict(zip(columns,row))
    return total,data


def compare(case, backend):
    directory=case/backend; ans={}
    with (case/'replay/rows.csv').open() as f: rows=list(csv.DictReader(f))
    for variant in ('compute-only','comm-only','workload'):
        dest=directory/variant; artifact=case/'replay'/f'{variant}.txt'
        sha=hashlib.sha256(artifact.read_bytes()).hexdigest()
        if sha!=json.loads((dest/'metadata.json').read_text())['workload_sha256']:
            raise ValueError(f'{dest}: wrong workload')
        total,data=result(dest/('results/case-EndToEnd.csv' if backend=='analytical' else 'ncclFlowModel_EndToEnd.csv'))
        summary={'total_us':total,'sha256':sha}
        if variant=='comm-only':
            samples=[]
            for row in rows:
                if not row['collective_seq']: continue
                col=row['slot']; sim=float(data[row['name']][col+' total comm']); real=float(row['collective_gpu_ns'])/1000
                if real<=0: raise ValueError(f'missing time: {row}')
                samples.append(dict(seq=row['collective_seq'],invocation=row['invocation'],op=row['op'],bytes=int(row['logical_bytes']),measured_us=real,sim_us=sim,ratio=sim/real,exposed_us=float(data[row['name']][col+' exposed comm'])))
            if not samples: raise ValueError('no measured collectives')
            summary.update(samples=samples,measured_sum_us=sum(x['measured_us'] for x in samples),sim_sum_us=sum(x['sim_us'] for x in samples))
        ans[variant]=summary
    return ans


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('case',type=Path); a=p.parse_args(); case=a.case
    log=(case/'baseline/train.log').read_text(); times={int(k):float(t) for k,t in re.findall(r'iteration\s+(\d+)/\s*\d+\s*\|[^\n]*?elapsed time per iteration \(ms\):\s*([\d.]+)',log)}
    step=[times[k] for k in range(4,9)]
    ans={'case':case.name,'step_ms':step,'step_median_ms':median(step)}
    for b in ('analytical','ns3'): ans[b]=compare(case,b)
    (case/'comparison.json').write_text(json.dumps(ans,indent=2)+'\n')


if __name__=='__main__': main()
