"""Materialize disjoint network calibration workloads and score backend CSVs."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

HEADER = ('HYBRID_TRANSFORMER_FWD_IN_BCKWD model_parallel_NPU_group: 4 ep: 1 pp: 1 '
          'vpp: 1 ga: 1 all_gpus: 4 checkpoints: 0 checkpoint_initiates: 0')


def key(s):
    return f"{s['op']}_{s['dtype']}_{s['bytes']}"


def prepare(root, sizes):
    for subset in ('fit', 'holdout'):
        rows = [f"{key(s)} -1 0 {s['op'].upper()} {s['bytes']} 0 NONE 0 0 NONE 0 0" for s in sizes if s['role']==subset]
        (root/f'{subset}.txt').write_text('\n'.join([HEADER, str(len(rows)), *rows])+'\n')


def read_sim(path, sizes):
    expected = {key(s):s for s in sizes}
    out = {}
    with path.open() as f:
        for r in csv.reader(f,skipinitialspace=True):
            if r and r[0]=='layer_name':
                j = r.index('fwd total comm')
            elif r and r[0] in expected:
                s = expected[r[0]]
                us = float(r[j]); ratio = us/s['median_us']
                if not math.isfinite(ratio) or ratio<=0 or r[0] in out:
                    raise ValueError(f'{path}: invalid or duplicate duration for {r[0]}')
                out[r[0]] = dict(**s, sim_us=us, ratio=ratio, passed=0.8<=ratio<=1.25)
    if out.keys()!=expected.keys():
        raise ValueError(f'{path}: missing {sorted(expected.keys()-out.keys())}')
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('calibration', type=Path)
    sub=p.add_subparsers(dest='action',required=True); sub.add_parser('prepare')
    fit=sub.add_parser('lock'); fit.add_argument('--candidate',nargs=2,action='append',required=True,metavar=('GBIT_S','NS3_CSV'))
    score=sub.add_parser('score'); score.add_argument('--analytical',type=Path,required=True); score.add_argument('--ns3',type=Path,required=True)
    a=p.parse_args(); root=a.calibration; bench=json.loads((root/'bench.json').read_text()); sizes=bench['sizes']
    if a.action=='prepare':
        prepare(root,sizes); return
    if a.action=='lock':
        # Only fit points ever enter this choice. Compare errors in log time to
        # avoid weighting one large transfer as many small collective calls.
        candidates=[]
        for link,path in a.candidate:
            rows=read_sim(Path(path),[s for s in sizes if s['role']=='fit'])
            large=[x for x in rows.values() if x['op']=='allreduce' and x['dtype']=='bfloat16']
            candidates.append(dict(link_Gbps=float(link), score=median(abs(math.log(x['ratio'])) for x in large), csv=path))
        best=min(candidates,key=lambda x:x['score']); data=dict(analytical_nv_GiBps=bench['analytical_nv_GiBps'],ns3_link_Gbps=best['link_Gbps'],fit=candidates)
        dest=root/'locked.json'
    else:
        lock=json.loads((root/'locked.json').read_text()); hold=[s for s in sizes if s['role']=='holdout']; data={'parameters':lock}
        for backend in ('analytical','ns3'):
            data[backend]=read_sim(getattr(a,backend),hold)
        data['passed']=all(row['passed'] for b in ('analytical','ns3') for row in data[b].values()); dest=root/'holdout.json'
    with dest.open('x') as f: json.dump(data,f,indent=2)
    print(dest)


if __name__=='__main__':
    main()
