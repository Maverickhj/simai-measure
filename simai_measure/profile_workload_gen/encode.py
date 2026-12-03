"""Encode a selected TP4 F/B trace, or check two compute-only backend reports.

Use generate --replay PATH --manifest MANIFEST --config RESOLVED_CONFIG. Use
check --replay PATH --analytical CSV --ns3 CSV only on the compute-only runs.
No workload is emitted when an observed boundary cannot be encoded.
"""
import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from contextlib import ExitStack
from decimal import Decimal
from pathlib import Path


HEADER = ('HYBRID_TRANSFORMER_FWD_IN_BCKWD model_parallel_NPU_group: 4 ep: 1 pp: 1 '
          'vpp: 1 ga: 1 all_gpus: 4 checkpoints: 0 checkpoint_initiates: 0')
SLOTS = ('fwd','ig','wg')
SLOT = {'fwd':'fwd','dgrad':'ig','joint_bwd':'ig','wgrad':'wg','unattributed_fwd':'fwd','unattributed_bwd':'ig'}
OPS = {'ALLREDUCE','REDUCESCATTER','ALLGATHER','ALLTOALL'}
META = 'group ranks reduction dtype input_numel output_numel'.split()
FIELDS = ['row_index','name','slot','phase','invocation','kernel_ids','collective_seq','op',*META,
          'logical_bytes','effective_bytes','compute_ns','collective_gpu_ns']


def require(v, msg):
    if not v: raise ValueError(msg)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path,obj):
    path.write_text(json.dumps(obj,indent=2)+'\n')


def read_json(path):
    return json.loads(path.read_text())


def selected(replay, manifest=None):
    cap=read_json(replay/'capture.json')
    select=cap.get('diagnostic_selected') or cap['selected']
    if cap.get('diagnostic_selected'):
        source=replay.parent.parent
        require(replay.parent.name=='diagnostics' and cap['selected'] is None and
                digest(source/'capture.json')==cap['source_sha256']['capture.json'] and
                select in read_json(source/'capture.json')['diagnostic_selections'],
                'per-rank diagnostic does not match the original capture')
    else:
        require(select and not cap['issues'], 'capture.json: no eligible complete four-rank capture')
    if manifest:
        require(cap['manifest_sha256']==digest(manifest), 'manifest hash differs from capture')
    def read(file):
        with (replay/file).open() as f:
            return [r for r in csv.DictReader(f) if r['in_fb']=='1' and r['rank']==str(select['rank']) and r['step']==str(select['step'])]
    kernels,calls=read('kernels.csv'),read('collectives.csv')
    require(kernels and calls,'empty selected FB ledger')
    return cap,kernels,calls


def model(config, manifest):
    expected={'tensor_model_parallel_size':4,'pipeline_model_parallel_size':1,'context_parallel_size':1,'data_parallel_size':1,
              'world_size':4,'sequence_parallel':False,'seq_length':manifest['sequence_length'],'mtp_num_layers':1,'global_batch_size':1,
              'micro_batch_size':1,'ga':1,'bf16':True,'hidden_size':4096}
    for k,v in expected.items(): require(config.get(k)==v, f'unsupported resolved {k}={config.get(k)!r}; expected {v!r}')
    for k in ('expert_model_parallel_size','virtual_pipeline_model_parallel_size'):
        require(config.get(k) in (None,1), f'unsupported {k}')
    require(config.get('recompute_granularity') is None,'recomputation is not replayable')


def encode_events(kernels, calls, diagnostic):
    by_id={int(k['kernel_id']):k for k in kernels}
    require(len(by_id)==len(kernels), 'duplicate kernel ID')
    events=[]; comm_ids=set(); fb_ports=[]; flags=[]
    for k in kernels:
        require(k['kind'] in ('nccl','compute') and k['phase'] in SLOT, f"unclassified FB kernel {k['kernel_id']}")
        require(int(k['duration_ns'])==int(k['end_ns'])-int(k['start_ns'])>0,'invalid kernel duration')
        if k['kind']=='compute': events.append((int(k['launch_ns']),'compute',k))
    for c in calls:
        seq=int(c['seq']); phase=c['phase']; ids=json.loads(c['kernel_ids']); op=c['op']; ranks=json.loads(c['ranks'])
        require(phase in SLOT and SLOT[phase]!='wg',f'call {seq}: backward WG communication is DP, not TP')
        require(op in OPS and c['group']=='TP' and ranks==list(range(4)),f'call {seq}: unrepresentable group/op {c["group"]}/{ranks}/{op}')
        a,b,z=int(c['input_numel']),int(c['output_numel']),int(c['dtype_bytes'])
        require(z>0 and min(a,b)>0,f'call {seq}: missing dtype/numel')
        if op in ('ALLREDUCE','ALLTOALL'): valid=a==b
        elif op=='ALLGATHER': valid=b==len(ranks)*a
        else: valid=a==len(ranks)*b
        size=max(a,b)*z
        require(valid and int(c['logical_bytes'])==size,f'call {seq}: inconsistent per-rank input/output sizes')
        require(ids and len(ids)==len(set(ids)) and all(i not in comm_ids and i in by_id and by_id[i]['kind']=='nccl' and by_id[i]['collective_seq']==str(seq) for i in ids),f'call {seq}: lost or multiply-assigned NCCL kernel')
        comm_ids.update(ids)
        spans=[]
        for a,b in sorted((int(by_id[i]['start_ns']),int(by_id[i]['end_ns'])) for i in ids):
            if spans and spans[-1][1]>=a: spans[-1]=(spans[-1][0],max(b,spans[-1][1]))
            else: spans.append((a,b))
        require(int(c['gpu_ns'])==sum(b-a for a,b in spans)>0,f'call {seq}: NCCL kernel union does not match ledger')
        fb_ports.extend((seq,a,b,ids) for a,b in spans)
        # Stage/copy kernels in a c10d API range may launch *before* its first
        # NCCL kernel. Use runtime issue order, retaining the API sequence separately.
        first=min(int(by_id[i]['launch_ns']) for i in ids); last=max(int(by_id[i]['launch_ns']) for i in ids)
        require(int(c['launch_ns'])<=first, f'call {seq}: device issue before logical call')
        if last>first and any(int(k['kernel_id']) not in ids and first<int(k['launch_ns'])<last for k in kernels):
            raise ValueError(f'call {seq}: interleaved launches cannot be one communication slot')
        events.append((first,'collective',c))
    require(comm_ids=={i for i,k in by_id.items() if k['kind']=='nccl'},'unassigned NCCL work')
    # A fused GPU kernel cannot be divided into fictitious dgrad and wgrad at a TP boundary.
    # Preserve other concurrency as evidence of a limitation of the serial replay.
    overlap=[]
    for seq,a,b,ids in fb_ports:
        for k in kernels:
            start=int(k['start_ns'])
            if start>=b: break  # selected() retains the SQLite order by device start
            end=int(k['end_ns'])
            if end<=a: continue
            i=int(k['kernel_id'])
            if i in ids: continue
            overlap.append(dict(collective_seq=seq,kernel_id=i,overlap_ns=min(b,end)-max(a,start),phase=k['phase']))
            if k['kind']=='compute' and k['phase']=='joint_bwd' and (start<a<end or start<b<end):
                flags.append(f'joint_bwd kernel {i} spans a device boundary of collective {seq}')
    diagnostic.update(collective_gpu_span_overlaps=overlap, joint_boundary_errors=flags)
    if flags and not diagnostic.get('serialized_rank_diagnostic'):
        raise ValueError('; '.join(flags[:8]))
    events.sort(key=lambda e:e[0]); is_backward=False; rows=[]
    for t,kind,e in events:
        phase=e['phase']; slot=SLOT[phase]; inv=e['invocation']
        if slot=='fwd': require(not is_backward, f'forward launch after backward at ns={t}')
        else: is_backward=True
        if (kind=='compute' and rows and not rows[-1]['collective_seq'] and rows[-1]['phase']==phase
                and rows[-1]['invocation']==inv):
            r=rows[-1]; r['compute_ns']+=int(e['duration_ns']); r['kernel_ids'].append(int(e['kernel_id'])); continue
        r=dict(slot=slot,phase=phase,invocation=inv,kernel_ids=[],collective_seq='',op='NONE',compute_ns=0,
               logical_bytes=0,effective_bytes=0,collective_gpu_ns=0,**dict.fromkeys(META,''))
        if kind=='compute':
            r['compute_ns']=int(e['duration_ns']); r['kernel_ids']=[int(e['kernel_id'])]
        else:
            r.update({k:e[k] for k in META}); n=int(e['logical_bytes'])
            # The event scheduler promotes forward messages below 4 KiB at issue time.
            r.update(collective_seq=int(e['seq']),op=e['op'],kernel_ids=json.loads(e['kernel_ids']),logical_bytes=n,
                     effective_bytes=max(4096,n) if slot=='fwd' else n,collective_gpu_ns=int(e['gpu_ns']))
        rows.append(r)
    observed=[r['collective_seq'] for r in rows if r['collective_seq']!='']
    require(observed==sorted(set(observed)), 'collective issuer order ambiguous')
    arranged=[r for r in rows if r['slot']=='fwd']+list(reversed([r for r in rows if r['slot']!='fwd']))
    for i,r in enumerate(arranged): r.update(row_index=i,name=f'q35_{i}_{r["slot"]}')
    return arranged


def text(rows,variant):
    lines=[HEADER,str(len(rows))]
    for r in rows:
        fields=[r['name'],'-1']
        for s in SLOTS:
            active=s==r['slot']; c=r['compute_ns'] if active and variant!='comm-only' else 0
            op=r['op'] if active and variant!='compute-only' else 'NONE'
            fields.extend((str(c),op,str(r['logical_bytes'] if op!='NONE' else 0)))
        lines.append(' '.join([*fields,'0']))
    return '\n'.join(lines)+'\n'


def decode(content):
    lines=content.splitlines(); require(lines and lines[0]==HEADER,'header mismatch')
    require(len(lines)>2 and lines[1]==str(len(lines)-2),'wrong data row count')
    out={}; names=set()
    for i,line in enumerate(lines[2:]):
        f=line.split(); require(len(f)==12 and f[1]=='-1' and f[-1]=='0',f'row {i} format mismatch')
        require(f[0] not in names,'nonunique layer name'); names.add(f[0])
        for slot,j in zip(SLOTS,[2,5,8]):
            c,o,b=int(f[j]),f[j+1],int(f[j+2]); require(0<=c<2**64 and 0<=b<2**64,'integer out of range')
            require(o in OPS|{'NONE'} and (o=='NONE')==(b==0),f'invalid comm slot {i}/{slot}')
            out[i,slot]=(f[0],c,o,b)
    order=[(i,'fwd') for i in range(len(names))]+[(i,s) for i in reversed(range(len(names))) for s in ('ig','wg')]
    return [(i,s,*out[i,s]) for i,s in order]


def ledger_totals(kernels):
    out=Counter()
    for k in kernels:
        if k['kind']=='compute': out[SLOT[k['phase']]]+=int(k['duration_ns'])
    return out


def verify(content,variant,rows,kernels,calls):
    slots=decode(content); actual=[]; comp=Counter(); ids=[]
    ks={int(k['kernel_id']):k for k in kernels}; by_seq={int(c['seq']):c for c in calls}
    for row in rows:
        seq=row['collective_seq']; group=[ks[i] for i in row['kernel_ids']]
        if seq!='':
            c=by_seq[seq]
            require(json.loads(c['kernel_ids'])==row['kernel_ids'] and row['phase']==c['phase']
                    and all(row[k]==c[k] for k in META) and int(row['logical_bytes'])==int(c['logical_bytes']),
                    f'call {seq}: row map differs from logical ledger')
        else:
            require(all(k['kind']=='compute' and k['phase']==row['phase'] and k['invocation']==row['invocation'] for k in group)
                    and row['compute_ns']==sum(int(k['duration_ns']) for k in group),f'row {row["row_index"]}: kernel map not conserved')
    for i,s,name,c,o,b in slots:
        row=rows[i]; require(name==row['name'],'row map name mismatch')
        active=s==row['slot']; expect=row['compute_ns'] if active and variant!='comm-only' else 0
        require(c==expect,f'row {i}: shifted compute'); comp[s]+=c
        if active: ids+=row['kernel_ids']
        if o!='NONE': actual.append((row['collective_seq'],s,'TP',o,b))
    expected=[] if variant=='compute-only' else [(int(x['seq']),SLOT[x['phase']],x['group'],x['op'],int(x['logical_bytes'])) for x in sorted(calls,key=lambda x:int(x['seq']))]
    require(actual==expected,f'{variant}: round-trip collective sequence differs')
    require(sorted(ids)==sorted(int(k['kernel_id']) for k in kernels),'kernel mapping not bijective')
    require(comp==(Counter() if variant=='comm-only' else ledger_totals(kernels)),f'{variant}: compute differs from independent kernel ledger')
    if variant=='workload':
        launches=[(int(k['launch_ns']),'compute',int(k['kernel_id'])) for k in kernels if k['kind']=='compute']
        launches.extend((min(int(ks[i]['launch_ns']) for i in json.loads(c['kernel_ids'])),'collective',int(c['seq'])) for c in calls)
        require(len({t for t,kind,i in launches})==len(launches),'ambiguous simultaneous compute/collective issue order')
        decoded=[]
        for i,s,*_ in slots:
            row=rows[i]
            if s!=row['slot']: continue
            if row['collective_seq']!='': decoded.append(('collective',row['collective_seq']))
            else: decoded.extend(('compute',kid) for kid in row['kernel_ids'])
        require(decoded==[(kind,i) for t,kind,i in sorted(launches)],'combined compute/collective issue order changed')


def generate(args):
    r=args.replay; report={'generated':False,'scope':'measured FB only; host gaps, launch and stream overlap are not simulated'}
    try:
        cap,ks,cs=selected(r,args.manifest); manifest=read_json(args.manifest); model(read_json(args.config),manifest)
        diag=cap.get('diagnostic_selected')
        report.update(selected=cap['selected'],diagnostic_selected=diag,serialized_rank_diagnostic=bool(diag),
                      ledger_sha256={f:digest(r/f) for f in ('capture.json','kernels.csv','collectives.csv')},config_sha256=digest(args.config))
        if diag:
            report['scope']='Not a common replay. Four identical copies of this measured rank/step; only issuer order and durations, not inter-stream overlap, are encoded.'
        rows=encode_events(ks,cs,report); variants={}
        for variant in ('workload','compute-only','comm-only'):
            data=text(rows,variant); verify(data,variant,rows,ks,cs); variants[variant]=data
        for variant,data in variants.items():
            path=r/(variant+'.txt'); path.write_text(data); verify(path.read_text(),variant,rows,ks,cs)
        with (r/'rows.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,FIELDS); w.writeheader()
            for row in rows: w.writerow(dict(row,kernel_ids=json.dumps(row['kernel_ids'],separators=(',',':'))))
        report.update(generated=True,rows=len(rows),compute_ns=dict(ledger_totals(ks)),collectives=len(cs),
                      compute_kernels=sum(k['kind']=='compute' for k in ks),nccl_kernels=sum(k['kind']=='nccl' for k in ks),
                      roundtrip=['all 3 variants parsed from disk','12 fields, integer ns/bytes and exact header',
                                 'kernel ID bijection; compute conserved by FWD/IG/WG','logical calls and input/output bytes preserved',
                                 'full variant matches combined compute/collective host issue sequence'],
                      encoded_sha256={name:digest(r/(name+'.txt')) for name in variants})
    except (ValueError,KeyError) as ex:
        report['error']=str(ex); raise
    finally: save(r/'representability.json',report)


def rank_diagnostics(args):
    """Keep strict selection and issues intact; materialize each actual rank's own inputs."""
    root=args.replay
    cap=read_json(root/'capture.json')
    selections=cap.get('diagnostic_selections',[])
    require([s['rank'] for s in selections]==list(range(4)), 'no complete four-rank diagnostic candidates')
    hashes={f:digest(root/f) for f in ('capture.json','collectives.csv','kernels.csv')}
    dirs={}
    for sel in selections:
        out=root/'diagnostics'/f"rank-{sel['rank']}"; out.mkdir(parents=True,exist_ok=False)
        dirs[str(sel['rank']),str(sel['step'])]=out
        save(out/'capture.json',dict(case=cap['case'],run=cap['run'],sources=cap['sources'],
             manifest_sha256=cap['manifest_sha256'],pack_sha256=cap['pack_sha256'],selected=None,
             diagnostic_selected=sel,source_sha256=hashes,issues=cap['issues']))
    for name in ('kernels.csv','collectives.csv'):
        with ExitStack() as stack:
            reader=csv.DictReader(stack.enter_context((root/name).open()))
            writers={key:csv.DictWriter(stack.enter_context((out/name).open('x',newline='')),reader.fieldnames)
                     for key,out in dirs.items()}
            for w in writers.values(): w.writeheader()
            for row in reader:
                w=writers.get((row['rank'],row['step']))
                if w is not None and row['in_fb']=='1': w.writerow(row)
    failed=[]
    for out in dirs.values():
        try:
            generate(argparse.Namespace(replay=out,manifest=args.manifest,config=args.config))
            print(f'Encoded diagnostic: {out}',flush=True)
        except (KeyError,ValueError) as ex:
            failed.append(f'{out}: {ex}')
    require(not failed,'; '.join(failed))


def check_backend(path,rows,ks,backend):
    with path.open() as f: records=list(csv.reader(f,skipinitialspace=True))
    names={r['name']:r for r in rows}; seen=set(); summary={}; stage_sums=None
    want=ledger_totals(ks); zero=Decimal(0); total=None
    precision=Decimal('0.5') if backend=='analytical' else Decimal('0.0000005')
    header=None
    for i,values in enumerate(records):
        if not values: continue
        if values[0]=='File name':
            total=Decimal(records[i+1][values.index('total comp')].strip().split()[0]); continue
        if values[0]=='layer_name': header=values; continue
        if not header: continue
        if values[0]=='SUM':
            stage_sums={s:Decimal(values[header.index(s+' compute')]) for s in SLOTS}; continue
        row=names.get(values[0]);
        if not row: continue
        require(row['name'] not in seen,f'{backend}: duplicate {row["name"]}'); seen.add(row['name'])
        for s in SLOTS:
            actual=Decimal(values[header.index(s+' compute')]); raw=int(row['compute_ns']) if s==row['slot'] else 0
            require(abs(actual-Decimal(raw)/1000)<=precision,f'{backend}: {row["name"]}/{s}: {actual} us vs {raw} ns')
            require(Decimal(values[header.index(s+' total comm')])==zero,f'{backend}: communication in compute-only result')
    require(seen==set(names), f'{backend}: missing backend rows {set(names)-seen}')
    require(total is not None and abs(total-Decimal(sum(want.values()))/1000)<=Decimal('0.5'),f'{backend}: high precision ledger differs from displayed total comp {total}')
    if stage_sums is not None:
        for s,v in stage_sums.items(): require(abs(v-Decimal(want[s])/1000)<=precision,f'{backend}: phase SUM mismatch {s}')
    summary.update(total_display_us=str(total),phase_report_us={s:str(v) for s,v in stage_sums.items()} if stage_sums else None,checked_rows=len(seen))
    return summary


def check(args):
    r=args.replay; cap,ks,cs=selected(r); rep=read_json(r/'representability.json')
    require(rep['generated'] and rep['selected']==cap['selected'] and rep.get('diagnostic_selected')==cap.get('diagnostic_selected')
            and all(digest(r/k)==v for k,v in rep['ledger_sha256'].items()),'stale or failed ledger')
    with (r/'rows.csv').open() as f: rows=list(csv.DictReader(f))
    for i,row in enumerate(rows):
        require(int(row['row_index'])==i,'row map order'); row['compute_ns']=int(row['compute_ns']); row['kernel_ids']=json.loads(row['kernel_ids'])
        if row['collective_seq']: row['collective_seq']=int(row['collective_seq'])
    require(digest(r/'compute-only.txt')==rep['encoded_sha256']['compute-only'],'compute-only SHA mismatch')
    verify((r/'compute-only.txt').read_text(),'compute-only',rows,ks,cs)
    result={'passed':False,'scope':rep['scope'],'selected':cap['selected'],'diagnostic_selected':cap.get('diagnostic_selected'),
            'ledger_ns':dict(ledger_totals(ks)),'joint_bwd_ns':sum(int(k['duration_ns']) for k in ks if k['kind']=='compute' and k['phase']=='joint_bwd')}
    try:
        for backend in ('analytical','ns3'): result[backend]=check_backend(getattr(args,backend),rows,ks,backend)
        result['passed']=True
    except ValueError as ex:
        result['error']=str(ex); raise
    finally: save(r/'M1.json',result)


def main():
    p=argparse.ArgumentParser(description=__doc__); cmds=p.add_subparsers(dest='cmd',required=True)
    g=cmds.add_parser('generate'); d=cmds.add_parser('rank-diagnostics'); c=cmds.add_parser('check')
    for pp in (g,d,c): pp.add_argument('--replay',required=True,type=Path)
    for pp in (g,d):
        for x in ('manifest','config'): pp.add_argument('--'+x,required=True,type=Path)
    for x in ('analytical','ns3'): c.add_argument('--'+x,required=True,type=Path)
    args=p.parse_args()
    try: {'generate':generate,'rank-diagnostics':rank_diagnostics,'check':check}[args.cmd](args)
    except (KeyError,ValueError) as ex: sys.exit(str(ex))


if __name__=='__main__': main()
