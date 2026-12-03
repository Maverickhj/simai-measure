"""Parse actual Nsight launches and Kineto calls; refuse incomplete common replays.

Use --historical-case NAME without --manifest to inventory an unmarked trace. This
mode never selects a step. All intervals in Nsight-derived files are integer ns;
Kineto timestamps are local to their separate capture and never compared with them.
"""
import argparse
import bisect
import csv
import gzip
import hashlib
import json
import re
import sqlite3
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


MARK = 'SIMAI '
SEQ = re.compile(r'(?:stashed )?seq\s*=\s*(\d+)')
KERNEL = 'CUPTI_ACTIVITY_KIND_KERNEL'
NATIVE = {'ncclAllReduce': 'ALLREDUCE', 'ncclAllGather': 'ALLGATHER',
          'ncclReduceScatter': 'REDUCESCATTER', 'ncclAllToAll': 'ALLTOALL',
          'ncclBroadcast': 'BROADCAST', 'ncclReduce': 'REDUCE'}
DTYPES = {'bfloat16': ('bf16', 2), 'bf16': ('bf16', 2), 'half': ('fp16', 2),
          'float16': ('fp16', 2), 'float': ('fp32', 4), 'float32': ('fp32', 4),
          'fp32': ('fp32', 4), 'double': ('fp64', 8), 'float64': ('fp64', 8),
          'int': ('int32', 4), 'int32': ('int32', 4), 'long': ('int64', 8),
          'int64': ('int64', 8), 'byte': ('uint8', 1), 'uint8': ('uint8', 1),
          'int8': ('int8', 1), 'bool': ('bool', 1)}
COMMON = 'case run rank step pid in_fb phase invocation role'.split()
META = 'group ranks op reduction dtype dtype_bytes input_numel output_numel logical_bytes'.split()
SEMANTIC_EVIDENCE = 'placement placement_evidence placement_scope dtype_evidence reduction_evidence capture_source graph_coverage'.split()
KCOLS = COMMON + 'kernel_id gpu stream start_ns end_ns duration_ns launch_ns tid correlation_id kernel_name kind evidence collective_seq'.split()
CCOLS = COMMON + ['seq', 'marker_seq', 'range_id', 'launch_ns', *META, *SEMANTIC_EVIDENCE, 'algorithms', 'protocols', 'kernel_ids', 'gpu_ns', 'kernel_sum_ns', 'shape_event_id', 'evidence']
MCOLS = COMMON + 'activity_id kind gpu stream bytes start_ns end_ns duration_ns launch_ns tid correlation_id evidence'.split()
SCOLS = COMMON + ['source', 'kind', 'start_ns', 'end_ns', 'range_id', 'pack_sha256']
SHCOLS = COMMON + ['trace', 'shape_event_id', 'launch_ns', 'marker_seq', *META, *SEMANTIC_EVIDENCE, 'input_dims', 'evidence']
PHASES = {'fwd', 'dgrad', 'wgrad', 'joint_bwd'}
UNOWNED = {'unattributed_fwd','unattributed_bwd'}


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')


def csvout(path, fields, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fields, extrasaction='ignore'); w.writeheader()
        for row in rows:
            w.writerow({k: json.dumps(v, separators=(',', ':')) if isinstance(v, (list, dict, tuple)) else v for k, v in row.items()})


class Issues:
    def __init__(self):
        self.count = Counter(); self.examples = defaultdict(list)

    def add(self, name, detail):
        self.count[name] += 1
        if len(self.examples[name]) < 8:
            self.examples[name].append(detail)

    def result(self):
        return {k: {'count': v, 'examples': self.examples[k]} for k, v in self.count.items()}


@dataclass(frozen=True)
class Span:
    id: int
    tid: int
    pid: int
    start: int
    end: int
    name: str
    marker: dict | None


def marker(name):
    return json.loads(name[len(MARK):]) if name.startswith(MARK) else None


class Index:
    """Sorted starts and subtree end maxima; output only intervals covering the point."""
    def __init__(self, spans):
        self.rows = sorted(spans, key=lambda s: (s.start, -s.end, s.id))
        self.starts = [s.start for s in self.rows]
        self.base = 1 << max(0, (len(self.rows)-1).bit_length())
        self.ends = [float('-inf')] * (2*self.base)
        for i, s in enumerate(self.rows):
            self.ends[self.base+i] = s.end
        for i in range(self.base-1, 0, -1):
            self.ends[i] = max(self.ends[2*i], self.ends[2*i+1])

    def at(self, time):
        limit = bisect.bisect_right(self.starts, time)
        out = []; pending = [(1, 0, self.base)]
        while pending:
            i, lo, hi = pending.pop()
            if lo >= limit or self.ends[i] <= time:
                continue
            if hi-lo == 1:
                out.append(self.rows[lo]); continue
            mid = (hi+lo)//2
            pending.extend(((i*2, lo, mid), (i*2+1, mid, hi)))
        return sorted(out, key=lambda s: (s.end-s.start, -s.start, s.id))


class Scopes:
    def __init__(self, spans, issues):
        self.spans = spans
        local, windows = defaultdict(list), defaultdict(list)
        self.rank = {}
        for s in spans:
            local[(s.pid,s.tid)].append(s)
            m = s.marker
            if m:
                r = int(m['rank'])
                if r != self.rank.setdefault(s.pid, r):
                    issues.add('conflicting rank for process', s.pid)
                if m['kind'] in ('step', 'fb', 'phase'):
                    windows[s.pid].append(s)
        self.local = {k: Index(v) for k, v in local.items()}
        self.windows = {k: Index(v) for k, v in windows.items()}
        self.forward = defaultdict(set)

    def at(self, pid, tid, time):
        a = self.local.get((pid,tid)); b = self.windows.get(pid)
        return (a.at(time) if a else [], b.at(time) if b else [])

    def describe(self, pid, tid, time):
        local, windows = self.at(pid, tid, time)
        m = next((s.marker for s in local if s.marker and s.marker['kind'] in ('module','collective')), {})
        if not m.get('invocation'):
            m = next((s.marker for s in local if s.marker and s.marker['kind']=='module'), m)
        phase = next((s.marker.get('phase') for s in windows if s.marker['kind']=='phase'), '')
        phase = m.get('phase') or phase or 'unattributed'
        inv, role = m.get('invocation',''), m.get('role','')
        if not role:
            role = next((s.marker['role'] for s in local if s.marker and 'role' in s.marker), '')
        step = (windows[0].marker if windows else m).get('step', '')
        evidence = next((s.name for s in local if not s.marker), '')
        if phase in ('joint_bwd','wgrad','dgrad'):
            for s in local:
                if re.search(r'\bdgrad_gemm\b|\.dgrad_gemm', s.name, re.I): phase='dgrad'; break
                if re.search(r'\bwgrad_gemm\b|\.wgrad_gemm', s.name, re.I): phase='wgrad'; break
            if not inv:
                for s in local:
                    seq = SEQ.search(s.name)
                    if seq and ('Backward' in s.name or 'stashed seq' in s.name):
                        vals = self.forward.get((pid,step,seq[1]), set())
                        if len(vals)==1:
                            inv, role = next(iter(vals)); evidence = 'autograd '+s.name
                        break
        if not inv and phase in ('fwd','joint_bwd'):
            phase = 'unattributed_fwd' if phase=='fwd' else 'unattributed_bwd'
        return dict(pid=pid, rank=self.rank.get(pid,''), step=step,
                    in_fb=int(any(s.marker['kind']=='fb' for s in windows)), phase=phase,
                    invocation=inv, role=role, evidence=evidence), local

    def index_autograd(self):
        for s in self.spans:
            seq = SEQ.search(s.name)
            if not seq or 'Backward' in s.name or 'stashed seq' in s.name:
                continue
            d,_ = self.describe(s.pid,s.tid,s.start)
            if d['phase']=='fwd' and d['invocation']:
                self.forward[s.pid,d['step'],seq[1]].add((d['invocation'],d['role']))


def normalize_op(op):
    n = str(op).upper().replace('_','').replace('NCCL:', '')
    for token in ('ALLGATHER','REDUCESCATTER','ALLREDUCE','ALLTOALL','BARRIER','BROADCAST'):
        if token in n:
            return 'BARRIER' if 'BARRIER' in n else token
    return n


def meta(d):
    op = normalize_op(d.get('op',''))
    raw = str(d.get('dtype','')).lower().removeprefix('torch.')
    dtype, size = DTYPES.get(raw, (raw, 0))
    a, b = d.get('input_numel'), d.get('output_numel')
    a, b = (int(a) if a is not None else None), (int(b) if b is not None else None)
    count = b if op=='ALLGATHER' else a
    ranks=d.get('ranks',[]); ranks=json.loads(ranks) if isinstance(ranks,str) else ranks
    group=d.get('group','')
    if group == 'TENSOR_MODEL_PARALLEL_GROUP': group='TP'
    if group == 'DATA_PARALLEL_GROUP': group='DP'
    reduction=str(d.get('reduction') or '').upper().removeprefix('REDOPTYPE.').removeprefix('REDUCEOP.')
    return dict(op=op, group=group, ranks=ranks, reduction=reduction, dtype=dtype, dtype_bytes=size,
                input_numel=a, output_numel=b, logical_bytes=count*size if size and count is not None else None,
                **{key: d.get(key, '') for key in SEMANTIC_EVIDENCE})


def union_ns(records):
    total = 0; last = None
    for start,end in sorted((r['start_ns'],r['end_ns']) for r in records):
        if last is None or start>=last: total += end-start
        elif end>last: total += end-last
        last = end if last is None else max(last,end)
    return total


def span_rows(scopes, source, case, run):
    for s in scopes.spans:
        m = s.marker
        if m:
            d, _ = scopes.describe(s.pid,s.tid,s.start)
            yield dict(d, **{'case':case, 'run':run, 'source':source, 'kind':m['kind'], 'start_ns':s.start,
                             'end_ns':s.end, 'range_id':s.id, 'pack_sha256':m.get('pack_sha256',''),
                             'invocation':m.get('invocation',''), 'role':m.get('role',''), 'phase':m.get('phase',d['phase'])})


def shape_capture(path, case, run, issues):
    with (gzip.open if path.suffix=='.gz' else open)(path,'rt') as f:
        doc = json.load(f)
    rank = int(doc['distributedInfo']['rank'])
    events = doc['traceEvents']; spans=[]
    for i,e in enumerate(events):
        if e.get('ph')=='X' and e.get('cat') in ('user_annotation','cpu_op'):
            m=marker(e['name'])
            if m:
                if int(m['rank']) != rank: issues.add('Kineto rank mismatch', str(path))
                t=round(e['ts']*1000); spans.append(Span(i,e['tid'],e['pid'],t,t+round(e['dur']*1000),e['name'],m))
    scopes=Scopes(spans,issues); calls=[]; ops=Counter()
    for i,e in enumerate(events):
        if e.get('cat')!='cpu_op' or e.get('ph')!='X': continue
        t=round(e['ts']*1000); d, local=scopes.describe(e['pid'],e['tid'],t)
        a=e.get('args',{}); dims=json.dumps(a.get('Input Dims',[]),separators=(',',':'))
        if 'Input Dims' in a:
            ops[rank,d['step'],d['phase'],d['invocation'],e['name'],dims] += 1
        if e['name']!='record_param_comms' or a['Collective name']=='wait': continue
        m=next((s.marker for s in local if s.marker['kind']=='collective'),{})
        v=meta(dict(op=a['Collective name'], group=a.get('Process Group Description'),ranks=a.get('Process Group Ranks',[]),
                    dtype=a.get('dtype'),input_numel=a.get('In msg nelems'),output_numel=a.get('Out msg nelems'),reduction=m.get('reduction'),
                    **{key: m.get(key, '') for key in SEMANTIC_EVIDENCE}))
        if m and d['in_fb']:
            explicit=meta(m)
            for k in ('op','ranks','dtype','input_numel','output_numel'):
                if v[k]!=explicit[k]: issues.add('shape wrapper differs from c10d', [rank,i,k,v[k],explicit[k]])
        calls.append(dict(d, **v, **{'case':case,'run':run,'rank':rank,'trace':path.name,'shape_event_id':i,
                                      'launch_ns':t,'marker_seq':m.get('seq'),'input_dims':dims, 'evidence':'record_param_comms'}))
    for s in spans:
        if s.marker['kind']=='collective' and s.marker.get('seq') not in {x['marker_seq'] for x in calls if x['step']==s.marker['step']}:
            d,_=scopes.describe(s.pid,s.tid,s.start)
            if d['in_fb']: issues.add('shape wrapper missing c10d record', [rank,s.id,s.marker])
    return rank, calls, list(span_rows(scopes, 'torch', case, run)), ops


def timing_capture(path, case, run, issues):
    con=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
    ids=dict(con.execute('select id,value from StringIds'))
    pids=dict(con.execute('select globalPid>>24,pid from PROCESSES'))
    spans=[]
    for i,t,a,b,text,textid in con.execute('select rowid,globalTid,start,end,text,textId from NVTX_EVENTS where end > start'):
        name=text or ids.get(textid,''); pid=pids[t>>24]
        spans.append(Span(i,t,pid,a,b,name,marker(name)))
    scopes=Scopes(spans,issues); scopes.index_autograd()
    launches=defaultdict(list)
    for tid,corr,t in con.execute('select globalTid,correlationId,start from CUPTI_ACTIVITY_KIND_RUNTIME where correlationId is not null'):
        launches[tid>>24,corr].append((tid,t))
    calls={}; kern_by_call=defaultdict(list); kernels=[]
    # Prefer an explicit logical call, then PyTorch's outer NCCL op, then the native NCCL API.
    for s in spans:
        m=s.marker or {}; explicit=m.get('kind')=='collective'; torch=s.name.startswith('nccl:')
        if not (explicit or torch or s.name in NATIVE): continue
        d,local=scopes.describe(s.pid,s.tid,s.start)
        parents=[x for x in local if x.id!=s.id and x.end>=s.end]
        if not explicit and any(x.marker and x.marker['kind']=='collective' or not torch and x.name.startswith('nccl:') for x in parents): continue
        op=m.get('op') or (s.name.split(',')[0] if torch else NATIVE.get(s.name))
        calls[s.id]=dict(d, **meta(dict(m,op=op)), **{'case':case,'run':run,'range_id':s.id,'launch_ns':s.start,
                                                      'marker_seq':m.get('seq'),'evidence':s.name,'shape_event_id':''})
    for i,gpid,corr,gpu,stream,a,b,n in con.execute('select rowid,globalPid,correlationId,deviceId,streamId,start,end,demangledName from '+KERNEL+' order by start,rowid'):
        pid=pids[gpid>>24]; matches=launches.get((gpid>>24,corr),[]); name=ids[n]
        comm=bool(re.search(r'(?:^|\W)nccl(?:Dev|Kernel|Func)',name,re.I))
        if len(matches)==1:
            tid,t=matches[0]; d,local=scopes.describe(pid,tid,t)
        else:
            tid=t=None; d,local=scopes.describe(pid,-1,a); d.update(phase='unattributed',evidence=f'{len(matches)} matching runtime launches'); local=[]
            if d['in_fb'] or not matches: issues.add('unresolved runtime launch', [pid,i,corr,len(matches)])
        k=dict(d, case=case,run=run,kernel_id=i, gpu=gpu,stream=stream,start_ns=a,end_ns=b,duration_ns=b-a,launch_ns=t,tid=tid,
               correlation_id=corr,kernel_name=name,kind='nccl' if comm else 'compute',collective_seq='')
        if comm:
            owners=[s.id for s in local if s.id in calls]
            if len(owners)==1: kern_by_call[owners[0]].append(k)
            elif k['in_fb'] or not scopes.rank: issues.add('NCCL kernel without unique logical call', [pid,i,owners])
        kernels.append(k)
    # CUPTI memory activities are not compute kernels. Keep their measured
    # intervals and boundaries separately rather than charging them to M1.
    memory=[]; tables={v[0] for v in con.execute("select name from sqlite_master where type='table'")}
    for kind in ('MEMCPY','MEMSET'):
        table='CUPTI_ACTIVITY_KIND_'+kind
        if table not in tables: continue
        for i,gpid,corr,gpu,stream,a,b,size in con.execute('select rowid,globalPid,correlationId,deviceId,streamId,start,end,bytes from '+table):
            pid=pids[gpid>>24]; matches=launches.get((gpid>>24,corr),[])
            if len(matches)==1:
                tid,t=matches[0]; d,_=scopes.describe(pid,tid,t)
            else:
                tid=t=None; d={'pid':pid,'rank':scopes.rank.get(pid,''),'phase':'unattributed','evidence':f'{len(matches)} matching runtime launches'}
            memory.append(dict(d,case=case,run=run,activity_id=i,kind=kind,gpu=gpu,stream=stream,bytes=size,
                               start_ns=a,end_ns=b,duration_ns=b-a,launch_ns=t,tid=tid,correlation_id=corr))
    con.close()
    numbered=Counter(); ordered=sorted(calls.values(),key=lambda c:(c['pid'],c['launch_ns'],c['range_id']))
    for c in ordered:
        key=c['pid'],c['step']; numbered[key]+=1; seq=numbered[key]; c['seq']=seq
        ks=kern_by_call[c['range_id']]; c['kernel_ids']=[k['kernel_id'] for k in ks]
        c['gpu_ns']=union_ns(ks); c['kernel_sum_ns']=sum(k['duration_ns'] for k in ks)
        alg,proto,red=set(),set(),set()
        for k in ks:
            k['collective_seq']=seq
            for tag,vals in [(r'_(RING|TREE|NVLS(?:TREE)?|COLLNET\w*|PAT)(?:_|\b)',alg),
                             (r'_(LL128|LL|SIMPLE)(?:_|\b)',proto),(r'_(SUM|MAX|MIN|PROD|AVG)(?:_|\b)',red)]:
                v=re.search(tag,k['kernel_name'],re.I)
                if v: vals.add(v[1].upper())
        if not c['reduction'] and len(red)==1 and c['op'] in ('ALLREDUCE','REDUCESCATTER'): c['reduction']=next(iter(red))
        if c['reduction'] and not c['reduction_evidence'] and len(red)==1:
            c['reduction_evidence']='associated_nccl_kernel_name'
        c['algorithms']=sorted(alg); c['protocols']=sorted(proto)
    return kernels, ordered, list(span_rows(scopes, 'nsys', case, run)), memory


def grouped(rows, keys):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    return groups


def reconcile(calls, shapes, issues):
    """Across captures join by rank, invocation, phase & position only; compare both measurements."""
    real = grouped((x for x in calls if x['in_fb']), ('rank','step'))
    shape = grouped((x for x in shapes if x['in_fb']), ('rank',))
    reference = {}
    for (rank, step), group in real.items():
        other = sorted(shape.get((rank,), []), key=lambda x:x['launch_ns'])
        if len(group)!=len(other):
            issues.add('Nsight/Kineto logical count differs', [rank,step,len(group),len(other)])
            continue
        signature=[]
        for c,s in zip(group,other):
            loc=[rank,step,c['seq'],s['shape_event_id']]
            if (c['phase'],c['invocation'],c['op'])!=(s['phase'],s['invocation'],s['op']):
                issues.add('ordered structural keys differ', loc); continue
            if c['marker_seq'] != s['marker_seq']:
                issues.add('instrumented call index differs', loc); continue
            for field in META:
                a,b=c[field],s[field]
                if a in ('',None,[],0):
                    c[field]=b
                elif b not in ('',None,[],0) and a!=b:
                    issues.add('logical argument mismatch', loc+[field,a,b])
            # Provenance and Graph coverage are capture-specific, not cross-run
            # identity keys. Placement, when observed on both runs, must agree.
            a,b=c.get('placement',''),s.get('placement','')
            if a in ('',None,'unknown') and b not in ('',None,'unknown'):
                for field in ('placement','placement_evidence','placement_scope'):
                    c[field]=s.get(field,'')
            elif b not in ('',None,'unknown') and a!=b:
                issues.add('logical argument mismatch',loc+['placement',a,b])
            c['shape_event_id']=s['shape_event_id']
            if not c['invocation'] or c['phase'] not in PHASES:
                issues.add('collective attribution missing',loc)
            if not c['gpu_ns'] and len(c['ranks'])!=1:
                issues.add('missing collective device span', loc)
            if c['op'] in ('ALLREDUCE','REDUCESCATTER') and c['reduction'] in ('','UNKNOWN'):
                issues.add('missing reduction', loc)
            signature.append([c[k] for k in ('phase','invocation',*META)])
            signature[-1].append(c.get('placement',''))
        if signature != reference.setdefault(step, signature):
            issues.add('rank collective sequence differs', [rank,step])
    return real


def scope_gate(scopes, manifest, issues):
    required={'gdn':24,'attention':8,'ffn':32,'mtp':1,'embedding':2,'head':2,'ce':2,
              'vision_block':27 if manifest['image_count'] else 0,
              'vision_patch':int(bool(manifest['image_count'])), 'merger':int(bool(manifest['image_count']))}
    groups=grouped(scopes,('source','rank','step')); counts=[]
    for source,steps in [('nsys',range(4,9)),('torch',[4])]:
        for rank in range(4):
            for step in steps:
                key=source,rank,step; spans=groups.get(key,[])
                for kind in ('step','fb'):
                    hits=[x for x in spans if x['kind']==kind]
                    if len(hits)!=1 or hits[0]['pack_sha256']!=manifest['pack_sha256']:
                        issues.add('missing, duplicate or wrong pack window', [*key,kind])
                forward=[x for x in spans if x['kind']=='module' and x['phase']=='fwd']
                seen=Counter(x['role'] for x in forward)
                if len({s['invocation'] for s in forward})!=len(forward):
                    issues.add('nonunique invocation', key)
                for role,n in required.items():
                    if seen[role]!=n:
                        issues.add('role count mismatch: '+role,[*key,n,seen[role]])
                if not seen['final_norm']: issues.add('missing final norm',key)
                counts.append(dict(source=source,rank=rank,step=step,roles=dict(seen)))
    return counts


def kernel_gate(kernels, scopes, issues):
    groups=grouped((k for k in kernels if k['in_fb']),('rank','step'))
    expected=grouped((s for s in scopes if s['source']=='nsys' and s['kind']=='module'
                      and s['phase']=='fwd' and s['role'] in ('gdn','attention','ffn','embedding','head','ce','final_norm','vision_patch','vision_block','merger')),
                     ('rank','step'))
    structure={}
    for rank in range(4):
        for step in range(4,9):
            ks=groups.get((rank,step),[])
            if not ks: issues.add('no FB kernels',[rank,step]); continue
            signature=Counter((k['phase'],k['invocation'],k['kind']) for k in ks)
            ref=structure.setdefault(step,signature)
            if ref!=signature:
                issues.add('rank kernel invocation counts differ',[rank,step,list((ref-signature).items())[:2],list((signature-ref).items())[:2]])
            inv={k['invocation'] for k in ks if k['phase']=='fwd' and k['kind']=='compute'}
            backward={k['invocation'].rsplit('@',1)[0] for k in ks if k['phase'] in ('joint_bwd','wgrad','dgrad') and k['kind']=='compute'}
            # A parent (e.g. vision_block) may delegate every launch to a nested scope.
            for s in expected.get((rank,step),[]):
                if s['invocation'] not in inv and not any(
                    k['phase']=='fwd' and k['kind']=='compute' and k['launch_ns'] is not None
                    and s['start_ns']<=k['launch_ns']<s['end_ns'] for k in ks):
                    issues.add('forward module without compute launch',[rank,step,s['invocation']])
                root=s['invocation'].rsplit('@',1)[0]
                if s['role'] in ('gdn','attention','ffn','head','vision_block') and not any(p==root or p.startswith(root+'.') for p in backward):
                    issues.add('missing backward launches for module',[rank,step,s['invocation']])
            if not any(k['phase'] in ('joint_bwd','wgrad','dgrad') and k['kind']=='compute' for k in ks):
                issues.add('missing backward compute', [rank,step])
            for k in ks:
                if k['phase'] not in PHASES|UNOWNED:
                    issues.add('unplaced FB kernel',[rank,step,k['kernel_id']])


def check_residual_calls(scopes, calls, manifest, issues):
    """Check observed projections, not estimates based on the weight matrices."""
    sides={'gdn':('out_proj','in_proj'),'attention':('linear_proj','linear_qkv'),'ffn':('linear_fc2','linear_fc1')}
    groups=grouped((c for c in calls if c['in_fb']),('rank','step'))
    size=manifest['sequence_length']*4096*2
    for s in scopes:
        if s['source']!='nsys' or s['kind']!='module' or s['phase']!='fwd' or s['role'] not in sides: continue
        root=s['invocation'].rsplit('@',1)[0]+'.'
        for idx,leaf in enumerate(sides[s['role']]):
            matching=[c for c in groups.get((s['rank'],s['step']),[]) if c['invocation'].startswith(root)
                      and c['invocation'].rsplit('@',1)[0].split('.')[-1]==leaf and (c['phase']=='fwd')==(idx==0)
                      and c['op']=='ALLREDUCE' and c['dtype']=='bf16' and c['group']=='TP' and c['logical_bytes']==size]
            if len(matching)!=1:
                issues.add('missing or ambiguous TP residual projection', [s['rank'],s['step'],root,leaf,len(matching)])


def timings(directory,manifest,issues):
    times={}
    for path in sorted(directory.glob('timing-rank-*.jsonl')):
        for line in path.read_text().splitlines():
            v=json.loads(line); key=int(v['rank']),int(v['step'])
            if key[1] not in range(4,9): continue
            if (key in times or v.get('pack_sha256')!=manifest['pack_sha256']
                or not v.get('includes_get_batch') or v.get('includes_finalize') is not False
                or not (0<float(v['fb_ms'])<float('inf'))):
                issues.add('invalid FB timing sample',key)
            times[key]=float(v['fb_ms'])
    spread={}
    for step in range(4,9):
        a=[times[r,step] for r in range(4) if (r,step) in times]
        if len(a)!=4: issues.add('missing device FB timing rank',[step,len(a)]); continue
        spread[step]=max(a)/min(a)-1
        if spread[step]>.05: issues.add('FB rank spread exceeds 5%', [step,spread[step]])
    return times,spread


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--nsys',required=True,type=Path); p.add_argument('--torch-dir',required=True,type=Path)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--manifest',type=Path); g.add_argument('--historical-case')
    p.add_argument('--out',required=True,type=Path); p.add_argument('--timing-dir',type=Path)
    args=p.parse_args(); out=args.out; out.mkdir(parents=True,exist_ok=True)
    issues=Issues(); manifest=json.loads(args.manifest.read_text()) if args.manifest else None
    case=manifest['case'] if manifest else args.historical_case
    run=out.parent.parent.name if manifest else str(args.nsys.parent)
    kernels, calls, scopes, memory=timing_capture(args.nsys,case,run,issues)
    shapes=[]; ops=Counter(); ranks=set()
    for path in sorted(args.torch_dir.glob('rank-*.json*')):
        if path.suffix not in ('.json','.gz'): continue
        rank,c,sc,o=shape_capture(path,case,run,issues)
        if rank in ranks: issues.add('duplicate torch rank',rank)
        ranks.add(rank); shapes.extend(c); scopes.extend(sc); ops.update(o)
    summary=dict(case=case,run=run,manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest() if manifest else None,
                 pack_sha256=manifest['pack_sha256'] if manifest else None,selected=None,shape_ranks=sorted(ranks),
                 sources={'nsys':str(args.nsys),'torch_dir':str(args.torch_dir)},kernels=len(kernels),nsys_calls=len(calls),shape_calls=len(shapes))
    if manifest:
        if ranks!=set(range(4)): issues.add('incomplete torch ranks',sorted(ranks))
        ordered=reconcile(calls,shapes,issues)
        for r in range(4):
            for s in range(4,9):
                if not ordered.get((r,s)): issues.add('missing Nsight FB collectives',[r,s])
        summary['structure']=scope_gate(scopes,manifest,issues)
        kernel_gate(kernels,scopes,issues)
        check_residual_calls(scopes,calls,manifest,issues)
        times,spread=timings(args.timing_dir or args.nsys.parent,manifest,issues)
        summary['fb_ms']=[dict(rank=r,step=s,ms=ms) for (r,s),ms in sorted(times.items())]
        summary['rank_spread_fraction']=spread
        if not issues.count:
            med=statistics.median(times[0,s] for s in range(4,9))
            summary['selected']={'rank':0,'step':min(range(4,9),key=lambda s:(abs(times[0,s]-med),s))}
    else:
        issues.add('historical capture not eligible: no frozen manifest, rank/step instrumentation or four-rank shape window',case)
    stats=[]
    for key,ks in grouped(kernels,('pid','rank','step','in_fb')).items():
        total=sum(k['duration_ns'] for k in ks); union=union_ns(ks)
        stats.append(dict(zip(('pid','rank','step','in_fb'),key), total_ns=total,union_ns=union,
                          overlap_ns=total-union,device_span_ns=max(k['end_ns'] for k in ks)-min(k['start_ns'] for k in ks),
                          compute_ns=sum(k['duration_ns'] for k in ks if k['kind']=='compute'),
                          joint_bwd_ns=sum(k['duration_ns'] for k in ks if k['phase']=='joint_bwd' and k['kind']=='compute'),
                          unowned_ns=sum(k['duration_ns'] for k in ks if not k['invocation']),
                          nccl_ns=sum(k['duration_ns'] for k in ks if k['kind']=='nccl')))
    summary['intervals']=stats; summary['issues']=issues.result()
    summary['unmodeled_memory']=[dict(pid=pid,step=step,in_fb=fb,kind=kind,activities=len(ms),
                                    duration_sum_ns=sum(m['duration_ns'] for m in ms),interval_union_ns=union_ns(ms))
                                for (pid,step,fb,kind),ms in grouped(
                                    (m for m in memory if 'step' in m),('pid','step','in_fb','kind')).items()]
    summary['unattributed_memory_activities']=sum('step' not in m for m in memory)
    csvout(out/'device-memory.csv',MCOLS,memory)
    csvout(out/'kernels.csv',KCOLS,kernels); csvout(out/'collectives.csv',CCOLS,calls)
    csvout(out/'scopes.csv',SCOLS,scopes); csvout(out/'shape-collectives.csv',SHCOLS,shapes)
    fields=['rank','step','phase','invocation','operator','input_dims','calls']
    csvout(out/'shape-operators.csv',fields,(dict(zip(fields,[*key,n])) for key,n in sorted(ops.items(),key=str)))
    dump(out/'capture.json',summary)
    print(json.dumps({k:summary[k] for k in ('case','kernels','nsys_calls','shape_calls','shape_ranks','selected','issues')}))
    if manifest and summary['selected'] is None: raise SystemExit(2)


if __name__=='__main__':
    main()
