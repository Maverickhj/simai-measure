"""Generate exact native-collective requests from captured or encoded events."""
import csv
import hashlib
import json
from pathlib import Path

DTYPES = {'bf16': ('bfloat16', 2), 'fp16': ('half', 2), 'fp32': ('float', 4),
          'fp64': ('double', 8), 'int32': ('int32', 4), 'int64': ('int64', 8),
          'uint8': ('uint8', 1), 'int8': ('int8', 1)}
GROUPS = {'TP', 'DP', 'EP', 'DP_EP', 'PP'}
MIB = 1048576


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def positive(value, field):
    text = str(value)
    if not text.isascii() or not text.isdigit() or int(text) < 1:
        raise ValueError(f'{field} must be a positive decimal integer: {value!r}')
    return int(text)


def normalize(row, placements=None):
    """Normalize one measured event; never invent missing dtype or placement."""
    op = row['op']
    if op not in ('ALLREDUCE', 'ALLGATHER'):
        raise ValueError(f'unsupported native benchmark operation: {op}')
    group = row.get('group')
    if group not in GROUPS:
        raise ValueError(f'unknown group: {group!r}')
    ranks = row.get('ranks')
    if isinstance(ranks, str):
        ranks = json.loads(ranks)
    if not isinstance(ranks, list) or not ranks or any(type(r) is not int or r < 0 for r in ranks) or len(set(ranks)) != len(ranks):
        raise ValueError('ranks must be a nonempty ordered list of distinct nonnegative integers')
    dtype = row.get('dtype')
    if dtype not in DTYPES:
        raise ValueError(f'unsupported or missing dtype: {dtype!r}')
    width = DTYPES[dtype][1]
    if row.get('dtype_bytes') not in (None, '') and positive(row['dtype_bytes'], 'dtype_bytes') != width:
        raise ValueError('dtype and dtype_bytes disagree')
    n_in = positive(row.get('input_numel'), 'input_numel')
    n_out = positive(row.get('output_numel'), 'output_numel')
    logical = positive(row.get('logical_bytes'), 'logical_bytes')
    effective = positive(row.get('effective_bytes') or logical, 'effective_bytes')
    if effective != logical:
        raise ValueError('logical/effective bytes differ: explicit mapping review required')
    reduction = row.get('reduction')
    if op == 'ALLREDUCE':
        if reduction != 'SUM' or n_in != n_out or logical != n_in * width:
            raise ValueError('AR requires SUM and equal full input/output byte counts')
    elif reduction != 'NONE' or n_out != n_in * len(ranks) or logical != n_out * width:
        raise ValueError('AG requires NONE reduction and full output = rank input * nranks')
    placement = row.get('placement')
    if placement in (None, '', 'unknown'):
        placement = (placements or {}).get(op)
    if placement not in ('in_place', 'out_of_place'):
        raise ValueError('placement evidence missing; provide an explicit documented measurement placement')
    # nccl-tests aligns per-rank AG counts to 16 bytes. Refuse rounded payloads.
    if op == 'ALLGATHER' and logical % (16 * len(ranks)):
        raise ValueError('AG full bytes must align to 16 bytes per rank for native nccl-tests')
    if len(ranks) > 2147483647 or logical > 18446744073709551615:
        raise ValueError('request exceeds Analytical integer range')
    return dict(group=group, ranks=ranks, nranks=len(ranks), op=op, dtype=dtype,
                dtype_bytes=width, reduction=reduction, placement=placement,
                input_numel=n_in, output_numel=n_out, bytes=logical)


def request_id(request):
    encoded = json.dumps(request, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(encoded).hexdigest()


def build_requests(paths, *, placements=None, placement_evidence=None):
    """Return a deterministic plan, retaining every source event and blockers."""
    if placements and not placement_evidence:
        raise ValueError('explicit placement requires placement_evidence')
    requests, events, blocked, inputs, projected = {}, [], [], [], {}
    for path in sorted({Path(p).resolve(strict=True) for p in paths}):
        inputs.append({'path': str(path), 'sha256': sha256(path)})
        with path.open(newline='') as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or 'op' not in reader.fieldnames:
                raise ValueError(f'{path}: not a collective event/encoded row CSV')
            for line, row in enumerate(reader, 2):
                event = dict(source=str(path), line=line, op=row.get('op'))
                events.append(event)
                if row.get('op') == 'NONE':
                    event['status'] = 'none'
                    continue
                try:
                    size = positive(row.get('effective_bytes') or row.get('logical_bytes'), 'bytes')
                    if size < MIB:
                        event.update(status='native-small' if size > 1 else 'native-special', bytes=size)
                        continue
                    req = normalize(row, placements)
                    ident = request_id(req)
                    key = (req['group'], req['nranks'], req['op'], req['bytes'])
                    if key in projected and projected[key] != ident:
                        raise ValueError(f'distinct semantics collide in Analytical key {key}')
                    projected[key] = ident
                    requests.setdefault(ident, dict(request_id=ident, **req))
                    event.update(status='pending', request_id=ident)
                    event['placement_source'] = (row.get('placement_evidence') or 'captured placement') if row.get('placement') in ('in_place', 'out_of_place') else placement_evidence
                except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
                    event.update(status='blocked', reason=str(exc))
                    blocked.append(dict(event))
    if not inputs:
        raise ValueError('at least one event CSV is required')
    return dict(schema_version=1, policy='analytical-exact-large-v1',
                inputs=inputs, requests=sorted(requests.values(), key=lambda r: (r['group'], r['nranks'], r['op'], r['bytes'], r['request_id'])),
                events=events, blocked=blocked, ready=not blocked,
                placement_overrides=placements or {}, placement_evidence=placement_evidence)


def load_plan(path):
    plan = json.loads(Path(path).read_text())
    if plan.get('schema_version') != 1 or plan.get('ready') is not True or plan.get('blocked'):
        raise ValueError('measurement plan is unsupported or blocked')
    seen, keys = set(), set()
    for req in plan['requests']:
        canonical = normalize(dict(req, logical_bytes=req['bytes']))
        if any(req.get(field) != value for field, value in canonical.items()) or req['request_id'] != request_id(canonical) or req['request_id'] in seen:
            raise ValueError('invalid or duplicate request identity')
        key = (req['group'], req['nranks'], req['op'], req['bytes'])
        if key in keys or req['bytes'] < MIB:
            raise ValueError('duplicate Analytical key or small message in measured plan')
        seen.add(req['request_id'])
        keys.add(key)
    return plan
