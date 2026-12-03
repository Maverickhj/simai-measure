"""Construct an exact cost table from validated independent native launches."""
from collections import defaultdict
import csv
from decimal import Decimal, ROUND_HALF_UP
import json
import math
from pathlib import Path
import statistics

from .benchmark_requests import load_plan, sha256, write_json
from .native_results import validate_native


def build_latency_table(plan_path, measurement, output, *, restarts=5, primary_k=50, max_span_pct=5.0):
    if restarts < 2 or primary_k < 1 or not math.isfinite(max_span_pct) or max_span_pct < 0:
        raise ValueError('invalid latency-table aggregation policy')
    plan = load_plan(plan_path)
    requests = {r['request_id']: r for r in plan['requests']}
    if not requests:
        raise ValueError('cannot publish an empty measurement table')
    root = Path(measurement).resolve(strict=True)
    success = json.loads((root / 'success.json').read_text())
    if success.get('all_correct') is not True or success.get('independent_restarts_per_key_per_k') != restarts:
        raise ValueError('measurement not successful or independent restart count mismatch')
    runtime = json.loads((root / 'runtime.json').read_text())
    settings_path = root / 'settings.json'
    settings = json.loads(settings_path.read_text()) if settings_path.exists() else None
    if settings and settings['plan_sha256'] != sha256(plan_path):
        raise ValueError('measurement and table request plans differ')
    source_files = {str(path): sha256(path) for path in (Path(plan_path), root / 'success.json', root / 'runtime.json', root / 'per-run.csv')}
    if settings:
        source_files[str(settings_path)] = sha256(settings_path)
    groups = defaultdict(dict)
    native_cache, stats_cache, rank_evidence = {}, {}, {}
    with (root / 'per-run.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            ident = row.get('request_id')
            if not ident:
                # Legacy native archives have op/bytes, not request IDs. Only
                # accept an unambiguous projection against the explicit plan.
                matches = [r['request_id'] for r in requests.values() if r['op'] == row['op'] and r['bytes'] == int(row['bytes'])]
                if len(matches) != 1:
                    raise ValueError('legacy launch cannot map unambiguously to measurement request')
                ident = matches[0]
            if ident not in requests:
                raise ValueError('measurement contains an unknown request')
            req = requests[ident]
            rep, k, cycles = int(row['rep']), int(row['k']), int(row['cycles'])
            placement, name = row['placement'], row['run']
            if row['op'] != req['op'] or int(row['bytes']) != req['bytes'] or not 1 <= rep <= restarts or k < 1:
                raise ValueError('measurement request fields or repetition index mismatch')
            dest = (root / 'per-run' / name).resolve(strict=True)
            if not dest.is_relative_to(root / 'per-run'):
                raise ValueError('launch path escapes measurement directory')
            if name not in native_cache:
                exit_record = json.loads((dest / 'exit.json').read_text())
                validation = json.loads((dest / 'validation.json').read_text())
                if exit_record.get('returncode') != 0 or validation.get('passed') is not True:
                    raise ValueError('launch is failed or unvalidated')
                data = json.loads((dest / 'cycles.json').read_text())
                native_cache[name] = data
                rank_files = sorted(dest.glob('rank*.json'))
                rank_evidence[name] = {p.name: json.loads(p.read_text()) for p in rank_files if not p.name.endswith('-libraries.json')}
                for path in (dest / 'cycles.json', dest / 'exit.json', dest / 'validation.json', *rank_files):
                    source_files[str(path)] = sha256(path)
            key = (name, ident, k, cycles)
            if key not in stats_cache:
                stats_cache[key] = validate_native(native_cache[name], req, k, cycles, runtime['nccl_version'])
            verified = stats_cache[key]
            if placement not in verified or float(row['p50_us']) != verified[placement]['p50_us']:
                raise ValueError('stored launch median does not match raw native samples')
            group = groups[ident, k, placement]
            if rep in group or any(value['run'] == name for value in group.values()):
                raise ValueError('duplicate independent launch/repetition')
            group[rep] = {'run': name, 'p50_us': verified[placement]['p50_us']}
    summaries, table, unstable = [], [], []
    for (ident, k, placement), launches in sorted(groups.items()):
        if set(launches) != set(range(1, restarts + 1)):
            raise ValueError('incomplete independent launch group')
        req = requests[ident]
        values = [launches[rep]['p50_us'] for rep in range(1, restarts + 1)]
        median = statistics.median(values)
        span = (max(values) - min(values)) / median * 100
        selected = k == primary_k and placement == req['placement']
        summaries.append(dict(request_id=ident, op=req['op'], bytes=req['bytes'], k=k,
                              placement=placement, selected=selected, median_us=median,
                              launch_medians_us=values, span_pct=span,
                              unstable=span > max_span_pct, launches=list(launches.values())))
        if selected:
            if span > max_span_pct:
                unstable.append(ident)
            ns = int((Decimal(str(median)) * 1000).quantize(Decimal('1'), rounding=ROUND_HALF_UP))
            if not 0 < ns <= 18446744073709551615:
                raise ValueError('aggregated latency outside positive uint64 range')
            table.append(dict(group=req['group'], nranks=req['nranks'], op=req['op'], bytes=req['bytes'], latency_ns=ns))
    expected = {(r['group'], r['nranks'], r['op'], r['bytes']) for r in requests.values()}
    actual = {(r['group'], r['nranks'], r['op'], r['bytes']) for r in table}
    if actual != expected or len(table) != len(expected):
        raise ValueError('primary latency table does not cover every request exactly once')
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / 'summary.json', summaries)
    if unstable:
        write_json(out / 'rejected.json', dict(reason='unstable primary measurements', request_ids=unstable, max_span_pct=max_span_pct))
        raise ValueError('unstable primary measurements: candidate statistics saved; no table published')
    table.sort(key=lambda r: (r['group'], r['nranks'], r['op'], r['bytes']))
    with (out / 'latency.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['group', 'nranks', 'op', 'bytes', 'latency_ns'])
        writer.writeheader()
        writer.writerows(table)
    manifest = dict(schema_version=1, table='latency.csv', table_sha256=sha256(out / 'latency.csv'),
                    measurement_source='independent native nccl-tests', synthetic_values=False,
                    interpolation=False, fitted_parameters=False, requests=plan['requests'],
                    timing=dict(k=primary_k, graph=False, clock='host enqueue through stream completion',
                                rank_statistic='MAX', aggregation='median within launch, median across launches',
                                independent_launches=restarts, max_span_pct=max_span_pct),
                    required_keys=[{k: r[k] for k in ('group', 'nranks', 'op', 'bytes')} for r in table],
                    coverage=1.0, settings=settings, runtime=runtime, rank_evidence=rank_evidence,
                    source_files_sha256=source_files, summary_sha256=sha256(out / 'summary.json'))
    write_json(out / 'manifest.json', manifest)
    return out
