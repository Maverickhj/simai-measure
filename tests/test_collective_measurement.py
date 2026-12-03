"""CPU-only semantic tests; native JSON here is synthetic, never published data."""
import copy
import csv
import json
from pathlib import Path
import tempfile
import unittest

from simai_measure.collective_measurement.benchmark import command, request_groups
from simai_measure.collective_measurement.benchmark_requests import build_requests, load_plan, normalize, write_json
from simai_measure.collective_measurement.latency_table import build_latency_table
from simai_measure.collective_measurement.native_results import validate_native


MIB = 1048576


def event(op='ALLREDUCE', size=MIB, placement='in_place'):
    return {'op': op, 'group': 'TP', 'ranks': '[0,1,2,3]', 'dtype': 'bf16',
            'dtype_bytes': 2, 'reduction': 'SUM' if op == 'ALLREDUCE' else 'NONE',
            'input_numel': size // (2 if op == 'ALLREDUCE' else 8),
            'output_numel': size // 2, 'logical_bytes': size, 'effective_bytes': size,
            'placement': placement}


def events_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def native(req, values, k=50):
    return {'args': ['all_reduce_perf', '-a', '3', '-C', '0', '-m', '1', '-z', '0'],
            'nccl_version': 23004, 'out_of_bounds': {'okay': True},
            'config': {'nthreads': 1, 'ngpus': 1, 'iterations': k, 'aggregated_iterations': 1,
                       'graph': 0, 'validation': 1, 'blocking_collectives': 'false',
                       'devices': [{'rank': i, 'pid': i + 100, 'group': 0} for i in range(4)]},
            'results': [{'size': req['bytes'], 'count': req['input_numel'], 'type': 'bfloat16',
                         'redop': req['reduction'].lower(), 'actual_iterations': k,
                         'in_place': {'time': value, 'nwrong': 0},
                         'out_of_place': {'time': value + 1, 'nwrong': 0}} for value in values]}


class RequestsTest(unittest.TestCase):
    def test_dedup_preserves_every_event_and_native_control(self):
        with tempfile.TemporaryDirectory() as temp:
            path = events_csv(Path(temp) / 'events.csv', [event()] * 8 + [event(size=4)])
            plan = build_requests([path])
            self.assertEqual(len(plan['requests']), 1)
            self.assertEqual(sum(e['status'] == 'pending' for e in plan['events']), 8)
            self.assertEqual(plan['events'][-1]['status'], 'native-small')
            single = build_requests([events_csv(path, [event()])])
            self.assertEqual(single['requests'], plan['requests'])

    def test_missing_placement_blocks_unless_explicitly_evidenced(self):
        with tempfile.TemporaryDirectory() as temp:
            path = events_csv(Path(temp) / 'events.csv', [event(placement='')])
            self.assertFalse(build_requests([path])['ready'])
            with self.assertRaises(ValueError):
                build_requests([path], placements={'ALLREDUCE': 'in_place'})
            result = build_requests([path], placements={'ALLREDUCE': 'in_place'}, placement_evidence='declared benchmark in-place target')
            self.assertTrue(result['ready'])
            self.assertEqual(result['events'][0]['placement_source'], 'declared benchmark in-place target')

    def test_allgather_full_output_and_exact_alignment(self):
        row = event('ALLGATHER', 32 * MIB, 'out_of_place')
        req = normalize(row)
        self.assertEqual(req['bytes'], 32 * MIB)
        self.assertEqual(req['input_numel'] * req['dtype_bytes'], 8 * MIB)
        row['logical_bytes'] = 8 * MIB
        with self.assertRaises(ValueError):
            normalize(row)
        with self.assertRaises(ValueError):
            normalize(event('ALLGATHER', MIB + 8, 'out_of_place'))

    def test_colliding_placement_and_invalid_byte_mapping_block(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'events.csv'
            plan = build_requests([events_csv(path, [event(), event(placement='out_of_place')])])
            self.assertFalse(plan['ready'])
            row = event()
            row['effective_bytes'] *= 2
            self.assertFalse(build_requests([events_csv(path, [row])])['ready'])

    def test_grouping_never_measures_unrequested_sizes(self):
        reqs = [normalize(event(size=s)) for s in [MIB, 2*MIB, 3*MIB, 8*MIB]]
        groups = request_groups(reqs)
        self.assertEqual([[r['bytes'] for r in group] for group in groups], [[MIB, 2*MIB], [3*MIB], [8*MIB]])
        args = command(Path('/bin/all_reduce_perf'), groups[0], 50, 10, 10, Path('/tmp/results.json'))
        self.assertEqual(args[args.index('-b') + 1], str(MIB))
        self.assertEqual(args[args.index('-e') + 1], str(2*MIB))

    def test_native_rejects_wrong_count_errors_and_timing(self):
        req = normalize(event('ALLGATHER', MIB, 'out_of_place'))
        data = native(req, [100., 102., 101.])
        self.assertEqual(validate_native(data, req, 50, 3)['out_of_place']['p50_us'], 102.)
        for mutate in [lambda d: d['results'][0].update(count=req['output_numel']),
                       lambda d: d['results'][0]['in_place'].update(nwrong=1),
                       lambda d: d['results'][0]['in_place'].update(time=float('nan')),
                       lambda d: d['config'].update(graph=1),
                       lambda d: d['args'].__setitem__(2, '0')]:
            bad = copy.deepcopy(data)
            mutate(bad)
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                validate_native(bad, req, 50, 3)


class TableTest(unittest.TestCase):
    def fixture(self, root, medians=(100., 101., 99., 100., 100.)):
        rows = events_csv(root / 'events.csv', [event()])
        plan = build_requests([rows])
        write_json(root / 'requests.json', plan)
        req = plan['requests'][0]
        measurement = root / 'measurement'
        measurement.mkdir()
        write_json(measurement / 'success.json', {'all_correct': True, 'independent_restarts_per_key_per_k': 5})
        write_json(measurement / 'runtime.json', {'nccl_version': 23004})
        summaries = []
        for rep, middle in enumerate(medians, 1):
            dest = measurement / 'per-run' / f'r{rep}'
            dest.mkdir(parents=True)
            write_json(dest / 'cycles.json', native(req, [middle - 1, middle, middle + 1]))
            write_json(dest / 'exit.json', {'returncode': 0})
            write_json(dest / 'validation.json', {'passed': True})
            for placement, value in [('in_place', middle), ('out_of_place', middle + 1)]:
                summaries.append({'request_id': req['request_id'], 'op': req['op'], 'bytes': req['bytes'],
                                  'rep': rep, 'k': 50, 'cycles': 3, 'placement': placement,
                                  'p50_us': value, 'run': f'r{rep}'})
        events_csv(measurement / 'per-run.csv', summaries)
        return root / 'requests.json', measurement

    def test_exact_median_table_and_raw_source_hashes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            plan, measurement = self.fixture(root)
            output = build_latency_table(plan, measurement, root / 'out')
            with (output / 'latency.csv').open() as stream:
                self.assertEqual(list(csv.DictReader(stream)), [{'group': 'TP', 'nranks': '4', 'op': 'ALLREDUCE', 'bytes': str(MIB), 'latency_ns': '100000'}])
            manifest = json.loads((output / 'manifest.json').read_text())
            self.assertIn(str(measurement / 'per-run/r1/cycles.json'), manifest['source_files_sha256'])

    def test_unstable_never_publishes_table(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            plan, measurement = self.fixture(root, (90., 100., 100., 100., 110.))
            with self.assertRaisesRegex(ValueError, 'unstable'):
                build_latency_table(plan, measurement, root / 'out')
            self.assertFalse((root / 'out/latency.csv').exists())
            self.assertTrue((root / 'out/rejected.json').is_file())

    def test_tampered_median_and_missing_launch_rejected(self):
        for damage in ('median', 'missing'):
            with self.subTest(damage=damage), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                plan, measurement = self.fixture(root)
                path = measurement / 'per-run.csv'
                with path.open() as stream:
                    rows = list(csv.DictReader(stream))
                if damage == 'median':
                    rows[0]['p50_us'] = '999'
                else:
                    rows = rows[:-2]
                events_csv(path, rows)
                with self.assertRaises(ValueError):
                    build_latency_table(plan, measurement, root / 'out')
                self.assertFalse((root / 'out/latency.csv').exists())

    def test_plan_identity_cannot_be_forged(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path, _ = self.fixture(root)
            plan = json.loads(path.read_text())
            plan['requests'][0]['bytes'] *= 2
            path.write_text(json.dumps(plan))
            with self.assertRaises(ValueError):
                load_plan(path)


if __name__ == '__main__':
    unittest.main()
