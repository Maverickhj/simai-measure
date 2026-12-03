"""Freeze the real train inputs on CPU: python -m simai_measure.build_cases [--dataset DATASET]."""
import argparse
import csv
import hashlib
import io
import json
import math
import subprocess
from collections import defaultdict
from importlib import metadata
from pathlib import Path

import pyarrow.parquet as pq
import torch
from megatron.bridge.models.qwen_vl.data import collate_fn as bridge
from transformers import AutoProcessor

from .packs import file_sha256, fresh_batch, load_pack, save_pack, tensor_sha256


INPUTS = Path(__file__).resolve().parents[1] / 'inputs'
MODEL = Path('/data/hf/Qwen3.5-9B')
DATASETS = ('gsm8k', 'geometry3k')
CAPACITIES = (1024, 4096, 8192)
MIN_PIXELS, MAX_PIXELS = 200704, 1003520


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _verify(path, expected):
    actual = file_sha256(path)
    if actual != expected:
        raise ValueError(f'{path}: expected {expected}, got {actual}')
    return actual


def _gsm_record(source):
    return {'conversation': [
        {'role': 'user', 'content': [{'type': 'text', 'text': source['question']}]},
        {'role': 'assistant', 'content': [{'type': 'text', 'text': source['answer']}]},
    ], 'chat_template_kwargs': {'enable_thinking': False}}


def _sources(inputs, dataset):
    directory = inputs / dataset
    meta = json.loads((directory / 'metadata.json').read_text())
    train = meta['splits']['train']
    parquet = directory / train['file']
    source = dict(dataset_hf=meta['dataset'], revision=meta['revision'], split='train', parquet=train['file'],
                  parquet_sha256=_verify(parquet, train['sha256']), metadata_sha256=file_sha256(directory / 'metadata.json'))
    is_gsm = dataset == 'gsm8k'
    table = meta['row_lengths' if is_gsm else 'measurement_file']
    table_path = directory / table['path']
    source.update(length_table=table['path'], length_table_sha256=_verify(table_path, table['sha256']))
    with table_path.open(newline='') as stream:
        rows = sorted(csv.DictReader(stream), key=lambda r: int(r['row_index' if is_gsm else 'row_id']))
    if [int(r['row_index' if is_gsm else 'row_id']) for r in rows] != list(range(train['rows'])):
        raise ValueError(f'{dataset}: source/length-table row IDs do not match')
    if pq.ParquetFile(parquet).metadata.num_rows != len(rows):
        raise ValueError(f'{dataset}: parquet row count differs from pinned metadata')
    if is_gsm:
        records = [json.dumps(_gsm_record(r), ensure_ascii=False, separators=(',', ':')).encode('utf-8')
                   for batch in pq.ParquetFile(parquet).iter_batches(batch_size=256, columns=['question', 'answer'])
                   for r in batch.to_pylist()]
    else:
        sft = directory / train['sft_file']
        source.update(sft=train['sft_file'], sft_sha256=_verify(sft, train['sft_sha256']))
        with sft.open('rb') as stream:
            records = [line.removesuffix(b'\n') for line in stream]
        for record, row in zip(records, rows, strict=True):
            if _sha(record) != row['record_sha256']:
                raise ValueError(f"Normalized record hash differs for Geometry3K row {row['row_id']}")
    prior = [int(r['input_total_tokens' if is_gsm else 'input_tokens']) for r in rows]
    return source, meta['model_file_sha256'], records, prior


def _prepare(record, proc):
    return bridge.prepare_qwen_vl_sequence(json.loads(record), proc, require_assistant_matches=True,
                                           min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)


def _length_audit(dataset, output, records, prior, proc):
    # Keep only lengths in memory. Materializing all Geometry3K pixel tensors would cost many GiB.
    actual = [_prepare(record, proc).sequence_length for record in records]
    stream = io.StringIO(newline='')
    writer = csv.writer(stream, lineterminator='\n')
    writer.writerow(('row_id', 'table_length', 'actual_length'))
    writer.writerows((i, ref, length) for i, (ref, length) in enumerate(zip(prior, actual, strict=True)))
    data = stream.getvalue().encode('ascii')
    path = output / 'lengths' / f'{dataset}.csv'
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if file_sha256(path) != _sha(data):
            raise ValueError(f'{path}: measured lengths changed. Use a new --output for new frozen inputs.')
    else:
        path.write_bytes(data)
    return actual, dict(rows=len(actual), mismatched_rows=sum(x != y for x, y in zip(prior, actual)),
                        file=str(path.relative_to(output)), sha256=_sha(data))


def _first_fit(lengths, capacity):
    bins, used = [], []
    over = []
    for index in sorted(range(len(lengths)), key=lambda index: (-lengths[index], index)):
        length = lengths[index]
        if length > capacity:
            over.append(index)
            continue
        for slot, filled in enumerate(used):
            if filled + length <= capacity:
                break
        else:
            slot = len(used)
            bins.append([])
            used.append(0)
        bins[slot].append(index)
        used[slot] += length
    if not bins:
        raise ValueError(f'No row fits in {capacity}')
    slot = max(range(len(bins)), key=used.__getitem__)
    return bins[slot], dict(method='first-fit-decreasing', tie_break='ascending source row id, then earliest bin',
                            bin_index=slot, bins=len(bins), over_capacity_row_ids=over)


def _row_metadata(index, record, prepared):
    visual = prepared.visual_values
    grid = visual['image_grid_thw'].tolist() if visual else []
    if len(grid) > 1:
        raise ValueError('Expected at most one image per question')
    meta = dict(row_id=index, record_sha256=_sha(record), length=prepared.sequence_length,
                supervised_tokens=int(prepared.row['loss_mask'].sum()), image_grid_thw=grid[0] if grid else None)
    if grid:
        meta['pixel_values_sha256'] = tensor_sha256(visual['pixel_values'])
    return meta


def _emit(path, case, S, indices, selection, common, records, lengths, proc):
    items = [_prepare(records[i], proc) for i in indices]
    if [item.sequence_length for item in items] != [lengths[i] for i in indices]:
        raise ValueError(f'{case}: processor produced inconsistent results on repeated processing')
    batch = bridge.build_qwen_vl_packed_batch(items, sequence_length=S, pad_to_multiple_of=1, pad_to_max_length=True)
    # Compare to the independently processed statements, not just a total or a multiset of grids.
    token_start = patch_start = 0
    rows = []
    for i, item in zip(indices, items, strict=True):
        end = token_start + item.sequence_length
        for key in ('input_ids', 'position_ids', 'labels', 'loss_mask'):
            if not torch.equal(batch[key][0, token_start:end], item.row[key]):
                raise ValueError(f'{case}: {key} differs from source row {i}')
        if item.visual_values:
            pixels = item.visual_values['pixel_values']
            patch_end = patch_start + pixels.shape[0]
            if not torch.equal(batch['visual_inputs'].pixel_values[patch_start:patch_end], pixels):
                raise ValueError(f'{case}: pixels out of order at row {i}')
            patch_start = patch_end
        token_start = end
        rows.append(_row_metadata(i, records[i], item))
    meta = save_pack(path, batch, dict(case=case, sequence_length=S, rows=rows, selection=selection, **common))
    print(f"{case}: rows={indices} real={meta['real_tokens']}/{S} visual={meta['visual_tokens']} {meta['pack_sha256']}", flush=True)


def _fixture_layout(lengths):
    # Prefer a different length for B and a multiple of 128 for efficient standalone kernels.
    # A' is a different real problem of the same processed length as A, not a token edit.
    groups = defaultdict(list)
    for index, length in enumerate(lengths):
        if length % 128 == 0:
            groups[length].append(index)
    for length in sorted(groups):
        if len(groups[length]) >= 2:
            for other in sorted(groups):
                if other != length and length + other + 128 <= 1024:
                    first, replacement = groups[length][:2]
                    return first, groups[other][0], replacement
    raise ValueError('No pair of distinct 128-aligned real lengths with a first-row perturbation fits 1K')


def build(inputs, output, model, dataset, proc, processor_meta):
    source, model_hashes, records, prior = _sources(inputs, dataset)
    for name, expected in model_hashes.items():
        if processor_meta['files_sha256'][name] != expected:
            raise ValueError(f'{name}: processor asset differs from pinned {dataset} metadata')
    actual, audit = _length_audit(dataset, output, records, prior, proc)
    common = dict(dataset=dataset, source=source, processor=processor_meta, length_audit=audit)
    for S in CAPACITIES:
        ids, selection = _first_fit(actual, S)
        case = f'{dataset}-{S}'
        _emit(output / case, case, S, ids, selection, common, records, actual, proc)
    first, second, replacement = _fixture_layout(actual)
    total = actual[first] + actual[second]
    for name, ids, size in [('first', [first], actual[first]), ('second', [second], actual[second]),
                            ('full', [first, second], total), ('tail', [first, second], total+128),
                            ('perturbed-full', [replacement, second], total),
                            ('perturbed-tail', [replacement, second], total+128)]:
        case = f'isolation/{dataset}/{name}'
        _emit(output / case, case, size, ids, dict(method='isolation-control', variant=name, first_row=first,
              second_row=second, replacement_row=replacement), common, records, actual, proc)


def _same_shape_controls(output, dataset):
    """Pad the original immutable single-question tensors to each pair's exact physical S."""
    root = output / 'isolation' / dataset
    pairs = {kind: load_pack(root / kind / 'pack.pt')[0] for kind in ('full', 'tail')}
    for n, role in enumerate(('first', 'second')):
        single, raw = load_pack(root / role / 'pack.pt')
        if len(single['rows']) != 1 or single['padding_tokens'] != 0:
            raise ValueError(f'{root}/{role}: expected the original, unpadded single-question control')
        row = {key: raw[key][0] for key in ('input_ids', 'position_ids', 'labels', 'loss_mask')}
        prepared = bridge.QwenVLPreparedSequence(row=row, visual_values=raw['visual_inputs'])
        for kind, pair in pairs.items():
            if pair['rows'][n] != single['rows'][0]:
                raise ValueError(f'{root}/{kind}: content differs from independent {role} control')
            S = pair['sequence_length']
            name = f'{role}-{kind}-S'
            case = f'isolation/{dataset}/{name}'
            batch = bridge.build_qwen_vl_packed_batch([prepared], sequence_length=S,
                                                      pad_to_multiple_of=1, pad_to_max_length=True)
            for key, original in row.items():
                if not torch.equal(batch[key][0, :prepared.sequence_length], original):
                    raise ValueError(f'{case}: padding changed {key} on valid tokens')
            for key, original in prepared.visual_values.items():
                if not torch.equal(getattr(batch['visual_inputs'], key), original):
                    raise ValueError(f'{case}: padding changed {key}')
            base = {k: single[k] for k in ('dataset', 'source', 'processor', 'length_audit', 'rows')}
            selection = dict(single['selection'], variant=name, pair_pack_sha256=pair['pack_sha256'],
                             single_pack_sha256=single['pack_sha256'])
            meta = save_pack(root / name, batch, dict(case=case, sequence_length=S, selection=selection, **base))
            print(f"{case}: real={meta['real_tokens']}/{S} sha256={meta['pack_sha256']}", flush=True)


def _fixed_grid_control(output):
    """Isolate the effect of changing only the first image's post-processor pixel values."""
    root = output / 'isolation' / 'geometry3k'
    pair, raw = load_pack(root / 'full' / 'pack.pt')
    if pair['image_count'] != 2 or pair['padding_tokens'] != 0:
        raise ValueError('Expected a full two-image control')
    a, b = pair['rows']
    stop = math.prod(a['image_grid_thw'])
    batch = fresh_batch(raw)
    visual = batch['visual_inputs']
    pixels = visual.pixel_values.clone()
    if tensor_sha256(pixels[:stop]) != a['pixel_values_sha256']:
        raise ValueError('Source first image checksum mismatch')
    pixels[:stop].neg_()
    changed = tensor_sha256(pixels[:stop])
    if changed == a['pixel_values_sha256'] or tensor_sha256(pixels[stop:]) != b['pixel_values_sha256']:
        raise ValueError('Expected exactly one changed image')
    visual.pixel_values = pixels
    name = 'fixed-grid-full'
    case = f'isolation/geometry3k/{name}'
    selection = dict(pair['selection'], variant=name, pair_pack_sha256=pair['pack_sha256'],
                     transform='negate normalized pixel_values on image 0 only', patch_slice=[0, stop])
    rows = [dict(a, source_pixel_values_sha256=a['pixel_values_sha256'], pixel_values_sha256=changed), b]
    base = {k: pair[k] for k in ('dataset', 'source', 'processor', 'length_audit', 'sequence_length')}
    meta = save_pack(root / name, batch, dict(case=case, selection=selection, rows=rows, **base))
    print(f"{case}: source={pair['pack_sha256']} sha256={meta['pack_sha256']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, default=INPUTS)
    parser.add_argument('--output', type=Path, help='defaults to <inputs>/simai-qwen35; never overwrite another pack')
    parser.add_argument('--model', type=Path, default=MODEL)
    parser.add_argument('--dataset', choices=DATASETS, action='append', help='default: build both')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--same-shape-only', action='store_true',
                      help='build only matched-S independent controls from previously verified isolation packs')
    mode.add_argument('--fixed-grid-only', action='store_true',
                      help='build only the fixed-grid Geometry3K pixel perturbation from the frozen full control')
    args = parser.parse_args()
    model = args.model
    torch.set_num_threads(1)
    output = args.output or args.inputs / 'simai-qwen35'
    if args.fixed_grid_only:
        if args.dataset and set(args.dataset) != {'geometry3k'}:
            parser.error('--fixed-grid-only requires geometry3k')
        _fixed_grid_control(output)
        return
    if args.same_shape_only:
        for dataset in args.dataset or DATASETS:
            _same_shape_controls(output, dataset)
        return
    proc = AutoProcessor.from_pretrained(model, local_files_only=True)
    assets = ('tokenizer.json', 'vocab.json', 'merges.txt', 'tokenizer_config.json', 'chat_template.jinja',
              'preprocessor_config.json', 'video_preprocessor_config.json', 'config.json')
    processor_meta = dict(path=str(model), processor=type(proc).__name__, tokenizer=type(proc.tokenizer).__name__,
                          image_processor=type(proc.image_processor).__name__, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS,
                          enable_thinking=False, spatial_merge_size=proc.image_processor.merge_size,
                          image_token_id=proc.image_token_id, files_sha256={name: file_sha256(model / name) for name in assets},
                          bridge_collator_sha256=file_sha256(bridge.__file__),
                          bridge_git_head=subprocess.check_output(['git', '-C', str(Path(bridge.__file__).parent),
                                                                   'rev-parse', 'HEAD'], text=True).strip(),
                          packages={k: metadata.version(k) for k in ('torch', 'transformers', 'pyarrow', 'Pillow', 'qwen-vl-utils')})
    for dataset in args.dataset or DATASETS:
        build(args.inputs, output, model, dataset, proc, processor_meta)
        _same_shape_controls(output, dataset)
        if dataset == 'geometry3k':
            _fixed_grid_control(output)


if __name__ == '__main__':
    main()
