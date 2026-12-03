"""Persist Bridge THD batches as weights-only CPU data, never as pickled classes."""
import hashlib
import json
import math
import tempfile
from itertools import accumulate
from pathlib import Path

import torch
from megatron.bridge.training.utils.visual_inputs import GenericVisualInputs


def file_sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def tensor_sha256(tensor):
    data = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(data)).hexdigest()


def _tensor_specs(mapping, prefix=''):
    specs = {}
    for key, value in mapping.items():
        name = prefix + key
        if isinstance(value, torch.Tensor):
            if value.device.type != 'cpu':
                raise ValueError(f'{name}: frozen tensors must live on CPU')
            specs[name] = dict(shape=list(value.shape), dtype=str(value.dtype), sha256=tensor_sha256(value))
        elif isinstance(value, dict):
            specs.update(_tensor_specs(value, name + '.'))
        elif value is not None and type(value) not in (int, bool, str, float):
            raise TypeError(f'{name}: unsupported payload {type(value)}')
    return specs


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _batch_facts(raw, meta):
    S = meta['sequence_length']
    rows = meta['rows']
    lengths = [row['length'] for row in rows]
    _check(lengths and min(lengths) > 0 and sum(lengths) <= S, 'Invalid segment lengths')
    ends = list(accumulate(lengths, initial=0))
    real = ends[-1]
    padded = ends[:-1] + [S]
    mask, labels, ids = raw['loss_mask'][0], raw['labels'][0], raw['input_ids'][0]
    for key in ('input_ids', 'position_ids', 'labels', 'loss_mask'):
        _check(raw[key].shape == (1, S), f'{key}: expected [1,{S}]')
    _check(raw['total_tokens'] == S and raw['pad_between_seqs'] == (real != S), 'Invalid physical layout')
    _check(bool(((mask == 0) | (mask == 1)).all()), 'Loss mask must be binary')
    _check(not mask[real:].any() and (labels[real:] == -100).all(), 'Tail padding carries targets')
    _check(bool((mask.bool() == (labels != -100)).all()), 'Loss mask disagrees with nonignored labels')

    facts = {}
    for axis in ('q', 'kv'):
        key = f'cu_seqlens_{axis}'
        for suffix, expected in (('', ends), ('_padded', padded)):
            value = raw.get(key + suffix, raw[key])
            _check(value.dtype == torch.int32 and value.tolist() == expected, f'{key}{suffix}: bad THD boundaries')
            facts[key + suffix] = expected
        longest = max(b - a for a, b in zip(padded, padded[1:]))
        _check(int(raw[f'max_seqlen_{axis}']) == longest, f'Wrong physical maximum length for {axis}')

    grids = [row['image_grid_thw'] for row in rows if row['image_grid_thw'] is not None]
    visual = raw['visual_inputs']
    _check(set(visual) == ({'pixel_values', 'image_grid_thw'} if grids else set()), 'Unexpected image fields')
    patches = sum(map(math.prod, grids))
    if grids:
        _check(len(grids) == len(rows) and visual['image_grid_thw'].tolist() == grids, 'Image order or count mismatch')
        _check(visual['pixel_values'].shape[0] == patches, 'Patch count differs from actual pixels')
    else:
        _check(meta['dataset'] == 'gsm8k', 'Geometry3K must have images')
    _check((meta['dataset'] == 'geometry3k') == bool(grids), 'Dataset has wrong image modality')

    merge_sq = meta['processor']['spatial_merge_size'] ** 2
    for row, a, b in zip(rows, ends, ends[1:]):
        _check(not mask[b-1] and labels[b-1] == -100, 'Next-token target at a segment end')
        _check(int(mask[a:b].sum()) == row['supervised_tokens'] > 0, 'Unexpected within-segment supervision')
        grid = row['image_grid_thw']
        image_tokens = int((ids[a:b] == meta['processor']['image_token_id']).sum())
        _check(image_tokens * merge_sq == (math.prod(grid) if grid else 0), 'Incorrect number of image placeholders')

    return dict(**facts, row_ids=[row['row_id'] for row in rows], segment_lengths=lengths,
                sum_squared_lengths=sum(n*n for n in lengths), real_tokens=real, padding_tokens=S-real,
                supervised_tokens=int(mask.sum()), image_count=len(grids), image_grid_thw=grids,
                visual_patches=patches, visual_tokens=patches // merge_sq, tensors=_tensor_specs(raw))


def fresh_batch(raw_batch):
    """A new container is needed because vlm_step moves its attributes to CUDA in place."""
    return {**raw_batch, 'visual_inputs': GenericVisualInputs(**raw_batch['visual_inputs'])}


def load_pack(pack_path):
    """Return the manifest and plain CPU batch after all identity/layout checks."""
    path = Path(pack_path)
    meta = json.loads(path.with_name('manifest.json').read_text())
    _check(meta['schema_version'] == 1, 'Unsupported frozen pack schema')
    with path.open('rb') as stream:
        _check(hashlib.file_digest(stream, 'sha256').hexdigest() == meta['pack_sha256'], f'Pack checksum mismatch: {path}')
        stream.seek(0)
        raw = torch.load(stream, map_location='cpu', weights_only=True)
    for key, actual in _batch_facts(raw, meta).items():
        _check(actual == meta[key], f'{path}: manifest mismatch at {key}')
    return meta, raw


def save_pack(directory, batch, metadata):
    """Verify a staged weights-only round trip, then publish the pack and manifest together."""
    directory = Path(directory)
    raw = {**batch, 'visual_inputs': batch['visual_inputs'].as_model_kwargs()}
    meta = dict(schema_version=1, **metadata, **_batch_facts(raw, metadata))
    if directory.exists():
        existing, _ = load_pack(directory / 'pack.pt')
        _check(meta == {k: v for k, v in existing.items() if k != 'pack_sha256'},
               f'Refusing to replace a different frozen input: {directory}')
        return existing
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent, prefix='.freeze-') as temp:
        stage = Path(temp) / 'case'
        stage.mkdir()
        path = stage / 'pack.pt'
        torch.save(raw, path)
        meta['pack_sha256'] = file_sha256(path)
        (stage / 'manifest.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2) + '\n')
        _, loaded = load_pack(path)
        restored = fresh_batch(loaded)
        _check(set(restored['visual_inputs'].as_model_kwargs()) == set(raw['visual_inputs']), 'Cannot reconstruct visual inputs')
        stage.rename(directory)
    return meta
