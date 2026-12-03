"""One-shot assertions at the real Qwen/TE/MTP call boundaries."""
from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import wraps
from hashlib import sha256
import inspect
import json
from pathlib import Path
from unittest.mock import patch

import torch
from transformer_engine.pytorch.attention import DotProductAttention

from .packs import fresh_batch, tensor_sha256


def check(ok, message):
    if not ok:
        raise ValueError(message)


def save(path, obj):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def tensor_info(t):
    return dict(dtype=str(t.dtype), shape=list(t.shape), sha256=tensor_sha256(t.detach().cpu()))


def boundaries(fields, manifest):
    out = {'qkv_format': fields.get('qkv_format')}
    check(out['qkv_format'] == 'thd', 'model received non-THD input')
    for side in ('q', 'kv'):
        k = 'cu_seqlens_' + side
        for name in (k, k + '_padded'):
            t = fields.get(name)
            out[name + '_supplied'] = t is not None
            out[name] = (t if t is not None else fields[k]).flatten().tolist()
            check(out[name] == manifest[name], f'{name} got {out[name]}, expected {manifest[name]}')
    return out


def require_rank_agreement(identity):
    dist = torch.distributed
    copies = [None] * dist.get_world_size()
    dist.all_gather_object(copies, identity)
    check(len(copies) == 4 and all(c == copies[0] for c in copies), 'rank input receipts disagree')


def layer_roles(model):
    """Check the configured symbols against the projections on each real layer."""
    stack = model.language_model.decoder
    roles = {}
    for i, (symbol, layer) in enumerate(zip(stack.layer_type_list, stack.layers, strict=True)):
        attn, mlp = getattr(layer, 'self_attention', None), getattr(layer, 'mlp', None)
        if symbol == 'G' and type(attn).__name__ == 'GatedDeltaNet' and hasattr(attn, 'in_proj') and hasattr(attn, 'out_proj'):
            role = 'gdn'
        elif symbol == '*' and hasattr(attn, 'linear_qkv') and hasattr(attn, 'core_attention') and hasattr(attn, 'linear_proj'):
            role = 'attention'
        elif symbol == '-' and hasattr(mlp, 'linear_fc1') and hasattr(mlp, 'linear_fc2'):
            role = 'ffn'
        else:
            raise ValueError(f'position {i} has unexpected hybrid symbol/projections: {symbol} / {layer}')
        roles[f'language_model.decoder.layers.{i}'] = role
    check(Counter(roles.values()) == {'gdn': 24, 'attention': 8, 'ffn': 32}, 'wrong hybrid model')
    return roles


@contextmanager
def observe_input(model, path, manifest, raw):
    """Run only for receipts and isolation, never inside a measured update."""
    probes = {}
    rec = dict(registered='simai_measure.frozen_step.forward_step', pack_sha256=manifest['pack_sha256'],
               manifest_sha256=sha256(Path(path).with_name('manifest.json').read_bytes()).hexdigest(),
               rank=torch.distributed.get_rank(), row_ids=manifest['row_ids'], probes=probes)
    expected = fresh_batch(raw)
    vi = expected.get('visual_inputs')
    visual = vi.normalized_for_model() if vi is not None else {}
    detection = layer_roles(model)
    mods = dict(model.named_modules())
    sites = {role: mods[next(k for k, v in detection.items() if v == role)].self_attention for role in ('gdn', 'attention')}
    core = sites['attention'].core_attention
    with ExitStack() as s:
        def watch(mod, fn):
            sig = inspect.signature(mod.forward)
            def pre(_, args, kwargs):
                args = sig.bind_partial(*args, **kwargs).arguments
                fn({**args, **args.get('kwargs', {})})
            s.callback(mod.register_forward_pre_hook(pre, with_kwargs=True).remove)

        def main(args):
            rec['tensors'] = {}
            for k in ('input_ids', 'labels', 'loss_mask', 'position_ids'):
                observed = tensor_info(args[k]); rec['tensors'][k] = observed
                check(observed == tensor_info(raw[k]), f'{k} changed at actual model entry')
            for k in ('pixel_values', 'image_grid_thw'):
                check((args.get(k) is None) == (visual.get(k) is None), f'wrong {k} presence')
                if k in visual:
                    info = tensor_info(args[k]); rec['tensors'][k] = info
                    check(info == tensor_info(visual[k]), f'{k} reordered/changed')
            grid = args.get('image_grid_thw')
            rec['image_grid_thw'] = [] if grid is None else grid.tolist()
            check(rec['image_grid_thw'] == manifest['image_grid_thw'], 'image grid order mismatch')
            rec['boundaries'] = boundaries(vars(args['packed_seq_params']), manifest)
            mask = args['loss_mask']; rec['supervised_tokens'] = int(mask.count_nonzero())
            check(rec['supervised_tokens'] == manifest['supervised_tokens'], 'model supervision count mismatch')
            for i, n in enumerate(manifest['segment_lengths']):
                start, end = manifest['cu_seqlens_q_padded'][i:i+2]
                check(not mask[:, start+n-1:end].any().item(), 'next-token supervision crosses end/pad')

        watch(model, main)
        for role, mod in {**sites, 'mtp': model.language_model.mtp}.items():
            def probe(args, role=role):
                probes[role] = boundaries(vars(args['packed_seq_params']), manifest)
            watch(mod, probe)
        original = DotProductAttention.forward
        @wraps(original)
        def at_te(self, *args, **kwargs):
            if self is core:
                fields = inspect.signature(original).bind_partial(self, *args, **kwargs).arguments
                probes['te'] = {**boundaries(fields, manifest), 'mask_type': fields.get('attn_mask_type'),
                                'attention_mask': None if fields.get('attention_mask') is None else tensor_info(fields['attention_mask']),
                                'pad_between_seqs': fields.get('pad_between_seqs')}
            return original(self, *args, **kwargs)
        s.enter_context(patch.object(DotProductAttention, 'forward', at_te))
        for name in ('flash_attention', 'fused_attention', 'unfused_attention'):
            backend = getattr(core, name, None)
            if backend is not None:
                def observed(_, args, kwargs, name=name):
                    probes['te_backend'] = name
                s.callback(backend.register_forward_pre_hook(observed, with_kwargs=True).remove)
        yield rec
        check(set(probes) == {'gdn', 'attention', 'mtp', 'te', 'te_backend'}, f'incomplete model probes: {probes.keys()}')
        check(probes['te']['mask_type'] in ('padding_causal', 'causal'), 'wrong text attention mask')
        require_rank_agreement({k: v for k, v in rec.items() if k != 'rank'})
        rec['passed'] = True
