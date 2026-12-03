"""Real-model two-document equivalence on each TP vocab shard, before updates."""
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from unittest.mock import patch

import torch
from megatron.bridge.training import vlm_step
from megatron.core.transformer import multi_token_prediction as mtp

from .model_checks import check, observe_input, save, tensor_info
from .packs import fresh_batch, load_pack

# Fixed before collecting data. Same-shape perturbations eliminate kernel/tiling
# variation; packed-vs-single changes GEMM shapes and BF16 reduction order.
ATOL, RTOL = 0.375, 0.025
PERTURB_ATOL, PERTURB_RTOL = 0.03125, 0.0


def take_sample(root, name, state, model):
    path = root / name / 'pack.pt'
    m, raw = load_pack(path)
    lm = model.language_model
    calls, ids = [], {}
    original_ce = lm.compute_language_model_loss
    @wraps(original_ce)
    def loss(labels, logits, *args, **kwargs):
        # Some CE backends overwrite logits in-place. Copy the unmodified local
        # shard before CE. Moving to CPU creates independent storage.
        shard = logits.detach().squeeze(1).cpu()
        result = original_ce(labels, logits, *args, **kwargs)
        ce = result[0] if isinstance(result, tuple) else result
        calls.append((shard, ce.detach().flatten().cpu(), labels.detach().flatten().cpu()))
        return result

    count = mtp._compute_mtp_acceptance_counts
    @wraps(count)
    def acceptance(logits, labels, loss_mask, *args, **kwargs):
        ids['mtp_mask'] = loss_mask.flatten().cpu()
        return count(logits, labels, loss_mask, *args, **kwargs)

    def positions(_, args, kwargs):
        ids['mrope'] = kwargs['position_ids'].detach().reshape(3, -1).T.contiguous().cpu()
    hidden = {}
    token_rows = [start + off for start, n in zip(m['cu_seqlens_q_padded'], m['segment_lengths'])
                  for off in (0, 1, n//2, n-2, n-1)]
    rows = torch.tensor(token_rows, device='cuda')
    with ExitStack() as s:
        s.enter_context(patch.object(lm, 'compute_language_model_loss', loss))
        s.enter_context(patch.object(mtp, '_compute_mtp_acceptance_counts', acceptance))
        # First projection, first GDN result and each layer's output locate
        # numerical divergence upstream of the logits. Only copy five token
        # rows per real document, never a full intermediate activation.
        modules = {'input_projection': lm.decoder.layers[0].self_attention.in_proj,
                   'first_gdn_output': lm.decoder.layers[0].self_attention.out_proj,
                   **{f'layer_{i}': layer for i, layer in enumerate(lm.decoder.layers)}}
        for site, module in modules.items():
            def watch(_, args, output, site=site):
                y = output[0] if isinstance(output, tuple) else output
                hidden[site] = y.index_select(0, rows).detach().cpu().reshape(-1, 5, y.shape[-1])
            s.callback(module.register_forward_hook(watch).remove)
        if m['image_grid_thw']:
            vision = model.vision_model
            def frame_rows(merge):
                indices, start = [], 0
                for t,h,w in m['image_grid_thw']:
                    n = t*h*w//merge
                    indices.extend(start+off for off in (0,1,n//2,n-2,n-1))
                    start += n
                return torch.tensor(indices, device='cuda')
            patch_rows, merged_rows = frame_rows(1), frame_rows(vision.spatial_merge_size**2)
            first_attn = vision.decoder.layers[0].self_attention
            vision_sites = {'vision_patch': vision.patch_embed, 'vision_layer0_qkv': first_attn.linear_qkv,
                            'vision_layer0_attention': first_attn.core_attention,
                            **{f'vision_layer_{i}': layer for i, layer in enumerate(vision.decoder.layers)},
                            'vision_merger': vision.merger}
            for site, mod in vision_sites.items():
                rows_for_site = merged_rows if site == 'vision_merger' else patch_rows
                def watch_vision(_, args, output, site=site, ix=rows_for_site):
                    y = output[0] if isinstance(output, tuple) else output
                    hidden[site] = y.index_select(0, ix).detach().reshape(-1, 5, y.shape[-1]).cpu()
                s.callback(mod.register_forward_hook(watch_vision).remove)
        s.callback(lm.register_forward_pre_hook(positions, with_kwargs=True).remove)
        with observe_input(model, path, m, raw) as receipt:
            vlm_step.forward_step(state, iter([fresh_batch(raw)]), model)
    check(len(calls) == 2 and 'mtp_mask' in ids, 'expected both CE calls and actual MTP loss mask')
    main_mask = raw['loss_mask'].flatten()
    main_labels = raw['labels'].flatten()
    check(torch.equal(calls[1][2], main_labels), 'main CE labels differ from frozen input')
    # HybridModel executes MTP head+CE then the main head+CE. Derive shifted
    # references per logical segment, without calling the Core roll helpers.
    expected_mtp = torch.zeros_like(main_mask)
    shifted_labels = torch.zeros_like(main_labels)
    for start, n in zip(m['cu_seqlens_q_padded'], m['segment_lengths']):
        expected_mtp[start:start+n-1] = main_mask[start+1:start+n]
        shifted_labels[start:start+n-1] = main_labels[start+1:start+n]
    check(torch.equal(expected_mtp, ids['mtp_mask']), 'MTP supervision crosses a question/pad')
    check(torch.equal(calls[0][2][expected_mtp.bool()], shifted_labels[expected_mtp.bool()]), 'MTP supervised labels cross a question')
    data = dict(input_ids=raw['input_ids'].flatten(), mrope=ids['mrope'], main_logits=calls[1][0], mtp_logits=calls[0][0],
                main_loss=calls[1][1], mtp_loss=calls[0][1], main_mask=main_mask, mtp_mask=ids['mtp_mask'])
    receipt.update(mtp_mask=tensor_info(ids['mtp_mask']), mrope=tensor_info(ids['mrope']), segment_lengths=m['segment_lengths'])
    if m['image_grid_thw']:
        visual = fresh_batch(raw)['visual_inputs'].normalized_for_model()
        chunks = visual['pixel_values'].split([t*h*w for t,h,w in m['image_grid_thw']])
        receipt['images'] = [tensor_info(x)['sha256'] for x in chunks]
    return receipt, data, hidden


def run_isolation(root, out, state, model):
    root = Path(root)
    result = dict(rank=torch.distributed.get_rank(), passed=False, atol=ATOL, rtol=RTOL,
                  perturb_atol=PERTURB_ATOL, perturb_rtol=PERTURB_RTOL, comparisons=[], samples={}, hidden_diagnostics=[])
    dest = Path(out) / f'isolation-rank-{result["rank"]}.json'
    intermediate = {}
    def sample(name):
        rec, data, intermediate[name] = take_sample(root, name, state, model)
        result['samples'][name] = rec
        return data

    def compare(name, segment, data, refname, ref, offset, ref_offset, n, same_shape=False):
        a, r = result['samples'][name], result['samples'][refname]
        at, rt = (PERTURB_ATOL, PERTURB_RTOL) if same_shape else (ATOL, RTOL)
        if 'images' in a:
            check(a['images'][segment] == r['images'][segment if same_shape else 0], 'image assignment mismatch')
        rs = segment if same_shape else 0
        diffs = {}
        for site, activations in intermediate[name].items():
            d = (activations[segment].float() - intermediate[refname][site][rs].float())
            diffs[site] = {'max_abs': d.abs().max().item(), 'rms': d.square().mean().sqrt().item()}
        result['hidden_diagnostics'].append(dict(pair=[name, refname], segment=segment, sampled_token_offsets=[0,1,n//2,n-2,n-1], sites=diffs))
        for field in data:
            val = data[field][offset:offset+n]
            want = ref[field][ref_offset:ref_offset+n]
            if field.endswith('_loss'):
                active = data[field.replace('_loss', '_mask')][offset:offset+n].bool()
                val, want = val[active], want[active]
            check(val.numel() > 0, f'no compared values in {field}')
            exact = field in ('input_ids', 'mrope', 'main_mask', 'mtp_mask')
            max_err, violations = 0.0, 0
            violating_positions = []
            # Compare every valid time position and every local vocab element,
            # bounding temporary FP32 comparison memory independently of S.
            for block, (x, y) in enumerate(zip(val.split(16), want.split(16), strict=True)):
                x, y = x.float(), y.float()
                delta = (x-y).abs()
                max_err = max(max_err, delta.nan_to_num(nan=float('inf')).max().item())
                tol = 0 if exact else at + rt*y.abs()
                bad = (~torch.isfinite(delta)) | (delta > tol)
                violations += int(bad.sum())
                if field.endswith('_logits'):
                    violating_positions.extend(i + 16*block for i in bad.any(-1).nonzero().flatten().tolist())
            result['comparisons'].append(dict(pair=[name, refname], segment=segment, metric=field,
                                              elements=val.numel(), max_abs_error=max_err if max_err != float('inf') else None,
                                              violating_token_positions=violating_positions,
                                              violations=violations, passed=violations == 0))

    try:
        with torch.no_grad(), torch.random.fork_rng(devices=[torch.cuda.current_device()]), patch.object(mtp.MTPLossLoggingHelper, 'tracker', {}):
            first, second = sample('first'), sample('second')
            for name in ('full', 'tail'):
                pair = sample(name)
                a, b = result['samples'][name]['segment_lengths']
                starts = result['samples'][name]['boundaries']['cu_seqlens_q_padded']
                check(a == len(first['input_ids']) and b == len(second['input_ids']), 'singleton lengths mismatch')
                compare(name, 0, pair, 'first', first, starts[0], 0, a)
                compare(name, 1, pair, 'second', second, starts[1], 0, b)
                for i, side, n in ((0, 'first', a), (1, 'second', b)):
                    control = f'{side}-{name}-S'
                    same_s = sample(control)
                    check(len(same_s['input_ids']) == len(pair['input_ids']), 'wrong diagnostic physical length')
                    compare(name, i, pair, control, same_s, starts[i], 0, n)
                    del same_s
                other = 'perturbed-' + name
                if name == 'full' and result['samples'][name].get('images'):
                    fixed = 'fixed-grid-full'
                    pixels_changed = sample(fixed)
                    f, base = result['samples'][fixed], result['samples'][name]
                    check(f['image_grid_thw'] == base['image_grid_thw'] and f['images'][0] != base['images'][0] and
                          f['images'][1] == base['images'][1] and torch.equal(pixels_changed['input_ids'], pair['input_ids']),
                          'invalid pixel-only perturbation')
                    compare(fixed, 1, pixels_changed, name, pair, starts[1], starts[1], b, same_shape=True)
                    del pixels_changed
                changed = sample(other)
                check(not torch.equal(changed['input_ids'][:a], pair['input_ids'][:a]), 'first question not perturbed')
                check(result['samples'][other]['boundaries'] == result['samples'][name]['boundaries'], 'perturbation changed shape')
                compare(other, 1, changed, name, pair, starts[1], starts[1], b, same_shape=True)
                del pair, changed
        check(all(x['passed'] for x in result['comparisons']), 'BF16 isolation mismatch: see per-field violations')
        result['passed'] = True
    except Exception as e:
        result['error'] = repr(e)
        raise
    finally:
        save(dest, result)
