"""Audit frozen 1K packs against individual original parquet rows. No pack builder or model weights."""
import argparse
import base64
from collections import Counter
from contextlib import nullcontext
from hashlib import file_digest, sha256
from importlib import metadata
import inspect
from io import BytesIO
from itertools import accumulate, pairwise
import json
import math
from pathlib import Path
from unittest.mock import patch

from PIL import Image
import pyarrow.parquet as pq
from qwen_vl_utils import vision_process
import torch
from transformers import AutoProcessor

ROOT = Path(__file__).resolve().parents[1]
MODEL = Path('/data/hf/Qwen3.5-9B')
MIN_PIXELS, MAX_PIXELS = 200704, 1003520
# Pinned zero-based source identities and capacities, not lengths/boundaries read from a pack.
LAYOUT = {'gsm8k': ([3331, 7219, 1061], 934, 200, 1027, 384),
          'geometry3k': ([971, 4], 7, 156, 16, 640)}
SEQ = ('input_ids', 'labels', 'loss_mask', 'position_ids')


def digest(path):
    with path.open('rb') as f:
        return file_digest(f, 'sha256').hexdigest()


def thash(t):
    return sha256(t.contiguous().numpy().tobytes()).hexdigest()


def spec(t):
    return dict(shape=list(t.shape), dtype=str(t.dtype), sha256=thash(t))


def require(ok, why):
    if not ok:
        raise ValueError(why)


def eq(a, b, name):
    require(a.device.type == b.device.type == 'cpu', f'{name}: not CPU')
    require(a.shape == b.shape and a.dtype == b.dtype, f'{name}: shape/dtype {a.shape},{a.dtype} vs {b.shape},{b.dtype}')
    if not torch.equal(a, b):
        mismatch = (a != b).nonzero()
        ix = tuple(mismatch[0].tolist())
        raise ValueError(f'{name}: {len(mismatch)} disagreements, first {ix}: {a[ix].item()} vs {b[ix].item()}')
    return spec(a)


def sources(ds, inputs):
    official, a, b, alt, _ = LAYOUT[ds]
    wanted = {*official, a, b, alt}
    meta = json.loads((inputs / ds / 'metadata.json').read_text())
    src = meta['splits']['train']; path = inputs / ds / src['file']
    sha = digest(path)
    require(sha == src['sha256'], f'{ds}: train parquet fingerprint')
    selected = {}; offset = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
        for i in wanted:
            if offset <= i < offset + batch.num_rows:
                selected[i] = batch.slice(i - offset, 1).to_pylist()[0]
        offset += batch.num_rows
        if set(selected) == wanted:
            break
    require(set(selected) == wanted, f'{ds}: missing source row')
    return selected, dict(dataset=meta['dataset'], revision=meta['revision'], path=str(path), sha256=sha)


def record(source):
    content = []; image = None
    if 'images' in source:
        [image_info] = source['images']; image = image_info['bytes']
        question = source['problem']; require(question.startswith('<image>') and question.count('<image>') == 1, 'geometry schema')
        question = question[len('<image>'):]
        content.append({'type':'image', 'image':'data:image/png;base64,' + base64.b64encode(image).decode('ascii')})
    else:
        question = source['question']
    content.append({'type':'text', 'text':question})
    return {'conversation':[{'role':'user','content':content}, {'role':'assistant','content':[{'type':'text','text':source['answer']}]}],
            'chat_template_kwargs':{'enable_thinking':False}}, image


def single(proc, source, cfg):
    rec, image = record(source)
    details = dict(record_sha256=sha256(json.dumps(rec, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest())
    text = proc.apply_chat_template(rec['conversation'], tokenize=False, add_generation_prompt=False, enable_thinking=False)
    # The template includes the empty thinking block. Explicitly specify the target *text*,
    # rather than borrowing the collator's assistant mask, shifted labels or position IDs.
    suffix = '<think>\n\n</think>\n\n' + source['answer'] + '<|im_end|>\n'
    require(text.endswith('<|im_start|>assistant\n'+suffix), 'unexpected chat serialization')
    target = torch.tensor(proc.tokenizer.encode(suffix, add_special_tokens=False), dtype=torch.long)
    images, videos = vision_process.process_vision_info(rec['conversation'])
    require(videos is None, 'unexpected video')
    kwargs = dict(text=[text], padding=False, truncation=False, return_tensors='pt', min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
    ip = proc.image_processor
    if image is not None:
        [resized] = images
        with Image.open(BytesIO(image)) as original:
            require(original.format == 'PNG', 'expected PNG source')
            details.update(png_sha256=sha256(image).hexdigest(), source_wh=list(original.size), source_mode=original.mode)
        details.update(util_wh=list(resized.size), util_mode=resized.mode, util_rgb_sha256=sha256(resized.tobytes()).hexdigest())
        kwargs['images'] = images
        # Observe resolved kwargs *after* HF standardizes/deprecates min_pixels/max_pixels.
        actual_preprocess = ip._preprocess
        def capture(*args, **kwargs):
            bound = inspect.signature(actual_preprocess).bind(*args, **kwargs).arguments
            details['effective'] = {k:bound[k] for k in ('do_resize','do_rescale','rescale_factor','do_normalize','image_mean','image_std','patch_size','temporal_patch_size','merge_size')}
            size = bound['size']; resample = bound['resample']
            details['effective'].update(shortest_edge_area=int(size.shortest_edge), longest_edge_area=int(size.longest_edge), resample=resample.name,
                                        do_convert_rgb=ip.do_convert_rgb, backend=ip.backend)
            return actual_preprocess(*args, **kwargs)
        observe = patch.object(ip, '_preprocess', capture)
    else:
        require(not images, 'text corpus contains an image'); observe = nullcontext()
    with observe:
        batch = proc(**kwargs)
    ids = batch['input_ids'][0]; n = len(ids)
    require(batch['attention_mask'].shape == (1,n) and batch['attention_mask'].all().item(), 'not a single unpadded row')
    eq(ids[-len(target):], target, 'assistant suffix')
    labels = torch.full_like(ids, -100); labels[n-len(target)-1:-1] = target
    mask = (labels != -100).float(); pos = torch.arange(n)
    # One auxiliary prediction layer: at i, supervise target i+2 iff it is in this question's assistant span.
    mtp_labels = torch.zeros_like(labels); mtp_mask = torch.zeros_like(mask)
    mtp_labels[:-1] = labels[1:]; mtp_mask[:-1] = mask[1:]
    result = dict(input_ids=ids, labels=labels, loss_mask=mask, position_ids=pos, mtp_labels=mtp_labels, mtp_loss_mask=mtp_mask)
    mrope = pos.expand(3, -1).clone(); vis = (ids == cfg['image_token_id']).nonzero().flatten()
    if image is not None:
        grid = batch['image_grid_thw'][0]; pixels = batch['pixel_values']; t, h, w = grid.tolist()
        merge = cfg['vision_config']['spatial_merge_size']; patch_size = cfg['vision_config']['patch_size']
        require(t==1 and not (h%merge or w%merge), 'invalid image grid')
        rows, cols = h//merge, w//merge; start = int(vis[0]); stop = start+rows*cols
        eq(vis, torch.arange(start,stop), 'contiguous placeholders')
        require(ids[start-1].item()==cfg['vision_start_token_id'] and ids[stop].item()==cfg['vision_end_token_id'], 'vision delimiters')
        # Raster order in the already-merged visual grid. Text after the image resumes
        # one past the maximum of its temporal/row/column positions, *not* one past token offset.
        v = torch.arange(rows*cols)
        mrope[:,start:stop] = torch.stack((torch.zeros_like(v), v//cols, v%cols))+start
        mrope[:,stop:] = torch.arange(n-stop) + start+max(rows,cols)
        require(list(pixels.shape)==[t*h*w, 3*cfg['vision_config']['temporal_patch_size']*patch_size**2], 'patch shape')
        result.update(grid=grid, pixels=pixels)
        details.update(hf_wh=[w*patch_size,h*patch_size], image_grid=grid.tolist(), pixels=spec(pixels), image_token_range=[start,stop], visual_tokens=len(vis))
    else:
        require(not len(vis), 'image placeholder in text corpus')
    result['mrope'] = mrope
    details.update(length=n, supervised=int(mask.sum()), mtp_supervised=int(mtp_mask.sum()),
                   main_loss_positions=[n-len(target)-1,n-1], mtp_loss_positions=[n-len(target)-2,n-2], mrope=spec(mrope))
    return result, details


def oracle(rows):
    return {**{k:torch.cat([r[k] for r in rows]) for k in (*SEQ,'mtp_labels','mtp_loss_mask')},
            'mrope':torch.cat([r['mrope'] for r in rows],dim=1), 'lengths':[r['input_ids'].numel() for r in rows],
            'grids':[r['grid'].tolist() for r in rows if 'grid' in r]}


def plans(ds, singles):
    official,a,b,alt,full = LAYOUT[ds]; tail = full+128
    yield 'official',official,1024
    for kind,cap in [('full',full),('tail',tail)]:
        yield kind,[a,b],cap
        yield 'perturbed-'+kind,[alt,b],cap
        for name,row in [('first',a),('second',b)]:
            yield name+'-'+kind+'-S',[row],cap
    for name,row in [('first',a),('second',b)]:
        yield name,[row],len(singles[row]['input_ids'])
    if ds=='geometry3k':
        yield 'fixed-grid-full',[a,b],full


def audit_case(cfg, inputs, ds, variant, row_ids, S, answers, docs, env):
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.rope import get_packed_seq_attention_mask, get_rope_index
    from megatron.core.packed_seq_params import PackedSeqParams
    path = inputs/'simai-qwen35' / (f'{ds}-1024' if variant=='official' else f'isolation/{ds}/{variant}')
    meta = json.loads((path/'manifest.json').read_text()); sha = digest(path/'pack.pt')
    require(sha==meta['pack_sha256'], f'{path}: frozen bytes')
    require(meta['source']['parquet_sha256']==env['sources'][ds]['sha256'], 'parquet pin')
    proc_meta=meta['processor']; require(proc_meta['files_sha256']==env['model_assets'] and proc_meta['packages']==env['packages'], 'processor assets/packages changed')
    require([r['record_sha256'] for r in meta['rows']]==[docs[i]['record_sha256'] for i in row_ids], 'source row identity/order')
    require(meta['row_ids']==row_ids and meta['sequence_length']==S, 'pinned experiment layout')
    raw = torch.load(path/'pack.pt',map_location='cpu',weights_only=True); rows=[answers[i] for i in row_ids]; ref=oracle(rows)
    lengths=ref['lengths']; logical=list(accumulate(lengths,initial=0)); valid=logical[-1]; pad=S-valid
    require(pad>=0, 'overflow'); physical=logical[:-1]+[S]; longest=max(b-a for a,b in pairwise(physical))
    checks={}; evidence=[]
    def same(k, actual, expected):
        checks[k]=eq(actual,expected,ds+'/'+variant+'/'+k)
    common_keys={*SEQ,'attention_mask','visual_inputs','total_tokens','pad_between_seqs',*(f'{p}_{s}' for p in ('cu_seqlens','max_seqlen') for s in ('q','kv'))}
    if pad: common_keys.update(('cu_seqlens_q_padded','cu_seqlens_kv_padded'))
    require(set(raw)==common_keys and raw['attention_mask'] is None, f'{path}: unexpected stored fields')
    require(type(raw['pad_between_seqs']) is bool and raw['pad_between_seqs']==bool(pad) and type(raw['total_tokens']) is int and raw['total_tokens']==S, 'layout scalars')
    params=dict(total_tokens=S, pad_between_seqs=bool(pad), qkv_format='thd')
    for side in ('q','kv'):
        k='cu_seqlens_'+side; same(k,raw[k],torch.tensor(logical,dtype=torch.int32));params[k]=raw[k]
        if pad:
            k+='_padded';same(k,raw[k],torch.tensor(physical,dtype=torch.int32));params[k]=raw[k]
        k='max_seqlen_'+side;same(k,raw[k],torch.tensor(longest,dtype=torch.int32));params[k]=int(raw[k])
    p=PackedSeqParams(**params)
    same('seq_idx',p.seq_idx,torch.tensor([ix for ix,(a,b) in enumerate(pairwise(physical)) for _ in range(b-a)],dtype=torch.int32)[None,:])
    keep = get_packed_seq_attention_mask(raw['input_ids'],p);same('logical_keep',keep,(torch.arange(S)<valid)[None,:])
    for k in SEQ:
        tail=(torch.arange(lengths[-1],lengths[-1]+pad) if k=='position_ids' else ref[k].new_full((pad,),-100 if k=='labels' else 0))
        same(k,raw[k],torch.cat([ref[k],tail])[None,:])
    # CE and MTP mask are compared at the actual GPU consumer separately. Here compute
    # the consequences of the frozen labels/boundaries without invoking MCore's roll.
    ml=torch.zeros(S,dtype=torch.long); mm=torch.zeros(S)
    for start,end in pairwise(raw['cu_seqlens_q'].tolist()):
        ml[start:end-1]=raw['labels'][0,start+1:end]; mm[start:end-1]=raw['loss_mask'][0,start+1:end]
    same('derived_mtp_loss_mask',mm,torch.cat([ref['mtp_loss_mask'],torch.zeros(pad)]))
    active=mm[:valid].bool();same('derived_mtp_active_labels',ml[:valid][active],ref['mtp_labels'][active])
    vis=raw['visual_inputs'];patchstart=0
    require(set(vis)==({'pixel_values','image_grid_thw'} if ref['grids'] else set()), 'visual field set')
    if ref['grids']:
        same('visual_grid',vis['image_grid_thw'],torch.tensor(ref['grids'],dtype=torch.long))
    for n,(r,a,b) in enumerate(zip(rows,logical,logical[1:])):
        require(not raw['loss_mask'][0,b-1] and raw['labels'][0,b-1]==-100 and not mm[b-2:b].any(), 'cross-question target')
        e=dict(row_id=row_ids[n],text=[a,b], main_supervised=int(r['loss_mask'].sum()),mtp_supervised=int(r['mtp_loss_mask'].sum()),
               last_main_label=int(raw['labels'][0,b-1]),last_two_mtp_mask=mm[b-2:b].tolist())
        if 'grid' in r:
            pixels=r['pixels'];end=patchstart+pixels.size(0)
            if variant=='fixed-grid-full' and n==0:
                pixels=-pixels
            same(f'pixels_{n}',vis['pixel_values'][patchstart:end],pixels)
            e.update(patch=[patchstart,end], grid=r['grid'].tolist(),visual_tokens=docs[row_ids[n]]['visual_tokens']);patchstart=end
        evidence.append(e)
    require(not vis or patchstart==vis['pixel_values'].size(0), 'orphan visual patches')
    rope,_=get_rope_index(cfg['vision_config']['spatial_merge_size'],cfg['image_token_id'],cfg['video_token_id'],cfg['vision_start_token_id'],raw['input_ids'],image_grid_thw=vis.get('image_grid_thw'),attention_mask=None,packed_seq_params=p)
    same('three_axis_mrope',rope[:,0,:],torch.cat([ref['mrope'],torch.ones(3,pad,dtype=torch.long)],dim=1))
    return dict(passed=True, pack_sha256=sha, manifest_sha256=digest(path/'manifest.json'), rows=evidence,logical=logical,physical=physical,
                max_seqlen=longest, S=S,pad=pad,padded_boundaries_supplied=bool(pad), fields=checks,
                main_supervised=int(ref['loss_mask'].sum()),mtp_supervised=int(ref['mtp_loss_mask'].sum()))


def run(inputs,out):
    out.mkdir(exist_ok=True,parents=True); torch.set_num_threads(1)
    cfg=json.loads((MODEL/'config.json').read_text()); hcfg=cfg['text_config'];vcfg=cfg['vision_config']
    pins=json.loads((inputs/'simai-qwen35'/'geometry3k-1024'/'manifest.json').read_text())['processor']
    p=AutoProcessor.from_pretrained(MODEL,local_files_only=True)
    q=AutoProcessor.from_pretrained(MODEL,local_files_only=True)
    env=dict(model_path=str(MODEL), model_assets={k:digest(MODEL/k) for k in pins['files_sha256']},
             packages={k:metadata.version(k) for k in pins['packages']}, additional_packages={k:metadata.version(k) for k in ('torchvision','numpy')},
             processor=type(p).__name__, tokenizer=type(p.tokenizer).__name__, image_processor=type(p.image_processor).__name__,
             utils_image_patch=inspect.signature(vision_process.process_vision_info).parameters['image_patch_size'].default,
             utils_merge=vision_process.SPATIAL_MERGE_SIZE,utils_tokens=[vision_process.IMAGE_MIN_TOKEN_NUM,vision_process.IMAGE_MAX_TOKEN_NUM],
             hf_image_defaults=p.image_processor.to_dict(), model_config=cfg, sources={}, rows={}, cases={})
    require(env['model_assets']==pins['files_sha256'] and env['packages']==pins['packages'], 'frozen processor identity')
    for k in ('processor','tokenizer','image_processor'):
        require(env[k]==pins[k],f'{k}: class changed')
    require(p.image_token_id==cfg['image_token_id'] and p.image_processor.merge_size==vcfg['spatial_merge_size'] and p.image_processor.patch_size==vcfg['patch_size'] and p.image_processor.temporal_patch_size==vcfg['temporal_patch_size'], 'model/processor special IDs or patch geometry inconsistent')
    require(hcfg['mtp_num_hidden_layers']==1,'MTP depth changed')
    all_rows={}
    for ds in LAYOUT:
        selected, src=sources(ds,inputs); env['sources'][ds]=src; env['rows'][ds]={}; singles={}; all_rows[ds]=singles
        for i in sorted(selected):
            r,doc=single(p,selected[i],cfg); singles[i]=r; env['rows'][ds][i]=doc
            if ds=='geometry3k':
                rr,dd=single(q,selected[i],cfg)
                require(dd==doc,f'{ds}/{i}: repeated preprocessing metadata changed')
                doc['second_pass']={k:eq(v,rr[k],f'{ds}/{i}/repeat/{k}') for k,v in r.items()}
        for variant, ids, _ in plans(ds,singles):
            if variant in ('official','full','tail'):
                dst=out/'reference'/ds/(variant+'.pt'); dst.parent.mkdir(parents=True,exist_ok=True)
                temp=dst.with_suffix('.tmp');torch.save(oracle([singles[i] for i in ids]),temp);temp.replace(dst)
    for ds,answers in all_rows.items():
        env['cases'][ds]={}
        for variant,ids,S in plans(ds,answers):
            env['cases'][ds][variant]=audit_case(cfg,inputs,ds,variant,ids,S,answers,env['rows'][ds],env)
            print(f'{ds}/{variant}: PASS',flush=True)
    env['layer_counts']=dict(Counter(hcfg['layer_types']));env['passed']=True
    (out/'audit_cpu.json').write_text(json.dumps(env,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--inputs',type=Path,default=ROOT/'inputs');ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args(); run(a.inputs,a.out)
