"""Explicit Bridge step for a fixed one-pack TP4 real training update."""
from contextlib import ExitStack, nullcontext
from functools import wraps
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch
from megatron.bridge.training import vlm_step
from megatron.core.pipeline_parallel import schedules
from megatron.core.utils import get_model_config

from .isolation import run_isolation
from .model_checks import check, layer_roles, observe_input, require_rank_agreement, save
from .packs import load_pack, fresh_batch
from .train_capture import Trace


def forward_step(state, data_iterator, model, return_schedule_plan=False):
    # Deliberately ignore the recipe's CORD iterator on every TP rank. Never
    # reuse a GenericVisualInputs object: Bridge moves its fields in place.
    run = state._simai_measurement
    check(run.calls == 0, 'rerun or multiple microbatches in a frozen update')
    run.calls += 1
    batch = iter([fresh_batch(run.raw)])
    if state.train_state.step != 0:
        return vlm_step.forward_step(state, batch, model, return_schedule_plan)
    receipt = {'rank': run.rank, 'step': 1, 'passed': False}
    try:
        with observe_input(run.model, run.path, run.manifest, run.raw) as observed:
            out = vlm_step.forward_step(state, batch, model, return_schedule_plan)
        receipt.update(observed)
        return out
    except Exception as e:
        receipt.update(error=repr(e))
        raise
    finally:
        save(run.out / f'receipt-rank-{run.rank}.json', receipt)


class FrozenRun:
    def __init__(self, state, model, opt, pg):
        self.out = Path(os.environ['SIMAI_MEASURE_OUT'])
        self.path = Path(os.environ['SIMAI_MEASURE_PACK'])
        self.manifest, self.raw = load_pack(self.path)
        self.mode = os.environ['SIMAI_CAPTURE']
        check(self.mode in ('baseline', 'shape', 'timing'), 'invalid SIMAI_CAPTURE')
        self.rank = torch.distributed.get_rank()
        self.model = vlm_step._unwrap_forward_module(model[0])
        self.roles = layer_roles(self.model)
        self.config = get_model_config(model[0])
        self.opt, self.pg = opt, pg
        self.events = []
        self.calls = 0
        cfg = state.cfg
        from megatron.core.num_microbatches_calculator import get_num_microbatches
        actual = dict(world_size=torch.distributed.get_world_size(), data_parallel_size=pg.dp.size(),
                      tensor_model_parallel_size=pg.tp.size(), pipeline_model_parallel_size=pg.pp.size(),
                      context_parallel_size=pg.cp.size(), global_batch_size=cfg.train.global_batch_size,
                      micro_batch_size=cfg.train.micro_batch_size, ga=get_num_microbatches(),
                      seq_length=cfg.model.seq_length, dataset_seq_length=cfg.dataset.seq_length,
                      vision_recompute_granularity=self.model.vision_model.config.recompute_granularity,
                      checkpoint=str(cfg.checkpoint.pretrained_checkpoint), layer_roles=self.roles)
        for k in ('sequence_parallel', 'bf16', 'hidden_size', 'mtp_num_layers', 'recompute_granularity', 'delay_wgrad_compute'):
            actual[k] = getattr(self.config, k)
        required = dict(world_size=4, data_parallel_size=1, tensor_model_parallel_size=4, pipeline_model_parallel_size=1,
                        context_parallel_size=1, global_batch_size=1, micro_batch_size=1, ga=1, bf16=True, sequence_parallel=False,
                        hidden_size=4096, mtp_num_layers=1, recompute_granularity=None, vision_recompute_granularity=None,
                        delay_wgrad_compute=False, seq_length=self.manifest['sequence_length'], dataset_seq_length=self.manifest['sequence_length'],
                        checkpoint='/data/checkpoints/Qwen3.5-9B')
        if self.rank == 0:
            save(self.out / 'resolved_config.json', actual)
        check(all(actual[k] == v for k,v in required.items()), f'frozen configuration mismatch: {actual}')
        require_rank_agreement((self.manifest['pack_sha256'], actual))
        if self.mode == 'baseline':
            # Keep a separately labelled model-side receipt for the actual 1K
            # pack even if a fixture stops the run before the first update.
            # This is not the mandatory first-update receipt nor a timing sample.
            from megatron.core.transformer.multi_token_prediction import MTPLossLoggingHelper
            with torch.no_grad(), torch.random.fork_rng(devices=[torch.cuda.current_device()]), patch.object(MTPLossLoggingHelper, 'tracker', {}):
                with observe_input(self.model, self.path, self.manifest, self.raw) as rec:
                    vlm_step.forward_step(state, iter([fresh_batch(self.raw)]), self.model)
                save(self.out / f'preflight-rank-{self.rank}.json', dict(rec, step=0, scope='model_forward_only_before_optimizer'))
            run_isolation(os.environ['SIMAI_ISOLATION_DIR'], self.out, state, self.model)

    def run_step(self, fn, step, *args, **kwargs):
        self.calls = 0
        active = (self.mode == 'shape' and step == 4) or (self.mode == 'timing' and 4 <= step <= 8)
        trace = Trace(self.mode, self.rank, step, self.manifest['pack_sha256'], self.pg) if active else None
        # F/B = Core forward_step entry (includes Bridge get_batch and loss) to
        # return of Core backward_step, before finalize_model_grads or optimizer.
        # A local device drain before each edge covers NCCL/TE side streams as
        # well as the compute stream. Event elapsed time is read after step 9.
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        edges = []
        orig_fw, orig_bw = schedules.forward_step, schedules.backward_step
        fb = fwd = None
        @wraps(orig_fw)
        def fw(*a, **kw):
            nonlocal fb, fwd
            check(not edges, 'multiple F/B windows per optimizer update')
            torch.cuda.synchronize()
            fb = trace.enclosing('fb') if trace else nullcontext()
            fb.__enter__(); start.record(); edges.append('start')
            # Include the schedule's total_num_tokens += num_tokens launch,
            # which lies between return of forward_step and entry to backward.
            fwd = trace.phase_scope('fwd') if trace else nullcontext()
            fwd.__enter__()
            return orig_fw(*a, **kw)
        @wraps(orig_bw)
        def bw(*a, **kw):
            nonlocal fb, fwd
            check(edges == ['start'], 'backward without matching forward')
            fwd.__exit__(None, None, None); fwd = None
            with ExitStack() as s:
                if trace:
                    s.enter_context(trace.phase_scope('joint_bwd'))
                    trace.backward_graph(s, a[1] if len(a)>1 else kw['output_tensor'])
                result = orig_bw(*a, **kw)
            torch.cuda.synchronize(); end.record(); edges.append('end')
            fb.__exit__(None, None, None); fb = None
            return result
        with ExitStack() as s:
            if trace:
                if self.mode == 'timing':
                    # Only rank 0 issues cudaProfilerStart/Stop. Make sure every
                    # process has reached those capture edges, and record PyTorch
                    # forward/backward seq tags on non-trigger ranks as well.
                    if step == 4:
                        torch.distributed.barrier(device_ids=[torch.cuda.current_device()])
                    if self.rank != 0:
                        s.enter_context(torch.autograd.profiler.emit_nvtx())
                s.enter_context(trace.enclosing('step'))
                trace.add_model(s, self.model, self.roles)
                trace.add_collectives(s)
                for owner, attr, role in ((self.config, 'finalize_model_grads_func', 'finalize'), (self.opt, 'step', 'optimizer')):
                    original = getattr(owner, attr)
                    @wraps(original)
                    def stage(*a, _fn=original, _role=role, **kw):
                        with trace.external(_role, _role):
                            return _fn(*a, **kw)
                    s.enter_context(patch.object(owner, attr, stage))
            s.enter_context(patch.object(schedules, 'forward_step', fw))
            s.enter_context(patch.object(schedules, 'backward_step', bw))
            try:
                result = fn(*args, **kwargs)
            finally:
                if fwd is not None:
                    fwd.__exit__(None, None, None)
                if fb is not None:
                    fb.__exit__(None, None, None)
        if trace and self.mode == 'timing' and step == 8:
            torch.distributed.barrier(device_ids=[torch.cuda.current_device()])
        check(edges == ['start', 'end'] and self.calls == 1, 'Core schedule did not consume one frozen batch')
        self.events.append((step, start, end, bool(result[1])))
        if step == 9:
            torch.cuda.synchronize()
            with (self.out / f'timing-rank-{self.rank}.jsonl').open('w') as file:
                for i, st, en, skipped in self.events:
                    file.write(json.dumps(dict(step=i, rank=self.rank, fb_ms=st.elapsed_time(en), skipped=skipped,
                                               includes_get_batch=True, includes_finalize=False, pack_sha256=self.manifest['pack_sha256']))+'\n')
        return result


def instrument_train_step(fn, state, models, optimizer, pg):
    run = state._simai_measurement = FrozenRun(state, models, optimizer, pg)
    @wraps(fn)
    def measured(*a, **kw):
        return run.run_step(fn, state.train_state.step+1, *a, **kw)
    return measured


forward_step.instrument_train_step = instrument_train_step
