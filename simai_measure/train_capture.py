"""Process-local capture scopes for PP1 schedules (including vision/LM recompute)."""
from collections import Counter
from contextlib import contextmanager
from functools import wraps
import json
import threading
from unittest.mock import patch

import torch

from .collective_measurement.capture import tensor_list


class Trace:
    def __init__(self, mode, rank, step, digest, pg):
        self.mode, self.rank, self.step, self.digest, self.pg = mode, rank, step, digest, pg
        self.local = threading.local()
        self.phase = "other"
        self.count = Counter()
        self.seq_owner = {}
        self.seq = 0

    def marker(self, kind, **fields):
        name = "SIMAI " + json.dumps(dict(kind=kind, rank=self.rank, step=self.step, **fields), separators=(",", ":"))
        # NVTX's context manager applies str.format, so pass the JSON payload as an argument.
        return torch.cuda.nvtx.range("{}", name) if self.mode == "timing" else torch.profiler.record_function(name)

    def enclosing(self, kind):
        return self.marker(kind, pack_sha256=self.digest)

    @contextmanager
    def phase_scope(self, value):
        old, self.phase = self.phase, value
        try:
            with self.marker("phase", phase=value):
                yield
        finally:
            self.phase = old

    @contextmanager
    def module_scope(self, fields):
        old = getattr(self.local, "module", None)
        self.local.module = fields
        try:
            with self.marker("module", **fields):
                yield
        finally:
            self.local.module = old

    def forward_scope(self, path, role):
        self.count[path] += 1
        # Forward re-execution inside activation checkpointing belongs to joint_bwd.
        cur_phase = "joint_bwd" if self.phase == "joint_bwd" else "fwd"
        fields = dict(invocation=f"{path}@{self.count[path]}", role=role, phase=cur_phase)

        @contextmanager
        def scope():
            start = torch.autograd._get_sequence_nr()
            try:
                with self.module_scope(fields):
                    yield
            finally:
                # Children exit first. Never overwrite a more specific owner.
                for i in range(start, torch.autograd._get_sequence_nr()):
                    self.seq_owner.setdefault(i, fields)

        return scope()

    def add_model(self, s, model, roles):
        lm = model.language_model
        exact = {
            **roles,
            "": "model",
            "language_model.mtp": "mtp",
            "language_model.embedding": "embedding",
            "language_model.output_layer": "head",
            "language_model.decoder.final_norm": "final_norm",
            "language_model.decoder.final_layernorm": "final_norm",
            "vision_model.patch_embed": "vision_patch",
            "vision_model.merger": "merger",
        }
        for path, mod in model.named_modules():
            role = exact.get(path)
            if path.startswith("vision_model.decoder.layers.") and path.count(".") == 3:
                role = "vision_block"
            if role is None:
                # Extra scope on each actual projection supplies launch ownership,
                # not another counted GDN/attention/FFN outer invocation.
                if path.rsplit(".", 1)[-1] not in (
                    "in_proj",
                    "out_proj",
                    "linear_qkv",
                    "core_attention",
                    "linear_proj",
                    "linear_fc1",
                    "linear_fc2",
                    "eh_proj",
                    "rotary_pos_emb",
                ):
                    continue
                role = "other"
            pending = []

            def pre(_, args, kwargs, path=path or "model", role=role, pending=pending):
                cm = self.forward_scope(path, role)
                cm.__enter__()
                pending.append(cm)

            def post(_, args, kwargs, result, pending=pending):
                if pending:
                    pending.pop().__exit__(None, None, None)

            s.callback(mod.register_forward_pre_hook(pre, with_kwargs=True).remove)
            s.callback(mod.register_forward_hook(post, with_kwargs=True, always_call=True).remove)

        original = lm.compute_language_model_loss

        @wraps(original)
        def ce(*a, **kw):
            with self.forward_scope("language_model.compute_language_model_loss", "ce"):
                return original(*a, **kw)

        s.enter_context(patch.object(lm, "compute_language_model_loss", ce))

    def backward_graph(self, s, outputs):
        """Attribute actual autograd Node.apply launches (not full-backward-hook times)."""
        nodes = [x.grad_fn for x in tensor_list(outputs) if x.grad_fn is not None]
        seen = set()
        while nodes:
            node = nodes.pop()
            if node in seen:
                continue
            seen.add(node)
            nodes.extend(n for n, _ in node.next_functions if n is not None)
            seq = node._sequence_nr()
            owner = self.seq_owner.get(seq)
            if owner is None:
                continue
            fields = {**owner, "phase": "joint_bwd", "autograd_seq": seq, "node": node.name()}
            ctx = []

            def before(grads, fields=fields, ctx=ctx):
                scope = self.module_scope(fields)
                scope.__enter__()
                ctx.append(scope)

            def after(grad_inputs, grad_outputs, ctx=ctx):
                ctx.pop().__exit__(None, None, None)

            s.callback(node.register_prehook(before).remove)
            s.callback(node.register_hook(after).remove)


    def external(self, path, role):
        return self.module_scope(dict(invocation=path + "@1", role=role, phase="other"))
