"""Decoupled GDN Zero-D2H compatibility patch for Megatron-LM + FLA under packed CUDA Graph capture.

Eliminates all 121/step synchronous D2H stalls on frozen packed cu_seqlens:
  - 96 D2H/step in megatron.core.ssm.gated_delta_net.common._GDNBase._resolve_cu_seqlens
  - 24 D2H/step in megatron.core.ssm.gated_delta_net.gdn (assert torch.equal)
  -  1 D2H/step in fla.ops.utils.index.prepare_chunk_indices

Automatically detects whether Megatron-LM has native zero-D2H support (e.g. via PackedSeqParams
CPU pre-validation) and skips runtime monkey-patching once native support is present.
"""
import dataclasses
import sys

import torch

from .model_checks import check


class _GDNTorchProxy:
    """Module proxy for megatron.core.ssm.gated_delta_net.gdn.torch that fast-paths
    torch.equal(cu_seqlens_q, cu_seqlens_kv) for pre-validated frozen packs without D2H."""

    def __init__(self, real_torch, expected_shape, expected_dtype):
        self._real = real_torch
        self._shape = expected_shape
        self._dtype = expected_dtype

    def equal(self, a, b):
        if (
            torch.is_tensor(a)
            and torch.is_tensor(b)
            and a.is_cuda
            and b.is_cuda
            and a.shape == self._shape
            and b.shape == self._shape
            and a.dtype == self._dtype
            and b.dtype == self._dtype
        ):
            return True
        return self._real.equal(a, b)

    def __getattr__(self, name):
        return getattr(self._real, name)


def has_native_gdn_zero_d2h() -> bool:
    """Return True if Megatron-LM PackedSeqParams natively supports CPU pre-validated GDN metadata."""
    try:
        from megatron.core.packed_seq_params import PackedSeqParams

        if dataclasses.is_dataclass(PackedSeqParams):
            field_names = {f.name for f in dataclasses.fields(PackedSeqParams)}
            return "gdn_validated_cp_size" in field_names
    except Exception:
        pass
    return False


def install_gdn_graph_safe(raw: dict, manifest: dict, cp_size: int) -> dict:
    """Validate frozen packed cu_seqlens on CPU and install zero-D2H fast paths for GDN + FLA.

    Returns a JSON-serializable summary dict plus '_chunk_cache_ref' (caller should keep a ref).
    """
    cu_q_cpu = raw.get("cu_seqlens_q_padded", raw["cu_seqlens_q"]).detach().cpu().contiguous()
    cu_kv_cpu = raw.get("cu_seqlens_kv_padded", raw["cu_seqlens_kv"]).detach().cpu().contiguous()
    cu_q_act = raw["cu_seqlens_q"].detach().cpu().contiguous()
    cu_kv_act = raw["cu_seqlens_kv"].detach().cpu().contiguous()

    seq_len = int(manifest["sequence_length"])
    check(torch.equal(cu_q_cpu, cu_kv_cpu), "GDN graph-safe requires cu_seqlens_q_padded == cu_seqlens_kv_padded")
    check(torch.equal(cu_q_act, cu_kv_act), "GDN graph-safe requires cu_seqlens_q == cu_seqlens_kv")
    check(int(cu_q_cpu[-1].item()) == seq_len, f"cu_seqlens[-1]={int(cu_q_cpu[-1].item())} != {seq_len}")
    lens_cpu = cu_q_cpu[1:] - cu_q_cpu[:-1]
    check(bool((lens_cpu % cp_size == 0).all()), f"Segment lengths not divisible by cp_size={cp_size}")

    if has_native_gdn_zero_d2h():
        return {
            "enabled": True,
            "mode": "native",
            "seq_len": seq_len,
            "num_segments": int(len(cu_q_cpu) - 1),
            "cu_seqlens_cpu": cu_q_cpu.tolist(),
            "precomputed_chunk_sizes": [],
            "patched_fla_sites": [],
            "_chunk_cache_ref": {},
        }

    expected_shape = tuple(cu_q_cpu.shape)
    expected_dtype = cu_q_cpu.dtype
    expected_cp_size = int(cp_size)
    device = torch.device("cuda", torch.cuda.current_device())

    # 1. Patch Megatron-LM _GDNBase._resolve_cu_seqlens (eliminates 24*2*2 = 96 D2H/step)
    from megatron.core.ssm.gated_delta_net import common as gdn_common
    from megatron.core.ssm.gated_delta_net import gdn as gdn_mod

    orig_resolve = gdn_common._GDNBase._resolve_cu_seqlens

    def fast_resolve_cu_seqlens(self, cu_seqlens_padded, cu_seqlens_actual, total_seq_len, name, cp_size: int = 1):
        cu = cu_seqlens_padded if cu_seqlens_padded is not None else cu_seqlens_actual
        if (
            cu is not None
            and cu.is_cuda
            and tuple(cu.shape) == expected_shape
            and cu.dtype == expected_dtype
            and int(total_seq_len) == seq_len
            and int(cp_size) == expected_cp_size
        ):
            return cu
        return orig_resolve(self, cu_seqlens_padded, cu_seqlens_actual, total_seq_len, name, cp_size=cp_size)

    gdn_common._GDNBase._resolve_cu_seqlens = fast_resolve_cu_seqlens

    # 2. Patch gdn.py's torch.equal (eliminates 24 D2H/step)
    gdn_mod.torch = _GDNTorchProxy(torch, expected_shape, expected_dtype)

    # 3. Precompute FLA chunk_indices on GPU and inject cu_seqlens_cpu into FLA index helpers
    patched_fla_sites: list[str] = []
    chunk_cache: dict[tuple, torch.Tensor] = {}
    try:
        for mod_name in (
            "fla.ops.utils.index",
            "fla.ops.utils",
            "fla.ops.utils.cumsum",
            "fla.ops.gated_delta_rule.chunk",
            "fla.ops.gated_delta_rule.wy_fast",
            "fla.ops.common.chunk_delta_h",
            "fla.ops.common.chunk_h_parallel",
            "fla.ops.common.chunk_o",
        ):
            try:
                __import__(mod_name)
            except Exception:
                pass

        import triton
        from fla.ops.utils import index as fla_index

        orig_prepare_chunk_indices = fla_index.prepare_chunk_indices
        orig_prepare_position_ids = fla_index.prepare_position_ids
        orig_prepare_sequence_ids = fla_index.prepare_sequence_ids
        orig_prepare_token_indices = fla_index.prepare_token_indices
        orig_get_max_num_splits = fla_index.get_max_num_splits

        def _build_chunk_indices(chunk_size: int, dev: torch.device, dtype: torch.dtype) -> torch.Tensor:
            key = (int(chunk_size), dev, dtype)
            cached = chunk_cache.get(key)
            if cached is not None:
                return cached
            lens = torch.diff(cu_q_cpu)
            chunks_per_seq = triton.cdiv(lens, int(chunk_size)).tolist()
            indices = torch.cat([torch.arange(n, device=dev, dtype=torch.int64) for n in chunks_per_seq])
            out = torch.stack([indices.eq(0).cumsum(0) - 1, indices], dim=1).to(device=dev, dtype=dtype).contiguous()
            chunk_cache[key] = out
            return out

        for cs in (16, 32, 64, 128):
            _build_chunk_indices(cs, device, expected_dtype)

        def fast_prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=None):
            if (
                cu_seqlens is not None
                and cu_seqlens.is_cuda
                and tuple(cu_seqlens.shape) == expected_shape
            ):
                return _build_chunk_indices(int(chunk_size), cu_seqlens.device, cu_seqlens.dtype)
            return orig_prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)

        def _wrap_cpu_inject(orig_fn):
            def wrapped(cu_seqlens, *args, cu_seqlens_cpu=None, **kwargs):
                if (
                    cu_seqlens_cpu is None
                    and cu_seqlens is not None
                    and cu_seqlens.is_cuda
                    and tuple(cu_seqlens.shape) == expected_shape
                ):
                    cu_seqlens_cpu = cu_q_cpu
                return orig_fn(cu_seqlens, *args, cu_seqlens_cpu=cu_seqlens_cpu, **kwargs)
            return wrapped

        rebind_by_id = {
            id(orig_prepare_chunk_indices): fast_prepare_chunk_indices,
            id(orig_prepare_position_ids): _wrap_cpu_inject(orig_prepare_position_ids),
            id(orig_prepare_sequence_ids): _wrap_cpu_inject(orig_prepare_sequence_ids),
            id(orig_prepare_token_indices): _wrap_cpu_inject(orig_prepare_token_indices),
            id(orig_get_max_num_splits): _wrap_cpu_inject(orig_get_max_num_splits),
        }

        for mod_name, mod in list(sys.modules.items()):
            if mod is None or not (mod_name.startswith("fla.") or mod_name == "fla" or mod_name.startswith("megatron.")):
                continue
            try:
                attrs = vars(mod)
            except TypeError:
                continue
            for attr_name, attr_val in list(attrs.items()):
                replacement = rebind_by_id.get(id(attr_val))
                if replacement is not None:
                    setattr(mod, attr_name, replacement)
                    patched_fla_sites.append(f"{mod_name}.{attr_name}")
    except Exception as e:
        raise RuntimeError(f"Failed to install FLA graph-safe patch: {e}") from e

    return {
        "enabled": True,
        "mode": "monkey_patch",
        "seq_len": seq_len,
        "num_segments": int(len(cu_q_cpu) - 1),
        "cu_seqlens_cpu": cu_q_cpu.tolist(),
        "precomputed_chunk_sizes": sorted({k[0] for k in chunk_cache}),
        "patched_fla_sites": sorted(set(patched_fla_sites)),
        "_chunk_cache_ref": chunk_cache,
    }
