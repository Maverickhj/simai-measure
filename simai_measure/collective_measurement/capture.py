"""Real ProcessGroup collective instrumentation for the existing training harness.

These scopes describe host calls, not CUDA Graph replay events. Kineto/Nsight
remain the source of GPU activities and the parser must retain unmatched kernels.
No model, distributed group, or training loop is created here.
"""
from functools import wraps
from itertools import chain
from unittest.mock import patch

import torch
import torch.distributed as dist


COLLECTIVE_METHODS = {
    "allreduce": "ALLREDUCE",
    "_allgather_base": "ALLGATHER",
    "allgather": "ALLGATHER",
    "_reduce_scatter_base": "REDUCESCATTER",
    "reduce_scatter": "REDUCESCATTER",
    "broadcast": "BROADCAST",
    "reduce": "REDUCE",
}
_REDUCTION_OPTIONS = {
    "ALLREDUCE": dist.AllreduceOptions,
    "REDUCESCATTER": dist.ReduceScatterOptions,
    "REDUCE": dist.ReduceOptions,
}


def tensor_list(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from tensor_list(item)


def _argument(args, kwargs, index, names):
    if index < len(args):
        return args[index]
    return next((kwargs[name] for name in names if name in kwargs), None)


def _reduction(op, args, kwargs):
    if op not in _REDUCTION_OPTIONS:
        return "NONE", "non_reducing_collective"
    for value in chain(args, kwargs.values()):
        if hasattr(value, "reduceOp"):
            reduction, evidence = value.reduceOp, "process_group_options"
            break
        if isinstance(value, (dist.ReduceOp, type(dist.ReduceOp.SUM))):
            reduction, evidence = value, "process_group_argument"
            break
    else:
        reduction = _REDUCTION_OPTIONS[op]().reduceOp
        evidence = "process_group_default_options"
    return str(getattr(reduction, "op", reduction)).split(".")[-1].upper(), evidence


def _placement(method, inp, output, group):
    if method in ("allreduce", "broadcast", "reduce"):
        return "in_place", "process_group_in_place_contract"
    if method not in ("_allgather_base", "_reduce_scatter_base"):
        return "unknown", "tensor_list_backend_staging_not_observed"
    if len(inp) != 1 or len(output) != 1:
        return "unknown", "multiple_tensor_buffers"
    src, dst = inp[0], output[0]
    if not src.numel() or not dst.numel():
        return "unknown", "empty_tensor_has_no_placement_evidence"
    if not src.is_contiguous() or not dst.is_contiguous():
        return "unknown", "noncontiguous_tensor_backend_staging_not_observed"
    if src.device != dst.device:
        return "unknown", "different_devices"
    a, b = src.data_ptr(), dst.data_ptr()
    na, nb = src.numel() * src.element_size(), dst.numel() * dst.element_size()
    if method == "_allgather_base":
        alias = nb == na * group.size() and a == b + group.rank() * na
    else:
        alias = na == nb * group.size() and b == a + group.rank() * nb
    if alias:
        return "in_place", "contiguous_rank_slice_alias"
    if a + na <= b or b + nb <= a:
        return "out_of_place", "disjoint_contiguous_tensor_buffers"
    return "unknown", "overlap_not_matching_collective_rank_slice"


def collective_fields(method, group, args, kwargs):
    """Extract observed host arguments without reading or synchronizing tensor data."""
    op = COLLECTIVE_METHODS[method]
    if op in ("ALLGATHER", "REDUCESCATTER"):
        output = list(tensor_list(_argument(args, kwargs, 0, ("output_tensors", "output_tensor"))))
        inp = list(tensor_list(_argument(args, kwargs, 1, ("input_tensors", "input_tensor"))))
    else:
        inp = output = list(tensor_list(_argument(args, kwargs, 0, ("tensors", "tensor"))))
    if not inp or not output:
        raise ValueError(f"cannot identify tensor arguments for ProcessGroup.{method}")
    dtype = inp[0].dtype
    if any(t.dtype != dtype for t in chain(inp, output)):
        raise ValueError("mixed collective dtypes")
    reduction, reduction_evidence = _reduction(op, args, kwargs)
    placement, placement_evidence = _placement(method, inp, output, group)
    return dict(
        op=op,
        reduction=reduction,
        reduction_evidence=reduction_evidence,
        dtype=str(dtype).removeprefix("torch."),
        dtype_evidence="process_group_tensor_arguments",
        input_numel=sum(t.numel() for t in inp),
        output_numel=sum(t.numel() for t in output),
        placement=placement,
        placement_evidence=placement_evidence,
        placement_scope="process_group_arguments",
        capture_source="process_group_host_call",
        graph_coverage="host_calls_only_replay_not_reconstructed",
    )


def capture_coverage(cuda_graph_enabled, mode):
    """State the supported observation surface, never infer Graph completeness."""
    enabled = mode in ("shape", "timing")
    return dict(
        scope="model_fb",
        observed_window="training_step_with_fb_scope_markers",
        enabled=enabled,
        source="process_group_host_calls_and_profiler_gpu_activities" if enabled else "semantic_collective_capture_disabled",
        process_group_methods=list(COLLECTIVE_METHODS) if enabled else [],
        cuda_graph_enabled=bool(cuda_graph_enabled),
        graph_replay="not_reconstructed",
        complete=False,
        gaps=[
            "CUDA Graph replay has no per-collective host-call guarantee",
            "direct backend and unlisted ProcessGroup methods are not instrumented",
            "PP point-to-point communication is outside collective capture",
        ],
    )


def install_collective_capture(stack, trace):
    """Install process-local hooks for this Trace's lifetime using its ExitStack."""
    for method in COLLECTIVE_METHODS:
        original = getattr(dist.ProcessGroup, method)

        @wraps(original)
        def invoke(group, *args, _method=method, _fn=original, **kwargs):
            fields = collective_fields(_method, group, args, kwargs)
            ranks = dist.get_process_group_ranks(group)
            group_name = next(
                (name.upper() for name in ("tp", "dp", "pp", "cp", "dp_cp") if getattr(trace.pg, name, None) is group),
                "WORLD" if group is dist.group.WORLD else f"PG:{group.group_name}",
            )
            trace.seq += 1
            module = getattr(trace.local, "module", None) or {}
            with trace.marker(
                "collective",
                seq=trace.seq,
                invocation=module.get("invocation", "outside_module"),
                phase=module.get("phase", trace.phase),
                group=group_name,
                ranks=ranks,
                **fields,
            ):
                return _fn(group, *args, **kwargs)

        stack.enter_context(patch.object(dist.ProcessGroup, method, invoke))
