"""Unified frozen-pack training step & multi-tier low-perturbation capture harness (v2).

Supported environment controls:
  - SIMAI_CAPTURE               : baseline | light_ts | nsys_sym | nsys_clean | shape | timing
  - SIMAI_GA=<G>                : supports GA=1,4,8,16 with outer F/B timing spanning F0..B_{G-1}
                                  (no sync/barrier between microbatches) + per-microbatch boundaries.
  - SIMAI_PRE_FB_BARRIER=1      : barrier before mb=0 start.record() to align all ranks.
  - SIMAI_GDN_GRAPH_SAFE=1      : enables zero-D2H fast path for frozen packed cu_seqlens in GDN + FLA
                                  (delegated to compat_gdn_zero_d2h; auto-skips if Megatron-LM is native).
  - SIMAI_EXPECT_RECOMPUTE      : expected LM recompute_granularity (default 'null').
  - SIMAI_EXPECT_VIS_RECOMPUTE  : expected vision recompute_granularity (default 'null').
  - SIMAI_SPLIT_BWD_RANK / CPUS : causal C2 mode pinning ONLY pt_autograd_<rank> to remote NUMA CPUs.
  - SIMAI_TOTAL_STEPS / SIMAI_MEASURE_START / SIMAI_MEASURE_END : step window configuration.
"""
from contextlib import ExitStack, nullcontext
import ctypes
from functools import wraps
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

import torch
import torch.distributed as dist
from megatron.bridge.training import vlm_step
from megatron.core.pipeline_parallel import schedules
from megatron.core.utils import get_model_config

from .compat_gdn_zero_d2h import install_gdn_graph_safe
from .isolation import run_isolation
from .model_checks import check, layer_roles, observe_input, require_rank_agreement, save
from .packs import fresh_batch, load_pack
from .collective_measurement.capture import capture_coverage, install_collective_capture, tensor_list
from .numa_rank_exec import memory_policy_record
from .train_capture import Trace

_LIBC = ctypes.CDLL("libc.so.6")
_SYS_GETTID = 186  # Linux x86_64


def _parse_opt_str(env_key: str, default=None):
    val = os.environ.get(env_key, "")
    if val == "" or val.lower() in ("null", "none"):
        return default
    return val


def _parse_cpu_spec(spec: str) -> set[int]:
    cpus: set[int] = set()
    for part in spec.split(","):
        if not part.strip():
            continue
        if "-" in part:
            lo, hi = map(int, part.split("-", 1))
            cpus.update(range(lo, hi + 1))
        else:
            cpus.add(int(part))
    return cpus


def _read_proc_status_fields(path: Path) -> dict:
    wanted = ("Cpus_allowed_list", "Mems_allowed_list", "voluntary_ctxt_switches", "nonvoluntary_ctxt_switches")
    out = {}
    try:
        for line in path.read_text().splitlines():
            for k in wanted:
                if line.startswith(k + ":"):
                    out[k] = line.split(":", 1)[1].strip()
    except OSError:
        pass
    return out


def _read_task_stat(tid: int) -> dict:
    try:
        raw = Path(f"/proc/self/task/{tid}/stat").read_text()
        rp = raw.rfind(")")
        comm = raw[raw.find("(") + 1 : rp]
        fields = raw[rp + 2 :].split()
        return {
            "tid": tid,
            "comm": comm,
            "minflt": int(fields[7]),
            "majflt": int(fields[9]),
            "cpu": int(fields[36]),
        }
    except (OSError, IndexError, ValueError):
        return {"tid": tid}


def _snapshot_threads() -> dict:
    pid = os.getpid()
    main_info = _read_task_stat(pid)
    main_info.update(_read_proc_status_fields(Path(f"/proc/self/task/{pid}/status")))
    main_info["sched_getcpu"] = int(_LIBC.sched_getcpu())
    ag_list = []
    task_dir = Path("/proc/self/task")
    try:
        for entry in sorted(task_dir.iterdir(), key=lambda p: int(p.name)):
            tid = int(entry.name)
            try:
                comm = (entry / "comm").read_text().strip()
            except OSError:
                continue
            if "pt_autograd" in comm:
                info = _read_task_stat(tid)
                info.update(_read_proc_status_fields(entry / "status"))
                ag_list.append(info)
    except OSError:
        pass
    return {"pid": pid, "main": main_info, "pt_autograd": ag_list}


def _snapshot_numa_maps() -> dict:
    node_pages = {"N0": 0, "N1": 0, "anon_N0": 0, "anon_N1": 0, "policy_counts": {}}
    try:
        for line in Path("/proc/self/numa_maps").read_text().splitlines():
            parts = line.split()
            if len(parts) < 2:
                continue
            pol = parts[1]
            node_pages["policy_counts"][pol] = node_pages["policy_counts"].get(pol, 0) + 1
            is_anon = "anon=" in line
            for tok in parts[2:]:
                if tok.startswith("N0="):
                    val = int(tok[3:])
                    node_pages["N0"] += val
                    if is_anon:
                        node_pages["anon_N0"] += val
                elif tok.startswith("N1="):
                    val = int(tok[3:])
                    node_pages["N1"] += val
                    if is_anon:
                        node_pages["anon_N1"] += val
    except OSError:
        pass
    return node_pages


def _extract_losses(loss_dict) -> dict[str, float]:
    out = {}
    if not isinstance(loss_dict, dict):
        return out
    for k, v in loss_dict.items():
        try:
            if torch.is_tensor(v):
                if v.numel() == 1:
                    out[str(k)] = round(float(v.detach().float().item()), 6)
            elif isinstance(v, (int, float)):
                out[str(k)] = round(float(v), 6)
        except Exception:
            pass
    return out


def forward_step(state, data_iterator, model, return_schedule_plan=False):
    run = state._simai_measurement
    check(run.calls < run.ga or run.is_full_iter_cg, f"too many microbatches: calls={run.calls}, ga={run.ga}")
    run.calls += 1
    batch = iter([fresh_batch(run.raw)])
    if state.train_state.step != 0 or run.receipt_written:
        return vlm_step.forward_step(state, batch, model, return_schedule_plan)
    receipt = {"rank": run.rank, "step": 1, "passed": False}
    try:
        with observe_input(run.model, run.path, run.manifest, run.raw) as observed:
            out = vlm_step.forward_step(state, batch, model, return_schedule_plan)
        receipt.update(observed)
        run.receipt_written = True
        return out
    except Exception as e:
        receipt.update(error=repr(e))
        raise
    finally:
        save(run.out / f"receipt-rank-{run.rank}.json", receipt)


class FrozenRun:
    def __init__(self, state, model, opt, pg):
        self.out = Path(os.environ["SIMAI_MEASURE_OUT"])
        self.path = Path(os.environ["SIMAI_MEASURE_PACK"])
        self.manifest, self.raw = load_pack(self.path)
        self.mode = os.environ["SIMAI_CAPTURE"]
        check(
            self.mode in ("baseline", "shape", "timing", "light_ts", "nsys_clean", "nsys_sym"),
            f"invalid SIMAI_CAPTURE={self.mode!r}",
        )
        self.total_steps = int(os.environ.get("SIMAI_TOTAL_STEPS", str(state.cfg.train.train_iters)))
        self.measure_start = int(os.environ.get("SIMAI_MEASURE_START", "4"))
        self.measure_end = int(os.environ.get("SIMAI_MEASURE_END", "8"))
        self.pre_fb_barrier = os.environ.get("SIMAI_PRE_FB_BARRIER", "0") == "1"
        self.skip_isolation = os.environ.get("SIMAI_SKIP_ISOLATION", "0") == "1"
        self.gdn_graph_safe = os.environ.get("SIMAI_GDN_GRAPH_SAFE", "0") == "1"
        self.split_bwd_rank = int(os.environ.get("SIMAI_SPLIT_BWD_RANK", "-1"))
        self.split_bwd_cpus = os.environ.get("SIMAI_SPLIT_BWD_CPUS", "")
        self.split_bwd_applied = False
        self.split_bwd_info = None
        self.rank = torch.distributed.get_rank()
        self.model = vlm_step._unwrap_forward_module(model[0])
        self.roles = layer_roles(self.model)
        self.config = get_model_config(model[0])
        self.opt, self.pg = opt, pg
        self.events = []
        self.step_losses = {}
        self.step_mem = {}
        self.light_steps = []
        self.light_colls = {}
        self.thread_snaps = {}
        self.calls = 0
        self.receipt_written = False
        self.numa_memory_policy = memory_policy_record()

        cg_impl = getattr(self.config, "cuda_graph_impl", "none")
        self.is_full_iter_cg = cg_impl == "full_iteration"
        self.is_any_cg = (cg_impl != "none") or (getattr(state.cfg.model, "vision_cuda_graph_impl", "none") != "none")

        self._gdn_patch_ref = None
        if self.gdn_graph_safe:
            info = install_gdn_graph_safe(self.raw, self.manifest, pg.cp.size())
            self._gdn_patch_ref = info.pop("_chunk_cache_ref")
            self.gdn_graph_safe_summary = info
        else:
            self.gdn_graph_safe_summary = {"enabled": False}

        cfg = state.cfg
        from megatron.core.num_microbatches_calculator import get_num_microbatches

        self.ga = int(os.environ.get("SIMAI_GA", str(get_num_microbatches())))
        expect_recompute = _parse_opt_str("SIMAI_EXPECT_RECOMPUTE", None)
        expect_vis_recompute = _parse_opt_str("SIMAI_EXPECT_VIS_RECOMPUTE", None)

        actual = dict(
            world_size=torch.distributed.get_world_size(),
            data_parallel_size=pg.dp.size(),
            tensor_model_parallel_size=pg.tp.size(),
            pipeline_model_parallel_size=pg.pp.size(),
            context_parallel_size=pg.cp.size(),
            global_batch_size=cfg.train.global_batch_size,
            micro_batch_size=cfg.train.micro_batch_size,
            ga=get_num_microbatches(),
            seq_length=cfg.model.seq_length,
            dataset_seq_length=cfg.dataset.seq_length,
            vision_recompute_granularity=self.model.vision_model.config.recompute_granularity,
            checkpoint=str(cfg.checkpoint.pretrained_checkpoint),
            layer_roles=self.roles,
            cuda_graph_impl=str(cg_impl),
            cuda_graph_modules=[str(x) for x in (getattr(self.config, "cuda_graph_modules", None) or [])],
            cuda_graph_warmup_steps=getattr(self.config, "cuda_graph_warmup_steps", None),
            vision_cuda_graph_impl=str(getattr(cfg.model, "vision_cuda_graph_impl", "none")),
            collective_capture=capture_coverage(self.is_any_cg, self.mode),
            gdn_kernel_backend=str(getattr(self.config, "gdn_kernel_backend", "fla")),
            gdn_gated_output_norm_fusion=bool(getattr(self.config, "gdn_gated_output_norm_fusion", False)),
            gdn_graph_safe=self.gdn_graph_safe,
            total_steps=self.total_steps,
            measure_window=[self.measure_start, self.measure_end],
        )
        for k in ("sequence_parallel", "bf16", "hidden_size", "mtp_num_layers", "recompute_granularity", "delay_wgrad_compute"):
            actual[k] = getattr(self.config, k)

        required = dict(
            world_size=4,
            data_parallel_size=1,
            tensor_model_parallel_size=4,
            pipeline_model_parallel_size=1,
            context_parallel_size=1,
            global_batch_size=self.ga,
            micro_batch_size=1,
            ga=self.ga,
            bf16=True,
            sequence_parallel=False,
            hidden_size=4096,
            mtp_num_layers=1,
            recompute_granularity=expect_recompute,
            vision_recompute_granularity=expect_vis_recompute,
            delay_wgrad_compute=False,
            seq_length=self.manifest["sequence_length"],
            dataset_seq_length=self.manifest["sequence_length"],
            checkpoint="/data/checkpoints/Qwen3.5-9B",
        )
        if self.rank == 0:
            save(self.out / "resolved_config.json", actual)
        check(
            all(actual[k] == v for k, v in required.items()),
            f"frozen configuration mismatch: {actual} vs required {required}",
        )
        require_rank_agreement((self.manifest["pack_sha256"], actual))
        if self.mode == "baseline" and not self.skip_isolation:
            from megatron.core.transformer.multi_token_prediction import MTPLossLoggingHelper

            with (
                torch.no_grad(),
                torch.random.fork_rng(devices=[torch.cuda.current_device()]),
                patch.object(MTPLossLoggingHelper, "tracker", {}),
            ):
                with observe_input(self.model, self.path, self.manifest, self.raw) as rec:
                    vlm_step.forward_step(state, iter([fresh_batch(self.raw)]), self.model)
                save(
                    self.out / f"preflight-rank-{self.rank}.json",
                    dict(rec, step=0, scope="model_forward_only_before_optimizer"),
                )
            run_isolation(os.environ["SIMAI_ISOLATION_DIR"], self.out, state, self.model)

    def _install_light_collectives(self, stack, step_colls, phase_ref):
        names = ("allreduce", "_allgather_base", "allgather", "_reduce_scatter_base", "reduce_scatter", "broadcast", "reduce")
        perf = time.perf_counter_ns
        getcpu = _LIBC.sched_getcpu
        seq_box = [0]
        for method in names:
            original = getattr(dist.ProcessGroup, method)

            @wraps(original)
            def invoke(group, *args, _fn=original, _m=method, **kwargs):
                seq_box[0] += 1
                s_id = seq_box[0]
                ph = phase_ref[0]
                cpu = int(getcpu())
                t0 = perf()
                ret = _fn(group, *args, **kwargs)
                t1 = perf()
                step_colls.append((s_id, ph, _m, t0, t1, cpu))
                return ret

            stack.enter_context(patch.object(dist.ProcessGroup, method, invoke))

    def _maybe_install_split_bwd_hook(self, stack, outputs, step: int) -> None:
        """Causal test C2: pin ONLY pt_autograd_<rank> to remote NUMA CPUs on first backward."""
        if self.rank != self.split_bwd_rank or self.split_bwd_applied or not self.split_bwd_cpus:
            return
        gfn = next((t.grad_fn for t in tensor_list(outputs) if t.grad_fn is not None), None)
        nodes_to_hook = []
        cur = gfn
        for _ in range(12):
            if cur is None:
                break
            nodes_to_hook.append(cur)
            nxt = [n for n, _ in cur.next_functions if n is not None]
            cur = nxt[0] if nxt else None
        cpus = _parse_cpu_spec(self.split_bwd_cpus)

        def _pin_ag_once(grads, _cpus=cpus):
            if not self.split_bwd_applied:
                tid = int(_LIBC.syscall(_SYS_GETTID))
                try:
                    comm = Path(f"/proc/self/task/{tid}/comm").read_text().strip()
                except OSError:
                    comm = ""
                if "pt_autograd" in comm:
                    os.sched_setaffinity(0, _cpus)
                    self.split_bwd_applied = True
                    self.split_bwd_info = {"tid": tid, "comm": comm, "cpus": self.split_bwd_cpus, "step": step}
            return None

        for nd in nodes_to_hook:
            stack.callback(nd.register_prehook(_pin_ag_once).remove)

    def run_step(self, fn, step, *args, **kwargs):
        self.calls = 0
        m_start, m_end = self.measure_start, self.measure_end
        active = (self.mode == "shape" and step == m_start) or (self.mode == "timing" and m_start <= step <= m_end)
        trace = Trace(self.mode, self.rank, step, self.manifest["pack_sha256"], self.pg) if active else None
        clean_nvtx = self.mode in ("nsys_clean", "nsys_sym") and m_start <= step <= m_end
        sym_nsys = self.mode == "nsys_sym"
        light_on = self.mode == "light_ts"
        light_coll_on = self.mode == "light_ts" and m_start <= step <= m_end and not self.is_full_iter_cg

        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        edges = []
        phase_ref = ["other"]
        ts_rec = {"step": step, "rank": self.rank, "ga": self.ga, "microbatches": []}
        step_colls = []
        perf = time.perf_counter_ns

        with ExitStack() as s:
            if trace:
                if self.mode == "timing":
                    if step == m_start:
                        dist.barrier(device_ids=[torch.cuda.current_device()])
                    if self.rank != 0:
                        s.enter_context(torch.autograd.profiler.emit_nvtx())
                s.enter_context(trace.enclosing("step"))
                trace.add_model(s, self.model, self.roles)
                install_collective_capture(s, trace)
                for owner, attr, role in ((self.config, "finalize_model_grads_func", "finalize"), (self.opt, "step", "optimizer")):
                    original = getattr(owner, attr)

                    @wraps(original)
                    def stage(*a, _fn=original, _role=role, **kw):
                        with trace.external(_role, _role):
                            return _fn(*a, **kw)

                    s.enter_context(patch.object(owner, attr, stage))
            elif clean_nvtx and step == m_start:
                dist.barrier(device_ids=[torch.cuda.current_device()])
                if sym_nsys:
                    if self.rank == 0:
                        torch.cuda.check_error(torch.cuda.cudart().cudaProfilerStart())
                    dist.barrier(device_ids=[torch.cuda.current_device()])

            if light_coll_on:
                self._install_light_collectives(s, step_colls, phase_ref)

            orig_fw, orig_bw = schedules.forward_step, schedules.backward_step
            fb = fwd = None
            fw_idx = [0]
            bw_idx = [0]
            cur_mb_ts = [None]

            @wraps(orig_fw)
            def fw(*a, **kw):
                nonlocal fb, fwd
                mb = fw_idx[0]
                fw_idx[0] += 1
                if mb == 0:
                    check(not edges, "multiple F/B windows per optimizer update")
                    torch.cuda.synchronize()
                    if self.pre_fb_barrier:
                        dist.barrier(device_ids=[torch.cuda.current_device()])
                    if trace:
                        fb = trace.enclosing("fb")
                    elif clean_nvtx:
                        fb = torch.cuda.nvtx.range(f"SIMAI_CLEAN step={step} rank={self.rank} kind=fb")
                    else:
                        fb = nullcontext()
                    fb.__enter__()
                    if light_on:
                        ts_rec["fb_start_ns"] = perf()
                    start.record()
                    edges.append("start")
                phase_ref[0] = "fwd" if self.ga == 1 else f"mb{mb}_fwd"
                if trace:
                    fwd = trace.phase_scope("fwd")
                elif clean_nvtx:
                    tag = (
                        f"SIMAI_CLEAN step={step} rank={self.rank} kind=fwd"
                        if self.ga == 1
                        else f"SIMAI_CLEAN step={step} rank={self.rank} mb={mb} kind=fwd"
                    )
                    fwd = torch.cuda.nvtx.range(tag)
                else:
                    fwd = nullcontext()
                fwd.__enter__()
                if light_on:
                    t_now = perf()
                    cur_mb_ts[0] = {"mb": mb, "fwd_start_ns": t_now}
                    if mb == 0:
                        ts_rec["fwd_start_ns"] = t_now
                return orig_fw(*a, **kw)

            @wraps(orig_bw)
            def bw(*a, **kw):
                nonlocal fb, fwd
                mb = bw_idx[0]
                bw_idx[0] += 1
                check(edges == ["start"] and mb == fw_idx[0] - 1, f"backward mismatch: mb={mb}, fw_idx={fw_idx[0]}")
                if light_on:
                    t_fe = perf()
                    cur_mb_ts[0]["fwd_end_ns"] = t_fe
                    if mb == 0:
                        ts_rec["fwd_end_ns"] = t_fe
                fwd.__exit__(None, None, None)
                fwd = None
                phase_ref[0] = "joint_bwd" if self.ga == 1 else f"mb{mb}_joint_bwd"
                out_t = a[1] if len(a) > 1 else kw["output_tensor"]
                with ExitStack() as sb:
                    if trace:
                        sb.enter_context(trace.phase_scope("joint_bwd"))
                        trace.backward_graph(sb, out_t)
                    elif clean_nvtx:
                        tag = (
                            f"SIMAI_CLEAN step={step} rank={self.rank} kind=joint_bwd"
                            if self.ga == 1
                            else f"SIMAI_CLEAN step={step} rank={self.rank} mb={mb} kind=joint_bwd"
                        )
                        sb.enter_context(torch.cuda.nvtx.range(tag))
                    self._maybe_install_split_bwd_hook(sb, out_t, step)
                    if light_on:
                        t_bs = perf()
                        cur_mb_ts[0]["bwd_start_ns"] = t_bs
                        if mb == 0:
                            ts_rec["bwd_start_ns"] = t_bs
                    res_bw = orig_bw(*a, **kw)
                    if light_on:
                        t_be = perf()
                        cur_mb_ts[0]["bwd_end_ns"] = t_be
                        ts_rec["microbatches"].append(cur_mb_ts[0])
                        cur_mb_ts[0] = None
                        if mb == self.ga - 1:
                            ts_rec["bwd_end_ns"] = t_be
                phase_ref[0] = "other"
                if mb == self.ga - 1:
                    torch.cuda.synchronize()
                    if light_on:
                        ts_rec["fb_end_ns"] = perf()
                    end.record()
                    edges.append("end")
                    fb.__exit__(None, None, None)
                    fb = None
                return res_bw

            s.enter_context(patch.object(schedules, "forward_step", fw))
            s.enter_context(patch.object(schedules, "backward_step", bw))
            try:
                result = fn(*args, **kwargs)
            finally:
                if fwd is not None:
                    fwd.__exit__(None, None, None)
                if fb is not None:
                    fb.__exit__(None, None, None)

        if ((trace and self.mode == "timing") or clean_nvtx) and step == m_end:
            dist.barrier(device_ids=[torch.cuda.current_device()])
            if sym_nsys:
                if self.rank == 0:
                    torch.cuda.check_error(torch.cuda.cudart().cudaProfilerStop())
                dist.barrier(device_ids=[torch.cuda.current_device()])

        check(
            edges == ["start", "end"] and self.calls == self.ga,
            f"unexpected F/B window: edges={edges}, calls={self.calls}, ga={self.ga}",
        )
        step_loss = _extract_losses(result[0]) if isinstance(result, (tuple, list)) and len(result) > 0 else {}
        self.step_losses[str(step)] = step_loss
        self.step_mem[str(step)] = {
            "max_alloc_mib": round(torch.cuda.max_memory_allocated() / (1024**2), 1),
            "max_res_mib": round(torch.cuda.max_memory_reserved() / (1024**2), 1),
            "cur_alloc_mib": round(torch.cuda.memory_allocated() / (1024**2), 1),
        }
        self.events.append((step, start, end, bool(result[1]), step_loss))

        if step >= max(1, m_start - 1) and self.mode in ("baseline", "light_ts", "nsys_clean", "nsys_sym"):
            self.thread_snaps[str(step)] = _snapshot_threads()
        if light_on:
            self.light_steps.append(ts_rec)
        if light_coll_on:
            self.light_colls[str(step)] = step_colls

        if step == self.total_steps:
            torch.cuda.synchronize()
            with (self.out / f"timing-rank-{self.rank}.jsonl").open("w") as file:
                for i, st, en, skipped, losses in self.events:
                    file.write(
                        json.dumps(
                            dict(
                                step=i,
                                rank=self.rank,
                                ga=self.ga,
                                fb_ms=st.elapsed_time(en),
                                skipped=skipped,
                                losses=losses,
                                includes_get_batch=True,
                                includes_finalize=False,
                                pack_sha256=self.manifest["pack_sha256"],
                            )
                        )
                        + "\n"
                    )
            telem = {
                "rank": self.rank,
                "ga": self.ga,
                "seq_length": self.manifest["sequence_length"],
                "frozen_step_file": __file__,
                "mode": self.mode,
                "numa_mode": os.environ.get("SIMAI_NUMA_MODE", "unset"),
                "applied_binding": os.environ.get("SIMAI_APPLIED_BINDING", ""),
                "numa_memory_policy_initial": self.numa_memory_policy,
                "numa_memory_policy": memory_policy_record(),
                "collective_capture": capture_coverage(self.is_any_cg, self.mode),
                "split_bwd_info": self.split_bwd_info,
                "pre_fb_barrier": self.pre_fb_barrier,
                "gdn_graph_safe": self.gdn_graph_safe_summary,
                "total_steps": self.total_steps,
                "measure_window": [m_start, m_end],
                "step_losses": self.step_losses,
                "step_mem": self.step_mem,
                "thread_snapshots": self.thread_snaps,
                "numa_maps_final": _snapshot_numa_maps(),
            }
            if light_on:
                telem["light_steps"] = self.light_steps
                telem["light_colls"] = self.light_colls
            save(self.out / f"telemetry-rank-{self.rank}.json", telem)
        return result


def instrument_train_step(fn, state, models, optimizer, pg):
    run = state._simai_measurement = FrozenRun(state, models, optimizer, pg)

    @wraps(fn)
    def measured(*a, **kw):
        return run.run_step(fn, state.train_state.step + 1, *a, **kw)

    return measured


forward_step.instrument_train_step = instrument_train_step
