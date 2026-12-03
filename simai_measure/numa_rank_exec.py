#!/usr/bin/env python3
"""Dynamic rank-aware local NUMA + primary physical-core exec wrapper for torchrun --no-python.

Inspects before Python/CUDA initialization:
  1. CUDA_VISIBLE_DEVICES (or all GPUs via nvidia-smi) -> PCI bus ID -> /sys/bus/pci/devices/<bus>/numa_node
  2. /sys/devices/system/node/node<N>/cpulist + thread_siblings_list -> primary physical cores only (no SMT)
  3. Current process CPU affinity mask (respects cgroup/cpuset restrictions)

Modes controlled via SIMAI_NUMA_MODE (default: local_wide):
  - local_wide : local NUMA + all local primary physical cores (no SMT siblings) [recommended default]
  - local      : local NUMA + disjoint physical-core slice per rank on that NUMA node
  - unbound    : no CPU/NUMA binding (control A)
  - cross_r2   : r2 pinned to remote NUMA node (CPU + mem); other ranks local (causal C1)
  - split_r2   : all ranks start local; sets SIMAI_SPLIT_BWD_CPUS to remote NUMA physical cores
                 so frozen_step.py pins ONLY pt_autograd_<r> to remote NUMA (causal C2)
"""
import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import sys

SYS_SET_MEMPOLICY = 238  # Linux x86_64
MPOL_BIND = 2


def resolve_python_bin() -> str:
    env_py = os.environ.get("SIMAI_PYTHON_BIN", "").strip()
    if env_py:
        return env_py
    for candidate in ("/opt/venv-tf523/bin/python", "/opt/venv/bin/python"):
        if os.path.exists(candidate):
            return candidate
    return sys.executable


def parse_cpu_range(spec: str) -> list[int]:
    cpus: list[int] = []
    for part in spec.strip().split(","):
        if not part:
            continue
        if "-" in part:
            lo, hi = map(int, part.split("-", 1))
            cpus.extend(range(lo, hi + 1))
        else:
            cpus.append(int(part))
    return cpus


def format_cpu_list(cpus: list[int]) -> str:
    if not cpus:
        return ""
    s = sorted(set(cpus))
    ranges = []
    start = prev = s[0]
    for c in s[1:]:
        if c == prev + 1:
            prev = c
        else:
            ranges.append(f"{start}-{prev}" if start != prev else str(start))
            start = prev = c
    ranges.append(f"{start}-{prev}" if start != prev else str(start))
    return ",".join(ranges)


def discover_numa_physical_cores() -> dict[int, list[int]]:
    """Return {numa_node: sorted list of allowed primary physical CPU IDs (excluding SMT siblings)}."""
    allowed = os.sched_getaffinity(0)
    node_cores: dict[int, list[int]] = {}
    node_root = Path("/sys/devices/system/node")
    for nd in sorted(node_root.glob("node[0-9]*"), key=lambda p: int(p.name[4:])):
        nid = int(nd.name[4:])
        cpulist_file = nd / "cpulist"
        if not cpulist_file.exists():
            continue
        cpus = parse_cpu_range(cpulist_file.read_text())
        seen_groups = set()
        phys = []
        for c in sorted(cpus):
            sib_path = Path(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list")
            if sib_path.exists():
                sibs = tuple(sorted(parse_cpu_range(sib_path.read_text())))
            else:
                sibs = (c,)
            if sibs in seen_groups:
                continue
            seen_groups.add(sibs)
            primary = sibs[0]
            if primary in allowed:
                phys.append(primary)
        if phys:
            node_cores[nid] = sorted(phys)
    return node_cores


def query_gpu_numa_nodes(local_world_size: int) -> list[tuple[str, int]]:
    """Return list of (gpu_label, numa_node) for local ranks 0..local_world_size-1."""
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,pci.bus_id", "--format=csv,noheader"],
        text=True,
    )
    by_idx: dict[str, str] = {}
    by_uuid: dict[str, str] = {}
    ordered_buses: list[tuple[str, str]] = []
    for line in out.splitlines():
        if not line.strip():
            continue
        idx, uuid, bus = [x.strip() for x in line.split(",", 2)]
        by_idx[idx] = bus
        by_uuid[uuid] = bus
        ordered_buses.append((idx, bus))

    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cvd:
        selected = [tok.strip() for tok in cvd.split(",") if tok.strip()]
    else:
        selected = [idx for idx, _ in ordered_buses]

    if len(selected) < local_world_size:
        raise RuntimeError(
            f"Only {len(selected)} GPUs visible ({selected}) for LOCAL_WORLD_SIZE={local_world_size}"
        )

    result: list[tuple[str, int]] = []
    for r in range(local_world_size):
        tok = selected[r]
        bus = by_idx.get(tok) or by_uuid.get(tok)
        if bus is None:
            if r < len(ordered_buses):
                bus = ordered_buses[r][1]
            else:
                raise RuntimeError(f"Cannot resolve GPU token {tok!r} from nvidia-smi")
        bus_norm = bus.lower()
        # nvidia-smi prints 8-digit domain 00000000:xx:yy.z; sysfs uses 4-digit domain 0000:xx:yy.z
        if len(bus_norm.split(":")[0]) == 8 and bus_norm.startswith("0000"):
            bus_norm = bus_norm[4:]
        numa_file = Path(f"/sys/bus/pci/devices/{bus_norm}/numa_node")
        nid = int(numa_file.read_text().strip()) if numa_file.exists() else 0
        if nid < 0:
            nid = 0
        result.append((f"gpu{tok}@{bus_norm}", nid))
    return result


def apply_mempolicy_bind(node: int) -> None:
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    nodemask = ctypes.c_ulong(1 << node)
    rc = libc.syscall(
        ctypes.c_long(SYS_SET_MEMPOLICY),
        ctypes.c_int(MPOL_BIND),
        ctypes.byref(nodemask),
        ctypes.c_ulong(64),
    )
    if rc != 0:
        err = ctypes.get_errno()
        raise OSError(err, f"set_mempolicy(MPOL_BIND, node={node}) failed: {os.strerror(err)}")


def pick_remote_node(local_node: int, available_nodes: list[int]) -> int:
    others = [n for n in available_nodes if n != local_node]
    if not others:
        raise RuntimeError(f"No remote NUMA node available (only {available_nodes})")
    return others[0]


def compute_rank_binding(
    mode: str,
    local_rank: int,
    gpu_numas: list[tuple[str, int]],
    node_cores: dict[int, list[int]],
    cores_per_rank_env: str = "auto",
    split_rank: int = 2,
    split_cpus_env: str = "auto",
) -> dict:
    """Pure planning helper returning binding plan dict (easy to unit-test without GPU)."""
    avail_nodes = sorted(node_cores.keys())
    gpu_label, local_node = gpu_numas[local_rank]

    if mode == "unbound":
        return {
            "mode": mode,
            "gpu_label": gpu_label,
            "local_node": local_node,
            "cpus": None,
            "cpu_spec": "",
            "mem_node": None,
            "split_bwd_cpus": None,
            "binding_str": f"rank={local_rank}:gpu={gpu_label}:gpu_numa={local_node}:mode=unbound",
        }

    if mode not in ("local", "local_wide", "cross_r2", "split_r2"):
        raise ValueError(f"unsupported SIMAI_NUMA_MODE={mode!r}")

    ranks_on_same_node = [r for r, (_, nid) in enumerate(gpu_numas) if nid == local_node]
    slot_idx = ranks_on_same_node.index(local_rank)
    local_phys = node_cores[local_node]

    if cores_per_rank_env == "auto":
        slice_w = max(1, len(local_phys) // len(ranks_on_same_node))
    else:
        slice_w = min(int(cores_per_rank_env), max(1, len(local_phys) // len(ranks_on_same_node)))

    local_slice = local_phys[slot_idx * slice_w : (slot_idx + 1) * slice_w]
    split_bwd_cpus: str | None = None

    if mode == "local":
        cpus = local_slice
        mem_node = local_node
    elif mode == "local_wide":
        cpus = local_phys
        mem_node = local_node
    elif mode == "cross_r2":
        if local_rank == 2:
            remote_node = pick_remote_node(local_node, avail_nodes)
            remote_phys = node_cores[remote_node]
            remote_ranks = [r for r, (_, nid) in enumerate(gpu_numas) if nid == remote_node]
            rem_w = min(14, max(1, len(remote_phys) // max(1, len(remote_ranks) + 1)))
            start_i = len(remote_ranks) * rem_w
            cpus = remote_phys[start_i : start_i + rem_w] if start_i + rem_w <= len(remote_phys) else remote_phys[-rem_w:]
            mem_node = remote_node
        else:
            cpus = local_slice
            mem_node = local_node
    else:  # split_r2
        cpus = local_slice
        mem_node = local_node
        if local_rank == split_rank:
            if split_cpus_env in ("", "auto"):
                remote_node = pick_remote_node(local_node, avail_nodes)
                remote_phys = node_cores[remote_node]
                remote_ranks = [r for r, (_, nid) in enumerate(gpu_numas) if nid == remote_node]
                rem_w = min(14, max(1, len(remote_phys) // max(1, len(remote_ranks) + 1)))
                start_i = len(remote_ranks) * rem_w
                rem_slice = remote_phys[start_i : start_i + rem_w] if start_i + rem_w <= len(remote_phys) else remote_phys[-rem_w:]
                split_bwd_cpus = format_cpu_list(rem_slice)
            else:
                split_bwd_cpus = split_cpus_env

    cpu_spec = format_cpu_list(cpus)
    binding_str = (
        f"rank={local_rank}:gpu={gpu_label}:gpu_numa={local_node}:mode={mode}:cpus={cpu_spec}:mem={mem_node}"
        + (f":split_bwd_cpus={split_bwd_cpus}" if split_bwd_cpus else "")
    )
    return {
        "mode": mode,
        "gpu_label": gpu_label,
        "local_node": local_node,
        "cpus": cpus,
        "cpu_spec": cpu_spec,
        "mem_node": mem_node,
        "split_bwd_cpus": split_bwd_cpus,
        "binding_str": binding_str,
    }


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit("usage: numa_rank_exec.py <script.py> [args...]")
    python_bin = resolve_python_bin()
    mode = os.environ.get("SIMAI_NUMA_MODE", "local_wide")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", "4"))
    cores_per_rank_env = os.environ.get("SIMAI_CORES_PER_RANK", "auto").strip()
    split_rank = int(os.environ.get("SIMAI_SPLIT_BWD_RANK", "2"))
    split_cpus_env = os.environ.get("SIMAI_SPLIT_BWD_CPUS", "auto").strip()
    args = sys.argv[1:]

    gpu_numas = query_gpu_numa_nodes(local_world_size)
    node_cores = discover_numa_physical_cores()
    plan = compute_rank_binding(
        mode=mode,
        local_rank=local_rank,
        gpu_numas=gpu_numas,
        node_cores=node_cores,
        cores_per_rank_env=cores_per_rank_env,
        split_rank=split_rank,
        split_cpus_env=split_cpus_env,
    )

    os.environ["SIMAI_APPLIED_BINDING"] = plan["binding_str"]
    if plan["split_bwd_cpus"]:
        os.environ["SIMAI_SPLIT_BWD_CPUS"] = plan["split_bwd_cpus"]
        os.environ.setdefault("SIMAI_SPLIT_BWD_RANK", str(split_rank))

    if plan["mode"] == "unbound":
        os.execv(python_bin, [python_bin, *args])

    numactl = shutil.which("numactl")
    if numactl:
        os.execv(
            numactl,
            [numactl, f"--physcpubind={plan['cpu_spec']}", f"--membind={plan['mem_node']}", python_bin, *args],
        )

    os.sched_setaffinity(0, set(plan["cpus"]))
    apply_mempolicy_bind(plan["mem_node"])
    os.execv(python_bin, [python_bin, *args])


if __name__ == "__main__":
    main()
