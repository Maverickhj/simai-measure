#!/usr/bin/env python3
"""Host environment hygiene and pre-measurement audit tools.

Subcommands:
  ipc       - Per-physical-core hardware IPC / frequency / SMT sibling probe via perf_event_open.
  clean-gpu - Safely terminate gpu_tensor_bench.py / gpu_burn on target GPUs without touching
              gpu_tensor_watchdog.py or unrelated GPU workloads.
"""
import argparse
import ctypes
import json
import os
from pathlib import Path
import signal
import statistics
import struct
import subprocess
import sys
import time

SYS_PERF_EVENT_OPEN = 298  # Linux x86_64
PERF_TYPE_HARDWARE = 0
PERF_COUNT_HW_CPU_CYCLES = 0
PERF_COUNT_HW_INSTRUCTIONS = 1


class PerfEventAttr(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_uint32),
        ("size", ctypes.c_uint32),
        ("config", ctypes.c_uint64),
        ("sample_period", ctypes.c_uint64),
        ("sample_type", ctypes.c_uint64),
        ("read_format", ctypes.c_uint64),
        ("flags", ctypes.c_uint64),
        ("wakeup_events", ctypes.c_uint32),
        ("bp_type", ctypes.c_uint32),
        ("bp_addr", ctypes.c_uint64),
        ("bp_len", ctypes.c_uint64),
        ("branch_sample_type", ctypes.c_uint64),
        ("sample_regs_user", ctypes.c_uint64),
        ("sample_stack_user", ctypes.c_uint32),
        ("clockid", ctypes.c_int32),
        ("sample_regs_intr", ctypes.c_uint64),
        ("aux_watermark", ctypes.c_uint32),
        ("sample_max_stack", ctypes.c_uint16),
        ("__reserved_2", ctypes.c_uint16),
    ]


def parse_cpulist(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.strip().split(","):
        if not part:
            continue
        if "-" in part:
            lo, hi = map(int, part.split("-", 1))
            out.extend(range(lo, hi + 1))
        else:
            out.append(int(part))
    return out


def discover_physical_cores() -> list[tuple[int, int, int | None]]:
    """Return sorted list of (primary_cpu, numa_node, smt_sibling_or_None)."""
    cpu_to_numa: dict[int, int] = {}
    node_root = Path("/sys/devices/system/node")
    for p in sorted(node_root.glob("node[0-9]*")):
        nid = int(p.name[4:])
        cpulist = p / "cpulist"
        if cpulist.exists():
            for c in parse_cpulist(cpulist.read_text()):
                cpu_to_numa[c] = nid

    allowed = os.sched_getaffinity(0)
    seen_groups = set()
    cores: list[tuple[int, int, int | None]] = []
    for c in sorted(cpu_to_numa):
        sib_path = Path(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list")
        if sib_path.exists():
            sibs = sorted(parse_cpulist(sib_path.read_text()))
        else:
            sibs = [c]
        key = tuple(sibs)
        if key in seen_groups:
            continue
        seen_groups.add(key)
        primary = sibs[0]
        if primary not in allowed:
            continue
        sibling = sibs[1] if len(sibs) > 1 else None
        cores.append((primary, cpu_to_numa[primary], sibling))
    return cores


def _open_hw_counter(libc, config: int) -> int:
    attr = PerfEventAttr()
    attr.type = PERF_TYPE_HARDWARE
    attr.size = ctypes.sizeof(PerfEventAttr)
    attr.config = config
    attr.flags = (1 << 5) | (1 << 6)  # exclude_kernel | exclude_hv
    fd = libc.syscall(
        ctypes.c_long(SYS_PERF_EVENT_OPEN),
        ctypes.byref(attr),
        ctypes.c_int(0),
        ctypes.c_int(-1),
        ctypes.c_int(-1),
        ctypes.c_ulong(0),
    )
    if fd < 0:
        err = ctypes.get_errno()
        raise OSError(err, f"perf_event_open(config={config}) failed: {os.strerror(err)}")
    return fd


def _read_u64(fd: int) -> int:
    return struct.unpack("Q", os.read(fd, 8))[0]


def _read_proc_stat_busy() -> dict[int, int]:
    busy: dict[int, int] = {}
    for line in Path("/proc/stat").read_text().splitlines():
        if line.startswith("cpu") and not line.startswith("cpu "):
            toks = line.split()
            cid = int(toks[0][3:])
            vals = [int(x) for x in toks[1:8]]
            busy[cid] = vals[0] + vals[1] + vals[2] + vals[5] + vals[6]
    return busy


def _read_nvcsw() -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("nonvoluntary_ctxt_switches:"):
            return int(line.split(":", 1)[1].strip())
    return 0


def _read_freq_khz(cpu: int) -> int | None:
    p = Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq")
    try:
        return int(p.read_text().strip())
    except OSError:
        return None


def _burn_alu(n: int = 350_000) -> int:
    acc = 0
    for i in range(n):
        acc = (acc * 1664525 + i + 1013904223) & 0xFFFFFFFF
    return acc


def run_ipc_probe(out_json: Path | None = None, slow_ratio: float = 1.15, iterations: int = 350_000) -> dict:
    """Run deterministic L1-resident ALU loop across all allowed physical cores."""
    cores = discover_physical_cores()
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    orig_aff = os.sched_getaffinity(0)
    fd_cyc = _open_hw_counter(libc, PERF_COUNT_HW_CPU_CYCLES)
    fd_ins = _open_hw_counter(libc, PERF_COUNT_HW_INSTRUCTIONS)
    rows = []
    try:
        _burn_alu(50_000)
        for cpu, numa, sib in cores:
            os.sched_setaffinity(0, {cpu})
            st0 = _read_proc_stat_busy()
            nv0 = _read_nvcsw()
            f0 = _read_freq_khz(cpu)
            c0 = _read_u64(fd_cyc)
            i0 = _read_u64(fd_ins)
            t0 = time.perf_counter_ns()
            _ = _burn_alu(iterations)
            t1 = time.perf_counter_ns()
            c1 = _read_u64(fd_cyc)
            i1 = _read_u64(fd_ins)
            nv1 = _read_nvcsw()
            st1 = _read_proc_stat_busy()
            dt_s = (t1 - t0) / 1e9
            dc = max(1, c1 - c0)
            di = i1 - i0
            rows.append(
                {
                    "cpu": cpu,
                    "numa": numa,
                    "smt_sibling": sib,
                    "wall_ms": round(dt_s * 1e3, 3),
                    "cycles": dc,
                    "instructions": di,
                    "ipc": round(di / dc, 3),
                    "eff_ghz": round(dc / (dt_s * 1e9), 3),
                    "scaling_cur_mhz": round(f0 / 1000.0, 1) if f0 is not None else None,
                    "nvcsw_delta": nv1 - nv0,
                    "proc_stat_sib_busy_ticks": (st1.get(sib, 0) - st0.get(sib, 0)) if sib is not None else 0,
                }
            )
    finally:
        os.close(fd_cyc)
        os.close(fd_ins)
        os.sched_setaffinity(0, orig_aff)

    med_wall = statistics.median(r["wall_ms"] for r in rows)
    med_ipc = statistics.median(r["ipc"] for r in rows)
    slow_cores = [r for r in rows if r["wall_ms"] > med_wall * slow_ratio]
    summary = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_physical_cores_probed": len(rows),
        "slow_threshold_ratio": slow_ratio,
        "median_wall_ms": round(med_wall, 3),
        "median_ipc": round(med_ipc, 3),
        "median_eff_ghz": round(statistics.median(r["eff_ghz"] for r in rows), 3),
        "n_slow_cores": len(slow_cores),
        "n_slow_cores_gt_1_15x": len([r for r in rows if r["wall_ms"] > med_wall * 1.15]),
        "slow_cores": slow_cores,
        "all_cores": rows,
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# GPU bench safe cleanup (preserves gpu_tensor_watchdog & unrelated jobs)
# ---------------------------------------------------------------------------
def query_gpu_apps() -> list[tuple[int, str, str]]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory", "--format=csv,noheader"],
        text=True,
    )
    rows: list[tuple[int, str, str]] = []
    for line in out.splitlines():
        if not line.strip():
            continue
        parts = [x.strip() for x in line.split(",")]
        if len(parts) >= 3:
            rows.append((int(parts[0]), parts[1], parts[2]))
    return rows


def gpu_index_to_uuid() -> dict[str, str]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
        text=True,
    )
    m: dict[str, str] = {}
    for line in out.splitlines():
        if not line.strip():
            continue
        idx, uuid = [x.strip() for x in line.split(",", 1)]
        m[idx] = uuid
    return m


def _read_cmdline(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", "ignore")
    except OSError:
        return ""


def is_bench_cmd(cmd: str) -> bool:
    """True only for keepalive bench processes; strictly excludes watchdog and audit scripts."""
    if not cmd or "gpu_tensor_watchdog" in cmd or "clean_gpu_bench" in cmd or "env_audit" in cmd:
        return False
    return ("gpu_tensor_bench.py" in cmd) or ("/gpu_burn " in cmd) or cmd.strip().endswith("/gpu_burn")


def clean_gpu_bench(gpus: str = "all", wait: float = 10.0) -> int:
    """Terminate gpu_tensor_bench.py / gpu_burn on target GPUs. Returns number of signaled PIDs."""
    idx2uuid = gpu_index_to_uuid()
    if gpus == "all":
        target_uuids = set(idx2uuid.values())
        kill_all_bench = True
    else:
        target_indices = [x.strip() for x in gpus.split(",") if x.strip()]
        target_uuids = {idx2uuid[i] for i in target_indices}
        kill_all_bench = len(target_uuids) == len(idx2uuid)

    me = {os.getpid(), os.getppid()}
    pids_to_kill: set[int] = set()

    for pid, uuid, _mem in query_gpu_apps():
        if uuid in target_uuids and pid not in me:
            cmd = _read_cmdline(pid)
            if is_bench_cmd(cmd):
                pids_to_kill.add(pid)
            else:
                try:
                    stat = Path(f"/proc/{pid}/stat").read_text()
                    ppid = int(stat[stat.rfind(")") + 2 :].split()[1])
                    if is_bench_cmd(_read_cmdline(ppid)):
                        pids_to_kill.add(pid)
                        pids_to_kill.add(ppid)
                except Exception:
                    pass

    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid in me:
            continue
        cmd = _read_cmdline(pid)
        if not is_bench_cmd(cmd):
            continue
        if kill_all_bench or ("--gpus" not in cmd) or any(u in cmd for u in target_uuids):
            pids_to_kill.add(pid)

    for pid in sorted(pids_to_kill):
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass

    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        remaining = [(pid, uuid, mem) for pid, uuid, mem in query_gpu_apps() if uuid in target_uuids]
        if not remaining:
            break
        time.sleep(0.5)

    still = query_gpu_apps()
    for pid, uuid, _mem in still:
        if uuid in target_uuids and pid in pids_to_kill:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
    if still:
        time.sleep(1.0)

    final_apps = [(pid, uuid, mem) for pid, uuid, mem in query_gpu_apps() if uuid in target_uuids]
    if final_apps:
        raise RuntimeError(f"target GPUs ({gpus}) still occupied: {final_apps}")
    return len(pids_to_kill)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="simai-env-audit", description="Host IPC audit and safe GPU bench cleanup")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ipc = sub.add_parser("ipc", help="Probe per-physical-core hardware IPC via perf_event_open")
    p_ipc.add_argument("--out", type=Path, default=None, help="Output JSON path")
    p_ipc.add_argument("--slow-ratio", type=float, default=1.15, help="Wall-time ratio threshold for slow cores")
    p_ipc.add_argument("--iterations", type=int, default=350_000, help="ALU loop iterations per core")
    p_ipc.add_argument("--fail-if-slow", action="store_true", help="Exit non-zero if any slow core is detected")

    p_gpu = sub.add_parser("clean-gpu", help="Safely terminate gpu_tensor_bench/gpu_burn on target GPUs")
    p_gpu.add_argument("--gpus", default="all", help="'all' or comma-separated GPU indices like '0,1,2,3'")
    p_gpu.add_argument("--wait", type=float, default=10.0, help="Seconds to wait after SIGTERM")

    args = ap.parse_args(argv)
    if args.cmd == "ipc":
        summary = run_ipc_probe(out_json=args.out, slow_ratio=args.slow_ratio, iterations=args.iterations)
        med_wall = summary["median_wall_ms"]
        print(
            f"Probed {summary['n_physical_cores_probed']} physical cores | "
            f"med_wall={med_wall:.2f}ms med_ipc={summary['median_ipc']:.3f} | "
            f"slow(>{args.slow_ratio:.2f}x)={summary['n_slow_cores']}"
        )
        for r in summary["slow_cores"]:
            print(
                f"  cpu={r['cpu']:3d} (N{r['numa']}, sib={r['smt_sibling']}) "
                f"wall={r['wall_ms']:.2f}ms ({r['wall_ms']/med_wall:.2f}x) "
                f"ipc={r['ipc']:.3f} ghz={r['eff_ghz']:.3f} nvcsw={r['nvcsw_delta']} "
                f"proc_stat_sib={r['proc_stat_sib_busy_ticks']}"
            )
        if args.fail_if_slow and summary["n_slow_cores"] > 0:
            sys.exit(2)
    elif args.cmd == "clean-gpu":
        try:
            cleared = clean_gpu_bench(gpus=args.gpus, wait=args.wait)
        except RuntimeError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            sys.exit(1)
        if cleared:
            print(f"[env_audit] cleared {cleared} bench process(es); GPUs ({args.gpus}) free", flush=True)
        else:
            print(f"[env_audit] GPUs ({args.gpus}) already free", flush=True)


if __name__ == "__main__":
    main()
