#!/usr/bin/env python3
"""Generic SimAI Analytical & ns-3 replay integrity checker (B4).

Verifies:
  - Backend EndToEnd CSV layer order, compute ns conservation, and positive comm slots
  - sim.log pass count, stream injected == finished parity, and per-GPU TX/RX byte conservation
  - Non-overlapping FIFO 4-tuple lifetime matching across detailed_flows -> sim.log -> fct.txt
    (handles 16-bit source port wrap reuse in large-GA / multi-node ns-3 simulations)
  - Optional 0.000 us parity check between GA=1 native-slot and GA=1 blocking-FWD folded control runs
"""
import argparse
from collections import Counter, defaultdict, deque
import csv
import json
from pathlib import Path
import re

from .replay import T1_SHA256, load_rows, sha

REPORT = {"analytical": "results/case-EndToEnd.csv", "ns3": "ncclFlowModel_EndToEnd.csv"}
OP_ID = {"REDUCESCATTER": 1, "ALLGATHER": 2, "ALLREDUCE": 3, "ALLTOALL": 4}


def resolve_raw(replay_dir: Path, backend: str) -> Path:
    raw = replay_dir / backend
    fb = raw / "CPFS_FALLBACK.txt"
    if fb.is_file():
        for line in fb.read_text(encoding="utf-8").splitlines():
            if line.startswith("full_archive="):
                p = Path(line.split("=", 1)[1].strip())
                if not p.exists() and str(p).startswith("/cpfs_out/"):
                    p = Path("/malaysia-nativemm2-cpfs/jingshao.hyf") / str(p)[len("/cpfs_out/") :]
                return p
    return raw


def read_backend_csv(p: Path, rows: list[list[str]], is_ns3: bool, is_native: bool) -> dict:
    with p.open(encoding="utf-8") as f:
        reader = csv.reader(f, skipinitialspace=True)
        hdr = next(reader)
        summary = dict(zip(hdr, next(reader)))
        hdr = next(reader)
        total_us = float(summary["Total time"])
        tol = 0.000001 if is_ns3 else 0.500001
        comm = 0
        comp = 0
        comm_us_sum = 0.0
        for expected, out in zip(rows, (next(reader) for _ in rows)):
            row = dict(zip(hdr, out))
            if row["layer_name"] != expected[0]:
                raise AssertionError(f"{p}: layer mismatch {row['layer_name']!r} != {expected[0]!r}")
            if not is_native:
                if abs(float(row["fwd compute"]) - int(expected[2]) / 1000.0) > tol:
                    raise AssertionError(f"{p}: fwd compute mismatch on {expected[0]}")
                if not all(float(row[k]) == 0 for k in ["wg compute", "ig compute", "wg total comm", "ig total comm"]):
                    raise AssertionError(f"{p}: non-zero ig/wg slot in folded mode on {expected[0]}")
                if (float(row["fwd total comm"]) > 0) != (expected[3] != "NONE"):
                    raise AssertionError(f"{p}: fwd comm sign mismatch on {expected[0]}")
                comm += expected[3] != "NONE"
                comp += int(expected[2])
                comm_us_sum += float(row["fwd total comm"])
            else:
                row_comp = int(expected[2]) + int(expected[5]) + int(expected[8])
                comp += row_comp
                for j, ck in [(3, "fwd total comm"), (6, "ig total comm"), (9, "wg total comm")]:
                    if expected[j] != "NONE":
                        comm += 1
                        if float(row[ck]) <= 0:
                            raise AssertionError(f"{p}: expected positive {ck} on {expected[0]}")
                        comm_us_sum += float(row[ck])
        tail = list(reader)
        if is_ns3:
            if not (len(tail) == 2 and tail[0][0] == "SUM"):
                raise AssertionError(f"{p}: missing SUM footer")
            footer = dict(zip(tail[1][::2], tail[1][1::2]))
            total_us = float(footer["total time"])
            if abs(comp / 1000.0 - float(footer["total comp"])) >= 0.001:
                raise AssertionError(f"{p}: total comp footer mismatch")
        else:
            if tail or abs(comp / 1000.0 - float(summary["total comp"].split()[0])) >= 2.0:
                raise AssertionError(f"{p}: analytical summary/footer mismatch")
    return dict(
        total_ms=total_us / 1000.0,
        comp_ms=comp / 1e6,
        comm_ms=comm_us_sum / 1000.0,
        ordered_layer_rows=len(rows),
        positive_comm_rows=comm,
        compute_ns=comp,
        result_sha256=sha(p),
    )


def check_traffic(
    raw: Path,
    rows: list[list[str]],
    is_native: bool,
    completed_tick: int,
    reported_tx: dict[int, int],
    reported_rx: dict[int, int],
    world_size: int = 4,
) -> dict:
    """Validate 1-to-1 flow modeling, scheduling, and non-overlapping FIFO 4-tuple FCT completion."""
    groups: list[str] = []
    group_lookup: dict[str, int] = {}
    if not is_native:
        for i, row in enumerate(rows):
            if row[3] != "NONE":
                k = f"TP_0_{i}_0_{OP_ID[row[3]]}_{row[4]}"
                group_lookup[k] = len(groups)
                groups.append(k)
    else:
        for i, row in enumerate(rows):
            if row[3] != "NONE":
                k = f"TP_0_{i}_0_{OP_ID[row[3]]}_{row[4]}"
                group_lookup[k] = len(groups)
                groups.append(k)
        for i in range(len(rows) - 1, -1, -1):
            row = rows[i]
            if row[6] != "NONE":
                k = f"TP_0_{i}_2_{OP_ID[row[6]]}_{row[7]}"
                group_lookup[k] = len(groups)
                groups.append(k)
            if row[9] != "NONE":
                k = f"TP_0_{i}_1_{OP_ID[row[9]]}_{row[10]}"
                group_lookup[k] = len(groups)
                groups.append(k)

    full_mask = (1 << world_size) - 1
    model: dict[int, tuple[int, int, int, int]] = {}
    sent: Counter = Counter()
    recvd: Counter = Counter()
    actual: list[str] = []
    prev = None
    txmask = [0] * len(groups)
    rxmask = [0] * len(groups)

    with (raw / "ncclFlowModel_detailed_flows.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            k = r["collective"]
            g = group_lookup[k]
            fid = int(r["flow_id"])
            src = int(r["src"])
            dst = int(r["dest"])
            n = int(r["flow_size"])
            if not (k == groups[g] and int(r["op"]) == int(k.split("_")[4]) and int(r["data_size"]) == int(k.split("_")[5])):
                raise AssertionError(f"collective signature mismatch for flow_id={fid}: {k}")
            if fid in model:
                raise AssertionError(f"duplicate flow_id={fid}")
            if prev != g:
                actual.append(k)
                prev = g
            if not (0 <= src < world_size and 0 <= dst < world_size and n > 0):
                raise AssertionError(f"invalid endpoints/size for flow_id={fid}: {(src, dst, n)}")
            txmask[g] |= 1 << src
            rxmask[g] |= 1 << dst
            model[fid] = (src, dst, n, g)
            sent[src] += n
            recvd[dst] += n

    if actual != groups or set(txmask) != {full_mask} or set(rxmask) != {full_mask}:
        raise AssertionError("collective issue order or endpoint participation mask mismatch")
    if dict(sent) != reported_tx or dict(recvd) != reported_rx:
        raise AssertionError("per-rank sent/received byte totals mismatch sim.log")
    n_flows = len(model)
    if set(model) != set(range(n_flows)):
        raise AssertionError("flow_id set is not contiguous 0..n_flows-1")

    scheduled: dict[tuple[int, int, int, int], list[tuple[int, int, int]]] = defaultdict(list)
    by_group_start: list[int | None] = [None] * len(groups)
    by_group_end: list[int] = [-1] * len(groups)
    seen: set[int] = set()
    pattern = re.compile(r"flow_schedule id=(\d+) sip=(\w+) dip=(\w+) sport=(\d+) dport=(\d+) ns=(\d+)")
    with (raw / "sim.log").open(encoding="utf-8") as f:
        for line in f:
            for fid_s, a, b, sp, dp, ns_s in pattern.findall(line):
                fid = int(fid_s)
                when = int(ns_s)
                src, dst, n, g = model[fid]
                if fid in seen or int(a, 16) != 0x0B000001 + (src << 8) or int(b, 16) != 0x0B000001 + (dst << 8):
                    raise AssertionError(f"flow_schedule mismatch for flow_id={fid}")
                seen.add(fid)
                tup = (src, dst, int(sp), int(dp))
                scheduled[tup].append((when, n, g))
                if by_group_start[g] is None or when < by_group_start[g]:
                    by_group_start[g] = when

    if len(seen) != n_flows or not all(a < b for a, b in zip(by_group_start, by_group_start[1:])):
        raise AssertionError("scheduled flow count or monotonic collective start order failed")

    q = {k: deque(sorted(v)) for k, v in scheduled.items()}
    reused = sum(len(v) - 1 for v in q.values())
    end_by_tuple: dict[tuple[int, int, int, int], int] = {}
    count = 0
    with (raw / "llama_hpn7_fct.txt").open(encoding="utf-8") as f:
        for line in f:
            a, b, sp, dp, sz, start_s, dur_s, _ = line.split()
            tup = ((int(a, 16) >> 8) & 65535, (int(b, 16) >> 8) & 65535, int(sp), int(dp))
            when, n, g = q[tup].popleft()
            start = int(start_s)
            end = start + int(dur_s)
            if not (int(sz) == n and end > start >= when >= end_by_tuple.get(tup, -1)):
                raise AssertionError(f"FIFO lifetime violation on 4-tuple {tup}: sz={sz}/{n}, start={start}, when={when}")
            end_by_tuple[tup] = end
            by_group_end[g] = max(by_group_end[g], end)
            count += 1

    if count != n_flows or any(v for v in q.values()) or max(by_group_end) > completed_tick:
        raise AssertionError(f"FCT completion mismatch: count={count}/{n_flows}")

    return dict(
        collective_issue_order_matches=True,
        modeled_collectives=len(groups),
        modeled_flows=n_flows,
        scheduled_unique_ids=len(seen),
        matched_fct_records=count,
        reused_four_tuple_instances=reused,
        distinct_four_tuples=len(q),
        sent_bytes_by_rank=dict(sent),
        received_bytes_by_rank=dict(recvd),
        one_to_one_completion=True,
    )


def check_one(
    replay_dir: Path,
    backend: str,
    *,
    expected_topo_sha256: str | None = T1_SHA256,
    expected_nv_gibps: float | None = None,
    world_size: int = 4,
) -> dict:
    """Run full integrity check on one replay_dir/<backend>."""
    inp = json.loads((replay_dir / "input.json").read_text(encoding="utf-8"))
    is_native = inp["mode"] == "native"
    rows = load_rows(replay_dir / "workload.txt")
    if len(rows) != inp["rows"]:
        raise AssertionError(f"{replay_dir}: workload row count {len(rows)} != input.json {inp['rows']}")

    raw = resolve_raw(replay_dir, backend)
    is_ns3 = backend == "ns3"
    meta = json.loads((raw / "metadata.json").read_text(encoding="utf-8"))
    exit_path = replay_dir / f"{backend}-exit.json"
    ex = json.loads(exit_path.read_text(encoding="utf-8")) if exit_path.exists() else {"returncode": 0}

    if meta.get("status") != "complete" or ex.get("returncode") != 0:
        raise AssertionError(f"{replay_dir}/{backend}: incomplete status={meta.get('status')} rc={ex.get('returncode')}")
    if meta["workload_sha256"] != inp["workload_sha256"] or meta["workload_sha256"] != sha(replay_dir / "workload.txt"):
        raise AssertionError(f"{replay_dir}/{backend}: workload SHA256 mismatch")

    if is_ns3 and expected_topo_sha256:
        if meta.get("topology_sha256") != expected_topo_sha256 or sha(raw / "T1.topo") != expected_topo_sha256:
            raise AssertionError(f"{replay_dir}/{backend}: topology SHA256 mismatch")
    if not is_ns3 and expected_nv_gibps is not None:
        if abs(float(meta["nv_gibps"]) - expected_nv_gibps) > 1e-9:
            raise AssertionError(f"{replay_dir}/{backend}: nv_gibps {meta['nv_gibps']} != {expected_nv_gibps}")

    stats = read_backend_csv(raw / REPORT[backend], rows, is_ns3, is_native)
    if stats["ordered_layer_rows"] != inp["rows"] or stats["positive_comm_rows"] != inp["collectives"] or stats["compute_ns"] != inp["compute_ns"]:
        raise AssertionError(f"{replay_dir}/{backend}: row/collective/compute_ns conservation mismatch")

    typ, passes, end, issued, finished = [], [], [], [], []
    tx: dict[int, int] = {}
    rx: dict[int, int] = {}
    with (raw / "sim.log").open(encoding="utf-8") as f:
        for line in f:
            if "num passes: " in line:
                typ += re.findall(r"num passes: (\d+) ,lines: (\d+) compute scale: (\d+) ,comm scale: (\d+)", line)
            if " finished at time: " in line:
                passes += re.findall(r"pass: (\d+) finished at time: (\d+)", line)
                end += re.findall(r"all passes finished at time: (\d+)", line)
            if "Total streams " in line:
                issued += re.findall(r"Total streams injected: (\d+)", line)
                finished += re.findall(r"Total streams finished: (\d+)", line)
            for prefix, dest in [("All data sent from node ", tx), ("All data received by node ", rx)]:
                if prefix in line:
                    for a, b in re.findall(prefix + r"(\d+) is (\d+)", line):
                        dest[int(a)] = int(b)

    if typ != [("1", str(len(rows)), "1", "1")] or len(passes) != 1 or len(end) != 1 or passes[0][0] != "0":
        raise AssertionError(f"{replay_dir}/{backend}: unexpected sim.log pass summary {typ}, {passes}, {end}")

    if is_ns3:
        if issued != finished or issued != [str(inp["collectives"])]:
            raise AssertionError(f"{replay_dir}/ns3: stream count mismatch issued={issued} finished={finished} expected={inp['collectives']}")
        if abs(int(end[0]) - round(stats["total_ms"] * 1e6)) > 1:
            raise AssertionError(f"{replay_dir}/ns3: end tick {end[0]} != EndToEnd total_ms {stats['total_ms']}")
        stats["streams_injected"] = int(issued[0])
        stats["streams_finished"] = int(finished[0])
        stats["flow_check"] = check_traffic(raw, rows, is_native, int(end[0]), tx, rx, world_size=world_size)

    stats["elapsed_s"] = ex.get("elapsed_s")
    stats["nas_ok"] = ex.get("nas_ok", True)
    return stats


def check_control_pair(
    native_dir: Path,
    folded_dir: Path,
    backends: tuple[str, ...] = ("analytical", "ns3"),
    tol_us: float = 1e-6,
    **kwargs,
) -> dict:
    """Verify GA=1 native vs GA=1 folded match within tol_us (default 0.000 us)."""
    out: dict = {"native": {}, "folded": {}, "delta_us": {}}
    for b in backends:
        r_nat = check_one(native_dir, b, **kwargs)
        r_fld = check_one(folded_dir, b, **kwargs)
        delta_us = abs(r_fld["total_ms"] - r_nat["total_ms"]) * 1000.0
        if delta_us > tol_us:
            raise AssertionError(f"native vs folded mismatch on {b}: delta={delta_us:.6f} us > {tol_us} us")
        out["native"][b] = r_nat
        out["folded"][b] = r_fld
        out["delta_us"][b] = round(delta_us, 6)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="simai-check-ns3", description="Verify SimAI Analytical & ns-3 replay integrity")
    ap.add_argument("--replay-dir", type=Path, required=True, help="Directory containing workload.txt, input.json, and backend outputs")
    ap.add_argument("--backends", default="analytical,ns3", help="Comma-separated backends to check (analytical,ns3)")
    ap.add_argument("--control-native-dir", type=Path, default=None, help="Optional GA=1 native replay dir for 0.000 us parity check")
    ap.add_argument("--no-topo-sha-check", action="store_true", help="Skip frozen T1 topology SHA256 assertion")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON report path")
    args = ap.parse_args(argv)

    backends = tuple(x.strip() for x in args.backends.split(",") if x.strip())
    topo_sha = None if args.no_topo_sha_check else T1_SHA256

    if args.control_native_dir is not None:
        res = check_control_pair(args.control_native_dir, args.replay_dir, backends=backends, expected_topo_sha256=topo_sha)
        for b in backends:
            st = res["folded"][b]
            extra = f", flows={st['flow_check']['modeled_flows']}, wrap={st['flow_check']['reused_four_tuple_instances']}" if b == "ns3" else ""
            print(f"PASS control [{b}] total={st['total_ms']:.3f}ms comp={st['comp_ms']:.3f}ms Δ={res['delta_us'][b]:.3f}µs{extra}")
    else:
        res = {}
        for b in backends:
            st = check_one(args.replay_dir, b, expected_topo_sha256=topo_sha)
            res[b] = st
            extra = f", flows={st['flow_check']['modeled_flows']}, wrap={st['flow_check']['reused_four_tuple_instances']}" if b == "ns3" else ""
            print(f"PASS [{b}] total={st['total_ms']:.3f}ms comp={st['comp_ms']:.3f}ms comm={st['comm_ms']:.3f}ms{extra}")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
