#!/usr/bin/env python3
"""Generic parser for symmetric zero-emit_nvtx CUPTI SQLite traces (nsys_sym / nsys_clean).

Supports single-file parsing (--sqlite) or batch parsing via a JSON manifest (--manifest).
Computes per-step and median GPU Busy %, Idle ms, CUDA Graph counts/launches/duration,
eager compute/NCCL counts/duration, and D2H/H2D copy counts.
"""
import argparse
import json
from pathlib import Path
import re
import sqlite3
import statistics


def union_ns(intervals: list[tuple[int, int]]) -> int:
    if not intervals:
        return 0
    intervals = sorted(intervals)
    tot = 0
    cs, ce = intervals[0]
    for s, e in intervals[1:]:
        if s <= ce:
            if e > ce:
                ce = e
        else:
            tot += ce - cs
            cs, ce = s, e
    tot += ce - cs
    return tot


def parse_step_range(spec: str | None) -> list[int] | None:
    if not spec:
        return None
    if ".." in spec:
        lo, hi = map(int, spec.split("..", 1))
        return list(range(lo, hi + 1))
    if "-" in spec and "," not in spec:
        lo, hi = map(int, spec.split("-", 1))
        return list(range(lo, hi + 1))
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = map(int, part.split("-", 1))
            out.extend(range(lo, hi + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def parse_sqlite(
    db_path: Path,
    steps: list[int] | None = None,
    world_size: int = 4,
    meta: dict | None = None,
) -> dict:
    """Parse one nsys_sym/nsys_clean timeline.sqlite into aggregated mechanism metrics."""
    con = sqlite3.connect(str(db_path))
    cur = con.cursor()
    try:
        str_map = dict(cur.execute("SELECT id, value FROM StringIds").fetchall())
        nccl_ids = {i for i, v in str_map.items() if "nccl" in v.lower()}
        glaunch_ids = {i for i, v in str_map.items() if "cudaGraphLaunch" in v}

        pat = re.compile(r"SIMAI_CLEAN step=(\d+) rank=(\d+) kind=fb$")
        fb_wins: dict[tuple[int, int], tuple[int, int, int]] = {}
        for text, s, e, gtid in cur.execute(
            "SELECT text, start, end, globalTid FROM NVTX_EVENTS WHERE text LIKE 'SIMAI_CLEAN % kind=fb'"
        ):
            m = pat.match(text)
            if m:
                step, rank = int(m.group(1)), int(m.group(2))
                pid = gtid >> 24
                fb_wins[(rank, step)] = (s, e, pid)

        if not fb_wins:
            raise ValueError(f"No SIMAI_CLEAN kind=fb NVTX windows found in {db_path}")

        def load_by_pid(query: str) -> dict[int, list]:
            by_pid: dict[int, list] = {}
            for row in cur.execute(query):
                pid = row[0] >> 24
                by_pid.setdefault(pid, []).append(row[1:])
            return by_pid

        kernels = load_by_pid("SELECT globalPid, start, end, shortName, graphId FROM CUPTI_ACTIVITY_KIND_KERNEL")
        graphs = load_by_pid("SELECT globalPid, start, end, graphId FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE")
        memcpys = load_by_pid("SELECT globalPid, start, end, copyKind, bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY")
        runtimes: dict[int, list[tuple[int, int]]] = {}
        if glaunch_ids:
            id_list = ",".join(str(x) for x in glaunch_ids)
            for gtid, s, e in cur.execute(
                f"SELECT globalTid, start, end FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE nameId IN ({id_list})"
            ):
                pid = gtid >> 24
                runtimes.setdefault(pid, []).append((s, e))
    finally:
        con.close()

    avail_steps = sorted({st for (_r, st) in fb_wins})
    target_steps = steps if steps is not None else avail_steps

    per_step = []
    for step in target_steps:
        step_ranks = []
        for rank in range(world_size):
            if (rank, step) not in fb_wins:
                continue
            fs, fe, pid = fb_wins[(rank, step)]
            fb_ns = fe - fs
            ks = [k for k in kernels.get(pid, []) if k[1] > fs and k[0] < fe]
            gs = [g for g in graphs.get(pid, []) if g[1] > fs and g[0] < fe]
            ms = [m for m in memcpys.get(pid, []) if m[1] > fs and m[0] < fe]
            rts = [r for r in runtimes.get(pid, []) if fs <= r[0] <= fe]

            all_gpu = []
            eager_comp_sum = 0
            eager_nccl_sum = 0
            eager_nccl_cnt = 0
            eager_comp_cnt = 0
            for ks_s, ks_e, sname, _gid in ks:
                a, b = max(ks_s, fs), min(ks_e, fe)
                all_gpu.append((a, b))
                if sname in nccl_ids:
                    eager_nccl_sum += b - a
                    eager_nccl_cnt += 1
                else:
                    eager_comp_sum += b - a
                    eager_comp_cnt += 1

            graph_sum = 0
            for gs_s, gs_e, _gid in gs:
                a, b = max(gs_s, fs), min(gs_e, fe)
                all_gpu.append((a, b))
                graph_sum += b - a

            busy_ns = union_ns(all_gpu)
            d2h_cnt = sum(1 for m in ms if m[2] == 2)
            d2h_bytes = sum(m[3] for m in ms if m[2] == 2)
            h2d_cnt = sum(1 for m in ms if m[2] == 1)

            step_ranks.append(
                {
                    "rank": rank,
                    "fb_ms": fb_ns / 1e6,
                    "busy_pct": busy_ns / fb_ns * 100.0,
                    "busy_ms": busy_ns / 1e6,
                    "idle_ms": (fb_ns - busy_ns) / 1e6,
                    "graph_cnt": len(gs),
                    "glaunch_cnt": len(rts),
                    "graph_ms": graph_sum / 1e6,
                    "eager_comp_cnt": eager_comp_cnt,
                    "eager_comp_ms": eager_comp_sum / 1e6,
                    "eager_nccl_cnt": eager_nccl_cnt,
                    "eager_nccl_ms": eager_nccl_sum / 1e6,
                    "d2h_cnt": d2h_cnt,
                    "d2h_bytes": d2h_bytes,
                    "h2d_cnt": h2d_cnt,
                }
            )
        if step_ranks:
            per_step.append(
                {
                    "step": step,
                    "fb_ms": statistics.median(x["fb_ms"] for x in step_ranks),
                    "busy_pct": statistics.median(x["busy_pct"] for x in step_ranks),
                    "idle_ms": statistics.median(x["idle_ms"] for x in step_ranks),
                    "graph_cnt": int(statistics.median(x["graph_cnt"] for x in step_ranks)),
                    "glaunch_cnt": int(statistics.median(x["glaunch_cnt"] for x in step_ranks)),
                    "graph_ms": statistics.median(x["graph_ms"] for x in step_ranks),
                    "eager_comp_cnt": int(statistics.median(x["eager_comp_cnt"] for x in step_ranks)),
                    "eager_comp_ms": statistics.median(x["eager_comp_ms"] for x in step_ranks),
                    "eager_nccl_cnt": int(statistics.median(x["eager_nccl_cnt"] for x in step_ranks)),
                    "eager_nccl_ms": statistics.median(x["eager_nccl_ms"] for x in step_ranks),
                    "d2h_cnt": int(statistics.median(x["d2h_cnt"] for x in step_ranks)),
                    "h2d_cnt": int(statistics.median(x["h2d_cnt"] for x in step_ranks)),
                }
            )

    if not per_step:
        raise ValueError(f"No matching steps {target_steps} found in {db_path} (available={avail_steps})")

    agg: dict = {}
    for k in per_step[0]:
        if k == "step":
            continue
        vals = [x[k] for x in per_step]
        agg[k] = round(statistics.median(vals), 3) if isinstance(vals[0], float) else int(statistics.median(vals))
    agg["sqlite"] = str(db_path)
    agg["steps"] = [x["step"] for x in per_step]
    if meta:
        agg.update(meta)
    return agg


def _print_table(rows: list[dict]) -> None:
    print(
        f"{'Label':<24} {'FB(ms)':>9} {'Busy%':>6} {'Idle':>7} {'Graphs':>6} {'GLnch':>6} "
        f"{'GrphMs':>8} {'EgCmp#':>7} {'EgCmpMs':>8} {'EgNCCL#':>7} {'EgNCCL':>7} {'D2H':>5}"
    )
    for r in rows:
        lbl = r.get("label") or r.get("case") or Path(r["sqlite"]).parent.name
        print(
            f"{lbl:<24} {r['fb_ms']:9.2f} {r['busy_pct']:5.1f}% {r['idle_ms']:7.2f} "
            f"{r['graph_cnt']:6d} {r['glaunch_cnt']:6d} {r['graph_ms']:8.2f} "
            f"{r['eager_comp_cnt']:7d} {r['eager_comp_ms']:8.2f} "
            f"{r['eager_nccl_cnt']:7d} {r['eager_nccl_ms']:7.2f} {r['d2h_cnt']:5d}"
        )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="simai-parse-nsys-sym", description="Parse symmetric CUPTI (nsys_sym) SQLite traces")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--sqlite", type=Path, help="Single timeline.sqlite path")
    group.add_argument(
        "--manifest",
        type=Path,
        help="JSON list of objects: [{'sqlite': '...', 'label': '...', 'steps': '6..10', ...}]",
    )
    ap.add_argument("--steps", default=None, help="Step range, e.g. '6..10' or '4,5,6' (default: all captured)")
    ap.add_argument("--world-size", type=int, default=4, help="Number of ranks in trace (default: 4)")
    ap.add_argument("--out", type=Path, default=None, help="Optional output JSON path")
    args = ap.parse_args(argv)

    default_steps = parse_step_range(args.steps)
    if args.sqlite is not None:
        result = parse_sqlite(args.sqlite, steps=default_steps, world_size=args.world_size)
        _print_table([result])
        payload: dict | list = result
    else:
        entries = json.loads(args.manifest.read_text(encoding="utf-8"))
        rows = []
        for entry in entries:
            db_path = Path(entry["sqlite"])
            st = parse_step_range(entry.get("steps")) if entry.get("steps") else default_steps
            ws = int(entry.get("world_size", args.world_size))
            meta = {k: v for k, v in entry.items() if k not in ("sqlite", "steps", "world_size")}
            rows.append(parse_sqlite(db_path, steps=st, world_size=ws, meta=meta))
        _print_table(rows)
        payload = rows

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
