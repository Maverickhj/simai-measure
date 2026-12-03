"""GA folding and dual-backend (Analytical / optimized ns-3) replay runner.

Uses persisted frozen assets under train_sim/{builds/simai, assets/topos} by default,
copies relocatable ns-3 binaries+libs to local /tmp before execution (zero NAS reads),
and supports atomic archival with optional CPFS fallback.
"""
import concurrent.futures as cf
import csv
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import time

T1_SHA256 = "812c14b5fc8532fb2891fc5cfd70d55368fd53191a4f079697fe6722df56d43a"
HEADER = (
    "HYBRID_TRANSFORMER_FWD_IN_BCKWD model_parallel_NPU_group: 4 ep: 1 pp: 1 "
    "vpp: 1 ga: 1 all_gpus: 4 checkpoints: 0 checkpoint_initiates: 0"
)
DEFAULT_ANALYTICAL_NV_GIBPS = 50.16639223735704


def default_workspace_root() -> Path:
    """Resolve train_sim root inside container (/opt/train_sim) or on host."""
    env_root = os.environ.get("TRAIN_SIM_ROOT", "").strip()
    if env_root:
        return Path(env_root)
    if Path("/opt/train_sim/builds/simai").exists():
        return Path("/opt/train_sim")
    # simai-measure/simai_measure/profile_workload_gen/replay.py -> parents[3] == train_sim
    return Path(__file__).resolve().parents[3]


def default_builds_root() -> Path:
    if Path("/opt/simai-builds/simai").exists():
        return Path("/opt/simai-builds/simai")
    return default_workspace_root() / "builds" / "simai"


def default_ns3_bundle() -> Path:
    return default_builds_root() / "simai-ns3-1028f6e-v2.30-optimized-mtp"


def default_analytical_bundle() -> Path:
    return default_builds_root() / "simai-analytical-1028f6e-frozen"


def default_topology() -> Path:
    return default_workspace_root() / "assets" / "topos" / "T1-l20y-4gpu-4plane.topo"


def default_simai_conf() -> Path:
    return default_workspace_root() / "assets" / "topos" / "SimAI-l20y-t1.conf"


def default_astra_dir() -> Path:
    return default_workspace_root() / "SimAI" / "astra-sim-alibabacloud"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def dump_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def load_rows(w: Path) -> list[list[str]]:
    lines = w.read_text(encoding="utf-8").splitlines()
    if len(lines) < 3 or lines[0].split() != HEADER.split() or int(lines[1]) != len(lines) - 2:
        raise ValueError(f"{w}: expected TP4/EP1/PP1/VPP1/GA1/4 GPUs header and exact workload row count")
    rows = [line.split() for line in lines[2:]]
    for i, row in enumerate(rows):
        if len(row) != 12:
            raise ValueError(f"{w}: expected 12 columns on row {i}")
    return rows


def make_folded(src_dir: Path, dst_dir: Path, ga: int, case: str = "") -> Path:
    """Fold a single-microbatch encoded profile dir into an explicit GA-repeated blocking-FWD workload."""
    if ga <= 0:
        raise ValueError(f"ga must be positive, got {ga}")
    rep = json.loads((src_dir / "representability.json").read_text(encoding="utf-8"))
    orig = load_rows(src_dir / "workload.txt")
    if not rep.get("generated"):
        raise ValueError(f"{src_dir}/representability.json: workload not marked generated")
    if sha(src_dir / "workload.txt") != rep["encoded_sha256"]["workload"]:
        raise ValueError(f"{src_dir}/workload.txt SHA256 mismatch vs representability.json")

    with (src_dir / "rows.csv").open(encoding="utf-8") as f:
        rows_meta = list(csv.DictReader(f))
    if len(rows_meta) != len(orig):
        raise ValueError(f"{src_dir}: rows.csv length {len(rows_meta)} != workload rows {len(orig)}")

    for i, (row, meta) in enumerate(zip(orig, rows_meta)):
        if int(meta["row_index"]) != i or row[0] != meta["name"] or row[1] != "-1" or row[-1] != "0":
            raise ValueError(f"{src_dir}: row {i} metadata mismatch")
        for slot, j in [("fwd", 2), ("ig", 5), ("wg", 8)]:
            expected = [meta["compute_ns"], meta["op"], meta["effective_bytes"]] if meta["slot"] == slot else ["0", "NONE", "0"]
            if row[j : j + 3] != expected:
                raise ValueError(f"{src_dir}: row {i} slot {slot} mismatch: {row[j:j+3]} != {expected}")
        if meta["op"] != "NONE":
            if meta["group"] != "TP" or meta["slot"] not in ("fwd", "ig") or int(meta["effective_bytes"]) < 4096:
                raise ValueError(f"{src_dir}: unsupported collective on row {i}: {meta}")

    source_order = sorted(
        rows_meta,
        key=lambda r: (r["slot"] != "fwd", (1 if r["slot"] == "fwd" else -1) * int(r["row_index"]), r["slot"] == "wg"),
    )
    n_colls = sum(1 for r in rows_meta if r["op"] != "NONE")
    if [int(r["collective_seq"]) for r in source_order if r["collective_seq"]] != list(range(1, n_colls + 1)):
        raise ValueError(f"{src_dir}: collective sequence mismatch after execution-order lowering")

    dst_dir.mkdir(parents=True, exist_ok=True)
    wl = dst_dir / "workload.txt"
    if not wl.exists():
        with wl.open("x", encoding="utf-8") as f:
            f.write(f"{HEADER}\n{len(orig) * ga}\n")
            for mb in range(1, ga + 1):
                for r in source_order:
                    f.write(f"mb{mb}_{r['name']} -1 {r['compute_ns']} {r['op']} {r['effective_bytes']} 0 NONE 0 0 NONE 0 0\n")
        sources = {
            str(p): sha(p)
            for p in (src_dir / "rows.csv", src_dir / "representability.json", src_dir / "workload.txt", src_dir / "capture.json")
        }
        dump_json(
            dst_dir / "input.json",
            dict(
                case=case or src_dir.name,
                mode="folded",
                source=rep.get("diagnostic_selected") or rep.get("selected"),
                source_sha256=sources,
                pack_sha256=json.loads((src_dir / "capture.json").read_text(encoding="utf-8"))["pack_sha256"],
                workload_sha256=sha(wl),
                physical_ga=ga,
                backend_ga=1,
                orig_rows=len(orig),
                rows=len(orig) * ga,
                orig_collectives=n_colls,
                collectives=n_colls * ga,
                compute_ns=sum(int(r["compute_ns"]) for r in rows_meta) * ga,
                mb_row_name="mb{one_based_mb}_{source_row_name}",
                phase="original FWD ASC, (IG/WG) DESC; active slot lowered to blocking FWD; source WG has no communication",
            ),
        )
    return dst_dir


def make_native(src_dir: Path, dst_dir: Path, case: str = "") -> Path:
    """Copy a GA=1 native-slot encoded workload for 0.000 us folding equivalence checks."""
    rep = json.loads((src_dir / "representability.json").read_text(encoding="utf-8"))
    orig = load_rows(src_dir / "workload.txt")
    with (src_dir / "rows.csv").open(encoding="utf-8") as f:
        rows_meta = list(csv.DictReader(f))
    n_colls = sum(1 for r in rows_meta if r["op"] != "NONE")

    dst_dir.mkdir(parents=True, exist_ok=True)
    wl = dst_dir / "workload.txt"
    if not wl.exists():
        shutil.copyfile(src_dir / "workload.txt", wl)
        sources = {
            str(p): sha(p)
            for p in (src_dir / "rows.csv", src_dir / "representability.json", src_dir / "workload.txt", src_dir / "capture.json")
        }
        dump_json(
            dst_dir / "input.json",
            dict(
                case=case or src_dir.name,
                mode="native",
                source=rep.get("diagnostic_selected") or rep.get("selected"),
                source_sha256=sources,
                pack_sha256=json.loads((src_dir / "capture.json").read_text(encoding="utf-8"))["pack_sha256"],
                workload_sha256=sha(wl),
                physical_ga=1,
                backend_ga=1,
                orig_rows=len(orig),
                rows=len(orig),
                orig_collectives=n_colls,
                collectives=n_colls,
                compute_ns=sum(int(r["compute_ns"]) for r in rows_meta),
            ),
        )
    return dst_dir


def _save_ns3_config(out: Path, conf_template: Path, flow_file: Path | None = None, trace_file: Path | None = None):
    custom = {"FLOW_FILE": flow_file, "TRACE_FILE": trace_file}
    refs, lines = {}, []
    for line in conf_template.read_text(encoding="utf-8").splitlines():
        words = line.split()
        if words and words[0] in custom:
            key, orig = words[0], words[1]
            source = custom[key] or Path(orig)
            dest = out / Path(orig).name
            if custom[key] or source.exists():
                shutil.copyfile(source, dest)
                provenance = str(source.resolve())
            else:
                dest.write_text("0\n", encoding="utf-8")
                provenance = f"explicit zero count; template input absent: {orig}"
            tokens = dest.read_text(encoding="utf-8").split()
            if not tokens or int(tokens[0]) < 0 or (key == "TRACE_FILE" and int(tokens[0]) != len(tokens) - 1):
                raise ValueError(f"invalid {key} input: {dest}")
            refs[key] = dict(source=provenance, path=str(dest), sha256=sha(dest), count=int(tokens[0]))
            line = f"{key} {dest}"
        elif words and words[0].endswith(("_OUTPUT_FILE", "_MON_FILE")):
            key, orig = words[0], words[1]
            line = f"{key} {out / Path(orig).name}"
        lines.append(line)
    if set(refs.keys()) != set(custom.keys()):
        raise ValueError(f"missing FLOW_FILE/TRACE_FILE entries in {conf_template}")
    dest = out / "SimAI.conf"
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dest, refs


def _verify_completed_csv(csv_file: Path, rows: list[list[str]], is_ns3: bool) -> None:
    with csv_file.open(newline="", encoding="utf-8") as f:
        it = csv.reader(f)
        next(r for r in it if r and r[0] == "layer_name")
        for row in rows:
            r = next(it)
            if r[0] != row[0]:
                raise ValueError(f"{csv_file}: got {r[0]!r}, expected {row[0]!r}")
        tail = next(it, None)
        if (is_ns3 and (not tail or tail[0] != "SUM")) or (not is_ns3 and tail):
            raise ValueError(f"{csv_file}: unexpected footer: {tail}")


def _archive_dir(stage_out: Path, dst_main: Path, dst_fallback: Path | None = None) -> tuple[str, bool]:
    try:
        shutil.copytree(stage_out, dst_main, symlinks=True)
        return str(dst_main), True
    except OSError as e:
        if dst_fallback is None:
            raise
        print(f"WARN: primary archive failed for {dst_main} ({e}); falling back to {dst_fallback}", flush=True)
        if dst_main.exists():
            shutil.rmtree(dst_main, ignore_errors=True)
        dst_fallback.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(stage_out, dst_fallback, symlinks=True)
        dst_main.mkdir(parents=True, exist_ok=True)
        for rel in ["metadata.json", "ncclFlowModel_EndToEnd.csv", "results/case-EndToEnd.csv", "SimAI.conf", "T1.topo"]:
            sf = stage_out / rel
            if sf.is_file():
                tf = dst_main / rel
                tf.parent.mkdir(parents=True, exist_ok=True)
                try:
                    shutil.copyfile(sf, tf)
                except OSError:
                    pass
        try:
            (dst_main / "CPFS_FALLBACK.txt").write_text(f"full_archive={dst_fallback}\n", encoding="utf-8")
        except OSError:
            pass
        return str(dst_fallback), False


def run_backend(
    backend: str,
    replay_dir: Path,
    *,
    ns3_bundle: Path | None = None,
    analytical_bundle: Path | None = None,
    topology: Path | None = None,
    conf_template: Path | None = None,
    astra_dir: Path | None = None,
    nv_gibps: float = DEFAULT_ANALYTICAL_NV_GIBPS,
    threads: int = 1,
    trace_schedule: bool = True,
    send_lat_ns: int | None = None,
    expected_topo_sha256: str | None = None,
    cpfs_fallback_dir: Path | None = None,
    skip_if_complete: bool = True,
) -> dict:
    """Run one Analytical or ns-3 replay in local /tmp overlay and archive into replay_dir/<backend>."""
    if backend not in ("analytical", "ns3"):
        raise ValueError(f"backend must be 'analytical' or 'ns3', got {backend!r}")
    is_ns3 = backend == "ns3"
    exit_file = replay_dir / f"{backend}-exit.json"
    if skip_if_complete and exit_file.exists():
        ex = json.loads(exit_file.read_text(encoding="utf-8"))
        if ex.get("returncode") == 0:
            return ex

    workload = (replay_dir / "workload.txt").resolve(strict=True)
    rows = load_rows(workload)
    start_t = time.monotonic()

    stage = Path(tempfile.mkdtemp(prefix=f"simai-{backend}-"))
    local_rt = stage / "rt"
    out = stage / "out"
    out.mkdir(parents=True, exist_ok=True)
    try:
        # Copy relocatable bundle into local /tmp to avoid NAS dynamic library reads
        bundle = (ns3_bundle or default_ns3_bundle()) if is_ns3 else (analytical_bundle or default_analytical_bundle())
        bundle = bundle.resolve(strict=True)
        shutil.copytree(bundle / "bin", local_rt / "bin")
        if (bundle / "lib").is_dir():
            shutil.copytree(bundle / "lib", local_rt / "lib")

        exe_name = "SimAI_simulator" if is_ns3 else "SimAI_analytical"
        exe = local_rt / "bin" / exe_name
        orig_exe = bundle / "bin" / exe_name
        if not exe.is_file():
            raise FileNotFoundError(f"Missing backend binary: {orig_exe}")

        local_wl = stage / "workload.txt"
        shutil.copyfile(workload, local_wl)

        env = {k: v for k, v in os.environ.items() if not k.startswith(("AS_", "SIMAI_", "NCCL_"))}
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["AS_LOG_NAME"] = str(out / "simccl.log")

        meta: dict = dict(
            backend=backend,
            bundle=str(bundle),
            executable=str(orig_exe),
            executable_sha256=sha(orig_exe),
            workload=str(workload),
            workload_sha256=sha(workload),
            commands=[],
        )

        if is_ns3:
            topo_src = (topology or default_topology()).resolve(strict=True)
            topo_sha = sha(topo_src)
            if expected_topo_sha256 and topo_sha != expected_topo_sha256:
                raise ValueError(f"topology SHA256 mismatch: {topo_sha} != {expected_topo_sha256}")
            local_topo = out / "T1.topo"
            shutil.copyfile(topo_src, local_topo)
            conf_tpl = (conf_template or default_simai_conf()).resolve(strict=True)
            conf, refs = _save_ns3_config(out, conf_tpl)
            meta.update(
                topology=str(topo_src),
                topology_sha256=topo_sha,
                config_inputs=refs,
                ns3_threads=threads,
            )
            env["SIMAI_DUMP_DETAILED_FLOWS"] = "1"
            if send_lat_ns is not None:
                env["AS_SEND_LAT"] = str(send_lat_ns)
            if trace_schedule:
                env["AS_TRACE_FLOW_SCHEDULE"] = "1"
            sim_cmd = [str(exe), "-t", str(threads), "-w", str(local_wl), "-n", str(local_topo), "-c", str(conf)]
            result_csv = out / "ncclFlowModel_EndToEnd.csv"
        else:
            astra = (astra_dir or default_astra_dir()).resolve(strict=True)
            (out / "results").mkdir()
            (out / "astra-sim-alibabacloud").symlink_to(astra, target_is_directory=True)
            meta.update(
                nv_gibps=nv_gibps,
                ratios_sha256={p.name: sha(p) for p in (astra / "inputs/ratio").glob("*.csv")},
            )
            sim_cmd = [
                str(exe),
                "-w",
                str(local_wl),
                "-g",
                "4",
                "-g_p_s",
                "4",
                "-nv",
                str(nv_gibps),
                "-nic",
                "50",
                "-n_p_s",
                "1",
                "-r",
                "case-",
            ]
            result_csv = out / "results" / "case-EndToEnd.csv"

        meta["commands"].append(sim_cmd)
        meta["environment"] = {
            k: v
            for k, v in env.items()
            if k.startswith(("AS_", "LD_", "SIMAI_")) or k in ("PATH", "LC_ALL", "LANG", "OMP_NUM_THREADS")
        }
        (replay_dir / f"{backend}-command.txt").write_text(shlex.join(sim_cmd) + "\n", encoding="utf-8")

        with (out / "sim.log").open("w", encoding="utf-8") as logf:
            proc = subprocess.run(sim_cmd, cwd=out, env=env, stdout=logf, stderr=subprocess.STDOUT)

        if proc.returncode == 0:
            _verify_completed_csv(result_csv, rows, is_ns3)
            if is_ns3 and any(row[j] != "NONE" for row in rows for j in (3, 6, 9)):
                flows = out / "ncclFlowModel_detailed_flows.csv"
                if not flows.is_file() or flows.stat().st_size == 0:
                    raise ValueError(f"{flows}: missing collective details")
            meta["status"] = "complete"
        else:
            meta["status"] = "failed"
            meta["returncode"] = proc.returncode

        meta["files_sha256"] = {str(p.relative_to(out)): sha(p) for p in out.rglob("*") if p.is_file()}
        dump_json(out / "metadata.json", meta)

        dst_main = replay_dir / backend
        if dst_main.exists():
            shutil.rmtree(dst_main)
        archived_at, nas_ok = _archive_dir(out, dst_main, cpfs_fallback_dir)
        elapsed = round(time.monotonic() - start_t, 2)
        exit_rec = dict(
            returncode=proc.returncode,
            elapsed_s=elapsed,
            archived_at=archived_at,
            nas_ok=nas_ok,
        )
        dump_json(exit_file, exit_rec)
        if proc.returncode != 0:
            raise RuntimeError(f"{replay_dir}/{backend} failed rc={proc.returncode}")
        return exit_rec
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def replay_batch(jobs: list[tuple[str, Path]], workers: int = 8, **kwargs) -> dict[str, dict]:
    """Execute a list of (backend, replay_dir) jobs concurrently."""
    out: dict[str, dict] = {}
    errors: list[str] = []
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(run_backend, b, d, **kwargs): (b, d) for b, d in jobs}
        for fut in cf.as_completed(futs):
            b, d = futs[fut]
            key = f"{d}:{b}"
            try:
                out[key] = fut.result()
            except Exception as e:
                errors.append(f"{key}: {e}")
    if errors:
        raise RuntimeError("Replay batch errors:\n" + "\n".join(errors))
    return out
