#!/usr/bin/env python3
"""CPU integration runner: public replay CLI + real Analytical binaries.

Requires a built table-capable bundle and a NEW --output directory. Uses SimAI's
shared, frozen real 14-key fixture and assertions; never fabricates simulator
output. --legacy-analytical-bundle additionally checks unsupported-flag failure.
Run test_replay_orchestration.py for isolated dual-backend/cache edge cases.
"""
import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analytical-bundle", type=Path, required=True)
    parser.add_argument("--legacy-analytical-bundle", type=Path)
    parser.add_argument("--train-sim-root", type=Path, default=REPO_ROOT.parent,
                        help="Parent of SimAI/, containing its shared tools/test_assets fixtures")
    parser.add_argument("--output", type=Path, required=True, help="New directory for all smoke evidence")
    args = parser.parse_args()
    root = args.train_sim_root.resolve(strict=True)
    bundle = args.analytical_bundle.resolve(strict=True)
    legacy = args.legacy_analytical_bundle.resolve(strict=True) if args.legacy_analytical_bundle else None
    sys.path.insert(0, str(root / "SimAI/tools"))
    import comm_latency_test_support as support

    require = support.require
    support.measured_fixture()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    sources = output / "sources"
    sources.mkdir()
    table = sources / "latency.csv"
    shutil.copyfile(support.FIXTURE_DIR / "latency.csv", table)
    shutil.copyfile(support.FIXTURE_DIR / "provenance.json", sources / "manifest.json")
    env = dict(os.environ, TRAIN_SIM_ROOT=str(root), CUDA_VISIBLE_DEVICES="")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(REPO_ROOT), env.get("PYTHONPATH", ""))))
    invocations = []

    def new_replay(name):
        directory = output / name
        directory.mkdir()
        shutil.copyfile(support.FIXTURE_DIR / "workload.txt", directory / "workload.txt")
        return directory

    def invoke(label, directory, *, latency_table=None, backends="analytical", selected_bundle=bundle, extra=()):
        cmd = [sys.executable, "-m", "simai_measure.profile_workload_gen", "replay",
               "--replay-dir", str(directory), "--backends", backends,
               "--analytical-bundle", str(selected_bundle), "--workers", "1"]
        if latency_table is not None:
            cmd += ["--comm-latency-table", str(latency_table)]
        cmd += list(extra)
        (output / f"{label}-command.txt").write_text(shlex.join(cmd) + "\n")
        with (output / f"{label}-cli.log").open("w") as log:
            proc = subprocess.run(cmd, cwd=REPO_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=60)
        invocations.append(dict(label=label, command=cmd, returncode=proc.returncode))
        (output / "invocations.json").write_text(json.dumps({
            "environment": {key: env[key] for key in ("TRAIN_SIM_ROOT", "PYTHONPATH", "CUDA_VISIBLE_DEVICES")},
            "invocations": invocations,
        }, indent=2) + "\n")
        return proc

    def records(directory):
        exit_record = json.loads((directory / "analytical-exit.json").read_text())
        archive = Path(exit_record["archived_at"])
        meta = json.loads((archive / "metadata.json").read_text())
        return exit_record, archive, meta

    measured = new_replay("measured")
    proc = invoke("measured", measured, latency_table=table)
    require(proc.returncode == 0, "public measured replay failed; see measured-cli.log")
    exit_record, archive, meta = records(measured)
    require(exit_record["returncode"] == 0 and meta["status"] == "complete", "measured run was not complete")
    result = support.assert_measured_smoke((archive / "sim.log").read_text(), archive / "results/case-EndToEnd.csv")
    require(meta["mode"] == "measured-table", "wrong archived mode")
    require(meta["identity"] == exit_record["identity"], "exit and archive identities differ")
    require(meta["executable_sha256"] == support.sha256(bundle / "bin/SimAI_analytical"), "binary digest mismatch")
    require(meta["workload_sha256"] == support.sha256(measured / "workload.txt"), "workload digest mismatch")
    require(meta["comm_latency_table"]["sha256"] == support.TABLE_SHA256, "table digest mismatch")
    require(support.sha256(archive / meta["comm_latency_table"]["archived_path"]) == support.TABLE_SHA256,
            "actual measured table was not archived")
    require((archive / "comm-latency-manifest.json").read_bytes() == (sources / "manifest.json").read_bytes(),
            "measurement provenance was not archived")
    command = meta["commands"][0]
    local_table = Path(command[command.index("--comm-latency-table") + 1])
    require(local_table != table and str(local_table) == meta["comm_latency_table"]["local_path"],
            "backend did not consume the staged local table")
    require(not local_table.exists() and not Path(command[0]).exists(), "temporary runtime was not cleaned")
    require(shlex.split((archive / "command.txt").read_text()) == command, "full executed command was not archived")
    for name, digest in meta["files_sha256"].items():
        require(support.sha256(archive / name) == digest, f"archived artifact digest mismatch: {name}")

    # A new process must recognize identical input contents and leave the original
    # executed command/evidence untouched (the command contains a unique tmpdir).
    previous_meta = (archive / "metadata.json").read_bytes()
    previous_exit = (measured / "analytical-exit.json").read_bytes()
    proc = invoke("identical-reuse", measured, latency_table=table)
    require(proc.returncode == 0, "identical replay could not reuse complete results")
    require((archive / "metadata.json").read_bytes() == previous_meta, "identical replay unexpectedly ran again")
    require((measured / "analytical-exit.json").read_bytes() == previous_exit, "reuse rewrote successful status")

    original_table = table.read_bytes()
    lines = original_table.decode().splitlines()
    last = lines[-1].split(",")
    last[-1] = str(int(last[-1]) + 1)
    lines[-1] = ",".join(last)
    table.write_text("\n".join(lines) + "\n")
    proc = invoke("changed-table", measured, latency_table=table, extra=("--no-skip",))
    require(proc.returncode != 0, "changed table reused or overwrote successful history")
    require("new replay directory" in (output / "changed-table-cli.log").read_text(), "missing new-output requirement")
    require((archive / "metadata.json").read_bytes() == previous_meta, "changed identity overwrote historical evidence")
    require((measured / "analytical-exit.json").read_bytes() == previous_exit, "changed identity overwrote historical status")
    table.write_bytes(original_table)

    formula = new_replay("formula")
    proc = invoke("formula", formula)
    require(proc.returncode == 0, "public no-table formula replay failed")
    formula_exit, formula_archive, formula_meta = records(formula)
    require(formula_exit["returncode"] == 0 and formula_meta["mode"] == "formula", "no-table mode changed")
    require("--comm-latency-table" not in formula_meta["commands"][0], "formula replay passed a table")
    require("[comm-latency-mode] source=formula" in (formula_archive / "sim.log").read_text(), "formula startup not audited")
    support.parse_report((formula_archive / "results/case-EndToEnd.csv").read_text())

    bad_inputs = output / "bad-inputs"
    bad_inputs.mkdir()
    invalid_table = bad_inputs / "invalid.csv"
    invalid_table.write_text("not,the,required,CSV,header\n")
    late_table = bad_inputs / "late-missing-key.csv"
    late_table.write_bytes(b"\n".join(original_table.splitlines()[:-1]) + b"\n")

    def backend_failure(label, latency_table, selected_bundle=bundle):
        directory = new_replay(label)
        proc = invoke(label, directory, latency_table=latency_table, selected_bundle=selected_bundle)
        require(proc.returncode != 0, f"{label}: CLI returned partial success")
        failed_exit, failed_archive, failed_meta = records(directory)
        require(failed_exit["returncode"] != 0 and failed_exit["backend_returncode"] != 0,
                f"{label}: backend failure was not propagated")
        require(failed_meta["status"] == "failed", f"{label}: archived status falsely reports completion")
        require(len(failed_meta["commands"]) == 1 and "--comm-latency-table" in failed_meta["commands"][0],
                f"{label}: attempted fallback or omitted table")
        require((failed_archive / "comm-latency.csv").read_bytes() == latency_table.read_bytes(),
                f"{label}: failed-run table was not retained")
        return failed_archive

    backend_failure("invalid-csv", invalid_table)
    late_archive = backend_failure("late-missing-key", late_table)
    late_audit = support.parse_audit((late_archive / "sim.log").read_text())
    require(0 < len(late_audit) < result["audit_records"], "missing key did not exercise a late runtime failure")
    require((late_archive / "results/case-EndToEnd.csv").is_file(), "late-failure partial CSV was not retained")

    missing = new_replay("missing-file")
    proc = invoke("missing-file", missing, latency_table=bad_inputs / "does-not-exist.csv")
    require(proc.returncode != 0 and not (missing / "analytical-exit.json").exists(), "missing table was accepted")
    ns3 = new_replay("ns3-only-rejected")
    proc = invoke("ns3-only-rejected", ns3, latency_table=table, backends="ns3")
    require(proc.returncode != 0 and "requires the analytical backend" in (output / "ns3-only-rejected-cli.log").read_text(),
            "ns3-only table option was silently ignored")
    require(not (ns3 / "ns3-exit.json").exists(), "ns3-only request unexpectedly launched a backend")
    if legacy is not None:
        backend_failure("unsupported-old-backend", table, selected_bundle=legacy)

    summary = dict(
        status="passed", real_measured_smoke=result, binary_sha256=meta["executable_sha256"],
        assertions=["archived-staged-inputs", "identical-reuse", "changed-identity-protected", "formula-no-table",
                    "invalid-csv", "late-missing-key-partial-output", "missing-file", "ns3-only-rejected"],
        legacy_backend_checked=legacy is not None,
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
