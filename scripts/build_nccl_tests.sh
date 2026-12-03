#!/usr/bin/env bash
# Build the verified native timing contract without touching shared source/venv.
set -euo pipefail
if (( $# != 2 )); then
  echo 'usage: bash build_nccl_tests.sh nccl-tests-v2.17.9.tar.gz NEW_OUTPUT_DIR' >&2
  exit 2
fi
archive=$(realpath "$1")
out=$(realpath -m "$2")
expected=b7d92d1108a96fb5b3674e451a7894505ce1437c1debf54653d419250fe9cc40
printf '%s  %s\n' "$expected" "$archive" | sha256sum --check --status
mkdir "$out"
work=$(mktemp -d /tmp/simai-nccl-tests.XXXXXX)
trap 'rm -rf -- "$work"' EXIT
export CUDA_VISIBLE_DEVICES=''
tar xf "$archive" -C "$work"
mpi_home=${MPI_HOME:-/usr/local/mpi}
gencode=${NVCC_GENCODE:--gencode=arch=compute_80,code=[sm_80,compute_80] -gencode=arch=compute_90,code=sm_90}
cmd=(make -C "$work/nccl-tests-2.17.9/src" -j3 MPI=1 "MPI_HOME=$mpi_home" VERBOSE=1
     "NVCC_GENCODE=$gencode" "BUILDDIR=$work/bin" "$work/bin/all_reduce_perf" "$work/bin/all_gather_perf")
printf '%q ' "${cmd[@]}" > "$out/build-command.txt"
printf '\n' >> "$out/build-command.txt"
"${cmd[@]}" > "$out/build.log" 2>&1
cp "$work/bin/all_reduce_perf" "$work/bin/all_gather_perf" "$out/"
"${SIMAI_PYTHON_BIN:-python3}" - "$archive" "$out" <<'PY'
import hashlib
import json
from pathlib import Path
import sys
archive, out = map(Path, sys.argv[1:])
def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()
manifest = {'version': '2.17.9', 'source_archive': str(archive),
            'source_sha256': sha(archive), 'binaries': {name: sha(out / name) for name in ('all_reduce_perf', 'all_gather_perf')},
            'build_command': (out / 'build-command.txt').read_text(), 'build_log_sha256': sha(out / 'build.log')}
with (out / 'nccl-tests.json').open('x') as f:
    json.dump(manifest, f, indent=2)
    f.write('\n')
PY
