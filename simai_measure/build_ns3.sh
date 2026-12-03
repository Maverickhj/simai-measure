#!/usr/bin/env bash
# Build inside the dev container. All generated objects live in a fresh local tree.
set -euo pipefail
run=$(realpath "${1:?usage: bash build_ns3.sh RUN}")
ws=$(cd "$(dirname "$0")/.." && pwd -P)
src=$ws/SimAI
rt=$run/gate/runtime
mkdir -p "$run/gate"
mkdir "$rt"
exec > >(tee "$rt/build.log") 2>&1
set -x
build=$(mktemp -d /tmp/q35-ns3.XXXXXXXX)
printf '%s\n' "$build" > "$rt/build-dir.txt"
# Snapshot the actual working sources (including the entry.h change), not an
# old compatibility checkout. Only change build parallelism/target locally.
cp -a "$src"/{scripts,astra-sim-alibabacloud,ns-3-alibabacloud,example,SimCCL} "$build/"
cp "$ws/simai_measure/ns3-build-target.patch" "$rt/"
git -C "$src" diff HEAD -- astra-sim-alibabacloud/astra-sim/network_frontend/ns3/entry.h > "$rt/entry.patch"
test -s "$rt/entry.patch"
for repo in "$src" "$src/SimCCL" "$src/ns-3-alibabacloud"; do
    git -C "$repo" rev-parse HEAD > "$rt/$(basename "$repo").revision"
done
cd "$build"
patch -p1 < "$rt/ns3-build-target.patch"
export SIMAI_NCCL_VERSION=v2.30
./scripts/build.sh -c ns3
source_bin=$(realpath -e bin/SimAI_simulator)
test -x "$source_bin"
lib_root=$(dirname "$(dirname "$source_bin")")/lib
mkdir -p "$rt"/{bin,lib}
ldd "$source_bin" > "$rt/build-ldd.txt"
! grep -F 'not found' "$rt/build-ldd.txt" || exit 1
objcopy --strip-debug "$source_bin" "$rt/bin/SimAI_simulator"
patchelf --set-rpath '$ORIGIN/../lib' "$rt/bin/SimAI_simulator"
while IFS= read -r lib; do
    dest=$rt/lib/$(basename "$lib")
    objcopy --strip-debug "$lib" "$dest"
    patchelf --set-rpath '$ORIGIN' "$dest"
done < <(awk -v p="$lib_root/" '$2=="=>" && index($3,p)==1 {print $3}' "$rt/build-ldd.txt")
cp "$ws/runs/compat-20261124-104628/analytical-results/SimAI_analytical" "$rt/bin/"
cd "$rt"
for bin in bin/*; do
    ldd "$bin" > "$(basename "$bin").ldd.txt"
    if grep -E 'not found|=> /tmp/' "$(basename "$bin").ldd.txt"; then exit 1; fi
done
file bin/* > ELF.txt
sha256sum bin/* lib/* *.patch > SHA256SUMS
