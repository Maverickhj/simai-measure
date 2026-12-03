#!/usr/bin/env bash
# Invoke inside the container AFTER backend clock/AR gates pass, before training.
set -euo pipefail
: "${RUN:?absolute run directory}"
root=/opt/train_sim
cd "$root"
dir=$RUN/calibration
mkdir -p "$dir"
py=/opt/venv/bin/python
sim=("$py" simai_measure/run_sim.py --run "$RUN")
NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,GRAPH,TUNING NCCL_DEBUG_FILE="$dir/nccl.%h.%p" OMP_NUM_THREADS=1 "$py" -m torch.distributed.run --standalone --nproc_per_node=4 simai_measure/bench_nvlink.py --out "$dir" >"$dir/bench.log" 2>&1
"$py" simai_measure/calibrate.py "$dir" prepare
nv=$("$py" -c 'import json,sys;print(json.load(open(sys.argv[1]))["analytical_nv_GiBps"])' "$dir/bench.json")
# Aggregate of 8 x 26.562 GB/s physical links ~1700 Gbit/s per GPU.
# Predeclare three efficiencies; choose on 8/64 MiB only.
lock=()
for link in 850 1275 1700; do
    dest="$dir/fit-ns3-$link"
    "${sim[@]}" --workload "$dir/fit.txt" --ns3-dir "$dest" --link-gbps "$link"
    lock+=(--candidate "$link" "$dest/ncclFlowModel_EndToEnd.csv")
done
"$py" simai_measure/calibrate.py "$dir" lock "${lock[@]}"
link=$("$py" -c 'import json,sys;print(json.load(open(sys.argv[1]))["ns3_link_Gbps"])' "$dir/locked.json")
"${sim[@]}" --workload "$dir/holdout.txt" --analytical-dir "$dir/holdout-analytical" --nv-gibps "$nv" --ns3-dir "$dir/holdout-ns3" --link-gbps "$link"
"$py" simai_measure/calibrate.py "$dir" score --analytical "$dir/holdout-analytical/results/case-EndToEnd.csv" --ns3 "$dir/holdout-ns3/ncclFlowModel_EndToEnd.csv"
