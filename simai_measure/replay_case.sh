#!/usr/bin/env bash
# Run after collecting complete traces and independently locking network parameters.
set -euo pipefail
: "${RUN:?absolute run directory}" "${CASE:?dataset-physical_length}"
cd /opt/train_sim
out=$RUN/$CASE
replay=$out/replay
manifest=inputs/simai-qwen35/$CASE/manifest.json
py=/opt/venv/bin/python
export PYTHONPATH="/opt/train_sim${PYTHONPATH:+:$PYTHONPATH}"
"$py" -m simai_measure.parse_capture --nsys "$out/nsys/timeline.sqlite" --torch-dir "$out/torch/torch_profile" --manifest "$manifest" --out "$replay"
gen=("$py" SimAI/tools/qwen35_workload.py)
"${gen[@]}" generate --replay "$replay" --manifest "$manifest" --config "$out/nsys/resolved_config.json"
read -r nv link < <("$py" -c 'import json,sys;d=json.load(open(sys.argv[1]));print(d["analytical_nv_GiBps"],d["ns3_link_Gbps"])' "$RUN/calibration/locked.json")
for variant in compute-only comm-only workload; do
    ana="$out/analytical/$variant"; ns="$out/ns3/$variant"
    "$py" simai_measure/run_sim.py --run "$RUN" --workload "$replay/$variant.txt" --analytical-dir "$ana" --nv-gibps "$nv" --ns3-dir "$ns" --link-gbps "$link"
    if [[ $variant == compute-only ]]; then
        "${gen[@]}" check --replay "$replay" --analytical "$ana/results/case-EndToEnd.csv" --ns3 "$ns/ncclFlowModel_EndToEnd.csv"
    fi
done
"$py" -m simai_measure.compare_replay "$out"
