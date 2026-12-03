#!/usr/bin/env bash
# Run inside minimind, after the backend gate and GPU allocation. Existing
# rounds are immutable; archive a failed round before a deliberate recapture.
set -euo pipefail
if (( $# < 2 || $# > 3 )); then echo 'usage: bash train_case.sh /opt/train_sim/runs/RUN CASE [baseline|torch|nsys|all]' >&2; exit 2; fi
RUN=$1 CASE=$2 only=${3:-all}
ROOT=/opt/train_sim
cd /opt/Megatron-Bridge
case $CASE in gsm8k-1024|geometry3k-1024|gsm8k-4096|geometry3k-4096|gsm8k-8192|geometry3k-8192);; *) echo "invalid case: $CASE" >&2; exit 2;; esac
case $only in baseline|torch|nsys|all);; *) exit 2;; esac
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=2
export SIMAI_MEASURE_PACK="$ROOT/inputs/simai-qwen35/$CASE/pack.pt"
export SIMAI_ISOLATION_DIR="$ROOT/inputs/simai-qwen35/isolation/${CASE%-*}"
S=${CASE##*-}; OUT="$RUN/$CASE"; PY=/opt/venv/bin/python
"$PY" - "$RUN" "$S" "$CASE" "$only" <<'PY'
import json, math, re, sys
from pathlib import Path
root, size, case, only = Path(sys.argv[1]), int(sys.argv[2]), *sys.argv[3:]
def load(path):
    if not path.is_file(): sys.exit(f'missing required gate evidence: {path}')
    return json.loads(path.read_text())
def check_base(case_dir):
    base = case_dir/'baseline'
    for rank in range(4):
        for name in ('receipt', 'isolation'):
            if load(base/f'{name}-rank-{rank}.json').get('passed') is not True:
                sys.exit(f'{case_dir.name} rank {rank} {name} not passed')
        f = base/f'timing-rank-{rank}.jsonl'
        if not f.is_file(): sys.exit(f'missing baseline F/B evidence: {f}')
        rows = [json.loads(line) for line in f.read_text().splitlines()]
        if [r['step'] for r in rows] != list(range(1,10)) or not all(
            r['rank']==rank and not r['skipped'] and math.isfinite(r['fb_ms']) and r['fb_ms']>0 for r in rows
        ): sys.exit(f'invalid baseline F/B evidence: {f}')
    log = base/'train.log'
    if not log.is_file(): sys.exit(f'missing measured step times: {log}')
    return {int(k):float(v) for k,v in re.findall(r'iteration\s+(\d+)/\s*\d+\s*\|[^\n]*?elapsed time per iteration \(ms\):\s*([\d.]+)',log.read_text())}
if load(root/'gate/summary.json').get('status') != 'PASS': sys.exit('backend probes did not pass')
if size > 1024:
    if load(root/'calibration/holdout.json').get('passed') is not True: sys.exit('independent M2 holdout gate did not pass')
    for name in ('gsm8k-1024','geometry3k-1024'):
        comparison = load(root/name/'comparison.json')
        if comparison.get('passed') is False: sys.exit(f'{name} comparison failed')
        times = check_base(root/name)
        if comparison.get('case') != name or comparison.get('step_ms') != [times.get(i) for i in range(4,9)] or not all(times.get(i,0)>0 for i in range(4,9)):
            sys.exit(f'{name} comparison does not contain measured baseline steps 4–8')
        sha = [comparison[b]['workload']['sha256'] for b in ('analytical','ns3')]
        if sha[0] != sha[1] or not re.fullmatch('[0-9a-f]{64}',sha[0]): sys.exit(f'{name} replay input mismatch')
if only in ('torch','nsys'): check_base(root/case)
PY
[[ -s $SIMAI_MEASURE_PACK && -s $SIMAI_ISOLATION_DIR/perturbed-tail/pack.pt ]]
launch=("$PY" -m torch.distributed.run --standalone --nproc_per_node=4 scripts/training/run_recipe.py
  --recipe qwen35_vl_9b_sft_config --step_func simai_frozen_vlm_step
  checkpoint.pretrained_checkpoint=/data/checkpoints/Qwen3.5-9B checkpoint.save=null
  train.train_iters=9 train.global_batch_size=1 train.micro_batch_size=1
  model.tensor_model_parallel_size=4 model.pipeline_model_parallel_size=1 model.context_parallel_size=1
  model.sequence_parallel=false model.recompute_granularity=null model.mtp_num_layers=1
  "model.seq_length=$S" "dataset.seq_length=$S" dataset.pad_to_max_length=true
  dataset.hf_processor_path=/data/hf/Qwen3.5-9B dataset.source.dataset_name=null dataset.source.path_or_dataset=parquet
  dataset.source.split=train dataset.source.schema_adapter=cord_v2
  'dataset.source.load_kwargs={data_files: /opt/train_sim/inputs/qwen35-9b-sft-profile/sample.parquet}'
  dataset.do_validation=false dataset.do_test=false validation.eval_iters=0 logger.log_interval=1)
mkdir -p "$OUT"
for round in baseline torch nsys; do
  [[ $only == all || $only == "$round" ]] || continue
  d="$OUT/$round"; mkdir "$d"; mkdir "$d/tb"; export SIMAI_MEASURE_OUT="$d"
  opts=("logger.tensorboard_dir=$d/tb" "logger.save_config_filepath=$d/config.yaml")
  prefix=()
  case $round in
    baseline) export SIMAI_CAPTURE=baseline; opts+=(profiling.use_pytorch_profiler=false profiling.use_nsys_profiler=false);;
    torch) export SIMAI_CAPTURE=shape; opts+=(profiling.use_pytorch_profiler=true profiling.use_nsys_profiler=false
           profiling.pytorch_profiler_collect_shapes=true 'profiling.profile_ranks=[0,1,2,3]' profiling.profile_step_start=4 profiling.profile_step_end=5);;
    nsys) export SIMAI_CAPTURE=timing NVTE_NVTX_ENABLED=1
          opts+=(profiling.use_pytorch_profiler=false profiling.use_nsys_profiler=true profiling.nvtx_ranges=true
                 'profiling.profile_ranks=[0]' profiling.profile_step_start=3 profiling.profile_step_end=8)
          prefix=(nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi
                  --capture-range-end=stop "--output=$d/timeline");;
  esac
  cmd=("${prefix[@]}" "${launch[@]}" "${opts[@]}")
  { printf 'cd %q\n' "$PWD"; for key in PYTHONPATH OMP_NUM_THREADS SIMAI_MEASURE_PACK SIMAI_ISOLATION_DIR SIMAI_MEASURE_OUT SIMAI_CAPTURE NVTE_NVTX_ENABLED; do
      [[ ! -v $key ]] || printf 'export %s=%q\n' "$key" "${!key}"; done; printf '%q ' "${cmd[@]}"; printf '\n'; } > "$d/command.sh"
  git rev-parse HEAD > "$d/bridge-head.txt"; git diff HEAD -- scripts/training/recipe_runner.py src > "$d/bridge.patch"
  git -C 3rdparty/Megatron-LM rev-parse HEAD > "$d/core-head.txt"; git -C 3rdparty/Megatron-LM diff HEAD > "$d/core.patch"
  sha256sum "$ROOT"/simai_measure/{packs,model_checks,isolation,train_capture,frozen_step}.py "$ROOT/simai_measure/train_case.sh" > "$d/harness.sha256"
  "${cmd[@]}" > "$d/train.log" 2>&1
  if [[ $round == nsys ]]; then nsys export --type sqlite --output="$d/timeline.sqlite" "$d/timeline.nsys-rep" > "$d/export.log" 2>&1; fi
  "$PY" - "$d" "$round" <<'PY'
import json, pathlib, sys
out, mode = pathlib.Path(sys.argv[1]), sys.argv[2]
for rank in range(4):
    assert json.loads((out/f'receipt-rank-{rank}.json').read_text())['passed']
    steps = [json.loads(x) for x in (out/f'timing-rank-{rank}.jsonl').read_text().splitlines()]
    assert [x['step'] for x in steps] == list(range(1,10)) and all(x['fb_ms']>0 and not x['skipped'] for x in steps)
    if mode == 'baseline': assert json.loads((out/f'isolation-rank-{rank}.json').read_text())['passed']
    if mode == 'torch': assert (out/'torch_profile'/f'rank-{rank}.json.gz').is_file()
if mode == 'nsys': assert (out/'timeline.sqlite').stat().st_size > 0
PY
done
