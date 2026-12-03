#!/usr/bin/env bash
# Generic controlled Qwen3.5-9B TP4 measurement runner inside container (minimind-megatron-bridge-8gpu).
# Supports:
#   - 1K/4K/8K (or custom SEQ_LEN), GA=1/4/8/16, baseline|light_ts|nsys_sym|shape|timing
#   - Per-slot isolated JIT/CUDA caches & rendezvous ports for dual-TP4 parallel execution
#   - Uses persisted /opt/venv-tf523 by default (auto-falls back to /opt/venv + OVERLAY if requested)
#   - Local NVMe /tmp scratch -> atomic archive to OUT_DIR (optional CPFS_FALLBACK_DIR on NAS write failure)
set -euo pipefail

if (( $# < 6 )); then
  cat >&2 <<'USAGE'
usage:
  bash run_train.sh OUT_DIR CASE LABEL GA NUMA_MODE CAPTURE_MODE [CUDA_DEVICES=0,1,2,3] [SLOT=0] [-- extra_recipe_args...]

SIMAI_NUMA_MEMBIND=on|off (default on); off inherits memory policy without changing CPU affinity.

Example:
  bash scripts/run_train.sh /opt/train_sim/runs/my-exp/results/gsm8k-1024/cg_ga1 \
    gsm8k-1024 cg_ga1 1 local_wide light_ts 0,1,2,3 0 -- \
    model.gdn_gated_output_norm_fusion=true model.cuda_graph_impl=local 'model.cuda_graph_scope=[attn,mlp]'
USAGE
  exit 2
fi

OUT_DIR=$1
CASE=$2
LABEL=$3
GA=$4
NUMA_MODE=$5
CAPTURE_MODE=$6
CUDA_DEVICES=${7:-0,1,2,3}
SLOT=${8:-0}
shift 6
if (( $# > 0 )); then shift 1; fi
if (( $# > 0 )); then shift 1; fi
EXTRA_ARGS=()
if (( $# > 0 )); then
  if [[ "$1" == "--" ]]; then shift 1; fi
  EXTRA_ARGS=("$@")
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

SEQ_LEN="${SEQ_LEN:-${CASE##*-}}"
if ! [[ "$SEQ_LEN" =~ ^[0-9]+$ ]]; then
  echo "Cannot infer numeric SEQ_LEN from CASE=$CASE (set SEQ_LEN=... explicitly)" >&2
  exit 2
fi

PRE_BARRIER=${PRE_BARRIER:-1}
GDN_GRAPH_SAFE=${GDN_GRAPH_SAFE:-1}
CORES_PER_RANK=${CORES_PER_RANK:-auto}
SIMAI_NUMA_MEMBIND=${SIMAI_NUMA_MEMBIND:-on}
case "$SIMAI_NUMA_MEMBIND" in
  on|off) ;;
  *) echo "invalid SIMAI_NUMA_MEMBIND=$SIMAI_NUMA_MEMBIND (expected on or off)" >&2; exit 2 ;;
esac
NSYS_CTXSW=${NSYS_CTXSW:-none}
TOTAL_STEPS=${TOTAL_STEPS:-11}
MEASURE_START=${MEASURE_START:-6}
MEASURE_END=${MEASURE_END:-10}
SIMAI_EXPECT_RECOMPUTE=${SIMAI_EXPECT_RECOMPUTE:-null}
SIMAI_EXPECT_VIS_RECOMPUTE=${SIMAI_EXPECT_VIS_RECOMPUTE:-null}
KEEP_ON_FAIL=${KEEP_ON_FAIL:-1}
DMON_ENABLE=${DMON_ENABLE:-1}
BRIDGE_DIR=${BRIDGE_DIR:-/opt/Megatron-Bridge}
PACK_PATH=${SIMAI_MEASURE_PACK:-/opt/train_sim/inputs/simai-qwen35/$CASE/pack.pt}
ISOLATION_DIR=${SIMAI_ISOLATION_DIR:-/opt/train_sim/inputs/simai-qwen35/isolation/${CASE%-*}}
LOCAL_ARCHIVE_DIR=${LOCAL_ARCHIVE_DIR:-}
CPFS_FALLBACK_DIR=${CPFS_FALLBACK_DIR:-}

if [[ -z "${MASTER_PORT:-}" ]]; then
  if [[ "$SLOT" == "0" ]]; then
    MASTER_PORT=29520
  else
    MASTER_PORT=29540
  fi
fi

if [[ -e "$OUT_DIR" ]]; then
  echo "Refusing to overwrite existing output directory: $OUT_DIR" >&2
  exit 1
fi

# Resolve Python runtime (prefer persisted /opt/venv-tf523 from env/q35-tf523)
if [[ -n "${SIMAI_PYTHON_BIN:-}" ]]; then
  PY="$SIMAI_PYTHON_BIN"
  OVERLAY_PREFIX=""
elif [[ -x "/opt/venv-tf523/bin/python" ]]; then
  PY="/opt/venv-tf523/bin/python"
  OVERLAY_PREFIX=""
else
  PY="/opt/venv/bin/python"
  OVERLAY=${OVERLAY:-/tmp/py-overlay-tf523}
  if [[ -d "$OVERLAY/transformers" ]]; then
    OVERLAY_PREFIX="$OVERLAY:"
  else
    OVERLAY_PREFIX=""
  fi
fi

TMP_DIR=$(mktemp -d "/tmp/q35-s${SLOT}-${CASE}-${LABEL}.XXXXXX")
DMON_PID=""
cleanup() {
  if [[ -n "$DMON_PID" ]]; then
    kill "$DMON_PID" 2>/dev/null || true
    wait "$DMON_PID" 2>/dev/null || true
  fi
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT

SLOT_CACHE="/tmp/slot${SLOT}-caches"
mkdir -p "$TMP_DIR/tb" "$SLOT_CACHE/xdg" "$SLOT_CACHE/triton" "$SLOT_CACHE/inductor" "$SLOT_CACHE/nv"

cd "$BRIDGE_DIR"
export SIMAI_PYTHON_BIN="$PY"
export PYTHONPATH="${OVERLAY_PREFIX}${REPO_ROOT}:${BRIDGE_DIR}/src:${BRIDGE_DIR}/3rdparty/Megatron-LM"
export CUDA_VISIBLE_DEVICES="$CUDA_DEVICES"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export XDG_CACHE_HOME="$SLOT_CACHE/xdg"
export TRITON_CACHE_DIR="$SLOT_CACHE/triton"
export TORCHINDUCTOR_CACHE_DIR="$SLOT_CACHE/inductor"
export CUDA_CACHE_PATH="$SLOT_CACHE/nv"
export SIMAI_MEASURE_PACK="$PACK_PATH"
export SIMAI_ISOLATION_DIR="$ISOLATION_DIR"
export SIMAI_MEASURE_OUT="$TMP_DIR"
export SIMAI_CAPTURE="$CAPTURE_MODE"
export SIMAI_NUMA_MODE="$NUMA_MODE"
export SIMAI_NUMA_MEMBIND
export SIMAI_CORES_PER_RANK="$CORES_PER_RANK"
export SIMAI_PRE_FB_BARRIER="$PRE_BARRIER"
export SIMAI_SKIP_ISOLATION=${SIMAI_SKIP_ISOLATION:-1}
export SIMAI_GDN_GRAPH_SAFE="$GDN_GRAPH_SAFE"
export SIMAI_GA="$GA"
export SIMAI_TOTAL_STEPS="$TOTAL_STEPS"
export SIMAI_MEASURE_START="$MEASURE_START"
export SIMAI_MEASURE_END="$MEASURE_END"
export SIMAI_EXPECT_RECOMPUTE="$SIMAI_EXPECT_RECOMPUTE"
export SIMAI_EXPECT_VIS_RECOMPUTE="$SIMAI_EXPECT_VIS_RECOMPUTE"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1

if [[ "$CAPTURE_MODE" == "timing" ]]; then
  export NVTE_NVTX_ENABLED=1
else
  export NVTE_NVTX_ENABLED=0
fi

WRAPPER="$REPO_ROOT/simai_measure/numa_rank_exec.py"

launch=(
  "$PY" -m torch.distributed.run --standalone --nproc_per_node=4 --master_port="$MASTER_PORT" --no-python
  "$WRAPPER" scripts/training/run_recipe.py
  --recipe qwen35_vl_9b_sft_config --step_func simai_frozen_vlm_step
  checkpoint.pretrained_checkpoint=/data/checkpoints/Qwen3.5-9B checkpoint.save=null
  "train.train_iters=$TOTAL_STEPS" "train.global_batch_size=$GA" train.micro_batch_size=1
  model.tensor_model_parallel_size=4 model.pipeline_model_parallel_size=1 model.context_parallel_size=1
  model.sequence_parallel=false model.recompute_granularity=null model.mtp_num_layers=1
  "model.seq_length=$SEQ_LEN" "dataset.seq_length=$SEQ_LEN" dataset.pad_to_max_length=true
  dataset.hf_processor_path=/data/hf/Qwen3.5-9B dataset.source.dataset_name=null
  dataset.source.path_or_dataset=parquet dataset.source.split=train dataset.source.schema_adapter=cord_v2
  'dataset.source.load_kwargs={data_files: /opt/train_sim/inputs/qwen35-9b-sft-profile/sample.parquet}'
  dataset.do_validation=false dataset.do_test=false validation.eval_iters=0 logger.log_interval=1
  "logger.tensorboard_dir=$TMP_DIR/tb"
  "logger.save_config_filepath=$TMP_DIR/config.yaml"
)

prefix=()
opts=()
case "$CAPTURE_MODE" in
  baseline|light_ts)
    opts+=(profiling.use_pytorch_profiler=false profiling.use_nsys_profiler=false)
    ;;
  nsys_sym)
    opts+=(
      profiling.use_pytorch_profiler=false
      profiling.use_nsys_profiler=false
      profiling.nvtx_ranges=false
    )
    prefix=(
      nsys profile --trace=cuda,nvtx --sample=none "--cpuctxsw=$NSYS_CTXSW"
      --capture-range=cudaProfilerApi --capture-range-end=stop
      "--output=$TMP_DIR/timeline"
    )
    ;;
  shape)
    opts+=(
      profiling.use_pytorch_profiler=true
      profiling.use_nsys_profiler=false
      profiling.pytorch_profiler_collect_shapes=true
      'profiling.profile_ranks=[0,1,2,3]'
      "profiling.profile_step_start=$MEASURE_START"
      "profiling.profile_step_end=$((MEASURE_START + 1))"
      "logger.tensorboard_dir=$TMP_DIR"
    )
    ;;
  timing)
    opts+=(
      profiling.use_pytorch_profiler=false
      profiling.use_nsys_profiler=true
      profiling.nvtx_ranges=true
      'profiling.profile_ranks=[0]'
      profiling.profile_step_start=2
      "profiling.profile_step_end=$MEASURE_END"
    )
    prefix=(
      nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none
      --capture-range=cudaProfilerApi --capture-range-end=stop
      "--output=$TMP_DIR/timeline"
    )
    ;;
  *)
    echo "Unsupported CAPTURE_MODE=$CAPTURE_MODE" >&2
    exit 2
    ;;
esac

cmd=("${prefix[@]}" "${launch[@]}" "${opts[@]}" "${EXTRA_ARGS[@]}")

{
  printf 'cd %q\n' "$PWD"
  for key in SIMAI_PYTHON_BIN PYTHONPATH CUDA_VISIBLE_DEVICES OMP_NUM_THREADS XDG_CACHE_HOME TRITON_CACHE_DIR TORCHINDUCTOR_CACHE_DIR CUDA_CACHE_PATH SIMAI_MEASURE_PACK SIMAI_MEASURE_OUT SIMAI_CAPTURE SIMAI_NUMA_MODE SIMAI_NUMA_MEMBIND SIMAI_CORES_PER_RANK SIMAI_PRE_FB_BARRIER SIMAI_SKIP_ISOLATION SIMAI_GDN_GRAPH_SAFE SIMAI_GA SIMAI_TOTAL_STEPS SIMAI_MEASURE_START SIMAI_MEASURE_END SIMAI_EXPECT_RECOMPUTE SIMAI_EXPECT_VIS_RECOMPUTE NVTE_NVTX_ENABLED HF_HUB_OFFLINE HF_DATASETS_OFFLINE PYTHONDONTWRITEBYTECODE; do
    printf 'export %s=%q\n' "$key" "${!key}"
  done
  for optk in CUDA_DEVICE_MAX_CONNECTIONS NCCL_GRAPH_REGISTER TORCH_NCCL_AVOID_RECORD_STREAMS PYTORCH_CUDA_ALLOC_CONF; do
    if [[ -n "${!optk:-}" ]]; then
      printf 'export %s=%q\n' "$optk" "${!optk}"
    fi
  done
  printf '%q ' "${cmd[@]}"
  printf '\n'
} > "$TMP_DIR/command.sh"

git rev-parse HEAD > "$TMP_DIR/bridge-head.txt"
git diff HEAD -- scripts/training/recipe_runner.py src > "$TMP_DIR/bridge.patch"
git -C 3rdparty/Megatron-LM rev-parse HEAD > "$TMP_DIR/core-head.txt"
git -C 3rdparty/Megatron-LM diff HEAD > "$TMP_DIR/core.patch"
git -C "$REPO_ROOT" rev-parse HEAD > "$TMP_DIR/simai-measure-head.txt" 2>/dev/null || true
sha256sum "$WRAPPER" "$REPO_ROOT/simai_measure/frozen_step.py" "$REPO_ROOT/simai_measure/train_capture.py" "$REPO_ROOT/simai_measure/collective_measurement/capture.py" "$SCRIPT_DIR/run_train.sh" "$SIMAI_MEASURE_PACK" > "$TMP_DIR/inputs-and-harness.sha256"

if [[ "$DMON_ENABLE" == "1" ]]; then
  nvidia-smi dmon -i "$CUDA_DEVICES" -s pucmt -d 1 -o T > "$TMP_DIR/dmon.log" 2>&1 &
  DMON_PID=$!
fi

echo "[$(date -u +%H:%M:%SZ)] START slot=$SLOT case=$CASE label=$LABEL ga=$GA gpus=$CUDA_DEVICES numa=$NUMA_MODE membind=$SIMAI_NUMA_MEMBIND cap=$CAPTURE_MODE py=$PY steps=$TOTAL_STEPS(${MEASURE_START}-${MEASURE_END}) gdn_safe=$GDN_GRAPH_SAFE extra=(${EXTRA_ARGS[*]:-})"
set +e
"${cmd[@]}" > "$TMP_DIR/train.log" 2>&1
rc=$?
set -e

if [[ -n "$DMON_PID" ]]; then
  kill "$DMON_PID" 2>/dev/null || true
  wait "$DMON_PID" 2>/dev/null || true
  DMON_PID=""
fi

archive_dir() {
  local src=$1 dst_main=$2 dst_fallback=$3
  mkdir -p "$dst_main" 2>/dev/null || true
  local main_ok=1
  if ! cp -a "$src/." "$dst_main/" 2>/dev/null; then
    main_ok=0
    if [[ -n "$dst_fallback" ]]; then
      echo "WARN: Primary archive failed for $dst_main; falling back to $dst_fallback" >&2
      mkdir -p "$dst_fallback"
      cp -a "$src/." "$dst_fallback/"
      mkdir -p "$dst_main" 2>/dev/null || true
      for f in command.sh train.log resolved_config.json config.yaml receipt-rank-*.json timing-rank-*.jsonl telemetry-rank-*.json dmon.log inputs-and-harness.sha256; do
        [[ -f "$src/$f" ]] && cp -a "$src/$f" "$dst_main/" 2>/dev/null || true
      done
      printf 'full_archive=%s\n' "$dst_fallback" > "$dst_main/CPFS_FALLBACK.txt" 2>/dev/null || true
    else
      echo "ERROR: Archive failed for $dst_main and no CPFS_FALLBACK_DIR set" >&2
      return 1
    fi
  fi
  echo "$main_ok"
}

if (( rc != 0 )); then
  echo "[$(date -u +%H:%M:%SZ)] FAILED rc=$rc case=$CASE label=$LABEL" >&2
  tail -n 35 "$TMP_DIR/train.log" >&2 || true
  if [[ "$KEEP_ON_FAIL" == "1" ]]; then
    if [[ -n "$LOCAL_ARCHIVE_DIR" ]]; then
      mkdir -p "$(dirname "$LOCAL_ARCHIVE_DIR")"
      cp -a "$TMP_DIR" "${LOCAL_ARCHIVE_DIR}_FAILED"
    fi
    archive_dir "$TMP_DIR" "${OUT_DIR}_FAILED" "${CPFS_FALLBACK_DIR:+${CPFS_FALLBACK_DIR}_FAILED}" >/dev/null || true
    echo "[$(date -u +%H:%M:%SZ)] FAILED ARCHIVED -> ${OUT_DIR}_FAILED" >&2
  fi
  exit "$rc"
fi

if [[ "$CAPTURE_MODE" == "nsys_sym" || "$CAPTURE_MODE" == "timing" ]]; then
  nsys export --type sqlite --output="$TMP_DIR/timeline.sqlite" "$TMP_DIR/timeline.nsys-rep" > "$TMP_DIR/export.log" 2>&1
fi

"$PY" - "$TMP_DIR" "$CAPTURE_MODE" "$TOTAL_STEPS" "$MEASURE_START" "$MEASURE_END" "$GA" <<'PY'
import json, pathlib, statistics, sys
out, mode = pathlib.Path(sys.argv[1]), sys.argv[2]
tot, m_s, m_e, ga = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
meds, bindings, max_alloc, max_res = [], [], [], []
loss_steps = {}
for r in range(4):
    rec = json.loads((out / f"receipt-rank-{r}.json").read_text())
    assert rec["passed"] is True, f"receipt failed rank {r}"
    rows = [json.loads(x) for x in (out / f"timing-rank-{r}.jsonl").read_text().splitlines()]
    assert [x["step"] for x in rows] == list(range(1, tot + 1)), f"missing steps rank {r}"
    assert all(x["fb_ms"] > 0 and not x["skipped"] for x in rows), f"invalid fb_ms rank {r}"
    win = [x["fb_ms"] for x in rows if m_s <= x["step"] <= m_e]
    meds.append(round(statistics.median(win), 2))
    telem = json.loads((out / f"telemetry-rank-{r}.json").read_text())
    bindings.append(telem.get("applied_binding", ""))
    sm = telem.get("step_mem", {})
    if sm:
        max_alloc.append(max(v["max_alloc_mib"] for v in sm.values()))
        max_res.append(max(v["max_res_mib"] for v in sm.values()))
    if r == 0:
        for s_k in (1, 2, 3, tot):
            if 1 <= s_k <= len(rows):
                loss_steps[f"s{s_k}"] = rows[s_k - 1].get("losses", {})
if mode in ("nsys_sym", "timing"):
    assert (out / "timeline.sqlite").stat().st_size > 0
per_mb = round(meds[0] / ga, 2)
print(f"VERIFIED OK | ga={ga} s{m_s}-{m_e} fb_ms med={meds} (per_mb={per_mb}ms, span={max(meds)-min(meds):.2f}ms) | peak_alloc={max(max_alloc) if max_alloc else 0:.0f}MiB peak_res={max(max_res) if max_res else 0:.0f}MiB | losses={loss_steps}")
print(f"  binding[0]: {bindings[0]}")
PY

if [[ -n "$LOCAL_ARCHIVE_DIR" ]]; then
  mkdir -p "$(dirname "$LOCAL_ARCHIVE_DIR")"
  cp -a "$TMP_DIR" "$LOCAL_ARCHIVE_DIR"
fi
main_ok=$(archive_dir "$TMP_DIR" "$OUT_DIR" "$CPFS_FALLBACK_DIR")
echo "[$(date -u +%H:%M:%SZ)] ARCHIVED (main_ok=$main_ok) -> $OUT_DIR"
