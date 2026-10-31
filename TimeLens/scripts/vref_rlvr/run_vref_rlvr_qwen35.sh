#!/usr/bin/env bash
# Qwen3.5 counterpart of run_vref_rlvr.sh with the same filtering and GRPO method.

set -euo pipefail
if [[ -z "${PPU_SDK:-}" && -f /usr/local/PPU_SDK/envsetup.sh ]]; then
  export LIBRARY_PATH="${LIBRARY_PATH:-}"
  source /usr/local/PPU_SDK/envsetup.sh cuda
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TIMELENS_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
REPO_ROOT="$(cd "${TIMELENS_ROOT}/.." && pwd)"
QWEN35_ROOT="${REPO_ROOT}/Qwen3.5-SFT"
cd "${TIMELENS_ROOT}"

STAGE="all"
RUN_ID="vref_qwen35_visual_rlvr"
OUTPUT_ROOT="${TIMELENS_ROOT}/output/vref_qwen35_visual_rlvr"
DATA_ROOT="${REPO_ROOT}/../VRef-STG-55K"
DATA_PATH="${DATA_ROOT}/train.jsonl"
DURATIONS_CSV="${DATA_ROOT}/video_durations.csv"
AUGMENTATION_DURATIONS_JSONL=""
MODEL_PATH="${MODEL_PATH:-${REPO_ROOT}/runs/qwen35_sft/checkpoint-1714}"
EXPECTED_SIZE="54844"
TARGET_SIZE=12000
RESUME=0
SKIP_SMOKE=0
POSITION_ENCODING_MODE="native_mrope"
TEMPORAL_ENCODING_CONFIG=""
SFT_TEMPLATE="qwen3_5"
VIDEO_FPS=2
VIDEO_MIN_FRAMES=4
VIDEO_MAX_FRAMES=448
VIDEO_TOTAL_TOKENS=14336
VISUAL_REWARD=0
VISUAL_LAMBDA=0.1
VISUAL_CHECKPOINT=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage) STAGE="$2"; shift 2 ;;
    --run-id) RUN_ID="$2"; shift 2 ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --data-path) DATA_PATH="$2"; shift 2 ;;
    --data-root) DATA_ROOT="$2"; shift 2 ;;
    --durations-csv) DURATIONS_CSV="$2"; shift 2 ;;
    --augmentation-durations-jsonl) AUGMENTATION_DURATIONS_JSONL="$2"; shift 2 ;;
    --model-path) MODEL_PATH="$2"; shift 2 ;;
    --expected-size) EXPECTED_SIZE="$2"; shift 2 ;;
    --target-size) TARGET_SIZE="$2"; shift 2 ;;
    --position-encoding-mode) POSITION_ENCODING_MODE="$2"; shift 2 ;;
    --temporal-encoding-config) TEMPORAL_ENCODING_CONFIG="$2"; shift 2 ;;
    --template) SFT_TEMPLATE="$2"; shift 2 ;;
    --fps) VIDEO_FPS="$2"; shift 2 ;;
    --min-frames) VIDEO_MIN_FRAMES="$2"; shift 2 ;;
    --max-frames) VIDEO_MAX_FRAMES="$2"; shift 2 ;;
    --total-tokens) VIDEO_TOTAL_TOKENS="$2"; shift 2 ;;
    --visual-reward) VISUAL_REWARD=1; shift ;;
    --visual-lambda) VISUAL_LAMBDA="$2"; shift 2 ;;
    --visual-checkpoint) VISUAL_CHECKPOINT="$2"; shift 2 ;;
    --resume) RESUME=1; shift ;;
    --skip-smoke) SKIP_SMOKE=1; shift ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done
VISUAL_ARGS=()
if [[ "${VISUAL_REWARD}" == "1" ]]; then
  VISUAL_ARGS=(--visual-reward --visual-lambda "${VISUAL_LAMBDA}" --visual-checkpoint "${VISUAL_CHECKPOINT}")
fi
case "${STAGE}" in preflight|smoke|offline_filter|train|all) ;; *) echo "Invalid stage: ${STAGE}" >&2; exit 2 ;; esac
case "${POSITION_ENCODING_MODE}" in
  native_mrope) ;;
  timelens_interleaved)
    if [[ "${SFT_TEMPLATE}" != "qwen3_5_timelens_interleaved" ]]; then
      echo "timelens_interleaved requires template qwen3_5_timelens_interleaved." >&2
      exit 2
    fi
    if [[ -z "${TEMPORAL_ENCODING_CONFIG}" ]]; then
      echo "timelens_interleaved requires --temporal-encoding-config." >&2
      exit 2
    fi
    ;;
  *) echo "Invalid position encoding mode: ${POSITION_ENCODING_MODE}" >&2; exit 2 ;;
esac
for required_name in RUN_ID OUTPUT_ROOT DATA_PATH MODEL_PATH EXPECTED_SIZE; do
  if [[ -z "${!required_name}" ]]; then echo "${required_name} is required." >&2; exit 2; fi
done

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
NUM_DEVICES="${NPROC_PER_NODE:-16}"
case "${NUM_DEVICES}" in
  2|8|16) ;;
  *) echo "Qwen3.5 RLVR supports NPROC_PER_NODE=2, 8 or 16." >&2; exit 2 ;;
esac
IFS=',' read -r -a gpus <<< "${CUDA_VISIBLE_DEVICES}"
if [[ ${#gpus[@]} -ne ${NUM_DEVICES} ]]; then
  echo "Expected ${NUM_DEVICES} visible GPUs, got ${#gpus[@]} from CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}." >&2
  exit 2
fi
declare -A seen=()
for gpu in "${gpus[@]}"; do
  if [[ -z "${gpu}" || -n "${seen[${gpu}]:-}" ]]; then echo "GPU IDs must be unique." >&2; exit 2; fi
  seen["${gpu}"]=1
done
for required_path in "${DATA_PATH}" "${DURATIONS_CSV}" "${MODEL_PATH}/config.json"; do
  if [[ ! -s "${required_path}" ]]; then echo "Required input is missing: ${required_path}" >&2; exit 2; fi
done
if [[ -n "${TEMPORAL_ENCODING_CONFIG}" && ! -s "${TEMPORAL_ENCODING_CONFIG}" ]]; then
  echo "Required temporal encoding config is missing: ${TEMPORAL_ENCODING_CONFIG}" >&2
  exit 2
fi

export PYTHONPATH="${QWEN35_ROOT}/runtime_patches:${QWEN35_ROOT}:${TIMELENS_ROOT}:${PYTHONPATH:-}"
export QWEN35_DISABLE_VLLM=1
export FORCE_QWENVL_VIDEO_READER=decord
PYTHON_BIN="${PYTHON_BIN:-python}"
RUN_DIR="${OUTPUT_ROOT}/${RUN_ID}"
if [[ -n "${AUGMENTATION_DURATIONS_JSONL}" ]]; then
  if [[ ! -s "${AUGMENTATION_DURATIONS_JSONL}" ]]; then
    echo "Required augmentation duration manifest is missing: ${AUGMENTATION_DURATIONS_JSONL}" >&2
    exit 2
  fi
  MERGED_DURATIONS_CSV="${RUN_DIR}/video_durations_with_shortvideo_augmented.csv"
  "${PYTHON_BIN}" -m training.vref.build_duration_index \
    --base-csv "${DURATIONS_CSV}" \
    --augmentation-jsonl "${AUGMENTATION_DURATIONS_JSONL}" \
    --output "${MERGED_DURATIONS_CSV}"
  DURATIONS_CSV="${MERGED_DURATIONS_CSV}"
fi
PREFLIGHT_REPORT="${RUN_DIR}/preflight.json"
CANONICAL_MANIFEST="${RUN_DIR}/canonical_${EXPECTED_SIZE}.jsonl"
OFFLINE_DIR="${RUN_DIR}/offline_inference"
SELECTED_MANIFEST="${RUN_DIR}/selected_train_12k.jsonl"
TRAIN_DIR="${RUN_DIR}/train"
mkdir -p "${RUN_DIR}/logs"

temporal_common_args=(
  --position-encoding-mode "${POSITION_ENCODING_MODE}"
)
if [[ -n "${TEMPORAL_ENCODING_CONFIG}" ]]; then
  temporal_common_args+=(--temporal-encoding-config "${TEMPORAL_ENCODING_CONFIG}")
fi
inference_temporal_args=(
  "${temporal_common_args[@]}"
  --fps "${VIDEO_FPS}"
  --min-frames "${VIDEO_MIN_FRAMES}"
  --max-frames "${VIDEO_MAX_FRAMES}"
  --total-tokens "${VIDEO_TOTAL_TOKENS}"
)
preflight_temporal_args=("${inference_temporal_args[@]}")
training_temporal_args=(
  "${preflight_temporal_args[@]}"
  --template "${SFT_TEMPLATE}"
)

run_preflight() {
  "${PYTHON_BIN}" -m training.vref.preflight \
    --data-path "${DATA_PATH}" --data-root "${DATA_ROOT}" \
    --durations-csv "${DURATIONS_CSV}" --model-path "${MODEL_PATH}" \
    --expected-size "${EXPECTED_SIZE}" --canonical-output "${CANONICAL_MANIFEST}" \
    --processor-smoke --report "${PREFLIGHT_REPORT}" "${preflight_temporal_args[@]}" \
    2>&1 | tee "${RUN_DIR}/logs/preflight.log"
}

run_offline() {
  if [[ ! -s "${CANONICAL_MANIFEST}" ]]; then echo "Run preflight first." >&2; exit 2; fi
  mkdir -p "${OFFLINE_DIR}"
  local pids=()
  local resume_args=()
  if [[ "${RESUME}" == "1" ]]; then resume_args+=(--resume); fi
  for ((rank=0; rank<NUM_DEVICES; rank++)); do
    CUDA_VISIBLE_DEVICES="${gpus[$rank]}" "${PYTHON_BIN}" "${QWEN35_ROOT}/rlvr/infer_vref_stg.py" \
      --data-path "${DATA_PATH}" --canonical-input "${CANONICAL_MANIFEST}" \
      --data-root "${DATA_ROOT}" --durations-csv "${DURATIONS_CSV}" \
      --model-path "${MODEL_PATH}" --output-shard "${OFFLINE_DIR}/shard_${rank}.jsonl" \
      --rank "${rank}" --world-size "${NUM_DEVICES}" --max-new-tokens 128 \
      "${inference_temporal_args[@]}" \
      --num-workers 2 "${resume_args[@]}" >"${RUN_DIR}/logs/offline_rank${rank}.log" 2>&1 &
    pids+=("$!")
  done
  local failed=0
  for pid in "${pids[@]}"; do if ! wait "${pid}"; then failed=1; fi; done
  if [[ "${failed}" == "1" ]]; then echo "Offline inference failed; shards remain resumable." >&2; return 1; fi
  "${PYTHON_BIN}" training/filter/select_vref_stg.py \
    --input-glob "${OFFLINE_DIR}/shard_*.jsonl" --output "${SELECTED_MANIFEST}" \
    --stats "${RUN_DIR}/selection_stats.json" --target-size "${TARGET_SIZE}" \
    --expected-size "${EXPECTED_SIZE}" --mean 0.05 --std 0.2 \
    --long-video-threshold 500 --seed 42 2>&1 | tee "${RUN_DIR}/logs/selection.log"
}

run_smoke() {
  if [[ ! -s "${CANONICAL_MANIFEST}" ]]; then run_preflight; fi
  local smoke_dir="${RUN_DIR}/smoke"
  local smoke_shard="${smoke_dir}/offline/shard_0.jsonl"
  local smoke_manifest="${smoke_dir}/selected_64.jsonl"
  local resume_args=()
  mkdir -p "${smoke_dir}/offline"
  if [[ -s "${smoke_shard}" ]]; then resume_args+=(--resume); fi
  CUDA_VISIBLE_DEVICES="${gpus[0]}" "${PYTHON_BIN}" "${QWEN35_ROOT}/rlvr/infer_vref_stg.py" \
    --data-path "${DATA_PATH}" --canonical-input "${CANONICAL_MANIFEST}" \
    --data-root "${DATA_ROOT}" --durations-csv "${DURATIONS_CSV}" --model-path "${MODEL_PATH}" \
    --output-shard "${smoke_shard}" --rank 0 --world-size 1 --limit 64 \
    --max-new-tokens 128 --num-workers 1 "${inference_temporal_args[@]}" "${resume_args[@]}" \
    2>&1 | tee "${RUN_DIR}/logs/smoke_inference.log"
  "${PYTHON_BIN}" training/filter/select_vref_stg.py \
    --input-glob "${smoke_shard}" --output "${smoke_manifest}" \
    --stats "${smoke_dir}/selection_stats.json" --target-size 64 --expected-size 64 \
    --mean 0.05 --std 0.2 --long-video-threshold 500 --seed 42
  local train_resume=()
  if [[ "${RESUME}" == "1" ]] && compgen -G "${smoke_dir}/train/checkpoint-*" >/dev/null; then train_resume+=(--resume); fi
  bash "${QWEN35_ROOT}/scripts/run_grpo_vref_qwen35_9b.sh" \
    --model-path "${MODEL_PATH}" --manifest "${smoke_manifest}" --expected-size 64 \
    --output-dir "${smoke_dir}/train" --max-steps 1 --save-steps 1 \
    --run-name "${RUN_ID}_smoke" --retry-failed-init \
    "${training_temporal_args[@]}" "${VISUAL_ARGS[@]}" "${train_resume[@]}"
  "${PYTHON_BIN}" "${QWEN35_ROOT}/rlvr/verify_training_run.py" \
    --train-dir "${smoke_dir}/train" --manifest "${smoke_manifest}" --expected-size 64 \
    --expected-world-size "${NUM_DEVICES}" \
    --output "${smoke_dir}/training_correctness_report.json"
}

run_train() {
  if [[ ! -s "${SELECTED_MANIFEST}" ]]; then echo "Selected 12K manifest is missing." >&2; exit 2; fi
  local resume_args=()
  if [[ "${RESUME}" == "1" ]] && compgen -G "${TRAIN_DIR}/checkpoint-*" >/dev/null; then resume_args+=(--resume); fi
  bash "${QWEN35_ROOT}/scripts/run_grpo_vref_qwen35_9b.sh" \
    --model-path "${MODEL_PATH}" --manifest "${SELECTED_MANIFEST}" --expected-size "${TARGET_SIZE}" \
    --output-dir "${TRAIN_DIR}" --max-steps 188 --save-steps 25 --run-name "${RUN_ID}" \
    "${training_temporal_args[@]}" "${VISUAL_ARGS[@]}" "${resume_args[@]}" 2>&1 | tee "${RUN_DIR}/logs/train.log"
  "${PYTHON_BIN}" "${QWEN35_ROOT}/rlvr/verify_training_run.py" \
    --train-dir "${TRAIN_DIR}" --manifest "${SELECTED_MANIFEST}" --expected-size "${TARGET_SIZE}" \
    --expected-world-size "${NUM_DEVICES}" --output "${RUN_DIR}/training_correctness_report.json"
  "${PYTHON_BIN}" -m training.vref.verify_model_unchanged --preflight-report "${PREFLIGHT_REPORT}"
}

case "${STAGE}" in
  preflight) run_preflight ;;
  smoke) run_smoke ;;
  offline_filter) run_offline ;;
  train) run_train ;;
  all) run_preflight; if [[ "${SKIP_SMOKE}" != "1" ]]; then run_smoke; fi; run_offline; run_train ;;
esac
echo "Stage ${STAGE} completed: ${RUN_DIR}"
