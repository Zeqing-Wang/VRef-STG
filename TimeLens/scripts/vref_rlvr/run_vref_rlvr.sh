#!/usr/bin/env bash

set -euo pipefail
if [[ -z "${PPU_SDK:-}" && -f /usr/local/PPU_SDK/envsetup.sh ]]; then
  export LIBRARY_PATH="${LIBRARY_PATH:-}"
  source /usr/local/PPU_SDK/envsetup.sh cuda
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RELEASE_ROOT="$(cd "${ROOT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"
export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"

STAGE="all"
RUN_ID="vref_qwen3vl_8b_rlvr_12k"
OUTPUT_ROOT="${RELEASE_ROOT}/runs/qwen3_rlvr"
DATA_ROOT="${RELEASE_ROOT}/../VRef-STG-55K"
DATA_PATH="${DATA_ROOT}/train.jsonl"
DURATIONS_CSV="${DATA_ROOT}/video_durations.csv"
MODEL_PATH="${MODEL_PATH:-${RELEASE_ROOT}/runs/qwen3_sft}"
GPU_LIST="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
TARGET_SIZE=12000
EXPECTED_SIZE=54844
RESUME=0
SKIP_SMOKE=0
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
    --model-path) MODEL_PATH="$2"; shift 2 ;;
    --gpu-list) GPU_LIST="$2"; shift 2 ;;
    --target-size) TARGET_SIZE="$2"; shift 2 ;;
    --expected-size) EXPECTED_SIZE="$2"; shift 2 ;;
    --resume) RESUME=1; shift ;;
    --skip-smoke) SKIP_SMOKE=1; shift ;;
    --visual-reward) VISUAL_REWARD=1; shift ;;
    --visual-lambda) VISUAL_LAMBDA="$2"; shift 2 ;;
    --visual-checkpoint) VISUAL_CHECKPOINT="$2"; shift 2 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

VISUAL_ARGS=()
if [[ "${VISUAL_REWARD}" == "1" ]]; then
  VISUAL_ARGS=(--visual-reward --visual-lambda "${VISUAL_LAMBDA}" --visual-checkpoint "${VISUAL_CHECKPOINT}")
fi

case "${STAGE}" in
  preflight|smoke|offline_filter|train|all) ;;
  *) echo "Unsupported stage: ${STAGE}" >&2; exit 2 ;;
esac

PYTHON_BIN="${PYTHON_BIN:-python}"

RUN_DIR="${OUTPUT_ROOT}/${RUN_ID}"
PREFLIGHT_REPORT="${RUN_DIR}/preflight.json"
CANONICAL_MANIFEST="${RUN_DIR}/canonical_${EXPECTED_SIZE}.jsonl"
OFFLINE_DIR="${RUN_DIR}/offline_inference"
SELECTED_MANIFEST="${RUN_DIR}/selected_train_12k.jsonl"
SELECTION_STATS="${RUN_DIR}/selection_stats.json"
TRAIN_DIR="${RUN_DIR}/train"
mkdir -p "${RUN_DIR}/logs"

IFS=',' read -r -a GPUS <<< "${GPU_LIST}"
if [[ ${#GPUS[@]} -eq 0 ]]; then
  echo "No GPUs configured" >&2
  exit 2
fi

run_preflight() {
  "${PYTHON_BIN}" -m training.vref.preflight \
    --data-path "${DATA_PATH}" \
    --data-root "${DATA_ROOT}" \
    --durations-csv "${DURATIONS_CSV}" \
    --model-path "${MODEL_PATH}" \
    --expected-size "${EXPECTED_SIZE}" \
    --canonical-output "${CANONICAL_MANIFEST}" \
    --processor-smoke \
    --report "${PREFLIGHT_REPORT}" \
    2>&1 | tee "${RUN_DIR}/logs/preflight.log"
}

run_offline() {
  mkdir -p "${OFFLINE_DIR}"
  local world_size=${#GPUS[@]}
  local pids=()
  for ((rank=0; rank<world_size; rank++)); do
    local shard="${OFFLINE_DIR}/shard_${rank}.jsonl"
    local resume_args=()
    if [[ "${RESUME}" == "1" ]]; then resume_args+=(--resume); fi
    CUDA_VISIBLE_DEVICES="${GPUS[$rank]}" "${PYTHON_BIN}" \
      training/filter/infer_vref_stg.py \
      --data-path "${DATA_PATH}" \
      --canonical-input "${CANONICAL_MANIFEST}" \
      --data-root "${DATA_ROOT}" \
      --durations-csv "${DURATIONS_CSV}" \
      --model-path "${MODEL_PATH}" \
      --output-shard "${shard}" \
      --rank "${rank}" \
      --world-size "${world_size}" \
      --max-frames 448 \
      --max-new-tokens 128 \
      --num-workers 2 \
      "${resume_args[@]}" \
      > "${RUN_DIR}/logs/offline_rank${rank}.log" 2>&1 &
    pids+=("$!")
  done
  local failed=0
  for pid in "${pids[@]}"; do
    if ! wait "${pid}"; then failed=1; fi
  done
  if [[ "${failed}" == "1" ]]; then
    echo "At least one offline inference rank failed; shards were preserved for --resume." >&2
    return 1
  fi
  "${PYTHON_BIN}" training/filter/select_vref_stg.py \
    --input-glob "${OFFLINE_DIR}/shard_*.jsonl" \
    --output "${SELECTED_MANIFEST}" \
    --stats "${SELECTION_STATS}" \
    --target-size "${TARGET_SIZE}" \
    --expected-size "${EXPECTED_SIZE}" \
    --mean 0.05 \
    --std 0.2 \
    --long-video-threshold 500 \
    --seed 42 \
    2>&1 | tee "${RUN_DIR}/logs/selection.log"
}

run_smoke() {
  local smoke_dir="${RUN_DIR}/smoke"
  local smoke_shard="${smoke_dir}/offline/shard_0.jsonl"
  local smoke_manifest="${smoke_dir}/selected_8.jsonl"
  local smoke_gpu_list
  local resume_args=()
  mkdir -p "${smoke_dir}/offline"
  if [[ "${RESUME}" == "1" ]]; then resume_args+=(--resume); fi
  CUDA_VISIBLE_DEVICES="${GPUS[0]}" "${PYTHON_BIN}" \
    training/filter/infer_vref_stg.py \
    --data-path "${DATA_PATH}" \
    --canonical-input "${CANONICAL_MANIFEST}" \
    --data-root "${DATA_ROOT}" \
    --durations-csv "${DURATIONS_CSV}" \
    --model-path "${MODEL_PATH}" \
    --output-shard "${smoke_shard}" \
    --rank 0 \
    --world-size 1 \
    --limit 8 \
    --max-frames 448 \
    --max-new-tokens 128 \
    --num-workers 1 \
    "${resume_args[@]}" \
    2>&1 | tee "${RUN_DIR}/logs/smoke_inference.log"
  "${PYTHON_BIN}" training/filter/select_vref_stg.py \
    --input-glob "${smoke_shard}" \
    --output "${smoke_manifest}" \
    --stats "${smoke_dir}/selection_stats.json" \
    --target-size 8 \
    --expected-size 8 \
    --mean 0.05 \
    --std 0.2 \
    --long-video-threshold 500 \
    --seed 42

  local train_resume=()
  if [[ "${RESUME}" == "1" ]] && compgen -G "${smoke_dir}/train_8gpu_1step/checkpoint-*" >/dev/null; then
    train_resume+=(--resume)
  fi
  if [[ ${#GPUS[@]} -lt 8 ]]; then
    echo "Full-parameter ZeRO-1 smoke requires 8 GPUs; configured: ${#GPUS[@]}" >&2
    exit 2
  fi
  smoke_gpu_list="$(IFS=,; echo "${GPUS[*]:0:8}")"
  CUDA_VISIBLE_DEVICES="${smoke_gpu_list}" PYTHON_BIN="${PYTHON_BIN}" \
    bash train_scripts/run_grpo_vref_qwen3_8b.sh \
    --model-path "${MODEL_PATH}" \
    --manifest "${smoke_manifest}" \
    --output-dir "${smoke_dir}/train_8gpu_1step" \
    --num-devices 8 \
    --global-prompt-batch-size 8 \
    --num-generations 8 \
    --max-steps 1 \
    --save-steps 1 \
    --run-name "${RUN_ID}_smoke" \
    "${VISUAL_ARGS[@]}" \
    "${train_resume[@]}" \
    2>&1 | tee "${RUN_DIR}/logs/smoke_train.log"
  "${PYTHON_BIN}" -m training.vref.verify_training_run \
    --train-dir "${smoke_dir}/train_8gpu_1step" \
    --manifest "${smoke_manifest}" \
    --expected-size 8 \
    --expected-world-size 8 \
    --expected-prompt-batch-size 8 \
    --output "${smoke_dir}/training_correctness_report.json"
}

run_train() {
  if [[ ! -s "${SELECTED_MANIFEST}" ]]; then
    echo "Selected manifest is missing: ${SELECTED_MANIFEST}" >&2
    exit 2
  fi
  local resume_args=()
  if [[ "${RESUME}" == "1" ]] && compgen -G "${TRAIN_DIR}/checkpoint-*" >/dev/null; then
    resume_args+=(--resume)
  fi
  CUDA_VISIBLE_DEVICES="${GPU_LIST}" PYTHON_BIN="${PYTHON_BIN}" \
    bash train_scripts/run_grpo_vref_qwen3_8b.sh \
    --model-path "${MODEL_PATH}" \
    --manifest "${SELECTED_MANIFEST}" \
    --output-dir "${TRAIN_DIR}" \
    --num-devices "${#GPUS[@]}" \
    --global-prompt-batch-size 64 \
    --num-generations 8 \
    --max-steps 188 \
    --save-steps 25 \
    --run-name "${RUN_ID}" \
    "${VISUAL_ARGS[@]}" \
    "${resume_args[@]}" \
    2>&1 | tee "${RUN_DIR}/logs/train.log"
  "${PYTHON_BIN}" -m training.vref.verify_training_run \
    --train-dir "${TRAIN_DIR}" \
    --manifest "${SELECTED_MANIFEST}" \
    --expected-size "${TARGET_SIZE}" \
    --expected-world-size "${#GPUS[@]}" \
    --expected-prompt-batch-size 64 \
    --output "${RUN_DIR}/training_correctness_report.json" \
    2>&1 | tee "${RUN_DIR}/logs/training_postflight.log"
  "${PYTHON_BIN}" -m training.vref.verify_model_unchanged \
    --preflight-report "${PREFLIGHT_REPORT}" \
    2>&1 | tee "${RUN_DIR}/logs/model_unchanged.log"
}

case "${STAGE}" in
  preflight) run_preflight ;;
  smoke) run_smoke ;;
  offline_filter) run_offline ;;
  train) run_train ;;
  all)
    run_preflight
    if [[ "${SKIP_SMOKE}" != "1" ]]; then run_smoke; fi
    run_offline
    run_train
    ;;
esac

echo "Stage ${STAGE} completed. Run directory: ${RUN_DIR}"
