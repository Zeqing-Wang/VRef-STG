#!/usr/bin/env bash
# Published SFT and RLVR recipes; the RLVR train stage reuses the immutable 12K IDs.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-${ROOT}/../VRef-STG-55K}"
export DATA_ROOT
model="${1:-}"
stage="${2:-}"
if [[ $# -ge 2 ]]; then shift 2; fi
case "${model}:${stage}" in
  qwen3:sft)
    : "${MODEL_PATH:?Set MODEL_PATH to Qwen3-VL-8B-Instruct}"
    exec bash "${ROOT}/Qwen3-VL/qwen-vl-finetune/scripts/sft_qwen3_8b_vref_55k.sh" "$@"
    ;;
  qwen35:sft)
    : "${MODEL_PATH:?Set MODEL_PATH to Qwen3.5-9B}"
    exec bash "${ROOT}/Qwen3.5-SFT/scripts/sft_qwen35_vref_55k.sh" "$@"
    ;;
  qwen3:rlvr)
    : "${MODEL_PATH:?Set MODEL_PATH to the Qwen3 SFT checkpoint}"
    run_id="${RUN_ID:-qwen3_sft_rlvr_12k}"
    run_root="${OUTPUT_ROOT:-${ROOT}/runs/qwen3_rlvr}"
    run_dir="${run_root}/${run_id}"
    mkdir -p "${run_dir}"
    export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
    python -m vref_stg.selected --mode materialize \
      --input "${DATA_ROOT}/selected/qwen3.jsonl" \
      --output "${run_dir}/selected_train_12k.jsonl" --data-root "${DATA_ROOT}" \
      > "${run_dir}/selection_materialization.json"
    generic="${ROOT}/TimeLens/scripts/vref_rlvr/run_vref_rlvr.sh"
    common=(--run-id "${run_id}" --output-root "${run_root}" \
      --data-root "${DATA_ROOT}" --data-path "${DATA_ROOT}/train.jsonl" \
      --durations-csv "${DATA_ROOT}/video_durations.csv" --model-path "${MODEL_PATH}" \
      --gpu-list "${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}")
    bash "${generic}" --stage preflight "${common[@]}"
    exec bash "${generic}" --stage train "${common[@]}" "$@"
    ;;
  qwen35:rlvr)
    : "${MODEL_PATH:?Set MODEL_PATH to the Qwen3.5 SFT checkpoint}"
    run_id="${RUN_ID:-qwen35_sft_rlvr_12k}"
    run_root="${OUTPUT_ROOT:-${ROOT}/runs/qwen35_rlvr}"
    run_dir="${run_root}/${run_id}"
    mkdir -p "${run_dir}"
    export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
    python -m vref_stg.selected --mode materialize \
      --input "${DATA_ROOT}/selected/qwen35.jsonl" \
      --output "${run_dir}/selected_train_12k.jsonl" --data-root "${DATA_ROOT}" \
      > "${run_dir}/selection_materialization.json"
    generic="${ROOT}/TimeLens/scripts/vref_rlvr/run_vref_rlvr_qwen35.sh"
    common=(--run-id "${run_id}" --output-root "${run_root}" \
      --data-root "${DATA_ROOT}" --data-path "${DATA_ROOT}/train.jsonl" \
      --durations-csv "${DATA_ROOT}/video_durations.csv" --model-path "${MODEL_PATH}")
    bash "${generic}" --stage preflight "${common[@]}"
    exec bash "${generic}" --stage train "${common[@]}" "$@"
    ;;
  *)
    echo "usage: MODEL_PATH=/path/to/base-or-sft bash scripts/train.sh {qwen3|qwen35} {sft|rlvr}" >&2
    exit 2
    ;;
esac
