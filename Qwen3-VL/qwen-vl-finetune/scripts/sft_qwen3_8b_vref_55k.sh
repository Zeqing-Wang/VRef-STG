#!/usr/bin/env bash
# Qwen3-VL-8B full-epoch training on VRef-STG-55K.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
RELEASE_ROOT="$(cd "${ROOT_DIR}/../.." && pwd)"
cd "${ROOT_DIR}"
if [[ -z "${PPU_SDK:-}" && -f /usr/local/PPU_SDK/envsetup.sh ]]; then
  export LIBRARY_PATH="${LIBRARY_PATH:-}"
  source /usr/local/PPU_SDK/envsetup.sh cuda
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export QWEN_SLOW_PREPROCESS_SEC="${QWEN_SLOW_PREPROCESS_SEC:-200.0}"
export QWEN_SLOW_SAMPLE_SEC="${QWEN_SLOW_SAMPLE_SEC:-200.0}"
export SWANLAB_PROJECT="${SWANLAB_PROJECT:-VRef-STG-Qwen3-SFT}"
export SWANLAB_LOG_DIR="${SWANLAB_LOG_DIR:-./swanlog}"
export SWANLAB_MODE="${SWANLAB_MODE:-cloud}"

MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29566}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to the Qwen3-VL-8B-Instruct base model}"
DATA_ROOT="${DATA_ROOT:-${RELEASE_ROOT}/../VRef-STG-55K}"
ANNOTATION_PATH="${ANNOTATION_PATH:-${DATA_ROOT}/train.jsonl}"
DATASET_USE="${DATASET_USE:-vref_stg_55k}"
export VREF_DATA_ROOT="${DATA_ROOT}" VREF_TRAIN_ANNOTATION="${ANNOTATION_PATH}"
EXPECTED_ROWS="${EXPECTED_ROWS:-54844}"
EXPECTED_NEGATIVES="${EXPECTED_NEGATIVES:-9141}"
EXPECTED_BBOX_COUNT="${EXPECTED_BBOX_COUNT:-2}"
GPU_LEASE_SCRIPT="${GPU_LEASE_SCRIPT:-}"
OUTPUT_DIR="${OUTPUT_DIR:-${RELEASE_ROOT}/runs/qwen3_sft}"
RUN_NAME="${RUN_NAME:-$(basename "${OUTPUT_DIR}")}"
MAX_STEPS="${MAX_STEPS:--1}"
SAVE_STEPS="${SAVE_STEPS:-250}"
NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-1}"
DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-2}"
REPORT_TO="${REPORT_TO:-none}"
DEEPSPEED="${DEEPSPEED:-./scripts/zero3.json}"
RUN_PREFLIGHT="${RUN_PREFLIGHT:-1}"

IMAGE_MIN_PIXELS=$((16 * 28 * 28))
IMAGE_MAX_PIXELS=$((576 * 28 * 28))
VIDEO_MIN_PIXELS=$((64 * 32 * 32))
VIDEO_MAX_PIXELS=$((14336 * 32 * 32))
VIDEO_MAX_FRAMES="${VIDEO_MAX_FRAMES:-448}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"

mkdir -p "${OUTPUT_DIR}"
TRAIN_LOG="${TRAIN_LOG:-${OUTPUT_DIR}/train.log}"
PREFLIGHT_REPORT="${PREFLIGHT_REPORT:-${OUTPUT_DIR}/preflight.json}"

if [[ ",${REPORT_TO}," == *",swanlab,"* ]] && [[ -z "${SWANLAB_API_KEY:-}" ]]; then
  echo "REPORT_TO includes swanlab but SWANLAB_API_KEY is not set." >&2
  exit 1
fi

if [[ "${RUN_PREFLIGHT}" == "1" ]]; then
  python scripts/preflight_qwen3vl_vref.py \
    --annotation "${ANNOTATION_PATH}" \
    --data-root "${DATA_ROOT}" \
    --model "${MODEL_PATH}" \
    --expected-rows "${EXPECTED_ROWS}" \
    --expected-negatives "${EXPECTED_NEGATIVES}" \
    --expected-bbox-count "${EXPECTED_BBOX_COUNT}" \
    --report "${PREFLIGHT_REPORT}"
fi

echo "================================================================"
echo "Qwen3-VL-8B VRef-STG-55K training"
echo "Dataset    : ${DATASET_USE} (${EXPECTED_ROWS} samples)"
echo "Annotation : ${ANNOTATION_PATH}"
echo "Model      : ${MODEL_PATH}"
echo "Output     : ${OUTPUT_DIR}"
echo "SwanLab    : ${SWANLAB_PROJECT} / ${RUN_NAME}"
echo "Video      : 2 fps, 4-448 frames, ${VIDEO_MIN_PIXELS}-${VIDEO_MAX_PIXELS} pixels"
echo "Log        : ${TRAIN_LOG}"
echo "================================================================"

set +e
gpu_prefix=()
if [[ -n "${GPU_LEASE_SCRIPT}" ]]; then
  gpu_prefix=("${GPU_LEASE_SCRIPT}" run --)
fi
"${gpu_prefix[@]}" torchrun \
  --nproc_per_node="${NPROC_PER_NODE}" \
  --master_addr="${MASTER_ADDR}" \
  --master_port="${MASTER_PORT}" \
  qwenvl/train/train_qwen.py \
  --deepspeed "${DEEPSPEED}" \
  --model_name_or_path "${MODEL_PATH}" \
  --dataset_use "${DATASET_USE}" \
  --data_flatten False \
  --data_packing False \
  --tune_mm_vision False \
  --tune_mm_mlp True \
  --tune_mm_llm True \
  --bf16 \
  --output_dir "${OUTPUT_DIR}" \
  --num_train_epochs "${NUM_TRAIN_EPOCHS}" \
  --max_steps "${MAX_STEPS}" \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps "${GRAD_ACCUM}" \
  --min_pixels "${IMAGE_MIN_PIXELS}" \
  --max_pixels "${IMAGE_MAX_PIXELS}" \
  --video_fps 2 \
  --video_min_frames 4 \
  --video_max_frames "${VIDEO_MAX_FRAMES}" \
  --video_min_pixels "${VIDEO_MIN_PIXELS}" \
  --video_max_pixels "${VIDEO_MAX_PIXELS}" \
  --eval_strategy no \
  --save_strategy steps \
  --save_steps "${SAVE_STEPS}" \
  --save_total_limit 2 \
  --learning_rate 1e-5 \
  --weight_decay 0 \
  --warmup_ratio 0.03 \
  --max_grad_norm 1 \
  --lr_scheduler_type cosine \
  --logging_steps 1 \
  --model_max_length 65536 \
  --gradient_checkpointing \
  --dataloader_num_workers "${DATALOADER_NUM_WORKERS}" \
  --ddp_timeout 14400 \
  --run_name "${RUN_NAME}" \
  --report_to "${REPORT_TO}" \
  2>&1 | tee -a "${TRAIN_LOG}"
status=${PIPESTATUS[0]}
set -e

if (( status != 0 )); then
  echo "Training failed with status ${status}; see ${TRAIN_LOG}." >&2
  exit "${status}"
fi
echo "Training complete: ${OUTPUT_DIR}"
