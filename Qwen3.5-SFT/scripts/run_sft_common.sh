#!/usr/bin/env bash
# Shared Qwen3.5-9B VREF full-parameter SFT entrypoint.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

: "${DATASET_KEY:?DATASET_KEY must be set by a launcher}"
: "${ANNOTATION_PATH:?ANNOTATION_PATH must be set by a launcher}"
: "${EXPECTED_ROWS:?EXPECTED_ROWS must be set by a launcher}"
: "${EXPECTED_NEGATIVES:?EXPECTED_NEGATIVES must be set by a launcher}"
: "${OUTPUT_DIR:?OUTPUT_DIR must be set by a launcher}"
: "${RUN_NAME:?RUN_NAME must be set by a launcher}"
: "${MASTER_PORT:?MASTER_PORT must be set by a launcher}"

DATA_ROOT="${DATA_ROOT:-${ROOT_DIR}/../../VRef-STG-55K}"
PREPARED_ROOT="${PREPARED_ROOT:-${DATA_ROOT}/ms_swift_qwen35}"
PREPARED_PATH="${PREPARED_PATH:-${PREPARED_ROOT}/${DATASET_KEY}.jsonl}"
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to the Qwen3.5-9B base model}"
MAX_LENGTH="${MAX_LENGTH:-65536}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-4}"
PREPARE_SCRIPT="${PREPARE_SCRIPT:-${SCRIPT_DIR}/prepare_mm_sft_ms_swift.py}"
PREPARE_WORLD_SIZE="${PREPARE_WORLD_SIZE:-}"
PREPARE_HOMOGENEOUS="${PREPARE_HOMOGENEOUS:-0}"
PREPARE_SEED="${PREPARE_SEED:-42}"
EXPECTED_BBOX_COUNT="${EXPECTED_BBOX_COUNT:-2}"
GPU_LEASE_SCRIPT="${GPU_LEASE_SCRIPT:-}"
DATASET_SHUFFLE="${DATASET_SHUFFLE:-}"
TRAIN_DATALOADER_SHUFFLE="${TRAIN_DATALOADER_SHUFFLE:-}"
POSITION_ENCODING_MODE="${POSITION_ENCODING_MODE:-native_mrope}"
SFT_TEMPLATE="${SFT_TEMPLATE:-}"
EXTRA_EXTERNAL_PLUGINS="${EXTRA_EXTERNAL_PLUGINS:-}"
ENABLE_TEMPORAL_MANIFEST_CALLBACK="${ENABLE_TEMPORAL_MANIFEST_CALLBACK:-0}"
SMOKE_DISABLE_CHECKPOINTS="${SMOKE_DISABLE_CHECKPOINTS:-0}"
TRAIN_SEED="${TRAIN_SEED:-42}"

case "${POSITION_ENCODING_MODE}" in
  native_mrope|timelens_interleaved) ;;
  *)
    echo "Unsupported POSITION_ENCODING_MODE: ${POSITION_ENCODING_MODE}" >&2
    exit 2
    ;;
esac
if [[ "${POSITION_ENCODING_MODE}" == "timelens_interleaved" ]] \
    && [[ "${SFT_TEMPLATE}" != "qwen3_5_timelens_interleaved" ]]; then
  echo "timelens_interleaved requires SFT_TEMPLATE=qwen3_5_timelens_interleaved" >&2
  exit 2
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT
export PYTHONPATH="${ROOT_DIR}/runtime_patches:${ROOT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export FORCE_QWENVL_VIDEO_READER="${FORCE_QWENVL_VIDEO_READER:-torchcodec}"
export TORCHCODEC_NUM_THREADS="${TORCHCODEC_NUM_THREADS:-2}"
export IMAGE_MIN_TOKEN_NUM="${IMAGE_MIN_TOKEN_NUM:-16}"
export IMAGE_MAX_TOKEN_NUM="${IMAGE_MAX_TOKEN_NUM:-576}"
export VIDEO_MIN_TOKEN_NUM="${VIDEO_MIN_TOKEN_NUM:-64}"
export VIDEO_MAX_TOKEN_NUM="${VIDEO_MAX_TOKEN_NUM:-10240}"
export VIDEO_TOTAL_TOKEN_NUM="${VIDEO_TOTAL_TOKEN_NUM:-10240}"
export FPS="${FPS:-2.5}"
export FPS_MIN_FRAMES="${FPS_MIN_FRAMES:-4}"
export FPS_MAX_FRAMES="${FPS_MAX_FRAMES:-320}"
# qwen-vl-utils reserves 90% of MODEL_SEQ_LEN for all video frames. Keep the
# video budget independently of the 65,536 text context. Its TorchCodec reader
# uses linspace over [start_frame, end_frame], so the cap reduces temporal
# density for long videos without truncating their beginning or end. The
# 10,240-token budget is shared across the sampled frames, raising both the
# temporal density and per-frame resolution within the tested memory envelope.
export MODEL_SEQ_LEN="${MODEL_SEQ_LEN:-$(((VIDEO_TOTAL_TOKEN_NUM * 10 + 8) / 9))}"

NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-1}"
MAX_STEPS="${MAX_STEPS:--1}"
SAVE_STEPS="${SAVE_STEPS:-250}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-2}"
DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-2}"
DATASET_NUM_PROC="${DATASET_NUM_PROC:-8}"
TORCH_EMPTY_CACHE_STEPS="${TORCH_EMPTY_CACHE_STEPS:-1}"
DATASET_SAMPLE="${DATASET_SAMPLE:-}"
REPORT_TO="${REPORT_TO:-none}"
RUN_PREFLIGHT="${RUN_PREFLIGHT:-1}"
RUN_TEMPLATE_SMOKE="${RUN_TEMPLATE_SMOKE:-0}"
RESUME_FROM_CHECKPOINT="${RESUME_FROM_CHECKPOINT:-}"
export SWANLAB_PROJECT="${SWANLAB_PROJECT:-VREF-qwen35-training}"
export SWANLAB_LOG_DIR="${SWANLAB_LOG_DIR:-${ROOT_DIR}/swanlog}"
export SWANLAB_MODE="${SWANLAB_MODE:-cloud}"

OUTPUT_DIR="$(realpath -m "${OUTPUT_DIR}")"
ANNOTATION_PATH="$(realpath -m "${ANNOTATION_PATH}")"
PREPARED_PATH="$(realpath -m "${PREPARED_PATH}")"
MODEL_PATH="$(realpath -m "${MODEL_PATH}")"

if [[ -d "${OUTPUT_DIR}" ]] && find "${OUTPUT_DIR}" -mindepth 1 -maxdepth 1 -print -quit | grep -q . \
    && [[ -z "${RESUME_FROM_CHECKPOINT}" ]]; then
  echo "Output directory is not empty; set RESUME_FROM_CHECKPOINT or choose another OUTPUT_DIR: ${OUTPUT_DIR}" >&2
  exit 1
fi
if [[ -n "${RESUME_FROM_CHECKPOINT}" ]] && [[ ! -d "${RESUME_FROM_CHECKPOINT}" ]]; then
  echo "RESUME_FROM_CHECKPOINT is not a directory: ${RESUME_FROM_CHECKPOINT}" >&2
  exit 1
fi
if [[ ",${REPORT_TO}," == *",swanlab,"* ]] && [[ -z "${SWANLAB_API_KEY:-}" ]]; then
  echo "REPORT_TO includes swanlab but SWANLAB_API_KEY is not set." >&2
  exit 1
fi

prepare_args=(
  --input "${ANNOTATION_PATH}"
  --output "${PREPARED_PATH}"
  --data-root "${DATA_ROOT}"
  --expected-rows "${EXPECTED_ROWS}"
  --expected-negatives "${EXPECTED_NEGATIVES}"
  --expected-bbox-count "${EXPECTED_BBOX_COUNT}"
)
if [[ -n "${PREPARE_WORLD_SIZE}" ]]; then
  prepare_args+=(--pad-world-size "${PREPARE_WORLD_SIZE}")
fi
if [[ "${PREPARE_HOMOGENEOUS}" == "1" ]]; then
  prepare_args+=(--homogeneous-modalities --seed "${PREPARE_SEED}")
fi
python "${PREPARE_SCRIPT}" "${prepare_args[@]}"

mkdir -p "${OUTPUT_DIR}"
TRAIN_LOG="${TRAIN_LOG:-${OUTPUT_DIR}/train.log}"
PREFLIGHT_REPORT="${PREFLIGHT_REPORT:-${OUTPUT_DIR}/preflight.json}"
export TEMPORAL_ENCODING_CONFIG="${TEMPORAL_ENCODING_CONFIG:-${OUTPUT_DIR}/temporal_encoding.json}"

python "${ROOT_DIR}/positional_encoding/temporal_config.py" write \
  --output "${TEMPORAL_ENCODING_CONFIG}" \
  --mode "${POSITION_ENCODING_MODE}" \
  --template "${SFT_TEMPLATE:-qwen3_5}" \
  --model "${MODEL_PATH}" \
  --annotation "${ANNOTATION_PATH}" \
  --prepared "${PREPARED_PATH}" \
  --rows "${EXPECTED_ROWS}" \
  --negatives "${EXPECTED_NEGATIVES}" \
  --fps "${FPS}" \
  --min-frames "${FPS_MIN_FRAMES}" \
  --max-frames "${FPS_MAX_FRAMES}" \
  --total-tokens "${VIDEO_TOTAL_TOKEN_NUM}" \
  --model-seq-len "${MODEL_SEQ_LEN}" >/dev/null

run_gpu_command() {
  if [[ -n "${GPU_LEASE_SCRIPT}" ]]; then
    "${GPU_LEASE_SCRIPT}" run -- "$@"
  else
    "$@"
  fi
}

if [[ "${RUN_PREFLIGHT}" == "1" ]]; then
  run_gpu_command python "${SCRIPT_DIR}/check_qwen35_runtime.py" \
    --model "${MODEL_PATH}" \
    --min-gpus "${NPROC_PER_NODE}" \
    --report "${PREFLIGHT_REPORT}"
fi
if [[ "${RUN_TEMPLATE_SMOKE}" == "1" ]]; then
  template_args=(
    --dataset "${PREPARED_PATH}"
    --model "${MODEL_PATH}"
    --report "${OUTPUT_DIR}/template_smoke.json"
    --position-encoding-mode "${POSITION_ENCODING_MODE}"
  )
  if [[ -n "${SFT_TEMPLATE}" ]]; then
    template_args+=(--template "${SFT_TEMPLATE}")
  fi
  if [[ -n "${EXTRA_EXTERNAL_PLUGINS}" ]]; then
    read -r -a template_plugins <<< "${EXTRA_EXTERNAL_PLUGINS}"
    template_args+=(--external-plugins "${template_plugins[@]}")
  fi
  if (( EXPECTED_NEGATIVES > 0 )); then
    template_args+=(--require-negative)
  fi
  run_gpu_command python "${SCRIPT_DIR}/smoke_template.py" "${template_args[@]}"
fi

DATASET_ARG="${PREPARED_PATH}"
if [[ -n "${DATASET_SAMPLE}" ]]; then
  if ! [[ "${DATASET_SAMPLE}" =~ ^[1-9][0-9]*$ ]]; then
    echo "DATASET_SAMPLE must be a positive integer: ${DATASET_SAMPLE}" >&2
    exit 1
  fi
  DATASET_ARG+="#${DATASET_SAMPLE}"
fi

swift_args=(
  sft
  --model "${MODEL_PATH}"
  --check_model false
  --dataset "${DATASET_ARG}"
  --load_from_cache_file true
  --strict true
  --tuner_type full
  --freeze_vit true
  --freeze_aligner false
  --freeze_llm false
  --add_non_thinking_prefix true
  --loss_scale ignore_empty_think
  --torch_dtype bfloat16
  --num_train_epochs "${NUM_TRAIN_EPOCHS}"
  --max_steps "${MAX_STEPS}"
  --seed "${TRAIN_SEED}"
  --data_seed "${TRAIN_SEED}"
  --per_device_train_batch_size 1
  --per_device_eval_batch_size 1
  --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}"
  --split_dataset_ratio 0
  --lazy_tokenize true
  --packing false
  --group_by_length false
  --learning_rate 1e-5
  --weight_decay 0
  --warmup_ratio 0.03
  --max_grad_norm 1
  --lr_scheduler_type cosine
  --max_length "${MAX_LENGTH}"
  --gradient_checkpointing true
  --gradient_checkpointing_kwargs '{"use_reentrant":false}'
  --torch_empty_cache_steps "${TORCH_EMPTY_CACHE_STEPS}"
  --dataset_num_proc "${DATASET_NUM_PROC}"
  --dataloader_num_workers "${DATALOADER_NUM_WORKERS}"
  --eval_strategy no
  --save_steps "${SAVE_STEPS}"
  --save_total_limit "${SAVE_TOTAL_LIMIT}"
  --logging_steps 1
  --output_dir "${OUTPUT_DIR}"
  --add_version false
  --deepspeed zero3
  --attn_impl flash_attention_2
  --ddp_timeout 14400
  --report_to "${REPORT_TO}"
  --run_name "${RUN_NAME}"
)
external_plugin_args=(--external_plugins "${SCRIPT_DIR}/final_checkpoint_plugin.py")
if [[ -n "${EXTRA_EXTERNAL_PLUGINS}" ]]; then
  read -r -a extra_plugins <<< "${EXTRA_EXTERNAL_PLUGINS}"
  external_plugin_args+=("${extra_plugins[@]}")
fi
swift_args+=("${external_plugin_args[@]}")
if [[ -n "${SFT_TEMPLATE}" ]]; then
  swift_args+=(--template "${SFT_TEMPLATE}")
fi
if [[ "${SMOKE_DISABLE_CHECKPOINTS}" == "1" ]]; then
  swift_args+=(--save_strategy no)
else
  swift_args+=(--save_strategy steps --callbacks qwen35_save_final)
  if [[ "${ENABLE_TEMPORAL_MANIFEST_CALLBACK}" == "1" ]]; then
    swift_args+=(qwen35_temporal_manifest)
  fi
fi
if [[ -n "${TRAIN_DATALOADER_SHUFFLE}" ]]; then
  swift_args+=(--train_dataloader_shuffle "${TRAIN_DATALOADER_SHUFFLE}")
fi
if [[ -n "${DATASET_SHUFFLE}" ]]; then
  swift_args+=(--dataset_shuffle "${DATASET_SHUFFLE}")
fi
if [[ -n "${RESUME_FROM_CHECKPOINT}" ]]; then
  swift_args+=(--resume_from_checkpoint "$(realpath -m "${RESUME_FROM_CHECKPOINT}")")
fi

echo "================================================================"
echo "Qwen3.5-9B VREF full-parameter SFT"
echo "Dataset    : ${DATASET_KEY} (${EXPECTED_ROWS} rows; ${EXPECTED_NEGATIVES} negative)"
echo "Prepared   : ${PREPARED_PATH}"
echo "Model      : ${MODEL_PATH}"
echo "Output     : ${OUTPUT_DIR}"
echo "Batch      : ${NPROC_PER_NODE} GPU x 1 x grad-accum ${GRADIENT_ACCUMULATION_STEPS} = $((NPROC_PER_NODE * GRADIENT_ACCUMULATION_STEPS))"
echo "Video      : ${FPS} fps, ${FPS_MIN_FRAMES}-${FPS_MAX_FRAMES} frames, ${VIDEO_TOTAL_TOKEN_NUM} total tokens"
echo "Temporal   : ${POSITION_ENCODING_MODE} (template=${SFT_TEMPLATE:-qwen3_5})"
echo "Manifest   : ${TEMPORAL_ENCODING_CONFIG}"
echo "Coverage   : full-duration uniform sampling; allocator cache every ${TORCH_EMPTY_CACHE_STEPS} step(s)"
echo "Max length : ${MAX_LENGTH}"
echo "Log        : ${TRAIN_LOG}"
echo "================================================================"

set +e
run_gpu_command swift "${swift_args[@]}" 2>&1 | tee -a "${TRAIN_LOG}"
status=${PIPESTATUS[0]}
set -e
if (( status != 0 )); then
  echo "Training failed with status ${status}; see ${TRAIN_LOG}." >&2
  exit "${status}"
fi
echo "Training complete: ${OUTPUT_DIR}"
