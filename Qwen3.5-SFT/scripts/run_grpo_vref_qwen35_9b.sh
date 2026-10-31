#!/usr/bin/env bash
# Shared Qwen3.5 VREF GRPO trainer for 2, 8, 16, or 32 GPUs.

set -euo pipefail
if [[ -z "${PPU_SDK:-}" && -f /usr/local/PPU_SDK/envsetup.sh ]]; then
  export LIBRARY_PATH="${LIBRARY_PATH:-}"
  source /usr/local/PPU_SDK/envsetup.sh cuda
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${ROOT_DIR}/.." && pwd)"
MODEL_PATH="${MODEL_PATH:-}"
MANIFEST=""
OUTPUT_DIR=""
EXPECTED_SIZE=""
MAX_STEPS=188
SAVE_STEPS=25
SAVE_TOTAL_LIMIT=10
RUN_NAME="vref-qwen35-9b-rlvr"
RESUME=0
RETRY_FAILED_INIT=0
ENABLE_PLATEAU_STOP=1
ENABLE_REWARD_HEALTH_STOP=1
GLOBAL_PROMPT_BATCH_SIZE=64
NUM_GENERATIONS=8
NUM_NODES=1
NODE_RANK=0
LOCAL_DEVICES="${NPROC_PER_NODE:-16}"
MASTER_ADDR_FOR_TRAIN=""
REPORT_TO=tensorboard
SWANLAB_PROJECT_NAME="${VREF_SWANLAB_PROJECT:-${SWANLAB_PROJECT:-VREF-qwen35-rlvr}}"
PYTHON_BIN="${PYTHON_BIN:-python}"
SMOKE_NO_SAVE=0
POSITION_ENCODING_MODE="native_mrope"
TEMPORAL_ENCODING_CONFIG=""
SFT_TEMPLATE="qwen3_5"
VIDEO_FPS=2
VIDEO_MIN_FRAMES=4
VIDEO_MAX_FRAMES=448
VIDEO_TOTAL_TOKENS=14336

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-path) MODEL_PATH="$2"; shift 2 ;;
    --manifest) MANIFEST="$2"; shift 2 ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --expected-size) EXPECTED_SIZE="$2"; shift 2 ;;
    --max-steps) MAX_STEPS="$2"; shift 2 ;;
    --save-steps) SAVE_STEPS="$2"; shift 2 ;;
    --save-total-limit) SAVE_TOTAL_LIMIT="$2"; shift 2 ;;
    --global-prompt-batch-size) GLOBAL_PROMPT_BATCH_SIZE="$2"; shift 2 ;;
    --num-generations) NUM_GENERATIONS="$2"; shift 2 ;;
    --num-nodes) NUM_NODES="$2"; shift 2 ;;
    --node-rank) NODE_RANK="$2"; shift 2 ;;
    --local-devices) LOCAL_DEVICES="$2"; shift 2 ;;
    --master-addr) MASTER_ADDR_FOR_TRAIN="$2"; shift 2 ;;
    --report-to) REPORT_TO="$2"; shift 2 ;;
    --swanlab-project) SWANLAB_PROJECT_NAME="$2"; shift 2 ;;
    --run-name) RUN_NAME="$2"; shift 2 ;;
    --position-encoding-mode) POSITION_ENCODING_MODE="$2"; shift 2 ;;
    --temporal-encoding-config) TEMPORAL_ENCODING_CONFIG="$2"; shift 2 ;;
    --template) SFT_TEMPLATE="$2"; shift 2 ;;
    --fps) VIDEO_FPS="$2"; shift 2 ;;
    --min-frames) VIDEO_MIN_FRAMES="$2"; shift 2 ;;
    --max-frames) VIDEO_MAX_FRAMES="$2"; shift 2 ;;
    --total-tokens) VIDEO_TOTAL_TOKENS="$2"; shift 2 ;;
    --python-bin) PYTHON_BIN="$2"; shift 2 ;;
    --smoke-no-save) SMOKE_NO_SAVE=1; shift ;;
    --resume) RESUME=1; shift ;;
    --retry-failed-init) RETRY_FAILED_INIT=1; shift ;;
    --disable-plateau-stop) ENABLE_PLATEAU_STOP=0; shift ;;
    --disable-reward-health-stop) ENABLE_REWARD_HEALTH_STOP=0; shift ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

[[ "${NUM_NODES}" =~ ^[0-9]+$ && "${NODE_RANK}" =~ ^[0-9]+$ && "${LOCAL_DEVICES}" =~ ^[0-9]+$ ]] \
  && (( NUM_NODES >= 1 && NODE_RANK < NUM_NODES && LOCAL_DEVICES >= 1 )) || {
  echo "Expected positive --num-nodes and --local-devices, with 0 <= --node-rank < --num-nodes." >&2
  exit 2
}
if (( NUM_NODES > 1 )) && [[ -z "${MASTER_ADDR_FOR_TRAIN}" || "${MASTER_ADDR_FOR_TRAIN}" == "localhost" || "${MASTER_ADDR_FOR_TRAIN}" == "127.0.0.1" || -z "${VREF_SYNC_DIR:-}" ]]; then
  echo "Multi-node Qwen3.5 training requires a reachable --master-addr and shared VREF_SYNC_DIR." >&2
  exit 2
fi
NUM_DEVICES=$((NUM_NODES * LOCAL_DEVICES))
case "${REPORT_TO}" in
  tensorboard|swanlab|none) ;;
  *) echo "Unsupported report destination: ${REPORT_TO}" >&2; exit 2 ;;
esac

SAVE_STRATEGY=steps
if [[ "${SMOKE_NO_SAVE}" == "1" ]]; then
  SAVE_STRATEGY=no
fi
export VREF_SMOKE_NO_SAVE="${SMOKE_NO_SAVE}"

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

for required_name in MODEL_PATH MANIFEST OUTPUT_DIR EXPECTED_SIZE; do
  if [[ -z "${!required_name}" ]]; then
    echo "${required_name} is required." >&2
    exit 2
  fi
done
case "${LOCAL_DEVICES}" in
  2) default_gpu_ids="0,1" ;;
  8) default_gpu_ids="0,1,2,3,4,5,6,7" ;;
  16) default_gpu_ids="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15" ;;
  *) echo "Qwen3.5 RLVR supports 2, 8 or 16 local devices." >&2; exit 2 ;;
esac
case "${NUM_DEVICES}" in
  2|8|16|32) ;;
  *) echo "Qwen3.5 RLVR supports 2, 8, 16 or 32 global devices." >&2; exit 2 ;;
esac
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${default_gpu_ids}}"
export NPROC_PER_NODE="${LOCAL_DEVICES}"
export NNODES="${NUM_NODES}"
export NODE_RANK
if (( NUM_NODES > 1 )); then export MASTER_ADDR="${MASTER_ADDR_FOR_TRAIN}"; fi
IFS=',' read -r -a gpu_ids <<< "${CUDA_VISIBLE_DEVICES}"
if [[ ${#gpu_ids[@]} -ne ${LOCAL_DEVICES} ]]; then
  echo "Qwen3.5 RLVR expected ${LOCAL_DEVICES} visible GPUs: ${CUDA_VISIBLE_DEVICES}" >&2
  exit 2
fi
declare -A seen=()
for gpu_id in "${gpu_ids[@]}"; do
  if [[ -z "${gpu_id}" || -n "${seen[${gpu_id}]:-}" ]]; then
    echo "CUDA_VISIBLE_DEVICES must contain ${LOCAL_DEVICES} unique IDs." >&2
    exit 2
  fi
  seen["${gpu_id}"]=1
done
if [[ ! -s "${MODEL_PATH}/config.json" || ! -s "${MANIFEST}" ]]; then
  echo "Model or manifest is missing: ${MODEL_PATH}, ${MANIFEST}" >&2
  exit 2
fi
if [[ -n "${TEMPORAL_ENCODING_CONFIG}" && ! -s "${TEMPORAL_ENCODING_CONFIG}" ]]; then
  echo "Temporal encoding config is missing: ${TEMPORAL_ENCODING_CONFIG}" >&2
  exit 2
fi

GLOBAL_COMPLETION_BATCH_SIZE=$((GLOBAL_PROMPT_BATCH_SIZE * NUM_GENERATIONS))
if (( GLOBAL_COMPLETION_BATCH_SIZE % NUM_DEVICES != 0 )); then
  echo "Prompt batch x generations must be divisible by ${NUM_DEVICES}." >&2
  exit 2
fi
GRADIENT_ACCUMULATION_STEPS=$((GLOBAL_COMPLETION_BATCH_SIZE / NUM_DEVICES))
expected_gradient_accumulation=$((512 / NUM_DEVICES))
if (( GLOBAL_PROMPT_BATCH_SIZE == 64 && GRADIENT_ACCUMULATION_STEPS != expected_gradient_accumulation )); then
  echo "TimeLens global-batch parity requires gradient accumulation ${expected_gradient_accumulation}." >&2
  exit 2
fi

OUTPUT_DIR="$(realpath -m "${OUTPUT_DIR}")"
MODEL_PATH="$(realpath -m "${MODEL_PATH}")"
MANIFEST="$(realpath -m "${MANIFEST}")"
if [[ -n "${TEMPORAL_ENCODING_CONFIG}" ]]; then
  TEMPORAL_ENCODING_CONFIG="$(realpath -m "${TEMPORAL_ENCODING_CONFIG}")"
fi
TRAIN_VIEW="${OUTPUT_DIR}/vref_grpo_view.jsonl"
mark_config_failed() {
  if (( NUM_NODES > 1 && NODE_RANK == 0 )); then
    mkdir -p "${VREF_SYNC_DIR}"
    touch "${VREF_SYNC_DIR}/config.failed"
  fi
}
if (( NODE_RANK == 0 )) && [[ "${RESUME}" != "1" && -d "${OUTPUT_DIR}" ]] \
    && [[ -n "$(find "${OUTPUT_DIR}" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
  if [[ "${RETRY_FAILED_INIT}" != "1" ]] || compgen -G "${OUTPUT_DIR}/checkpoint-*" >/dev/null; then
    echo "Output directory is not empty; refusing to overwrite it: ${OUTPUT_DIR}" >&2
    mark_config_failed
    exit 2
  fi
  echo "Retrying an initialization-only failure in ${OUTPUT_DIR}; existing logs are preserved."
fi
if (( NODE_RANK == 0 )) && [[ "${RESUME}" == "1" ]] && ! compgen -G "${OUTPUT_DIR}/checkpoint-*" >/dev/null; then
  echo "Resume requested but no checkpoint exists: ${OUTPUT_DIR}" >&2
  mark_config_failed
  exit 2
fi
mkdir -p "${OUTPUT_DIR}"
if [[ "${REPORT_TO}" == "tensorboard" ]]; then mkdir -p "${OUTPUT_DIR}/tensorboard"; fi
export PYTHONPATH="${ROOT_DIR}:${TIMELENS_ROOT:-${REPO_ROOT}/TimeLens}:${PYTHONPATH:-}"
export PATH="$(dirname "${PYTHON_BIN}"):${PATH}"
if [[ "${REPORT_TO}" == "swanlab" ]]; then
  if [[ "${SWANLAB_MODE:-cloud}" == "cloud" && -z "${SWANLAB_API_KEY:-}" ]]; then
    echo "SWANLAB_API_KEY is required for cloud logging." >&2
    exit 2
  fi
  "${PYTHON_BIN}" -c 'import swanlab' >/dev/null 2>&1 || {
    echo "SwanLab is missing; run ${PYTHON_BIN} -m pip install --user 'swanlab==0.10.2' on each pod." >&2
    exit 2
  }
  export SWANLAB_LOG_DIR="${SWANLAB_LOG_DIR:-${OUTPUT_DIR}/swanlog}"
  unset SWANLAB_PROJECT
fi
export VREF_VISUAL_REWARD_ENABLED=0
REWARD_FUNCS=(vref_stg_qwen35 vref_tiou_qwen35 vref_bbox_qwen35 vref_format_qwen35)
REWARD_WEIGHTS=(1 0 0 0)

training_view_temporal_args=(--position-encoding-mode "${POSITION_ENCODING_MODE}")
if [[ -n "${TEMPORAL_ENCODING_CONFIG}" ]]; then
  training_view_temporal_args+=(--temporal-encoding-config "${TEMPORAL_ENCODING_CONFIG}")
fi
prepare_training_view() { "${PYTHON_BIN}" "${ROOT_DIR}/rlvr/prepare_training_view.py" \
  --input "${MANIFEST}" \
  --output "${TRAIN_VIEW}" \
  --expected-rows "${EXPECTED_SIZE}" \
  "${training_view_temporal_args[@]}"; }

parity_temporal_args=()
if [[ -n "${TEMPORAL_ENCODING_CONFIG}" ]]; then
  parity_temporal_args+=(--temporal-encoding-config "${TEMPORAL_ENCODING_CONFIG}")
fi
write_parity_report() { "${PYTHON_BIN}" "${ROOT_DIR}/rlvr/write_parity_report.py" \
  --output-dir "${OUTPUT_DIR}" \
  --model-path "${MODEL_PATH}" \
  --manifest "${MANIFEST}" \
  --max-steps "${MAX_STEPS}" \
  --save-steps "${SAVE_STEPS}" \
  --num-devices "${NUM_DEVICES}" \
  --global-prompt-batch-size "${GLOBAL_PROMPT_BATCH_SIZE}" \
  --num-generations "${NUM_GENERATIONS}" \
  --gradient-accumulation-steps "${GRADIENT_ACCUMULATION_STEPS}" \
  --plateau-stop "${ENABLE_PLATEAU_STOP}" \
  --reward-health-stop "${ENABLE_REWARD_HEALTH_STOP}" \
  --position-encoding-mode "${POSITION_ENCODING_MODE}" \
  --template "${SFT_TEMPLATE}" \
  --video-fps "${VIDEO_FPS}" \
  --min-video-frames "${VIDEO_MIN_FRAMES}" \
  --max-video-frames "${VIDEO_MAX_FRAMES}" \
  --video-total-tokens "${VIDEO_TOTAL_TOKENS}" \
  "${parity_temporal_args[@]}" \
  --resume "${RESUME}"; }

if (( NODE_RANK == 0 )); then
  if ! prepare_training_view || ! write_parity_report; then
    if (( NUM_NODES > 1 )); then mkdir -p "${VREF_SYNC_DIR}"; touch "${VREF_SYNC_DIR}/config.failed"; fi
    exit 1
  fi
fi

export PYTHONPATH="${ROOT_DIR}/runtime_patches:${PYTHONPATH}"

export QWEN35_DISABLE_VLLM=1
export FORCE_QWENVL_VIDEO_READER="${FORCE_QWENVL_VIDEO_READER:-decord}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export IMAGE_MIN_TOKEN_NUM="${IMAGE_MIN_TOKEN_NUM:-16}"
export IMAGE_MAX_TOKEN_NUM="${IMAGE_MAX_TOKEN_NUM:-576}"
export VIDEO_MIN_TOKEN_NUM=64
export VIDEO_MAX_TOKEN_NUM="${VIDEO_TOTAL_TOKENS}"
export VIDEO_TOTAL_TOKEN_NUM="${VIDEO_TOTAL_TOKENS}"
export FPS="${VIDEO_FPS}"
export FPS_MIN_FRAMES="${VIDEO_MIN_FRAMES}"
export FPS_MAX_FRAMES="${VIDEO_MAX_FRAMES}"
export MODEL_SEQ_LEN=$(((VIDEO_TOTAL_TOKEN_NUM * 10 + 8) / 9))
export VREF_REWARD_HEALTH_STOP="${ENABLE_REWARD_HEALTH_STOP}"
export MASTER_PORT="${VREF_MASTER_PORT:-${MASTER_PORT:-29720}}"

callbacks=(vref_integrity_qwen35)
external_plugins=("${ROOT_DIR}/rlvr/vref_plugin.py")
if [[ "${POSITION_ENCODING_MODE}" == "timelens_interleaved" ]]; then
  external_plugins+=("${ROOT_DIR}/positional_encoding/swift_plugin.py")
  callbacks+=(qwen35_temporal_manifest)
  output_temporal_config="${OUTPUT_DIR}/temporal_encoding.json"
  if (( NODE_RANK == 0 )); then
    if [[ -s "${output_temporal_config}" ]] && ! cmp -s "${TEMPORAL_ENCODING_CONFIG}" "${output_temporal_config}"; then
      echo "Existing RLVR temporal encoding config does not match the SFT checkpoint." >&2
      if (( NUM_NODES > 1 )); then mkdir -p "${VREF_SYNC_DIR}"; touch "${VREF_SYNC_DIR}/config.failed"; fi
      exit 2
    fi
    cp "${TEMPORAL_ENCODING_CONFIG}" "${output_temporal_config}" || {
      mark_config_failed
      exit 1
    }
  fi
  TEMPORAL_ENCODING_CONFIG="${output_temporal_config}"
  export TEMPORAL_ENCODING_CONFIG
fi
if (( NUM_NODES > 1 )); then
  if (( NODE_RANK == 0 )); then
    mkdir -p "${VREF_SYNC_DIR}"
    touch "${VREF_SYNC_DIR}/config.ready"
  else
    for (( second=0; second<${VREF_SYNC_TIMEOUT_SECONDS:-600}; second++ )); do
      [[ -f "${VREF_SYNC_DIR}/config.ready" ]] && break
      [[ -f "${VREF_SYNC_DIR}/config.failed" ]] && { echo "Master failed to prepare the training config." >&2; exit 1; }
      sleep 1
    done
    [[ -f "${VREF_SYNC_DIR}/config.ready" ]] || { echo "Timed out waiting for the training config." >&2; exit 1; }
  fi
fi
if [[ "${ENABLE_PLATEAU_STOP}" == "1" ]]; then
  callbacks+=(vref_plateau_qwen35)
fi
swift_args=(
  rlhf
  --rlhf_type grpo
  --model "${MODEL_PATH}"
  --check_model false
  --dataset "${TRAIN_VIEW}"
  --external_plugins "${external_plugins[@]}"
  --template "${SFT_TEMPLATE}"
  --reward_funcs "${REWARD_FUNCS[@]}"
  --reward_weights "${REWARD_WEIGHTS[@]}"
  --callbacks "${callbacks[@]}"
  --use_vllm false
  --async_generate false
  --tuner_type full
  --freeze_vit true
  --freeze_aligner false
  --freeze_llm false
  --add_non_thinking_prefix true
  --torch_dtype bfloat16
  --num_train_epochs 1
  --max_steps "${MAX_STEPS}"
  --per_device_train_batch_size 1
  --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}"
  # Match the Qwen3-VL RLVR rollout schedule: generate one local micro-batch,
  # then retain the requested global update batch through gradient accumulation.
  --steps_per_generation 1
  --num_generations "${NUM_GENERATIONS}"
  --num_iterations 1
  --temperature 1.0
  --top_p 1.0
  --loss_type bnpo
  --scale_rewards none
  --importance_sampling_level token
  --epsilon 0.2
  --beta 0.0
  --max_completion_length 128
  --max_length 65536
  --truncation_strategy delete
  --split_dataset_ratio 0
  --dataset_shuffle true
  --lazy_tokenize true
  --packing false
  --group_by_length false
  --learning_rate 1e-6
  --weight_decay 0
  --warmup_ratio 0
  --max_grad_norm 1
  --lr_scheduler_type constant
  --gradient_checkpointing true
  --gradient_checkpointing_kwargs '{"use_reentrant":false}'
  --torch_empty_cache_steps 1
  --dataset_num_proc 8
  --dataloader_num_workers 2
  --eval_strategy no
  --save_strategy "${SAVE_STRATEGY}"
  --save_steps "${SAVE_STEPS}"
  --save_total_limit "${SAVE_TOTAL_LIMIT}"
  --logging_steps 1
  --log_completions true
  --output_dir "${OUTPUT_DIR}"
  --add_version false
  --deepspeed zero1
  --attn_impl flash_attention_2
  --ddp_timeout 14400
  --seed 42
  --report_to "${REPORT_TO}"
  --logging_dir "${SWANLAB_LOG_DIR:-${OUTPUT_DIR}/tensorboard}"
  --run_name "${RUN_NAME}"
)
if [[ "${REPORT_TO}" == "swanlab" ]]; then
  swift_args+=(--swanlab_project "${SWANLAB_PROJECT_NAME}" --swanlab_mode "${SWANLAB_MODE:-cloud}" --swanlab_exp_name "${RUN_NAME}")
fi
if [[ "${RESUME}" == "1" ]]; then
  latest_checkpoint="$(find "${OUTPUT_DIR}" -maxdepth 1 -type d -name 'checkpoint-*' | sort -V | tail -1)"
  export RESUME_FROM_CHECKPOINT="${latest_checkpoint}"
  swift_args+=(--resume_from_checkpoint "${latest_checkpoint}")
fi

echo "Qwen3.5 RLVR: ${NUM_NODES} nodes x ${LOCAL_DEVICES} GPUs = ${NUM_DEVICES} GPUs, ${GLOBAL_PROMPT_BATCH_SIZE} prompts, ${NUM_GENERATIONS} generations, grad-accum ${GRADIENT_ACCUMULATION_STEPS}"
if [[ "${VREF_LAUNCH_DRY_RUN:-0}" == "1" ]]; then
  printf 'swift launcher: NPROC_PER_NODE=%s NNODES=%s NODE_RANK=%s MASTER_ADDR=%s MASTER_PORT=%s\n' \
    "${NPROC_PER_NODE}" "${NNODES}" "${NODE_RANK}" "${MASTER_ADDR:-localhost}" "${MASTER_PORT}"
  printf 'swift command:'; printf ' %q' swift "${swift_args[@]}"; printf '\n'
  exit 0
fi
TRAIN_LOG="${OUTPUT_DIR}/train.log"
if (( NUM_NODES > 1 )); then TRAIN_LOG="${OUTPUT_DIR}/train_node${NODE_RANK}.log"; fi
swift "${swift_args[@]}" 2>&1 | tee -a "${TRAIN_LOG}"
