#!/usr/bin/env bash

set -euo pipefail
if [[ -z "${PPU_SDK:-}" && -f /usr/local/PPU_SDK/envsetup.sh ]]; then
  export LIBRARY_PATH="${LIBRARY_PATH:-}"
  source /usr/local/PPU_SDK/envsetup.sh cuda
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

MODEL_PATH="${MODEL_PATH:-}"
MANIFEST=""
OUTPUT_DIR=""
NUM_DEVICES=8
NUM_NODES=1
NODE_RANK=0
LOCAL_DEVICES=""
DIST_MASTER_ADDR=""
GLOBAL_PROMPT_BATCH_SIZE=64
BATCH_PER_DEVICE=1
NUM_GENERATIONS=8
MAX_STEPS=188
SAVE_STEPS=25
SAVE_TOTAL_LIMIT=10
MAX_FRAMES=448
MASTER_PORT="${VREF_MASTER_PORT:-${MASTER_PORT:-29618}}"
DEEPSPEED_CONFIG="scripts/zero1.json"
DEEPSPEED_CONFIG_EXPLICIT=0
PYTHON_BIN="${PYTHON_BIN:-python}"
SMOKE_NO_SAVE=0
RESUME=0
ENABLE_PLATEAU_STOP=1
ENABLE_REWARD_HEALTH_STOP=1
RUN_NAME="vref-qwen3vl-8b-rlvr"
REPORT_TO="tensorboard"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-path) MODEL_PATH="$2"; shift 2 ;;
    --manifest) MANIFEST="$2"; shift 2 ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --num-devices) NUM_DEVICES="$2"; shift 2 ;;
    --num-nodes) NUM_NODES="$2"; shift 2 ;;
    --node-rank) NODE_RANK="$2"; shift 2 ;;
    --local-devices) LOCAL_DEVICES="$2"; shift 2 ;;
    --master-addr) DIST_MASTER_ADDR="$2"; shift 2 ;;
    --global-prompt-batch-size|--global-batch-size) GLOBAL_PROMPT_BATCH_SIZE="$2"; shift 2 ;;
    --batch-per-device) BATCH_PER_DEVICE="$2"; shift 2 ;;
    --num-generations) NUM_GENERATIONS="$2"; shift 2 ;;
    --max-steps) MAX_STEPS="$2"; shift 2 ;;
    --save-steps) SAVE_STEPS="$2"; shift 2 ;;
    --save-total-limit) SAVE_TOTAL_LIMIT="$2"; shift 2 ;;
    --max-frames) MAX_FRAMES="$2"; shift 2 ;;
    --deepspeed-config) DEEPSPEED_CONFIG="$2"; DEEPSPEED_CONFIG_EXPLICIT=1; shift 2 ;;
    --python-bin) PYTHON_BIN="$2"; shift 2 ;;
    --resume) RESUME=1; shift ;;
    --disable-plateau-stop) ENABLE_PLATEAU_STOP=0; shift ;;
    --disable-reward-health-stop) ENABLE_REWARD_HEALTH_STOP=0; shift ;;
    --run-name) RUN_NAME="$2"; shift 2 ;;
    --report-to) REPORT_TO="$2"; shift 2 ;;
    --smoke-no-save) SMOKE_NO_SAVE=1; shift ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

LOCAL_DEVICES="${LOCAL_DEVICES:-${NUM_DEVICES}}"
for value in "${NUM_DEVICES}" "${NUM_NODES}" "${NODE_RANK}" "${LOCAL_DEVICES}"; do
  [[ "${value}" =~ ^[0-9]+$ ]] || { echo "Device and node counts must be nonnegative integers." >&2; exit 2; }
done
if (( NUM_NODES < 1 || LOCAL_DEVICES < 1 || NUM_DEVICES != NUM_NODES * LOCAL_DEVICES || NODE_RANK >= NUM_NODES )); then
  echo "Expected num-devices = num-nodes * local-devices and 0 <= node-rank < num-nodes." >&2
  exit 2
fi
if (( NUM_NODES > 1 )) && [[ -z "${DIST_MASTER_ADDR}" || "${DIST_MASTER_ADDR}" == "127.0.0.1" || -z "${VREF_SYNC_DIR:-}" ]]; then
  echo "Multi-node training requires a reachable --master-addr and shared VREF_SYNC_DIR." >&2
  exit 2
fi
if [[ "${REPORT_TO}" == "swanlab" ]]; then
  "${PYTHON_BIN}" -c 'import swanlab' >/dev/null || {
    echo "SwanLab is missing from ${PYTHON_BIN}; install it with: ${PYTHON_BIN} -m pip install swanlab" >&2
    exit 2
  }
fi

SAVE_STRATEGY=steps
if [[ "${SMOKE_NO_SAVE}" == "1" ]]; then
  SAVE_STRATEGY=no
fi
export VREF_SMOKE_NO_SAVE="${SMOKE_NO_SAVE}"

REWARD_FUNCS="vref_stg,vref_tiou,vref_bbox,vref_format"
REWARD_WEIGHTS=(1 0 0 0)
export VREF_VISUAL_REWARD_ENABLED=0

for value_name in MODEL_PATH MANIFEST OUTPUT_DIR; do
  if [[ -z "${!value_name}" ]]; then
    echo "--${value_name,,} is required" >&2
    exit 2
  fi
done
GLOBAL_COMPLETION_BATCH_SIZE=$((GLOBAL_PROMPT_BATCH_SIZE * NUM_GENERATIONS))
if (( GLOBAL_COMPLETION_BATCH_SIZE % (BATCH_PER_DEVICE * NUM_DEVICES) != 0 )); then
  echo "global prompt batch * generations must be divisible by batch-per-device * num-devices" >&2
  exit 2
fi
if (( GLOBAL_PROMPT_BATCH_SIZE <= 0 || NUM_GENERATIONS <= 1 )); then
  echo "global prompt batch must be positive and num-generations must exceed one" >&2
  exit 2
fi
GRAD_ACCUM=$((GLOBAL_COMPLETION_BATCH_SIZE / (BATCH_PER_DEVICE * NUM_DEVICES)))

if compgen -G "${OUTPUT_DIR}/checkpoint-*" >/dev/null; then
  if [[ "${RESUME}" != "1" ]]; then
    echo "Checkpoint exists in ${OUTPUT_DIR}; pass --resume explicitly." >&2
    exit 2
  fi
elif [[ -e "${OUTPUT_DIR}/trainer_state.json" && "${RESUME}" != "1" ]]; then
  echo "Training output exists in ${OUTPUT_DIR}; refusing to overwrite." >&2
  exit 2
fi
mkdir -p "${OUTPUT_DIR}" "${OUTPUT_DIR}/tensorboard"
LOGGING_DIR="${OUTPUT_DIR}/tensorboard"
if [[ "${REPORT_TO}" == "swanlab" ]]; then
  LOGGING_DIR="${SWANLAB_LOG_DIR:-${OUTPUT_DIR}/swanlog}"
fi

if (( NODE_RANK == 0 )); then
if ! "${PYTHON_BIN}" - "${OUTPUT_DIR}/resolved_training_config.json" \
  "${NUM_DEVICES}" "${GLOBAL_PROMPT_BATCH_SIZE}" "${NUM_GENERATIONS}" \
  "${GLOBAL_COMPLETION_BATCH_SIZE}" "${GRAD_ACCUM}" "${MAX_STEPS}" "${SAVE_STEPS}" \
  "${BATCH_PER_DEVICE}" "${MAX_FRAMES}" "${RESUME}" "${MODEL_PATH}" \
  "${MANIFEST}" "${DEEPSPEED_CONFIG}" "${ENABLE_PLATEAU_STOP}" \
  "${SAVE_TOTAL_LIMIT}" "${RUN_NAME}" "${ENABLE_REWARD_HEALTH_STOP}" \
  "${NUM_NODES}" "${LOCAL_DEVICES}" "${REPORT_TO}" <<'PY'
import json
import os
import sys
from pathlib import Path

path = Path(sys.argv[1])
keys = (
    "num_devices", "global_prompt_batch_size", "num_generations",
    "global_completion_batch_size", "gradient_accumulation_steps",
    "max_steps", "save_steps", "per_device_completion_batch_size",
    "max_video_frames", "resume",
)
payload = {key: int(value) for key, value in zip(keys, sys.argv[2:12])}
payload.update({
    "model_path": str(Path(sys.argv[12]).resolve()),
    "manifest": str(Path(sys.argv[13]).resolve()),
    "deepspeed_config": str(Path(sys.argv[14]).resolve()),
    "enable_plateau_stop": bool(int(sys.argv[15])),
    "save_total_limit": int(sys.argv[16]),
    "run_name": sys.argv[17],
    "enable_reward_health_stop": bool(int(sys.argv[18])),
    "num_nodes": int(sys.argv[19]),
    "local_num_devices": int(sys.argv[20]),
    "report_to": sys.argv[21],
    "dataset": "vref_stg",
    "bf16": True,
    "zero_stage": 1,
    "learning_rate": 1e-6,
    "scheduler": "constant",
    "video_fps": 2,
    "max_completion_length": 128,
    "freeze_vision_encoder": True,
    "train_multimodal_merger": True,
    "train_llm": True,
    "reward": (
        "positive: valid * (0.7 * temporal_iou + 0.3 * temporal_iou * "
        "endpoint_bbox_mean_iou); negative: exact canonical no-target answer"
    ),
    "reward_scaling": False,
    "beta": 0.0,
    "seed": 42,
})
payload["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES")
if payload["cuda_visible_devices"]:
    visible_count = len(payload["cuda_visible_devices"].split(","))
    if visible_count != payload["local_num_devices"]:
        raise SystemExit(
            f"CUDA_VISIBLE_DEVICES exposes {visible_count} devices, expected {payload['local_num_devices']} per node"
        )
if path.is_file() and payload["resume"]:
    previous = json.loads(path.read_text(encoding="utf-8"))
    structural = (
        "num_devices", "num_nodes", "local_num_devices", "global_prompt_batch_size", "num_generations",
        "global_completion_batch_size", "gradient_accumulation_steps",
        "per_device_completion_batch_size", "model_path", "manifest",
        "enable_plateau_stop", "enable_reward_health_stop",
    )
    mismatches = {
        key: [previous.get(key), payload[key]]
        for key in structural
        if key in previous and previous[key] != payload[key]
    }
    if mismatches:
        raise SystemExit(f"resume configuration mismatch: {mismatches}")
temporary = path.with_suffix(path.suffix + ".tmp")
temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
os.replace(temporary, path)
PY
then
  if (( NUM_NODES > 1 )); then
    mkdir -p "${VREF_SYNC_DIR}"
    touch "${VREF_SYNC_DIR}/config.failed"
  fi
  exit 1
fi
  if (( NUM_NODES > 1 )); then
    mkdir -p "${VREF_SYNC_DIR}"
    touch "${VREF_SYNC_DIR}/config.ready"
  fi
elif (( NUM_NODES > 1 )); then
  for (( second=0; second<${VREF_SYNC_TIMEOUT_SECONDS:-600}; second++ )); do
    [[ -f "${VREF_SYNC_DIR}/config.ready" ]] && break
    [[ -f "${VREF_SYNC_DIR}/config.failed" ]] && { echo "Master failed to prepare the training config." >&2; exit 1; }
    sleep 1
  done
  [[ -f "${VREF_SYNC_DIR}/config.ready" ]] || { echo "Timed out waiting for the training config." >&2; exit 1; }
fi

if [[ "${ENABLE_PLATEAU_STOP}" == "1" ]]; then
  PLATEAU_ARGS=(
    --enable_plateau_stop True
    --plateau_min_step 50
    --plateau_window 10
    --plateau_tolerance 0.005
    --plateau_consecutive_windows 2
  )
else
  PLATEAU_ARGS=(--enable_plateau_stop False)
fi
if [[ "${ENABLE_REWARD_HEALTH_STOP}" == "1" ]]; then
  REWARD_HEALTH_ARGS=(--enable_reward_health_stop True)
else
  REWARD_HEALTH_ARGS=(--enable_reward_health_stop False)
fi

if (( NUM_NODES > 1 )); then
  LAUNCHER=("${PYTHON_BIN}" -m torch.distributed.run
    --nnodes "${NUM_NODES}" --nproc_per_node "${LOCAL_DEVICES}"
    --node_rank "${NODE_RANK}" --master_addr "${DIST_MASTER_ADDR}"
    --master_port "${MASTER_PORT}")
else
  LAUNCHER=("${PYTHON_BIN}" -m deepspeed.launcher.runner --master_port "${MASTER_PORT}")
fi
printf 'Launching %s nodes x %s local processes; global world size %s; node rank %s\n' \
  "${NUM_NODES}" "${LOCAL_DEVICES}" "${NUM_DEVICES}" "${NODE_RANK}"
if [[ "${VREF_LAUNCH_DRY_RUN:-0}" == "1" ]]; then
  printf 'Launcher command:'
  printf ' %q' "${LAUNCHER[@]}" training/train/train_grpo_timelens.py
  printf '\n'
  exit 0
fi

VREF_RESUME="${RESUME}" "${LAUNCHER[@]}" \
  training/train/train_grpo_timelens.py \
  --bf16 True \
  --fp16 False \
  --tf32 True \
  --gradient_checkpointing True \
  --deepspeed "${DEEPSPEED_CONFIG}" \
  --model_name_or_path "${MODEL_PATH}" \
  --model_id qwen3-vl-8b \
  --datasets vref_stg \
  --raw_anno_path "${MANIFEST}" \
  --remove_unused_columns False \
  --output_dir "${OUTPUT_DIR}" \
  --min_tokens 64 \
  --total_tokens 14336 \
  --fps 2 \
  --fps_max_frames "${MAX_FRAMES}" \
  --min_video_len -1 \
  --max_video_len -1 \
  --max_num_words -1 \
  --freeze_vision_tower True \
  --freeze_llm False \
  --freeze_merger False \
  --lr_scheduler_type constant \
  --learning_rate 1e-6 \
  --weight_decay 0 \
  --max_grad_norm 1 \
  --num_train_epochs 1 \
  --max_steps "${MAX_STEPS}" \
  --per_device_train_batch_size "${BATCH_PER_DEVICE}" \
  --gradient_accumulation_steps "${GRAD_ACCUM}" \
  --logging_steps 1 \
  --save_strategy "${SAVE_STRATEGY}" \
  --save_steps "${SAVE_STEPS}" \
  --save_total_limit "${SAVE_TOTAL_LIMIT}" \
  --save_only_model False \
  --dataloader_num_workers 2 \
  --dataloader_drop_last True \
  --log_completions True \
  --use_liger False \
  --use_liger_loss False \
  --reward_funcs "${REWARD_FUNCS}" \
  --reward_weights "${REWARD_WEIGHTS[@]}" \
  --num_generations "${NUM_GENERATIONS}" \
  --steps_per_generation 1 \
  --temperature 1.0 \
  --scale_rewards False \
  --beta 0.0 \
  --max_completion_length 128 \
  --seed 42 \
  --report_to "${REPORT_TO}" \
  --logging_dir "${LOGGING_DIR}" \
  --run_name "${RUN_NAME}" \
  --enable_integrity_checks True \
  "${REWARD_HEALTH_ARGS[@]}" \
  "${PLATEAU_ARGS[@]}" \
  --preserve_checkpoints True
