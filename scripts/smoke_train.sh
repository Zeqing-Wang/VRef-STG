#!/usr/bin/env bash
# Two-GPU, one-step connectivity smoke test for all four release training paths.
# It deliberately writes only under runs/ and never modifies the published data.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-${ROOT}/../VRef-STG-55K}"
MODEL="${1:-}"
STAGE="${2:-}"
MODEL_PATH="${MODEL_PATH:-}"
GPU_LIST="${CUDA_VISIBLE_DEVICES:-0,1}"
PYTHON_BIN="${PYTHON_BIN:-python}"
RUN_ROOT="${RUN_ROOT:-${ROOT}/runs/training_smoke}"

if [[ "${MODEL}:${STAGE}" != "qwen3:sft" &&
      "${MODEL}:${STAGE}" != "qwen3:rlvr" &&
      "${MODEL}:${STAGE}" != "qwen35:sft" &&
      "${MODEL}:${STAGE}" != "qwen35:rlvr" ]]; then
  echo "usage: MODEL_PATH=/path/to/model CUDA_VISIBLE_DEVICES=0,1 $0 {qwen3|qwen35} {sft|rlvr}" >&2
  exit 2
fi
if [[ -z "${MODEL_PATH}" || ! -s "${MODEL_PATH}/config.json" ]]; then
  echo "MODEL_PATH must point to a local model directory containing config.json." >&2
  exit 2
fi
if [[ "${GPU_LIST}" != *,* ]]; then
  echo "The smoke test requires two visible GPUs; got CUDA_VISIBLE_DEVICES=${GPU_LIST}." >&2
  exit 2
fi

RUN_DIR="${RUN_ROOT}/${MODEL}_${STAGE}"
if [[ "${STAGE}" == "rlvr" ]]; then
  SOURCE_DATA="${DATA_ROOT}/selected/${MODEL}.jsonl"
  SMOKE_DATA="${RUN_DIR}/selected_8.jsonl"
else
  SOURCE_DATA="${DATA_ROOT}/train.jsonl"
  SMOKE_DATA="${RUN_DIR}/train_8.jsonl"
fi
mkdir -p "${RUN_DIR}"

# Keep four positive and four negative rows so both answer contracts pass
# through the loader and reward parser. The source file remains untouched.
"${PYTHON_BIN}" - "${SOURCE_DATA}" "${SMOKE_DATA}" "${DATA_ROOT}" "${STAGE}" <<'PY'
import json
import sys
from pathlib import Path

source, output, root = map(Path, sys.argv[1:4])
stage = sys.argv[4]
positive, negative = [], []
with source.open(encoding="utf-8") as stream:
    for line in stream:
        row = json.loads(line)
        is_negative = (row.get("answer_type") == "negative" if stage == "rlvr"
                       else (row.get("metadata") or {}).get("negative_sample") is True)
        if is_negative:
            if len(negative) < 4:
                negative.append(row)
        elif len(positive) < 4:
            positive.append(row)
        if len(positive) == 4 and len(negative) == 4:
            break
if len(positive) != 4 or len(negative) != 4:
    raise SystemExit("could not find four positive and four negative rows")
rows = positive + negative
root = root.resolve()
for row in rows:
    if stage == "rlvr":
        media = [row["video_relative_path"], row["reference_image_relative_path"]]
        row["video_path"] = str((root / media[0]).resolve())
        row["reference_image_path"] = str((root / media[1]).resolve())
    else:
        media = [part[part["type"]] for part in row["messages"][0]["content"]
                 if part.get("type") in {"video", "image"}]
    for relative in media:
        if not (root / relative).is_file():
            raise SystemExit(f"missing smoke media: {relative}")
output.parent.mkdir(parents=True, exist_ok=True)
with output.open("w", encoding="utf-8") as stream:
    for row in rows:
        stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
print(json.dumps({"rows": len(rows), "negatives": 4, "output": str(output)}, indent=2))
PY

export CUDA_VISIBLE_DEVICES="${GPU_LIST}"
export REPORT_TO=none
export VREF_SMOKE_NO_SAVE=1

case "${MODEL}:${STAGE}" in
  qwen3:sft)
    export DATA_ROOT ANNOTATION_PATH="${SMOKE_DATA}" MODEL_PATH
    export EXPECTED_ROWS=8 EXPECTED_NEGATIVES=4 EXPECTED_BBOX_COUNT=2
    export NPROC_PER_NODE=2 MAX_STEPS=1 NUM_TRAIN_EPOCHS=1 RUN_PREFLIGHT=0
    export OUTPUT_DIR="${RUN_DIR}/output" RUN_NAME="qwen3-sft-smoke"
    bash "${ROOT}/Qwen3-VL/qwen-vl-finetune/scripts/sft_qwen3_8b_vref_55k.sh"
    ;;
  qwen35:sft)
    export DATA_ROOT ANNOTATION_PATH="${SMOKE_DATA}" MODEL_PATH
    export EXPECTED_ROWS=8 EXPECTED_NEGATIVES=4 EXPECTED_BBOX_COUNT=2
    export NPROC_PER_NODE=2 MAX_STEPS=1 NUM_TRAIN_EPOCHS=1 RUN_PREFLIGHT=0
    export DATASET_KEY=vref_stg_55k_smoke OUTPUT_DIR="${RUN_DIR}/output"
    export PREPARE_SCRIPT="${ROOT}/Qwen3.5-SFT/scripts/prepare_mm_sft_ms_swift.py"
    export RUN_NAME="qwen35-sft-smoke" PREPARED_ROOT="${RUN_DIR}/prepared"
    export MASTER_PORT="${MASTER_PORT:-29701}"
    bash "${ROOT}/Qwen3.5-SFT/scripts/run_sft_common.sh"
    ;;
  qwen3:rlvr)
    export PYTHONPATH="${ROOT}:${ROOT}/TimeLens:${PYTHONPATH:-}"
    export VREF_LAUNCH_DRY_RUN=0
    PYTHON_BIN="${PYTHON_BIN}" bash "${ROOT}/TimeLens/train_scripts/run_grpo_vref_qwen3_8b.sh" \
      --model-path "${MODEL_PATH}" --manifest "${SMOKE_DATA}" \
      --output-dir "${RUN_DIR}/output" --num-devices 2 --global-prompt-batch-size 2 \
      --num-generations 2 --max-steps 1 --save-steps 1 --smoke-no-save \
      --run-name qwen3-rlvr-smoke --report-to none
    ;;
  qwen35:rlvr)
    export PYTHONPATH="${ROOT}/Qwen3.5-SFT/runtime_patches:${ROOT}/Qwen3.5-SFT:${ROOT}/TimeLens:${PYTHONPATH:-}"
    "${PYTHON_BIN}" "${ROOT}/Qwen3.5-SFT/rlvr/prepare_training_view.py" \
      --input "${SMOKE_DATA}" --output "${RUN_DIR}/train_view.jsonl" --expected-rows 8
    PYTHON_BIN="${PYTHON_BIN}" bash "${ROOT}/Qwen3.5-SFT/scripts/run_grpo_vref_qwen35_9b.sh" \
      --model-path "${MODEL_PATH}" --manifest "${RUN_DIR}/train_view.jsonl" \
      --expected-size 8 --output-dir "${RUN_DIR}/output" --local-devices 2 \
      --global-prompt-batch-size 2 --num-generations 2 --max-steps 1 \
      --save-steps 1 --smoke-no-save --run-name qwen35-rlvr-smoke --report-to none
    ;;
esac

echo "Training smoke completed: ${MODEL}:${STAGE}; outputs are under ${RUN_DIR}."
