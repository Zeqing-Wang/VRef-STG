#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RELEASE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DATA_ROOT="${DATA_ROOT:-${RELEASE_ROOT}/../VRef-STG-55K}"
export DATASET_KEY="vref_stg_55k"
export ANNOTATION_PATH="${ANNOTATION_PATH:-${DATA_ROOT}/train.jsonl}"
export EXPECTED_ROWS="${EXPECTED_ROWS:-54844}"
export EXPECTED_NEGATIVES="${EXPECTED_NEGATIVES:-9141}"
export PREPARE_SCRIPT="${SCRIPT_DIR}/prepare_mm_sft_ms_swift.py"
export PREPARED_ROOT="${PREPARED_ROOT:-${RELEASE_ROOT}/runs/prepared_qwen35_sft}"
export OUTPUT_DIR="${OUTPUT_DIR:-${RELEASE_ROOT}/runs/qwen35_sft}"
export RUN_NAME="${RUN_NAME:-qwen35-vref-stg-55k}"
export MASTER_PORT="${MASTER_PORT:-29701}"
export DATA_ROOT
exec "${SCRIPT_DIR}/run_sft_16gpu_common.sh"
