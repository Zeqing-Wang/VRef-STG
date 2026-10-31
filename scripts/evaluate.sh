#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BENCH_ROOT="${BENCH_ROOT:-${ROOT}/../VRef-Bench}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${ROOT}/runs/evaluations}"
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to a VRef-STG checkpoint}"
MODEL_SLUG="${MODEL_SLUG:?Set MODEL_SLUG, e.g. qwen3_8b}"
GPU_LIST="${CUDA_VISIBLE_DEVICES:-0,1}"
PYTHON_BIN="${PYTHON_BIN:-python}"
IFS=',' read -r -a GPUS <<< "${GPU_LIST}"
if [[ ${#GPUS[@]} -ne 2 ]]; then echo "This release validation launcher requires two visible GPUs." >&2; exit 2; fi
export VREF_BENCH_ROOT="${BENCH_ROOT}"
export VREF_EVAL_ROOT="${OUTPUT_ROOT}"
export PYTHONPATH="${ROOT}:${ROOT}/TimeLens:${PYTHONPATH:-}"
mkdir -p "${OUTPUT_ROOT}"

"${PYTHON_BIN}" -m vref_stg.bench --bench-root "${BENCH_ROOT}" --output-root "${OUTPUT_ROOT}" \
  preflight --write-report
for rank in 0 1; do
    CUDA_VISIBLE_DEVICES="${GPUS[$rank]}" "${PYTHON_BIN}" -m vref_stg.bench \
    --bench-root "${BENCH_ROOT}" --output-root "${OUTPUT_ROOT}" \
    infer --model-path "${MODEL_PATH}" --model-slug "${MODEL_SLUG}" \
    --num-shards 2 --shard-index "${rank}" --resume \
    --continue-on-error --device-map auto \
    > "${OUTPUT_ROOT}/${MODEL_SLUG}.rank${rank}.log" 2>&1 &
  pids[$rank]=$!
done
failed=0
for pid in "${pids[@]}"; do wait "${pid}" || failed=1; done
if (( failed )); then echo "evaluation shard failed; outputs are resumable" >&2; exit 1; fi
"${PYTHON_BIN}" -m vref_stg.bench --bench-root "${BENCH_ROOT}" --output-root "${OUTPUT_ROOT}" \
  finalize --model-slug "${MODEL_SLUG}"
