#!/usr/bin/env bash
# Validate the 16-GPU experiment contract, then enter the shared SFT runner.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-16}"
export GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-2}"
export PREPARE_WORLD_SIZE="${PREPARE_WORLD_SIZE:-16}"

IFS=',' read -r -a gpu_ids <<< "${CUDA_VISIBLE_DEVICES}"
if [[ "${NPROC_PER_NODE}" != "16" || ${#gpu_ids[@]} -ne 16 ]]; then
  echo "Qwen3.5 16-GPU launchers require NPROC_PER_NODE=16 and exactly 16 visible devices." >&2
  exit 2
fi
declare -A seen=()
for gpu_id in "${gpu_ids[@]}"; do
  if [[ -z "${gpu_id}" || -n "${seen[${gpu_id}]:-}" ]]; then
    echo "CUDA_VISIBLE_DEVICES must contain 16 unique, non-empty IDs: ${CUDA_VISIBLE_DEVICES}" >&2
    exit 2
  fi
  seen["${gpu_id}"]=1
done
if (( NPROC_PER_NODE * GRADIENT_ACCUMULATION_STEPS != 32 )); then
  echo "The SFT global batch must remain 32; got 16 x ${GRADIENT_ACCUMULATION_STEPS}." >&2
  exit 2
fi

exec "${SCRIPT_DIR}/run_sft_common.sh"
