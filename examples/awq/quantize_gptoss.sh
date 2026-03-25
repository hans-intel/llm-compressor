#!/usr/bin/env bash

set -euo pipefail

MODEL_NAME="${MODEL_NAME:-/model/gpt-oss-120b-mxfp4}"
DATASET="${DATASET:-/data/gpt-oss-120b/calib/compliance_unique_sampled1024.parquet}"
TEXT_COLUMN="${TEXT_COLUMN:-text_input}"
BITS="${BITS:-4}"
GROUP_SIZE="${GROUP_SIZE:-128}"
NUM_SAMPLES="${NUM_SAMPLES:-128}"
MAX_LENGTH="${MAX_LENGTH:-512}"
MODEL_LOAD_DEVICE_MAP="${MODEL_LOAD_DEVICE_MAP:-auto_offload}"
OFFLOAD_FOLDER="${OFFLOAD_FOLDER:-}"
MAX_CPU_MEMORY="${MAX_CPU_MEMORY:-}"
WATCHDOG_SECONDS="${WATCHDOG_SECONDS:-60}"
MXFP4_DEQUANTIZE="${MXFP4_DEQUANTIZE:-1}"
TRUST_REMOTE_CODE="${TRUST_REMOTE_CODE:-1}"
BYPASS_DIVISIBILITY_CHECKS="${BYPASS_DIVISIBILITY_CHECKS:-0}"
OUTPUT_DIR="${OUTPUT_DIR:-gpt-oss-120b-mxfp4-AWQ-W${BITS}A16-G${GROUP_SIZE}}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ARGS=(
  --model_name "${MODEL_NAME}"
  --dataset "${DATASET}"
  --text_column "${TEXT_COLUMN}"
  --bits "${BITS}"
  --group_size "${GROUP_SIZE}"
  --num_samples "${NUM_SAMPLES}"
  --max_length "${MAX_LENGTH}"
  --model_load_device_map "${MODEL_LOAD_DEVICE_MAP}"
  --watchdog_seconds "${WATCHDOG_SECONDS}"
  --output_dir "${OUTPUT_DIR}"
)

if [[ -n "${OFFLOAD_FOLDER}" ]]; then
  ARGS+=(--offload_folder "${OFFLOAD_FOLDER}")
fi

if [[ -n "${MAX_CPU_MEMORY}" ]]; then
  ARGS+=(--max_cpu_memory "${MAX_CPU_MEMORY}")
fi

if [[ "${MXFP4_DEQUANTIZE}" == "1" ]]; then
  ARGS+=(--mxfp4_dequantize)
else
  ARGS+=(--no_mxfp4_dequantize)
fi

if [[ "${TRUST_REMOTE_CODE}" == "1" ]]; then
  ARGS+=(--trust_remote_code)
else
  ARGS+=(--no_trust_remote_code)
fi

if [[ "${BYPASS_DIVISIBILITY_CHECKS}" == "1" ]]; then
  ARGS+=(--bypass_divisibility_checks)
else
  ARGS+=(--no_bypass_divisibility_checks)
fi

python3 "${SCRIPT_DIR}/gpt_oss_example.py" "${ARGS[@]}"