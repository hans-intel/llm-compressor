#!/usr/bin/env bash

set -euo pipefail

SHORT_MODEL_NAME=gpt-oss-120b-mxfp4
MODEL_NAME="${MODEL_NAME:-/model/$SHORT_MODEL_NAME}"
DATASET="${DATASET:-/data/gpt-oss-120b/calib/compliance_unique_sampled1024.parquet}"
TEXT_COLUMN="${TEXT_COLUMN:-text_input}"
BITS="${BITS:-4}"
GROUP_SIZE="${GROUP_SIZE:-64}"
BLOCK_SIZE="${BLOCK_SIZE:-128}"
DAMPENING_FRAC="${DAMPENING_FRAC:-0.01}"
ACTORDER="${ACTORDER:-static}"
OFFLOAD_HESSIANS="${OFFLOAD_HESSIANS:-0}"
NUM_SAMPLES="${NUM_SAMPLES:-128}"
MAX_LENGTH="${MAX_LENGTH:-1024}"
SEQUENTIAL_TARGETS="${SEQUENTIAL_TARGETS:-}"
FAST_DEBUG="${FAST_DEBUG:-0}"
FAST_DEBUG_LAYER="${FAST_DEBUG_LAYER:-0}"
FAST_DEBUG_NUM_SAMPLES="${FAST_DEBUG_NUM_SAMPLES:-8}"
FAST_DEBUG_MAX_LENGTH="${FAST_DEBUG_MAX_LENGTH:-128}"
FAST_DEBUG_MAX_SUBGRAPHS="${FAST_DEBUG_MAX_SUBGRAPHS:-2}"
GPT_OSS_CONVERSION_TARGETS="${GPT_OSS_CONVERSION_TARGETS:-}"
CONVERT_ONLY_SEQUENTIAL_TARGETS="${CONVERT_ONLY_SEQUENTIAL_TARGETS:-0}"
SKIP_SAVE="${SKIP_SAVE:-0}"
STOP_AFTER_FIRST_PROPAGATION="${STOP_AFTER_FIRST_PROPAGATION:-0}"
MAX_SEQUENTIAL_SUBGRAPHS="${MAX_SEQUENTIAL_SUBGRAPHS:-}"
MODEL_LOAD_DEVICE_MAP="${MODEL_LOAD_DEVICE_MAP:-auto_offload}"
OFFLOAD_FOLDER="${OFFLOAD_FOLDER:-}"
MAX_CPU_MEMORY="${MAX_CPU_MEMORY:-}"
WATCHDOG_SECONDS="${WATCHDOG_SECONDS:-60}"
MXFP4_DEQUANTIZE="${MXFP4_DEQUANTIZE:-1}"
TRUST_REMOTE_CODE="${TRUST_REMOTE_CODE:-1}"
BYPASS_DIVISIBILITY_CHECKS="${BYPASS_DIVISIBILITY_CHECKS:-1}"
FORCE_SEQUENTIAL_REDISPATCH="${FORCE_SEQUENTIAL_REDISPATCH:-0}"
OUTPUT_DIR="${OUTPUT_DIR:-$SHORT_MODEL_NAME-GPTQ-W${BITS}A16-G${GROUP_SIZE}}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

if [[ "${FAST_DEBUG}" == "1" ]]; then
  if [[ -z "${SEQUENTIAL_TARGETS}" ]]; then
    SEQUENTIAL_TARGETS="model.layers.${FAST_DEBUG_LAYER}"
  fi
  NUM_SAMPLES="${FAST_DEBUG_NUM_SAMPLES}"
  MAX_LENGTH="${FAST_DEBUG_MAX_LENGTH}"
  SKIP_SAVE=1
  if [[ -z "${MAX_SEQUENTIAL_SUBGRAPHS}" ]]; then
    MAX_SEQUENTIAL_SUBGRAPHS="${FAST_DEBUG_MAX_SUBGRAPHS}"
  fi
  if [[ "${MAX_SEQUENTIAL_SUBGRAPHS}" == "1" ]]; then
    CONVERT_ONLY_SEQUENTIAL_TARGETS=1
  else
    CONVERT_ONLY_SEQUENTIAL_TARGETS=0
    if [[ -z "${GPT_OSS_CONVERSION_TARGETS}" && "${FAST_DEBUG_LAYER}" == "0" ]]; then
      conversion_targets=("model.layers.0")
      for layer in $(seq 17 35); do
        conversion_targets+=("model.layers.${layer}")
      done
      GPT_OSS_CONVERSION_TARGETS="$(IFS=,; echo "${conversion_targets[*]}")"
    fi
  fi
fi

ARGS=(
  --model_name "${MODEL_NAME}"
  --dataset "${DATASET}"
  --text_column "${TEXT_COLUMN}"
  --bits "${BITS}"
  --group_size "${GROUP_SIZE}"
  --block_size "${BLOCK_SIZE}"
  --dampening_frac "${DAMPENING_FRAC}"
  --actorder "${ACTORDER}"
  --num_samples "${NUM_SAMPLES}"
  --max_length "${MAX_LENGTH}"
  --model_load_device_map "${MODEL_LOAD_DEVICE_MAP}"
  --watchdog_seconds "${WATCHDOG_SECONDS}"
  --output_dir "${OUTPUT_DIR}"
)

if [[ -n "${SEQUENTIAL_TARGETS}" ]]; then
  ARGS+=(--sequential_targets "${SEQUENTIAL_TARGETS}")
fi

if [[ -n "${GPT_OSS_CONVERSION_TARGETS}" ]]; then
  ARGS+=(--gpt_oss_conversion_targets "${GPT_OSS_CONVERSION_TARGETS}")
fi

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

if [[ "${FORCE_SEQUENTIAL_REDISPATCH}" == "1" ]]; then
  ARGS+=(--force_sequential_redispatch)
else
  ARGS+=(--no_force_sequential_redispatch)
fi

if [[ "${OFFLOAD_HESSIANS}" == "1" ]]; then
  ARGS+=(--offload_hessians)
else
  ARGS+=(--no_offload_hessians)
fi

if [[ "${CONVERT_ONLY_SEQUENTIAL_TARGETS}" == "1" ]]; then
  ARGS+=(--convert_only_sequential_targets)
else
  ARGS+=(--no_convert_only_sequential_targets)
fi

if [[ "${SKIP_SAVE}" == "1" ]]; then
  ARGS+=(--skip_save)
else
  ARGS+=(--no_skip_save)
fi

if [[ "${STOP_AFTER_FIRST_PROPAGATION}" == "1" ]]; then
  ARGS+=(--stop_after_first_propagation)
else
  ARGS+=(--no_stop_after_first_propagation)
fi

if [[ -n "${MAX_SEQUENTIAL_SUBGRAPHS}" ]]; then
  ARGS+=(--max_sequential_subgraphs "${MAX_SEQUENTIAL_SUBGRAPHS}")
fi

python3 "${SCRIPT_DIR}/gpt_oss_example.py" "${ARGS[@]}"
