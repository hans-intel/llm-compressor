#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

CHECKPOINT_PATH="${CHECKPOINT_PATH:-/model/gpt-oss-120b-mxfp4}"
CALIBRATION_DATA_PATH="${CALIBRATION_DATA_PATH:-/data/gpt-oss-120b/calib/compliance_unique_sampled1024.parquet}"
TEXT_COLUMN="${TEXT_COLUMN:-text_input}"
NUM_GROUPS="${NUM_GROUPS:-64}"
NUM_SAMPLES="${NUM_SAMPLES:-100}"
MAX_LENGTH="${MAX_LENGTH:-512}"
ITERS="${ITERS:-10}"
BATCH_SIZE="${BATCH_SIZE:-1}"
DEVICE_IDS="${DEVICE_IDS:-0,1}"
OUTPUT_DIR="${OUTPUT_DIR:-}"
PYTHON_BIN="${PYTHON_BIN:-python}"
DISABLE_TORCH_COMPILE="${DISABLE_TORCH_COMPILE:-1}"
MOE_CALIBRATE_ALL_EXPERTS="${MOE_CALIBRATE_ALL_EXPERTS:-0}"
MODEL_LOAD_DEVICE_MAP="${MODEL_LOAD_DEVICE_MAP:-auto_offload}"
OFFLOAD_FOLDER="${OFFLOAD_FOLDER:-/data/llmc_offload}"
MAX_CPU_MEMORY="${MAX_CPU_MEMORY:-96GiB}"
PIPELINE="${PIPELINE:-sequential}"
SEQUENTIAL_OFFLOAD_DEVICE="${SEQUENTIAL_OFFLOAD_DEVICE:-cpu}"
LOAD_WATCHDOG_SECONDS="${LOAD_WATCHDOG_SECONDS:-60}"
DEQUANTIZE_MXFP4_AT_LOAD="${DEQUANTIZE_MXFP4_AT_LOAD:-1}"
BYPASS_DIVISIBILITY_CHECKS="${BYPASS_DIVISIBILITY_CHECKS:-1}"

LOG_FILE="autoround_llmc_log_${NUM_GROUPS}g_${NUM_SAMPLES}nsamples_${ITERS}iters.log"

cmd=(
    "$PYTHON_BIN" -u gpt_oss_example.py
    --model_name "$CHECKPOINT_PATH"
    --dataset "$CALIBRATION_DATA_PATH"
    --text_column "$TEXT_COLUMN"
    --group_size "$NUM_GROUPS"
    --iters "$ITERS"
    --batch_size "$BATCH_SIZE"
    --num_samples "$NUM_SAMPLES"
    --max_length "$MAX_LENGTH"
    --sym
    --model_load_device_map "$MODEL_LOAD_DEVICE_MAP"
    --pipeline "$PIPELINE"
    --sequential_offload_device "$SEQUENTIAL_OFFLOAD_DEVICE"
    --load_watchdog_seconds "$LOAD_WATCHDOG_SECONDS"
)

if [[ -n "$DEVICE_IDS" ]]; then
    cmd+=(--device_ids "$DEVICE_IDS")
fi

if [[ -n "$OUTPUT_DIR" ]]; then
    cmd+=(--output_dir "$OUTPUT_DIR")
fi

if [[ -n "$OFFLOAD_FOLDER" ]]; then
    mkdir -p "$OFFLOAD_FOLDER"
    cmd+=(--offload_folder "$OFFLOAD_FOLDER")
fi

if [[ -n "$MAX_CPU_MEMORY" ]]; then
    cmd+=(--max_cpu_memory "$MAX_CPU_MEMORY")
fi

if [[ "$DISABLE_TORCH_COMPILE" == "1" ]]; then
    cmd+=(--disable_torch_compile)
fi

if [[ "$MOE_CALIBRATE_ALL_EXPERTS" == "1" ]]; then
    cmd+=(--moe_calibrate_all_experts)
fi

if [[ "$DEQUANTIZE_MXFP4_AT_LOAD" == "1" ]]; then
    cmd+=(--dequantize_mxfp4_at_load)
else
    cmd+=(--no_dequantize_mxfp4_at_load)
fi

if [[ "$BYPASS_DIVISIBILITY_CHECKS" == "1" ]]; then
    cmd+=(--bypass_divisibility_checks)
else
    cmd+=(--no_bypass_divisibility_checks)
fi

"${cmd[@]}" 2>&1 | tee "$LOG_FILE"
