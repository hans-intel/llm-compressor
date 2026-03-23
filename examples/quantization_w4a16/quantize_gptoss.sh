#!/usr/bin/env bash

set -euo pipefail

MODEL_NAME="${MODEL_NAME:-/model/gpt-oss-120b-mxfp4}"
DATASET="${DATASET:-/data/gpt-oss-120b/calib/compliance_unique_sampled1024.parquet}"
TEXT_COLUMN="${TEXT_COLUMN:-text_input}"
BITS="${BITS:-4}"
GROUP_SIZE="${GROUP_SIZE:-128}"
NUM_SAMPLES="${NUM_SAMPLES:-128}"
MAX_LENGTH="${MAX_LENGTH:-512}"
OUTPUT_DIR="${OUTPUT_DIR:-gpt-oss-120b-mxfp4-GPTQ-W${BITS}A16-G${GROUP_SIZE}}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

python3 "${SCRIPT_DIR}/gpt_oss_example.py" \
  --model_name "${MODEL_NAME}" \
  --dataset "${DATASET}" \
  --text_column "${TEXT_COLUMN}" \
  --bits "${BITS}" \
  --group_size "${GROUP_SIZE}" \
  --num_samples "${NUM_SAMPLES}" \
  --max_length "${MAX_LENGTH}" \
  --output_dir "${OUTPUT_DIR}"