#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
OUTPUT_ROOT="${OUTPUT_ROOT:-runs/hparam-sweeps}"
NUM_WORKERS="${NUM_WORKERS:-6}"
EPOCHS="${EPOCHS:-20}"
SEEDS="${SEEDS:-0 1 2}"
LOG_DIR="${OUTPUT_ROOT}/logs"
DRY_RUN="${DRY_RUN:-0}"
OVERWRITE="${OVERWRITE:-0}"

EXTRA_ARGS=()
if [[ "${DRY_RUN}" == "1" ]]; then
  EXTRA_ARGS+=("--dry-run")
fi
if [[ "${OVERWRITE}" == "1" ]]; then
  EXTRA_ARGS+=("--overwrite")
fi

mkdir -p "${LOG_DIR}"

run_sweep() {
  local name="$1"
  shift

  echo "[$(date '+%Y-%m-%d %H:%M:%S')] starting ${name}"
  "${PYTHON_BIN}" run_hyperparam_experiments.py \
    --epochs "${EPOCHS}" \
    --num-workers "${NUM_WORKERS}" \
    --seeds ${SEEDS} \
    --learning-rates 0.001 \
    --batch-sizes 64 \
    --weight-decays 0.0001 \
    --output-root "${OUTPUT_ROOT}/${name}" \
    "${EXTRA_ARGS[@]}" \
    "$@" 2>&1 | tee "${LOG_DIR}/${name}.log"
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] finished ${name}"
}

run_sweep "cnn-capacity" \
  --models cnn \
  --cnn-base-channels 24 32 48 \
  --cnn-blocks 3 4 5 \
  --dropouts 0.2

run_sweep "cnn-rnn-temporal-capacity" \
  --models cnn-rnn \
  --gru-hidden-sizes 64 128 256 \
  --gru-layers 1 2 \
  --dropouts 0.2

run_sweep "conformer-attention-capacity" \
  --models conformer \
  --conformer-depths 2 4 6 \
  --conformer-heads 2 4 \
  --conformer-embed-dims 64 128 \
  --conformer-conv-kernels 15 \
  --dropouts 0.1

run_sweep "conformer-kernel" \
  --models conformer \
  --conformer-depths 4 \
  --conformer-heads 4 \
  --conformer-embed-dims 128 \
  --conformer-conv-kernels 7 15 31 \
  --dropouts 0.1

run_sweep "dropout" \
  --models cnn cnn-rnn conformer \
  --dropouts 0.0 0.2 0.4

echo "All hyperparameter sweeps finished."
