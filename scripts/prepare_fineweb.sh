#!/usr/bin/env bash
# Prepare FineWeb-Edu uint16 GPT-2 shards (or deterministic synthetic shards for offline testing).
#
# Examples:
#   # Full 5B pretraining shards (25B train tokens + 20M val tokens from FineWeb-Edu sample/100BT):
#   DATA_DIR=data/fineweb_edu bash scripts/prepare_fineweb.sh
#
#   # Fast offline synthetic shards (no network or HuggingFace download required):
#   SYNTHETIC_TOKENS=2000000 VAL_TOKENS=500000 DATA_DIR=data/synthetic bash scripts/prepare_fineweb.sh

set -euo pipefail

if [[ "${1:-}" == "-h" ]] || [[ "${1:-}" == "--help" ]]; then
  cat <<'EOF'
Usage: [ENV_VARS...] bash scripts/prepare_fineweb.sh [extra poisson_init.prepare_data flags...]

Environment overrides:
  DATA_DIR          Output shard directory (default: ./data/fineweb_edu)
  TRAIN_TOKENS      Training token budget for FineWeb-Edu (default: 25e9)
  VAL_TOKENS        Validation token budget (default: 2e7)
  SYNTHETIC_TOKENS  If > 0, generate offline synthetic tokens instead of downloading FineWeb-Edu (default: 0)
  PYTHON            Python interpreter (default: python3)
EOF
  exit 0
fi

REPO_ROOT="$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

PYTHON="${PYTHON:-python3}"
DATA_DIR="${DATA_DIR:-${REPO_ROOT}/data/fineweb_edu}"
TRAIN_TOKENS="${TRAIN_TOKENS:-25e9}"
VAL_TOKENS="${VAL_TOKENS:-2e7}"
SYNTHETIC_TOKENS="${SYNTHETIC_TOKENS:-0}"

IS_SYNTH="$("${PYTHON}" -c 'import sys; v = sys.argv[1].strip(); print(1 if (v and float(v) > 0) else 0)' "${SYNTHETIC_TOKENS}")"

if [[ "${IS_SYNTH}" == "1" ]]; then
  exec "${PYTHON}" -m poisson_init.prepare_data \
    --out "${DATA_DIR}" \
    --synthetic "${SYNTHETIC_TOKENS}" \
    --val-tokens "${VAL_TOKENS}" \
    "$@"
else
  exec "${PYTHON}" -m poisson_init.prepare_data \
    --out "${DATA_DIR}" \
    --train-tokens "${TRAIN_TOKENS}" \
    --val-tokens "${VAL_TOKENS}" \
    "$@"
fi
