#!/usr/bin/env bash
# End-to-end local smoke verification (CPU or single GPU, zero network downloads).
#
# Runs synthetic shard generation, numerical Algorithm 1 verification, 4-step training across ALL 5
# Table 1 methods (base, shortconv, llal, poschannel, poisson), offline snapshot analysis,
# mechanistic probing, attention-head lookback profiling, and unified summary reporting.

set -euo pipefail

if [[ "${1:-}" == "-h" ]] || [[ "${1:-}" == "--help" ]]; then
  cat <<'EOF'
Usage: [PYTHON=python3] [KEEP_SMOKE_DIR=1] bash scripts/smoke_test.sh

Runs an offline end-to-end verification across all 5 Table 1 methods (base, shortconv, llal,
poschannel, poisson) on the tiny preset using synthetic uint16 shards.
EOF
  exit 0
fi

REPO_ROOT="$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

PYTHON="${PYTHON:-python3}"
TMP_BASE="${TMPDIR:-/tmp}"
TMP_BASE="${TMP_BASE%/}"
WORK_DIR="${WORK_DIR:-$(mktemp -d "${TMP_BASE}/poisson-init-smoke.XXXXXX")}"
KEEP_SMOKE_DIR="${KEEP_SMOKE_DIR:-0}"

cleanup() {
  if [[ "${KEEP_SMOKE_DIR}" != "1" ]] && [[ -d "${WORK_DIR}" ]]; then
    rm -rf "${WORK_DIR}"
  fi
}
trap cleanup EXIT

DATA_DIR="${WORK_DIR}/data"
OUT_DIR="${WORK_DIR}/runs"

echo "[1/4] Verifying Algorithm 1 closed-form kernel & W_o variance calibration..."
"${PYTHON}" -m poisson_init.math_check

echo ""
echo "[2/4] Generating synthetic uint16 token shards in ${DATA_DIR}..."
DATA_DIR="${DATA_DIR}" SYNTHETIC_TOKENS=65536 VAL_TOKENS=16384 PYTHON="${PYTHON}" \
  bash "${REPO_ROOT}/scripts/prepare_fineweb.sh"

echo ""
echo "[3/4] Training all 5 Table 1 methods on tiny preset (base, shortconv, llal, poschannel, poisson)..."
NO_TORCHRUN=1 NPROC=1 MODEL=tiny DATA_DIR="${DATA_DIR}" OUT_DIR="${OUT_DIR}" PYTHON="${PYTHON}" \
  bash "${REPO_ROOT}/scripts/run_table1.sh" all -- \
  --seq-len 32 \
  --global-batch 4 \
  --micro-batch 2 \
  --total-steps 20 \
  --stop-step 4 \
  --warmup-steps 2 \
  --llal-steps 4 \
  --log-every 2 \
  --stats-every 2 \
  --eval-every 4 \
  --mask-every 4 \
  --mask-steps "" \
  --eval-tokens 256 \
  --mask-tokens 256 \
  --ckpt-every 4 \
  --snapshot-steps "4"

echo ""
echo "[4/4] Running offline analyze, probe, and head_profile on saved Poisson Init snapshot..."
SNAPSHOT="${OUT_DIR}/poisson-s0/weights/step_0000004.pt"
"${PYTHON}" -m poisson_init.analyze "${SNAPSHOT}" \
  --model tiny --seq-len 32 --micro-batch 2 --mask-tokens 256 \
  --data-dir "${DATA_DIR}" --out "${WORK_DIR}/analysis.jsonl"

"${PYTHON}" -m poisson_init.probe "${SNAPSHOT}" \
  --model tiny --seq-len 32 --micro-batch 2 \
  --mask-tokens 256 --grad-tokens 64 --attn-tokens 64 --ablation-tokens 128 \
  --context-tokens 0 --routing-tokens 0 --removal-tokens 128 --split 2 \
  --data-dir "${DATA_DIR}" --out "${WORK_DIR}/probe.jsonl"

"${PYTHON}" -m poisson_init.head_profile "${SNAPSHOT}" \
  --model tiny --seq-len 32 --seqs 2 \
  --data-dir "${DATA_DIR}" --out "${WORK_DIR}/heads.jsonl"

echo ""
echo "Smoke verification succeeded across all 5 Table 1 methods."
