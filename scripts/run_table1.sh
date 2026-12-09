#!/usr/bin/env bash
# Convenient launcher for reproducing Table 1 (Poisson Init + all 4 baselines).
#
# Examples:
#   DATA_DIR=/path/to/fineweb_edu bash scripts/run_table1.sh poisson
#   DATA_DIR=/path/to/fineweb_edu bash scripts/run_table1.sh shortconv
#   DATA_DIR=/path/to/fineweb_edu bash scripts/run_table1.sh llal
#   DATA_DIR=/path/to/fineweb_edu bash scripts/run_table1.sh poschannel
#   DATA_DIR=/path/to/fineweb_edu bash scripts/run_table1.sh base
#   DATA_DIR=/path/to/fineweb_edu bash scripts/run_table1.sh all
#   DATA_DIR=/path/to/data bash scripts/run_table1.sh base poisson -- --stop-step 6000

set -euo pipefail

REPO_ROOT="$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

PYTHON="${PYTHON:-python3}"
ALL_TABLE1=(base shortconv llal poschannel poisson)

usage() {
  cat <<'EOF'
Usage:
  bash scripts/run_table1.sh --list
  bash scripts/run_table1.sh all [[--] extra train.py flags...]
  bash scripts/run_table1.sh <method> [<method> ...] [[--] extra train.py flags...]

Table 1 methods (configs in configs/table1/*.json):
  base         Standard bias-free RoPE + MLA + aux-loss-free MoE
  shortconv    Residual depthwise causal conv (k=3) on MoE inputs in Blocks 1..19
  llal         Early-layer LM auxiliary loss after Block 1 (lambda=0.1, 4k linear decay)
  poschannel   Fixed token-shared random vector in rotary projections (Blocks 0..19)
  poisson      Poisson Init (Algorithm 1: multi-scale RoPE biases + variance-matched W_o)

Environment overrides:
  DATA_DIR, OUT_DIR, SEED, MODEL, RUN_ID (single method only), NPROC, NO_TORCHRUN, PYTHON, TORCHRUN
EOF
}

if [[ $# -eq 0 ]] || [[ "${1}" == "-h" ]] || [[ "${1}" == "--help" ]] || [[ "${1}" == "--list" ]]; then
  usage
  exit 0
fi

SELECTED=()
EXTRA_FLAGS=()
PARSING_EXTRA=0

add_method_unique() {
  local target="$1"
  local existing
  for existing in ${SELECTED[@]+"${SELECTED[@]}"}; do
    if [[ "${existing}" == "${target}" ]]; then
      return 0
    fi
  done
  SELECTED+=("${target}")
}

for arg in "$@"; do
  if [[ "${PARSING_EXTRA}" -eq 1 ]]; then
    EXTRA_FLAGS+=("${arg}")
  elif [[ "${arg}" == "--" ]]; then
    PARSING_EXTRA=1
  elif [[ "${arg}" == -* ]]; then
    PARSING_EXTRA=1
    EXTRA_FLAGS+=("${arg}")
  elif [[ "${arg}" == "all" ]]; then
    for m in "${ALL_TABLE1[@]}"; do
      add_method_unique "${m}"
    done
  else
    case "${arg}" in
      base|shortconv|llal|poschannel|poisson)
        add_method_unique "${arg}"
        ;;
      conv)
        add_method_unique "shortconv"
        ;;
      poschan)
        add_method_unique "poschannel"
        ;;
      *)
        echo "Error: '${arg}' is not a Table 1 method (expected one of: all, base, shortconv, llal, poschannel, poisson)." >&2
        echo "Tip: pass extra train.py flags after '--', or use scripts/run_ablations.sh for Table 2 / Table 4 runs." >&2
        exit 1
        ;;
    esac
  fi
done

if [[ "${#SELECTED[@]}" -eq 0 ]]; then
  echo "Error: no Table 1 method specified." >&2
  usage >&2
  exit 1
fi

HAS_FIXED_RUN_ID=0
if [[ -n "${RUN_ID:-}" ]]; then
  HAS_FIXED_RUN_ID=1
fi
for flag in ${EXTRA_FLAGS[@]+"${EXTRA_FLAGS[@]}"}; do
  if [[ "${flag}" == "--run-id" ]] || [[ "${flag}" == --run-id=* ]]; then
    HAS_FIXED_RUN_ID=1
  fi
done
if [[ "${#SELECTED[@]}" -gt 1 ]] && [[ "${HAS_FIXED_RUN_ID}" -eq 1 ]]; then
  echo "Error: cannot set a single RUN_ID / --run-id when launching multiple Table 1 methods (${SELECTED[*]})." >&2
  exit 1
fi

resolve_run_dir() {
  local method="$1"
  local cfg_path="$2"
  shift 2
  local args=(--method "${method}")
  if [[ -n "${MODEL:-}" ]]; then args+=(--model "${MODEL}"); fi
  if [[ -n "${SEED:-}" ]]; then args+=(--seed "${SEED}"); fi
  if [[ -n "${RUN_ID:-}" ]]; then args+=(--run-id "${RUN_ID}"); fi
  if [[ -n "${OUT_DIR:-}" ]]; then args+=(--out-dir "${OUT_DIR}"); fi
  args+=(--config "${cfg_path}" "$@")
  "${PYTHON}" -c '
import sys
from pathlib import Path
from poisson_init.config import parse_train_config
cfg = parse_train_config(sys.argv[1:])
print(Path(cfg.out_dir) / cfg.run_id)
' "${args[@]}"
}

RUN_DIRS=()
for method in "${SELECTED[@]}"; do
  CONFIG_PATH="${REPO_ROOT}/configs/table1/${method}.json"
  PYTHON="${PYTHON}" \
    bash "${REPO_ROOT}/scripts/run_method.sh" "${method}" \
    --config "${CONFIG_PATH}" \
    ${EXTRA_FLAGS[@]+"${EXTRA_FLAGS[@]}"}
  RUN_DIRS+=("$(resolve_run_dir "${method}" "${CONFIG_PATH}" ${EXTRA_FLAGS[@]+"${EXTRA_FLAGS[@]}"})")
done

echo ""
echo "=== Table 1 Run Summary ==="
"${PYTHON}" -m poisson_init.report "${RUN_DIRS[@]}"
