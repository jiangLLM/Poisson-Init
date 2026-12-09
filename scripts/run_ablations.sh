#!/usr/bin/env bash
# Launcher for Table 2 (6k structured attention priors) and Table 4 (20k eps & W_o ablations).
#
# Examples:
#   DATA_DIR=/path/to/fineweb_edu bash scripts/run_ablations.sh table2
#   DATA_DIR=/path/to/fineweb_edu bash scripts/run_ablations.sh table4
#   DATA_DIR=/path/to/fineweb_edu bash scripts/run_ablations.sh cauchy
#   DATA_DIR=/path/to/fineweb_edu bash scripts/run_ablations.sh poisson-zero-wo

set -euo pipefail

REPO_ROOT="$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

PYTHON="${PYTHON:-python3}"

TABLE2_ABLATIONS=(local-shallow local frequency-ladder cauchy)
TABLE4_ABLATIONS=(poisson-scaled-eps poisson-scaled-eps-zero-wo)
ALL_ABLATIONS=(local-shallow local frequency-ladder cauchy poisson-scaled-eps poisson-scaled-eps-zero-wo poisson-zero-wo)

normalize_method() {
  case "$1" in
    ladder) echo "frequency-ladder" ;;
    conv) echo "shortconv" ;;
    poschan) echo "poschannel" ;;
    *) echo "$1" ;;
  esac
}

config_for_method() {
  case "$1" in
    local-shallow) echo "${REPO_ROOT}/configs/ablations/table2_local_shallow.json" ;;
    local) echo "${REPO_ROOT}/configs/ablations/table2_local.json" ;;
    frequency-ladder) echo "${REPO_ROOT}/configs/ablations/table2_frequency_ladder.json" ;;
    cauchy) echo "${REPO_ROOT}/configs/ablations/table2_cauchy.json" ;;
    poisson-scaled-eps) echo "${REPO_ROOT}/configs/ablations/table4_poisson_scaled_eps.json" ;;
    poisson-scaled-eps-zero-wo) echo "${REPO_ROOT}/configs/ablations/table4_poisson_scaled_eps_zero_wo.json" ;;
    poisson-zero-wo) echo "${REPO_ROOT}/configs/ablations/table4_poisson_zero_wo.json" ;;
    base|shortconv|llal|poschannel|poisson) echo "${REPO_ROOT}/configs/table1/$1.json" ;;
    *) return 1 ;;
  esac
}

usage() {
  cat <<'EOF'
Usage:
  bash scripts/run_ablations.sh --list
  bash scripts/run_ablations.sh table2 [[--] extra train.py flags...]
  bash scripts/run_ablations.sh table4 [[--] extra train.py flags...]
  bash scripts/run_ablations.sh all [[--] extra train.py flags...]
  bash scripts/run_ablations.sh <method> [<method> ...] [[--] extra train.py flags...]

Groups:
  table2   6k-step structured attention priors: local-shallow, local, frequency-ladder, cauchy
  table4   20k-step AdamW eps & W_o ablations: poisson-scaled-eps, poisson-scaled-eps-zero-wo
  all      All 7 ablation configurations (including 6k control poisson-zero-wo)

Individual ablation methods:
  local-shallow | local | frequency-ladder | cauchy
  poisson-scaled-eps | poisson-scaled-eps-zero-wo | poisson-zero-wo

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
  elif [[ "${arg}" == "table2" ]]; then
    for m in "${TABLE2_ABLATIONS[@]}"; do add_method_unique "${m}"; done
  elif [[ "${arg}" == "table4" ]]; then
    for m in "${TABLE4_ABLATIONS[@]}"; do add_method_unique "${m}"; done
  elif [[ "${arg}" == "all" ]]; then
    for m in "${ALL_ABLATIONS[@]}"; do add_method_unique "${m}"; done
  else
    norm="$(normalize_method "${arg}")"
    if ! config_for_method "${norm}" >/dev/null; then
      echo "Error: unknown ablation method '${arg}'." >&2
      usage >&2
      exit 1
    fi
    add_method_unique "${norm}"
  fi
done

if [[ "${#SELECTED[@]}" -eq 0 ]]; then
  echo "Error: no ablation method specified." >&2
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
  echo "Error: cannot set a single RUN_ID / --run-id when launching multiple ablation methods (${SELECTED[*]})." >&2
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
  CFG="$(config_for_method "${method}")"
  PYTHON="${PYTHON}" \
    bash "${REPO_ROOT}/scripts/run_method.sh" "${method}" \
    --config "${CFG}" \
    ${EXTRA_FLAGS[@]+"${EXTRA_FLAGS[@]}"}
  RUN_DIRS+=("$(resolve_run_dir "${method}" "${CFG}" ${EXTRA_FLAGS[@]+"${EXTRA_FLAGS[@]}"})")
done

echo ""
echo "=== Ablation Run Summary ==="
"${PYTHON}" -m poisson_init.report "${RUN_DIRS[@]}"
