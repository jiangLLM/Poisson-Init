#!/usr/bin/env bash
# Launch pretraining for Poisson Init or any Table 1 / ablation method.
#
# Usage:
#   bash scripts/run_method.sh <method> [extra poisson_init.train flags...]

set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash scripts/run_method.sh <method> [extra poisson_init.train flags...]

Table 1 main methods (20k steps, 5B sparse MoE):
  poisson                     Poisson Init (ours: multi-scale RoPE biases + variance-matched W_o)
  base                        Standard bias-free RoPE + MLA + aux-loss-free MoE
  shortconv                   Depthwise causal k=3 convolution on MoE inputs (Blocks 1..19)
  llal                        Early-layer LM auxiliary loss after Block 1 (lambda=0.1 -> 0 over 4k steps)
  poschannel                  Fixed random positional input channel (Blocks 0..19)

Table 2 & Table 4 ablation methods (note: use scripts/run_ablations.sh or --stop-step 6000 for 6k Table 2 runs):
  local-shallow               4-head integer-offset RoPE biases in Blocks 0..19, zeroed W_o
  local                       4-head integer-offset RoPE biases in all 32 blocks, zeroed W_o
  frequency-ladder            16-head hard low-pass RoPE plane cutoffs, zeroed W_o
  cauchy                      Shifted complex-pole Cauchy kernel + variance-matched W_o
  poisson-scaled-eps          Poisson Init + 25x-lower routed-expert AdamW eps (~3.91e-10)
  poisson-scaled-eps-zero-wo  Poisson biases + scaled expert eps + zeroed W_o
  poisson-zero-wo             Poisson biases + standard eps (1e-8) + zeroed W_o

Environment overrides:
  DATA_DIR      Token shard directory containing meta.json (default: ./data/fineweb_edu)
  OUT_DIR       Parent directory for run outputs (default: ./runs)
  MODEL         Model preset: 5b | mid | smoke | tiny (default: 5b)
  SEED          Random seed (default: 0)
  RUN_ID        Custom run directory name (default: <method>-s<seed>)
  NPROC         Processes per node (default: auto-detected GPU count, or 1 on CPU)
  NO_TORCHRUN   Set to 1 to force single-process launch without torchrun
  PYTHON        Python interpreter (default: python3)
  TORCHRUN      torchrun binary (default: sibling of PYTHON, else torchrun in PATH)
EOF
}

if [[ $# -lt 1 ]] || [[ "${1}" == "-h" ]] || [[ "${1}" == "--help" ]] || [[ "${1}" == "--list" ]]; then
  usage
  exit 0
fi

REPO_ROOT="$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1

PYTHON="${PYTHON:-python3}"

for arg in "$@"; do
  if [[ "${arg}" == "-h" ]] || [[ "${arg}" == "--help" ]]; then
    exec "${PYTHON}" -m poisson_init.train --help
  fi
done

METHOD="$1"
shift
if [[ "${1:-}" == "--" ]]; then
  shift
fi

# Only inject env-var overrides that the caller actually exported/set, so `--config` JSON fields
# and explicit CLI flags (`--seed`, `--model`, `--run-id`, `--data-dir`, `--out-dir`) take natural precedence.
ENV_ARGS=(--method "${METHOD}")
if [[ -n "${MODEL:-}" ]]; then
  ENV_ARGS+=(--model "${MODEL}")
fi
if [[ -n "${SEED:-}" ]]; then
  ENV_ARGS+=(--seed "${SEED}")
fi
if [[ -n "${RUN_ID:-}" ]]; then
  ENV_ARGS+=(--run-id "${RUN_ID}")
fi
if [[ -n "${DATA_DIR:-}" ]]; then
  ENV_ARGS+=(--data-dir "${DATA_DIR}")
fi
if [[ -n "${OUT_DIR:-}" ]]; then
  ENV_ARGS+=(--out-dir "${OUT_DIR}")
fi

FINAL_ARGS=("${ENV_ARGS[@]}" "$@")

# Pre-flight validation: parse configuration, check data_dir/meta.json before mkdir or spawning torchrun ranks,
# and extract resolved (method, model, seed, data_dir, out_dir, run_id, has_cuda, gpu_count).
PREFLIGHT="$("${PYTHON}" - "${REPO_ROOT}" "${FINAL_ARGS[@]}" <<'PY'
import os
import sys
from pathlib import Path
import torch
from poisson_init.config import parse_train_config

repo_root = Path(sys.argv[1])
cfg = parse_train_config(sys.argv[2:])

data_path = Path(cfg.data_dir)
if not (data_path / "meta.json").is_file() and not data_path.is_absolute():
    candidate = repo_root / data_path
    if (candidate / "meta.json").is_file():
        data_path = candidate

if not (data_path / "meta.json").is_file():
    sys.stderr.write(
        f"Error: token shard manifest not found at '{data_path / 'meta.json'}'.\n"
        f"Run 'DATA_DIR={data_path} bash scripts/prepare_fineweb.sh' first or pass DATA_DIR=/path/to/shards.\n"
    )
    sys.exit(2)

out_path = Path(cfg.out_dir)
has_cuda = 1 if torch.cuda.is_available() else 0
gpu_count = max(1, torch.cuda.device_count()) if has_cuda else 1

for item in (
    cfg.method,
    cfg.model,
    str(cfg.seed),
    str(data_path),
    str(out_path),
    cfg.run_id,
    str(has_cuda),
    str(gpu_count),
):
    print(item)
PY
)"

RESOLVED=()
while IFS= read -r line; do
  RESOLVED+=("${line}")
done <<< "${PREFLIGHT}"

RES_METHOD="${RESOLVED[0]}"
RES_MODEL="${RESOLVED[1]}"
RES_SEED="${RESOLVED[2]}"
RES_DATA_DIR="${RESOLVED[3]}"
RES_OUT_DIR="${RESOLVED[4]}"
RES_RUN_ID="${RESOLVED[5]}"
HAS_CUDA="${RESOLVED[6]}"
GPU_COUNT="${RESOLVED[7]}"

if [[ -z "${NPROC:-}" ]]; then
  NPROC="${GPU_COUNT}"
fi

# Validate world-size compatibility before creating directories or launching processes.
"${PYTHON}" -c '
import sys
from poisson_init.config import parse_train_config
cfg = parse_train_config(sys.argv[2:])
cfg.validate(int(sys.argv[1]))
' "${NPROC}" "${FINAL_ARGS[@]}" --data-dir "${RES_DATA_DIR}" --out-dir "${RES_OUT_DIR}"

PYTHON_EXE="$(command -v "${PYTHON}" 2>/dev/null || true)"
PYTHON_BIN_DIR=""
if [[ -n "${PYTHON_EXE}" ]]; then
  PYTHON_BIN_DIR="$(CDPATH='' cd -- "$(dirname -- "${PYTHON_EXE}")" 2>/dev/null && pwd || true)"
fi
if [[ -z "${TORCHRUN:-}" ]]; then
  if [[ -n "${PYTHON_BIN_DIR}" ]] && [[ -f "${PYTHON_BIN_DIR}/torchrun" ]] && [[ -x "${PYTHON_BIN_DIR}/torchrun" ]]; then
    TORCHRUN="${PYTHON_BIN_DIR}/torchrun"
  else
    TORCHRUN="torchrun"
  fi
fi

RUN_DIR="${RES_OUT_DIR}/${RES_RUN_ID}"
mkdir -p "${RUN_DIR}"
LOG_FILE="${RUN_DIR}/train.log"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

LAUNCH_ARGS=("${FINAL_ARGS[@]}" --data-dir "${RES_DATA_DIR}" --out-dir "${RES_OUT_DIR}")

if [[ "${NPROC}" -gt 1 ]] || { [[ "${HAS_CUDA}" == "1" ]] && [[ "${NO_TORCHRUN:-0}" != "1" ]]; }; then
  if ! command -v "${TORCHRUN}" >/dev/null 2>&1; then
    echo "Error: torchrun binary '${TORCHRUN}' not found in PATH." >&2
    exit 1
  fi
  echo "[Poisson-Init] Launching ${RES_METHOD} (${RES_MODEL}, seed=${RES_SEED}) via torchrun (${NPROC} ranks) -> ${RUN_DIR}"
  "${TORCHRUN}" --standalone --nproc_per_node "${NPROC}" \
    -m poisson_init.train \
    "${LAUNCH_ARGS[@]}" 2>&1 | tee -a "${LOG_FILE}"
else
  echo "[Poisson-Init] Launching ${RES_METHOD} (${RES_MODEL}, seed=${RES_SEED}) in single-process mode -> ${RUN_DIR}"
  "${PYTHON}" -m poisson_init.train \
    "${LAUNCH_ARGS[@]}" 2>&1 | tee -a "${LOG_FILE}"
fi
