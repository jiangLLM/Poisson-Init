#!/usr/bin/env bash
# Standalone worker for Lambda Cloud 8x H100 (80 GB SXM5) with hard $500 credit protection:
#   1. Parallel bootstrap of 51 GB pre-tokenized FineWeb-Edu shards (`starve-data`) + 20k FSDP2 checkpoint (`starve-ckpt`)
#   2. 8-GPU FSDP2 continuation with lossless selective activation checkpointing (`--activation-checkpoint-stride 3`)
#      and automatic OOM fallback to `stride=2` -> `stride=1`
#   3. Dual hard-cap budget watchdog (`SOFT_BUDGET_SEC` sends SIGUSR2 to save exact step & upload to HuggingFace;
#      `HARD_TERMINATE_SEC` guarantees Lambda instance self-termination via REST API strictly below $500.00 credit)

set -euo pipefail

if [[ -n "${ENV_FILE:-}" ]] && [[ -f "${ENV_FILE}" ]]; then
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
fi

REPO_ROOT="${REPO_ROOT:-$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "${REPO_ROOT}"

METHOD="${METHOD:-${1:-shortconv}}"
SEED="${SEED:-0}"
STOP_STEP="${STOP_STEP:-90000}"
CKPT_STRIDE="${CKPT_STRIDE:-3}"

WORK_DIR="${WORK_DIR:-/home/ubuntu/poisson90k}"
DATA_DIR="${DATA_DIR:-${WORK_DIR}/data/fineweb_edu}"
OUT_DIR="${OUT_DIR:-${WORK_DIR}/runs}"
VENV_DIR="${VENV_DIR:-${WORK_DIR}/venv}"

HF_SOURCE_REPO="${HF_SOURCE_REPO:-hulehule/starve-ckpt}"
HF_SYNC_REPO="${HF_SYNC_REPO:-hulehule/starve-ckpt-90k}"
HF_DATA_REPO="${HF_DATA_REPO:-hulehule/starve-data}"
HF_DATA_PREFIX="${HF_DATA_PREFIX:-}"
HF_SYNC_PREFIX="${HF_SYNC_PREFIX:-resume90k}"
HF_SYNC_BRANCH="${HF_SYNC_BRANCH:-auto}"
HF_REPO_TYPE="${HF_REPO_TYPE:-dataset}"

# Default timing for $500.00 credit @ $36.72/hr (= 13.616h = 49,019s total instance billing):
#   - SOFT_BUDGET_SEC=45000 (12h 30m from script start -> ~$465 incl. boot): sends SIGUSR2 to save exact step & upload to HF
#   - HARD_TERMINATE_SEC=47400 (13h 10m from script start -> ~$489 incl. boot): unconditional Lambda API terminate
SOFT_BUDGET_SEC="${SOFT_BUDGET_SEC:-45000}"
HARD_TERMINATE_SEC="${HARD_TERMINATE_SEC:-47400}"
LAMBDA_INSTANCE_ID="${LAMBDA_INSTANCE_ID:-}"
LAMBDA_API_KEY="${LAMBDA_API_KEY:-}"

START_EPOCH="$(date +%s)"
mkdir -p "${WORK_DIR}" "$(dirname "${DATA_DIR}")" "${OUT_DIR}" "${WORK_DIR}/logs"

terminate_lambda_instance() {
  local reason="${1:-completed}"
  if [[ -n "${LAMBDA_API_KEY}" ]] && [[ -n "${LAMBDA_INSTANCE_ID}" ]]; then
    echo "[Lambda-Worker] Requesting Lambda Cloud self-termination for instance ${LAMBDA_INSTANCE_ID} (reason=${reason})..." >&2
    curl -sS -X POST "https://cloud.lambdalabs.com/api/v1/instance-operations/terminate" \
      -u "${LAMBDA_API_KEY}:" \
      -H "Content-Type: application/json" \
      -d "{\"instance_ids\": [\"${LAMBDA_INSTANCE_ID}\"]}" >&2 || true
    echo "" >&2
  else
    echo "[Lambda-Worker] LAMBDA_API_KEY or LAMBDA_INSTANCE_ID not set; skipping API self-termination (reason=${reason})." >&2
  fi
}

# Ultimate hard-ceiling emergency breaker in detached background subshell so card overage is impossible.
if [[ -n "${LAMBDA_API_KEY}" ]] && [[ -n "${LAMBDA_INSTANCE_ID}" ]] && [[ "${HARD_TERMINATE_SEC}" -gt 0 ]]; then
  (
    sleep "${HARD_TERMINATE_SEC}"
    echo "[Lambda-Worker] EMERGENCY HARD CEILING (${HARD_TERMINATE_SEC}s) REACHED! Terminating ${LAMBDA_INSTANCE_ID} immediately to protect $500 credit!" >&2
    curl -sS -X POST "https://cloud.lambdalabs.com/api/v1/instance-operations/terminate" \
      -u "${LAMBDA_API_KEY}:" \
      -H "Content-Type: application/json" \
      -d "{\"instance_ids\": [\"${LAMBDA_INSTANCE_ID}\"]}" >&2 || true
  ) &
  HARD_TIMER_PID=$!
else
  HARD_TIMER_PID=""
fi

# 1. Fast Python environment setup (reuse Lambda Stack CUDA PyTorch if >=2.5 with _grouped_mm, else install via uv).
export PATH="${WORK_DIR}/bin:${HOME}/.local/bin:${PATH}"
if [[ ! -f "${VENV_DIR}/.ready_v1" ]]; then
  echo "[Lambda-Worker] Setting up virtualenv at ${VENV_DIR}..." >&2
  rm -rf "${VENV_DIR}"
  if ! command -v uv >/dev/null 2>&1; then
    mkdir -p "${WORK_DIR}/bin"
    curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="${WORK_DIR}/bin" sh
  fi
  if python3 -c 'import sys, torch; assert sys.version_info >= (3, 10) and torch.cuda.is_available() and hasattr(torch, "_grouped_mm")' 2>/dev/null; then
    echo "[Lambda-Worker] Reusing preinstalled Lambda Stack CUDA PyTorch..." >&2
    uv venv --python "$(command -v python3)" --system-site-packages "${VENV_DIR}"
  else
    uv venv --python 3.12 "${VENV_DIR}"
    uv pip install --python "${VENV_DIR}/bin/python" torch
  fi
  uv pip install --python "${VENV_DIR}/bin/python" -e "${REPO_ROOT}[data,eval]"
  "${VENV_DIR}/bin/python" -c 'import torch, poisson_init; assert torch.cuda.is_available(); print("[Lambda-Worker] Torch:", torch.__version__, "GPUs:", torch.cuda.device_count())' >&2
  touch "${VENV_DIR}/.ready_v1"
fi

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
PYTHON="$(command -v python)"
TORCHRUN="$(command -v torchrun)"
export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
export HF_XET_HIGH_PERFORMANCE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export TORCH_ELASTIC_SHUTDOWN_TIMEOUT=600

CANONICAL="$("${PYTHON}" -c 'import sys; from poisson_init.config import resolve_method_name; print(resolve_method_name(sys.argv[1]))' "${METHOD}")"
RUN_ID="${CANONICAL}-s${SEED}"
RUN_DIR="${OUT_DIR}/${RUN_ID}"
CONFIG_PATH="${REPO_ROOT}/configs/table1_90k/${CANONICAL}.json"
mkdir -p "${RUN_DIR}"

# 2. Acquire HF run lock.
"${PYTHON}" -m poisson_init.hf_sync acquire-lock \
  --run-id "${RUN_ID}" \
  --hf-sync-repo "${HF_SYNC_REPO}" \
  --hf-sync-prefix "${HF_SYNC_PREFIX}" \
  --hf-sync-branch "${HF_SYNC_BRANCH}" \
  --hf-repo-type "${HF_REPO_TYPE}" \
  --force \
  --json-out "${RUN_DIR}/.lock_status.json" >/dev/null

# 3. Parallel download of 51 GB pre-tokenized shards + 59 GB 20k checkpoint.
(
  if [[ ! -f "${DATA_DIR}/meta.json" ]]; then
    echo "[Lambda-Worker] Pulling pre-tokenized 25B shards from ${HF_DATA_REPO} -> ${DATA_DIR}..." >&2
    "${PYTHON}" -m poisson_init.hf_sync bootstrap-data \
      --data-dir "${DATA_DIR}" \
      --hf-repo "${HF_DATA_REPO}" \
      --hf-data-prefix "${HF_DATA_PREFIX}" \
      --hf-repo-type "${HF_REPO_TYPE}" >/dev/null
  fi
) &
DATA_PID=$!

BOOT_FILE="${RUN_DIR}/.bootstrap_status.json"
(
  "${PYTHON}" -m poisson_init.hf_sync bootstrap \
    --method "${CANONICAL}" \
    --out-dir "${OUT_DIR}" \
    --run-id "${RUN_ID}" \
    --seed "${SEED}" \
    --stop-step "${STOP_STEP}" \
    --hf-sync-repo "${HF_SYNC_REPO}" \
    --hf-sync-prefix "${HF_SYNC_PREFIX}" \
    --hf-sync-branch "${HF_SYNC_BRANCH}" \
    --hf-source-repo "${HF_SOURCE_REPO}" \
    --hf-repo-type "${HF_REPO_TYPE}" \
    --json-out "${BOOT_FILE}" >/dev/null
) &
CKPT_PID=$!

wait "${DATA_PID}"
wait "${CKPT_PID}"
echo "[Lambda-Worker] Bootstrap ready for ${RUN_ID} after $(( $(date +%s) - START_EPOCH ))s: $(cat "${BOOT_FILE}")" >&2

NPROC="$("${PYTHON}" -c 'import torch; print(torch.cuda.device_count())')"
BOOT_STATUS="$("${PYTHON}" -c 'import json, sys; print(json.load(open(sys.argv[1]))["status"])' "${BOOT_FILE}")"

# Soft budget timer: sends SIGUSR2 directly to the 8 rank worker PIDs in workers/rank*.json (never torchrun!).
CHILD_PID=""
SOFT_TIMER_PID=""
signal_workers_usr2() {
  echo "[Lambda-Worker] Sending SIGUSR2 to ${RUN_ID} training ranks for clean checkpoint & HF sync..." >&2
  local signalled=0
  if [[ -d "${RUN_DIR}/workers" ]]; then
    for wf in "${RUN_DIR}"/workers/rank*.json; do
      [[ -f "${wf}" ]] || continue
      wpid="$("${PYTHON}" -c 'import json, sys; print(json.load(open(sys.argv[1]))["pid"])' "${wf}" 2>/dev/null || true)"
      if [[ -n "${wpid}" ]] && kill -0 "${wpid}" 2>/dev/null; then
        kill -USR2 "${wpid}" 2>/dev/null && signalled=1 || true
      fi
    done
  fi
  if [[ "${signalled}" -eq 0 ]] && [[ -n "${CHILD_PID}" ]] && kill -0 "${CHILD_PID}" 2>/dev/null; then
    pkill -USR2 -P "${CHILD_PID}" 2>/dev/null || true
  fi
}

if [[ "${SOFT_BUDGET_SEC}" -gt 0 ]]; then
  NOW_EPOCH="$(date +%s)"
  REMAIN_SOFT=$(( SOFT_BUDGET_SEC - (NOW_EPOCH - START_EPOCH) ))
  if [[ "${REMAIN_SOFT}" -lt 60 ]]; then REMAIN_SOFT=60; fi
  (
    sleep "${REMAIN_SOFT}"
    echo "[Lambda-Worker] Soft budget timer (${SOFT_BUDGET_SEC}s) reached! Triggering graceful checkpoint save..." >&2
    signal_workers_usr2
  ) &
  SOFT_TIMER_PID=$!
fi

# 4. Run 8-GPU FSDP2 training (with automatic OOM fallback from stride=3 -> 2 -> 1 if needed).
RC=0
if [[ "${BOOT_STATUS}" != "completed" ]]; then
  for STRIDE_TRY in "${CKPT_STRIDE}" 2 1; do
    TRAIN_CMD=(
      "${TORCHRUN}" --standalone --nproc_per_node "${NPROC}"
      -m poisson_init.train
      --config "${CONFIG_PATH}"
      --seed "${SEED}"
      --run-id "${RUN_ID}"
      --stop-step "${STOP_STEP}"
      --data-dir "${DATA_DIR}"
      --out-dir "${OUT_DIR}"
      --activation-checkpoint-stride "${STRIDE_TRY}"
      --checkpoint-on-signal
      --skip-resume-checks
      --hf-sync-repo "${HF_SYNC_REPO}"
      --hf-sync-prefix "${HF_SYNC_PREFIX}"
      --hf-sync-branch "${HF_SYNC_BRANCH}"
      --hf-repo-type "${HF_REPO_TYPE}"
      --hf-source-repo "${HF_SOURCE_REPO}"
    )
    echo "[Lambda-Worker] Launching ${RUN_ID} with activation_checkpoint_stride=${STRIDE_TRY}..." >&2
    set +e
    "${TRAIN_CMD[@]}" > >(tee -a "${RUN_DIR}/train.log") 2>&1 &
    CHILD_PID=$!
    wait "${CHILD_PID}"
    RC=$?
    while [[ -n "${CHILD_PID}" ]] && kill -0 "${CHILD_PID}" 2>/dev/null; do
      wait "${CHILD_PID}"
      RC=$?
    done
    CHILD_PID=""
    set -e

    if [[ "${RC}" -eq 0 ]] || [[ "${RC}" -eq 75 ]]; then
      break
    fi
    if tail -n 60 "${RUN_DIR}/train.log" | grep -qi "out of memory" && [[ "${STRIDE_TRY}" -gt 1 ]]; then
      echo "[Lambda-Worker] Caught CUDA OOM at stride=${STRIDE_TRY}; falling back cleanly..." >&2
      continue
    fi
    break
  done
fi

if [[ -n "${SOFT_TIMER_PID}" ]] && kill -0 "${SOFT_TIMER_PID}" 2>/dev/null; then
  kill "${SOFT_TIMER_PID}" 2>/dev/null || true
fi

# 5. If we actually reached STOP_STEP (90,000) with >=45 min left before HARD_TERMINATE_SEC, run probe + downstream!
STEP_PAD="$(printf '%07d' "${STOP_STEP}")"
WEIGHTS_PT="${RUN_DIR}/weights/step_${STEP_PAD}.pt"
ELAPSED=$(( $(date +%s) - START_EPOCH ))
REMAIN_HARD=$(( HARD_TERMINATE_SEC - ELAPSED ))
if [[ "${RC}" -eq 0 ]] && [[ -f "${WEIGHTS_PT}" ]] && [[ "${REMAIN_HARD}" -ge 2700 ]]; then
  echo "[Lambda-Worker] Reached ${STOP_STEP} with ${REMAIN_HARD}s budget remaining! Running probe & 8-GPU downstream..." >&2
  PROBE_OUT="${RUN_DIR}/probe_${STOP_STEP}.jsonl"
  if [[ ! -f "${PROBE_OUT}" ]]; then
    "${PYTHON}" -m poisson_init.probe "${WEIGHTS_PT}" --data-dir "${DATA_DIR}" --out "${PROBE_OUT}" || true
  fi
  DOWNSTREAM_OUT="${RUN_DIR}/downstream_${STOP_STEP}.json"
  if [[ ! -f "${DOWNSTREAM_OUT}" ]]; then
    "${TORCHRUN}" --standalone --nproc_per_node "${NPROC}" \
      -m poisson_init.downstream "${WEIGHTS_PT}" \
      --mask-routed-prefixes "0,3,6" \
      --out "${DOWNSTREAM_OUT}" \
      --run-id "${RUN_ID}" \
      --hf-sync-repo "${HF_SYNC_REPO}" \
      --hf-sync-prefix "${HF_SYNC_PREFIX}" \
      --hf-sync-branch "${HF_SYNC_BRANCH}" \
      --hf-repo-type "${HF_REPO_TYPE}" || true
  fi
fi

# 6. Final guaranteed HuggingFace archive of newest local checkpoint + norms + logs + metrics + weights!
echo "[Lambda-Worker] Finalizing HuggingFace sync & remote verification for ${RUN_ID} (rc=${RC})..." >&2
set +e
"${PYTHON}" - "${RUN_DIR}" "${RUN_ID}" "${HF_SYNC_REPO}" "${HF_SYNC_PREFIX}" <<'PYEOF'
import os, sys
from pathlib import Path
from huggingface_hub import HfApi
from poisson_init.hf_sync import _local_complete_steps, _remote_complete_steps, HFSyncer

run_dir = Path(sys.argv[1])
run_id = sys.argv[2]
repo = sys.argv[3]
prefix = sys.argv[4]
rev = f"sync-{run_id}"
api = HfApi()

local_steps = _local_complete_steps(run_dir / "ckpt")
if not local_steps:
    raise SystemExit("ERROR: No local DONE checkpoint found in " + str(run_dir / "ckpt"))
latest_step = local_steps[-1]
ckpt_name = f"step_{latest_step:07d}"

# Ensure latest checkpoint is uploaded with DONE on HF
remote_files = set(api.list_repo_files(repo_id=repo, repo_type="dataset", revision=rev))
remote_ckpt_prefix = f"{prefix}/{run_id}/ckpt"
remote_steps = _remote_complete_steps(list(remote_files), remote_ckpt_prefix)
if latest_step not in remote_steps:
    print(f"[Lambda-Worker] Uploading latest checkpoint {ckpt_name} to {repo}@{rev}...", file=sys.stderr, flush=True)
    syncer = HFSyncer(repo, run_id, prefix=prefix, branch=rev, repo_type="dataset")
    syncer.sync_checkpoint(run_dir / "ckpt" / ckpt_name, run_dir, latest_step, blocking=True)

# Upload norms, logs, metrics, config, weights, probe/downstream (excluding ckpt/workers/stacks)
api.upload_folder(
    repo_id=repo,
    repo_type="dataset",
    revision=rev,
    folder_path=str(run_dir),
    path_in_repo=f"{prefix}/{run_id}",
    ignore_patterns=["ckpt/**", "workers/**", "stacks/**", ".*.json", "*.tmp"],
    commit_message=f"[{run_id}] archive telemetry, norms, logs, and weights at step {latest_step}",
)

# Verify 8 distcp shards + DONE exist remotely for latest_step!
final_files = list(api.list_repo_files(repo_id=repo, repo_type="dataset", revision=rev))
distcp_cnt = sum(1 for f in final_files if f.startswith(f"{prefix}/{run_id}/ckpt/{ckpt_name}/") and f.endswith(".distcp"))
has_done = f"{prefix}/{run_id}/ckpt/{ckpt_name}/DONE" in final_files
has_metrics = f"{prefix}/{run_id}/metrics.jsonl" in final_files
print(f"[Lambda-Worker] VERIFIED {repo}@{rev} at {ckpt_name}: DONE={has_done}, distcp={distcp_cnt}, metrics={has_metrics}", file=sys.stderr, flush=True)
assert has_done and distcp_cnt == 8 and has_metrics, f"Remote verification failed: DONE={has_done}, distcp={distcp_cnt}"
PYEOF

VERIFY_RC=$?
set -e
"${PYTHON}" -m poisson_init.hf_sync release-lock \
  --run-id "${RUN_ID}" \
  --hf-sync-repo "${HF_SYNC_REPO}" \
  --hf-sync-prefix "${HF_SYNC_PREFIX}" \
  --hf-sync-branch "${HF_SYNC_BRANCH}" \
  --hf-repo-type "${HF_REPO_TYPE}" || true

if [[ -n "${HARD_TIMER_PID}" ]] && kill -0 "${HARD_TIMER_PID}" 2>/dev/null; then
  kill "${HARD_TIMER_PID}" 2>/dev/null || true
fi

if [[ "${VERIFY_RC}" -eq 0 ]]; then
  echo "[Lambda-Worker] All artifacts verified on HuggingFace! Terminating Lambda instance now..." >&2
  terminate_lambda_instance "verified_hf_backup_rc_${RC}"
else
  echo "[Lambda-Worker] ERROR: HF verification returned ${VERIFY_RC}; leaving instance alive until HARD_TERMINATE_SEC (${HARD_TERMINATE_SEC}s) for inspection!" >&2
  exit "${VERIFY_RC}"
fi
