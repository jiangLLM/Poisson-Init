#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR2@240

# Slurm batch worker for Together AI Preemptible (Spot) 8xH100 nodes:
# Resumes a Table 1 5B sparse MoE 20k checkpoint straight to 90k full cosine annealing
# with zero startup validation overhead, parallel shard + checkpoint bootstrap onto
# persistent shared storage (/data), graceful 5-minute drain preemption + auto-requeue,
# background HuggingFace checkpoint sync, and 8-GPU zero-conversion downstream lm-eval.

set -euo pipefail

if [[ -n "${ENV_FILE:-}" ]] && [[ -f "${ENV_FILE}" ]]; then
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
fi

REPO_ROOT="${REPO_ROOT:-$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "${REPO_ROOT}"

METHOD="${METHOD:-${1:-}}"
if [[ -z "${METHOD}" ]]; then
  echo "[Together-Slurm] Error: METHOD is not set." >&2
  exit 1
fi

WORK_DIR="${WORK_DIR:-/data/${USER:-ubuntu}_poisson90k}"
DATA_DIR="${DATA_DIR:-${WORK_DIR}/data/fineweb_edu}"
OUT_DIR="${OUT_DIR:-${WORK_DIR}/runs}"
VENV_DIR="${VENV_DIR:-${WORK_DIR}/venv}"

HF_SOURCE_REPO="${HF_SOURCE_REPO:-${HF_REPO:-hulehule/starve-ckpt}}"
HF_SYNC_REPO="${HF_SYNC_REPO:-${HF_REPO:+${HF_REPO}-90k}}"
HF_SYNC_REPO="${HF_SYNC_REPO:-hulehule/starve-ckpt-90k}"
HF_SYNC_PREFIX="${HF_SYNC_PREFIX:-resume90k}"
HF_SYNC_BRANCH="${HF_SYNC_BRANCH:-auto}"
HF_REPO_TYPE="${HF_REPO_TYPE:-dataset}"
HF_DATA_REPO="${HF_DATA_REPO:-hulehule/starve-data}"
if [[ -z "${HF_DATA_PREFIX+x}" ]]; then
  if [[ -n "${HF_DATA_REPO}" ]] && [[ "${HF_DATA_REPO}" != "${HF_SYNC_REPO}" ]]; then
    HF_DATA_PREFIX=""
  else
    HF_DATA_PREFIX="fineweb_edu_25b"
  fi
fi

STOP_STEP="${STOP_STEP:-90000}"
SEED="${SEED:-0}"
CKPT_STRIDE="${CKPT_STRIDE:-3}"
RUN_DOWNSTREAM="${RUN_DOWNSTREAM:-1}"
RUN_PROBE="${RUN_PROBE:-1}"
CLEAN_CKPT_AFTER="${CLEAN_CKPT_AFTER:-1}"

mkdir -p "${WORK_DIR}" "$(dirname "${DATA_DIR}")" "${OUT_DIR}"

# Node-local ephemeral NVMe scratch (/scratch has 28 TB NVMe on Together H100 nodes; fallback /tmp).
SCRATCH_BASE="/tmp"
if [[ -d /scratch ]] && [[ -w /scratch ]]; then
  SCRATCH_BASE="/scratch"
fi
LOCAL_SCRATCH="${SCRATCH_BASE}/p90k_${USER:-u}_${SLURM_JOB_ID:-$$}_${METHOD}"
mkdir -p "${LOCAL_SCRATCH}/tmp" "${LOCAL_SCRATCH}/triton" "${LOCAL_SCRATCH}/inductor" "${LOCAL_SCRATCH}/hf" "${LOCAL_SCRATCH}/uv"
export TMPDIR="${LOCAL_SCRATCH}/tmp"
export TRITON_CACHE_DIR="${LOCAL_SCRATCH}/triton"
export TORCHINDUCTOR_CACHE_DIR="${LOCAL_SCRATCH}/inductor"
export HF_HOME="${LOCAL_SCRATCH}/hf"
export UV_CACHE_DIR="${LOCAL_SCRATCH}/uv"

echo "[Together-Slurm] Job ${SLURM_JOB_ID:-local} (restarts=${SLURM_RESTART_COUNT:-0}) on $(hostname) | method=${METHOD} | work=${WORK_DIR} | scratch=${LOCAL_SCRATCH}" >&2

# 1. Shared Python >=3.11 + CUDA PyTorch virtualenv via `uv` (serialized once across all Slurm nodes via flock;
#    `uv venv` does not require Debian `python3.12-venv` / `ensurepip`).
export PATH="${WORK_DIR}/bin:${HOME}/.local/bin:${PATH}"
if [[ "${SKIP_INSTALL:-0}" != "1" ]]; then
  (
    flock -x 9
    if [[ ! -f "${VENV_DIR}/.ready_v1" ]]; then
      echo "[Together-Slurm] Initializing shared virtualenv at ${VENV_DIR}..." >&2
      rm -rf "${VENV_DIR}"
      if ! command -v uv >/dev/null 2>&1; then
        mkdir -p "${WORK_DIR}/bin"
        curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="${WORK_DIR}/bin" sh
      fi
      BASE_PY="3.12"
      for cand in python3.12 python3.11 /opt/conda/bin/python python3; do
        if command -v "${cand}" >/dev/null 2>&1; then
          if "${cand}" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
            BASE_PY="$(command -v "${cand}")"
            break
          fi
        fi
      done
      uv venv --python "${BASE_PY}" "${VENV_DIR}"
      if [[ -n "${TORCH_SPEC:-}" ]]; then
        uv pip install --python "${VENV_DIR}/bin/python" "${TORCH_SPEC}"
      fi
      uv pip install --python "${VENV_DIR}/bin/python" -e "${REPO_ROOT}[data,eval]"
      "${VENV_DIR}/bin/python" -c 'import torch, poisson_init; assert torch.cuda.is_available(), "CUDA unavailable!"; print("[Together-Slurm] Verified torch", torch.__version__, "gpus=", torch.cuda.device_count())' >&2
      touch "${VENV_DIR}/.ready_v1"
    fi
  ) 9>"${WORK_DIR}/.venv.lock"
fi

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
PYTHON="$(command -v python)"
TORCHRUN="$(command -v torchrun)"
export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export TORCH_ELASTIC_SHUTDOWN_TIMEOUT="${TORCH_ELASTIC_SHUTDOWN_TIMEOUT:-600}"

CANONICAL="$("${PYTHON}" -c 'import sys; from poisson_init.config import resolve_method_name; print(resolve_method_name(sys.argv[1]))' "${METHOD}")"
RUN_ID="${CANONICAL}-s${SEED}"
RUN_DIR="${OUT_DIR}/${RUN_ID}"
CONFIG_PATH="${REPO_ROOT}/configs/table1_90k/${CANONICAL}.json"
mkdir -p "${RUN_DIR}"

# 2. Preemption signal handling for Together Slurm 5-minute drain window.
CHILD_PID=""
ACTIVE_RUN_ID=""
PREEMPT_TRAPPED=0

cleanup_on_exit() {
  rm -rf "${LOCAL_SCRATCH}" 2>/dev/null || true
}
trap cleanup_on_exit EXIT

forward_preempt() {
  PREEMPT_TRAPPED=1
  echo "[Together-Slurm] Caught preemption/drain signal on $(hostname); signalling rank workers with SIGUSR2..." >&2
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
    pkill -USR2 -P "${CHILD_PID}" 2>/dev/null || pkill -USR2 -f "poisson_init.train" 2>/dev/null || kill -TERM "${CHILD_PID}" 2>/dev/null || true
  fi
}
trap forward_preempt SIGUSR1 SIGUSR2 SIGTERM SIGINT

# 3. Acquire remote lease lock (--force within single Slurm job lineage so auto-requeue after sudden
#    node loss never waits 30 min on the dead node's stale hostname lease).
if [[ -n "${HF_SYNC_REPO}" ]]; then
  "${PYTHON}" -m poisson_init.hf_sync acquire-lock \
    --run-id "${RUN_ID}" \
    --hf-sync-repo "${HF_SYNC_REPO}" \
    --hf-sync-prefix "${HF_SYNC_PREFIX}" \
    --hf-sync-branch "${HF_SYNC_BRANCH}" \
    --hf-repo-type "${HF_REPO_TYPE}" \
    --force \
    --json-out "${RUN_DIR}/.lock_status.json" >/dev/null
  ACTIVE_RUN_ID="${RUN_ID}"
fi

# 4. Overlap shared 25B data shard download (serialized once across nodes via flock) WITH this job's
#    59 GB 20k checkpoint download so all 3 nodes enter step 20,001 in ~60-90 seconds!
(
  flock -x 8
  if [[ ! -f "${DATA_DIR}/meta.json" ]]; then
    PULLED_DATA=0
    if [[ -n "${HF_DATA_REPO}" ]]; then
      echo "[Together-Slurm] Pulling pre-tokenized 25B shards from ${HF_DATA_REPO}:${HF_DATA_PREFIX:-<root>} -> ${DATA_DIR}..." >&2
      if "${PYTHON}" -m poisson_init.hf_sync bootstrap-data \
        --data-dir "${DATA_DIR}" \
        --hf-repo "${HF_DATA_REPO}" \
        --hf-data-prefix "${HF_DATA_PREFIX}" \
        --hf-repo-type "${HF_REPO_TYPE}"; then
        PULLED_DATA=1
      fi
    fi
    if [[ "${PULLED_DATA}" -eq 0 ]]; then
      echo "[Together-Slurm] Fallback: tokenizing 25B FineWeb-Edu shards locally into ${DATA_DIR}..." >&2
      DATA_DIR="${DATA_DIR}" TRAIN_TOKENS=25e9 VAL_TOKENS=2e7 PYTHON="${PYTHON}" \
        bash "${REPO_ROOT}/scripts/prepare_fineweb.sh"
    fi
  fi
) 8>"${WORK_DIR}/.data_prepare.lock" &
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

BOOT_STATUS="$("${PYTHON}" -c 'import json, sys; print(json.load(open(sys.argv[1]))["status"])' "${BOOT_FILE}")"
echo "[Together-Slurm] Data & checkpoint ready for ${RUN_ID}: $(cat "${BOOT_FILE}")" >&2

GPU_COUNT="$("${PYTHON}" -c 'import torch; print(torch.cuda.device_count() if torch.cuda.is_available() else 1)')"
NPROC="${NPROC:-${GPU_COUNT}}"

# 5. Launch 8-GPU FSDP2 continuation straight from latest checkpoint -> 90,000 (lossless stride=3 + OOM fallback).
if [[ "${BOOT_STATUS}" != "completed" ]]; then
  RC=0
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
    )
    if [[ -n "${HF_SYNC_REPO}" ]]; then
      TRAIN_CMD+=(
        --hf-sync-repo "${HF_SYNC_REPO}"
        --hf-sync-prefix "${HF_SYNC_PREFIX}"
        --hf-sync-branch "${HF_SYNC_BRANCH}"
        --hf-repo-type "${HF_REPO_TYPE}"
      )
    fi
    if [[ -n "${HF_SOURCE_REPO}" ]]; then
      TRAIN_CMD+=(--hf-source-repo "${HF_SOURCE_REPO}")
    fi

    echo "[Together-Slurm] Launching on ${NPROC} GPUs (stride=${STRIDE_TRY}): ${TRAIN_CMD[*]}" >&2
    set +e
    "${TRAIN_CMD[@]}" > >(tee -a "${RUN_DIR}/train.log") 2>&1 &
    CHILD_PID=$!
    wait "${CHILD_PID}"
    RC=$?
    # If a signal interrupted `wait` before torchrun finished saving, keep waiting for torchrun!
    while [[ -n "${CHILD_PID}" ]] && kill -0 "${CHILD_PID}" 2>/dev/null; do
      wait "${CHILD_PID}"
      RC=$?
    done
    CHILD_PID=""
    set -e

    if [[ "${RC}" -eq 0 ]] || [[ "${RC}" -eq 75 ]] || [[ "${PREEMPT_TRAPPED}" -eq 1 ]]; then
      break
    fi
    if tail -n 60 "${RUN_DIR}/train.log" | grep -qi "out of memory" && [[ "${STRIDE_TRY}" -gt 1 ]]; then
      echo "[Together-Slurm] Caught CUDA OOM at stride=${STRIDE_TRY}; falling back cleanly..." >&2
      continue
    fi
    break
  done

  if [[ "${RC}" -eq 75 ]] || [[ "${PREEMPT_TRAPPED}" -eq 1 ]]; then
    echo "[Together-Slurm] Preemption checkpoint saved cleanly (rc=${RC}); releasing HF lock & requesting Slurm requeue..." >&2
    if [[ -n "${HF_SYNC_REPO}" ]]; then
      "${PYTHON}" -m poisson_init.hf_sync release-lock \
        --run-id "${RUN_ID}" \
        --hf-sync-repo "${HF_SYNC_REPO}" \
        --hf-sync-prefix "${HF_SYNC_PREFIX}" \
        --hf-sync-branch "${HF_SYNC_BRANCH}" \
        --hf-repo-type "${HF_REPO_TYPE}" || true
    fi
    if [[ -n "${SLURM_JOB_ID:-}" ]] && command -v scontrol >/dev/null 2>&1; then
      scontrol requeue "${SLURM_JOB_ID}" || true
    fi
    exit 75
  elif [[ "${RC}" -ne 0 ]]; then
    echo "[Together-Slurm] Error: training ${RUN_ID} failed with exit code ${RC}." >&2
    exit "${RC}"
  fi
fi

STEP_PAD="$(printf '%07d' "${STOP_STEP}")"
WEIGHTS_PT="${RUN_DIR}/weights/step_${STEP_PAD}.pt"

# 6. Fault-isolated post-training active-attention probe & 8-GPU zero-conversion downstream lm-eval.
if [[ -f "${WEIGHTS_PT}" ]]; then
  PROBE_OUT="${RUN_DIR}/probe_${STOP_STEP}.jsonl"
  if [[ "${RUN_PROBE}" == "1" ]] && [[ ! -f "${PROBE_OUT}" ]]; then
    echo "[Together-Slurm] Running 90k active-attention & mechanistic probe on ${WEIGHTS_PT}..." >&2
    if "${PYTHON}" -m poisson_init.probe "${WEIGHTS_PT}" --data-dir "${DATA_DIR}" --out "${PROBE_OUT}"; then
      if [[ -n "${HF_SYNC_REPO}" ]]; then
        "${PYTHON}" -m poisson_init.hf_sync upload-file \
          --file "${PROBE_OUT}" \
          --rel-path "$(basename "${PROBE_OUT}")" \
          --run-id "${RUN_ID}" \
          --hf-sync-repo "${HF_SYNC_REPO}" \
          --hf-sync-prefix "${HF_SYNC_PREFIX}" \
          --hf-sync-branch "${HF_SYNC_BRANCH}" \
          --hf-repo-type "${HF_REPO_TYPE}" || echo "[Together-Slurm] Warning: probe upload failed." >&2
      fi
    else
      echo "[Together-Slurm] Warning: post-training probe failed for ${RUN_ID}." >&2
    fi
  fi

  DOWNSTREAM_OUT="${RUN_DIR}/downstream_${STOP_STEP}.json"
  if [[ "${RUN_DOWNSTREAM}" == "1" ]] && [[ ! -f "${DOWNSTREAM_OUT}" ]]; then
    echo "[Together-Slurm] Running ${NPROC}-GPU zero-conversion downstream lm-eval on ${WEIGHTS_PT}..." >&2
    if ! "${TORCHRUN}" --standalone --nproc_per_node "${NPROC}" \
      -m poisson_init.downstream "${WEIGHTS_PT}" \
      --mask-routed-prefixes "0,3,6" \
      --out "${DOWNSTREAM_OUT}" \
      --run-id "${RUN_ID}" \
      --hf-sync-repo "${HF_SYNC_REPO}" \
      --hf-sync-prefix "${HF_SYNC_PREFIX}" \
      --hf-sync-branch "${HF_SYNC_BRANCH}" \
      --hf-repo-type "${HF_REPO_TYPE}"; then
      echo "[Together-Slurm] Warning: 8-GPU downstream failed; retrying single-GPU fallback..." >&2
      "${PYTHON}" -m poisson_init.downstream "${WEIGHTS_PT}" \
        --mask-routed-prefixes "0,3,6" \
        --out "${DOWNSTREAM_OUT}" \
        --run-id "${RUN_ID}" \
        --hf-sync-repo "${HF_SYNC_REPO}" \
        --hf-sync-prefix "${HF_SYNC_PREFIX}" \
        --hf-sync-branch "${HF_SYNC_BRANCH}" \
        --hf-repo-type "${HF_REPO_TYPE}" || echo "[Together-Slurm] Warning: downstream eval failed for ${RUN_ID}." >&2
    fi
  fi
fi

# 7. Verify remote HF backup before deleting local 59 GB FSDP2 checkpoint shards.
if [[ "${CLEAN_CKPT_AFTER}" == "1" ]] && [[ -n "${HF_SYNC_REPO}" ]] && [[ -d "${RUN_DIR}/ckpt" ]]; then
  VERIFY_FILE="${RUN_DIR}/.verify_remote.json"
  if "${PYTHON}" -m poisson_init.hf_sync verify-remote \
    --run-id "${RUN_ID}" \
    --step "${STOP_STEP}" \
    --hf-sync-repo "${HF_SYNC_REPO}" \
    --hf-sync-prefix "${HF_SYNC_PREFIX}" \
    --hf-sync-branch "${HF_SYNC_BRANCH}" \
    --hf-repo-type "${HF_REPO_TYPE}" \
    --json-out "${VERIFY_FILE}" >/dev/null; then
    echo "[Together-Slurm] Verified remote HF backup ($(cat "${VERIFY_FILE}")); removing local ${RUN_DIR}/ckpt." >&2
    rm -rf "${RUN_DIR}/ckpt"
  else
    echo "[Together-Slurm] WARNING: Remote HF verification failed for ${RUN_ID}; keeping local ${RUN_DIR}/ckpt intact!" >&2
  fi
fi

if [[ -n "${HF_SYNC_REPO}" ]]; then
  "${PYTHON}" -m poisson_init.hf_sync release-lock \
    --run-id "${RUN_ID}" \
    --hf-sync-repo "${HF_SYNC_REPO}" \
    --hf-sync-prefix "${HF_SYNC_PREFIX}" \
    --hf-sync-branch "${HF_SYNC_BRANCH}" \
    --hf-repo-type "${HF_REPO_TYPE}" || true
fi

echo "[Together-Slurm] Completed ${RUN_ID} -> step ${STOP_STEP} + evaluations!" >&2
