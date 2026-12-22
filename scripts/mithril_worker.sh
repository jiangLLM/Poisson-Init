#!/usr/bin/env bash
# Turnkey Spot/Bid launcher for 3 x (8 x H100) Mithril nodes (20k -> 90k full cosine annealing + downstream).
#
# Quickstart across 3 Mithril `8 x H100` Bid machines:
#   Node 0: HF_TOKEN=hf_xxx HF_REPO=<hf-user>/<20k-ckpt-repo> bash scripts/mithril_worker.sh --slot 0
#   Node 1: HF_TOKEN=hf_xxx HF_REPO=<hf-user>/<20k-ckpt-repo> bash scripts/mithril_worker.sh --slot 1
#   Node 2: HF_TOKEN=hf_xxx HF_REPO=<hf-user>/<20k-ckpt-repo> bash scripts/mithril_worker.sh --slot 2
#
# Note: `--slot 0|1|2` is designed specifically for 3 machines:
#   --slot 0 : poisson    -> poschannel
#   --slot 1 : base       -> shortconv
#   --slot 2 : llal
# If running on 4 or 5 machines, pass explicit method names instead of `--slot` so machines never overlap:
#   HF_TOKEN=hf_xxx HF_REPO=<hf-user>/<20k-ckpt-repo> bash scripts/mithril_worker.sh poschannel
#
# Persistent auto-start across SSH disconnects & Mithril Spot pause/reallocation reboots:
#   sudo HF_TOKEN=hf_xxx HF_REPO=<hf-user>/<20k-ckpt-repo> bash scripts/install_mithril_service.sh --slot 0

set -euo pipefail

REPO_ROOT="$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

usage() {
  cat <<'EOF'
Usage:
  HF_TOKEN=hf_xxx HF_REPO=<user/20k-repo> bash scripts/mithril_worker.sh --slot <0|1|2>
  HF_TOKEN=hf_xxx HF_REPO=<user/20k-repo> bash scripts/mithril_worker.sh <method> [<method> ...]

Slots (strictly for 3 x 8xH100 nodes; use explicit method names on >= 4 nodes):
  --slot 0    poisson -> poschannel
  --slot 1    base    -> shortconv
  --slot 2    llal

Environment variables:
  HF_TOKEN            HuggingFace write token (required for gated/private HF repos)
  HF_REPO             Source 20k checkpoint repo; HF_SYNC_REPO defaults to "${HF_REPO}-90k"
  HF_SOURCE_REPO      Read-only HF repo holding initial 20k checkpoints (default: $HF_REPO)
  HF_SYNC_REPO        Dedicated HF repo for 20k->90k rolling checkpoints (default: ${HF_REPO}-90k)
  HF_SYNC_PREFIX      Subdirectory inside HF_SYNC_REPO (default: resume90k)
  HF_SYNC_BRANCH      Branch strategy inside HF_SYNC_REPO ('auto' = per-run sync-<run_id>; default: auto)
  HF_REPO_TYPE        dataset | model (default: dataset)
  HF_DATA_PREFIX      Subdirectory for cached 25B uint16 shards in HF_SYNC_REPO (default: fineweb_edu_25b)
  CACHE_DATA_TO_HF    1 to upload tokenized 25B shards once if missing on HF (default: 1 on slot 0, else 0)
  WORK_DIR            Large persistent/work disk root for data & checkpoints (auto-detected if unset)
  DATA_DIR            Local shard directory (default: $WORK_DIR/data/fineweb_edu)
  OUT_DIR             Local run output directory (default: $WORK_DIR/runs)
  MIN_FREE_GB         Minimum required free disk space in GB before starting (default: 220)
  TORCH_SPEC          Optional explicit pip spec for PyTorch if not using container PyTorch (e.g. torch==2.6.0)
  FORCE_TAKEOVER      1 to override an active remote LOCK.json lease from another host (default: 0)
  STOP_STEP           Target training step (default: 90000)
  RUN_DOWNSTREAM      1 to run 8-GPU lm-eval downstream suite at STOP_STEP (default: 1)
  RUN_PROBE           1 to run 90k active-attention layer probe at STOP_STEP (default: 1)
  CLEAN_CKPT_AFTER    1 to delete local 59 GB ckpt/ shards AFTER verifying remote HF upload (default: 1)
  SKIP_INSTALL        1 to skip virtualenv / pip setup if environment is pre-baked (default: 0)
EOF
}

if [[ $# -eq 0 ]] || [[ "${1}" == "-h" ]] || [[ "${1}" == "--help" ]]; then
  usage
  exit 0
fi

SLOT=""
METHODS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --slot)
      SLOT="${2:-}"
      shift 2
      ;;
    --slot=*)
      SLOT="${1#*=}"
      shift
      ;;
    *)
      METHODS+=("$1")
      shift
      ;;
  esac
done

if [[ -n "${SLOT}" ]]; then
  case "${SLOT}" in
    0) METHODS=(poisson poschannel) ;;
    1) METHODS=(base shortconv) ;;
    2) METHODS=(llal) ;;
    *)
      echo "Error: invalid --slot '${SLOT}' (expected 0, 1, or 2)." >&2
      exit 1
      ;;
  esac
fi

if [[ "${#METHODS[@]}" -eq 0 ]]; then
  echo "Error: specify --slot <0|1|2> or at least one method name." >&2
  exit 1
fi

HF_SOURCE_REPO="${HF_SOURCE_REPO:-${HF_REPO:-}}"
if [[ -z "${HF_SYNC_REPO:-}" ]]; then
  HF_SYNC_REPO="${HF_REPO:+${HF_REPO}-90k}"
fi
HF_SYNC_PREFIX="${HF_SYNC_PREFIX:-resume90k}"
HF_SYNC_BRANCH="${HF_SYNC_BRANCH:-auto}"
HF_REPO_TYPE="${HF_REPO_TYPE:-dataset}"
HF_DATA_PREFIX="${HF_DATA_PREFIX:-fineweb_edu_25b}"
MIN_FREE_GB="${MIN_FREE_GB:-220}"
STOP_STEP="${STOP_STEP:-90000}"
SEED="${SEED:-0}"
RUN_DOWNSTREAM="${RUN_DOWNSTREAM:-1}"
RUN_PROBE="${RUN_PROBE:-1}"
CLEAN_CKPT_AFTER="${CLEAN_CKPT_AFTER:-1}"
MITHRIL_SIGNAL_FILE="${MITHRIL_SIGNAL_FILE:-/opt/mithril/MITHRIL_SIGNAL.yml}"
if [[ -z "${CACHE_DATA_TO_HF:-}" ]]; then
  if [[ "${SLOT}" == "0" ]] || [[ "${METHODS[0]}" == "poisson" ]]; then
    CACHE_DATA_TO_HF=1
  else
    CACHE_DATA_TO_HF=0
  fi
fi

free_gb_at() {
  local target="$1"
  while [[ ! -d "${target}" ]] && [[ "${target}" != "/" ]]; do
    target="$(dirname "${target}")"
  done
  df -Pk "${target}" | awk 'NR==2 {printf "%d", $4 / 1048576}'
}

# 1. Resolve large persistent/work storage root and verify >= MIN_FREE_GB free space (#11).
if [[ -z "${WORK_DIR:-}" ]]; then
  REPO_FREE="$(free_gb_at "${REPO_ROOT}")"
  if [[ "${REPO_FREE}" -ge "${MIN_FREE_GB}" ]]; then
    WORK_DIR="${REPO_ROOT}"
  else
    for cand in /persistent /workspace /data /mnt /ephemeral; do
      if [[ -d "${cand}" ]] && [[ -w "${cand}" ]] && [[ "$(free_gb_at "${cand}")" -ge "${MIN_FREE_GB}" ]]; then
        WORK_DIR="${cand}/poisson-init-work"
        break
      fi
    done
    WORK_DIR="${WORK_DIR:-${REPO_ROOT}}"
  fi
fi
mkdir -p "${WORK_DIR}"
DATA_DIR="${DATA_DIR:-${WORK_DIR}/data/fineweb_edu}"
OUT_DIR="${OUT_DIR:-${WORK_DIR}/runs}"
mkdir -p "$(dirname "${DATA_DIR}")" "${OUT_DIR}"

AVAIL_GB="$(free_gb_at "${OUT_DIR}")"
if [[ "${AVAIL_GB}" -lt "${MIN_FREE_GB}" ]] && [[ ! -f "${DATA_DIR}/meta.json" ]]; then
  echo "Error: ${OUT_DIR} has only ${AVAIL_GB} GB free (< MIN_FREE_GB=${MIN_FREE_GB} GB needed for 50 GB shards + 2x59 GB checkpoints)." >&2
  echo "Set WORK_DIR=/path/to/large/disk (or lower MIN_FREE_GB if data is already on another mount)." >&2
  exit 2
fi

if [[ -z "${HF_SYNC_REPO}" ]]; then
  echo "Warning: HF_REPO / HF_SYNC_REPO is empty! Running without remote HuggingFace Spot backup." >&2
elif [[ -z "${HF_TOKEN:-}" ]] && [[ -z "${HUGGING_FACE_HUB_TOKEN:-}" ]]; then
  echo "Warning: HF_TOKEN is not exported; gated/private HuggingFace downloads or uploads may fail." >&2
fi

# 2. Bootstrap Python environment, preserving container CUDA/NCCL PyTorch via --system-site-packages (#10).
if [[ "${SKIP_INSTALL:-0}" != "1" ]]; then
  if [[ ! -d "${REPO_ROOT}/.venv" ]]; then
    if command -v uv >/dev/null 2>&1; then
      uv venv --system-site-packages "${REPO_ROOT}/.venv" || python3 -m venv --system-site-packages "${REPO_ROOT}/.venv"
    else
      python3 -m venv --system-site-packages "${REPO_ROOT}/.venv"
    fi
  fi
  # shellcheck disable=SC1091
  source "${REPO_ROOT}/.venv/bin/activate"
  if [[ -n "${TORCH_SPEC:-}" ]]; then
    python -m pip install "${TORCH_SPEC}"
  fi
  python -m pip install --no-build-isolation -e '.[data,eval]' || python -m pip install -e '.[data,eval]'
fi

PYTHON="${PYTHON:-$(command -v python)}"
TORCHRUN="${TORCHRUN:-$(command -v torchrun)}"
export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
# Prevent torchrun from SIGKILLing workers after 30s while rank 0 flushes a 59 GB preemption checkpoint (#5).
export TORCH_ELASTIC_SHUTDOWN_TIMEOUT="${TORCH_ELASTIC_SHUTDOWN_TIMEOUT:-600}"
export MITHRIL_SIGNAL_FILE

GPU_COUNT="$("${PYTHON}" -c 'import torch; print(torch.cuda.device_count() if torch.cuda.is_available() else 1)')"
NPROC="${NPROC:-${GPU_COUNT}}"
echo "[Mithril-Worker] Node ready: ${NPROC} GPUs | free=${AVAIL_GB}GB @ ${WORK_DIR} | methods=(${METHODS[*]}) | source=${HF_SOURCE_REPO} -> sync=${HF_SYNC_REPO}" >&2

# 3. Prepare 25B FineWeb-Edu uint16 shards (pull cached binary shards from HF in ~1 min if available).
if [[ ! -f "${DATA_DIR}/meta.json" ]]; then
  PULLED_DATA=0
  if [[ -n "${HF_SYNC_REPO}" ]]; then
    echo "[Mithril-Worker] Checking ${HF_SYNC_REPO}:${HF_DATA_PREFIX} for pre-tokenized FineWeb-Edu shards..." >&2
    if "${PYTHON}" -m poisson_init.hf_sync bootstrap-data \
      --data-dir "${DATA_DIR}" \
      --hf-repo "${HF_SYNC_REPO}" \
      --hf-data-prefix "${HF_DATA_PREFIX}" \
      --hf-repo-type "${HF_REPO_TYPE}"; then
      PULLED_DATA=1
    fi
  fi
  if [[ "${PULLED_DATA}" -eq 0 ]]; then
    echo "[Mithril-Worker] Tokenizing 25B FineWeb-Edu shards locally into ${DATA_DIR}..." >&2
    DATA_DIR="${DATA_DIR}" TRAIN_TOKENS=25e9 VAL_TOKENS=2e7 PYTHON="${PYTHON}" \
      bash "${REPO_ROOT}/scripts/prepare_fineweb.sh"
    if [[ "${CACHE_DATA_TO_HF}" == "1" ]] && [[ -n "${HF_SYNC_REPO}" ]]; then
      echo "[Mithril-Worker] Caching tokenized shards to ${HF_SYNC_REPO}:${HF_DATA_PREFIX} for sibling/respawned nodes..." >&2
      "${PYTHON}" -m poisson_init.hf_sync upload-data \
        --data-dir "${DATA_DIR}" \
        --hf-repo "${HF_SYNC_REPO}" \
        --hf-data-prefix "${HF_DATA_PREFIX}" \
        --hf-repo-type "${HF_REPO_TYPE}" || true
    fi
  fi
fi

# 4. Preemption signal forwarding & background `/opt/mithril/MITHRIL_SIGNAL.yml` watcher (#4, #5).
CHILD_PID=""
ACTIVE_RUN_ID=""
WATCHER_PID=""

signal_training_workers() {
  if [[ -n "${CHILD_PID}" ]] && kill -0 "${CHILD_PID}" 2>/dev/null; then
    # Signal worker python children with SIGUSR2 first so `Preemption` saves cleanly without torchrun's SIGTERM timer.
    pkill -USR2 -P "${CHILD_PID}" 2>/dev/null || kill -TERM "${CHILD_PID}" 2>/dev/null || true
  fi
}

cleanup_watcher() {
  if [[ -n "${WATCHER_PID}" ]] && kill -0 "${WATCHER_PID}" 2>/dev/null; then
    kill "${WATCHER_PID}" 2>/dev/null || true
  fi
}
trap cleanup_watcher EXIT

forward_preempt() {
  echo "[Mithril-Worker] Caught preemption signal; requesting graceful checkpoint save & HF upload..." >&2
  signal_training_workers
  if [[ -n "${CHILD_PID}" ]] && kill -0 "${CHILD_PID}" 2>/dev/null; then
    wait "${CHILD_PID}" || true
  fi
  if [[ -n "${ACTIVE_RUN_ID}" ]] && [[ -n "${HF_SYNC_REPO}" ]]; then
    "${PYTHON}" -m poisson_init.hf_sync release-lock \
      --run-id "${ACTIVE_RUN_ID}" \
      --hf-sync-repo "${HF_SYNC_REPO}" \
      --hf-sync-prefix "${HF_SYNC_PREFIX}" \
      --hf-sync-branch "${HF_SYNC_BRANCH}" \
      --hf-repo-type "${HF_REPO_TYPE}" || true
  fi
  exit 75
}
trap forward_preempt SIGTERM SIGINT SIGUSR2

(
  while true; do
    if [[ -f "${MITHRIL_SIGNAL_FILE}" ]] && grep -q "STATUS_PREEMPTING" "${MITHRIL_SIGNAL_FILE}" 2>/dev/null; then
      echo "[Mithril-Worker] Watcher detected STATUS_PREEMPTING in ${MITHRIL_SIGNAL_FILE}!" >&2
      kill -USR2 "$$" 2>/dev/null || true
      exit 0
    fi
    sleep 3
  done
) &
WATCHER_PID=$!

# 5. Execute assigned methods sequentially.
for METHOD in "${METHODS[@]}"; do
  CANONICAL="$("${PYTHON}" -c 'import sys; from poisson_init.config import resolve_method_name; print(resolve_method_name(sys.argv[1]))' "${METHOD}")"
  RUN_ID="${CANONICAL}-s${SEED}"
  RUN_DIR="${OUT_DIR}/${RUN_ID}"
  CONFIG_PATH="${REPO_ROOT}/configs/table1_90k/${CANONICAL}.json"
  if [[ ! -f "${CONFIG_PATH}" ]]; then
    CONFIG_PATH="${REPO_ROOT}/configs/table1/${CANONICAL}.json"
  fi
  mkdir -p "${RUN_DIR}"

  # Claim per-run lease lock on HuggingFace to guard against multi-node duplicate launches (#14).
  if [[ -n "${HF_SYNC_REPO}" ]]; then
    LOCK_JSON="${RUN_DIR}/.lock_status.json"
    LOCK_FLAGS=(
      --run-id "${RUN_ID}"
      --hf-sync-repo "${HF_SYNC_REPO}"
      --hf-sync-prefix "${HF_SYNC_PREFIX}"
      --hf-sync-branch "${HF_SYNC_BRANCH}"
      --hf-repo-type "${HF_REPO_TYPE}"
      --json-out "${LOCK_JSON}"
    )
    if [[ "${FORCE_TAKEOVER:-0}" == "1" ]]; then
      LOCK_FLAGS+=(--force)
    fi
    if ! "${PYTHON}" -m poisson_init.hf_sync acquire-lock "${LOCK_FLAGS[@]}"; then
      echo "[Mithril-Worker] Skipping ${RUN_ID}: active lease held by another node ($(cat "${LOCK_JSON}" 2>/dev/null || true)). Set FORCE_TAKEOVER=1 to override." >&2
      continue
    fi
    ACTIVE_RUN_ID="${RUN_ID}"
  fi

  echo "================================================================================" >&2
  echo "[Mithril-Worker] Bootstrapping ${CANONICAL} (run_id=${RUN_ID}, target=${STOP_STEP})..." >&2
  echo "================================================================================" >&2
  BOOT_FILE="${RUN_DIR}/.bootstrap_status.json"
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

  BOOT_STATUS="$("${PYTHON}" -c 'import json, sys; print(json.load(open(sys.argv[1]))["status"])' "${BOOT_FILE}")"
  echo "[Mithril-Worker] Bootstrap status: $(cat "${BOOT_FILE}")" >&2

  if [[ "${BOOT_STATUS}" != "completed" ]]; then
    TRAIN_CMD=(
      "${TORCHRUN}" --standalone --nproc_per_node "${NPROC}"
      -m poisson_init.train
      --config "${CONFIG_PATH}"
      --seed "${SEED}"
      --run-id "${RUN_ID}"
      --stop-step "${STOP_STEP}"
      --data-dir "${DATA_DIR}"
      --out-dir "${OUT_DIR}"
      --checkpoint-on-signal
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

    echo "[Mithril-Worker] Launching: ${TRAIN_CMD[*]}" >&2
    set +e
    "${TRAIN_CMD[@]}" > >(tee -a "${RUN_DIR}/train.log") 2>&1 &
    CHILD_PID=$!
    wait "${CHILD_PID}"
    RC=$?
    CHILD_PID=""
    set -e

    if [[ "${RC}" -eq 75 ]]; then
      echo "[Mithril-Worker] Preemption checkpoint saved and synced cleanly (exit 75)." >&2
      if [[ -n "${HF_SYNC_REPO}" ]]; then
        "${PYTHON}" -m poisson_init.hf_sync release-lock \
          --run-id "${RUN_ID}" \
          --hf-sync-repo "${HF_SYNC_REPO}" \
          --hf-sync-prefix "${HF_SYNC_PREFIX}" \
          --hf-sync-branch "${HF_SYNC_BRANCH}" \
          --hf-repo-type "${HF_REPO_TYPE}" || true
      fi
      exit 75
    elif [[ "${RC}" -ne 0 ]]; then
      echo "[Mithril-Worker] Error: training ${RUN_ID} exited with code ${RC}." >&2
      exit "${RC}"
    fi
  else
    echo "[Mithril-Worker] ${RUN_ID} already has step ${STOP_STEP} + exported weights; checking evaluations." >&2
  fi

  STEP_PAD="$(printf '%07d' "${STOP_STEP}")"
  WEIGHTS_PT="${RUN_DIR}/weights/step_${STEP_PAD}.pt"

  # 6. Fault-isolated post-training probe & 8-GPU downstream lm-eval (#8, #9: warnings only on failure).
  if [[ -f "${WEIGHTS_PT}" ]]; then
    PROBE_OUT="${RUN_DIR}/probe_${STOP_STEP}.jsonl"
    if [[ "${RUN_PROBE}" == "1" ]] && [[ ! -f "${PROBE_OUT}" ]]; then
      echo "[Mithril-Worker] Running active-attention & mechanistic probe on ${WEIGHTS_PT}..." >&2
      if "${PYTHON}" -m poisson_init.probe "${WEIGHTS_PT}" --data-dir "${DATA_DIR}" --out "${PROBE_OUT}"; then
        if [[ -n "${HF_SYNC_REPO}" ]]; then
          "${PYTHON}" -m poisson_init.hf_sync upload-file \
            --file "${PROBE_OUT}" \
            --rel-path "$(basename "${PROBE_OUT}")" \
            --run-id "${RUN_ID}" \
            --hf-sync-repo "${HF_SYNC_REPO}" \
            --hf-sync-prefix "${HF_SYNC_PREFIX}" \
            --hf-sync-branch "${HF_SYNC_BRANCH}" \
            --hf-repo-type "${HF_REPO_TYPE}" || echo "[Mithril-Worker] Warning: probe upload failed." >&2
        fi
      else
        echo "[Mithril-Worker] Warning: post-training probe failed for ${RUN_ID}; continuing queue." >&2
      fi
    fi

    DOWNSTREAM_OUT="${RUN_DIR}/downstream_${STOP_STEP}.json"
    if [[ "${RUN_DOWNSTREAM}" == "1" ]] && [[ ! -f "${DOWNSTREAM_OUT}" ]]; then
      echo "[Mithril-Worker] Running ${NPROC}-GPU zero-conversion downstream lm-eval on ${WEIGHTS_PT}..." >&2
      if ! "${TORCHRUN}" --standalone --nproc_per_node "${NPROC}" \
        -m poisson_init.downstream "${WEIGHTS_PT}" \
        --mask-routed-prefixes "0,3,6" \
        --out "${DOWNSTREAM_OUT}" \
        --run-id "${RUN_ID}" \
        --hf-sync-repo "${HF_SYNC_REPO}" \
        --hf-sync-prefix "${HF_SYNC_PREFIX}" \
        --hf-sync-branch "${HF_SYNC_BRANCH}" \
        --hf-repo-type "${HF_REPO_TYPE}"; then
        echo "[Mithril-Worker] Warning: 8-GPU downstream failed; retrying single-GPU fallback..." >&2
        "${PYTHON}" -m poisson_init.downstream "${WEIGHTS_PT}" \
          --mask-routed-prefixes "0,3,6" \
          --out "${DOWNSTREAM_OUT}" \
          --run-id "${RUN_ID}" \
          --hf-sync-repo "${HF_SYNC_REPO}" \
          --hf-sync-prefix "${HF_SYNC_PREFIX}" \
          --hf-sync-branch "${HF_SYNC_BRANCH}" \
          --hf-repo-type "${HF_REPO_TYPE}" || echo "[Mithril-Worker] Warning: downstream eval failed for ${RUN_ID}; continuing queue." >&2
      fi
    fi
  else
    echo "[Mithril-Worker] Warning: ${WEIGHTS_PT} not found locally; skipping post-training probe/downstream." >&2
  fi

  # 7. Verify remote DONE + weights on HuggingFace BEFORE deleting local 59 GB `ckpt/` (#6).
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
      echo "[Mithril-Worker] Verified remote HF backup ($(cat "${VERIFY_FILE}")); removing local ${RUN_DIR}/ckpt." >&2
      rm -rf "${RUN_DIR}/ckpt"
    else
      echo "[Mithril-Worker] WARNING: Remote HF verification failed for ${RUN_ID}; keeping local ${RUN_DIR}/ckpt intact!" >&2
    fi
  fi

  if [[ -n "${HF_SYNC_REPO}" ]]; then
    "${PYTHON}" -m poisson_init.hf_sync release-lock \
      --run-id "${RUN_ID}" \
      --hf-sync-repo "${HF_SYNC_REPO}" \
      --hf-sync-prefix "${HF_SYNC_PREFIX}" \
      --hf-sync-branch "${HF_SYNC_BRANCH}" \
      --hf-repo-type "${HF_REPO_TYPE}" || true
    ACTIVE_RUN_ID=""
  fi
done

echo "[Mithril-Worker] All assigned methods (${METHODS[*]}) completed and synced!" >&2
