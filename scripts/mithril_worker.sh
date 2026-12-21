#!/usr/bin/env bash
# Turnkey Spot/Bid launcher for 3 x (8 x H100) Mithril nodes (20k -> 90k full cosine annealing + downstream).
#
# Quickstart across 3 Mithril `8 x H100` Bid machines:
#   Node 0: HF_TOKEN=hf_xxx HF_REPO=<hf-user>/<ckpt-repo> bash scripts/mithril_worker.sh --slot 0
#   Node 1: HF_TOKEN=hf_xxx HF_REPO=<hf-user>/<ckpt-repo> bash scripts/mithril_worker.sh --slot 1
#   Node 2: HF_TOKEN=hf_xxx HF_REPO=<hf-user>/<ckpt-repo> bash scripts/mithril_worker.sh --slot 2
#
# Slot assignments (each node runs independent 8xH100 jobs; wave 1 finishes poisson/base/llal in ~24h):
#   --slot 0 : poisson    -> poschannel
#   --slot 1 : base       -> shortconv
#   --slot 2 : llal
#
# Or launch explicit method(s) on any node:
#   HF_TOKEN=hf_xxx HF_REPO=<hf-user>/<ckpt-repo> bash scripts/mithril_worker.sh poisson
#
# Spot preemption resilience:
#   - Pulls newest rolling checkpoint from `$HF_SYNC_REPO:$HF_SYNC_PREFIX/<run_id>/ckpt/` if preempted,
#     or automatically bootstraps from the 20k checkpoint in `$HF_SOURCE_REPO` on first launch.
#   - Uploads telemetry every 2.5k steps (~50 min) and rolling checkpoints every 5k steps (~1.7h),
#     plus catches SIGTERM/SIGINT/SIGUSR2 to save & push the exact preemption step before eviction.
#   - Automatically runs 90k mechanistic probe + 8-GPU `lm-eval` downstream benchmarks at completion,
#     uploads all JSONs/weights to HuggingFace, and frees local 59 GB `.distcp` shards before the next run.

set -euo pipefail

REPO_ROOT="$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

usage() {
  cat <<'EOF'
Usage:
  HF_TOKEN=hf_xxx HF_REPO=<user/repo> bash scripts/mithril_worker.sh --slot <0|1|2>
  HF_TOKEN=hf_xxx HF_REPO=<user/repo> bash scripts/mithril_worker.sh <method> [<method> ...]

Slots (for 3 x 8xH100 nodes):
  --slot 0    poisson -> poschannel
  --slot 1    base    -> shortconv
  --slot 2    llal

Environment variables:
  HF_TOKEN            HuggingFace write token (required for gated/private HF repos)
  HF_REPO             Convenience shorthand setting both HF_SOURCE_REPO and HF_SYNC_REPO
  HF_SOURCE_REPO      HF repo holding initial 20k checkpoints (default: $HF_REPO)
  HF_SYNC_REPO        HF repo receiving 20k->90k rolling checkpoints & results (default: $HF_REPO)
  HF_SYNC_PREFIX      Subdirectory inside HF_SYNC_REPO (default: resume90k)
  HF_REPO_TYPE        dataset | model (default: dataset)
  HF_DATA_PREFIX      Subdirectory for cached 25B uint16 shards in HF_SYNC_REPO (default: fineweb_edu_25b)
  CACHE_DATA_TO_HF    1 to upload tokenized 25B shards once if missing on HF (default: 1 on slot 0, else 0)
  DATA_DIR            Local shard directory (default: ./data/fineweb_edu)
  OUT_DIR             Local run output directory (default: ./runs)
  STOP_STEP           Target training step (default: 90000)
  RUN_DOWNSTREAM      1 to run 8-GPU lm-eval downstream suite at STOP_STEP (default: 1)
  RUN_PROBE           1 to run 90k active-attention layer probe at STOP_STEP (default: 1)
  CLEAN_CKPT_AFTER    1 to delete local 59 GB ckpt/ shards once STOP_STEP is synced to HF (default: 1)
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
HF_SYNC_REPO="${HF_SYNC_REPO:-${HF_REPO:-}}"
HF_SYNC_PREFIX="${HF_SYNC_PREFIX:-resume90k}"
HF_REPO_TYPE="${HF_REPO_TYPE:-dataset}"
HF_DATA_PREFIX="${HF_DATA_PREFIX:-fineweb_edu_25b}"
DATA_DIR="${DATA_DIR:-${REPO_ROOT}/data/fineweb_edu}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/runs}"
STOP_STEP="${STOP_STEP:-90000}"
SEED="${SEED:-0}"
RUN_DOWNSTREAM="${RUN_DOWNSTREAM:-1}"
RUN_PROBE="${RUN_PROBE:-1}"
CLEAN_CKPT_AFTER="${CLEAN_CKPT_AFTER:-1}"
if [[ -z "${CACHE_DATA_TO_HF:-}" ]]; then
  CACHE_DATA_TO_HF="$([[ "${SLOT}" == "0" ]] && echo 1 || echo 0)"
fi

if [[ -z "${HF_SYNC_REPO}" ]]; then
  echo "Warning: HF_REPO / HF_SYNC_REPO is empty! Running without remote HuggingFace Spot backup." >&2
elif [[ -z "${HF_TOKEN:-}" ]] && [[ -z "${HUGGING_FACE_HUB_TOKEN:-}" ]]; then
  echo "Warning: HF_TOKEN is not exported; gated/private HuggingFace downloads or uploads may fail." >&2
fi

# 1. Bootstrap Python environment with fast Rust `hf_transfer` + `lm-eval`.
if [[ "${SKIP_INSTALL:-0}" != "1" ]]; then
  if [[ ! -d "${REPO_ROOT}/.venv" ]]; then
    if command -v uv >/dev/null 2>&1; then
      uv venv "${REPO_ROOT}/.venv" --python 3.12 || uv venv "${REPO_ROOT}/.venv"
    else
      python3 -m venv "${REPO_ROOT}/.venv"
    fi
  fi
  # shellcheck disable=SC1091
  source "${REPO_ROOT}/.venv/bin/activate"
  if command -v uv >/dev/null 2>&1; then
    uv pip install -e '.[data,eval]'
  else
    python -m pip install --upgrade pip
    python -m pip install -e '.[data,eval]'
  fi
fi

PYTHON="${PYTHON:-$(command -v python)}"
TORCHRUN="${TORCHRUN:-$(command -v torchrun)}"
export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

GPU_COUNT="$("${PYTHON}" -c 'import torch; print(torch.cuda.device_count() if torch.cuda.is_available() else 1)')"
NPROC="${NPROC:-${GPU_COUNT}}"
echo "[Mithril-Worker] Node ready: ${NPROC} GPUs | methods=(${METHODS[*]}) | sync=${HF_SYNC_REPO}:${HF_SYNC_PREFIX}"

# 2. Prepare 25B FineWeb-Edu uint16 shards (pull cached binary shards from HF in ~1 min if available).
if [[ ! -f "${DATA_DIR}/meta.json" ]]; then
  PULLED_DATA=0
  if [[ -n "${HF_SYNC_REPO}" ]]; then
    echo "[Mithril-Worker] Checking ${HF_SYNC_REPO}:${HF_DATA_PREFIX} for pre-tokenized FineWeb-Edu shards..."
    if "${PYTHON}" -m poisson_init.hf_sync bootstrap-data \
      --data-dir "${DATA_DIR}" \
      --hf-repo "${HF_SYNC_REPO}" \
      --hf-data-prefix "${HF_DATA_PREFIX}" \
      --hf-repo-type "${HF_REPO_TYPE}"; then
      PULLED_DATA=1
    fi
  fi
  if [[ "${PULLED_DATA}" -eq 0 ]]; then
    echo "[Mithril-Worker] Tokenizing 25B FineWeb-Edu shards locally into ${DATA_DIR}..."
    DATA_DIR="${DATA_DIR}" TRAIN_TOKENS=25e9 VAL_TOKENS=2e7 PYTHON="${PYTHON}" \
      bash "${REPO_ROOT}/scripts/prepare_fineweb.sh"
    if [[ "${CACHE_DATA_TO_HF}" == "1" ]] && [[ -n "${HF_SYNC_REPO}" ]]; then
      echo "[Mithril-Worker] Caching tokenized shards to ${HF_SYNC_REPO}:${HF_DATA_PREFIX} for sibling/respawned nodes..."
      "${PYTHON}" -m poisson_init.hf_sync upload-data \
        --data-dir "${DATA_DIR}" \
        --hf-repo "${HF_SYNC_REPO}" \
        --hf-data-prefix "${HF_DATA_PREFIX}" \
        --hf-repo-type "${HF_REPO_TYPE}" || true
    fi
  fi
fi

# Forward Spot preemption signals cleanly to the active child `torchrun` job so `train.py` saves & syncs!
CHILD_PID=""
forward_preempt() {
  echo "[Mithril-Worker] Caught preemption signal; forwarding SIGTERM to active training job (pid=${CHILD_PID})..."
  if [[ -n "${CHILD_PID}" ]] && kill -0 "${CHILD_PID}" 2>/dev/null; then
    kill -TERM "${CHILD_PID}" 2>/dev/null || true
    wait "${CHILD_PID}" || true
  fi
  exit 75
}
trap forward_preempt SIGTERM SIGINT SIGUSR2

# 3. Execute assigned methods sequentially.
for METHOD in "${METHODS[@]}"; do
  CANONICAL="$("${PYTHON}" -c 'import sys; from poisson_init.config import resolve_method_name; print(resolve_method_name(sys.argv[1]))' "${METHOD}")"
  RUN_ID="${CANONICAL}-s${SEED}"
  RUN_DIR="${OUT_DIR}/${RUN_ID}"
  CONFIG_PATH="${REPO_ROOT}/configs/table1_90k/${CANONICAL}.json"
  if [[ ! -f "${CONFIG_PATH}" ]]; then
    CONFIG_PATH="${REPO_ROOT}/configs/table1/${CANONICAL}.json"
  fi
  mkdir -p "${RUN_DIR}"

  echo "================================================================================"
  echo "[Mithril-Worker] Bootstrapping ${CANONICAL} (run_id=${RUN_ID}, target=${STOP_STEP})..."
  echo "================================================================================"
  BOOT_JSON="$("${PYTHON}" -m poisson_init.hf_sync bootstrap \
    --method "${CANONICAL}" \
    --out-dir "${OUT_DIR}" \
    --run-id "${RUN_ID}" \
    --seed "${SEED}" \
    --stop-step "${STOP_STEP}" \
    --hf-sync-repo "${HF_SYNC_REPO}" \
    --hf-sync-prefix "${HF_SYNC_PREFIX}" \
    --hf-source-repo "${HF_SOURCE_REPO}" \
    --hf-repo-type "${HF_REPO_TYPE}")"
  echo "[Mithril-Worker] Bootstrap result: ${BOOT_JSON}"

  BOOT_STATUS="$("${PYTHON}" -c 'import json, sys; print(json.loads(sys.argv[1])["status"])' "${BOOT_JSON}")"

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
        --hf-repo-type "${HF_REPO_TYPE}"
      )
    fi
    if [[ -n "${HF_SOURCE_REPO}" ]]; then
      TRAIN_CMD+=(--hf-source-repo "${HF_SOURCE_REPO}")
    fi

    echo "[Mithril-Worker] Launching: ${TRAIN_CMD[*]}"
    set +e
    "${TRAIN_CMD[@]}" > >(tee -a "${RUN_DIR}/train.log") 2>&1 &
    CHILD_PID=$!
    wait "${CHILD_PID}"
    RC=$?
    CHILD_PID=""
    set -e

    if [[ "${RC}" -eq 75 ]]; then
      echo "[Mithril-Worker] Preemption checkpoint saved and synced cleanly (exit 75)."
      exit 75
    elif [[ "${RC}" -ne 0 ]]; then
      echo "[Mithril-Worker] Error: training exited with code ${RC}." >&2
      exit "${RC}"
    fi
  else
    echo "[Mithril-Worker] ${RUN_ID} already completed step ${STOP_STEP}; checking post-training evaluations."
  fi

  STEP_PAD="$(printf '%07d' "${STOP_STEP}")"
  WEIGHTS_PT="${RUN_DIR}/weights/step_${STEP_PAD}.pt"

  # 4. Lightweight post-training mechanistic probe (~2 min on 1 GPU) + 8-GPU downstream lm-eval (~2-3 min).
  if [[ -f "${WEIGHTS_PT}" ]]; then
    PROBE_OUT="${RUN_DIR}/probe_${STOP_STEP}.jsonl"
    if [[ "${RUN_PROBE}" == "1" ]] && [[ ! -f "${PROBE_OUT}" ]]; then
      echo "[Mithril-Worker] Running active-attention & mechanistic probe on ${WEIGHTS_PT}..."
      "${PYTHON}" -m poisson_init.probe "${WEIGHTS_PT}" \
        --data-dir "${DATA_DIR}" \
        --out "${PROBE_OUT}"
      if [[ -n "${HF_SYNC_REPO}" ]]; then
        "${PYTHON}" -m poisson_init.hf_sync upload-file \
          --file "${PROBE_OUT}" \
          --rel-path "$(basename "${PROBE_OUT}")" \
          --run-id "${RUN_ID}" \
          --hf-sync-repo "${HF_SYNC_REPO}" \
          --hf-sync-prefix "${HF_SYNC_PREFIX}" \
          --hf-repo-type "${HF_REPO_TYPE}"
      fi
    fi

    DOWNSTREAM_OUT="${RUN_DIR}/downstream_${STOP_STEP}.json"
    if [[ "${RUN_DOWNSTREAM}" == "1" ]] && [[ ! -f "${DOWNSTREAM_OUT}" ]]; then
      echo "[Mithril-Worker] Running ${NPROC}-GPU zero-conversion downstream lm-eval on ${WEIGHTS_PT}..."
      "${TORCHRUN}" --standalone --nproc_per_node "${NPROC}" \
        -m poisson_init.downstream "${WEIGHTS_PT}" \
        --mask-routed-prefixes "0,3,6" \
        --out "${DOWNSTREAM_OUT}" \
        --run-id "${RUN_ID}" \
        --hf-sync-repo "${HF_SYNC_REPO}" \
        --hf-sync-prefix "${HF_SYNC_PREFIX}" \
        --hf-repo-type "${HF_REPO_TYPE}"
    fi
  else
    echo "[Mithril-Worker] Warning: ${WEIGHTS_PT} not found locally; skipping post-training probe/downstream." >&2
  fi

  # 5. Free local 59 GB `.distcp` checkpoints once synced to HF so ephemeral NVMe never fills on method #2.
  if [[ "${CLEAN_CKPT_AFTER}" == "1" ]] && [[ -n "${HF_SYNC_REPO}" ]] && [[ -d "${RUN_DIR}/ckpt" ]]; then
    echo "[Mithril-Worker] Cleaning local ${RUN_DIR}/ckpt shards after confirmed completion to preserve disk space..."
    rm -rf "${RUN_DIR}/ckpt"
  fi
done

echo "[Mithril-Worker] All assigned methods (${METHODS[*]}) completed and synced!"
