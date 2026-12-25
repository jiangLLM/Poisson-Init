#!/usr/bin/env bash
# Submit 20k -> 90k full-annealing Slurm jobs on a Together AI Preemptible (Spot) 8xH100 cluster.
#
# Run on the Together AI Slurm login node (where /data and /home are shared across all nodes):
#   HF_TOKEN=hf_xxx \
#   HF_REPO=<hf-user>/<20k-ckpt-repo> \
#   HF_DATA_REPO=<hf-user>/<25b-shard-repo> \
#   bash scripts/together_slurm_submit.sh poisson base llal
#
# Features:
#   - Writes credentials to a `chmod 600` file on shared storage (`$WORK_DIR/.hf_env`) so tokens
#     are never exposed in `squeue`/`scontrol show job` and survive Slurm `--requeue` restarts.
#   - Shares one virtualenv and one 25B tokenized dataset across all Slurm worker nodes via `flock`.
#   - Submits independent `--requeue --signal=B:USR2@240` 8-GPU jobs that overlap shard & checkpoint
#     downloads across nodes and jump straight into step 20,001 with zero startup validation overhead.

set -euo pipefail

SCRIPT_ROOT="$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ $# -eq 0 ]]; then
  METHODS=(poisson base llal)
elif [[ "${1}" == "--all" ]]; then
  METHODS=(poisson base llal poschannel shortconv)
elif [[ "${1}" == "-h" ]] || [[ "${1}" == "--help" ]]; then
  cat <<'EOF'
Usage:
  HF_TOKEN=hf_xxx HF_REPO=<user/20k-repo> [HF_DATA_REPO=<user/25b-data-repo>] \
    bash scripts/together_slurm_submit.sh [method ...]

Defaults to: poisson base llal (pass `--all` for all 5 Table 1 methods).
EOF
  exit 0
else
  METHODS=("$@")
fi

if [[ -z "${HF_TOKEN:-}" ]] && [[ -z "${HUGGING_FACE_HUB_TOKEN:-}" ]]; then
  echo "Error: HF_TOKEN must be set." >&2
  exit 1
fi
HF_REPO="${HF_REPO:-hulehule/starve-ckpt}"
HF_DATA_REPO="${HF_DATA_REPO:-hulehule/starve-data}"

# Resolve persistent shared directory visible to both Login node and all Slurm compute nodes.
if [[ -z "${WORK_DIR:-}" ]]; then
  if [[ -d /data ]]; then
    CAND="/data/${USER:-ubuntu}_poisson90k"
    if [[ ! -d "${CAND}" ]]; then
      mkdir -p "${CAND}" 2>/dev/null || (command -v sudo >/dev/null 2>&1 && sudo mkdir -p "${CAND}" && sudo chown "$(id -u):$(id -g)" "${CAND}") || true
    fi
    if [[ -d "${CAND}" ]] && [[ -w "${CAND}" ]]; then
      WORK_DIR="${CAND}"
    else
      WORK_DIR="${HOME}/poisson90k"
    fi
  else
    WORK_DIR="${HOME}/poisson90k"
  fi
fi

mkdir -p "${WORK_DIR}/slurm_logs" "${WORK_DIR}/runs" "${WORK_DIR}/data"

# Ensure the repository itself lives on shared storage so all Slurm worker nodes execute the exact same tree.
SHARED_REPO="${WORK_DIR}/Poisson-Init"
if [[ "${SCRIPT_ROOT}" != "${SHARED_REPO}" ]]; then
  if [[ -d "${SHARED_REPO}/.git" ]]; then
    git -C "${SHARED_REPO}" fetch origin main && git -C "${SHARED_REPO}" reset --hard origin/main
  else
    rm -rf "${SHARED_REPO}"
    cp -a "${SCRIPT_ROOT}" "${SHARED_REPO}"
  fi
fi
REPO_ROOT="${SHARED_REPO}"

HF_TOKEN_VAL="${HF_TOKEN:-${HUGGING_FACE_HUB_TOKEN}}"
HF_SOURCE_REPO_VAL="${HF_SOURCE_REPO:-${HF_REPO}}"
HF_SYNC_REPO_VAL="${HF_SYNC_REPO:-${HF_SOURCE_REPO_VAL}-90k}"
HF_DATA_REPO_VAL="${HF_DATA_REPO:-${HF_SYNC_REPO_VAL}}"
if [[ -z "${HF_DATA_PREFIX+x}" ]]; then
  if [[ "${HF_DATA_REPO_VAL}" != "${HF_SYNC_REPO_VAL}" ]]; then
    HF_DATA_PREFIX_VAL=""
  else
    HF_DATA_PREFIX_VAL="fineweb_edu_25b"
  fi
else
  HF_DATA_PREFIX_VAL="${HF_DATA_PREFIX}"
fi

ENV_FILE="${WORK_DIR}/.hf_env"
umask 077
cat > "${ENV_FILE}" <<EOF
export HF_TOKEN=$(printf '%q' "${HF_TOKEN_VAL}")
export HUGGING_FACE_HUB_TOKEN=$(printf '%q' "${HF_TOKEN_VAL}")
export HF_REPO=$(printf '%q' "${HF_SOURCE_REPO_VAL}")
export HF_SOURCE_REPO=$(printf '%q' "${HF_SOURCE_REPO_VAL}")
export HF_SYNC_REPO=$(printf '%q' "${HF_SYNC_REPO_VAL}")
export HF_DATA_REPO=$(printf '%q' "${HF_DATA_REPO_VAL}")
export HF_DATA_PREFIX=$(printf '%q' "${HF_DATA_PREFIX_VAL}")
export HF_SYNC_PREFIX=$(printf '%q' "${HF_SYNC_PREFIX:-resume90k}")
export HF_SYNC_BRANCH=$(printf '%q' "${HF_SYNC_BRANCH:-auto}")
export HF_REPO_TYPE=$(printf '%q' "${HF_REPO_TYPE:-dataset}")
export WORK_DIR=$(printf '%q' "${WORK_DIR}")
export REPO_ROOT=$(printf '%q' "${REPO_ROOT}")
export DATA_DIR=$(printf '%q' "${DATA_DIR:-${WORK_DIR}/data/fineweb_edu}")
export OUT_DIR=$(printf '%q' "${OUT_DIR:-${WORK_DIR}/runs}")
export VENV_DIR=$(printf '%q' "${VENV_DIR:-${WORK_DIR}/venv}")
export STOP_STEP=$(printf '%q' "${STOP_STEP:-90000}")
export SEED=$(printf '%q' "${SEED:-0}")
export CKPT_STRIDE=$(printf '%q' "${CKPT_STRIDE:-3}")
export RUN_DOWNSTREAM=$(printf '%q' "${RUN_DOWNSTREAM:-1}")
export RUN_PROBE=$(printf '%q' "${RUN_PROBE:-1}")
export CLEAN_CKPT_AFTER=$(printf '%q' "${CLEAN_CKPT_AFTER:-1}")
EOF
chmod 600 "${ENV_FILE}"

SBATCH_EXTRA=()
if [[ -n "${SLURM_PARTITION:-}" ]]; then
  SBATCH_EXTRA+=(--partition="${SLURM_PARTITION}")
fi

echo "[Together-Submit] Shared workspace: ${WORK_DIR}"
echo "[Together-Submit] Source 20k repo : ${HF_SOURCE_REPO_VAL}"
echo "[Together-Submit] Data 25B repo   : ${HF_DATA_REPO_VAL} (prefix='${HF_DATA_PREFIX_VAL}')"
echo "[Together-Submit] Sync 90k repo   : ${HF_SYNC_REPO_VAL}"

for METHOD in "${METHODS[@]}"; do
  JOB_NAME="p90k-${METHOD}"
  if command -v squeue >/dev/null 2>&1; then
    EXISTING="$(squeue --noheader --name="${JOB_NAME}" --format="%i %T" 2>/dev/null | head -n 1 || true)"
    if [[ -n "${EXISTING}" ]]; then
      echo "[Together-Submit] Skipping ${METHOD}: active Slurm job already queued/running (${EXISTING})."
      continue
    fi
  fi
  JOB_ID="$(
    sbatch --parsable \
      "${SBATCH_EXTRA[@]}" \
      --job-name="${JOB_NAME}" \
      --output="${WORK_DIR}/slurm_logs/${METHOD}_%j.out" \
      --error="${WORK_DIR}/slurm_logs/${METHOD}_%j.err" \
      --export="ALL,METHOD=${METHOD},ENV_FILE=${ENV_FILE},WORK_DIR=${WORK_DIR},REPO_ROOT=${REPO_ROOT}" \
      "${REPO_ROOT}/scripts/together_job_90k.sbatch"
  )"
  echo "[Together-Submit] Submitted ${JOB_NAME} -> Slurm job ${JOB_ID} (logs: ${WORK_DIR}/slurm_logs/${METHOD}_${JOB_ID}.{out,err})"
done

if command -v squeue >/dev/null 2>&1; then
  squeue -u "${USER:-$(whoami)}" || true
fi
