#!/usr/bin/env bash
# Register `mithril_worker.sh` as a persistent `systemd` service (`poisson-mithril.service`)
# so training survives SSH disconnects and automatically resumes on boot whenever a paused/preempted
# Mithril Spot instance is reallocated.
#
# Usage:
#   sudo HF_TOKEN=hf_xxx HF_REPO=<user/20k-repo> bash scripts/install_mithril_service.sh --slot 0
#   sudo systemctl status poisson-mithril
#   sudo journalctl -u poisson-mithril -f

set -euo pipefail

if [[ $# -eq 0 ]] || [[ "${1}" == "-h" ]] || [[ "${1}" == "--help" ]]; then
  cat <<'EOF'
Usage:
  sudo HF_TOKEN=hf_xxx HF_REPO=<user/20k-repo> [WORK_DIR=/path] \
    bash scripts/install_mithril_service.sh (--slot <0|1|2> | <method> [<method> ...])
EOF
  exit 0
fi

if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then
  echo "Error: run with sudo so systemd unit files can be installed under /etc/systemd/system." >&2
  exit 1
fi

if [[ -z "${HF_TOKEN:-}" ]] || [[ -z "${HF_REPO:-}" && -z "${HF_SYNC_REPO:-}" ]]; then
  echo "Error: export HF_TOKEN and HF_REPO (or HF_SOURCE_REPO + HF_SYNC_REPO) when installing the service." >&2
  exit 1
fi

REPO_ROOT="$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_USER="${SUDO_USER:-$(stat -c '%U' "${REPO_ROOT}" 2>/dev/null || id -un)}"
ENV_FILE="/etc/default/poisson-mithril"
UNIT_FILE="/etc/systemd/system/poisson-mithril.service"

install -m 600 /dev/null "${ENV_FILE}"
{
  printf 'HF_TOKEN=%s\n' "${HF_TOKEN}"
  [[ -n "${HF_REPO:-}" ]] && printf 'HF_REPO=%s\n' "${HF_REPO}"
  [[ -n "${HF_SOURCE_REPO:-}" ]] && printf 'HF_SOURCE_REPO=%s\n' "${HF_SOURCE_REPO}"
  [[ -n "${HF_SYNC_REPO:-}" ]] && printf 'HF_SYNC_REPO=%s\n' "${HF_SYNC_REPO}"
  [[ -n "${HF_SYNC_PREFIX:-}" ]] && printf 'HF_SYNC_PREFIX=%s\n' "${HF_SYNC_PREFIX}"
  [[ -n "${HF_SYNC_BRANCH:-}" ]] && printf 'HF_SYNC_BRANCH=%s\n' "${HF_SYNC_BRANCH}"
  [[ -n "${WORK_DIR:-}" ]] && printf 'WORK_DIR=%s\n' "${WORK_DIR}"
  [[ -n "${DATA_DIR:-}" ]] && printf 'DATA_DIR=%s\n' "${DATA_DIR}"
  [[ -n "${OUT_DIR:-}" ]] && printf 'OUT_DIR=%s\n' "${OUT_DIR}"
  [[ -n "${TORCH_SPEC:-}" ]] && printf 'TORCH_SPEC=%s\n' "${TORCH_SPEC}"
  [[ -n "${CACHE_DATA_TO_HF:-}" ]] && printf 'CACHE_DATA_TO_HF=%s\n' "${CACHE_DATA_TO_HF}"
} > "${ENV_FILE}"

WORKER_ARGS=""
for arg in "$@"; do
  WORKER_ARGS+=" $(printf '%q' "${arg}")"
done

cat > "${UNIT_FILE}" <<EOF
[Unit]
Description=Poisson-Init 90k Spot Pretraining Worker
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=${RUN_USER}
WorkingDirectory=${REPO_ROOT}
EnvironmentFile=${ENV_FILE}
ExecStart=/usr/bin/env bash ${REPO_ROOT}/scripts/mithril_worker.sh${WORKER_ARGS}
KillSignal=SIGUSR2
TimeoutStopSec=300
Restart=on-failure
RestartSec=20
# Exit 0 = all assigned runs finished; Exit 75 = clean preemption save before VM shutdown (resumes automatically on next boot).
RestartPreventExitStatus=0 75

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable --now poisson-mithril.service
echo "[Poisson-Mithril] Service installed and started! Tail logs with: sudo journalctl -u poisson-mithril -f"
