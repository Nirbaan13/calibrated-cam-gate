#!/usr/bin/env bash
# One-command GCP scale-up launcher (c3-standard-88 Spot VM or local multi-core run).
#
# Usage:
#   # Option A: Run directly on an existing GCP VM (uses all available vCPUs):
#   bash scripts/gcp_scaleup.sh run P1_mlp 3000 20000
#
#   # Option B: Provision a Spot c3-standard-88 VM, run full R0-R6 scale-up, upload to GCS, and stop:
#   PROJECT_ID="your-gcp-project" GCS_BUCKET="gs://your-bucket/cam-gate" bash scripts/gcp_scaleup.sh launch

set -euo pipefail

CMD="${1:-help}"
PROPOSER="${2:-P1_mlp}"
N_CAL="${3:-3000}"
N_TEST="${4:-20000}"
ZONE="${ZONE:-us-central1-a}"
MACHINE_TYPE="${MACHINE_TYPE:-c3-standard-88}"
VM_NAME="${VM_NAME:-cam-gate-scaleup}"
REPO_URL="${REPO_URL:-https://github.com/Nirbaan13/calibrated-cam-gate.git}"

if [[ "$CMD" == "run" ]]; then
  WORKERS="$(nproc)"
  echo "Running scale-up locally on ${WORKERS} cores: proposer=${PROPOSER}, n_cal=${N_CAL}, n_test=${N_TEST}"
  if [[ ! -d ".venv" ]]; then
    python3 -m venv .venv
    .venv/bin/pip install -q --upgrade pip
    .venv/bin/pip install -q numpy scipy numba pandas pyarrow matplotlib pytest pyyaml sgp4
    .venv/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu
  fi
  PYTHONPATH=. .venv/bin/python -u experiments/run_scaleup.py \
    --proposer "${PROPOSER}" \
    --n-cal "${N_CAL}" \
    --n-test "${N_TEST}" \
    --workers "${WORKERS}"
  if [[ -n "${GCS_BUCKET:-}" ]]; then
    gcloud storage cp -r results/scaleup "${GCS_BUCKET}/"
  fi
  exit 0
fi

if [[ "$CMD" == "launch" ]]; then
  : "${PROJECT_ID:?Set PROJECT_ID=your-gcp-project}"
  : "${GCS_BUCKET:?Set GCS_BUCKET=gs://your-bucket/cam-gate}"

  STARTUP_SCRIPT=$(cat <<EOF
#!/usr/bin/env bash
set -euxo pipefail
apt-get update -y && apt-get install -y git python3-venv python3-pip
cd /opt
git clone "${REPO_URL}" cam-gate
cd cam-gate
GCS_BUCKET="${GCS_BUCKET}" bash scripts/gcp_scaleup.sh run "${PROPOSER}" "${N_CAL}" "${N_TEST}"
shutdown -h now
EOF
)

  echo "Creating Spot VM ${VM_NAME} (${MACHINE_TYPE}) in ${ZONE}..."
  gcloud compute instances create "${VM_NAME}" \
    --project="${PROJECT_ID}" \
    --zone="${ZONE}" \
    --machine-type="${MACHINE_TYPE}" \
    --provisioning-model=SPOT \
    --instance-termination-action=STOP \
    --boot-disk-size=50GB \
    --image-family=ubuntu-2404-lts-amd64 \
    --image-project=ubuntu-os-cloud \
    --scopes=storage-rw \
    --metadata="startup-script=${STARTUP_SCRIPT}"

  echo "VM launched. Monitor logs with:"
  echo "  gcloud compute ssh ${VM_NAME} --zone=${ZONE} --project=${PROJECT_ID} --command='tail -f /var/log/syslog'"
  exit 0
fi

echo "Usage:"
echo "  bash scripts/gcp_scaleup.sh run [P1_mlp|P2_ppo] [n_cal=3000] [n_test=20000]"
echo "  PROJECT_ID=... GCS_BUCKET=gs://... bash scripts/gcp_scaleup.sh launch [P1_mlp|P2_ppo] [n_cal=3000] [n_test=20000]"
