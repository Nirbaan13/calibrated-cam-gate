#!/usr/bin/env bash
# One-command ARM64 latency benchmark runner for Raspberry Pi (4/5) or GCP Tau T2A (t2a-standard-2).
#
# Usage:
#   # On a Raspberry Pi or ARM64 VM:
#   bash scripts/run_arm64_bench.sh run 200
#
#   # Or launch a GCP Tau T2A ARM64 Spot VM directly:
#   PROJECT_ID="your-gcp-project" bash scripts/run_arm64_bench.sh launch-t2a

set -euo pipefail

CMD="${1:-run}"
N_SCENARIOS="${2:-200}"
ZONE="${ZONE:-us-central1-a}"
VM_NAME="${VM_NAME:-cam-gate-arm64}"
REPO_URL="${REPO_URL:-https://github.com/Nirbaan13/calibrated-cam-gate.git}"

if [[ "$CMD" == "run" ]]; then
  echo "Detected architecture: $(uname -m) | cores: $(nproc)"
  if [[ ! -d ".venv" ]]; then
    python3 -m venv .venv
    .venv/bin/pip install -q --upgrade pip
    .venv/bin/pip install -q numpy scipy numba pandas pyarrow pyyaml torch
  fi
  PYTHONPATH=. .venv/bin/python -u scripts/bench_arm64.py --n-scenarios "${N_SCENARIOS}"
  exit 0
fi

if [[ "$CMD" == "launch-t2a" ]]; then
  : "${PROJECT_ID:?Set PROJECT_ID=your-gcp-project}"
  echo "Creating GCP Tau T2A ARM64 Spot VM (${VM_NAME}) in ${ZONE}..."
  gcloud compute instances create "${VM_NAME}" \
    --project="${PROJECT_ID}" \
    --zone="${ZONE}" \
    --machine-type="t2a-standard-2" \
    --provisioning-model=SPOT \
    --boot-disk-size=30GB \
    --image-family=ubuntu-2404-lts-arm64 \
    --image-project=ubuntu-os-cloud

  echo "Once booted, run:"
  echo "  gcloud compute ssh ${VM_NAME} --zone=${ZONE} --project=${PROJECT_ID} --command='git clone ${REPO_URL} && cd calibrated-cam-gate && bash scripts/run_arm64_bench.sh run ${N_SCENARIOS}'"
  exit 0
fi

echo "Usage: bash scripts/run_arm64_bench.sh [run [n_scenarios=200] | launch-t2a]"
