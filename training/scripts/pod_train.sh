#!/usr/bin/env bash
# Start a training run on a rented GPU pod (Runpod).
#
# Layout on the pod:
#   /workspace/asterink         code + caches (network volume, survives the pod)
#   /root/cache                 local copy of the caches (fast random reads for memmap)
#   /workspace/runs/<run>       checkpoints and logs (network volume)
#
# Usage: bash training/scripts/pod_train.sh <run> [train.py arguments...]
# A second call with the same <run> continues from last.pt (--resume).
set -euo pipefail
RUN="$1"; shift
REPO=/workspace/asterink
OUT=/workspace/runs/$RUN
mkdir -p "$OUT" /root/cache
# Local copy once per pod start; the network volume is slow for many small random reads.
if [ ! -f /root/cache/.complete ]; then
  cp -r "$REPO/data/cache/." /root/cache/
  touch /root/cache/.complete
fi
cd "$REPO"
nohup python -u training/scripts/train.py --run "$OUT" --cache /root/cache --resume "$@" \
  >> "$OUT/stdout.log" 2>&1 &
echo "started pid $! -> $OUT/stdout.log"
