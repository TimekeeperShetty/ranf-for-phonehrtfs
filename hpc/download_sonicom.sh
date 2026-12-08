#!/bin/bash
# Download SONICOM HRTFs (FreeFieldCompMinPhase, 48 kHz) into the folder layout
# the RANF repo (merlresearch/ranf-hrtf) expects as `original_path`:
#   $DEST/P0001-P0005/P0001/HRTF/HRTF/48kHz/P0001_FreeFieldCompMinPhase_48kHz.sofa
#
# Usage:  bash download_sonicom.sh [DEST] [FIRST] [LAST]
#   DEST   default /scratch/$USER/sonicom
#   FIRST  first subject number, default 1
#   LAST   last subject number, default 439 (all measured subjects; ~2.7 MB each, ~1.2 GB total)
# Re-running skips files that are already downloaded.

set -u
DEST=${1:-/scratch/$USER/sonicom}
FIRST=${2:-1}
LAST=${3:-439}
BASE="https://transfer.ic.ac.uk:9090/2022_SONICOM-HRTF-DATASET"
VARIANT="FreeFieldCompMinPhase_48kHz"

mkdir -p "$DEST"
ok=0; miss=0
for n in $(seq "$FIRST" "$LAST"); do
  id=$(printf "P%04d" "$n")
  lo=$(( (n - 1) / 5 * 5 + 1 ))
  group=$(printf "P%04d-P%04d" "$lo" $(( lo + 4 )))
  dir="$DEST/$group/$id/HRTF/HRTF/48kHz"
  out="$dir/${id}_${VARIANT}.sofa"
  [ -s "$out" ] && { ok=$((ok + 1)); continue; }

  tmp="$DEST/.${id}.part"
  if curl -sSf --retry 3 --retry-delay 2 -o "$tmp" "$BASE/$id/HRTF/HRTF/48kHz/${id}_${VARIANT}.sofa"; then
    mkdir -p "$dir" && mv "$tmp" "$out"
    echo "ok    $id"; ok=$((ok + 1))
  else
    rm -f "$tmp"
    echo "MISS  $id (not on server)"; miss=$((miss + 1))
  fi
done
echo "Done: $ok downloaded/present, $miss missing -> $DEST"
