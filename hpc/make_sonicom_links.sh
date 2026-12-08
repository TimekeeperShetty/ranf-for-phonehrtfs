#!/usr/bin/env bash
# Builds the symlink folder RANF reads as `original_path`: one link per subject
# P0001..P$N_SUBJECTS, each pointing at that subject's file in the untouched SONICOM download.
# Safe to re-run. Exits with an error listing any subject that is missing.
#
# Usage (login node):  bash /home/axs10538/ranf_hpc/make_sonicom_links.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
require_200_subjects

VARIANT=FreeFieldCompMinPhase_48kHz
BASE_URL="https://transfer.ic.ac.uk:9090/2022_SONICOM-HRTF-DATASET"

mkdir -p "$LINKS"
missing=()

for n in $(seq 1 "$N_SUBJECTS"); do
    id=$(printf "P%04d" "$n")
    lo=$(( (n - 1) / 5 * 5 + 1 ))
    group=$(printf "P%04d-P%04d" "$lo" $(( lo + 4 )))
    dir="$SONICOM_SRC/$group/$id/HRTF/HRTF/48kHz"
    src="$dir/${id}_${VARIANT}.sofa"

    # Known SONICOM quirk (RANF README): P0051's folder ships its file named P0050_...sofa.
    # Link it under the right name instead of renaming anything in the download.
    if [ "$id" = P0051 ] && [ ! -s "$src" ]; then
        alt="$dir/P0050_${VARIANT}.sofa"
        if [ ! -s "$alt" ]; then
            echo "P0051: fetching the misnamed P0050_${VARIANT}.sofa from P0051's folder on the server"
            mkdir -p "$dir"
            if curl -sSf --retry 3 -o "$alt.part" "$BASE_URL/P0051/HRTF/HRTF/48kHz/P0050_${VARIANT}.sofa"; then
                mv "$alt.part" "$alt"
            else
                rm -f "$alt.part"
            fi
        fi
        if [ -s "$alt" ]; then
            src="$alt"
        fi
    fi

    if [ -s "$src" ]; then
        ln -sfn "$src" "$LINKS/${id}_${VARIANT}.sofa"
    else
        missing+=("$id")
    fi
done

count=$(find "$LINKS" -maxdepth 1 -name "*_${VARIANT}.sofa" | wc -l)
echo "$count links in $LINKS"

if [ "${#missing[@]}" -gt 0 ]; then
    echo "MISSING ${#missing[@]} subject(s): ${missing[*]}" >&2
    echo "RANF Stage 1 needs every subject from P0001 to P$(printf %04d "$N_SUBJECTS") with no gaps." >&2
    echo "Try: bash download_sonicom.sh $SONICOM_SRC <first> <last> for those subjects." >&2
    exit 1
fi
echo "All $N_SUBJECTS subjects linked."
