#!/usr/bin/env bash
# prep_gas2.sh -- gas_2 PET prep for the manuscript analysis.
#
# A copy of pipeline/stage3_pet_prep.sh restricted to SCAN=gas_2, identical FSL
# commands and settings (6-DOF normmi PET->T1, trilinear+0.5 masks, TACs from the
# ORIGINAL 4D, 6 mm FWHM smoothing), plus the composed water->gas_2 transform.
# Difference from stage3: reads reg_out/<S>/ READ-ONLY and writes everything to
# 05_validation/pet_gas2/<S>/, so no existing pipeline file is touched.
#
#   bash prep_gas2.sh sub-03
set -euo pipefail
SUBJECT="${1:?usage: prep_gas2.sh <subject_id>}"
STANFORD="${STANFORD:-/path/to/study}"
REG="$STANFORD/code/reg_out/$SUBJECT"
OUT="$STANFORD/code/05_validation/pet_gas2/$SUBJECT"
mkdir -p "$OUT"; cd "$OUT"
command -v flirt >/dev/null || { echo "FATAL: FSL not on PATH" >&2; exit 1; }

PET4D_REL=$(python3 -c "import json;print(json.load(open('$REG/manifest.json'))['nifti'].get('gas_2') or '')")
[ -z "$PET4D_REL" ] && { echo "$SUBJECT: no gas_2 in manifest -- skip"; exit 0; }
PET4D="$STANFORD/$PET4D_REL"
FWHM=6.0; SIGMA=$(python3 -c "print(f'{$FWHM/2.3548:.4f}')")
SCAN=gas_2
N=$(fslval "$PET4D" dim4 | tr -d ' ')
echo "=== $SUBJECT gas_2: $PET4D_REL ($N frames), sigma ${SIGMA} mm ==="

cp -n "$REG/t1_brain.nii.gz" t1_brain.nii.gz
[ -f ${SCAN}_ref_mean.nii.gz ] || fslmaths "$PET4D" -Tmean ${SCAN}_ref_mean.nii.gz
if [ ! -f ${SCAN}_to_t1.mat ]; then
  if [ "${INIT_FROM_GAS1:-0}" = "1" ]; then
    # fallback when the default search diverges: start from this subject's gas-1 -> T1
    # transform (same scanner session) and refine locally only
    flirt -in ${SCAN}_ref_mean.nii.gz -ref t1_brain.nii.gz -init "$REG/gas_1_to_t1.mat" \
          -omat ${SCAN}_to_t1.mat -out ${SCAN}_ref_in_t1.nii.gz -dof 6 -cost normmi -nosearch
  else
    flirt -in ${SCAN}_ref_mean.nii.gz -ref t1_brain.nii.gz \
          -omat ${SCAN}_to_t1.mat -out ${SCAN}_ref_in_t1.nii.gz \
          -dof 6 -cost normmi -searchcost normmi \
          -searchrx -30 30 -searchry -30 30 -searchrz -30 30
  fi
fi
python3 -c "
import numpy as np, sys
M=np.loadtxt('${SCAN}_to_t1.mat'); a=np.degrees(np.arccos(np.clip((np.trace(M[:3,:3])-1)/2,-1,1)))
sys.exit(f'FATAL: ${SCAN}_to_t1 rotation {a:.1f} deg -- diverged; rerun with INIT_FROM_GAS1=1') if a > 25 else None"
convert_xfm -omat ${SCAN}_t1_to_pet.mat -inverse ${SCAN}_to_t1.mat

for M in wholebrain gm wm wmdeep; do
  TAG=$M; [ "$M" = "wholebrain" ] && TAG=wb
  flirt -in "$REG/mask_${M}_t1native.nii.gz" -ref ${SCAN}_ref_mean.nii.gz \
        -applyxfm -init ${SCAN}_t1_to_pet.mat -interp trilinear -out tmp_${TAG}
  fslmaths tmp_${TAG} -thr 0.5 -bin ${SCAN}_mask_${TAG}_native.nii.gz; rm -f tmp_${TAG}.nii.gz
  V=$(fslstats ${SCAN}_mask_${TAG}_native.nii.gz -V | awk '{print $1}')
  [ "$V" -eq 0 ] && { echo "FATAL: ${TAG} mask EMPTY"; exit 1; }
  fslstats -t "$PET4D" -k ${SCAN}_mask_${TAG}_native.nii.gz -m > ${SCAN}_tac_${TAG}.txt
  L=$(wc -l < ${SCAN}_tac_${TAG}.txt)
  printf "  %-8s %8s voxels   TAC %s frames\n" "$TAG" "$V" "$L"
  [ "$L" -ne "$N" ] && { echo "FATAL: TAC rows $L != frames $N"; exit 1; }
done
[ -f ${SCAN}_4d_smooth.nii.gz ] || fslmaths "$PET4D" -s "$SIGMA" ${SCAN}_4d_smooth.nii.gz

# water -> gas_2, composed through T1 (same rule as stage3)
convert_xfm -omat water_1_pet_to_t1.mat -inverse "$REG/water_1_t1_to_pet.mat"
convert_xfm -omat water_to_gas2.mat -concat ${SCAN}_t1_to_pet.mat water_1_pet_to_t1.mat
cp "$REG/gas_2_frame_timing.csv" gas_2_frame_timing.csv
python3 - <<'PY'
import numpy as np
for f in ["gas_2_to_t1.mat","water_to_gas2.mat"]:
    M=np.loadtxt(f); R,t=M[:3,:3],M[:3,3]
    ang=np.degrees(np.arccos(np.clip((np.trace(R)-1)/2,-1,1)))
    print(f"  {f}: rotation {ang:.1f} deg, max translation {np.abs(t).max():.1f} mm")
PY
echo "=== done $SUBJECT ==="
