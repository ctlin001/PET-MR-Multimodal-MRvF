#!/usr/bin/env bash
# reg_mni.sh -- A1 atlas registration (plan 2.1).
#   bash reg_mni.sh atlas            # once: arterial atlas (JHU SS b0 space) -> FSL MNI152 1 mm
#   bash reg_mni.sh <subject_id>     # T1 -> MNI152 (FLIRT 12 DOF + FNIRT), inverse warp, atlas -> T1 (NN)
# Reads reg_out/<S>/ read-only; writes 05_validation/rois/<S>/reg/.
set -euo pipefail
ST="/path/to/study/code"
MA="$ST/05_validation"
STD=$FSLDIR/data/standard
ARG="${1:?usage}"

if [ "$ARG" = "atlas" ]; then
  cd "$MA/atlas"
  # b0 template (skull-stripped) -> MNI152 T1 brain: cross-contrast, so normalised MI, 12 DOF,
  # initialised from the headers (both are MNI-type world coordinates).
  flirt -in raw/JHU_SS_b0_ss_padding.nii.gz -ref $STD/MNI152_T1_1mm_brain.nii.gz \
        -omat jhu_to_mni152.mat -out jhu_b0_in_mni152.nii.gz -dof 12 -cost normmi -searchcost normmi -usesqform
  flirt -in raw/ArterialAtlas_padding.nii.gz -ref $STD/MNI152_T1_1mm_brain.nii.gz \
        -applyxfm -init jhu_to_mni152.mat -interp nearestneighbour -out ArterialAtlas_L1_MNI152_1mm.nii.gz
  # header-only (world coordinate) resampling, for comparison in the QC notebook
  flirt -in raw/ArterialAtlas_padding.nii.gz -ref $STD/MNI152_T1_1mm_brain.nii.gz \
        -applyxfm -usesqform -interp nearestneighbour -out ArterialAtlas_L1_MNI152_1mm_headeronly.nii.gz
  cp $STD/MNI152_T1_1mm_brain.nii.gz $STD/MNI152_T1_1mm_brain_mask.nii.gz .
  echo "atlas done"; exit 0
fi

S="$ARG"; REG="$ST/reg_out/$S"; OUT="$MA/rois/$S/reg"; mkdir -p "$OUT"; cd "$OUT"
HEAD="$REG/t1_raw.nii.gz"; [ -f "$HEAD" ] || HEAD="$REG/t1_robustfov.nii.gz"
echo "=== $S  head: $(basename "$HEAD") ==="
[ -f t1_to_mni_aff.mat ] || flirt -in "$REG/t1_brain.nii.gz" -ref $STD/MNI152_T1_1mm_brain.nii.gz \
      -omat t1_to_mni_aff.mat -dof 12
# FSL-recommended FNIRT set-up: head image, 2 mm reference, T1_2_MNI152_2mm config, dilated ref mask
[ -f t1_to_mni_warp.nii.gz ] || fnirt --in="$HEAD" --aff=t1_to_mni_aff.mat --cout=t1_to_mni_warp \
      --config=T1_2_MNI152_2mm --ref=$STD/MNI152_T1_2mm.nii.gz --refmask=$STD/MNI152_T1_2mm_brain_mask_dil.nii.gz
# invert on a 1 mm isotropic copy of the T1 grid (the full 208x512x512 grid ran out of memory in WSL);
# the warp field grid need not match the output grid, applywarp still writes on the full-resolution T1
[ -f t1_brain_1mm.nii.gz ] || flirt -in "$REG/t1_brain.nii.gz" -ref "$REG/t1_brain.nii.gz" -applyisoxfm 1 -out t1_brain_1mm.nii.gz
[ -f mni_to_t1_warp.nii.gz ] || invwarp -w t1_to_mni_warp -o mni_to_t1_warp -r t1_brain_1mm.nii.gz
applywarp -i "$MA/atlas/ArterialAtlas_L1_MNI152_1mm.nii.gz" -r "$REG/t1_brain.nii.gz" -w mni_to_t1_warp \
          --interp=nn -o atlas_L1_T1.nii.gz
applywarp -i "$REG/t1_brain.nii.gz" -r $STD/MNI152_T1_1mm_brain.nii.gz -w t1_to_mni_warp -o t1_brain_in_mni.nii.gz
echo "=== done $S ==="
