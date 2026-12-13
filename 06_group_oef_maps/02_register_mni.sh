#!/usr/bin/env bash
# Step 2: register each subject's T1 (1 mm grid from step 1) to MNI152 2 mm with FSL
# (FLIRT 12-dof brain->brain, then FNIRT head->head with T1_2_MNI152_2mm.cnf), and warp the
# OEF numerator/denominator images into MNI. Individual deliverables stay native (step 1);
# these MNI copies are only used to build the group average (step 3).
#
# Run from Windows:
#   wsl -d Ubuntu-20.04 bash -lc "cd ~/stanford/code/06_group_oef_maps && bash 02_register_mni.sh"
# Optional: NJOBS=3 (parallel subjects), or pass subject IDs as arguments.
set -euo pipefail
export FSLDIR="${FSLDIR:-$HOME/fsl}"
source "$FSLDIR/etc/fslconf/fsl.sh"
export PATH="$FSLDIR/share/fsl/bin:$FSLDIR/bin:$PATH"
export FSLOUTPUTTYPE=NIFTI_GZ

HERE="$(cd "$(dirname "$0")" && pwd)"
STD="$FSLDIR/data/standard"
NJOBS="${NJOBS:-3}"

reg_one() {
  local sub="$1" d="$HERE/sub/$1/reg"
  local log="$d/register.log"
  cd "$d"
  {
    echo "== $sub $(date)"
    flirt -in t1_brain_1mm -ref "$STD/MNI152_T1_2mm_brain" -dof 12 \
          -omat t1_to_mni_affine.mat -out t1_brain_mni_affine
    fnirt --in=t1_head_1mm --aff=t1_to_mni_affine.mat --config=T1_2_MNI152_2mm \
          --ref="$STD/MNI152_T1_2mm" --refmask="$STD/MNI152_T1_2mm_brain_mask_dil" \
          --cout=t1_to_mni_warpcoef --iout=t1_head_mni_fnirt
    for img in t1_brain_1mm oef_mr_num_1mm oef_mr_den_1mm oef_pet_num_1mm oef_pet_den_1mm; do
      applywarp --in="$img" --ref="$STD/MNI152_T1_2mm" --warp=t1_to_mni_warpcoef \
                --interp=trilinear --out="${img%_1mm}_mni2mm"
    done
    echo "== done $sub $(date)"
  } > "$log" 2>&1 && echo "ok   $sub" || { echo "FAIL $sub (see $log)"; return 1; }
}
export -f reg_one
export HERE STD

if [ "$#" -gt 0 ]; then SUBS=("$@"); else mapfile -t SUBS < <(ls "$HERE/sub"); fi
printf '%s\n' "${SUBS[@]}" | xargs -P "$NJOBS" -I{} bash -c 'reg_one "$@"' _ {}
