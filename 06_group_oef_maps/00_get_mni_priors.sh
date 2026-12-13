#!/usr/bin/env bash
# Copy the MNI152 2 mm tissue priors (avg152T1 gray/white/csf) from FSL into template/ as NIfTI.
# Used by 03_group_average.py to define the group tissue mask (brain minus CSF-dominant voxels).
# Run: wsl -d Ubuntu-20.04 bash -lc "cd ~/stanford/code/06_group_oef_maps && bash 00_get_mni_priors.sh"
set -euo pipefail
export FSLDIR="${FSLDIR:-$HOME/fsl}"
source "$FSLDIR/etc/fslconf/fsl.sh"
export PATH="$FSLDIR/share/fsl/bin:$FSLDIR/bin:$PATH" FSLOUTPUTTYPE=NIFTI_GZ
cd "$(dirname "$0")/template"
for t in gray white csf; do
  fslmaths "$FSLDIR/data/standard/tissuepriors/avg152T1_$t" "avg152T1_${t}_prior" -odt float
  echo "$t range: $(fslstats avg152T1_${t}_prior -R)  dims: $(fslval avg152T1_${t}_prior dim1) $(fslval avg152T1_${t}_prior dim2) $(fslval avg152T1_${t}_prior dim3)"
done
echo "MNI152_T1_2mm dims: $(fslval MNI152_T1_2mm dim1) $(fslval MNI152_T1_2mm dim2) $(fslval MNI152_T1_2mm dim3)"
