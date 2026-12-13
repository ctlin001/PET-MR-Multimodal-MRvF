"""
fix_wmdeep_mask.py -- create mask_wmdeep_t1native.nii.gz when 02_fsl_prep.sh's wmdeep step
failed because the `cluster` binary on this machine is NOT the classic FSL image-cluster
tool (it is a different graph-clustering utility that happens to share the binary name and
install path in this FSL distribution -- `cluster --help` on this machine prints a
"<graphfile>" usage, not FSL's image/connectivity usage). That makes the wmdeep step of
02_fsl_prep.sh fail silently (cluster prints its own usage and does not error loudly enough
to stop the script under `set -e` in every shell), leaving mask_wmdeep_t1native.nii.gz
missing. This is a pre-existing environment issue (the original pipeline would hit it too,
tilt or not), not something introduced by the tilt30 change.

This script reproduces exactly what 02_fsl_prep.sh's wmdeep step does, in Python:
  1. threshold t1_fast_pve_2.nii.gz at settings.wm_deep_prob (default 0.9), binarize
  2. erode with a spherical kernel of radius settings.wm_deep_erode_mm (default 3 mm)
     -- matches `fslmaths ... -kernel sphere <mm> -ero` (one erosion with that kernel,
     not <mm> repeated erosions)
  3. keep the largest 26-connected component

New file; only CREATES mask_wmdeep_t1native.nii.gz where 02_fsl_prep.sh already tried and
left it missing (never overwrites an existing file; never touches 02_fsl_prep.sh itself).

Usage:
    python fix_wmdeep_mask.py <subID> [<subID> ...]
"""
import sys
import json
from pathlib import Path

import numpy as np
import nibabel as nib
from scipy import ndimage

REG_OUT = Path(r"/path/to/study/code/reg_out")


def sphere_kernel_vox(voxel_mm, radius_mm):
    """Boolean structuring element matching FSL's `-kernel sphere <radius_mm>`."""
    rad_vox = np.ceil(radius_mm / np.asarray(voxel_mm)).astype(int)
    zz, yy, xx = np.mgrid[-rad_vox[0]:rad_vox[0] + 1, -rad_vox[1]:rad_vox[1] + 1, -rad_vox[2]:rad_vox[2] + 1]
    d = np.sqrt((zz * voxel_mm[0]) ** 2 + (yy * voxel_mm[1]) ** 2 + (xx * voxel_mm[2]) ** 2)
    return d <= radius_mm


def fix_one(subject):
    d = REG_OUT / subject
    out_p = d / "mask_wmdeep_t1native.nii.gz"
    if out_p.exists():
        print(f"{subject}: mask_wmdeep_t1native.nii.gz already exists -- not touching it")
        return
    pve2_p = d / "t1_fast_pve_2.nii.gz"
    man_p = d / "manifest.json"
    if not pve2_p.exists():
        print(f"{subject}: t1_fast_pve_2.nii.gz not ready yet -- skip for now")
        return
    man = json.loads(man_p.read_text()) if man_p.exists() else {}
    sett = man.get("settings", {})
    wmprob = float(sett.get("wm_deep_prob", 0.9))
    erode_mm = float(sett.get("wm_deep_erode_mm", 3))

    img = nib.load(str(pve2_p))
    pve2 = np.asarray(img.dataobj, dtype=np.float32)
    voxel_mm = np.sqrt((img.affine[:3, :3] ** 2).sum(axis=0))

    binm = pve2 > wmprob
    kernel = sphere_kernel_vox(voxel_mm, erode_mm)
    eroded = ndimage.binary_erosion(binm, structure=kernel)

    lab, n = ndimage.label(eroded, structure=np.ones((3, 3, 3)))
    if n == 0:
        print(f"{subject}: !! nothing survives erosion -- writing an empty mask (PMROx will "
              f"fall back to whole WM)")
        out = np.zeros(pve2.shape, np.uint8)
    else:
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        out = (lab == sizes.argmax()).astype(np.uint8)

    nib.save(nib.Nifti1Image(out, img.affine), str(out_p))
    vox_mL = float(np.prod(voxel_mm)) / 1000.0
    print(f"{subject}: wrote mask_wmdeep_t1native.nii.gz -- {int(out.sum())} voxels "
          f"({out.sum() * vox_mL:.1f} mL), wm_deep_prob={wmprob}, erode_mm={erode_mm}")


if __name__ == "__main__":
    subs = sys.argv[1:]
    if not subs:
        print("usage: python fix_wmdeep_mask.py <subID> [<subID> ...]")
        sys.exit(1)
    for s in subs:
        fix_one(s)
