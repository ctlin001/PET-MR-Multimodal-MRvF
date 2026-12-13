"""Step 1: individual OEF maps in each subject's native space + inputs for MNI registration.

Native-space outputs (sub/<ID>/native/):
  oef_mr_refined_GESFIDEnative.nii.gz  MR OEF = (SaO2 - SvO2)/SaO2 from the ISMRM refined
                                        SO2 map (invivo_refine_v2), GESFIDE grid, NaN outside
                                        the used mask.
  oef_pet_T1native.nii.gz               PET OEF copied from PMROx_final (T1 grid).
  T1_head.nii.gz / T1_brain.nii.gz      anatomical underlays (T1 grid).

Registration inputs (sub/<ID>/reg/, 1 mm isotropic grid spanning the T1 FOV):
  t1_head_1mm, t1_brain_1mm, and for each map <name>_num (value*weight) and <name>_den
  (weight) so that NaN-free normalised interpolation can be used through applywarp.

Run: python 01_native_oef.py   (from this folder)
"""
import glob
import json
import os
import shutil

import nibabel as nib
import numpy as np
from scipy.ndimage import map_coordinates

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
STAN = os.path.dirname(CODE)
PET_FINAL = os.path.join(CODE, "PMROx_final")
MR_MAPS = os.path.join(CODE, "invivo_refine_v2", "maps")
REG_OUT = os.path.join(CODE, "reg_out")
DERIV = os.path.join(STAN, "PET_MR", "derivatives")

SAO2 = 0.98  # placeholder, same as PMROx_final (never measured in this cohort)
SUBJECTS = sorted(d for d in os.listdir(PET_FINAL)
                  if os.path.isdir(os.path.join(PET_FINAL, d, "maps_T1space")))
if len(__import__("sys").argv) > 1:          # optional: python 01_native_oef.py <ID> [<ID> ...]
    SUBJECTS = [s for s in SUBJECTS if s in __import__("sys").argv[1:]]

# Per-subject replacements for inputs whose automatic brain mask was rejected at QC:
# {subID: dict(brain_mask=..., pet_oef=..., mr_dir=...)}
OVERRIDES = {}


def save(arr, affine, path, ref_hdr=None):
    img = nib.Nifti1Image(arr.astype(np.float32), affine)
    img.set_sform(affine, code=1)
    img.set_qform(affine, code=1)
    nib.save(img, path)


def resample(src_img, tgt_affine, tgt_shape, order=1, data=None):
    """Resample src onto target grid via world (scanner) coordinates."""
    d = src_img.get_fdata(dtype=np.float32) if data is None else data
    ijk = np.indices(tgt_shape, dtype=np.float32).reshape(3, -1)
    xyz = tgt_affine[:3, :3] @ ijk + tgt_affine[:3, 3:4]
    inv = np.linalg.inv(src_img.affine)
    src_ijk = inv[:3, :3] @ xyz + inv[:3, 3:4]
    out = map_coordinates(d, src_ijk, order=order, mode="constant", cval=0.0)
    return out.reshape(tgt_shape)


def grid_1mm(t1):
    """1 mm isotropic, axis-aligned grid covering the T1 field of view."""
    shp = np.array(t1.shape[:3])
    zooms = np.array(t1.header.get_zooms()[:3])
    ext = shp * zooms
    new_shape = tuple(int(np.ceil(e)) for e in ext)
    aff = t1.affine.copy()
    # unit direction cosines of the T1 axes, scaled to 1 mm
    R = aff[:3, :3] / zooms
    corner = aff[:3, 3] - aff[:3, :3] @ np.full(3, 0.5)  # outer edge of voxel 0
    new_aff = np.eye(4)
    new_aff[:3, :3] = R
    new_aff[:3, 3] = corner + R @ np.full(3, 0.5)
    return new_aff, new_shape


def head_t1(sub):
    cands = [f for f in glob.glob(os.path.join(DERIV, sub, "*MPRAGE*.nii.gz"))
             if "SOURCE" not in os.path.basename(f)]
    if not cands:
        raise FileNotFoundError(f"no MPRAGE for {sub}")
    return sorted(cands)[0]


summary = []
for sub in SUBJECTS:
    print(f"== {sub}")
    out_nat = os.path.join(HERE, "sub", sub, "native")
    out_reg = os.path.join(HERE, "sub", sub, "reg")
    os.makedirs(out_nat, exist_ok=True)
    os.makedirs(out_reg, exist_ok=True)

    ov = OVERRIDES.get(sub, {})
    # --- anatomy (T1 native grid)
    head_path = head_t1(sub)
    t1h = nib.load(head_path)
    if "brain_mask" in ov:   # corrected mask: brain = head T1 x mask
        bm = nib.load(ov["brain_mask"]).get_fdata() > 0
        t1b = nib.Nifti1Image(np.where(bm, t1h.get_fdata(dtype=np.float32), 0).astype(np.float32), t1h.affine)
        t1b.set_sform(t1h.affine, 1); t1b.set_qform(t1h.affine, 1)
        nib.save(t1b, os.path.join(out_nat, "T1_brain.nii.gz"))
        shutil.copyfile(ov["brain_mask"], os.path.join(out_nat, "T1_brain_mask.nii.gz"))
    else:
        t1b = nib.load(os.path.join(REG_OUT, sub, "t1_brain.nii.gz"))
        shutil.copyfile(os.path.join(REG_OUT, sub, "t1_brain.nii.gz"), os.path.join(out_nat, "T1_brain.nii.gz"))
    assert t1h.shape[:3] == t1b.shape[:3] and np.allclose(t1h.affine, t1b.affine, atol=1e-3)
    shutil.copyfile(head_path, os.path.join(out_nat, "T1_head.nii.gz"))

    # --- MR OEF on GESFIDE grid
    mr_dir = ov.get("mr_dir", MR_MAPS)
    so2_img = nib.load(os.path.join(mr_dir, f"{sub}_refined_SO2_pct.nii.gz"))
    so2 = so2_img.get_fdata(dtype=np.float32)
    used = nib.load(os.path.join(mr_dir, f"{sub}_used_mask.nii.gz")).get_fdata() > 0.5
    valid_mr = used & np.isfinite(so2) & (so2 > 0)
    oef_mr = np.full(so2.shape, np.nan, np.float32)
    oef_mr[valid_mr] = (SAO2 - so2[valid_mr] / 100.0) / SAO2
    save(oef_mr, so2_img.affine, os.path.join(out_nat, "oef_mr_refined_GESFIDEnative.nii.gz"))

    # --- PET OEF on T1 grid (copy; already NaN outside gate)
    pet_src = ov.get("pet_oef", os.path.join(PET_FINAL, sub, "maps_T1space", "oef.nii.gz"))
    shutil.copyfile(pet_src, os.path.join(out_nat, "oef_pet_T1native.nii.gz"))
    pet_img = nib.load(pet_src)
    pet = pet_img.get_fdata(dtype=np.float32)
    valid_pet = np.isfinite(pet) & (pet > 0)

    # --- 1 mm registration grid
    aff1, shp1 = grid_1mm(t1b)
    save(resample(t1h, aff1, shp1), aff1, os.path.join(out_reg, "t1_head_1mm.nii.gz"))
    save(resample(t1b, aff1, shp1), aff1, os.path.join(out_reg, "t1_brain_1mm.nii.gz"))

    for name, img, val, valid in [("oef_mr", so2_img, oef_mr, valid_mr),
                                  ("oef_pet", pet_img, pet, valid_pet)]:
        num = np.where(valid, val, 0).astype(np.float32)
        den = valid.astype(np.float32)
        save(resample(img, aff1, shp1, data=num), aff1, os.path.join(out_reg, f"{name}_num_1mm.nii.gz"))
        save(resample(img, aff1, shp1, data=den), aff1, os.path.join(out_reg, f"{name}_den_1mm.nii.gz"))

    row = dict(subject=sub, head_T1=os.path.relpath(head_path, STAN),
               mr_n_vox=int(valid_mr.sum()),
               mr_oef_median=float(np.nanmedian(oef_mr)),
               mr_oef_p5=float(np.nanpercentile(oef_mr, 5)),
               mr_oef_p95=float(np.nanpercentile(oef_mr, 95)),
               pet_n_vox=int(valid_pet.sum()),
               pet_oef_median=float(np.median(pet[valid_pet])),
               pet_oef_p5=float(np.percentile(pet[valid_pet], 5)),
               pet_oef_p95=float(np.percentile(pet[valid_pet], 95)))
    print(json.dumps(row))
    summary.append(row)
    with open(os.path.join(out_nat, "native_maps.json"), "w") as f:
        json.dump(dict(row, SaO2=SAO2,
                       mr_definition="OEF = (SaO2 - SvO2)/SaO2, SvO2 = refined_SO2_pct/100 (invivo_refine_v2)",
                       pet_source=os.path.relpath(pet_src, CODE),
                       mr_source=os.path.relpath(mr_dir, CODE),
                       brain_mask=os.path.relpath(ov["brain_mask"], CODE) if "brain_mask" in ov
                       else f"reg_out/{sub}/t1_brain.nii.gz"), f, indent=2)

import csv
p_csv = os.path.join(HERE, "native_summary.csv")
rows = {}
if os.path.exists(p_csv):  # keep rows of subjects not re-run this time
    with open(p_csv, newline="") as f:
        rows = {r["subject"]: r for r in csv.DictReader(f)}
rows.update({r["subject"]: r for r in summary})
with open(p_csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
    w.writeheader()
    w.writerows([rows[k] for k in sorted(rows)])
print("done")
