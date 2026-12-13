"""Build ROI indices (A1) and extract ROI means for every method over the common voxel set.
-> results/A1_rois/roi_counts.csv, results/roi_values/roi_long.csv (SO2 in %), voxel_mae.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import paths as P
import rois as R

METHODS = {  # name -> (file, voxel set)
    "pet_gas1": (lambda s: P.PETMAPS / s / "so2_gas1_T1.nii.gz", "main"),
    "pet_gas2": (lambda s: P.PETMAPS / s / "so2_gas2_T1.nii.gz", "main"),
    "g0": (lambda s: P.PRED / s / "g0_so2.nii.gz", "main"),
    "refined": (lambda s: P.PRED / s / "refined_gas1lab_so2.nii.gz", "main"),
    "refined_gas2lab": (lambda s: P.PRED / s / "refined_gas2lab_so2.nii.gz", "main"),
    "refined_gas1lab_7": (lambda s: P.PRED / s / "refined_gas1lab_7_so2.nii.gz", "main"),
    "shift": (lambda s: P.PRED / s / "shift_so2.nii.gz", "main"),
    "linear": (lambda s: P.PRED / s / "linear_so2.nii.gz", "main"),
    # A5 (both GESFIDE slabs): session-1 and session-2 MRvF, and PET on the same voxels
    "a5_pet_gas1": (lambda s: P.PETMAPS / s / "so2_gas1_T1.nii.gz", "a5"),
    "a5_pet_gas2": (lambda s: P.PETMAPS / s / "so2_gas2_T1.nii.gz", "a5"),
    "a5_g0_s1": (lambda s: P.PRED / s / "g0_so2.nii.gz", "a5"),
    "a5_g0_s2": (lambda s: P.PRED / s / "g0_so2_ses2.nii.gz", "a5"),
    "a5_refined_s1": (lambda s: P.PRED / s / "refined_gas1lab_so2.nii.gz", "a5"),
    "a5_refined_s2": (lambda s: P.PRED / s / "refined_gas1lab_so2_ses2.nii.gz", "a5"),
}

subs = sys.argv[1:] or P.SUBJECTS
counts, long, vmae = [], [], []
for s in subs:
    if not (P.ROIS / s / "reg" / "atlas_L1_T1.nii.gz").exists():
        print(s, "no atlas registration yet -> skip"); continue
    counts.append(R.build(s))
    R._CACHE.clear()
    for m, (f, which) in METHODS.items():
        p = f(s)
        if not p.exists():
            continue
        if which == "a5" and not np.load(P.ROIS / s / "roi_index_a5.npz").files:
            continue
        for roi, (mean, n, nnan) in R.roi_means(s, p, which).items():
            long.append(dict(subject=s, short=P.SHORT[s], patient=s in P.PATIENTS, method=m, roi=roi,
                             so2=100 * mean, n_vox=n, n_nan=nnan))
    # voxel-level MAE vs PET gas-1 within the common WB voxels (A7, secondary)
    ix = R.index(s, "main").get("WB")
    if ix is not None:
        pet = P.load(P.PETMAPS / s / "so2_gas1_T1.nii.gz").ravel()[ix]
        for m in ["g0", "refined", "shift", "linear"]:
            p = METHODS[m][0](s)
            if p.exists():
                x = P.load(p).ravel()[ix]
                vmae.append(dict(subject=s, method=m, voxel_mae=100 * float(np.nanmean(np.abs(x - pet))),
                                 n_vox=int(np.isfinite(x - pet).sum())))
    print(s, "done")

o1, o2 = P.res_dir("A1_rois"), P.res_dir("roi_values")
def _merge(new, path, keys):
    if path.exists() and len(subs) < len(P.SUBJECTS):
        old = pd.read_csv(path); old = old[~old.subject.isin(new.subject.unique())]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)
_merge(pd.concat(counts), o1 / "roi_counts.csv", None)
_merge(pd.DataFrame(long), o2 / "roi_long.csv", None)
_merge(pd.DataFrame(vmae), o2 / "voxel_mae.csv", None)
bad = pd.DataFrame(long)
if len(bad) and bad.n_nan.sum():
    print("WARNING: NaN inside the common voxel set:\n", bad[bad.n_nan > 0].groupby(["method"]).n_nan.sum())
