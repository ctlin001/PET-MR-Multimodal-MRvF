"""ROIs in T1 space and ROI means over a COMMON voxel set (plan 2.2, rule 6).

Common voxel set per subject ('main'):
    GESFIDE coverage (primary series)  &  PET SO2 finite in gas-1  &  (gas-2 if the subject has it)
    &  not(patient lesion | rings | mirrors)
'a5' additionally requires session-2 GESFIDE coverage (MRvF test-retest).
An ROI is kept only if it has >= min_roi_voxels T1 voxels after intersection.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import paths as P

TERR = {"ACA_L": [1, 3], "ACA_R": [2, 4],
        "MCA_L": [5, 7, 9, 11, 13, 15], "MCA_R": [6, 8, 10, 12, 14, 16],
        "PCA_L": [17, 19, 21, 23], "PCA_R": [18, 20, 22, 24]}
TERR_ID = {k: i + 1 for i, k in enumerate(TERR)}           # label image: 1..6
COMMON = ["WB", "GM", "WM_deep"] + list(TERR)
REGIONAL = [f"{t}_{tis}" for tis in ("GM", "WM") for t in TERR]
MIN_VOX = P.CFG["min_roi_voxels"]


def territory_labels(sub):
    A = np.rint(P.load(P.ROIS / sub / "reg" / "atlas_L1_T1.nii.gz")).astype(np.int16)
    out = np.zeros(A.shape, np.uint8)
    for k, labs in TERR.items():
        out[np.isin(A, labs)] = TERR_ID[k]
    return out


def exclusion_mask(sub):
    f = P.ROIS / sub / "lesion" / "exclude_T1.nii.gz"
    return P.load(f, np.uint8) > 0 if f.exists() else None


def valid_mask(sub, which="main"):
    cov = P.load(P.PRED / sub / "gesfide_coverage_T1.nii.gz", np.uint8) > 0
    v = cov & np.isfinite(P.load(P.PETMAPS / sub / "so2_gas1_T1.nii.gz"))
    g2 = P.PETMAPS / sub / "so2_gas2_T1.nii.gz"
    if g2.exists():
        v &= np.isfinite(P.load(g2))
    if which == "a5":
        f = P.PRED / sub / "gesfide_coverage_ses2_T1.nii.gz"
        v &= (P.load(f, np.uint8) > 0) if f.exists() else False
    ex = exclusion_mask(sub)
    if ex is not None:
        v &= ~ex
    return v


def build(sub):
    """Write rois/<sub>/roi_index_<which>.npz (flat voxel indices per ROI) + territories_T1.nii.gz.
    Returns the voxel-count table."""
    d = P.ROIS / sub; d.mkdir(parents=True, exist_ok=True)
    fin = P.FINAL / sub / "masks_T1space"
    brain = P.load(fin / "brain.nii.gz", np.uint8) > 0
    gm = P.load(fin / "GM.nii.gz", np.uint8) > 0
    wmd = P.load(fin / "WM_deep.nii.gz", np.uint8) > 0
    T = territory_labels(sub)
    t1 = P.t1_img(sub)
    P.save_like(T * brain, t1, d / "territories_T1.nii.gz", np.uint8)
    raw = {"WB": brain, "GM": gm, "WM_deep": wmd}
    for k in TERR:
        raw[k] = brain & (T == TERR_ID[k])
        raw[f"{k}_GM"] = gm & (T == TERR_ID[k])
        raw[f"{k}_WM"] = wmd & (T == TERR_ID[k])
    rows = []
    for which in ("main", "a5"):
        v = valid_mask(sub, which)
        if which == "main":
            P.save_like(v, t1, d / "valid_common_T1.nii.gz", np.uint8)
        idx = {}
        for k, m in raw.items():
            sel = np.flatnonzero((m & v).ravel())
            keep = sel.size >= MIN_VOX
            rows.append(dict(subject=sub, set=which, roi=k, n_raw=int(m.sum()), n_valid=int(sel.size), kept=keep))
            if keep:
                idx[k] = sel.astype(np.int64)
        np.savez_compressed(d / f"roi_index_{which}.npz", **idx)
    return pd.DataFrame(rows)


_CACHE = {}


def index(sub, which="main"):
    key = (sub, which)
    if key not in _CACHE:
        z = np.load(P.ROIS / sub / f"roi_index_{which}.npz")
        _CACHE[key] = {k: z[k] for k in z.files}
    return _CACHE[key]


def roi_means(sub, path, which="main", rois=None):
    """Mean of a T1-space map over each ROI's common voxels. NaN voxels inside the common set
    would break the 'same voxels' rule -> they are counted and reported."""
    v = P.load(path).ravel()
    out = {}
    for k, ix in index(sub, which).items():
        if rois is not None and k not in rois:
            continue
        x = v[ix]
        nn = int(np.isnan(x).sum())
        out[k] = (float(np.nanmean(x)) if nn < x.size else np.nan, int(x.size), nn)
    return out
