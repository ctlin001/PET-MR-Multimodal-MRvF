"""Paths, config and small loaders shared by every analysis."""
from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]          # 05_validation/
CODE = ROOT.parent                                  # Stanford/code
STANFORD = CODE.parent
CFG = yaml.safe_load((ROOT / "config.yaml").read_text())
SUBJECTS = list(CFG["subjects"].keys())
SHORT = CFG["subjects"]
PATIENTS = set(CFG["patients"])
DERIV = STANFORD / "PET_MR" / "derivatives"
REG = CODE / "reg_out"
FINAL = CODE / "PMROx_final"
RESULTS = ROOT / "results"
ROIS = ROOT / "rois"
PRED = ROOT / "predictions"
PETMAPS = ROOT / "pet_maps"                         # T1-space PET SO2, both sessions


def res_dir(name):
    d = RESULTS / name; d.mkdir(parents=True, exist_ok=True); return d


def t1_img(sub):
    return nib.load(str(FINAL / sub / "masks_T1space" / "brain.nii.gz"))


def load(path, dtype=np.float32):
    return np.asarray(nib.load(str(path)).dataobj, dtype=dtype)


def save_like(arr, ref_img, path, dtype=np.float32):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    img = nib.Nifti1Image(np.asarray(arr).astype(dtype), ref_img.affine)
    img.header.set_xyzt_units("mm")
    nib.save(img, str(path))


def provenance(outdir, extra=None):
    """Save config + (absent) git hash next to every results folder."""
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "config_used.yaml").write_text((ROOT / "config.yaml").read_text())
    meta = {"git_hash": None, "note": "Stanford/code is not a git repository"}
    if extra: meta.update(extra)
    (outdir / "provenance.json").write_text(json.dumps(meta, indent=2, default=str))
