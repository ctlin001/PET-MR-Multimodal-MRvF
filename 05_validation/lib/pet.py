"""PET SO2 maps for either [15O]O2 session with the SAME pipeline and settings as
PMROx_final (gas-1).

Copied (not imported) from reg_out/<S>/tilt30/PMROx_cmro2_voxelwise_<S>.ipynb:
  window_weights, load_timing, onset detection, apply_flirt / _fsl_vox2mm.
Why copied: that notebook is a per-subject notebook hard-wired to gas_1 file names;
the maths is unchanged here, only the file names are parameterised by session.

Final PMROx calibration (scenario i, PMROx_final README):
    CMRO2_WB = OEF_used * CBF_WB * CaO2
    CMRO2_v  = CMRO2_WB * num_v / DEN,   num_v = I1_v + (CBF_v/lambda) I2_v,  CBF_v = Theta_v * CBF_WB
    OEF_v    = CMRO2_v / (CBF_v CaO2)  =  OEF_used * (num_v/DEN) / Theta_v      (Hct cancels)
    SO2_v    = SaO2 (1 - OEF_v)
So the only session-specific input is the gas 4D (I1_v, I2_v, DEN); Theta (one water
scan), CBF_WB (one PC-MRI), OEF_used (one SBO) and SaO2 are shared by both sessions.
"""
from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage

CODE = Path(__file__).resolve().parents[2]          # Stanford/code
REG = CODE / "reg_out"
FINAL = CODE / "PMROx_final"
GAS2 = CODE / "05_validation" / "pet_gas2"
LAMBDA = 90.0
T_PRIMARY = 3.0
WATER_WINDOW = 2.0
SAO2 = 0.98


# ------------------------------------------------------------------ copied helpers
def load_timing(path, n_frames):
    d = pd.read_csv(path); cols = {c.lower().strip(): c for c in d.columns}
    def pick(*n):
        for x in n:
            if x in cols: return d[cols[x]].to_numpy(float)
    start = pick("start_s", "frame_start_s", "start", "frame_start", "t_start_s")
    dur = pick("dur_s", "duration_s", "frame_duration_s", "duration", "dur")
    end = pick("end_s", "frame_end_s", "end", "t_end_s")
    if dur is None:
        dur = end - start
    assert len(start) == n_frames, f"{path}: {len(start)} rows vs {n_frames} frames"
    edges = np.concatenate([start, [start[-1] + dur[-1]]])
    assert not np.any(np.abs(start[1:] - (start[:-1] + dur[:-1])) > 1e-6), "frames do not tile"
    return edges / 60.0


def window_weights(edges_min, a, b):
    e = np.asarray(edges_min, float)
    lo, hi = np.clip(e[:-1], a, b), np.clip(e[1:], a, b)
    w = hi - lo
    S = np.concatenate([np.cumsum(w[::-1])[::-1][1:], [0.0]])
    return w, w * S + 0.5 * w ** 2


def onset_min(edges_min, tac_wb, thresh=50.0):
    hit = np.where(tac_wb > thresh)[0]
    return float(edges_min[:-1][hit[0]]) if len(hit) else float(edges_min[0])


def _fsl_vox2mm(img):
    M = np.diag(list(np.asarray(img.header.get_zooms()[:3], float)) + [1.0])
    if np.linalg.det(img.affine[:3, :3]) > 0:
        F = np.eye(4); F[0, 0] = -1.0; F[0, 3] = img.shape[0] - 1
        M = M @ F
    return M


def apply_flirt(src_img, ref_img, mat, order=1, data=None):
    """src resampled onto ref's grid; mat is the FLIRT src->ref matrix (same maths as
    flirt -applyxfm)."""
    T = np.linalg.inv(_fsl_vox2mm(src_img)) @ np.linalg.inv(mat) @ _fsl_vox2mm(ref_img)
    arr = np.asarray(src_img.dataobj, dtype=np.float32) if data is None else data.astype(np.float32)
    return ndimage.affine_transform(arr, T[:3, :3], offset=T[:3, 3],
                                    output_shape=ref_img.shape[:3], order=order,
                                    mode="constant", cval=0.0).astype(np.float32)


# ------------------------------------------------------------------ inputs
def subject_calibration(sub):
    j = json.loads((FINAL / sub / "subject_summary.json").read_text())
    return dict(OEF_used=float(j["OEF_used"]), CBF_WB=float(j["CBF_WB_pmrox"]),
                SaO2=float(j["SaO2"]), OEF_source=j["OEF_source"])


def session_paths(sub, session):
    if session == 1:
        d = REG / sub
        return dict(dir=d, g4d=d / "gas_1_4d_smooth.nii.gz", timing=d / "gas_1_frame_timing.csv",
                    tac=lambda r: d / f"gas_1_tac_{r}.txt",
                    mask=lambda r: d / f"gas_1_mask_{r}_native.nii.gz",
                    ref=d / "gas_1_ref_mean.nii.gz", w2g=d / "water_to_gas.mat",
                    to_t1=d / "gas_1_to_t1.mat")
    d = GAS2 / sub
    return dict(dir=d, g4d=d / "gas_2_4d_smooth.nii.gz", timing=d / "gas_2_frame_timing.csv",
                tac=lambda r: d / f"gas_2_tac_{r}.txt",
                mask=lambda r: d / f"gas_2_mask_{r}_native.nii.gz",
                ref=d / "gas_2_ref_mean.nii.gz", w2g=d / "water_to_gas2.mat",
                to_t1=d / "gas_2_to_t1.mat")


def theta_native(sub):
    """Theta in water-native space, recomputed exactly as the PMROx notebook (water window
    [onset, onset+2 min], normalised to the WB TAC)."""
    d = REG / sub
    wtac = np.loadtxt(d / "water_1_tac_wb.txt")
    we = load_timing(d / "water_1_frame_timing.csv", len(wtac))
    man = json.loads((d / "manifest.json").read_text())
    mode = (man.get("settings", {}).get("water_t0_mode") or "post_injection")
    if mode == "post_injection":
        a = onset_min(we, wtac); b = a + WATER_WINDOW
    else:
        we = we - we[0]; a, b = 0.0, WATER_WINDOW
    b = min(b, we[-1]); span = b - a
    w, _ = window_weights(we, a, b)
    theta_wb_num = float(wtac @ w) / span
    wimg = nib.load(str(d / "water_1_4d_smooth.nii.gz"))
    mean_w = (np.asarray(wimg.dataobj, dtype=np.float32) @ w.astype(np.float32)) / np.float32(span)
    th = np.divide(mean_w, np.float32(theta_wb_num), out=np.zeros_like(mean_w), where=np.isfinite(mean_w))
    return nib.Nifti1Image(th, wimg.affine, wimg.header), dict(water_t0_mode=mode, window_min=(a, b))


# ------------------------------------------------------------------ the map
def pet_so2_native(sub, session, theta_img=None):
    """Return dict with so2/oef/ok arrays on the gas-<session> native grid + provenance."""
    cal = subject_calibration(sub)
    P = session_paths(sub, session)
    gtac = {r: np.loadtxt(P["tac"](r)) for r in ["wb", "gm", "wm"]}
    ge = load_timing(P["timing"], len(gtac["wb"]))
    g_on = onset_min(ge, gtac["wb"])
    t_end = min(g_on + T_PRIMARY, ge[-1])
    wg, ug = window_weights(ge, g_on, t_end)
    I1wb, I2wb = float(gtac["wb"] @ wg), float(gtac["wb"] @ ug)
    DEN = I1wb + (cal["CBF_WB"] / LAMBDA) * I2wb

    if theta_img is None:
        theta_img, _ = theta_native(sub)
    gref = nib.load(str(P["ref"]))
    theta_v = apply_flirt(theta_img, gref, np.loadtxt(P["w2g"]), order=1)

    gimg = nib.load(str(P["g4d"]))
    Cg = np.asarray(gimg.dataobj, dtype=np.float32)
    assert Cg.shape[3] == len(gtac["wb"])
    I1v = Cg @ wg.astype(np.float32); I2v = Cg @ ug.astype(np.float32); del Cg

    brain = ndimage.binary_fill_holes(ndimage.binary_closing(
        np.asarray(nib.load(str(P["mask"]("wb"))).dataobj) > 0, np.ones((3, 3, 3))))
    tissue = (np.asarray(nib.load(str(P["mask"]("gm"))).dataobj) > 0) | \
             (np.asarray(nib.load(str(P["mask"]("wm"))).dataobj) > 0)
    cbf_v = theta_v * np.float32(cal["CBF_WB"])
    num_v = I1v + (cbf_v / np.float32(LAMBDA)) * I2v
    ok = brain & tissue & np.isfinite(num_v) & (cbf_v > 1.0)
    oef = np.full(I1v.shape, np.nan, np.float32)
    oef[ok] = np.float32(cal["OEF_used"]) * (num_v[ok] / np.float32(DEN)) / theta_v[ok]
    so2 = np.where(ok, np.float32(cal["SaO2"]) * (1 - oef), np.nan).astype(np.float32)
    prov = dict(subject=sub, session=session, gas_4d=str(P["g4d"]), gas_onset_s=g_on * 60,
                T_end_min=t_end, DEN=DEN, **cal, n_ok=int(ok.sum()))
    return dict(so2=so2, oef=oef, ok=ok, img=gref, prov=prov, to_t1=np.loadtxt(P["to_t1"]))


def to_t1(sub, res, t1_img=None):
    """Resample a native result to T1 space: value maps trilinear (NaN-aware: values and
    a validity weight are resampled separately and divided), gate nearest-neighbour
    after trilinear+0.5, as PMROx_final did for ok_gate."""
    if t1_img is None:
        t1_img = nib.load(str(FINAL / sub / "masks_T1space" / "brain.nii.gz"))
    M = res["to_t1"]; src = res["img"]
    okf = res["ok"].astype(np.float32)
    gate = apply_flirt(src, t1_img, M, order=1, data=okf) >= 0.5
    out = {"gate": gate}
    for k in ["so2", "oef"]:
        v = np.where(res["ok"], res[k], 0).astype(np.float32)
        num = apply_flirt(src, t1_img, M, order=1, data=v)
        den = apply_flirt(src, t1_img, M, order=1, data=okf)
        # PMROx_final ran `flirt -applyxfm -interp trilinear` on maps that are NaN outside `ok`;
        # FSL then returns NaN wherever any interpolation neighbour is invalid. Reproduce that
        # (den == 1 within float tolerance) so gas-2 has exactly the same valid-voxel rule as gas-1.
        out[k] = np.where(gate & (den > 1 - 1e-4), num / np.maximum(den, 1e-6), np.nan).astype(np.float32)
    return out, t1_img
