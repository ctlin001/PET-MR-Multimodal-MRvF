"""
process_handdrawn_mask.py -- take a hand-drawn full-SSS mask (section 4.5 fallback, for
subjects with no TOF-MRV) and run it through
the same tilt-restriction, acceptance checks and QC image as the automated route in
01_prepare_subjects_tilt30.ipynb.

Input (drawn by hand in FSLeyes on qsm_magnitude_lastecho.nii.gz, binary, same grid):
    reg_out/<subID>/tilt30/sss_mask_full_raw_handdrawn.nii.gz

Output (new/overwritten only within tilt30/, which this pipeline owns):
    reg_out/<subID>/tilt30/sss_mask_full_raw.nii.gz   (copy of the hand-drawn input, for
                                                        the same record-keeping as the
                                                        automated route)
    reg_out/<subID>/tilt30/sss_mask_raw.nii.gz         (theta<=30 restricted, QSM space)
    reg_out/<subID>/tilt30/sss_mask_qsm_space.nii.gz   (same as sss_mask_raw.nii.gz here --
                                                        the hand-drawn mask is already on
                                                        the QSM grid, no reprojection needed)
    reg_out/<subID>/tilt30/qc_sss_mask.png
    reg_out/<subID>/tilt30/sss_mask_info.json

Never touches sss_mask_full_raw_handdrawn.nii.gz itself (the record of what was drawn), and
never touches anything outside tilt30/.

Usage:
    python process_handdrawn_mask.py <subID> [<subID> ...]
"""
import sys
import json
from pathlib import Path

import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt

CODE_DIR = Path(r"/path/to/study/code")
REG_OUT = CODE_DIR / "reg_out"
sys.path.insert(0, str(CODE_DIR / "03_pmrox_pet"))
from sss_tilt_lib import restrict_mask_to_tilt  # noqa: E402

SSS_MAX_TILT_DEG = 30.0
PCA_RADIUS_MM = 6.0
CONFLUENCE_AREA_MM2 = 45.0
LATERAL_MM = 12.0
MIN_SEG_LEN_MM = 15.0


def qc_png(qimg, full_mask, kept_mask, theta_full, lr_axis, path, subject, ratio):
    full = np.asarray(qimg.dataobj, dtype=np.float32)
    mip = full.max(axis=lr_axis)
    full_mip = full_mask.max(axis=lr_axis)
    with np.errstate(invalid="ignore"):
        theta_proj = np.nanmin(np.where(kept_mask, theta_full, np.nan), axis=lr_axis)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.8))
    vmax = np.percentile(mip, 99.5)
    ax[0].imshow(np.rot90(mip), cmap="gray", vmax=vmax)
    ax[0].imshow(np.rot90(np.where(full_mip > 0, 1.0, np.nan)), cmap="winter", alpha=.8)
    ax[0].set_title(f"hand-drawn full mask, {int(full_mask.sum())} vox")

    ax[1].imshow(np.rot90(mip), cmap="gray", vmax=vmax)
    im = ax[1].imshow(np.rot90(theta_proj), cmap="viridis", vmin=0, vmax=30)
    ax[1].set_title(f"kept (theta<=30deg), {int(kept_mask.sum())} vox")
    fig.colorbar(im, ax=ax[1], fraction=0.046, label="theta (deg)")

    if kept_mask.any():
        z = int(np.argmax(kept_mask.sum(axis=(0, 1))))
        ax[2].imshow(np.rot90(full[:, :, z]), cmap="gray", vmax=vmax)
        ax[2].imshow(np.rot90(np.where(kept_mask[:, :, z] > 0, 1.0, np.nan)), cmap="autumn", alpha=.8)
        ax[2].set_title(f"QSM grid slice {z}, ratio={ratio:.2f} (<0.8 ok)")
    else:
        ax[2].set_title("nothing kept")
    for a_ in ax:
        a_.axis("off")
    fig.suptitle(f"{subject} (hand-drawn, QSM magnitude)")
    plt.tight_layout()
    plt.savefig(path, dpi=110)
    plt.close(fig)


def process(subject):
    base_dir = REG_OUT / subject
    tilt_dir = base_dir / "tilt30"
    hand_p = tilt_dir / "sss_mask_full_raw_handdrawn.nii.gz"
    if not hand_p.exists():
        print(f"{subject}: no hand-drawn file yet ({hand_p.name} not found) -- skipping")
        return None

    qmag_p = base_dir / "qsm_magnitude_lastecho.nii.gz"
    qimg = nib.load(str(qmag_p))
    himg = nib.load(str(hand_p))
    if himg.shape != qimg.shape:
        print(f"{subject}: !! hand-drawn mask shape {himg.shape} != qsm_magnitude shape "
              f"{qimg.shape} -- re-draw on qsm_magnitude_lastecho.nii.gz directly, don't resample")
        return {"subject": subject, "status": "FAIL", "reason": "shape mismatch"}

    full = (np.asarray(himg.dataobj) > 0).astype(np.uint8)
    row = {"subject": subject, "source": "hand-drawn (QSM magnitude, no TOF-MRV)",
           "full_mask_voxels": int(full.sum())}
    if full.sum() == 0:
        row.update(status="REJECTED", reason="hand-drawn mask is empty")
        (tilt_dir / "sss_mask_info.json").write_text(json.dumps(row, indent=2), newline="\n")
        return row

    nib.save(nib.Nifti1Image(full, qimg.affine), str(tilt_dir / "sss_mask_full_raw.nii.gz"))

    tilt = restrict_mask_to_tilt(full, qimg.affine, max_tilt_deg=SSS_MAX_TILT_DEG,
                                 pca_radius_mm=PCA_RADIUS_MM, area_thresh_mm2=CONFLUENCE_AREA_MM2,
                                 lateral_thresh_mm=LATERAL_MM, min_len_mm=MIN_SEG_LEN_MM)
    kept, theta_full, info = tilt["mask"], tilt["theta_full"], tilt["info"]
    row.update(kept_voxels_native=int(kept.sum()), kept_length_mm=info.get("kept_length_mm"),
              theta_range_kept=info.get("theta_range_deg_kept"),
              n_components_kept=info.get("components.n_kept"))

    if kept.sum() == 0:
        row.update(status="REJECTED", reason=info.get("reason", "no voxels survived tilt restriction"))
        (tilt_dir / "sss_mask_info.json").write_text(
            json.dumps({**row, "full_info": info}, indent=2), newline="\n")
        print(f"{subject}: REJECTED -- {row['reason']}")
        return row

    q = kept.astype(np.uint8)   # already on the QSM grid
    nib.save(nib.Nifti1Image(q, qimg.affine), str(tilt_dir / "sss_mask_raw.nii.gz"))
    nib.save(nib.Nifti1Image(q, qimg.affine), str(tilt_dir / "sss_mask_qsm_space.nii.gz"))

    qd = np.asarray(qimg.dataobj, dtype=np.float32)
    ratio = float(np.median(qd[q > 0]) / np.median(qd[qd > np.percentile(qd, 60)])) if q.any() else float("nan")
    n_vox_qsm = int(q.sum())
    accept_len_vox = bool(info.get("kept_length_mm", 0) >= MIN_SEG_LEN_MM and n_vox_qsm >= 100)
    accept_ratio = bool(np.isfinite(ratio) and ratio < 0.8)
    row.update(kept_voxels_qsm_grid=n_vox_qsm, last_echo_intensity_ratio=ratio,
              accept_length_and_voxels=accept_len_vox, accept_intensity_ratio=accept_ratio,
              mask_level_accepted=bool(accept_len_vox and accept_ratio))
    row["status"] = "OK" if row["mask_level_accepted"] else "MASK_QC_FAIL"
    if not row["mask_level_accepted"]:
        reasons = []
        if not accept_len_vox:
            klm = info.get("kept_length_mm")
            reasons.append(f"kept length/voxels below threshold ({klm} mm, {n_vox_qsm} vox)")
        if not accept_ratio:
            reasons.append(f"last-echo intensity ratio {ratio:.2f} not < 0.8 (not on dark voxels)")
        row["reason"] = "; ".join(reasons)

    (tilt_dir / "sss_mask_info.json").write_text(
        json.dumps({**row, "full_info": info}, indent=2, default=lambda o: None), newline="\n")

    lr_axis = [i for i, c in enumerate(nib.aff2axcodes(qimg.affine)) if c in "LR"][0]
    qc_png(qimg, full, kept, theta_full, lr_axis, tilt_dir / "qc_sss_mask.png", subject, ratio)

    print(f"{subject}: {row['status']} -- {row.get('reason', 'accepted')} "
          f"(kept {row['kept_length_mm']:.1f} mm, {n_vox_qsm} vox, ratio {ratio:.2f})"
          if row["status"] != "OK" else
          f"{subject}: OK -- kept {row['kept_length_mm']:.1f} mm, {n_vox_qsm} vox, ratio {ratio:.2f}")
    return row


if __name__ == "__main__":
    subs = sys.argv[1:]
    for s in subs:
        process(s)
