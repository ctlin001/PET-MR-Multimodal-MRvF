"""Step 3: group-average OEF in MNI152 2 mm (MR refined and PET, separately) + QC figures.

Coverage rules (v2, 2026-11-20). v1 kept a subject's voxel only where den >= 0.5 and required
>= 5/9 subjects. Each subject's valid region has CSF/sulcal holes (PET gate covers 52-70 % of the
T1 brain) in different places, so the >= 5 intersection dropped most of the cortex. v2:
  1. normalised gap-fill per subject in MNI: num and den are each Gaussian-smoothed
     (FILL_FWHM_MM) inside the MNI brain mask and OEF = num_s / den_s. This averages only valid
     voxels (no zeros leak in), so values stay within each subject's own range;
  2. a subject's voxel counts where den_s >= DEN_MIN;
  3. group mask = MNI brain mask minus CSF-dominant voxels (avg152T1 priors: GM+WM > CSF);
  4. group mean/SD where n >= MIN_N (3); a stricter n >= 5 mean is saved as well.
Group = healthy controls only (7): patients are excluded (PATIENTS below), but
their MNI maps are still written to subjects_MNI2mm/ for display.

Group maps:
  group/oef_<mod>_mean_MNI2mm.nii.gz      mean over subjects, NaN where n < MIN_N
  group/oef_<mod>_mean_n5_MNI2mm.nii.gz   stricter mean, NaN where n < 5
  group/oef_<mod>_mean_allcov_MNI2mm.nii.gz  mean wherever n >= 1 (for viewing coverage edges)
  group/oef_<mod>_sd_MNI2mm.nii.gz        SD across subjects (n >= MIN_N)
  group/oef_<mod>_n_MNI2mm.nii.gz         number of subjects contributing per voxel
  group/group_tissue_mask_MNI2mm.nii.gz   mask used
  group/subjects_MNI2mm/<ID>_oef_<mod>_MNI2mm.nii.gz  per-subject MNI maps (after gap-fill)
Run: python 03_group_average.py   (after 02_register_mni.sh and 00_get_mni_priors.sh)
"""
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MNI_T1 = os.path.join(HERE, "template", "MNI152_T1_2mm.nii.gz")
MNI_MASK = os.path.join(HERE, "template", "MNI152_T1_2mm_brain_mask.nii.gz")
ALL_SUBS = sorted(os.listdir(os.path.join(HERE, "sub")))
PATIENTS = []   # fill in locally: IDs excluded from the group average
SUBS = [s for s in ALL_SUBS if s not in PATIENTS]  # healthy controls -> group maps
FILL_FWHM_MM = 4.0  # normalised gap-fill kernel (MNI grid is 2 mm)
DEN_MIN = 0.25      # min (smoothed) valid-weight fraction for a subject's voxel to count
MIN_N = 3           # min subjects per voxel for the group mean / SD (of the 7 healthy)
STRICT_N = 5        # stricter alternative (5 of 7), saved as *_mean_n5_*
MODS = {"mr": "MR refined (GESFIDE, ISMRM model)", "pet": "PET (PMROx final)"}

G = os.path.join(HERE, "group")
GS = os.path.join(G, "subjects_MNI2mm")
QC = os.path.join(HERE, "qc")
for d in (G, GS, QC):
    os.makedirs(d, exist_ok=True)

ref = nib.load(MNI_T1)
aff = ref.affine
mni = ref.get_fdata()
brain = nib.load(MNI_MASK).get_fdata() > 0.5
_pri = {t: nib.load(os.path.join(HERE, "template", f"avg152T1_{t}_prior.nii.gz")).get_fdata() / 255.0
        for t in ("gray", "white", "csf")}
tissue = brain & ((_pri["gray"] + _pri["white"]) > _pri["csf"])
from scipy.ndimage import gaussian_filter
SIGMA_VOX = FILL_FWHM_MM / 2.3548 / 2.0


def save(a, path):
    img = nib.Nifti1Image(a.astype(np.float32), aff, ref.header)
    img.set_data_dtype(np.float32)
    nib.save(img, path)


summary = []
group = {}
for mod in MODS:
    stack = []
    for s in ALL_SUBS:  # every subject's MNI map is written (for display); only SUBS are averaged
        r = os.path.join(HERE, "sub", s, "reg")
        num = nib.load(os.path.join(r, f"oef_{mod}_num_mni2mm.nii.gz")).get_fdata()
        den = nib.load(os.path.join(r, f"oef_{mod}_den_mni2mm.nii.gz")).get_fdata()
        if FILL_FWHM_MM > 0:
            num = gaussian_filter(num * brain, SIGMA_VOX)
            den = gaussian_filter(den * brain, SIGMA_VOX)
        o = np.full(num.shape, np.nan, np.float32)
        ok = (den >= DEN_MIN) & tissue
        o[ok] = num[ok] / den[ok]
        save(o, os.path.join(GS, f"{s}_oef_{mod}_MNI2mm.nii.gz"))
        if s in SUBS:
            stack.append(o)
    st = np.stack(stack)
    n = np.isfinite(st).sum(0)
    min_n = MIN_N
    with np.errstate(invalid="ignore"):
        mean_all = np.nanmean(np.where(n[None] > 0, st, np.nan), 0)
        sd = np.nanstd(st, 0, ddof=1)
    mean = np.where(n >= min_n, mean_all, np.nan)
    sd = np.where(n >= min_n, sd, np.nan)
    save(mean, os.path.join(G, f"oef_{mod}_mean_MNI2mm.nii.gz"))
    save(np.where(n >= STRICT_N, mean_all, np.nan), os.path.join(G, f"oef_{mod}_mean_n5_MNI2mm.nii.gz"))
    save(np.where(n > 0, mean_all, np.nan), os.path.join(G, f"oef_{mod}_mean_allcov_MNI2mm.nii.gz"))
    save(sd, os.path.join(G, f"oef_{mod}_sd_MNI2mm.nii.gz"))
    save(n, os.path.join(G, f"oef_{mod}_n_MNI2mm.nii.gz"))
    v = mean[np.isfinite(mean)]
    row = dict(map=mod, n_subjects=len(SUBS), subjects=" ".join(SUBS), min_n=min_n, fill_fwhm_mm=FILL_FWHM_MM, den_min=DEN_MIN,
               n_vox_mean=int(v.size), vol_mL=float(v.size * 8 / 1000),
               pct_tissue_mask=float(100 * v.size / tissue.sum()),
               vol_mL_n5=float((n >= STRICT_N).sum() * 8 / 1000),
               pct_tissue_mask_n5=float(100 * (n >= STRICT_N).sum() / tissue.sum()),
               median=float(np.median(v)),
               mean=float(v.mean()), p5=float(np.percentile(v, 5)), p95=float(np.percentile(v, 95)))
    print(json.dumps(row))
    summary.append(row)
    group[mod] = (mean, sd, n)

save(tissue.astype(np.float32), os.path.join(G, "group_tissue_mask_MNI2mm.nii.gz"))
with open(os.path.join(G, "group_summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
    w.writeheader()
    w.writerows(summary)

# ---------- QC 1: registration check, each subject's warped T1 with MNI brain outline
from scipy.ndimage import binary_erosion
edge = brain & ~binary_erosion(brain, iterations=1)
z, y, x = 45, 63, 45  # voxel indices for axial / coronal / sagittal (MNI 2 mm)
fig, ax = plt.subplots(3, len(ALL_SUBS), figsize=(2.0 * len(ALL_SUBS), 6.4))
for j, s in enumerate(ALL_SUBS):
    t = nib.load(os.path.join(HERE, "sub", s, "reg", "t1_brain_mni2mm.nii.gz")).get_fdata()
    for i, (sl, e) in enumerate([(t[:, :, z], edge[:, :, z]), (t[:, y, :], edge[:, y, :]),
                                 (t[x, :, :], edge[x, :, :])]):
        a = ax[i, j]
        a.imshow(sl.T, origin="lower", cmap="gray")
        a.contour(e.T, levels=[0.5], colors="r", linewidths=0.4)
        a.axis("off")
    ax[0, j].set_title(s, fontsize=7)
fig.suptitle("T1 brain warped to MNI152 2 mm (red: MNI brain-mask outline)", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(QC, "registration_T1_to_MNI.png"), dpi=150)
plt.close(fig)

# ---------- QC 2: group mean / SD / n montages over MNI T1
for mod, label in MODS.items():
    mean, sd, n = group[mod]
    zs = [z for z in range(20, 75, 5) if np.isfinite(mean[:, :, z]).any()]
    if not zs:
        zs = [45]
    fig, ax = plt.subplots(3, len(zs), figsize=(1.7 * len(zs), 5.6), squeeze=False)
    for j, zz in enumerate(zs):
        for i, (img, cm, lo, hi, nm) in enumerate([(mean, "viridis", 0.2, 0.5, "mean OEF"),
                                                     (sd, "magma", 0.0, 0.1, "SD"),
                                                     (np.where(n > 0, n, np.nan), "cividis", 1, len(SUBS), "n")]):
            a = ax[i, j]
            a.imshow(mni[:, :, zz].T, origin="lower", cmap="gray")
            im = a.imshow(img[:, :, zz].T, origin="lower", cmap=cm, vmin=lo, vmax=hi, alpha=0.9)
            a.axis("off")
            if j == 0:
                a.text(-4, 50, nm, rotation=90, va="center", ha="right", fontsize=8)
            if j == len(zs) - 1:
                fig.colorbar(im, ax=a, fraction=0.05)
        ax[0, j].set_title(f"z={int(round((aff @ [0, 0, zz, 1])[2]))} mm", fontsize=7)
    fig.suptitle(f"Group OEF, {label}, MNI152 2 mm (healthy N={len(SUBS)}; mean/SD shown where n >= "
                 f"{MIN_N}; gap-fill {FILL_FWHM_MM:g} mm)", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(QC, f"group_oef_{mod}_MNI.png"), dpi=150)
    plt.close(fig)
print("done")
