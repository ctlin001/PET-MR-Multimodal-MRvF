"""
qsm_dipole_lib.py -- background-field removal (SHARP) + dipole inversion (TKD) for
computing a susceptibility (chi, ppm) map from a total field map (Hz).

Why: the SBO pipeline's "Step 11" orientation-free SvO2 route (Miao et al. 2019) is

    Y = 1 - (chi_vein - chi_ref) / (Dchi_do * Hct)

with NO theta dependence -- dipole inversion has already absorbed the vessel's
orientation into the susceptibility map, unlike the cos^2(theta)-1/3 cylinder-model
route (Li et al. 2012), whose regression-through-origin estimator turned out to be
severely ill-conditioned for at least one subject in this cohort once vessel segments
were restricted to theta<=30 deg (3 points clustered in a narrow geometry-factor
range -> free-intercept diagnostic blew out to -60 Hz, 30x the pipeline's own ~2 Hz
trust threshold). This module exists to make the chi route usable.

Pipeline: total field (Hz) -> ppm -> SHARP background removal -> TKD dipole inversion
-> chi map (ppm). Validated on a synthetic phantom BEFORE touching real data -- see
code/tests/test_qsm_dipole_phantom.py -- same project convention as
code/03_pmrox_pet/sss_tilt_lib.py + code/tests/test_sss_tilt_phantom.py.

Pure functions only (no notebook globals). World/array convention: RAS, B0 along
array axis matching +S (superior), i.e. b0_dir=(0,0,1) by default, consistent with
B0_DIR in SBO_pipeline_tilt30.ipynb (no gantry tilt, per the rest of this project).

Units: "ppm" throughout means SI dimensionless susceptibility * 1e6 (so it is
numerically interchangeable with the DCHI_DO*1e6 convention already used in
SBO_pipeline_tilt30.ipynb's Step 11, e.g. DCHI_DO = 4*pi*0.27e-6 (SI) == 3.39e-6 SI
== 3.39 ppm). Hz -> ppm conversion: ppm = Hz / (GAMMA_HZ_T * B0_T) * 1e6.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

GAMMA_HZ_T = 42.577478e6  # Hz/T, matches SBO_pipeline_tilt30.ipynb's GAMMA_HZ_T
B0_DIR = (0.0, 0.0, 1.0)  # RAS +z = superior = bore axis, matches SBO_pipeline_tilt30.ipynb


def hz_to_ppm(field_hz, B0_T):
    return np.asarray(field_hz, float) / (GAMMA_HZ_T * B0_T) * 1e6


def _smv_kernel_centered(shape, voxel_mm, radius_mm):
    """Ball-shaped spherical-mean-value kernel, full `shape` array, normalized to
    sum 1, with its peak placed at array index (0,0,0) via ifftshift -- so a direct
    FFT multiplication (no extra re-centering) implements circular convolution with
    the kernel centered on every point. This sidesteps any ambiguity about matching
    a separately-derived analytic transfer function to some other convolution
    routine's internal centering convention: the SAME numerically-built kernel is
    used for both the forward SMV filter and the k-space deconvolution correction
    below, so the two steps are self-consistent by construction."""
    voxel_mm = np.asarray(voxel_mm, float)
    coords = [(np.arange(n) - n // 2) * voxel_mm[i] for i, n in enumerate(shape)]
    Z = np.meshgrid(*coords, indexing="ij")
    r = np.sqrt(sum(c ** 2 for c in Z))
    ball = (r <= radius_mm).astype(np.float64)
    s = ball.sum()
    if s == 0:
        raise ValueError(f"radius_mm={radius_mm} too small for voxel size {voxel_mm} "
                          "-- empty SMV ball kernel")
    ball /= s
    return np.fft.ifftshift(ball)


def _erosion_structure(voxel_mm, radius_mm):
    """Ellipsoidal (mm-isotropic) structuring element matching the SMV ball's
    support, for eroding the brain mask by exactly the kernel's reach."""
    voxel_mm = np.asarray(voxel_mm, float)
    half = np.maximum(1, np.round(radius_mm / voxel_mm).astype(int))
    shape = 2 * half + 1
    coords = [(np.arange(n) - n // 2) * voxel_mm[i] for i, n in enumerate(shape)]
    Z = np.meshgrid(*coords, indexing="ij")
    r = np.sqrt(sum(c ** 2 for c in Z))
    return r <= radius_mm


def sharp_background_removal(field_ppm, brain_mask, voxel_mm, radius_mm=5.0, kspace_thresh=0.05):
    """SHARP (Schweser et al., MRM 2011): remove the harmonic background field by
    subtracting its spherical mean (SMV filtering), then deconvolve the SMV kernel's
    own low-pass attenuation of the true local field via truncated k-space division.

    Returns (local_field_ppm, eroded_mask): local_field_ppm is NaN outside
    eroded_mask (the region far enough inside brain_mask that the SMV kernel never
    needed voxels outside it).
    """
    field_ppm = np.asarray(field_ppm, float)
    brain_mask = np.asarray(brain_mask, bool)
    voxel_mm = np.asarray(voxel_mm, float)
    shape = field_ppm.shape

    kernel = _smv_kernel_centered(shape, voxel_mm, radius_mm)
    Kk = np.fft.fftn(kernel)
    imag_frac = float(np.abs(Kk.imag).max() / (np.abs(Kk.real).max() + 1e-30))
    assert imag_frac < 1e-6, (
        f"SMV kernel FFT is not real (max|imag|/max|real|={imag_frac:.2e}) -- "
        "kernel is not properly centered at index (0,0,0)")
    Kk = Kk.real

    struct = _erosion_structure(voxel_mm, radius_mm)
    eroded = ndimage.binary_erosion(brain_mask, structure=struct)

    field_in = np.where(brain_mask, field_ppm, 0.0)
    field_filtered = np.fft.ifftn(np.fft.fftn(field_in) * Kk).real
    local_raw = field_in - field_filtered  # background-suppressed, but SMV-lowpassed

    denom = 1.0 - Kk
    reg = denom.copy()
    small = np.abs(denom) < kspace_thresh
    reg[small] = np.where(denom[small] >= 0, kspace_thresh, -kspace_thresh)

    local_corrected = np.fft.ifftn(np.fft.fftn(local_raw) / reg).real
    local_corrected = np.where(eroded, local_corrected, np.nan)

    print(f"SHARP: brain {int(brain_mask.sum()):,} vox -> eroded interior "
          f"{int(eroded.sum()):,} vox (radius {radius_mm:g} mm, kernel support "
          f"{int(struct.sum())} vox)")
    print(f"SHARP: k-space deconvolution thresholded at {int(small.sum()):,}/{denom.size:,} "
          f"voxels ({100 * small.sum() / denom.size:.1f}%) where |1-K(k)| < {kspace_thresh:g}")
    return local_corrected, eroded


def dipole_kernel_kspace(shape, voxel_mm, b0_dir=B0_DIR):
    """Unit dipole kernel D(k) = 1/3 - (k_hat . b0_dir)^2, D(0)=0. Direction-only
    (ratio of k-components), so it is independent of whether fftfreq's 1/length
    convention or an angular-frequency convention is used -- no 2*pi ambiguity."""
    voxel_mm = np.asarray(voxel_mm, float)
    b0 = np.asarray(b0_dir, float)
    b0 = b0 / np.linalg.norm(b0)
    freqs = [np.fft.fftfreq(n, d=voxel_mm[i]) for i, n in enumerate(shape)]
    KX, KY, KZ = np.meshgrid(*freqs, indexing="ij")
    k2 = KX ** 2 + KY ** 2 + KZ ** 2
    kb = KX * b0[0] + KY * b0[1] + KZ * b0[2]
    with np.errstate(divide="ignore", invalid="ignore"):
        D = 1.0 / 3.0 - (kb ** 2) / k2
    D[k2 == 0] = 0.0
    return D


def forward_field_from_chi(chi_ppm, voxel_mm, b0_dir=B0_DIR):
    """Forward dipole convolution: local field (ppm) produced by a susceptibility
    distribution chi_ppm (ppm), via the same dipole_kernel_kspace used for
    inversion -- used by the phantom test for a self-consistent forward model."""
    chi_ppm = np.asarray(chi_ppm, float)
    D = dipole_kernel_kspace(chi_ppm.shape, voxel_mm, b0_dir)
    return np.fft.ifftn(np.fft.fftn(chi_ppm) * D).real


def tkd_inversion(local_field_ppm, voxel_mm, b0_dir=B0_DIR, kspace_thresh=0.19):
    """Thresholded k-space division (Shmueli et al., MRM 2009). NaN voxels in
    local_field_ppm are treated as 0 for the FFT (their output is meaningless and
    should be masked by the caller using the same mask SHARP returned)."""
    local_field_ppm = np.asarray(local_field_ppm, float)
    field = np.where(np.isfinite(local_field_ppm), local_field_ppm, 0.0)

    D = dipole_kernel_kspace(field.shape, voxel_mm, b0_dir)
    Dinv = np.zeros_like(D)
    small = np.abs(D) < kspace_thresh
    Dinv[~small] = 1.0 / D[~small]
    Dinv[small] = np.where(D[small] >= 0, 1.0, -1.0) / kspace_thresh

    chi = np.fft.ifftn(np.fft.fftn(field) * Dinv).real
    print(f"TKD: {int(small.sum()):,}/{D.size:,} k-space voxels "
          f"({100 * small.sum() / D.size:.1f}%) thresholded at |D(k)| < {kspace_thresh:g}")
    return chi


def _poly_design_matrix(coords_mm, order=2):
    """coords_mm: (N,3) array of (x,y,z) in mm. Returns (N, n_terms) design matrix
    for a full polynomial of the given order (order=2 -> 1,x,y,z,x2,y2,z2,xy,xz,yz)."""
    x, y, z = coords_mm[:, 0], coords_mm[:, 1], coords_mm[:, 2]
    terms = [np.ones_like(x)]
    if order >= 1:
        terms += [x, y, z]
    if order >= 2:
        terms += [x * x, y * y, z * z, x * y, x * z, y * z]
    if order >= 3:
        raise NotImplementedError("poly order > 2 not needed/implemented here")
    return np.stack(terms, axis=1)


def local_background_poly_removal(field_ppm, ref_mask, valid_mask, coords_mm, poly_order=2):
    """Fit and subtract a low-order polynomial background using ONLY ref_mask voxels,
    then evaluate/subtract it everywhere in valid_mask. Unlike SHARP (which needs an
    eroded-by-kernel-radius *interior* margin of brain tissue all around each point),
    this needs no margin at all -- only that ref_mask has enough voxels for a stable
    fit. This matters for a vessel with ~0 mm of brain-tissue margin on one side (e.g.
    the superior sagittal sinus sits directly under the skull/dura: whole-brain SHARP
    erosion removes it from its own output entirely -- verified on real subject data).

    field_ppm, ref_mask, valid_mask: flat 1D arrays (already indexed/cropped by the
    caller to whatever box or mask is in play). coords_mm: (N,3) matching them.
    Returns local_field_ppm (same shape as field_ppm, NaN outside valid_mask).
    """
    field_ppm = np.asarray(field_ppm, float)
    A_ref = _poly_design_matrix(coords_mm[ref_mask], poly_order)
    b_ref = field_ppm[ref_mask]
    coeffs, *_ = np.linalg.lstsq(A_ref, b_ref, rcond=None)
    resid = b_ref - A_ref @ coeffs
    print(f"local background poly (order {poly_order}): fit on {ref_mask.sum():,} ref voxels, "
          f"residual RMS {np.sqrt(np.mean(resid ** 2)):.4f} ppm "
          f"(signal RMS {np.sqrt(np.mean(b_ref ** 2)):.4f} ppm)")

    A_all = _poly_design_matrix(coords_mm, poly_order)
    bg_all = A_all @ coeffs
    local = field_ppm - bg_all
    out = np.full_like(field_ppm, np.nan)
    out[valid_mask] = local[valid_mask]
    return out


def local_chi_vein_ref(field_hz_path, sinus_mask_path, B0_T=3.0, box_pad_mm=25.0,
                        shell_in_mm=3.0, shell_out_mm=7.0, poly_order=2,
                        vessel_erode_iters=1, tkd_thresh=0.19, pad_frac=0.5,
                        phase_sign=1.0, exclusion_mask_path=None):
    """Local alternative to estimate_chi_map(), for a vessel with no interior-tissue
    margin available for whole-brain SHARP (verified case: the superior sagittal
    sinus -- median distance from the brain mask's own edge is 0 mm on real subject
    data, so SHARP's erosion removes every sinus voxel from its own valid-output
    region). Crops a small box around the vessel, removes background via a local
    low-order polynomial fit to the vessel's own local reference shell (same
    3-7 mm-ish annulus already used by this project's field-map/regression SvO2
    route), zero-pads, then TKD-inverts just the box. No brain mask is used at all:
    qsm_totalfield_Hz.nii.gz is only NaN over true background air (see SBO_pipeline_
    tilt30.ipynb cell computing `bg = mag.sum(axis=-1) < 1e-6`), so skull/dura/CSF
    voxels right up to the vessel already carry a usable field value.

    phase_sign: qsm_totalfield_Hz.nii.gz stores the RAW total field as exported (GE's
    real/imaginary phase sign convention is ambiguous and must be resolved per
    subject -- see SBO_pipeline_tilt30.ipynb Step 7/9, which determines it from a
    dipole-pattern sign test and/or the regression slope sign and saves it as
    "phase_sign_applied" in SvO2_CMRO2_WB_<id>.json). Pass that subject's resolved
    sign here (+1 or -1); getting it wrong flips chi_v-chi_ref and silently produces
    SvO2 > 1 (found during real-data validation: applying
    the already-resolved sign fixed it).

    exclusion_mask_path: the mask used ONLY to carve out the shell/background-exclusion
    zone (distance transform), separate from sinus_mask_path (which defines the vessel
    voxels chi_v is measured over). Default None means "same as sinus_mask_path" --
    correct when sinus_mask_path already covers the WHOLE physical vessel. When
    sinus_mask_path is instead just one SEGMENT (a sliding-window subset) of a longer
    vessel, exclusion_mask_path MUST be set to the full vessel mask: a segment has two
    artificial "cut ends" where the real vessel continues just past the window
    boundary, and without this, the reference shell there picks up genuine
    intravascular (paramagnetic) voxels from the rest of the SAME vessel instead of
    tissue -- found during matched-segment validation on real data, where omitting
    this gave chi_ref pulled up toward chi_v (even flipping the sign of chi_v-chi_ref,
    producing an impossible SvO2 > 1).

    Returns a dict: chi_v, chi_ref (ppm, median), n_vessel, n_ref, chi_map (the local
    box, NaN outside the box's valid region), box_slices (into the original volume),
    affine.
    """
    import nibabel as nib
    from scipy import ndimage

    field_img = nib.load(str(field_hz_path))
    field_hz_full = np.asarray(field_img.dataobj, float)
    affine = field_img.affine
    voxel_mm = np.sqrt((affine[:3, :3] ** 2).sum(axis=0))

    sinus_full = np.asarray(nib.load(str(sinus_mask_path)).dataobj) > 0
    assert sinus_full.shape == field_hz_full.shape, (
        f"sinus mask shape {sinus_full.shape} != field shape {field_hz_full.shape}")
    assert sinus_full.sum() > 0, "empty sinus mask"

    if exclusion_mask_path is not None:
        excl_full = np.asarray(nib.load(str(exclusion_mask_path)).dataobj) > 0
        assert excl_full.shape == field_hz_full.shape, (
            f"exclusion mask shape {excl_full.shape} != field shape {field_hz_full.shape}")
        assert np.all(sinus_full <= excl_full), (
            "sinus_mask_path has voxels outside exclusion_mask_path -- the exclusion "
            "mask must be a superset (e.g. the full vessel) of the measured segment")
    else:
        excl_full = sinus_full

    pad_vox = np.ceil(box_pad_mm / voxel_mm).astype(int)
    idx = np.array(np.where(sinus_full))
    lo = np.maximum(idx.min(axis=1) - pad_vox, 0)
    hi = np.minimum(idx.max(axis=1) + pad_vox + 1, np.array(field_hz_full.shape))
    box = tuple(slice(l, h) for l, h in zip(lo, hi))

    field_hz = phase_sign * field_hz_full[box]
    sinus = sinus_full[box]
    excl = excl_full[box]
    field_ppm = hz_to_ppm(field_hz, B0_T)
    valid = np.isfinite(field_ppm)  # true-air voxels are NaN; everything else usable

    vessel_dilated = ndimage.binary_dilation(excl, np.ones((3, 3, 3)), iterations=1)
    dist_mm = ndimage.distance_transform_edt(~vessel_dilated, sampling=voxel_mm)
    shell = (dist_mm >= shell_in_mm) & (dist_mm <= shell_out_mm) & valid
    n_ref_avail = int(shell.sum())
    n_terms = 10 if poly_order >= 2 else 4
    assert n_ref_avail >= 3 * n_terms, (
        f"only {n_ref_avail} reference-shell voxels for a {n_terms}-term polynomial fit "
        f"-- box_pad_mm={box_pad_mm} too small, or sinus mask too close to the box edge")

    shape = field_ppm.shape
    coords = np.stack(np.meshgrid(
        *[(np.arange(n) - n / 2) * voxel_mm[i] for i, n in enumerate(shape)],
        indexing="ij"), axis=-1).reshape(-1, 3)
    local_ppm = local_background_poly_removal(
        field_ppm.ravel(), shell.ravel(), valid.ravel(), coords, poly_order
    ).reshape(shape)

    pad = tuple(int(round(n * pad_frac)) for n in shape)
    padded = np.pad(np.where(np.isfinite(local_ppm), local_ppm, 0.0), [(p, p) for p in pad])
    chi_padded = tkd_inversion(padded, voxel_mm, kspace_thresh=tkd_thresh)
    sl = tuple(slice(p, p + n) for p, n in zip(pad, shape))
    chi_box = chi_padded[sl]
    chi_box = np.where(np.isfinite(local_ppm), chi_box, np.nan)

    vessel_e = ndimage.binary_erosion(sinus, np.ones((3, 3, 3)), iterations=vessel_erode_iters)
    if vessel_e.sum() < 20:
        vessel_e = sinus.copy()
    v_vals = chi_box[vessel_e]
    v_vals = v_vals[np.isfinite(v_vals)]
    r_vals = chi_box[shell]
    r_vals = r_vals[np.isfinite(r_vals)]
    lo_p, hi_p = np.percentile(r_vals, [10, 90])
    r_trim = r_vals[(r_vals >= lo_p) & (r_vals <= hi_p)]

    chi_v = float(np.median(v_vals))
    chi_ref = float(np.median(r_trim))
    print(f"local chi route: box {shape}, vessel {int(vessel_e.sum())} vox (n_finite={v_vals.size}), "
          f"shell {n_ref_avail} vox (n_trim={r_trim.size})")
    print(f"chi_v={chi_v:+.4f} ppm, chi_ref={chi_ref:+.4f} ppm, delta={chi_v - chi_ref:+.4f} ppm")

    return dict(chi_v=chi_v, chi_ref=chi_ref, n_vessel=int(v_vals.size), n_ref=int(r_trim.size),
                chi_map=chi_box, box_slices=box, affine=affine)


def estimate_chi_map(field_Hz_path, brainmask_path, B0_T=3.0,
                      sharp_radius_mm=5.0, sharp_thresh=0.05, tkd_thresh=0.19,
                      b0_dir=B0_DIR, out_chi_ppm=None, phase_sign=1.0):
    """Convenience wrapper for real subject data: load the total field (Hz) and
    brain mask NIfTIs, run SHARP then TKD, return (chi_ppm, affine, eroded_mask).
    Not exercised by the phantom test (no real data is touched by this module's own
    tests) -- intended for a later, separate per-subject integration step.

    phase_sign: see local_chi_vein_ref's docstring -- pass the subject's already-
    resolved sign ("phase_sign_applied" in SvO2_CMRO2_WB_<id>.json), not left at the
    default +1, or chi comes out negated."""
    import nibabel as nib

    field_img = nib.load(str(field_Hz_path))
    field_hz = phase_sign * np.asarray(field_img.dataobj, float)
    affine = field_img.affine
    voxel_mm = np.sqrt((affine[:3, :3] ** 2).sum(axis=0))

    mask_img = nib.load(str(brainmask_path))
    brain_mask = np.asarray(mask_img.dataobj) > 0
    assert brain_mask.shape == field_hz.shape, (
        f"brain mask shape {brain_mask.shape} != field shape {field_hz.shape}")

    field_ppm = hz_to_ppm(field_hz, B0_T)
    local_ppm, eroded = sharp_background_removal(
        field_ppm, brain_mask, voxel_mm, radius_mm=sharp_radius_mm, kspace_thresh=sharp_thresh)
    chi_ppm = tkd_inversion(local_ppm, voxel_mm, b0_dir=b0_dir, kspace_thresh=tkd_thresh)
    chi_ppm = np.where(eroded, chi_ppm, np.nan)

    if out_chi_ppm is not None:
        nib.save(nib.Nifti1Image(chi_ppm.astype(np.float32), affine), str(out_chi_ppm))
        print(f"wrote {out_chi_ppm}")

    return chi_ppm, affine, eroded
