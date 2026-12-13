"""
sss_tilt_lib.py -- tilt-restricted superior sagittal sinus (SSS) mask utilities.

Rule implemented (Li et al., MRM 2012;67:808-813): the cylinder approximation used to
turn a field shift into SvO2 is only accurate when the vessel's local axis is within
~30 deg of B0. This module takes a "full" SSS mask (any segmentation recipe) and
restricts it to the sub-region that satisfies that rule, after removing the confluence
of sinuses and transverse-sinus material.

Pure functions only (no notebook globals, no file I/O) so this is unit-testable on a
synthetic phantom -- see code/tests/test_sss_tilt_phantom.py.

World coordinates throughout are RAS mm (nibabel's convention for a NIfTI affine):
  dim 0 = +R (right), dim 1 = +A (anterior), dim 2 = +S (superior).
This lets the confluence/transverse-sinus geometry be expressed directly in anatomy
("drop what is inferior to X", "drop what is >12 mm from the midline") without having
to know which array axis the image happens to be stored along.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

B0_DIR = np.array([0.0, 0.0, 1.0])  # RAS +z = superior = bore axis (no gantry tilt, per task)


def apply_affine(affine, idx):
    """voxel index/indices (..., 3) -> world mm (..., 3)."""
    idx = np.asarray(idx, float)
    return idx @ affine[:3, :3].T + affine[:3, 3]


def voxel_sizes(affine):
    return np.sqrt((np.asarray(affine)[:3, :3] ** 2).sum(axis=0))


def skeletonize_largest(mask):
    """3D skeleton of `mask`, restricted to the skeleton's largest connected
    component (26-connectivity), so a disconnected speckle can't inject a bogus
    short, oddly-angled branch into the tangent fit."""
    from skimage.morphology import skeletonize
    skel = skeletonize(np.asarray(mask, bool))
    if not skel.any():
        return skel
    lab, n = ndimage.label(skel, structure=np.ones((3, 3, 3)))
    if n == 0:
        return skel
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    return lab == sizes.argmax()


def local_theta_deg(pts_world, radius_mm=6.0, min_neighbors=6, b0_dir=B0_DIR):
    """theta (deg, in [0, 90]) at every point in pts_world (N, 3) from a local
    PCA/SVD tangent fit over neighbours within `radius_mm` (Euclidean ball --
    the practical stand-in for an arc-length window, same pattern as
    SBO_pipeline Step 9's local_tangent). Points with too few neighbours, or
    whose neighbourhood is not clearly tube-like (elongated), get theta = nan.
    """
    pts = np.asarray(pts_world, float)
    b0 = np.asarray(b0_dir, float)
    b0 = b0 / np.linalg.norm(b0)
    n = len(pts)
    theta = np.full(n, np.nan)
    if n < min_neighbors:
        return theta
    tree = cKDTree(pts)
    for i, p in enumerate(pts):
        nb_idx = tree.query_ball_point(p, radius_mm)
        if len(nb_idx) < min_neighbors:
            continue
        nb = pts[nb_idx]
        c = nb - nb.mean(0)
        _, sv, vt = np.linalg.svd(c, full_matrices=False)
        if sv[0] < 2 * sv[1]:            # blob, not a tube: tangent unreliable
            continue
        t = vt[0] / np.linalg.norm(vt[0])
        theta[i] = np.degrees(np.arccos(np.clip(abs(float(np.dot(t, b0))), 0.0, 1.0)))
    return theta


def assign_theta_to_voxels(vox_world, skel_world, skel_theta):
    """Nearest-skeleton-point theta (KD-tree, world mm) for every voxel.
    Skeleton points with nan theta are excluded from the tree."""
    ok = np.isfinite(skel_theta)
    if not ok.any():
        return np.full(len(vox_world), np.nan)
    tree = cKDTree(skel_world[ok])
    _, idx = tree.query(np.asarray(vox_world, float))
    return skel_theta[ok][idx]


def remove_confluence_and_transverse(full_mask, affine, candidate_mask,
                                      area_thresh_mm2=45.0, lateral_thresh_mm=12.0):
    """Drop, from `candidate_mask`, whatever sits at/below the most inferior
    axial slice of `full_mask` whose in-plane area exceeds `area_thresh_mm2`
    (the confluence of sinuses ballooning out), and whatever sits more than
    `lateral_thresh_mm` from the full mask's own midline (transverse sinus
    material running laterally). Returns (restricted_mask, info_dict).

    Geometry is evaluated on `full_mask` (the un-filtered segmentation) so the
    cutoff is not biased by whatever the tilt filter has already removed, but
    the cutoff is then applied to `candidate_mask`.
    """
    import nibabel as nib

    full_mask = np.asarray(full_mask, bool)
    candidate_mask = np.asarray(candidate_mask, bool)
    codes = nib.aff2axcodes(affine)
    si_axis = next(i for i, c in enumerate(codes) if c in "SI")
    other_axes = tuple(i for i in range(3) if i != si_axis)
    vox = voxel_sizes(affine)
    in_plane_area_per_vox = float(vox[other_axes[0]] * vox[other_axes[1]])

    full_idx = np.array(np.where(full_mask)).T
    info = {"n_full_voxels": int(full_mask.sum())}
    if full_idx.size == 0:
        return candidate_mask.copy(), {**info, "confluence_cutoff_applied": False,
                                        "lateral_cutoff_applied": False}
    full_world = apply_affine(affine, full_idx)

    # --- confluence cutoff: the sinus balloons out (area > thresh) at the confluence,
    # which sits at the inferior end of the captured mask. Find the most-inferior
    # contiguous run of over-threshold slices and cut at ITS superior edge, so the
    # whole bulge (not just its very bottom tip) is removed.
    si_vals = full_idx[:, si_axis]
    uniq = np.unique(si_vals)
    slice_world_s = []
    slice_area = []
    for k in uniq:
        cnt = int((si_vals == k).sum())
        pt = [0.0, 0.0, 0.0]
        pt[si_axis] = float(k)
        s_world = apply_affine(affine, pt)[2]
        slice_world_s.append(s_world)
        slice_area.append(cnt * in_plane_area_per_vox)
    order = np.argsort(slice_world_s)              # inferior -> superior
    slice_world_s = np.asarray(slice_world_s)[order]
    slice_area = np.asarray(slice_area)[order]

    cutoff_s = None
    over = slice_area > area_thresh_mm2
    if over.any():
        first_run_end = np.argmax(over)             # start of the most-inferior run
        while first_run_end + 1 < len(over) and over[first_run_end + 1]:
            first_run_end += 1
        cutoff_s = float(slice_world_s[first_run_end])   # superior edge of that run

    vox_world_S = full_world[:, 2]
    midline_x = float(np.median(full_world[:, 0]))

    cand_idx = np.array(np.where(candidate_mask)).T
    keep = np.ones(len(cand_idx), bool)
    out = candidate_mask.copy()
    if cand_idx.size:
        cand_world = apply_affine(affine, cand_idx)
        if cutoff_s is not None:
            keep &= cand_world[:, 2] > cutoff_s
        keep &= np.abs(cand_world[:, 0] - midline_x) <= lateral_thresh_mm
        out = np.zeros_like(candidate_mask)
        kept_idx = cand_idx[keep]
        if kept_idx.size:
            out[tuple(kept_idx.T)] = True

    info.update({
        "confluence_cutoff_applied": cutoff_s is not None,
        "confluence_cutoff_world_S_mm": cutoff_s,
        "midline_world_X_mm": midline_x,
        "lateral_thresh_mm": lateral_thresh_mm,
        "area_thresh_mm2": area_thresh_mm2,
        "n_dropped": int(len(cand_idx) - out.sum()) if cand_idx.size else 0,
    })
    return out, info


def keep_components_by_length(mask, affine, min_len_mm=15.0):
    """Keep connected components (26-connectivity) whose world-S extent is
    >= min_len_mm; if none qualify, keep the single longest component.
    Returns (restricted_mask, info_dict)."""
    mask = np.asarray(mask, bool)
    if not mask.any():
        return mask.copy(), {"n_components": 0, "n_kept": 0, "lengths_mm": []}
    lab, n = ndimage.label(mask, structure=np.ones((3, 3, 3)))
    lengths = []
    for k in range(1, n + 1):
        idx = np.array(np.where(lab == k)).T
        w = apply_affine(affine, idx)
        lengths.append(float(w[:, 2].max() - w[:, 2].min()))
    lengths = np.asarray(lengths)
    qualifying = np.where(lengths >= min_len_mm)[0] + 1
    if qualifying.size == 0:
        qualifying = np.array([int(np.argmax(lengths)) + 1])
    out = np.isin(lab, qualifying)
    return out, {"n_components": int(n), "n_kept": int(qualifying.size),
                 "lengths_mm": [round(float(x), 1) for x in lengths]}


def restrict_mask_to_tilt(full_mask, affine, max_tilt_deg=30.0, pca_radius_mm=6.0,
                           area_thresh_mm2=45.0, lateral_thresh_mm=12.0,
                           min_len_mm=15.0):
    """Full pipeline: skeletonize -> per-skeleton-point theta -> nearest-neighbour
    theta per voxel -> theta<=max_tilt_deg -> drop confluence/transverse ->
    keep long-enough components (or the single longest).

    Returns dict with keys:
      mask            final tilt-restricted mask (bool array, same shape as full_mask)
      theta_full      theta (deg) for every voxel of full_mask, nan where unassigned
      skeleton        boolean skeleton (largest component) of full_mask
      info            dict of diagnostics (theta range, lengths, cutoffs, counts)
    """
    full_mask = np.asarray(full_mask, bool)
    info = {"n_full_voxels": int(full_mask.sum())}
    if not full_mask.any():
        return {"mask": full_mask.copy(), "theta_full": np.full(full_mask.shape, np.nan),
                "skeleton": full_mask.copy(), "info": {**info, "reason": "empty full mask"}}

    skel = skeletonize_largest(full_mask)
    skel_idx = np.array(np.where(skel)).T
    info["n_skeleton_voxels"] = int(len(skel_idx))
    if len(skel_idx) < 6:
        return {"mask": np.zeros_like(full_mask), "theta_full": np.full(full_mask.shape, np.nan),
                "skeleton": skel, "info": {**info, "reason": "skeleton too small (<6 voxels) for a tangent fit"}}

    skel_world = apply_affine(affine, skel_idx)
    skel_theta = local_theta_deg(skel_world, radius_mm=pca_radius_mm)
    info["n_skeleton_theta_valid"] = int(np.isfinite(skel_theta).sum())
    if not np.isfinite(skel_theta).any():
        return {"mask": np.zeros_like(full_mask), "theta_full": np.full(full_mask.shape, np.nan),
                "skeleton": skel, "info": {**info, "reason": "no valid local tangent anywhere on the skeleton"}}

    full_idx = np.array(np.where(full_mask)).T
    full_world = apply_affine(affine, full_idx)
    vox_theta = assign_theta_to_voxels(full_world, skel_world, skel_theta)
    theta_full = np.full(full_mask.shape, np.nan)
    theta_full[tuple(full_idx.T)] = vox_theta

    tilt_ok = vox_theta <= max_tilt_deg
    candidate = np.zeros_like(full_mask)
    if tilt_ok.any():
        candidate[tuple(full_idx[tilt_ok].T)] = True
    info["n_voxels_theta_le_max"] = int(tilt_ok.sum())
    if np.isfinite(vox_theta).any():
        info["theta_range_deg_all"] = [round(float(np.nanmin(vox_theta)), 1),
                                        round(float(np.nanmax(vox_theta)), 1)]

    restricted, conf_info = remove_confluence_and_transverse(
        full_mask, affine, candidate, area_thresh_mm2=area_thresh_mm2,
        lateral_thresh_mm=lateral_thresh_mm)
    info.update({f"confluence.{k}": v for k, v in conf_info.items()})

    final, len_info = keep_components_by_length(restricted, affine, min_len_mm=min_len_mm)
    info.update({f"components.{k}": v for k, v in len_info.items()})

    if final.any():
        kept_theta = theta_full[final]
        kept_theta = kept_theta[np.isfinite(kept_theta)]
        if kept_theta.size:
            info["theta_range_deg_kept"] = [round(float(kept_theta.min()), 1),
                                             round(float(kept_theta.max()), 1)]
        vox = voxel_sizes(affine)
        idx = np.array(np.where(final)).T
        w = apply_affine(affine, idx)
        info["kept_length_mm"] = round(float(w[:, 2].max() - w[:, 2].min()), 1)
        info["kept_n_voxels"] = int(final.sum())
    else:
        info["kept_n_voxels"] = 0

    return {"mask": final, "theta_full": theta_full, "skeleton": skel, "info": info}
