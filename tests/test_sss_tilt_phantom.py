"""
test_sss_tilt_phantom.py -- synthetic-phantom test of the tilt-restricted SSS mask
Run BEFORE the new mask code touches real subject data.

Phantom: an arc-shaped tube in the mid-sagittal plane, horizontal at the "vertex"
(theta ~ 90 deg) curving to vertical "posteriorly" (theta -> 0 deg), running through
RAS +z as it curves down -- i.e. mimicking the SSS running along the top of the head
and curving down posteriorly toward the confluence of sinuses. A transverse-sinus
distractor (a short tube running laterally, off the midline, near the inferior end)
is attached near the curve's inferior end.

Checks:
  * the kept (theta <= 30 deg) part excludes the horizontal vertex;
  * the transverse-sinus distractor is excluded;
  * kept theta matches the analytic tangent angle of the arc to within +/- 3 deg.

Run with the "mrf" venv:
  python test_sss_tilt_phantom.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "03_pmrox_pet"))
from sss_tilt_lib import restrict_mask_to_tilt  # noqa: E402

# ------------------------------------------------------------------ phantom geometry
# World-mm grid, 1 mm isotropic, RAS. Shape chosen generously so the arc + distractor
# both fit with margin.
SHAPE = (140, 140, 140)
AFFINE = np.eye(4)
AFFINE[:3, 3] = [-70.0, -70.0, -70.0]          # centre the grid on world (0,0,0)

CENTER_XY = np.array([0.0, 30.0])              # (x=R, y=A) of the arc's circle centre
RADIUS = 60.0                                   # mm
# Quarter circle: phi=0 -> straight up from centre (vertex, horizontal tube, theta~90),
# phi=90deg -> straight back/down from centre (posterior/inferior, vertical tube, theta~0).
PHI = np.deg2rad(np.linspace(0.0, 90.0, 400))
EXTENSION_LEN_MM = 20.0   # straight vertical run appended past phi=90, before the confluence
CONFLUENCE_RADIUS_MM = 5.0     # flared-cylinder radius (area = pi*5^2 = 78.5 mm^2 > 45 threshold)
CONFLUENCE_HALFHEIGHT_MM = 3.0  # flat-capped, so there is no tapering edge to leak through

TUBE_RADIUS_VOX = 1.6   # voxels


def world_to_vox(world_xyz):
    inv = np.linalg.inv(AFFINE)
    return (world_xyz - AFFINE[:3, 3]) @ np.linalg.inv(AFFINE[:3, :3]).T


def make_phantom():
    full = np.zeros(SHAPE, bool)
    centerline_world = []
    tangent_theta_deg = []

    for phi in PHI:
        # y = anterior-posterior (arc runs anterior at the vertex, posterior at the tip,
        # mimicking the SSS running A->P then curving down); z = superior-inferior.
        y = CENTER_XY[1] - RADIUS * np.sin(phi)
        z = RADIUS * np.cos(phi) - RADIUS + 55.0   # keep the whole arc at z > 0-ish
        x = 0.0
        centerline_world.append([x, y, z])
        # tangent direction d(y,z)/dphi = (-R cos(phi), -R sin(phi)); theta vs +z axis
        ty, tz = -np.cos(phi), -np.sin(phi)
        theta = np.degrees(np.arccos(min(1.0, abs(tz) / np.hypot(ty, tz))))
        tangent_theta_deg.append(theta)
    # straight vertical extension past the arc's end (theta stays 0): a buffer of
    # normal-caliber "healthy sinus" between the curve and the confluence bulge,
    # so the two cannot be confused with each other.
    last = centerline_world[-1]
    ext_z = last[2] - np.linspace(0.0, EXTENSION_LEN_MM, 60)[1:]
    for z in ext_z:
        centerline_world.append([last[0], last[1], z])
        tangent_theta_deg.append(0.0)

    centerline_world = np.asarray(centerline_world)
    tangent_theta_deg = np.asarray(tangent_theta_deg)
    confluence_center_world = np.array([last[0], last[1], ext_z[-1]])

    # rasterize a tube of TUBE_RADIUS_VOX around the centerline: stamp a small ball
    # at each centerline point (fast enough for a ~460-point curve on a 140^3 grid).
    cl_vox = world_to_vox(centerline_world)
    for p in cl_vox:
        rr = np.round(p).astype(int)
        lo = np.clip(rr - 2, 0, np.array(SHAPE) - 1)
        hi = np.clip(rr + 2, 0, np.array(SHAPE) - 1)
        sl = tuple(slice(lo[k], hi[k] + 1) for k in range(3))
        sub_idx = np.array(np.where(np.ones(tuple(hi[k] - lo[k] + 1 for k in range(3)), bool))).T
        sub_world_vox = sub_idx + lo
        d = np.linalg.norm(sub_world_vox - p, axis=1)
        keep = d <= TUBE_RADIUS_VOX
        pts = sub_world_vox[keep].astype(int)
        full[pts[:, 0], pts[:, 1], pts[:, 2]] = True

    # Confluence bulge at the end of the straight extension: a flat-capped cylinder
    # (not a sphere -- a sphere tapers to zero radius at its poles, which would leave
    # a thin, sub-threshold sliver for the area test to "miss") whose cross-sectional
    # area exceeds the 45 mm^2 threshold over its whole height, well separated (by
    # EXTENSION_LEN_MM) from the near-vertical "healthy" part of the sinus.
    # AFFINE is identity (+translation): array axis k == world axis k (0=R, 1=A, 2=S).
    # Cylinder axis is world Y (A, array axis 1); radius is in the world X-Z (array 0-2) plane.
    tip_vox = world_to_vox(confluence_center_world[None, :])[0]
    a0, a1, a2 = np.mgrid[0:SHAPE[0], 0:SHAPE[1], 0:SHAPE[2]]
    r_axial = np.sqrt((a0 - tip_vox[0]) ** 2 + (a2 - tip_vox[2]) ** 2)
    in_height = np.abs(a1 - tip_vox[1]) <= CONFLUENCE_HALFHEIGHT_MM
    full |= in_height & (r_axial <= CONFLUENCE_RADIUS_MM)

    # Transverse-sinus distractor: a short tube running laterally (along world X) at the
    # confluence's level, off the midline.
    lat = np.linspace(0.0, 40.0, 80)
    for lx in lat:
        for sign in (+1, -1):
            p_world = np.array([sign * lx, confluence_center_world[1], confluence_center_world[2]])
            p_vox = world_to_vox(p_world[None, :])[0]
            rr = np.round(p_vox).astype(int)
            lo = np.clip(rr - 1, 0, np.array(SHAPE) - 1)
            hi = np.clip(rr + 1, 0, np.array(SHAPE) - 1)
            sl = tuple(slice(lo[k], hi[k] + 1) for k in range(3))
            full[sl] = True

    return full, centerline_world, tangent_theta_deg, confluence_center_world


def theta_at_nearest_centerline_point(world_pts, centerline_world, tangent_theta_deg):
    from scipy.spatial import cKDTree
    tree = cKDTree(centerline_world)
    _, idx = tree.query(world_pts)
    return tangent_theta_deg[idx]


def main():
    full, centerline_world, tangent_theta_deg, confluence_center_world = make_phantom()
    print(f"phantom full mask: {full.sum()} voxels")
    assert full.sum() > 500, "phantom too small -- check rasterization"

    out = restrict_mask_to_tilt(full, AFFINE, max_tilt_deg=30.0, pca_radius_mm=6.0,
                                 area_thresh_mm2=45.0, lateral_thresh_mm=12.0, min_len_mm=15.0)
    kept = out["mask"]
    info = out["info"]
    print("info:", {k: v for k, v in info.items() if not isinstance(v, list) or len(v) < 10})
    n_kept = int(kept.sum())
    print(f"kept voxels: {n_kept} / {full.sum()}")
    assert n_kept > 0, "nothing survived the tilt restriction -- phantom or code is broken"

    kept_idx = np.array(np.where(kept)).T
    kept_world = kept_idx @ AFFINE[:3, :3].T + AFFINE[:3, 3]

    # --- vertex (theta ~ 90 deg, near phi=0, near the top of the arc) must be excluded
    vertex_world = centerline_world[0]
    d_vertex = np.linalg.norm(kept_world - vertex_world, axis=1)
    assert d_vertex.min() > 8.0, (
        f"kept mask reaches within {d_vertex.min():.1f} mm of the horizontal vertex -- "
        "theta restriction is not excluding the near-horizontal part")
    print(f"PASS: nearest kept voxel to the vertex is {d_vertex.min():.1f} mm away")

    # --- transverse-sinus distractor (runs laterally at the confluence's level) must be excluded
    near_confluence_y = np.abs(kept_world[:, 1] - confluence_center_world[1]) < 10.0
    lateral_leak = kept_world[near_confluence_y]
    max_abs_x = float(np.abs(lateral_leak[:, 0]).max()) if len(lateral_leak) else 0.0
    assert max_abs_x <= 12.0 + 1e-6, (
        f"kept mask extends {max_abs_x:.1f} mm laterally near the confluence -- "
        "transverse-sinus distractor was not excluded")
    print(f"PASS: max lateral extent near the confluence is {max_abs_x:.1f} mm (<= 12 mm)")

    # --- confluence bulge (the flat-capped cylinder at the end of the extension) must be
    # excluded entirely: every kept voxel must sit strictly superior to its top face.
    conf_top_s = confluence_center_world[2] + CONFLUENCE_HALFHEIGHT_MM
    min_kept_s_near_bulge = kept_world[:, 2].min()
    assert min_kept_s_near_bulge > conf_top_s - 1e-6, (
        f"kept mask reaches down to S={min_kept_s_near_bulge:.1f} mm, below the confluence "
        f"cylinder's top face at S={conf_top_s:.1f} mm -- confluence was not fully excluded")
    print(f"PASS: lowest kept voxel is at S={min_kept_s_near_bulge:.1f} mm, above the confluence "
          f"cylinder's top face (S={conf_top_s:.1f} mm)")

    # --- theta of kept voxels matches the analytic tangent angle within +/- 3 deg
    theta_full = out["theta_full"]
    kept_theta = theta_full[tuple(kept_idx.T)]
    analytic_theta = theta_at_nearest_centerline_point(kept_world, centerline_world, tangent_theta_deg)
    valid = np.isfinite(kept_theta)
    err = np.abs(kept_theta[valid] - analytic_theta[valid])
    print(f"theta error vs analytic tangent: mean {err.mean():.2f} deg, "
          f"p95 {np.percentile(err, 95):.2f} deg, max {err.max():.2f} deg "
          f"(n={valid.sum()}/{len(valid)})")
    assert np.percentile(err, 95) <= 3.0, (
        f"95th-percentile theta error {np.percentile(err, 95):.2f} deg exceeds the +/-3 deg tolerance")
    assert kept_theta[valid].max() <= 30.0 + 1e-6, "a kept voxel has theta > 30 deg"
    print("PASS: kept theta matches the analytic tangent within +/-3 deg, all <= 30 deg")

    print("\nALL PHANTOM TESTS PASSED")


if __name__ == "__main__":
    main()
