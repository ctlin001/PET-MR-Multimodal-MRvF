"""PET SO2 in T1 space for both [15O]O2 sessions -> pet_maps/<S>/so2_gas{1,2}_T1.nii.gz

gas-1 = PMROx_final svo2_equiv (unchanged copy: the label the abstract model used).
gas-2 = lib/pet.py, the same maths/settings/valid-voxel rule (verified against gas-1). Also writes gas-1 re-derived by lib/pet.py
        (so2_gas1_rederived_T1) so the two sessions can be compared like-for-like in QC.
"""
import json
import shutil
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import paths as P
import pet

subs = sys.argv[1:] or P.SUBJECTS
for s in subs:
    out = P.PETMAPS / s; out.mkdir(parents=True, exist_ok=True)
    t1 = P.t1_img(s)
    g1 = out / "so2_gas1_T1.nii.gz"
    if not g1.exists():
        shutil.copy(P.FINAL / s / "maps_T1space/svo2_equiv.nii.gz", g1)
    th = None
    for ses, name in [(1, "so2_gas1_rederived_T1.nii.gz"), (2, "so2_gas2_T1.nii.gz")]:
        f = out / name
        if f.exists():
            continue
        if ses == 2 and not (P.ROOT / "pet_gas2" / s / "gas_2_4d_smooth.nii.gz").exists():
            print(s, "gas-2 prep not available -> skip"); continue
        if th is None:
            th, _ = pet.theta_native(s)
        r = pet.pet_so2_native(s, ses, th)
        o, _ = pet.to_t1(s, r, t1)
        P.save_like(o["so2"], t1, f)
        P.save_like(o["gate"].astype(np.uint8), t1, out / f"gate_gas{ses}_T1.nii.gz", np.uint8)
        (out / f"prov_gas{ses}.json").write_text(json.dumps(r["prov"], indent=2, default=str))
        print(s, f"gas-{ses}", "n finite", int(np.isfinite(o["so2"]).sum()),
              "mean SO2 %.4f" % np.nanmean(o["so2"]))
