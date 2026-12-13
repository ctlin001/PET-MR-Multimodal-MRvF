"""A2: leave-one-subject-out MRvF predictions (+ LOSO baselines).

Folds (abstract hyperparameters, never retuned: lambda 1.5, mu 0.05, 800 steps, seed 0, same G0):
  gas1lab        : held-out s in all 9; train on the other 8 with gas-1 PET labels   (primary; A4, A7-A10)
  gas2lab        : held-out s in the 8 two-session subjects; train on the other 7 with gas-2 labels (A6)
  gas1lab_7      : same 8 folds and same 7 training subjects as gas2lab, gas-1 labels (A6: like-for-like
                   comparison, so the label swap is the ONLY difference between the two models)
  baselines      : shift (G0 + c) and linear (a + b G0), fitted on each gas1lab fold's training voxels
Every model also predicts the session-2 GESFIDE of the held-out subject (A5).

Outputs: predictions/<S>/*.nii.gz (T1 space, SO2 fraction), predictions/<S>/gesfide_grid/*.nii.gz,
         results/A2_loso/{folds.csv, timing.csv, ...}
"""
import json
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import paths as P
import mrvf as M

OUT = P.res_dir("A2_loso")
R = P.CFG["refinement"]
inp = pd.read_csv(P.CODE / "invivo_refine_v2/invivo_inputs.csv", dtype={"Unnamed: 0": str}).set_index("subject")
ALL = P.CFG["analysis_sets"]["loso_all"]
TWO = P.CFG["analysis_sets"]["gas2_label_training"]

# ------------------------------------------------------------------ load
t0 = time.time()
prim, ses2 = {}, {}
for s in ALL:
    labs = {"gas1": P.PETMAPS / s / "so2_gas1_T1.nii.gz", "gas2": P.PETMAPS / s / "so2_gas2_T1.nii.gz"}
    gprim = inp.loc[s, "gesfide"]                      # the GESFIDE the abstract model used
    prim[s] = M.load_subject(s, gprim, labs)
    g2 = P.CFG["gesfide"][s]["s2"]
    if g2 and g2 != gprim and s in P.CFG["analysis_sets"]["test_retest_mrvf"]:
        ses2[s] = M.load_subject(s, g2, labs)
print(f"loaded {len(prim)} + {len(ses2)} session-2 in {time.time()-t0:.0f}s")
for s in ALL:
    assert "gas1" in prim[s]["labels"], s
    if s in TWO:
        assert "gas2" in prim[s]["labels"], f"{s}: gas-2 map missing -- run scripts/pet_maps.py"
C = M.Cohort(prim)
C2 = M.Cohort(ses2) if ses2 else None

# ------------------------------------------------------------------ helpers
def save_maps(s, model_name, so2_prim, so2_s2=None, extra=None):
    t1 = P.t1_img(s); d = P.PRED / s; g = d / "gesfide_grid"; g.mkdir(parents=True, exist_ok=True)
    for key, D, v in [("", prim[s], so2_prim), ("_ses2", ses2.get(s), so2_s2)]:
        if v is None or D is None:
            continue
        P.save_like(M.to_t1_nn(D, v, t1), t1, d / f"{model_name}_so2{key}.nii.gz")
        vol = np.full(D["shape"], np.nan, np.float32); vol[tuple(D["ijk"].T)] = v
        nib.save(nib.Nifti1Image(vol, D["affine"]), str(g / f"{model_name}_so2{key}.nii.gz"))
    for pname, v in (extra or {}).items():
        D = prim[s]; vol = np.full(D["shape"], np.nan, np.float32); vol[tuple(D["ijk"].T)] = v
        nib.save(nib.Nifti1Image(vol, D["affine"]), str(g / f"{model_name}_{pname}.nii.gz"))


def predict(net, s):
    a, b = C.starts[s]
    p = M.predict_phys(net, C.X[a:b])
    p2 = None
    if C2 is not None and s in C2.starts:
        a2, b2 = C2.starts[s]; p2 = M.predict_phys(net, C2.X[a2:b2])[:, M.I_SO2]
    return p, p2


# ------------------------------------------------------------------ G0 + PET on the GESFIDE grid
for s in ALL:
    a, b = C.starts[s]
    g0 = M.to_phys(C.TH0[a:b].cpu().numpy())
    g02 = None
    if C2 is not None and s in C2.starts:
        a2, b2 = C2.starts[s]; g02 = M.to_phys(C2.TH0[a2:b2].cpu().numpy())[:, M.I_SO2]
    save_maps(s, "g0", g0[:, M.I_SO2], g02,
              extra={p: g0[:, i] * M.DISP[p] for i, p in enumerate(M.PNAMES) if p != "SO2"})
    for lab, L in prim[s]["labels"].items():          # PET labels as the network saw them (QC only)
        D = prim[s]; vol = np.full(D["shape"], np.nan, np.float32); vol[tuple(D["ijk"].T)] = L["so2"]
        nib.save(nib.Nifti1Image(vol, D["affine"]), str(P.PRED / s / "gesfide_grid" / f"pet_{lab}_label.nii.gz"))
    P.save_like(np.isfinite(M.to_t1_nn(prim[s], np.ones(b - a, np.float32), P.t1_img(s))), P.t1_img(s),
                P.PRED / s / "gesfide_coverage_T1.nii.gz", np.uint8)
    if s in ses2:
        n2 = C2.starts[s][1] - C2.starts[s][0]
        P.save_like(np.isfinite(M.to_t1_nn(ses2[s], np.ones(n2, np.float32), P.t1_img(s))), P.t1_img(s),
                    P.PRED / s / "gesfide_coverage_ses2_T1.nii.gz", np.uint8)

# ------------------------------------------------------------------ folds
folds, timing = [], []
plans = [("gas1lab", "gas1", ALL, ALL), ("gas2lab", "gas2", TWO, TWO), ("gas1lab_7", "gas1", TWO, TWO)]
for name, label, held_set, train_pool in plans:
    for s in held_set:
        train = [x for x in train_pool if x != s]
        assert s not in train
        t = time.time()
        G, info = M.train_fold(C, train, label, R["lambda"], R["mu"], R["steps"], R["seed"])
        p, p2 = predict(G, s)
        save_maps(s, f"refined_{name}", p[:, M.I_SO2], p2,
                  extra={pn: p[:, i] * M.DISP[pn] for i, pn in enumerate(M.PNAMES) if pn != "SO2"} if name == "gas1lab" else None)
        secs = time.time() - t
        folds.append(dict(model=name, label=label, held_out=s, n_train=len(train), train=" ".join(P.SHORT[x] for x in train),
                          held_out_in_train=s in train, n_train_vox=info["n_train_vox"], secs=round(secs, 1)))
        timing.append(dict(model=name, held_out=P.SHORT[s], train_secs=round(info["secs"], 1), total_secs=round(secs, 1)))
        print(f"{name:10s} held-out {P.SHORT[s]}  {secs:5.0f}s  train={len(train)}")
        if name == "gas1lab":
            # LOSO baselines on the same training subjects / voxels (gas-1 labels, pooled voxels)
            xs, ys = [], []
            for k in train:
                a, b = C.starts[k]; L = prim[k]["labels"]["gas1"]; ok = L["ok"]
                xs.append(M.to_phys(C.TH0[a:b].cpu().numpy())[ok, M.I_SO2]); ys.append(L["so2"][ok].astype(np.float64))
            x, y = np.concatenate(xs), np.concatenate(ys)
            c = float(np.mean(y - x)); bb, aa = np.polyfit(x, y, 1)
            a_, b_ = C.starts[s]; g0s = M.to_phys(C.TH0[a_:b_].cpu().numpy())[:, M.I_SO2]
            g02 = None
            if C2 is not None and s in C2.starts:
                a2, b2 = C2.starts[s]; g02 = M.to_phys(C2.TH0[a2:b2].cpu().numpy())[:, M.I_SO2]
            save_maps(s, "shift", g0s + c, None if g02 is None else g02 + c)
            save_maps(s, "linear", aa + bb * g0s, None if g02 is None else aa + bb * g02)
            folds.append(dict(model="baselines", label="gas1", held_out=s, n_train=len(train),
                              train=" ".join(P.SHORT[x] for x in train), held_out_in_train=False,
                              shift_c=c, linear_a=aa, linear_b=bb, n_train_vox=len(x)))
        del G; torch.cuda.empty_cache()

pd.DataFrame(folds).to_csv(OUT / "folds.csv", index=False)
pd.DataFrame(timing).to_csv(OUT / "timing.csv", index=False)
pd.DataFrame([dict(subject=s, gesfide_primary=prim[s]["gesfide"], gesfide_ses2=ses2[s]["gesfide"] if s in ses2 else None,
                   n_pred_vox=len(prim[s]["S"]), n_gas1_ok=int(prim[s]["labels"]["gas1"]["ok"].sum()),
                   n_gas2_ok=int(prim[s]["labels"]["gas2"]["ok"].sum()) if "gas2" in prim[s]["labels"] else None,
                   noise_sigma=prim[s]["noise_sigma"]) for s in ALL]).to_csv(OUT / "inputs.csv", index=False)
P.provenance(OUT, dict(refinement=R, note="LOSO; seed 0 only"))
print("done")
