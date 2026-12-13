"""A3-A9 statistics from results/roi_values/roi_long.csv.  Usage: python analyses.py [A3 A4 ...]
All CIs: subject-level bootstrap, 2,000 resamples, fixed seed (lib/metrics.py)."""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import paths as P
import metrics as M
import rois as R

warnings.filterwarnings("ignore")
SAO2 = P.CFG["sao2"] * 100
L = pd.read_csv(P.RESULTS / "roi_values" / "roi_long.csv")
W = L.pivot_table(index=["subject", "roi"], columns="method", values="so2").reset_index()
W["patient"] = W.subject.isin(P.PATIENTS); W["short"] = W.subject.map(P.SHORT)
TR_PET = P.CFG["analysis_sets"]["test_retest_pet"]
TR_MRVF = P.CFG["analysis_sets"]["test_retest_mrvf"]
ALL = P.CFG["analysis_sets"]["loso_all"]
TWO = P.CFG["analysis_sets"]["gas2_label_training"]
MAIN_ROIS = R.COMMON
oef = lambda so2: 100 * (SAO2 - so2) / SAO2          # OEF in %


def pair_rows(df, a, b, rois, label, quantity="SO2", transform=None):
    rows = []
    for roi in rois:
        d = df[df.roi == roi].dropna(subset=[a, b])
        x, y = d[a].to_numpy(), d[b].to_numpy()
        if transform is not None:
            x, y = transform(x), transform(y)
        t = M.agreement_table(x, y)
        t.update(comparison=label, roi=roi, quantity=quantity, n_subjects=len(d),
                 subjects=" ".join(d.short.astype(str)))
        rows.append(t)
    return rows


def tidy(rows):
    df = pd.DataFrame(rows)
    for c in [c for c in df.columns if c.endswith("_ci")]:
        df[c.replace("_ci", "_lo")] = df[c].map(lambda v: v[0] if isinstance(v, tuple) else np.nan)
        df[c.replace("_ci", "_hi")] = df[c].map(lambda v: v[1] if isinstance(v, tuple) else np.nan)
        df = df.drop(columns=c)
    return df


# ------------------------------------------------------------------------------------------ A3
def A3():
    out = P.res_dir("A3_pet_vs_pet")
    d = W[W.subject.isin(TR_PET)].copy()
    rows = pair_rows(d, "pet_gas1", "pet_gas2", MAIN_ROIS, "PET gas-1 vs gas-2")
    rows += pair_rows(d, "pet_gas1", "pet_gas2", MAIN_ROIS, "PET gas-1 vs gas-2", "OEF", oef)
    # regional values normalised to each session's own WB (shared WB calibration removed)
    wb = d[d.roi == "WB"].set_index("subject")[["pet_gas1", "pet_gas2"]]
    n = d[d.roi != "WB"].copy()
    n["pet_gas1"] = n.pet_gas1 / n.subject.map(wb.pet_gas1); n["pet_gas2"] = n.pet_gas2 / n.subject.map(wb.pet_gas2)
    rows += pair_rows(n, "pet_gas1", "pet_gas2", [r for r in MAIN_ROIS if r != "WB"], "PET gas-1 vs gas-2", "SO2/WB")
    T = tidy(rows); T.to_csv(out / "A3_metrics.csv", index=False)
    d.to_csv(out / "A3_roi_values.csv", index=False)
    print(T[["quantity", "roi", "n", "bias", "loa_width", "wcv", "icc"]].round(3).to_string())


# ------------------------------------------------------------------------------------------ A4
def A4():
    out = P.res_dir("A4_mrvf_vs_pet")
    d = W[W.subject.isin(TR_PET)].copy()
    # the refined model is trained on gas-1 PET labels (of the other subjects) -> compared with PET gas-1;
    # PET1 - PET2 is the reference for how well PET agrees with itself
    comps = [("pet_gas1", "pet_gas2", "PET1 - PET2"), ("refined", "pet_gas1", "refined - PET1"), ("g0", "pet_gas1", "G0 - PET1")]
    rows = []
    for a, b, lab in comps:
        rows += pair_rows(d, a, b, MAIN_ROIS, lab)
    T = tidy(rows)
    # ratio of LoA widths (refined - PET1)/(PET1 - PET2), bootstrap over subjects
    rat = []
    for roi in MAIN_ROIS:
        x = d[d.roi == roi].dropna(subset=["pet_gas1", "pet_gas2", "refined"])
        p1, p2, rf = x.pet_gas1.to_numpy(), x.pet_gas2.to_numpy(), x.refined.to_numpy()
        f = lambda rf_, a_, b_: M.loa_width(rf_, a_) / M.loa_width(a_, b_)
        ci = M.boot_ci(f, rf, p1, p2)
        rat.append(dict(roi=roi, comparison="refined - PET1", loa_ratio=f(rf, p1, p2), lo=ci[0], hi=ci[1], n=len(x),
                        pet_pet_loa_width=M.loa_width(p1, p2), mrvf_pet_loa_width=M.loa_width(rf, p1)))
    pd.DataFrame(rat).to_csv(out / "A4_loa_ratio.csv", index=False)
    T.to_csv(out / "A4_metrics.csv", index=False)
    d.to_csv(out / "A4_roi_values.csv", index=False)
    print(pd.DataFrame(rat).round(3).to_string())


# ------------------------------------------------------------------------------------------ A5
def A5():
    out = P.res_dir("A5_mrvf_vs_mrvf")
    d = W[W.subject.isin(TR_MRVF)].copy()
    rows = pair_rows(d, "a5_g0_s1", "a5_g0_s2", MAIN_ROIS, "G0 s1 vs s2")
    rows += pair_rows(d, "a5_refined_s1", "a5_refined_s2", MAIN_ROIS, "refined s1 vs s2")
    rows += pair_rows(d, "a5_pet_gas1", "a5_pet_gas2", MAIN_ROIS, "PET gas-1 vs gas-2 (same voxels)")
    # sensitivity (not pre-specified): drop sessions with an abnormal GESFIDE echo decay
    ds = d[~d.subject.isin(P.CFG.get("a5_sensitivity_exclude", []))]
    rows += pair_rows(ds, "a5_g0_s1", "a5_g0_s2", MAIN_ROIS, "G0 s1 vs s2 (excl. abnormal session)")
    rows += pair_rows(ds, "a5_refined_s1", "a5_refined_s2", MAIN_ROIS, "refined s1 vs s2 (excl. abnormal session)")
    T = tidy(rows); T.to_csv(out / "A5_metrics.csv", index=False); d.to_csv(out / "A5_roi_values.csv", index=False)
    # paired difference in wCV (refined - G0), bootstrap over subjects
    dd = []
    for roi in MAIN_ROIS:
        x = d[d.roi == roi].dropna(subset=["a5_g0_s1", "a5_g0_s2", "a5_refined_s1", "a5_refined_s2"])
        if len(x) < 3:
            continue
        f = lambda r1, r2, g1, g2: M.wcv(r1, r2) - M.wcv(g1, g2)
        arr = [x[c].to_numpy() for c in ["a5_refined_s1", "a5_refined_s2", "a5_g0_s1", "a5_g0_s2"]]
        dd.append(dict(roi=roi, n=len(x), wcv_refined_minus_g0=f(*arr), lo=M.boot_ci(f, *arr)[0], hi=M.boot_ci(f, *arr)[1]))
    pd.DataFrame(dd).to_csv(out / "A5_wcv_difference.csv", index=False)
    print(T[["comparison", "roi", "n", "wcv", "wcv_lo", "wcv_hi"]].round(2).to_string())


# ------------------------------------------------------------------------------------------ A6
def A6():
    """Label swap. Two LOSO models with the same 7 training subjects per fold: gas1lab_7 (gas-1 labels) and gas2lab
    (gas-2 labels). Each is scored against the PET session it was trained on: gas1lab_7 vs PET1, gas2lab vs PET2.
    If the network learned physiology rather than one scan's noise, both agree with their own session equally well.
    Also: does the difference between the two models follow the difference between their labels (PET1 - PET2)?"""
    out = P.res_dir("A6_label_swap")
    d = W[W.subject.isin(TWO)].copy()
    rows, per, gap = [], [], []
    for roi in ["WB", "GM", "WM_deep"]:
        x = d[d.roi == roi].dropna(subset=["refined_gas1lab_7", "refined_gas2lab", "pet_gas1", "pet_gas2"])
        for m, ref, lab in [("refined_gas1lab_7", "pet_gas1", "gas-1 labels vs PET gas-1"),
                            ("refined_gas2lab", "pet_gas2", "gas-2 labels vs PET gas-2")]:
            t_ = M.agreement_table(x[m].to_numpy(), x[ref].to_numpy())
            t_.update(roi=roi, comparison=lab, n_subjects=len(x)); rows.append(t_)
        e1 = (x.refined_gas1lab_7 - x.pet_gas1).to_numpy(); e2 = (x.refined_gas2lab - x.pet_gas2).to_numpy()
        dm = (x.refined_gas1lab_7 - x.refined_gas2lab).to_numpy(); dp = (x.pet_gas1 - x.pet_gas2).to_numpy()
        for i, (_, r) in enumerate(x.iterrows()):
            per.append(dict(roi=roi, subject=r.subject, short=r.short, patient=r.patient, err_gas1lab_vs_pet1=e1[i],
                            err_gas2lab_vs_pet2=e2[i], model_diff_gas1lab_minus_gas2lab=dm[i], pet_diff_pet1_minus_pet2=dp[i]))
        f = lambda a, b: np.mean(np.abs(b)) - np.mean(np.abs(a))
        ci = M.boot_ci(f, e1, e2)
        cs = M.boot_ci(lambda u, v: np.polyfit(v, u, 1)[0], dm, dp)
        gap.append(dict(roi=roi, n=len(x), mae_gas1lab_vs_pet1=np.mean(np.abs(e1)), mae_gas2lab_vs_pet2=np.mean(np.abs(e2)),
                        mae_difference=f(e1, e2), lo=ci[0], hi=ci[1], pet_test_retest_mae=np.mean(np.abs(dp)),
                        sd_model_diff=np.std(dm, ddof=1), sd_pet_diff=np.std(dp, ddof=1),
                        slope_modeldiff_on_petdiff=np.polyfit(dp, dm, 1)[0], slope_lo=cs[0], slope_hi=cs[1]))
    tidy(rows).to_csv(out / "A6_metrics.csv", index=False)
    pd.DataFrame(per).to_csv(out / "A6_per_subject.csv", index=False)
    pd.DataFrame(gap).to_csv(out / "A6_gap.csv", index=False)
    print(pd.DataFrame(gap).round(3).to_string())


# ------------------------------------------------------------------------------------------ A8
METHODS = {"G0": "g0", "G0 + shift": "shift", "G0 linear": "linear", "refined": "refined"}


def A8():
    out = P.res_dir("A8_between_subject")
    d = W[W.subject.isin(ALL)]
    rows = []
    for roi in ["WB", "GM"]:
        x = d[d.roi == roi].dropna(subset=["pet_gas1"])
        for lab, m in METHODS.items():
            xx, yy = x.pet_gas1.to_numpy(), x[m].to_numpy()
            b, a = M.deming(xx, yy)
            ci_b = M.boot_ci(lambda u, v: M.deming(u, v)[0], xx, yy)
            ci_a = M.boot_ci(lambda u, v: M.deming(u, v)[1], xx, yy)
            ci_r = M.boot_ci(M.pearson, xx, yy); ci_c = M.boot_ci(M.ccc, xx, yy)
            rows.append(dict(roi=roi, method=lab, n=len(x), deming_slope=b, slope_lo=ci_b[0], slope_hi=ci_b[1],
                             deming_intercept=a, icpt_lo=ci_a[0], icpt_hi=ci_a[1], pearson_r=M.pearson(xx, yy),
                             r_lo=ci_r[0], r_hi=ci_r[1], ccc=M.ccc(xx, yy), ccc_lo=ci_c[0], ccc_hi=ci_c[1]))
    pd.DataFrame(rows).to_csv(out / "A8_deming.csv", index=False)
    d[d.roi.isin(["WB", "GM"])].to_csv(out / "A8_roi_values.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string())


def A8_voxel():
    """Voxelwise MRvF vs PET gas-1 per subject, on the GESFIDE grid (the resolution MRvF is estimated at).
    T1-grid voxels of the common valid set (coverage, finite PET in both sessions, patient exclusions removed) are
    grouped by the GESFIDE voxel they fall in (world coordinates); PET = mean over that footprint; GESFIDE voxels with
    < 50 % of their footprint valid are dropped. Writes voxels/<S>.npz and A8_voxel_stats.csv."""
    import nibabel as nib
    out = P.res_dir("A8_between_subject"); vd = out / "voxels"; vd.mkdir(exist_ok=True)
    rows = []
    for s in ALL:
        t1 = P.t1_img(s); v = R.valid_mask(s, "main")
        gm = P.load(P.FINAL / s / "masks_T1space" / "GM.nii.gz", np.uint8) > 0
        pet = P.load(P.PETMAPS / s / "so2_gas1_T1.nii.gz")
        gimg = nib.load(str(P.PRED / s / "gesfide_grid" / "refined_gas1lab_so2.nii.gz")); sh = gimg.shape[:3]
        ijk = np.argwhere(v); xyz = nib.affines.apply_affine(t1.affine, ijk)
        g = np.rint(nib.affines.apply_affine(np.linalg.inv(gimg.affine), xyz)).astype(int)
        ok = np.all((g >= 0) & (g < np.array(sh)), 1); ijk, g = ijk[ok], g[ok]
        lin = np.ravel_multi_index(tuple(g.T), sh); N = int(np.prod(sh))
        cnt = np.bincount(lin, minlength=N)
        full = np.prod(gimg.header.get_zooms()[:3]) / np.prod(t1.header.get_zooms()[:3])
        pet_m = np.bincount(lin, pet[tuple(ijk.T)].astype(float), N) / np.maximum(cnt, 1)
        gm_f = np.bincount(lin, gm[tuple(ijk.T)].astype(float), N) / np.maximum(cnt, 1)
        keep = cnt >= 0.5 * full
        cols = dict(pet=pet_m[keep] * 100, gm_frac=gm_f[keep])
        for m, f in [("refined", "refined_gas1lab_so2"), ("g0", "g0_so2")]:
            a = np.asarray(nib.load(str(P.PRED / s / "gesfide_grid" / f"{f}.nii.gz")).dataobj, np.float32).ravel()
            cols[m] = a[keep] * 100
        df = pd.DataFrame(cols).dropna()
        np.savez_compressed(vd / f"{P.SHORT[s]}.npz", **{k: df[k].to_numpy(np.float32) for k in df})
        for m in ["refined", "g0"]:
            for tis, sel in [("all", np.ones(len(df), bool)), ("GM (frac > 0.5)", df.gm_frac.to_numpy() > 0.5)]:
                x, y = df.pet.to_numpy()[sel], df[m].to_numpy()[sel]
                b, a = M.deming(x, y)
                rows.append(dict(subject=s, short=P.SHORT[s], patient=s in P.PATIENTS, method=m, tissue=tis, n_vox=len(x),
                                 pet_mean=x.mean(), pet_sd=x.std(ddof=1), mrvf_mean=y.mean(), mrvf_sd=y.std(ddof=1),
                                 pearson_r=M.pearson(x, y), deming_slope=b, ols_slope=np.polyfit(x, y, 1)[0],
                                 mae=np.mean(np.abs(y - x))))
        print(s, len(df))
    pd.DataFrame(rows).to_csv(out / "A8_voxel_stats.csv", index=False)
    print(pd.DataFrame(rows).query("tissue == 'all'").round(3).to_string())


# ------------------------------------------------------------------------------------------ A9
def A9():
    import statsmodels.formula.api as smf
    out = P.res_dir("A9_within_subject")
    d = W[W.subject.isin(ALL) & W.roi.isin(R.REGIONAL)].dropna(subset=["pet_gas1"]).copy()
    rows = []
    for lab, m in METHODS.items():
        x = d.dropna(subset=[m])[["subject", "roi", "pet_gas1", m]].rename(columns={m: "mrvf", "pet_gas1": "pet"})
        fit = smf.mixedlm("mrvf ~ pet", x, groups=x["subject"]).fit(reml=True)
        ci = fit.conf_int().loc["pet"].tolist()
        r, slope = M.rm_corr(x, "pet", "mrvf", "subject")
        rci = M.boot_ci_df(lambda b: M.rm_corr(b, "pet", "mrvf", "subject")[0], x, "subject")
        rows.append(dict(method=lab, n_subjects=x.subject.nunique(), n_obs=len(x), lmm_slope=fit.params["pet"],
                         lmm_lo=ci[0], lmm_hi=ci[1], lmm_p=fit.pvalues["pet"], r_rm=r, r_rm_lo=rci[0], r_rm_hi=rci[1],
                         pooled_within_slope=slope, converged=fit.converged))
    pd.DataFrame(rows).to_csv(out / "A9_lmm_rmcorr.csv", index=False)
    d.to_csv(out / "A9_roi_values.csv", index=False)
    # supplementary: GM - WM_deep contrast per subject
    c = W[W.subject.isin(ALL) & W.roi.isin(["GM", "WM_deep"])].pivot_table(index="subject", columns="roi",
                                                                           values=["pet_gas1"] + list(METHODS.values()))
    con = pd.DataFrame({k: c[(k, "GM")] - c[(k, "WM_deep")] for k in ["pet_gas1"] + list(METHODS.values())})
    con.to_csv(out / "A9_gm_minus_wm.csv")
    print(pd.DataFrame(rows).round(3).to_string())


# ------------------------------------------------------------------------------------------ A7
def A7():
    out = P.res_dir("A7_baselines")
    d = W[W.subject.isin(ALL) & W.roi.isin(MAIN_ROIS)]
    rows = []
    for roi in MAIN_ROIS:
        x = d[d.roi == roi].dropna(subset=["pet_gas1"])
        for lab, m in METHODS.items():
            e = (x[m] - x.pet_gas1).to_numpy()
            ci = M.boot_ci(lambda u: np.mean(np.abs(u)), e); cb = M.boot_ci(np.mean, e)
            rows.append(dict(roi=roi, method=lab, n=len(x), mae=np.mean(np.abs(e)), mae_lo=ci[0], mae_hi=ci[1],
                             bias=e.mean(), bias_lo=cb[0], bias_hi=cb[1]))
    T = pd.DataFrame(rows)
    a8 = pd.read_csv(P.RESULTS / "A8_between_subject" / "A8_deming.csv").query("roi == 'GM'")
    a9 = pd.read_csv(P.RESULTS / "A9_within_subject" / "A9_lmm_rmcorr.csv")
    vm = pd.read_csv(P.RESULTS / "roi_values" / "voxel_mae.csv")
    inv = {v: k for k, v in METHODS.items()}
    vm["method"] = vm.method.map(inv)
    vsum = vm.groupby("method").voxel_mae.agg(["mean", "std", "count"]).reset_index()
    S = (T[T.roi == "GM"][["method", "mae", "mae_lo", "mae_hi", "bias"]]
         .merge(a8[["method", "deming_slope", "slope_lo", "slope_hi", "pearson_r"]], on="method")
         .merge(a9[["method", "r_rm", "r_rm_lo", "r_rm_hi", "lmm_slope"]], on="method")
         .merge(vsum.rename(columns={"mean": "voxel_mae_mean", "std": "voxel_mae_sd", "count": "n_voxmae"}), on="method"))
    T.to_csv(out / "A7_roi_mae_bias.csv", index=False); S.to_csv(out / "A7_summary_GM.csv", index=False)
    vm.to_csv(out / "A7_voxel_mae.csv", index=False)
    folds = pd.read_csv(P.RESULTS / "A2_loso" / "folds.csv").query("model == 'baselines'")
    folds[["held_out", "shift_c", "linear_a", "linear_b", "n_train_vox"]].to_csv(out / "A7_baseline_params.csv", index=False)
    print(S.round(3).to_string())


if __name__ == "__main__":
    todo = sys.argv[1:] or ["A3", "A4", "A5", "A6", "A8", "A8_voxel", "A9", "A7"]
    for a in todo:
        print(f"===== {a}"); globals()[a]()
