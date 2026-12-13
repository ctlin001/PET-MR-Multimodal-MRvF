"""Agreement / association statistics used by every analysis (plan section 4).

Implemented once here and unit-tested in tests/test_metrics.py.
All functions take 1-D arrays paired by subject (A[i], B[i] from the same subject)
unless stated otherwise. CIs are subject-level bootstrap (resample subjects with
replacement), 2,000 resamples, fixed seed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

N_BOOT = 2000
SEED = 20261130


# ---------------------------------------------------------------- pairwise agreement
def bias(a, b):
    return float(np.mean(np.asarray(a, float) - np.asarray(b, float)))


def sd_diff(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    return float(np.std(d, ddof=1)) if d.size > 1 else np.nan


def loa(a, b):
    """95% limits of agreement (Bland & Altman 1986): bias +/- 1.96 SD(d)."""
    m, s = bias(a, b), sd_diff(a, b)
    return m - 1.96 * s, m + 1.96 * s


def loa_width(a, b):
    lo, hi = loa(a, b)
    return hi - lo


def wsd(a, b):
    """Within-subject SD from paired replicates: sqrt(mean(d^2/2))."""
    d = np.asarray(a, float) - np.asarray(b, float)
    return float(np.sqrt(np.mean(d ** 2 / 2.0)))


def wcv(a, b):
    """Within-subject CV (%), root-mean-square method:
    100 * sqrt(mean over subjects of (d^2/2)/m^2), m = (a+b)/2."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d, m = a - b, (a + b) / 2.0
    return float(100.0 * np.sqrt(np.mean((d ** 2 / 2.0) / m ** 2)))


def rc(a, b):
    """Repeatability coefficient = 2.77 * wSD."""
    return 2.77 * wsd(a, b)


def mae(a, b):
    return float(np.mean(np.abs(np.asarray(a, float) - np.asarray(b, float))))


def icc21(a, b):
    """ICC(2,1), two-way random, absolute agreement, single measure (Shrout & Fleiss).
    Closed form from the two-way ANOVA mean squares (k = 2 'raters')."""
    X = np.column_stack([np.asarray(a, float), np.asarray(b, float)])
    n, k = X.shape
    if n < 2:
        return np.nan
    gm = X.mean()
    ssr = k * np.sum((X.mean(1) - gm) ** 2)
    ssc = n * np.sum((X.mean(0) - gm) ** 2)
    sst = np.sum((X - gm) ** 2)
    sse = sst - ssr - ssc
    msr, msc, mse = ssr / (n - 1), ssc / (k - 1), sse / ((n - 1) * (k - 1))
    den = msr + (k - 1) * mse + k * (msc - mse) / n
    return float((msr - mse) / den) if den != 0 else np.nan


def icc21_pingouin(a, b):
    """ICC2 with its parametric 95% CI from pingouin (cross-check + CI)."""
    import pingouin as pg
    n = len(a)
    df = pd.DataFrame({"s": np.r_[np.arange(n), np.arange(n)],
                       "r": np.r_[np.zeros(n), np.ones(n)],
                       "y": np.r_[np.asarray(a, float), np.asarray(b, float)]})
    t = pg.intraclass_corr(df, targets="s", raters="r", ratings="y")
    t = t.set_index("Type")
    key = "ICC2" if "ICC2" in t.index else "ICC(A,1)"      # pingouin <0.7 / >=0.7 naming
    row = t.loc[key]
    ci = row["CI95%"] if "CI95%" in row.index else row["CI95"]
    return float(row["ICC"]), tuple(float(x) for x in ci)


# ---------------------------------------------------------------- regression / correlation
def deming(x, y, lam=1.0):
    """Deming regression of y on x; lam = var(err_y)/var(err_x) (1 = orthogonal).
    Returns (slope, intercept)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    mx, my = x.mean(), y.mean()
    sxx = np.mean((x - mx) ** 2); syy = np.mean((y - my) ** 2)
    sxy = np.mean((x - mx) * (y - my))
    if sxy == 0:
        return np.nan, np.nan
    b = (syy - lam * sxx + np.sqrt((syy - lam * sxx) ** 2 + 4 * lam * sxy ** 2)) / (2 * sxy)
    return float(b), float(my - b * mx)


def pearson(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.size < 3 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def ccc(x, y):
    """Lin's concordance correlation coefficient."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    mx, my = x.mean(), y.mean()
    sxy = np.mean((x - mx) * (y - my))
    return float(2 * sxy / (x.var() + y.var() + (mx - my) ** 2))


def rm_corr(df, x, y, subject):
    """Repeated-measures correlation (Bakdash & Marusich 2017) via ANCOVA:
    common within-subject slope after removing subject means."""
    d = df[[x, y, subject]].dropna()
    xc = d[x] - d.groupby(subject)[x].transform("mean")
    yc = d[y] - d.groupby(subject)[y].transform("mean")
    sxy, sxx, syy = (xc * yc).sum(), (xc ** 2).sum(), (yc ** 2).sum()
    if sxx == 0 or syy == 0:
        return np.nan, np.nan
    r = sxy / np.sqrt(sxx * syy)
    return float(r), float(sxy / sxx)   # r_rm, pooled within-subject slope


# ---------------------------------------------------------------- bootstrap
def boot_ci(stat, *arrays, n_boot=N_BOOT, seed=SEED, alpha=0.05):
    """Subject-level percentile bootstrap. arrays are paired by subject (same length);
    each resample draws subject indices with replacement and recomputes stat(*arrays)."""
    arrays = [np.asarray(a, float) for a in arrays]
    n = arrays[0].size
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            vals[i] = stat(*[a[idx] for a in arrays])
        except Exception:
            vals[i] = np.nan
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return np.nan, np.nan
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def boot_ci_df(stat, df, subject, n_boot=N_BOOT, seed=SEED, alpha=0.05):
    """Subject-level bootstrap for long data frames (several rows per subject):
    resample whole subjects, relabel duplicates so they count as distinct subjects."""
    subs = df[subject].unique()
    groups = {s: g for s, g in df.groupby(subject)}
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.choice(subs, len(subs), replace=True)
        bd = pd.concat([groups[s].assign(**{subject: f"{s}#{j}"}) for j, s in enumerate(pick)])
        try:
            vals[i] = stat(bd)
        except Exception:
            vals[i] = np.nan
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return np.nan, np.nan
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


# ---------------------------------------------------------------- one-call summary
def agreement_table(a, b, with_ci=True):
    """All section-4 agreement metrics for one pair (A, B), with bootstrap CIs."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    out = {"n": int(a.size)}
    if a.size < 2:
        return out
    lo, hi = loa(a, b)
    out.update(bias=bias(a, b), loa_lo=lo, loa_hi=hi, loa_width=hi - lo,
               wsd=wsd(a, b), wcv=wcv(a, b), rc=rc(a, b), icc=icc21(a, b), mae=mae(a, b))
    if with_ci and a.size >= 3:
        for k, f in [("bias", bias), ("loa_width", loa_width), ("wcv", wcv), ("rc", rc),
                     ("icc", icc21), ("mae", mae)]:
            out[f"{k}_ci"] = boot_ci(f, a, b)
    return out


def fmt_ci(v, ci, nd=2):
    if v is None or not np.isfinite(v):
        return "n/a"
    if ci is None or not np.all(np.isfinite(ci)):
        return f"{v:.{nd}f}"
    return f"{v:.{nd}f} [{ci[0]:.{nd}f}, {ci[1]:.{nd}f}]"
