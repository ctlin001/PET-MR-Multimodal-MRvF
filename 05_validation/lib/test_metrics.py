"""Unit tests for lib/metrics.py on small synthetic examples.  Run: python -m pytest lib -q"""
import numpy as np
import pandas as pd
import pytest

import metrics as M


def test_bias_loa_wsd_wcv_rc_hand_computed():
    a = np.array([10., 12., 14., 16.])
    b = np.array([9., 13., 13., 15.])          # d = 1,-1,1,1
    d = a - b
    assert M.bias(a, b) == pytest.approx(0.5)
    sd = np.std(d, ddof=1)
    assert M.loa(a, b) == pytest.approx((0.5 - 1.96 * sd, 0.5 + 1.96 * sd))
    assert M.wsd(a, b) == pytest.approx(np.sqrt(np.mean(d ** 2 / 2)))       # sqrt(0.5)
    m = (a + b) / 2
    assert M.wcv(a, b) == pytest.approx(100 * np.sqrt(np.mean(d ** 2 / 2 / m ** 2)))
    assert M.rc(a, b) == pytest.approx(2.77 * np.sqrt(0.5))
    assert M.mae(a, b) == pytest.approx(1.0)


def test_icc_matches_pingouin():
    rng = np.random.default_rng(1)
    t = rng.normal(60, 5, 12)
    a, b = t + rng.normal(0, 2, 12), t + 1 + rng.normal(0, 2, 12)
    icc, ci = M.icc21_pingouin(a, b)
    assert M.icc21(a, b) == pytest.approx(icc, abs=1e-10)
    assert ci[0] < icc < ci[1]


def test_icc_perfect_agreement():
    a = np.array([1., 2., 3., 4., 5.])
    assert M.icc21(a, a) == pytest.approx(1.0)


def test_deming_recovers_line_and_lambda1_symmetry():
    x = np.linspace(0, 10, 50)
    b, a = M.deming(x, 2 * x + 1)
    assert b == pytest.approx(2) and a == pytest.approx(1)
    rng = np.random.default_rng(0)
    xx, yy = rng.normal(0, 1, 40), rng.normal(0, 1, 40)
    yy = 0.7 * xx + 0.3 * yy
    b1, _ = M.deming(xx, yy); b2, _ = M.deming(yy, xx)
    assert b1 * b2 == pytest.approx(1.0)       # orthogonal regression is symmetric


def test_ccc_and_pearson():
    x = np.array([1., 2., 3., 4.])
    assert M.ccc(x, x) == pytest.approx(1.0)
    assert M.pearson(x, 2 * x) == pytest.approx(1.0)
    assert M.ccc(x, x + 10) < 0.2              # shift destroys concordance, not correlation


def test_rm_corr_matches_pingouin():
    import statsmodels.formula.api as smf
    rng = np.random.default_rng(3)
    rows = []
    for s in range(6):
        off = rng.normal(0, 10)
        x = rng.normal(60, 3, 8)
        rows += [dict(s=s, x=xi, y=off + 0.5 * xi + rng.normal(0, 1)) for xi in x]
    df = pd.DataFrame(rows)
    r, slope = M.rm_corr(df, "x", "y", "s")
    # reference: Bakdash & Marusich ANCOVA definition, r = sign(b) sqrt(SS_x / (SS_x + SS_res))
    fit = smf.ols("y ~ C(s) + x", df).fit()
    fit0 = smf.ols("y ~ C(s)", df).fit()
    ssr = fit.ssr
    ssx = fit0.ssr - fit.ssr            # type-II SS for x (x is the last term)
    ref = np.sign(fit.params["x"]) * np.sqrt(ssx / (ssx + ssr))
    assert r == pytest.approx(ref, abs=1e-10)
    assert 0.3 < slope < 0.7


def test_rm_corr_invariant_to_subject_offsets():
    rng = np.random.default_rng(4)
    df = pd.DataFrame(dict(s=np.repeat(range(5), 6), x=rng.normal(0, 1, 30)))
    df["y"] = df.x + rng.normal(0, .3, 30)
    r1, _ = M.rm_corr(df, "x", "y", "s")
    df["y"] += df.s * 100
    r2, _ = M.rm_corr(df, "x", "y", "s")
    assert r1 == pytest.approx(r2)


def test_bootstrap_ci_contains_estimate_and_is_reproducible():
    rng = np.random.default_rng(5)
    a, b = rng.normal(60, 5, 9), rng.normal(60, 5, 9)
    ci1 = M.boot_ci(M.bias, a, b); ci2 = M.boot_ci(M.bias, a, b)
    assert ci1 == ci2
    assert ci1[0] <= M.bias(a, b) <= ci1[1]


def test_agreement_table_keys():
    t = M.agreement_table([1, 2, 3, 4.], [1.1, 2.1, 2.9, 4.2])
    for k in ["n", "bias", "loa_lo", "loa_hi", "wcv", "rc", "icc", "mae", "wcv_ci"]:
        assert k in t
