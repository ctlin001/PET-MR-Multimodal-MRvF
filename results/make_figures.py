"""Summary figures from the cohort-level tables in results/tables (no subject-level data needed)."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
T, F = HERE / "tables", HERE / "figures"
BLUE, GREY, INK, MUTED = "#257de0", "#9a9a9a", "#191919", "#666666"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                     "axes.edgecolor": "#cccccc", "xtick.color": MUTED, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False})


def dots(ax, labels, val, lo, hi, title, xlabel, highlight, fmt="{:.1f}"):
    """Horizontal dot + interval plot; the highlighted rows are blue, the rest grey."""
    for i, (l, v, a, b) in enumerate(zip(labels, val, lo, hi)):
        c = BLUE if l in highlight else GREY
        ax.plot([a, b], [i, i], color=c, lw=2, solid_capstyle="round", zorder=2)
        ax.scatter(v, i, s=70, color=c, edgecolor="white", linewidth=1.5, zorder=3)
        ax.annotate(fmt.format(v), (v, i), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.5, -0.6)
    ax.tick_params(length=0)
    ax.grid(axis="x", color="#ececec", lw=0.8); ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=10)
    ax.set_xlabel(xlabel)


def save(fig, name):
    fig.savefig(F / f"{name}.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def validation():
    b = pd.read_csv(T / "baselines_summary_GM.csv")
    lab = b.method.replace({"refined": "Refined", "G0 linear": "G0, linear rescale", "G0 + shift": "G0, constant shift"})
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.1), layout="constrained")
    dots(ax[0], lab, b.mae, b.mae_lo, b.mae_hi, "Error vs PET: refined ties a linear rescale", "Grey-matter SO2 MAE (% points)", ["Refined"])
    ax[0].set_xlim(left=0)
    dots(ax[1], lab, b.r_rm, b.r_rm_lo, b.r_rm_hi, "Regional pattern: only refined follows PET",
         "Within-subject correlation with PET (12 regions)", ["Refined"], "{:.2f}")
    ax[1].axvline(0, color=MUTED, lw=1); ax[1].set_yticklabels([])
    save(fig, "validation_vs_baselines")


def repeatability():
    p = pd.read_csv(T / "mrvf_test_retest.csv").query("roi == 'GM' and quantity == 'SO2'").set_index("comparison")
    a = pd.read_csv(T / "mrvf_vs_pet_agreement.csv").query("roi == 'GM' and quantity == 'SO2'").set_index("comparison")
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 2.6), layout="constrained")
    r = p.loc[["PET gas-1 vs gas-2 (same voxels)", "refined s1 vs s2", "G0 s1 vs s2"]]
    dots(ax[0], ["PET", "Refined", "G0"], r.wcv, r.wcv_lo, r.wcv_hi, "Scan-rescan: refined repeats like PET (n = 7)",
         "Grey-matter within-subject CV (%)", ["Refined"])
    r = a.loc[["PET1 - PET2", "refined - PET1", "G0 - PET1"]]
    dots(ax[1], ["PET vs PET", "Refined vs PET", "G0 vs PET"], r.loa_width, r.loa_width_lo, r.loa_width_hi,
         "Agreement: about 5x wider than PET vs PET (n = 8)", "Grey-matter limits-of-agreement width (% points)", ["Refined vs PET"])
    for x in ax: x.set_xlim(left=0)
    save(fig, "repeatability_and_agreement")


def ablation():
    d = pd.read_csv(T / "ablation_heldout.csv")
    lab = d.variant.replace({"Full": "Full loss"})
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.5), layout="constrained")
    dots(ax[0], lab, d.MAE_whole_mean, d.MAE_whole_mean - d.MAE_whole_std, d.MAE_whole_mean + d.MAE_whole_std,
         "PET supervision drives the error drop", "Voxel-wise SO2 MAE (% points), mean ± SD", ["Full loss"])
    ax[0].set_xlim(left=0)
    dots(ax[1], lab, d.data_rel_mean, d.data_rel_mean - d.data_rel_std, d.data_rel_mean + d.data_rel_std,
         "The signal term keeps the MRI fit", "Signal misfit relative to G0 (1 = same), mean ± SD", ["Full loss"], "{:.2f}")
    ax[1].axvline(1, color=MUTED, lw=1); ax[1].set_yticklabels([])
    save(fig, "ablation")


if __name__ == "__main__":
    validation(); repeatability(); ablation()
