"""Small plotting helpers shared by the notebooks (simple, consistent figures)."""
import numpy as np
import matplotlib.pyplot as plt

import metrics as M

C_HEALTHY, C_PATIENT = "#4C72B0", "#DD8452"
METHOD_COLORS = {"G0": "#8C8C8C", "G0 + shift": "#C4AD66", "G0 linear": "#8172B3", "refined": "#0072B2"}


def axial(vol, k):
    """T1 grids here are RAS with axis 2 = S-I; display axial slice k radiologically-agnostic (anterior up)."""
    return np.rot90(vol[:, :, k])


def slab_slices(mask, n=3):
    zs = np.where(mask.any((0, 1)))[0]
    if zs.size == 0:
        return []
    return [int(z) for z in np.linspace(zs[0], zs[-1], n + 2)[1:-1]]


def bland_altman(ax, a, b, patient=None, title="", ylim=None, unit="% pts"):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m, d = (a + b) / 2, a - b
    pat = np.zeros(len(a), bool) if patient is None else np.asarray(patient, bool)
    ax.scatter(m[~pat], d[~pat], c=C_HEALTHY, s=36, label="healthy", zorder=3)
    if pat.any():
        ax.scatter(m[pat], d[pat], c=C_PATIENT, s=36, marker="D", label="patient", zorder=3)
    bias, (lo, hi) = M.bias(a, b), M.loa(a, b)
    ax.axhline(bias, color="k", lw=1); ax.axhline(lo, color="k", ls="--", lw=.8); ax.axhline(hi, color="k", ls="--", lw=.8)
    ax.axhline(0, color="0.7", lw=.6)
    ax.set_title(f"{title}\nbias {bias:+.2f}, LoA [{lo:.2f}, {hi:.2f}] (n={len(a)})", fontsize=9)
    ax.set_xlabel("mean SO$_2$ (%)"); ax.set_ylabel(f"difference ({unit})")
    if ylim is not None:
        ax.set_ylim(*ylim)


def ci_dotplot(ax, labels, est, lo, hi, color="k", offset=0.0, label=None, marker="o"):
    y = np.arange(len(labels)) + offset
    ax.errorbar(est, y, xerr=[np.asarray(est) - np.asarray(lo), np.asarray(hi) - np.asarray(est)],
                fmt=marker, color=color, capsize=2, ms=5, lw=1, label=label)
    ax.set_yticks(np.arange(len(labels)), labels)
