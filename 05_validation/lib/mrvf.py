"""MRvF refinement for the LOSO analysis (A2).

COPIED from Refine_InVivo_v1_new.ipynb (the notebook that produced invivo_refine_v2, the abstract model):
model classes, featurise_t, data_elementwise, loss_terms, train_run, resample_to, smooth_inplane,
noise_sigma, head_mask_from_gesfide, nearest_level. The maths is unchanged.

What changed and why:
  * the label (PET SO2) map and the GESFIDE file are passed explicitly -> gas-1 or gas-2 labels,
    session-1 or session-2 GESFIDE (the notebook hard-wired one of each);
  * every brain voxel with a valid echo train is predicted (MRI-only inference), not just
    PET-valid voxels, so maps exist for every ROI voxel; training still uses PET-valid voxels only;
  * r_data (the data-term normaliser) is computed per fold from that fold's training subjects
    (label-free, as in the notebook where it came from the training subjects);
  * s_p is read from invivo_refine_v2/sim_ref.npz (simulation only, identical for every fold).
"""
from __future__ import annotations

import copy
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
from scipy import ndimage

CODE = Path(__file__).resolve().parents[2]
DERIV = CODE.parent / "PET_MR" / "derivatives"
REG = CODE / "reg_out"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CFG = dict(baseline_ckpt=CODE / "baseline_results_pros/models/mrvf_baseline_noise_aware.pt",
           forward_ckpt=CODE / "checkpoints/forward_gru_cleantrained_best.pt",
           sim_ref=CODE / "invivo_refine_v2/sim_ref.npz",
           smooth=True, smooth_sigma_vox=0.5, resample_footprint=(3, 3, 3), pet_so2_clip=True,
           snr_levels=[20, 50, 100, 150], eval_batch=4096,
           w_pet=1.0, pet_form="l1", anchor_idx=[1, 2, 3], anchor_param_mult=(1.0, 1.0, 1.0, 1.0),
           huber_beta=0.1, subject_balanced=True, batch_size=2048, lr=1e-5, grad_clip=1.0)
BRAIN_GLOB = ["*t1*brain*mask*.nii*", "*T1*brain*mask*.nii*", "*brain_mask*.nii*", "*brainmask*.nii*"]
GM_GLOB = ["*cortical_gm*.nii*", "*cGM*.nii*", "*gm*mask*.nii*", "*GM*.nii*"]
WM_GLOB = ["*wm_deep*.nii*", "*WM_deep*.nii*", "*wm*mask*.nii*", "*WM*.nii*"]
EXCL = ["pet", "gas", "water", "qsm"]


def set_seed(s):
    np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


# ----------------------------------------------------------------------------- models (copied)
class Clamp01(nn.Module):
    def forward(self, x):
        return x.clamp(0.0, 1.0)


class MRvFBaseline(nn.Module):
    def __init__(self, n_echo=38, n_extra=3, n_outputs=4, dropout=0.05, kernels=(7, 5, 3), use_pool=False):
        super().__init__()
        k1, k2, k3 = kernels
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, k1, padding=k1 // 2), nn.BatchNorm1d(32), nn.ReLU(), nn.Dropout(dropout),
            nn.Conv1d(32, 64, k2, padding=k2 // 2), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(dropout),
            nn.Conv1d(64, 128, k3, padding=k3 // 2), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(dropout))
        self.use_pool = use_pool
        self.pool = nn.AdaptiveAvgPool1d(1) if use_pool else nn.Identity()
        conv_out = 128 if use_pool else 128 * n_echo
        self.head = nn.Sequential(nn.Linear(conv_out + n_extra, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(),
                                  nn.Linear(16, n_outputs))
        self.out_act = Clamp01(); self.n_echo = n_echo

    def forward(self, x):
        echo = x[:, :self.n_echo].unsqueeze(1); extra = x[:, self.n_echo:]
        c = self.pool(self.conv(echo)).flatten(1)
        return self.out_act(self.head(torch.cat([c, extra], dim=1)))


class ForwardGRU(nn.Module):
    def __init__(self, n_params=4, hidden=64, layers=2, bidirectional=True, n_echoes=38):
        super().__init__()
        self.n_params, self.n_echoes = n_params, n_echoes
        self.gru = nn.GRU(input_size=n_params + 1, hidden_size=hidden, num_layers=layers, batch_first=True,
                          bidirectional=bidirectional)
        out_dim = hidden * (2 if bidirectional else 1)
        self.head = nn.Sequential(nn.Linear(out_dim, out_dim // 2), nn.ReLU(), nn.Linear(out_dim // 2, 1))

    def forward(self, theta, te_norm):
        B = theta.shape[0]
        theta_tiled = theta.unsqueeze(1).repeat(1, self.n_echoes, 1)
        te_tiled = te_norm.view(1, self.n_echoes, 1).repeat(B, 1, 1).to(theta.device)
        return self.head(self.gru(torch.cat([theta_tiled, te_tiled], dim=-1))[0]).squeeze(-1)


def infer_gru_shape(state):
    hidden = state["gru.weight_ih_l0"].shape[0] // 3
    bidir = any(k.endswith("_reverse") for k in state)
    layers = 1 + max((int(k.split("_l")[1].split("_")[0]) for k in state if k.startswith("gru.weight_ih_l")), default=0)
    return hidden, layers, bidir


# ----------------------------------------------------------------------------- frozen nets + scales
ck_b = torch.load(CFG["baseline_ckpt"], map_location=device, weights_only=False)
ck_f = torch.load(CFG["forward_ckpt"], map_location=device, weights_only=False)
PNAMES = list(ck_b["param_names"])
G_MINS = np.asarray(ck_b["param_mins"], np.float64); G_MAXS = np.asarray(ck_b["param_maxs"], np.float64)
N_ECHO = int(ck_b["n_echo"]); SEGS = [tuple(ck_b["seg_A"]), tuple(ck_b["seg_B"]), tuple(ck_b["seg_C"])]
ESP = float(ck_b["echo_spacing_s"]); RATE_B = np.asarray(ck_b["rate_bounds"], np.float64)
DROPOUT = float(ck_b.get("dropout", 0.05)); RANGES = G_MAXS - G_MINS
DISP = {"SO2": 100.0, "CBV": 100.0, "R": 1e6, "T2": 1e3}
I_SO2 = PNAMES.index("SO2")


def new_G():
    g = MRvFBaseline(n_echo=N_ECHO, dropout=DROPOUT).to(device)
    g.load_state_dict(ck_b["model_state_dict"]); return g


G0 = new_G(); G0.eval()
for p in G0.parameters():
    p.requires_grad_(False)
F_MINS = np.asarray(ck_f["param_min"], np.float64); F_MAXS = np.asarray(ck_f["param_max"], np.float64)
_h, _l, _b = infer_gru_shape(ck_f["model_state"])
F = ForwardGRU(hidden=_h, layers=_l, bidirectional=_b, n_echoes=int(ck_f["n_echoes"])).to(device)
F.load_state_dict(ck_f["model_state"]); F.train()
for p in F.parameters():
    p.requires_grad_(False)
te_f = ck_f["te_start_ms"] + ck_f["te_spacing_ms"] * np.arange(int(ck_f["n_echoes"]))
te_norm_t = torch.from_numpy(((te_f - te_f.min()) / (te_f.max() - te_f.min() + 1e-8)).astype(np.float32)).to(device)
g_min_t = torch.tensor(G_MINS, dtype=torch.float32, device=device); g_rng_t = torch.tensor(RANGES, dtype=torch.float32, device=device)
f_min_t = torch.tensor(F_MINS, dtype=torch.float32, device=device)
f_rng_t = torch.tensor(np.maximum(F_MAXS - F_MINS, 1e-12), dtype=torch.float32, device=device)
TE_G_T = torch.arange(1, N_ECHO + 1, dtype=torch.float32, device=device) * ESP
RATE_LO_T = torch.tensor(RATE_B[:, 0], dtype=torch.float32, device=device)
RATE_HI_T = torch.tensor(RATE_B[:, 1], dtype=torch.float32, device=device)
S_SIM = np.maximum(np.load(CFG["sim_ref"])["S"], 1e-4)
LV = CFG["snr_levels"]; N_LV = len(LV)


def g_scale_to_f_scale(theta_g):
    return (theta_g * g_rng_t + g_min_t - f_min_t) / f_rng_t


def to_phys(theta_g):
    return np.asarray(theta_g, np.float64) * RANGES + G_MINS


def featurise_t(M):
    en = M / M.norm(dim=1, keepdim=True).clamp_min(1e-12)
    rates = []
    for lo, hi in SEGS:
        y = torch.log(M[:, lo:hi].clamp_min(1e-12)); te = TE_G_T[lo:hi]; xc = te - te.mean()
        rates.append(-((y - y.mean(1, keepdim=True)) @ xc) / (xc ** 2).sum())
    r = torch.stack(rates, 1)
    r = ((r - RATE_LO_T) / (RATE_HI_T - RATE_LO_T).clamp_min(1e-12)).clamp(0, 1)
    return torch.cat([en, r], 1)


def data_elementwise(theta_g, Mn):
    f = F(g_scale_to_f_scale(theta_g), te_norm_t)
    kappa = (Mn * f).sum(1, keepdim=True) / (f * f).sum(1, keepdim=True).clamp_min(1e-12)
    return (kappa * f - Mn).abs()


def predict_g(net, X, batch=None):
    batch = batch or CFG["eval_batch"]; net.eval(); out = []
    with torch.no_grad():
        for s in range(0, len(X), batch):
            out.append(net(X[s:s + batch]))
    return torch.cat(out)


def data_term_rows(theta_g, Mn, batch=None):
    batch = batch or CFG["eval_batch"]; out = []
    with torch.no_grad():
        for s in range(0, len(Mn), batch):
            out.append(data_elementwise(theta_g[s:s + batch], Mn[s:s + batch]).mean(1))
    return torch.cat(out)


# ----------------------------------------------------------------------------- geometry/preproc (copied)
def footprint_offsets(n):
    g = [((np.arange(k) + 0.5) / k - 0.5) for k in n]
    return np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3)


def resample_to(src_data, src_affine, ref_shape, ref_affine, order=1, footprint=(1, 1, 1), valid=None):
    ijk = np.stack(np.meshgrid(*[np.arange(s) for s in ref_shape[:3]], indexing="ij"), -1).reshape(-1, 3)
    M = np.linalg.inv(src_affine) @ ref_affine
    num = np.zeros(len(ijk)); den = np.zeros(len(ijk))
    srcv = np.nan_to_num(np.asarray(src_data, np.float64)) if valid is None else \
        np.where(valid, np.nan_to_num(np.asarray(src_data, np.float64)), 0.0)
    vf = None if valid is None else valid.astype(np.float64)
    for off in footprint_offsets(footprint):
        pts = (M[:3, :3] @ (ijk + off).T) + M[:3, 3:4]
        num += ndimage.map_coordinates(srcv, pts, order=order, mode="constant", cval=0.0)
        if vf is not None:
            den += ndimage.map_coordinates(vf, pts, order=order, mode="constant", cval=0.0)
    n = len(footprint_offsets(footprint))
    if vf is None:
        return (num / n).reshape(ref_shape[:3])
    val = np.where(den > 1e-6, num / np.maximum(den, 1e-12), np.nan)
    return val.reshape(ref_shape[:3]), (den / n).reshape(ref_shape[:3])


def resample_mask(img, ref_img):
    d = np.asarray(img.dataobj, np.float64); d = d[..., 0] if d.ndim == 4 else d
    return resample_to(d > 0.5, img.affine, ref_img.shape, ref_img.affine, order=1) >= 0.5


def otsu(x, nbins=256):
    h, e = np.histogram(x, nbins); c = 0.5 * (e[1:] + e[:-1]); w = np.cumsum(h); m = np.cumsum(h * c)
    wb, wf = w[:-1], w[-1] - w[:-1]; mb = m[:-1] / np.maximum(wb, 1); mf = (m[-1] - m[:-1]) / np.maximum(wf, 1)
    return c[np.argmax(wb * wf * (mb - mf) ** 2)]


def head_mask_from_gesfide(e1):
    m = e1 > otsu(e1[e1 > 0]); out = np.zeros_like(m)
    for z in range(m.shape[2]):
        lab, n = ndimage.label(ndimage.binary_opening(m[..., z], iterations=1))
        if n:
            big = np.argmax(ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))) + 1
            out[..., z] = ndimage.binary_fill_holes(lab == big)
    return out


def gauss_kernel3(sigma):
    x = np.array([-1.0, 0.0, 1.0]); g = np.exp(-x ** 2 / (2 * sigma ** 2)); k = np.outer(g, g)
    return k / k.sum()


def smooth_inplane(sig, brain):
    k = gauss_kernel3(CFG["smooth_sigma_vox"]); out = sig.copy()
    for z in range(sig.shape[2]):
        b = brain[..., z]
        if b.sum() == 0:
            continue
        for e in range(sig.shape[3]):
            s = sig[..., z, e].copy(); s[~b] = s[b].mean()
            out[..., z, e] = ndimage.convolve(s, k, mode="nearest")
    return out, float(np.sqrt((k ** 2).sum()))


def noise_sigma(sig, head):
    far = ~ndimage.binary_dilation(head, structure=np.ones((9, 9, 1)))
    bg = sig[far]; bg = bg[np.all(bg > 0, 1)]
    if len(bg) < 500:
        return np.nan, len(bg)
    return float(np.median(bg) / np.sqrt(2 * np.log(2))), len(bg)


def nearest_level(snr):
    l = np.log(np.asarray(LV, np.float64))
    return np.abs(np.log(np.maximum(snr, 1e-3))[:, None] - l[None, :]).argmin(1)


def _first(folder, pats, excl=()):
    for p in pats:
        hits = sorted(x for x in Path(folder).glob(p) if not any(w in x.name.lower() for w in excl))
        if hits:
            return hits[0]
    return None


def _tissue(folder, pats, ref):
    h = _first(folder, pats, EXCL) or _first(folder, pats)
    return None if h is None else resample_mask(nib.load(str(h)), ref)


# ----------------------------------------------------------------------------- subject loader
def load_subject(full, gesfide_file, label_maps):
    """label_maps: {name: T1-space PET SO2 path (fraction)}. Returns arrays on the GESFIDE grid,
    restricted to `pred` voxels (brain & valid echo train). Per label: so2 (clipped to G's range)
    and a validity flag (>=50 % of the GESFIDE footprint inside the PET valid set)."""
    rdir = REG / full
    gimg = nib.load(str(DERIV / full / gesfide_file))
    raw = np.asarray(gimg.dataobj, np.float32); assert raw.shape[3] == N_ECHO
    shape3 = gimg.shape[:3]
    bm = _tissue(rdir, BRAIN_GLOB, gimg); gm = _tissue(rdir, GM_GLOB, gimg); wm = _tissue(rdir, WM_GLOB, gimg)
    head = head_mask_from_gesfide(raw[..., 0]); sigma, n_bg = noise_sigma(raw, head)
    sm, kfac = smooth_inplane(raw, bm) if CFG["smooth"] else (raw, 1.0)
    sig_ok = np.all(np.isfinite(sm), -1) & np.all(sm > 0, -1)
    pred = bm & sig_ok
    out = dict(full=full, gesfide=gesfide_file, shape=shape3, affine=gimg.affine, ijk=np.argwhere(pred),
               pred=pred, S=sm[pred], snr=sm[pred][:, 0] / (sigma * kfac), gm=gm[pred], wm=wm[pred],
               brain=bm, e1=raw[..., 0], labels={}, noise_sigma=sigma)
    for name, p in label_maps.items():
        if p is None or not Path(p).exists():
            continue
        pimg = nib.load(str(p)); pso2 = np.asarray(pimg.dataobj, np.float64)
        pvalid = np.isfinite(pso2) & (pso2 > 0) & (pso2 <= 1.0)
        v, frac = resample_to(pso2, pimg.affine, shape3, gimg.affine, order=1,
                              footprint=CFG["resample_footprint"], valid=pvalid)
        ok = (frac >= 0.5) & np.isfinite(v)
        v = np.clip(v, G_MINS[I_SO2], G_MAXS[I_SO2]) if CFG["pet_so2_clip"] else v
        out["labels"][name] = dict(so2=np.where(ok, v, np.nan)[pred].astype(np.float32), ok=ok[pred])
    return out


# ----------------------------------------------------------------------------- cohort tensors + training
class Cohort:
    """All voxels of all loaded subjects in one set of tensors (as the notebook did)."""

    def __init__(self, subs):
        self.subs = subs; self.starts = {}; n0 = 0; X, Mn, snr = [], [], []
        for k, d in subs.items():
            n = len(d["S"]); self.starts[k] = (n0, n0 + n); n0 += n
            M = torch.from_numpy(d["S"]).to(device)
            X.append(featurise_t(M)); Mn.append(M / M[:, :1].clamp_min(1e-8)); snr.append(d["snr"])
        self.X = torch.cat(X); self.MN = torch.cat(Mn)
        self.LV = torch.from_numpy(nearest_level(np.concatenate(snr))).long().to(device)
        self.TH0 = predict_g(G0, self.X); self.D0 = data_term_rows(self.TH0, self.MN)

    def idx(self, k):
        return torch.arange(*self.starts[k], device=device)


def train_fold(C, train_keys, label, lam, mu, steps, seed):
    """Final-model training exactly as the notebook's train_run(train_ids, val_ids=[]): G.eval(),
    Adam lr 1e-5, subject-balanced sampling of PET-valid voxels, return the state after `steps`."""
    pet = torch.full((len(C.X),), float("nan"), device=device)
    vidx = []
    for k in train_keys:
        a, b = C.starts[k]; L = C.subs[k]["labels"][label]
        pet[a:b] = torch.from_numpy((L["so2"] - G_MINS[I_SO2]) / RANGES[I_SO2]).to(device)
        vidx.append(torch.arange(a, b, device=device)[torch.from_numpy(L["ok"]).to(device)])
    # r_data per SNR level from this fold's training voxels (label-free); s_p from simulation
    IDX_TR = torch.cat(vidx)
    pooled = C.D0[IDX_TR].mean()
    R_DATA = torch.stack([C.D0[IDX_TR][C.LV[IDX_TR] == k].mean() if (C.LV[IDX_TR] == k).sum() >= 100 else pooled
                          for k in range(N_LV)])
    S_P = torch.tensor(S_SIM, dtype=torch.float32, device=device) / \
        torch.tensor(CFG["anchor_param_mult"], dtype=torch.float32, device=device)[None, :]
    MASK = torch.zeros(4, device=device); MASK[CFG["anchor_idx"]] = 1.0

    def loss_terms(th, idx):
        li = C.LV[idx]; Sx = S_P[li]
        e = (th[:, I_SO2] - pet[idx]) / Sx[:, I_SO2]
        petl = e.abs() if CFG["pet_form"] == "l1" else nn.functional.smooth_l1_loss(
            e, torch.zeros_like(e), beta=CFG["huber_beta"], reduction="none")
        data = data_elementwise(th, C.MN[idx]).mean(1) / R_DATA[li]
        anchor = ((th - C.TH0[idx]).abs() / Sx * MASK).sum(1) / MASK.sum()
        return petl.mean(), data.mean(), anchor.mean()

    set_seed(seed)
    G = new_G(); params = [p for p in G.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=CFG["lr"])
    gen = torch.Generator(device=device); gen.manual_seed(10_000 + seed)
    pools = vidx
    st = torch.tensor([0] + list(np.cumsum([len(v) for v in pools])[:-1]), device=device)
    ln = torch.tensor([len(v) for v in pools], device=device); flat = torch.cat(pools)
    t0 = time.time(); hist = []
    for step in range(1, steps + 1):
        G.eval()
        s = torch.randint(len(pools), (CFG["batch_size"],), generator=gen, device=device)
        idx = flat[st[s] + (torch.rand(CFG["batch_size"], generator=gen, device=device) * ln[s]).long().clamp_max(ln[s] - 1)]
        th = G(C.X[idx]); p_, d_, a_ = loss_terms(th, idx)
        loss = CFG["w_pet"] * p_ + lam * d_ + mu * a_
        opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(params, CFG["grad_clip"]); opt.step()
        if step % 100 == 0:
            hist.append(dict(step=step, pet=p_.item(), data=d_.item(), anchor=a_.item()))
    G.eval()
    return G, dict(secs=time.time() - t0, hist=hist, r_data=R_DATA.cpu().tolist(), n_train_vox=int(len(flat)))


def predict_phys(net, X):
    return to_phys(predict_g(net, X).cpu().numpy())        # (n, 4) physical units (SO2 fraction)


def to_t1_nn(d, values, t1_img):
    """GESFIDE-grid voxel values -> T1 grid, nearest neighbour through world (scanner) coordinates
    (the same header alignment the abstract model used). Returns float32 T1 volume, NaN outside."""
    vol = np.full(d["shape"], np.nan, np.float32); vol[tuple(d["ijk"].T)] = values
    M = np.linalg.inv(d["affine"]) @ t1_img.affine
    return ndimage.affine_transform(vol, M[:3, :3], offset=M[:3, 3], output_shape=t1_img.shape[:3],
                                    order=0, mode="constant", cval=np.nan).astype(np.float32)
