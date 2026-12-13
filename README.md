# PET-informed refinement of deep-learning MR vascular fingerprinting

Can brain blood oxygenation measured with [¹⁵O] PET teach an MRI-only network to do better?

MR vascular fingerprinting (MRvF) estimates oxygen saturation (SO₂), blood volume (CBV), vessel radius (R) and T₂ from one GESFIDE scan. A network trained only on simulated signals (**G0**) is badly biased in real brains. This project fine-tunes it with simultaneous PET/MR data, while a frozen forward model keeps its predictions consistent with the measured MRI signal.

> **Status:** research in progress, small cohort (n = 9). Not for clinical use. This repository holds code, cohort-level statistics and example brain-map figures. **No image data files, per-subject tables, subject IDs, scan dates or trained weights are included.**

## Workflow

```mermaid
flowchart LR
  A["MRvox simulation<br/>SO₂, CBV, R, T₂ → signal"] --> B["Inverse network G0<br/>signal → parameters"]
  A --> C["Forward model F<br/>parameters → signal"]
  D["[¹⁵O]O₂ + [¹⁵O]water PET<br/>PC-MRI, susceptometry"] --> E["PMROx maps<br/>CBF, CMRO₂, OEF, SO₂"]
  B --> G["In-vivo refinement<br/>only G is updated"]
  C --> G
  E --> G
  H["GESFIDE MRI"] --> G
  G --> I["Held-out validation"]
```

| Step | Folder | What it does |
|---|---|---|
| 1 | [`01_simulation`](01_simulation) | Builds and checks the signal dictionary (MATLAB, MRVox) |
| 2 | [`02_networks`](02_networks) | Trains G0 (CNN) and F (bidirectional GRU), then tests refinement in simulation |
| 3 | [`03_pmrox_pet`](03_pmrox_pet) | Turns DICOM into voxel-wise CBF, CMRO₂, OEF and SO₂ reference maps |
| 4 | [`04_invivo_refinement`](04_invivo_refinement) | Refines G with PET, signal and anchor losses |
| 5 | [`05_validation`](05_validation) | Leave-one-subject-out (LOSO) predictions and agreement statistics |
| 6 | [`06_group_oef_maps`](06_group_oef_maps) | Registers OEF maps to MNI space and averages them |

The refinement loss is

$$L = \underbrace{|\widehat{SO_2} - SO_2^{PET}|}_{\text{PET}} + \lambda\,\underbrace{|\kappa F(\hat\theta) - S|}_{\text{MRI signal}} + \mu\,\underbrace{|\hat\theta - \hat\theta_0|_{CBV,R,T_2}}_{\text{anchor to G0}}, \qquad \lambda = 1.5,\ \mu = 0.05$$

(each term is normalised; details are in the notebook). PET is needed only for training. Inference uses MRI alone.

## Findings so far

**Refinement removes most of G0's error, but a simple recalibration removes about as much. What refinement adds is the regional pattern within each brain.**

### PET/MR Multimodal MRvF: brain maps

![PET/MR Multimodal MRvF: held-out healthy subject](results/figures/PET-MR_Multimodal_MRvF_1_heldout_healthy.png)

*One healthy subject whose PET was not used in training. G0 SO₂ is noisy and far too low in places. Refined SO₂ is close to PET but smoother and flatter. More maps are in [`docs/findings.md`](docs/findings.md#petmr-multimodal-mrvf-brain-maps).*

### Accuracy and regional pattern

![Refined vs baselines](results/figures/validation_vs_baselines.png)

*LOSO, n = 9. Dots are estimates and bars are 95% bootstrap intervals.*

- **Lower error.** Grey-matter SO₂ error against PET falls from 12.0 to 4.2 percentage points. A linear rescale of G0, which in practice predicts a constant, reaches 4.5.
- **Regional pattern recovered, but compressed.** Within-subject correlation with PET is 0.58 for the refined model and about −0.5 for every baseline. A 1-point regional difference on PET appears as only about 0.16 points.
- **Repeatable.** Grey-matter scan–rescan variation is 1.0%, the same as PET and down from 18.5% for G0. Part of this is because the refined output varies little.
- **Not interchangeable with PET.** Limits of agreement are about 5 times wider than PET against itself.
- **No detectable tracking of differences between people.** The between-subject slope is −0.02 [−0.22, 0.11].

Full results, the ablation and the limitations are in [`docs/findings.md`](docs/findings.md).

## Try it without any data

These run on synthetic phantoms or on the published tables:

```bash
pip install -r requirements.txt
python tests/test_sss_tilt_phantom.py        # sinus-tilt masking
python tests/test_qsm_dipole_phantom.py      # susceptibility inversion
pytest 05_validation/lib/test_metrics.py     # agreement statistics
python results/make_figures.py               # redraw the three summary figures
```

Everything else needs your own PET/MR data. See [`docs/reproducing.md`](docs/reproducing.md) for the inputs, folder layout and run order.

## Data availability

Human imaging data are not distributed here. The brain maps are figures only, with identifiers removed. Imaging files stay private, and `.gitignore` blocks common imaging formats. Notebooks have had all outputs removed, and subject IDs in the code are neutral placeholders (`sub-01`, …).

## License

No open-source license has been chosen yet, so all rights are reserved. Please contact the repository owner before reusing the code.
