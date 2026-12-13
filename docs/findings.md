# Findings so far

All MRvF numbers come from models that never saw the tested subject's PET. SO₂ is in percentage points. Square brackets are 95% subject-level bootstrap intervals. The tables behind every number are in [`results/tables`](../results/tables).

## 1. In simulation, G0 works, and noise limits it

| Condition | SO₂ RMSE (%) | CBV RMSE (%) | R RMSE (µm) | T₂ RMSE (ms) |
|---|---|---|---|---|
| Noise-free | 8.5 | 2.7 | 3.8 | 6.1 |
| SNR 150 | 9.5 | 2.8 | 4.4 | 7.3 |
| SNR 50 | 13.4 | 3.1 | 5.6 | 10.8 |
| SNR 20 | 17.8 | 3.4 | 6.2 | 14.8 |

![RMSE vs SNR](../results/figures/sim_rmse_vs_snr.png)

At SNR 50, T₂ (R² 0.94) and SO₂ (0.79) are recovered well, CBV (0.54) moderately and vessel radius (0.30) poorly.

![Predicted vs true](../results/figures/sim_scatter_snr50.png)

## 2. In vivo, G0 is strongly biased

G0 underestimates SO₂ against PET by about 22 points on average, and its grey–white contrast has the wrong sign in all nine subjects. A constant shift cannot correct that.

## 3. PET supervision lowers the error; the other two terms keep the solution physical

![Ablation](../results/figures/ablation.png)

| Training loss | SO₂ MAE | Signal misfit (G0 = 1) | Voxels with a parameter at its limit |
|---|---|---|---|
| G0, no refinement | 29.4 ± 3.5 | 1.00 | 13% |
| PET only | 5.6 ± 2.3 | 4.36 | 10% |
| PET + anchor | 5.6 ± 2.3 | 1.28 | 10% |
| PET + signal | 5.5 ± 2.3 | 0.79 | 97% |
| **Full** | **5.5 ± 2.3** | **0.79** | **22%** |

Mean ± SD over 9 held-out subjects (7 cross-validation folds and 2 test subjects), voxel-wise. The signal and anchor terms barely change SO₂ accuracy. Their value is that the refined parameters still explain the measured MRI signal without running to the edge of the allowed range.

## 4. Validation against PET

![Repeatability and agreement](../results/figures/repeatability_and_agreement.png)

| Question | Result | Answer |
|---|---|---|
| How repeatable is PET? | Grey-matter wCV 0.95% [0.35, 1.43], n = 8 | Very, but this is optimistic (see limitations) |
| Does refined MRvF agree with PET as well as PET agrees with itself? | Limits of agreement 16.9 vs 3.2 points, ratio 5.3 [2.6, 14.6] | No |
| Is refined MRvF repeatable? | wCV 1.0% [0.5, 1.4] vs 18.5% for G0, n = 7 | Yes, partly because its output varies little |
| Did it memorise one PET scan's noise? | Label-swap slope 0.14 [0.01, 0.68]; 1 would mean memorised | No sign of it |
| Does it beat simple baselines on error? | MAE 4.2 vs 4.5 for a linear rescale | Not meaningfully |
| Does it follow regional differences within a person? | r = 0.58 [0.45, 0.73], slope 0.16 [0.11, 0.21] | Yes, but compressed about 6-fold |
| Does it follow PET voxel by voxel? | Median r = 0.22 (range 0.05 to 0.34) | Weakly |
| Does it follow differences between people? | Slope −0.02 [−0.22, 0.11], n = 9 | Not shown |

## PET/MR Multimodal MRvF: brain maps

**Held-out subjects.** PET from these two subjects was not used in training. The refined maps come from MRI alone.

![PET/MR Multimodal MRvF: held-out healthy subject](../results/figures/PET-MR_Multimodal_MRvF_1_heldout_healthy.png)

![PET/MR Multimodal MRvF: held-out patient](../results/figures/PET-MR_Multimodal_MRvF_2_heldout_patient.png)

The patient maps are an example of the output, not a clinical finding.

**PET reference.** Blood flow, oxygen metabolism, oxygen extraction and SO₂ in one healthy subject.

![PET/MR Multimodal MRvF: PET reference maps](../results/figures/PET-MR_Multimodal_MRvF_3_PET_reference_maps.png)

**Group maps.** Oxygen extraction fraction (OEF) averaged over the 7 healthy subjects, shown on the MNI152 template. The model had seen PET from 6 of these 7 during training, so these maps illustrate the pattern and do not test accuracy.

![PET/MR Multimodal MRvF: group-mean OEF](../results/figures/PET-MR_Multimodal_MRvF_4_group_mean_OEF.png)

![PET/MR Multimodal MRvF: group-mean OEF slices](../results/figures/PET-MR_Multimodal_MRvF_5_group_mean_OEF_slices.png)

![PET/MR Multimodal MRvF: group variability](../results/figures/PET-MR_Multimodal_MRvF_6_group_variability.png)

MRvF varies much less than PET, both across the brain and between subjects. This is the same compression described above.

## 5. Interpretation

The large drop in error is mostly a correction of G0's overall bias. Pulling predictions toward the average PET value is enough to achieve it, so error alone is not evidence that the network learned physiology. The within-subject regional association is, because none of the baselines produces it. The next target is a wider range of predictions, not a lower average error.

## Limitations

- **Small cohort.** Nine subjects, including two patients. Intervals are wide.
- **PET test–retest is optimistic.** Both PET sessions share one water scan, one flow measurement and one venous-saturation calibration, so the whole-brain level is largely forced to agree.
- **Placeholder physiology.** Haematocrit (0.43) and arterial saturation (0.98) were assumed, not measured. In one subject each, whole-brain flow and whole-brain OEF were also substituted.
- **Tuning overlap.** λ, μ and the step count were chosen on seven of the same subjects and not retuned inside each fold, so LOSO results may be slightly optimistic. LOSO used one random seed.
- **Simulation–in vivo trade-off.** Refinement makes the network worse on simulated signals: SO₂ RMSE at SNR 150 rises from 9.5 to 28.5 points. The refined model is adapted to in-vivo data and is not a better general inverse model.
- **Coverage.** MRvF covers a 48 mm slab, with few cortical voxels.
- **Abnormal scan.** One repeat MRI session had an abnormal signal decay. It was kept as planned; excluding it lowers G0's grey-matter wCV to 6.6% and leaves the refined model unchanged.
- **Patient analysis not done.** Lesion masks still need expert review, so no patient findings are reported.
