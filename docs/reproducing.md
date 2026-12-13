# Reproducing the pipeline

The notebooks and scripts are the working research code, with local paths replaced by `/path/to/study`. Search for that string and edit it before running. The end-to-end pipeline has **not** been re-run from this cleaned copy; only the data-free checks listed in the main README have.

## Inputs per subject

| Input | Used for |
|---|---|
| T1-weighted MPRAGE | Anatomical reference and tissue masks |
| GESFIDE, 38 echoes, spin echo at 100 ms | MRvF input |
| Multi-echo GRE with real and imaginary parts, TOF venogram | Venous saturation from the sagittal sinus |
| Phase-contrast MRI at the neck | Whole-brain blood flow |
| Dynamic [¹⁵O]O₂ PET (one or two sessions) | CMRO₂ |
| Dynamic [¹⁵O]water PET | Regional blood flow |
| Haematocrit, arterial saturation | Calibration; measure these if you can |

## Expected layout

Scripts locate folders relative to the repository root, which takes the place of `code/`. All of these are ignored by git.

```
study/
  PET_MR/PET_MR_converted/<subID>/   DICOM
  PET_MR/derivatives/<subID>/        NIfTI
  code/                              this repository
    reg_out/<subID>/                 step 3 outputs
    PMROx_final/<subID>/             final PET maps in T1 space
    invivo_refine_v2/                step 4 outputs
    subsamples/, checkpoints/, baseline_results_pros/   dictionaries and weights
```

`PMROx_final/` was assembled from the step 3 outputs by a separate local step (one final calibration per subject, resampled to T1 space) that is not included here.

## Run order

1. **Simulation.** `01_simulation/run_dictgen_pros_v7.sh` with MRVox installed, then the QC notebook.
2. **Networks.** The notebooks in `02_networks`, in numbered order.
3. **PET reference.** In `03_pmrox_pet`: DICOM conversion, `01_prepare_subjects`, the PC-MRI export, `02_fsl_prep.sh` (needs FSL), then `01_prepare_subjects_tilt30` and `03_make_maps_all_subjects`. Check every mask and registration by eye.
4. **Refinement.** `04_invivo_refinement/refine_invivo.ipynb`. Set the subject lists first.
5. **Validation.** Copy `05_validation/config.example.yaml` to `config.yaml`, fill it in, then run `reg_mni_v2.sh`, `prep_gas2.sh`, `pet_maps.py`, `A2_loso.py`, `extract_roi_values.py` and `analyses.py`.
6. **Group maps.** The scripts in `06_group_oef_maps`, in numbered order.

## Key method choices

- **PET model:** reference-based PMROx, voxel-wise, 3-minute window, 6 mm smoothing.
- **Venous saturation:** only sinus segments within 30° of B0, with a local ring of tissue as the field reference.
- **Regions:** whole brain, grey matter, deep white matter and six arterial territories, always averaged over the same voxels for every method.
- **Statistics:** Bland–Altman, within-subject CV, ICC(2,1), Deming regression, repeated-measures correlation and a mixed model, with 2,000 subject-level bootstrap resamples.

## Third-party tools, not included

- [PCMCalculator](https://github.com/markvestergaard/PCMCalculator) for phase-contrast flow
- MRVox for signal simulation; `ModelPar_GESFIDE_QuasiRand.m` is a parameter file in its format
- FSL, dcm2niix and ITK-SNAP
- Digital 3D Brain MRI Arterial Territories Atlas (Liu et al., *Sci Data* 2023)

## Method references

- Li et al., *Magn Reson Med* 2012;67:808–813: cylinder approximation in susceptometry
- Miao, Nayak and Wood, *Magn Reson Med* 2019: venous saturation from susceptibility
- Narciso et al., *Phys Med Biol* 2021, and Deller et al., *J Cereb Blood Flow Metab* 2026: reference-based CMRO₂
- Bland and Altman, *Lancet* 1986; Shrout and Fleiss, *Psychol Bull* 1979; Bakdash and Marusich, *Front Psychol* 2017: agreement statistics
