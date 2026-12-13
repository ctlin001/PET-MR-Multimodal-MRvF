#!/usr/bin/env bash
# =============================================================================
# 02_fsl_prep.sh -- every FSL-dependent intermediate for the PMROx pipeline.
#
#   bash 02_fsl_prep.sh                 # all subjects that have a manifest.json
#   bash 02_fsl_prep.sh sub-06   # one (or several) subjects
#
# Run 01_prepare_subjects.ipynb first: this script reads reg_out/<subID>/manifest.json.
#
# Environment (all optional):
#   STANFORD=~/stanford      Stanford root (parent of code/ and PET_MR/)
#   SCANS="gas_1 water_1"    PET sessions to prepare; add gas_2 for test-retest
#   FORCE=1                  rebuild outputs that already exist
#   REG_MODE=sqform|search   PET->T1 registration start: scanner coordinates (default)
#                            or FLIRT's full search
#   KEEP_GOING=1             on a failed subject, continue with the next one (default 1)
#
# Writes into reg_out/<subID>/ :
#   t1_raw, t1_brain, mask_{wholebrain,gm,wm,wmdeep}_t1native        (BET + FAST)
#   <scan>_ref_mean, <scan>_to_t1.mat, <scan>_t1_to_pet.mat, <scan>_ref_in_t1
#   <scan>_mask_{wb,gm,wm,wmdeep}_native, <scan>_tac_{wb,gm,wm,wmdeep}.txt
#   <scan>_4d_smooth, water_to_gas.mat, voxelwise_inputs.json
#   qsm_brainmask                                                     (BET on the QSM last echo)
#   fsl_prep_qc.json, fsl_prep.log
#
# Conventions kept from the earlier pipeline:
#   * PET registers ONTO T1 (one T1, many sessions). Masks go T1 -> PET; the 4D PET
#     is never resampled, and TACs are read from the original file.
#   * Fine T1 masks onto the coarse PET grid use trilinear + 0.5 threshold, not
#     nearest neighbour (NN punches holes where cortex and CSF interleave).
#   * water -> gas is composed through T1, never registered directly.
#   * Nothing that already exists is rebuilt unless FORCE=1.
# =============================================================================
set -uo pipefail

STANFORD="${STANFORD:-$HOME/stanford}"
SCANS="${SCANS:-gas_1 water_1}"
FORCE="${FORCE:-0}"
REG_MODE="${REG_MODE:-sqform}"
KEEP_GOING="${KEEP_GOING:-1}"
REG_OUT="$STANFORD/code/reg_out"

command -v flirt >/dev/null   || { echo "FATAL: FSL is not on PATH (flirt not found)" >&2; exit 1; }
command -v python3 >/dev/null || { echo "FATAL: python3 not found" >&2; exit 1; }
[ -d "$REG_OUT" ] || { echo "FATAL: $REG_OUT not found. Set STANFORD=... or run 01_prepare_subjects.ipynb first." >&2; exit 1; }
export FSLOUTPUTTYPE=NIFTI_GZ

if [ "$#" -gt 0 ]; then
  SUBJECTS=("$@")
else
  SUBJECTS=()
  for d in "$REG_OUT"/*/; do
    [ -f "${d}manifest.json" ] && SUBJECTS+=("$(basename "$d")")
  done
fi
[ "${#SUBJECTS[@]}" -gt 0 ] || { echo "FATAL: no subjects with a manifest.json under $REG_OUT" >&2; exit 1; }

# ---- helpers ----------------------------------------------------------------
need () {   # need <file> : true when the output must be (re)built
  [ "$FORCE" = "1" ] || [ ! -f "$1" ]
}
jget () {   # jget <dotted.key> : value from ./manifest.json, empty if absent/null
  python3 - "$1" <<'PY'
import json, sys
v = json.load(open("manifest.json"))
for k in sys.argv[1].split("."):
    v = v.get(k) if isinstance(v, dict) else None
    if v is None:
        break
print("" if v is None else v)
PY
}
vol_ml () { fslstats "$1" -V | awk '{printf "%.1f", $2/1000}'; }
nvox ()   { fslstats "$1" -V | awk '{print $1}'; }
qc () {     # qc <key> <value> : record one entry in fsl_prep_qc.json
  python3 - "$1" "$2" <<'PY'
import json, os, sys
p = "fsl_prep_qc.json"
d = json.load(open(p)) if os.path.exists(p) else {}
v = sys.argv[2]
try:
    v = float(v) if "." in v else int(v)
except ValueError:
    pass
d[sys.argv[1]] = v
json.dump(d, open(p, "w"), indent=2)
PY
}
xfm_diff () {  # xfm_diff <A.mat> <B.mat> <ref image> : "angle_deg shift_mm" of A relative to B at the ref centre
  python3 - "$1" "$2" "$(fslval "$3" dim1)" "$(fslval "$3" dim2)" "$(fslval "$3" dim3)" \
            "$(fslval "$3" pixdim1)" "$(fslval "$3" pixdim2)" "$(fslval "$3" pixdim3)" <<'PY'
import sys, numpy as np
A, B = np.loadtxt(sys.argv[1]), np.loadtxt(sys.argv[2])
d = [float(x) for x in sys.argv[3:9]]
c = np.array([d[0]*d[3]/2, d[1]*d[4]/2, d[2]*d[5]/2, 1.0])
D = A @ np.linalg.inv(B)
ang = np.degrees(np.arccos(np.clip((np.trace(D[:3, :3]) - 1) / 2, -1, 1)))
print(f"{ang:.2f} {np.linalg.norm((D @ c - c)[:3]):.2f}")
PY
}

# ---- one subject -------------------------------------------------------------
prep_subject () {
  local S="$1"
  local OUT="$REG_OUT/$S"
  [ -f "$OUT/manifest.json" ] || { echo "FATAL: $OUT/manifest.json missing -- run 01_prepare_subjects.ipynb" >&2; return 1; }
  cd "$OUT" || return 1
  local TMP; TMP="$(mktemp -d)"
  # prep_subject runs in its own subshell (see main loop); expand TMP now, it is a local
  # shellcheck disable=SC2064
  trap "rm -rf '$TMP'" EXIT

  echo
  echo "######################################################################"
  echo "#  $S"
  echo "######################################################################"

  local FWHM WMPROB ERODE SIGMA
  FWHM="$(jget settings.smoothing_fwhm_mm)";  FWHM="${FWHM:-6.0}"
  WMPROB="$(jget settings.wm_deep_prob)";     WMPROB="${WMPROB:-0.9}"
  ERODE="$(jget settings.wm_deep_erode_mm)";  ERODE="${ERODE:-3}"
  SIGMA="$(python3 -c "print(f'{float($FWHM)/2.354820045:.4f}')")"

  # ===========================================================================
  # A. T1 masks: BET -> FAST -> GM / WM / WM_deep, all in T1-native space
  # ===========================================================================
  local T1REL; T1REL="$(jget nifti.t1)"
  [ -n "$T1REL" ] || { echo "FATAL: no T1 in the manifest" >&2; return 1; }
  local T1="$STANFORD/$T1REL"
  [ -f "$T1" ] || { echo "FATAL: T1 not found: $T1" >&2; return 1; }

  echo "--- A. T1 masks ---"
  # Clean copy first: vendor names contain parentheses/spaces that break FSL's wrappers.
  if need t1_raw.nii.gz; then
    if [[ "$T1" == *.nii.gz ]]; then cp "$T1" t1_raw.nii.gz; else fslmaths "$T1" t1_raw.nii.gz; fi
  fi
  if need t1_brain_mask.nii.gz; then
    echo "  BET (neck clean-up, slow) ..."
    bet t1_raw.nii.gz t1_brain -m -R -f 0.4 -B || true
    if [ ! -f t1_brain_mask.nii.gz ]; then
      echo "  BET -B gave no mask; retrying without -B"
      bet t1_raw.nii.gz t1_brain -m -R -f 0.4 || true
    fi
    [ -f t1_brain_mask.nii.gz ] || { echo "FATAL: BET produced no mask" >&2; return 1; }
  fi
  need mask_wholebrain_t1native.nii.gz && fslmaths t1_brain_mask.nii.gz -bin mask_wholebrain_t1native.nii.gz
  if need t1_fast_pve_2.nii.gz; then
    echo "  FAST (slow: several minutes) ..."
    fast -t 1 -n 3 -H 0.1 -I 4 -l 20.0 -B -o t1_fast t1_brain.nii.gz >/dev/null
    [ -f t1_fast_pve_2.nii.gz ] || { echo "FATAL: FAST produced no pve maps" >&2; return 1; }
  fi
  need mask_gm_t1native.nii.gz && fslmaths t1_fast_pve_1.nii.gz -thr 0.5 -bin mask_gm_t1native.nii.gz
  need mask_wm_t1native.nii.gz && fslmaths t1_fast_pve_2.nii.gz -thr 0.5 -bin mask_wm_t1native.nii.gz
  if need mask_wmdeep_t1native.nii.gz; then
    fslmaths t1_fast_pve_2.nii.gz -thr "$WMPROB" -bin -kernel sphere "$ERODE" -ero "$TMP/wmd"
    # tilt30 fix: on this machine, the `cluster` binary on PATH is not FSL's image-cluster
    # tool (it expects a <graphfile> and rejects --in/--thresh/...), so the largest-component
    # step below fails here under set -e and would abort the rest of this subject (PET
    # registration, TACs, smoothing, QSM brain mask) -- not just the wmdeep mask. Make it
    # non-fatal and fall back to the eroded mask as-is; behaviour is unchanged on any system
    # where `cluster` is the real FSL tool.
    if cluster --in="$TMP/wmd" --thresh=0.5 --connectivity=26 --no_table --oindex="$TMP/wmd_idx" >/dev/null 2>&1; then
      local MAXI; MAXI="$(fslstats "$TMP/wmd_idx" -R | awk '{print $2}')"
      fslmaths "$TMP/wmd_idx" -thr "$MAXI" -bin mask_wmdeep_t1native.nii.gz
    else
      echo "  !! cluster (largest-component) unavailable on this system -- using the eroded mask as-is"
      fslmaths "$TMP/wmd" -bin mask_wmdeep_t1native.nii.gz
    fi
  fi
  local VWB VGM VWM VWD FRAC
  VWB="$(vol_ml mask_wholebrain_t1native.nii.gz)"; VGM="$(vol_ml mask_gm_t1native.nii.gz)"
  VWM="$(vol_ml mask_wm_t1native.nii.gz)";         VWD="$(vol_ml mask_wmdeep_t1native.nii.gz)"
  FRAC="$(python3 -c "print(f'{100*$VWD/max($VWM,1e-6):.1f}')")"
  printf "  whole brain %s mL | GM %s mL | WM %s mL | WM_deep %s mL (%s%% of WM)\n" "$VWB" "$VGM" "$VWM" "$VWD" "$FRAC"
  qc brain_ml "$VWB"; qc gm_ml "$VGM"; qc wm_ml "$VWM"; qc wmdeep_ml "$VWD"; qc wmdeep_pct_of_wm "$FRAC"
  python3 - "$VWB" "$FRAC" <<'PY'
import sys
wb, fr = float(sys.argv[1]), float(sys.argv[2])
if not 900 <= wb <= 1900:
    print(f"  !! whole-brain mask is {wb:.0f} mL (expect ~1200-1700). BET has produced a half-brain mask on this cohort before: CHECK IT.")
if not 10 <= fr <= 30:
    print(f"  !! WM_deep is {fr:.1f}% of WM (expect ~12-30%). Change settings.wm_deep_erode_mm and re-run with FORCE=1 if needed.")
PY
  cat > mask_provenance.json <<EOF
{
  "subject": "$S",
  "t1": "$T1REL",
  "method": "FSL BET -R -f 0.4 -B; FAST -t 1 -n 3 -H 0.1 -I 4 -l 20.0 -B",
  "gm": "pve_1 > 0.5",
  "wm": "pve_2 > 0.5",
  "wm_deep": "pve_2 > $WMPROB, eroded by sphere ${ERODE} mm, largest component",
  "wm_deep_fraction_of_wm_pct": $FRAC
}
EOF

  # ===========================================================================
  # B. each PET session: reference -> registration -> masks on the PET grid -> TACs -> smoothed 4D
  # ===========================================================================
  local SCAN
  for SCAN in $SCANS; do
    local PREL; PREL="$(jget "nifti.$SCAN")"
    if [ -z "$PREL" ]; then
      echo "--- B. $SCAN: not in the manifest, skipped ---"
      continue
    fi
    local PET4D="$STANFORD/$PREL"
    [ -f "$PET4D" ] || { echo "FATAL: $SCAN 4D not found: $PET4D" >&2; return 1; }
    local N; N="$(fslnvols "$PET4D")"
    echo "--- B. $SCAN: $(basename "$PET4D") ($N frames) ---"
    [ "$N" -ge 2 ] || { echo "FATAL: $SCAN has $N frame(s): this is a static recon, not the dynamic series" >&2; return 1; }
    if [ -f "${SCAN}_frame_timing.csv" ]; then
      local NT; NT="$(($(grep -c . "${SCAN}_frame_timing.csv" || true) - 1))"
      [ "$NT" -eq "$N" ] || { echo "FATAL: ${SCAN}_frame_timing.csv has $NT rows but the PET has $N frames" >&2; return 1; }
    else
      echo "  !! ${SCAN}_frame_timing.csv is missing (01_prepare_subjects.ipynb writes it); the map notebook will stop without it"
    fi

    need "${SCAN}_ref_mean.nii.gz" && fslmaths "$PET4D" -Tmean "${SCAN}_ref_mean.nii.gz"

    if need "${SCAN}_to_t1.mat"; then
      # scanner-coordinate alignment: simultaneous PET/MR, so this is already close
      flirt -in "${SCAN}_ref_mean.nii.gz" -ref t1_brain.nii.gz -usesqform -applyxfm \
            -omat "${SCAN}_hdr_to_t1.mat" -out "$TMP/hdr_in_t1" >/dev/null
      if [ "$REG_MODE" = "search" ]; then
        flirt -in "${SCAN}_ref_mean.nii.gz" -ref t1_brain.nii.gz -dof 6 \
              -cost normmi -searchcost normmi -omat "${SCAN}_to_t1.mat" -out "${SCAN}_ref_in_t1.nii.gz"
      else
        flirt -in "${SCAN}_ref_mean.nii.gz" -ref t1_brain.nii.gz -dof 6 -usesqform -nosearch \
              -cost normmi -searchcost normmi -omat "${SCAN}_to_t1.mat" -out "${SCAN}_ref_in_t1.nii.gz"
      fi
      [ -s "${SCAN}_to_t1.mat" ] || { echo "FATAL: flirt wrote no transform for $SCAN" >&2; return 1; }
      # divergence guard: FLIRT has run away on this cohort (thin PET slab vs whole-head T1)
      local ANG SHIFT REGSRC="flirt_6dof_normmi_${REG_MODE}"
      read -r ANG SHIFT <<<"$(xfm_diff "${SCAN}_to_t1.mat" "${SCAN}_hdr_to_t1.mat" t1_brain.nii.gz)"
      echo "  registration vs scanner coordinates: rotation ${ANG} deg, shift ${SHIFT} mm at the T1 centre"
      if python3 -c "import sys; sys.exit(0 if (float('$ANG') > 15 or float('$SHIFT') > 30) else 1)"; then
        echo "  !! registration moved implausibly far for a simultaneous PET/MR session -> DIVERGED."
        echo "  !! Falling back to the scanner-coordinate transform. Inspect ${SCAN}_ref_in_t1.nii.gz over t1_brain.nii.gz."
        cp "${SCAN}_hdr_to_t1.mat" "${SCAN}_to_t1.mat"
        flirt -in "${SCAN}_ref_mean.nii.gz" -ref t1_brain.nii.gz -applyxfm -init "${SCAN}_to_t1.mat" \
              -out "${SCAN}_ref_in_t1.nii.gz"
        REGSRC="scanner_coordinates_fallback"
      fi
      qc "${SCAN}_registration" "$REGSRC"; qc "${SCAN}_reg_rotation_deg" "$ANG"; qc "${SCAN}_reg_shift_mm" "$SHIFT"
      rm -f "${SCAN}_t1_to_pet.mat"
    fi
    if need "${SCAN}_t1_to_pet.mat"; then
      convert_xfm -omat "${SCAN}_t1_to_pet.mat" -inverse "${SCAN}_to_t1.mat"
      # a new transform invalidates everything resliced with the old one
      rm -f "${SCAN}"_mask_*_native.nii.gz "${SCAN}"_tac_*.txt water_to_gas.mat
    fi
    need "${SCAN}_ref_in_t1.nii.gz" && \
      flirt -in "${SCAN}_ref_mean.nii.gz" -ref t1_brain.nii.gz -applyxfm -init "${SCAN}_to_t1.mat" \
            -out "${SCAN}_ref_in_t1.nii.gz"

    local M TAG V L
    for M in wholebrain gm wm wmdeep; do
      TAG="$M"; [ "$M" = "wholebrain" ] && TAG=wb
      if need "${SCAN}_mask_${TAG}_native.nii.gz"; then
        flirt -in "mask_${M}_t1native.nii.gz" -ref "${SCAN}_ref_mean.nii.gz" \
              -applyxfm -init "${SCAN}_t1_to_pet.mat" -interp trilinear -out "$TMP/m_${TAG}"
        fslmaths "$TMP/m_${TAG}" -thr 0.5 -bin "${SCAN}_mask_${TAG}_native.nii.gz"
        rm -f "${SCAN}_tac_${TAG}.txt"
      fi
      V="$(nvox "${SCAN}_mask_${TAG}_native.nii.gz")"
      [ "$V" -gt 0 ] || { echo "FATAL: ${SCAN} ${TAG} mask is EMPTY on the PET grid -- registration failed" >&2; return 1; }
      # TAC from the ORIGINAL 4D, never a resampled copy
      need "${SCAN}_tac_${TAG}.txt" && fslstats -t "$PET4D" -k "${SCAN}_mask_${TAG}_native.nii.gz" -m > "${SCAN}_tac_${TAG}.txt"
      L="$(grep -c . "${SCAN}_tac_${TAG}.txt" || true)"
      printf "  %-7s %8s voxels   TAC %s frames\n" "$TAG" "$V" "$L"
      [ "$L" -eq "$N" ] || { echo "FATAL: ${SCAN}_tac_${TAG}.txt has $L rows but the PET has $N frames" >&2; return 1; }
    done

    # Smooth BEFORE integrating: smoothing the maps afterwards would mix voxels that
    # have already been through the nonlinear num/den division.
    if need "${SCAN}_4d_smooth.nii.gz"; then
      echo "  smoothing ${FWHM} mm FWHM (slow) ..."
      fslmaths "$PET4D" -s "$SIGMA" "${SCAN}_4d_smooth.nii.gz" -odt float
    fi
  done

  # ===========================================================================
  # C. water -> gas, composed through T1
  # ===========================================================================
  if [ -f water_1_t1_to_pet.mat ] && [ -f gas_1_t1_to_pet.mat ]; then
    echo "--- C. water -> gas ---"
    need water_to_gas.mat && convert_xfm -omat water_to_gas.mat -concat gas_1_t1_to_pet.mat water_1_to_t1.mat
    python3 - <<'PY'
import numpy as np
M = np.loadtxt("water_to_gas.mat"); R, t = M[:3, :3], M[:3, 3]
ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
print(f"  rotation {ang:.1f} deg, translation {np.abs(t).max():.0f} mm max")
print("  same session, subject not repositioned -> near-identity, as expected."
      if ang < 10 and np.abs(t).max() < 25 else
      "  *** TOO LARGE for a within-session transform: one PET->T1 registration diverged.\n"
      "      Fix it before trusting the maps. ***")
PY
    cat > voxelwise_inputs.json <<EOF
{
  "subject": "$S",
  "gas_4d_raw": "$(jget nifti.gas_1)",
  "water_4d_raw": "$(jget nifti.water_1)",
  "gas_4d_smooth": "gas_1_4d_smooth.nii.gz",
  "water_4d_smooth": "water_1_4d_smooth.nii.gz",
  "water_to_gas_mat": "water_to_gas.mat",
  "smoothing_fwhm_mm": $FWHM,
  "raw_paths_relative_to": "Stanford root"
}
EOF
  else
    echo "--- C. water -> gas: SKIPPED (needs both gas_1 and water_1). No maps for this subject. ---"
  fi

  # ===========================================================================
  # D. QSM brain mask for the SvO2 notebook (BET on the last echo, eroded twice)
  # ===========================================================================
  if [ -f qsm_magnitude_lastecho.nii.gz ]; then
    echo "--- D. QSM brain mask ---"
    if need qsm_brainmask.nii.gz; then
      bet qsm_magnitude_lastecho.nii.gz "$TMP/qsm_brain" -m -R -f 0.4 -Z || true
      if [ -f "$TMP/qsm_brain_mask.nii.gz" ]; then
        fslmaths "$TMP/qsm_brain_mask.nii.gz" -ero -ero -bin qsm_brainmask.nii.gz
      else
        echo "  !! BET produced no mask on the QSM magnitude; the SvO2 notebook will use its crude fallback mask"
      fi
    fi
    if [ -f qsm_brainmask.nii.gz ]; then
      local VQ; VQ="$(vol_ml qsm_brainmask.nii.gz)"
      echo "  qsm_brainmask $VQ mL"
      qc qsm_brainmask_ml "$VQ"
      python3 -c "
v = float('$VQ')
if not 500 <= v <= 1700:
    print(f'  !! {v:.0f} mL is outside 500-1700 mL. BET has grabbed scalp / half a brain on QSM data before: CHECK IT.')"
    fi
  else
    echo "--- D. QSM brain mask: SKIPPED (qsm_magnitude_lastecho.nii.gz not made by 01_prepare_subjects.ipynb) ---"
  fi
  [ -f sss_mask_qsm_space.nii.gz ] || echo "  !! sss_mask_qsm_space.nii.gz is missing: SvO2 cannot be measured (maps fall back to an assumed OEF)"

  qc finished "$(date '+%Y-%m-%d %H:%M:%S')"
  echo "=== $S done. Check before trusting:"
  echo "    fsleyes t1_raw.nii.gz mask_gm_t1native.nii.gz -cm red mask_wmdeep_t1native.nii.gz -cm blue"
  echo "    fsleyes t1_brain.nii.gz gas_1_ref_in_t1.nii.gz -cm hot -a 50"
  echo "    fsleyes qsm_magnitude_lastecho.nii.gz qsm_brainmask.nii.gz -cm red -a 40 sss_mask_qsm_space.nii.gz -cm green"
}

# ---- main loop ----------------------------------------------------------------
OK=(); BAD=()
for S in "${SUBJECTS[@]}"; do
  mkdir -p "$REG_OUT/$S"
  # subshell + set -e: an unexpected FSL failure stops this subject, not the whole run
  ( set -e; prep_subject "$S" ) 2>&1 | tee -a "$REG_OUT/$S/fsl_prep.log"
  RC="${PIPESTATUS[0]}"
  if [ "$RC" -eq 0 ]; then
    OK+=("$S")
  else
    BAD+=("$S")
    [ "$KEEP_GOING" = "1" ] || break
  fi
done

echo
echo "======================================================================"
echo "finished: ${#OK[@]} ok, ${#BAD[@]} failed"
[ "${#OK[@]}"  -gt 0 ] && echo "  ok    : ${OK[*]}"
[ "${#BAD[@]}" -gt 0 ] && echo "  FAILED: ${BAD[*]}   (see reg_out/<subID>/fsl_prep.log)"
echo "Next: 03_make_maps_all_subjects.ipynb, or open the notebooks in reg_out/<subID>/."
[ "${#BAD[@]}" -eq 0 ]
