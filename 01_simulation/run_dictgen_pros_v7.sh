#!/bin/bash
#PBS -N mrvf_dictgen_pros
#PBS -o /path/to/cluster/logs/dictgen_pros_v7.out
#PBS -e /path/to/cluster/logs/dictgen_pros_v7.err
#PBS -l nodes=1:ppn=16
#PBS -l mem=90gb
#PBS -l walltime=48:00:00
#PBS -q default

# ══════════════════════════════════════════════════════════════════════
#  PROSPECTIVE (38-echo) MRvF dictionary — v7
#
#  CHANGES FROM v6
#  ---------------
#  1. OVERWRITE BY DEFAULT. Every step runs every time and clobbers its
#     output. The mtime-based skipping is gone. Set SKIP_EXISTING=1 to
#     restore v6 behaviour for a quick partial rerun.
#
#  2. STALE OUTPUTS ARE DELETED UP FRONT, before any MATLAB runs. If the
#     job dies mid-way you are left with nothing rather than a mix of
#     old and new .mat files that looks complete.
#
#  3. CHUNK FRESHNESS GUARD (the important one). v6 could not tell the
#     difference between "chunks are current" and "chunks were never
#     regenerated". It now compares chunk mtimes against the ModelPar
#     file and ABORTS if any chunk predates it -- i.e. if the chunks were
#     simulated under an older parameter range. This is the exact failure
#     that produced 975,001 rows instead of 1,500,000.
#
#  4. Exactly one *_dico.json per chunk directory is now enforced.
#
#  Pipeline: verify chunks -> wipe outputs -> concat -> assert -> interp
#            150->38 -> Rician noise.
# ══════════════════════════════════════════════════════════════════════

set -u

# ── Paths ─────────────────────────────────────────────────────────────
MATLAB_ROOT="/data/Grouped/matlab2021ac"
CODE_DIR="/path/to/cluster/code"
OUT_DIR="/path/to/cluster/code/subsamples"
CHUNK_DIR="$OUT_DIR/chunks"
LOG_DIR="/path/to/cluster/logs"
DRIVER_DIR="$OUT_DIR/drivers"

SEQ_FILE="mrvox/Examples/Sequences/SeqPar_GESFIDE_Pre.m"
MODEL_FILE="$CODE_DIR/mrvox/Examples/Models/ModelPar_GESFIDE_QuasiRand.m"

# ── Prospective settings ──────────────────────────────────────────────
ECHOTIMES_FILE="Echotimes_38.mat"
NECHO=38
TAG="pros"

# SO2 band — an ASSERTION. Must match Model.phy.vasc.SO2.
SO2_LO=0.30
SO2_HI=0.95
SO2_TOL=1e-6

EXPECTED_ROWS=1500000
EXPECTED_CHUNKS=30

# SKIP_EXISTING=1 restores v6's "skip if up to date" behaviour.
# Default 0 = always rebuild everything from the chunks.
SKIP_EXISTING="${SKIP_EXISTING:-0}"

# ALLOW_STALE_CHUNKS=1 bypasses the chunk-freshness guard. Only use this
# if you deliberately want to reprocess chunks older than the model file.
ALLOW_STALE_CHUNKS="${ALLOW_STALE_CHUNKS:-0}"

BASE_MAT="$OUT_DIR/base_concat_150_${TAG}.mat"
NF_MAT="$OUT_DIR/QuasiRand_t2_200_${TAG}.mat"
PAR_MAT="$OUT_DIR/QuasiRand_par_t2_200_${TAG}.mat"

# ── Logging ───────────────────────────────────────────────────────────
mkdir -p "$LOG_DIR" "$OUT_DIR" "$DRIVER_DIR" 2>/dev/null
MASTER_LOG="$LOG_DIR/pros_v7_$(date +%Y%m%d_%H%M%S).log"
exec >> "$MASTER_LOG" 2>&1

echo "======================================================"
echo "Job ID       : ${PBS_JOBID:-<interactive>}"
echo "Start time   : $(date)"
echo "Node         : $(hostname)"
echo "SO2 assert   : [$SO2_LO, $SO2_HI]"
echo "Expect rows  : $EXPECTED_ROWS"
echo "SKIP_EXISTING: $SKIP_EXISTING  (0 = overwrite everything)"
echo "Master log   : $MASTER_LOG"
echo "======================================================"

fail() { echo "FAIL: $*"; echo "Aborting at $(date)."; exit 1; }

# ── Pre-flight ────────────────────────────────────────────────────────
echo "[check] CODE_DIR ......... $CODE_DIR";  [ -d "$CODE_DIR" ]  || fail "CODE_DIR missing"
echo "[check] OUT_DIR .......... $OUT_DIR";   [ -d "$OUT_DIR" ]   || fail "OUT_DIR missing"
echo "[check] CHUNK_DIR ........ $CHUNK_DIR"; [ -d "$CHUNK_DIR" ] || fail "CHUNK_DIR missing"
echo "[check] matlab ........... $MATLAB_ROOT/bin/matlab"
[ -x "$MATLAB_ROOT/bin/matlab" ] || fail "matlab not executable"
echo "[check] seq file ......... $CODE_DIR/$SEQ_FILE"
[ -f "$CODE_DIR/$SEQ_FILE" ]   || fail "SEQ_FILE missing"
echo "[check] model file ....... $MODEL_FILE"
[ -f "$MODEL_FILE" ] || fail "MODEL_FILE missing"
echo "[check] echo-times ....... $OUT_DIR/$ECHOTIMES_FILE"
[ -f "$OUT_DIR/$ECHOTIMES_FILE" ] || fail "$ECHOTIMES_FILE not in OUT_DIR"

# Model file must declare the band we are about to assert.
SO2_LINE=$(grep -E '^\s*Model\.phy\.vasc\.SO2\s*=' "$MODEL_FILE" | head -1)
SO2_FOUND=$(echo "$SO2_LINE" | sed -n 's/.*\[\([^]]*\)\].*/\1/p' | tr -s ' ' | sed 's/^ *//;s/ *$//')
echo "[check] model SO2 range .. [$SO2_FOUND]"

NCHUNK=$(find "$CHUNK_DIR" -name "*_dico.json" 2>/dev/null | wc -l)
echo "[check] dico.json files .. $NCHUNK found"
[ "$NCHUNK" -gt 0 ] || fail "no *_dico.json under $CHUNK_DIR"
[ "$NCHUNK" -eq "$EXPECTED_CHUNKS" ] || echo "  WARNING: expected $EXPECTED_CHUNKS chunks, found $NCHUNK"

# ── Chunk freshness guard ─────────────────────────────────────────────
# Any chunk older than the model file was simulated under a different
# parameter range and must not be reused.
echo
echo "── Chunk freshness ──────────────────────────────────"
echo "  model file mtime : $(date -r "$MODEL_FILE")"

OLDEST_CHUNK=$(find "$CHUNK_DIR" -name "*_dico.json" -printf '%T@ %p\n' 2>/dev/null \
               | sort -n | head -1 | cut -d' ' -f2-)
NEWEST_CHUNK=$(find "$CHUNK_DIR" -name "*_dico.json" -printf '%T@ %p\n' 2>/dev/null \
               | sort -rn | head -1 | cut -d' ' -f2-)
echo "  oldest chunk     : $(date -r "$OLDEST_CHUNK")"
echo "                     $OLDEST_CHUNK"
echo "  newest chunk     : $(date -r "$NEWEST_CHUNK")"
echo "                     $NEWEST_CHUNK"

STALE_LIST=$(find "$CHUNK_DIR" -name "*_dico.json" ! -newer "$MODEL_FILE" 2>/dev/null)
N_STALE=$(echo "$STALE_LIST" | grep -c . || true)

if [ "$N_STALE" -gt 0 ]; then
    echo
    echo "  $N_STALE of $NCHUNK chunks are OLDER than the model file."
    if [ "$ALLOW_STALE_CHUNKS" = "1" ]; then
        echo "  ALLOW_STALE_CHUNKS=1 -> continuing anyway."
    else
        echo "$STALE_LIST" | head -5 | sed 's/^/    /'
        [ "$N_STALE" -gt 5 ] && echo "    ... and $((N_STALE-5)) more"
        echo
        fail "Chunks predate ModelPar_GESFIDE_QuasiRand.m. They were simulated
      under the OLD parameter range and cannot produce $EXPECTED_ROWS rows
      inside SO2 [$SO2_LO, $SO2_HI].

      Regenerate them first:
        mv $CHUNK_DIR ${CHUNK_DIR}.backup_\$(date +%Y%m%d)
        qsub $CODE_DIR/run_dictgen_array_v2.sh
      then rerun this script.

      To reprocess the old chunks anyway: ALLOW_STALE_CHUNKS=1 $0"
    fi
else
    echo "  [ok] all chunks are newer than the model file"
fi
echo

# Exactly one dico.json per chunk directory.
for d in "$CHUNK_DIR"/chunk_*; do
    [ -d "$d" ] || continue
    n=$(find "$d" -maxdepth 1 -name "*_dico.json" | wc -l)
    [ "$n" -eq 1 ] || fail "$(basename "$d") has $n *_dico.json files (expected 1)"
done
echo "[ok] exactly one dico.json per chunk directory"

echo "[ok] pre-flight passed at $(date)"
echo

# ── Wipe stale outputs before doing any work ──────────────────────────
if [ "$SKIP_EXISTING" = "1" ]; then
    echo ">>> SKIP_EXISTING=1 — existing outputs will be reused where present."
else
    echo ">>> Removing existing outputs (overwrite mode)"
    for f in "$BASE_MAT" "$NF_MAT" "$PAR_MAT" \
             "$OUT_DIR/QuasiRand_t2_snr20_${TAG}.mat" \
             "$OUT_DIR/QuasiRand_t2_snr50_${TAG}.mat" \
             "$OUT_DIR/QuasiRand_t2_snr100_${TAG}.mat" \
             "$OUT_DIR/QuasiRand_t2_snr150_${TAG}.mat"; do
        if [ -f "$f" ]; then
            echo "    rm $(ls -lh "$f" | awk '{print $5, $9}')"
            rm -f "$f" || fail "could not remove $f"
        fi
    done
    echo "    [ok] output directory cleared"
fi
echo

# ── Helpers ───────────────────────────────────────────────────────────
run_driver () {
    label="$1"; drv="$2"
    echo ">>> $label  ($(date))"
    echo "    driver: $DRIVER_DIR/${drv}.m"
    ( cd "$CODE_DIR" && \
      "$MATLAB_ROOT/bin/matlab" -nodisplay -nosplash \
          -batch "addpath(genpath('$CODE_DIR')); addpath('$DRIVER_DIR'); $drv" )
    rc=$?
    echo ">>> $label exit code: $rc  ($(date))"
    [ $rc -eq 0 ] || fail "$label FAILED (rc=$rc)"
}

require_file () {
    [ -f "$1" ] || fail "expected output missing after step: $1"
    echo "    [ok] $(ls -lh "$1" | awk '{print $5, $9}')"
}

# ══ Step 1: concat all chunks + reorder columns + ASSERT SO2 band ════
if [ "$SKIP_EXISTING" = "1" ] && [ -f "$BASE_MAT" ]; then
    echo ">>> Step 1: SKIPPED (SKIP_EXISTING=1, found $BASE_MAT)"
else
cat > "$DRIVER_DIR/drv_step1_concat.m" << EOF
% Auto-generated by run_dictgen_pros_v7.sh
fprintf('=== STEP 1: concat + reorder + SO2 ASSERTION ===\n');

SO2_LO = $SO2_LO; SO2_HI = $SO2_HI; SO2_TOL = $SO2_TOL;
EXPECTED_ROWS = $EXPECTED_ROWS;

dirs = dir(fullfile('$CHUNK_DIR','chunk_*'));
dirs = dirs([dirs.isdir]);
[~, ord] = sort({dirs.name});
dirs = dirs(ord);
fprintf('Found %d chunk directories\n', numel(dirs));
if isempty(dirs), error('No chunk_* directories found'); end

sig_c = cell(numel(dirs),1);
par_c = cell(numel(dirs),1);
n_raw = 0;
n_out_of_band = 0;

for k = 1:numel(dirs)
    f = dir(fullfile('$CHUNK_DIR', dirs(k).name, '*_dico.json'));
    if numel(f) ~= 1
        error('Expected exactly 1 dico.json in %s, found %d', dirs(k).name, numel(f));
    end
    p = fullfile('$CHUNK_DIR', dirs(k).name, f(1).name);
    fprintf('[%2d/%2d] %s ... ', k, numel(dirs), dirs(k).name);

    dic = loadjson(p);
    s = dic.MRSignals;               % [Nchunk x 150]
    P = dic.Parameters.Par;          % [Nchunk x 8]

    % Reorder to standard [SO2, CBV(Vf), R, T2] = cols [1 3 4 2]
    q = P(:, [1 3 4 2]);

    % --- ASSERTION, not a filter: every row must already be in band ---
    bad = q(:,1) < (SO2_LO - SO2_TOL) | q(:,1) > (SO2_HI + SO2_TOL);
    n_out_of_band = n_out_of_band + sum(bad);
    n_raw = n_raw + size(s,1);

    % Keep EVERY row. No filtering.
    sig_c{k} = s;
    par_c{k} = q;
    fprintf('%d rows (SO2 %.4f..%.4f)', size(s,1), min(q(:,1)), max(q(:,1)));
    if any(bad), fprintf('  <-- %d OUT OF BAND', sum(bad)); end
    fprintf('\n');
    clear dic s P q bad;
end

if n_out_of_band > 0
    error(['%d of %d rows have SO2 outside [%.2f, %.2f].\n' ...
           'These chunks were generated by the OLD ModelPar file.\n' ...
           'Regenerate the chunks with the updated ' ...
           'ModelPar_GESFIDE_QuasiRand.m before running this script.'], ...
           n_out_of_band, n_raw, SO2_LO, SO2_HI);
end

base_signals = vertcat(sig_c{:});
base_par     = vertcat(par_c{:});
clear sig_c par_c;

fprintf('\n--- RESULT ---\n');
fprintf('total rows    : %d  (expected %d)\n', n_raw, EXPECTED_ROWS);
fprintf('out of band   : %d  (must be 0)\n', n_out_of_band);
fprintf('base_signals  : %d x %d\n', size(base_signals));
fprintf('base_par      : %d x %d\n', size(base_par));
fprintf('col ranges (should be SI):\n');
nm = {'SO2','CBV','R','T2'};
for c = 1:4
    fprintf('  %s: %.4g to %.4g\n', nm{c}, min(base_par(:,c)), max(base_par(:,c)));
end

% Duplicate check: confirms SobolSkip really is giving each chunk a
% disjoint segment of the sequence rather than 30 copies of one draw.
n_unique = size(unique(base_par, 'rows'), 1);
fprintf('unique param rows : %d / %d\n', n_unique, size(base_par,1));
if n_unique < 0.99 * size(base_par,1)
    error(['Only %d of %d parameter rows are unique. SobolSkip is not ' ...
           'producing disjoint draws across chunks.'], n_unique, size(base_par,1));
end

if size(base_signals,1) ~= EXPECTED_ROWS
    error(['Got %d rows, expected %d. Check Model.Table.NbSignals and ' ...
           'the per-chunk split in the array job.'], ...
           size(base_signals,1), EXPECTED_ROWS);
end
if size(base_signals,2) ~= 150
    error('Expected 150 time points, got %d', size(base_signals,2));
end
if size(base_signals,1) ~= size(base_par,1)
    error('Row mismatch signals %d vs par %d', size(base_signals,1), size(base_par,1));
end

save('$BASE_MAT','base_signals','base_par','-v7.3');
fprintf('Saved %s\n','$BASE_MAT');
fprintf('=== STEP 1 DONE ===\n');
EOF
run_driver "Step 1: concat + assert" "drv_step1_concat"
require_file "$BASE_MAT"
fi

# ══ Step 2: interpolate 150 -> 38 echoes ═════════════════════════════
if [ "$SKIP_EXISTING" = "1" ] && [ -f "$NF_MAT" ] && [ -f "$PAR_MAT" ]; then
    echo ">>> Step 2: SKIPPED (SKIP_EXISTING=1, found $NF_MAT)"
else
cat > "$DRIVER_DIR/drv_step2_interp.m" << EOF
fprintf('=== STEP 2: interp to $NECHO echoes ===\n');

L = load('$BASE_MAT');
base_signals = L.base_signals; base_par = L.base_par; clear L;
fprintf('Loaded %d x %d\n', size(base_signals));

if size(base_signals,1) ~= $EXPECTED_ROWS
    error(['base_concat has %d rows, expected $EXPECTED_ROWS. This is a ' ...
           'stale file from a previous run.'], size(base_signals,1));
end

Seq  = ReadSeq('$CODE_DIR/$SEQ_FILE');
tacq = Seq.Tacq(1:150);

load(fullfile('$OUT_DIR','$ECHOTIMES_FILE'));
if numel(Echotimes) ~= $NECHO
    error('Echotimes has %d entries, expected $NECHO', numel(Echotimes));
end
fprintf('Echotimes: min=%.6g max=%.6g\n', min(Echotimes), max(Echotimes));
fprintf('Seq.Tacq : min=%.6g max=%.6g\n', min(tacq), max(tacq));

% Seq.Tacq runs 0.001..0.150 s in 1 ms steps, so sample INDEX k and time
% (k ms) coincide numerically. Echotimes in ms therefore land in the
% INDEX branch and still interpolate correctly -- but only because dt is
% exactly 1 ms. Verify before trusting it.
dt_ms = 1000*median(diff(tacq));
fprintf('Seq.Tacq spacing: %.6g ms\n', dt_ms);
if abs(dt_ms - 1) > 1e-6
    warning(['Seq.Tacq spacing is %.6g ms, not 1 ms. The INDEX/TIME ' ...
             'equivalence no longer holds.'], dt_ms);
end

if max(Echotimes) <= 150 && min(Echotimes) >= 1
    fprintf('--> INDEX convention (matches retro pipeline)\n');
    vq = interp1(1:150, base_signals', Echotimes);
elseif max(Echotimes) < 1
    fprintf('--> SECONDS convention\n');
    if max(Echotimes) > max(tacq) || min(Echotimes) < min(tacq)
        error('Echotimes outside Seq.Tacq range - would extrapolate.');
    end
    vq = interp1(tacq, base_signals', Echotimes);
elseif max(Echotimes) < 1000
    fprintf('--> MILLISECONDS convention, converting to seconds\n');
    et = Echotimes/1000;
    if max(et) > max(tacq) || min(et) < min(tacq)
        error('Echotimes outside Seq.Tacq range - would extrapolate.');
    end
    vq = interp1(tacq, base_signals', et);
else
    error('Cannot determine Echotimes units: min=%g max=%g', min(Echotimes), max(Echotimes));
end

Dico40_save = vq';
par_save    = base_par;
fprintf('Interpolated: %d x %d\n', size(Dico40_save));

if any(~isfinite(Dico40_save(:)))
    error('Non-finite after interp (%d)', sum(~isfinite(Dico40_save(:))));
end
if size(Dico40_save,1) ~= size(par_save,1)
    error('Row mismatch: %d vs %d', size(Dico40_save,1), size(par_save,1));
end

save('$NF_MAT','Dico40_save','-v7.3');
save('$PAR_MAT','par_save','-v7.3');
fprintf('=== STEP 2 DONE ===\n');
EOF
run_driver "Step 2: interp to $NECHO echoes" "drv_step2_interp"
require_file "$NF_MAT"
require_file "$PAR_MAT"
fi

# ══ Step 3: Rician noise ═════════════════════════════════════════════
cat > "$DRIVER_DIR/drv_step3_noise.m" << EOF
fprintf('=== STEP 3: Rician noise ===\n');
tmp  = load('$NF_MAT');
Dico = tmp.Dico40_save; clear tmp;
N = size(Dico,1); nEcho = size(Dico,2);
fprintf('Loaded %d x %d\n', N, nEcho);

if N ~= $EXPECTED_ROWS
    error('Dictionary has %d rows, expected $EXPECTED_ROWS (stale file).', N);
end

rng(1234);
for snr = [20 50 100 150]
    out = fullfile('$OUT_DIR', sprintf('QuasiRand_t2_snr%d_$TAG.mat', snr));
    S0    = mean(abs(Dico(:,1)));
    sigma = S0 / snr;
    Dico40_noisy = sqrt((real(Dico) + sigma*randn(N,nEcho)).^2 + (sigma*randn(N,nEcho)).^2);
    save(out,'Dico40_noisy','-v7.3');
    fprintf('SNR %d saved (sigma=%.6g)\n', snr, sigma);
end
fprintf('=== STEP 3 DONE ===\n');
EOF
run_driver "Step 3: Rician noise" "drv_step3_noise"

for snr in 20 50 100 150; do
    require_file "$OUT_DIR/QuasiRand_t2_snr${snr}_${TAG}.mat"
done

echo "======================================================"
echo "ALL STEPS COMPLETE at $(date)"
ls -lh "$OUT_DIR"/*_${TAG}.mat
echo "======================================================"
