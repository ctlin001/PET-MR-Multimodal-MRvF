% step1_dictgen_chunk_v2.m
% Simulates one chunk of 50,000 signals.
% Called by a PBS job array — each task uses PBS_ARRAYID to select a
% disjoint segment of the quasi-random (Sobol) parameter sequence via
% Model.Table.SobolSkip.
%
% Usage: 30 array tasks x 50,000 signals = 1,500,000 total
% Submit with: qsub run_dictgen_array_v2.sh
%
% CHANGES FROM v1
% ---------------
% 1. The chunk output directory is CLEARED before simulating. Previously
%    an existing chunk_NNN/ was left intact, so an old *_dico.json could
%    survive alongside the new one and the downstream concat (which takes
%    the alphabetically first match) could silently read stale data.
% 2. rng() is seeded from chunk_id so the random geometry Ids are
%    reproducible. Model.geo.vasc.Id stays 0 on purpose: setting it to a
%    fixed nonzero value would pin EVERY signal in the chunk to a single
%    geometry, destroying the geometric variability the dictionary needs.
%    Seeding the generator instead keeps the variability and makes it
%    repeatable. (Caveat: if MRvox draws the Id on parallel workers
%    rather than the client, this seed does not reach them -- see the
%    worker-seed note below.)
% 3. A provenance .mat is written next to the chunk so the exact model
%    text, seeds, and versions that produced it can be recovered later.
% 4. Fail-fast checks on SobolSkip injection and on the output file.

CODE_DIR    = '/path/to/cluster/code';
MRVOX_DIR   = '/path/to/cluster/code/mrvox';
OUT_DIR     = '/path/to/cluster/code/subsamples';
MODEL_FILE_ABS = '/path/to/cluster/code/mrvox/Examples/Models/ModelPar_GESFIDE_QuasiRand.m';
SEQ_FILE    = '/path/to/cluster/code/mrvox/Examples/Sequences/SeqPar_GESFIDE_Pre.m';
N_WORKERS   = 16;
N_PER_CHUNK = 50000;

cd(CODE_DIR);
addpath(genpath(MRVOX_DIR));

% ── Chunk index from PBS array ID (1-based) ───────────────────────────
chunk_id = str2double(getenv('PBS_ARRAYID'));
if isnan(chunk_id) || chunk_id < 1
    error('PBS_ARRAYID not set or invalid: %s', getenv('PBS_ARRAYID'));
end

fprintf('=== Step 1: Chunk %d simulation ===\n', chunk_id);
fprintf('Start: %s\n', datestr(now));

% ── Reproducible seeding ──────────────────────────────────────────────
% Seeds the client RNG so the per-signal random geometry Ids (drawn
% because Model.geo.vasc.Id = 0) are repeatable for a given chunk.
seed = 20260731 + chunk_id;
rng(seed, 'twister');
fprintf('RNG seeded: %d (twister)\n', seed);

% Seed the parallel workers too, if a pool is or will be open. Without
% this, anything drawn worker-side is independent of the client seed.
try
    pool = gcp('nocreate');
    if isempty(pool)
        pool = parpool(N_WORKERS);
    end
    parfevalOnAll(@(s) rng(s, 'twister'), 0, seed);
    fprintf('Worker RNGs seeded on %d workers\n', pool.NumWorkers);
catch ME
    fprintf('WARNING: could not seed worker RNGs (%s)\n', ME.message);
    fprintf('         Geometry draws may not be fully reproducible.\n');
end

% ── Build this chunk's model file ─────────────────────────────────────
% Read the master model as text and rewrite only NbSignals, injecting a
% SobolSkip so each chunk takes a disjoint segment of the quasi-random
% sequence. Everything else -- crucially the SO2/CBV/R/T2 ranges -- is
% inherited verbatim, so editing the master model propagates here with
% no change to this script.
orig_text = fileread(MODEL_FILE_ABS);

% Record the SO2 range actually inherited, for the log.
so2_tok = regexp(orig_text, ...
    'Model\.phy\.vasc\.SO2\s*=\s*\[([^\]]*)\]', 'tokens', 'once');
if isempty(so2_tok)
    warning('Could not parse Model.phy.vasc.SO2 from the model file.');
else
    fprintf('Inherited SO2 range: [%s]\n', strtrim(so2_tok{1}));
end

new_text = regexprep(orig_text, ...
    'Model\.Table\.NbSignals\s*=\s*[^;]+;', ...
    sprintf('Model.Table.NbSignals = %d;\nModel.Table.SobolSkip = %d;', ...
        N_PER_CHUNK, (chunk_id-1) * N_PER_CHUNK));

% Fail fast if the substitution silently matched nothing.
if strcmp(new_text, orig_text)
    error(['NbSignals substitution matched nothing -- the model file ' ...
           'format changed. Chunks would all use NbSignals=%d with no ' ...
           'SobolSkip and produce identical draws.'], 1500000);
end
if isempty(strfind(new_text, 'SobolSkip'))  %#ok<STREMP>
    error('SobolSkip was not injected into the chunk model file.');
end

tmp_model_path = fullfile(OUT_DIR, sprintf('ModelPar_chunk%03d.m', chunk_id));
fid = fopen(tmp_model_path, 'w');
if fid < 0, error('Cannot write temp model: %s', tmp_model_path); end
fprintf(fid, '%s', new_text);
fclose(fid);
fprintf('Written temp model: %s\n', tmp_model_path);
fprintf('  NbSignals  = %d\n', N_PER_CHUNK);
fprintf('  SobolSkip  = %d\n', (chunk_id-1) * N_PER_CHUNK);

% ── Prepare a CLEAN chunk output directory ────────────────────────────
% Removing the directory rather than reusing it prevents a stale
% *_dico.json from surviving next to the new one.
chunk_out = fullfile(OUT_DIR, sprintf('chunks/chunk_%03d', chunk_id));
if exist(chunk_out, 'dir')
    fprintf('Clearing existing chunk dir: %s\n', chunk_out);
    rmdir(chunk_out, 's');
end
mkdir(chunk_out);

% ── Run simulation for this chunk ─────────────────────────────────────
t0 = tic;
[DicoGlobal] = MRvox2D_DictGen(tmp_model_path, SEQ_FILE, N_WORKERS, chunk_out);
elapsed = toc(t0);
fprintf('Simulation elapsed: %.1f min\n', elapsed/60);

% ── Verify output ─────────────────────────────────────────────────────
j = dir(fullfile(chunk_out, '*_dico.json'));
if numel(j) ~= 1
    error('Expected exactly 1 *_dico.json in %s, found %d', chunk_out, numel(j));
end
fprintf('Output: %s (%.1f MB)\n', j(1).name, j(1).bytes/1e6);

% ── Provenance ────────────────────────────────────────────────────────
% Enough to reconstruct exactly what produced this chunk.
prov = struct();
prov.chunk_id    = chunk_id;
prov.n_per_chunk = N_PER_CHUNK;
prov.sobol_skip  = (chunk_id-1) * N_PER_CHUNK;
prov.rng_seed    = seed;
prov.model_text  = new_text;
prov.model_src   = MODEL_FILE_ABS;
prov.seq_file    = SEQ_FILE;
prov.json_name   = j(1).name;
prov.elapsed_s   = elapsed;
prov.timestamp   = datestr(now, 'yyyy-mm-dd HH:MM:SS');
prov.matlab_ver  = version;
prov.hostname    = getenv('HOSTNAME');
prov.pbs_jobid   = getenv('PBS_JOBID');
save(fullfile(chunk_out, 'provenance.mat'), 'prov');
fprintf('Provenance written.\n');

fprintf('Chunk %d done: %s\n', chunk_id, datestr(now));
% No explicit exit(): with `matlab -batch` the exit code is set from
% whether an error was raised, and calling exit here would force 0.
