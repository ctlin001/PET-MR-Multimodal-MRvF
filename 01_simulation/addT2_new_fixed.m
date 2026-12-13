function [dictionaryT2, parT2] = addT2_new_fixed(dictionary, par, Model, Seq, mode, n_T2_per_signal, T2_min, T2_max)
% addT2_new_fixed  Adds T2 relaxation to a base MRvF dictionary with
%                  continuous (non-grid) T2 sampling to avoid staircase
%                  artifacts in downstream deep learning training.
%
% INPUTS:
%   dictionary        - (N x 150) noise-free base signal matrix
%   par               - (N x 3)   base parameters [SO2, CBV, R]
%   Model             - struct with Model.phy.vasc.T2 (base T2 used in sim)
%   Seq               - struct with Seq.Tacq (1x150 echo times in seconds)
%   mode              - 1 = regular grid (legacy, disabled)
%                       2 = continuous Sobol (use this)
%   n_T2_per_signal   - number of T2 values per base signal
%                       (default 26 -> 61500*26 = 1,599,000 rows)
%   T2_min            - minimum T2 in seconds (default 0.050 = 50 ms)
%   T2_max            - maximum T2 in seconds (default 0.200 = 200 ms)
%
% OUTPUTS:
%   dictionaryT2      - (N*n_T2_per_signal x 150) augmented signals
%   parT2             - (N*n_T2_per_signal x 4)   [SO2, CBV, R, T2]
%
% WHY THIS EXISTS:
%   The original addT2_new was passed newT2 = 50:0.1:200, i.e. only 1501
%   unique T2 values tiled across 1.6M rows (~1065 repeats each). The
%   network learned T2 as discrete buckets, producing a visible staircase
%   in predicted-vs-true T2 scatter plots. Mode 2 draws every row's T2
%   independently from a scrambled Sobol sequence over a continuous
%   interval, so no grid point ever repeats.
%
%   rng(42) is fixed so the T2 draws are reproducible and match the
%   retrospective dictionary row for row.

if nargin < 6 || isempty(n_T2_per_signal), n_T2_per_signal = 26;    end
if nargin < 7 || isempty(T2_min),          T2_min          = 0.050; end
if nargin < 8 || isempty(T2_max),          T2_max          = 0.200; end

nT = size(dictionary, 2);

% ── Sanity checks ────────────────────────────────────────────────────
if numel(Seq.Tacq) < nT
    error('Seq.Tacq has %d points but dictionary has %d columns.', ...
          numel(Seq.Tacq), nT);
end
if size(par, 1) ~= size(dictionary, 1)
    error('par has %d rows but dictionary has %d.', ...
          size(par, 1), size(dictionary, 1));
end

t        = Seq.Tacq(1:nT);
t        = t(:)';                       % force row vector
T2_base  = Model.phy.vasc.T2;           % fixed T2 used during simulation

fprintf('addT2_new_fixed: base T2 = %.1f ms, %d time points\n', ...
        T2_base*1000, nT);

% ── Remove the base T2 decay applied during simulation ───────────────
% Valid because every base signal was simulated with the same fixed T2.
dictionaryT2removed = dictionary ./ exp(-t / T2_base);

N_base  = size(par, 1);
N_total = N_base * n_T2_per_signal;

parT2        = zeros(N_total, 4);
dictionaryT2 = zeros(N_total, nT);

if mode == 1
    error(['mode=1 (regular grid) is not supported in this fixed ' ...
           'version -- it is what caused the staircase artifact. Use mode=2.']);

elseif mode == 2
    % ── Continuous Sobol sampling ────────────────────────────────────
    fprintf('Generating %d continuous T2 values via Sobol sequence...\n', N_total);

    s   = sobolset(1, 'Skip', 1, 'Leap', 0);
    s   = scramble(s, 'MatousekAffineOwen');
    pts = net(s, N_total);                          % N_total x 1 in (0,1)

    newT2_all = T2_min + pts * (T2_max - T2_min);   % scale to [T2_min, T2_max]

    % Shuffle so T2 is uncorrelated with row index
    rng(42);
    newT2_all = newT2_all(randperm(N_total));

    fprintf('T2 range: [%.1f, %.1f] ms\n', ...
        min(newT2_all)*1000, max(newT2_all)*1000);
    fprintf('T2 unique values: %d / %d\n', ...
        numel(unique(round(newT2_all*10000))), N_total);

    % ── Build augmented dictionary ───────────────────────────────────
    fprintf('Building augmented dictionary...\n');
    for i = 1:N_total
        rm = mod(i-1, N_base) + 1;     % cycles 1..N_base
        t2 = newT2_all(i);

        dictionaryT2(i, :) = dictionaryT2removed(rm, :) .* exp(-t / t2);
        parT2(i, 1:3)      = par(rm, 1:3);
        parT2(i, 4)        = t2;

        if mod(i, 100000) == 0
            fprintf('  %d / %d (%.1f%%)\n', i, N_total, i/N_total*100);
        end
    end

    fprintf('Done.\n');

else
    error('Unknown mode: %d. Use mode=2.', mode);
end

end
