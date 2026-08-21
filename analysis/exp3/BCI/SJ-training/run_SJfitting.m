% Fit the SJ Bayesian causal-inference model before and after training.
%
% Each participant-time cell is fitted separately. Model selection and
% probability matching are compared by BIC, with five BADS restarts per
% strategy. Free parameters are pcommon, sigma_t, and delta; sigma_tp,
% lapse, gamma, and mu_t are fixed below.
%
% Requires BADS: https://github.com/acerbilab/bads

clear; clc;

scriptDir = fileparts(mfilename('fullpath'));
repositoryRoot = fileparts(fileparts(fileparts(scriptDir)));
addpath(scriptDir);

DATA_DIR = fullfile(repositoryRoot, 'data', 'exp3', 'SJ');
OUTDIR   = fullfile(repositoryRoot, 'results', 'exp3', 'SJ_model');
CSVFILE  = fullfile(OUTDIR, 'SJ_BCI_fits.csv');

SIGMA_TP = 300;          % fixed temporal prior SD (ms)
LAPSE    = 0.02;         % fixed lapse rate
GAMMA    = 0.5;          % P(say "simultaneous" | lapse)
MU_T     = 0;            % fixed temporal prior mean
FIXPARAS = [SIGMA_TP, LAPSE, GAMMA, MU_T];

STRA_LIST = {'sel','mat'};
NUM_RAND  = 5;
NPARAM    = 3;

RANDSEEDS = [13, 24, 131, 113, 3, 7, 9, 10, 1461, 1890];
if NUM_RAND > numel(RANDSEEDS)
    error('NUM_RAND exceeds the number of available random seeds.');
end

% parameter bounds:            pcommon   sigma_t(ms)   delta(ms)
LB  = [0.001,   5,   -300];
UB  = [0.999, 500,    300];
PLB = [0.02,   20,    -80];
PUB = [0.98,  200,     80];

if ~exist(DATA_DIR, 'dir')
    error('SJ data directory not found: %s', DATA_DIR);
end
if ~exist(OUTDIR, 'dir'); mkdir(OUTDIR); end

if isempty(which('bads'))
    error(['BADS not found on the path. Download it from ' ...
           'https://github.com/acerbilab/bads and run addpath(genpath(...)).']);
end

badsOpts = bads('defaults');
badsOpts.Display             = 'off';
badsOpts.UncertaintyHandling = false;

GROUPS = {'TD', 'ADHD'};
TIMES  = {'pre', 'post'};
TRIALS = table();

for gi = 1:numel(GROUPS)
    grp = string(GROUPS{gi});
    for ti = 1:numel(TIMES)
        tp = string(TIMES{ti});
        folder = fullfile(DATA_DIR, [GROUPS{gi} TIMES{ti}]);
        files = dir(fullfile(folder, '*.csv'));
        if isempty(files)
            error('No CSV files found in %s', folder);
        end

        for i = 1:numel(files)
            fpath = fullfile(files(i).folder, files(i).name);
            [~, base] = fileparts(files(i).name);
            token = regexp(base, '\d+', 'match', 'once');
            if isempty(token)
                warning('No numeric participant ID in %s; file skipped.', fpath);
                continue;
            end
            subj = string(token);

            T = readtable(fpath);
            if ~all(ismember({'SOA','Response'}, T.Properties.VariableNames))
                warning('Required columns not found in %s; file skipped.', fpath);
                continue;
            end

            soa  = double(T.SOA);
            resp = double(T.Response);
            keep = ismember(resp, [1 2]) & ~isnan(soa);
            if ~any(keep), continue; end

            TRIALS = [TRIALS; table(soa(keep), double(resp(keep) == 2), ...
                repmat(grp, sum(keep), 1), repmat(subj, sum(keep), 1), ...
                repmat(tp, sum(keep), 1), ...
                'VariableNames', {'soa','sim','group','subject','time'})]; %#ok<AGROW>
        end
    end
end

fprintf('Loaded %d valid trials, %d group-subject cells.\n', ...
        height(TRIALS), height(unique(TRIALS(:,{'group','subject'}), 'rows')));

subjList = unique(TRIALS(:, {'group','subject'}), 'rows');
[~, ord]  = sort(str2double(subjList.subject));
subjList  = subjList(ord, :);
subjList  = sortrows(subjList, 'group');
nSubj     = height(subjList);

res = table();
tStart = tic;

for si = 1:nSubj

    thisGrp  = subjList.group(si);
    thisSubj = subjList.subject(si);

    sdat = TRIALS(TRIALS.group == thisGrp & TRIALS.subject == thisSubj, :);

    figData  = cell(numel(TIMES),1);
    figModel = cell(numel(TIMES),1);

    for ti = 1:numel(TIMES)

        tdat = sdat(sdat.time == string(TIMES{ti}), :);
        if height(tdat) < 40
            fprintf('  [skip] %s %s %s : only %d valid trials\n', ...
                    thisGrp, thisSubj, TIMES{ti}, height(tdat));
            continue;
        end

        % Aggregate to [SOA, n_trials, n_simultaneous].
        [uSOA, ~, ic] = unique(tdat.soa);
        nTr  = accumarray(ic, 1);
        kSim = accumarray(ic, tdat.sim);
        agg  = [uSOA, nTr, kSim];
        N    = sum(nTr);

        best = struct();
        for k = 1:numel(STRA_LIST)
            stra    = STRA_LIST{k};
            bestNLL = inf; bestP = nan(1,NPARAM);
            allNLL  = nan(1,NUM_RAND);

            for r = 1:NUM_RAND
                rng(RANDSEEDS(r), 'twister');
                x0 = PLB + rand(1,NPARAM) .* (PUB - PLB);

                objfun = @(x) simulate_SJBCI(x, agg, stra, 'mll', FIXPARAS);
                [xb, fb] = bads(objfun, x0, LB, UB, PLB, PUB, [], badsOpts);

                allNLL(r) = fb;
                if fb < bestNLL
                    bestNLL = fb;
                    bestP   = xb;
                end
            end

            nconv = sum(allNLL < bestNLL + 0.01);

            [~, pm, pd, ~, ~, r2] = simulate_SJBCI(bestP, agg, stra, 'mll', FIXPARAS);

            best.(stra) = struct('paras', bestP, 'nll', bestNLL, ...
                                 'bic', NPARAM*log(N) + 2*bestNLL, ...
                                 'r2', r2, 'pmodel', pm, 'pdata', pd, ...
                                 'nconv', nconv, 'nllspread', max(allNLL)-min(allNLL));
        end

        if best.sel.bic <= best.mat.bic, win = 'sel'; else, win = 'mat'; end
        W = best.(win);

        % Estimate the binomial-noise ceiling and deviance goodness of fit.
        pObs      = W.pdata;
        varObs    = var(pObs, 0);
        varNoise  = mean( pObs .* (1 - pObs) ./ nTr );
        if varObs > 0
            r2Ceiling = max(varObs - varNoise, 0) / varObs;
        else
            r2Ceiling = NaN;
        end
        if r2Ceiling > 0.15, r2Norm = W.r2 / r2Ceiling; else, r2Norm = NaN; end

        trm1 = kSim .* log(max(pObs, realmin));          % 0*log(0) := 0
        trm1(kSim == 0) = 0;
        trm2 = (nTr - kSim) .* log(max(1 - pObs, realmin));
        trm2(nTr - kSim == 0) = 0;
        nllSat = -sum(trm1 + trm2);
        G2     = 2 * (W.nll - nllSat);
        dfG2   = numel(uSOA) - NPARAM;
        if dfG2 > 0
            pG2 = 1 - gammainc(max(G2,0)/2, dfG2/2);     % = 1 - chi2cdf(G2,dfG2)
        else
            pG2 = NaN;
        end

        % Derive the PSS and FWHM from a dense predicted curve.
        denseSOA = (-300:5:300)';
        [~, pDense] = simulate_SJBCI(W.paras, ...
                        [denseSOA, ones(size(denseSOA)), zeros(size(denseSOA))], ...
                        win, 'mll', FIXPARAS);
        [pk, imax] = max(pDense);
        pss   = denseSOA(imax);
        above = find(pDense >= 0.5*pk);
        if numel(above) >= 2
            sjWidth = denseSOA(above(end)) - denseSOA(above(1));
        else
            sjWidth = NaN;
        end

        res = [res; table( ...
            thisSubj, thisGrp, string(TIMES{ti}), string(win), ...
            W.paras(1), W.paras(2), W.paras(3), ...
            W.nll, W.bic, W.r2, r2Ceiling, r2Norm, G2, dfG2, pG2, ...
            N, numel(uSOA), pss, sjWidth, pk, ...
            W.nconv, NUM_RAND, W.nllspread, ...
            best.sel.nll, best.sel.bic, best.sel.r2, ...
            best.mat.nll, best.mat.bic, best.mat.r2, ...
            SIGMA_TP, LAPSE, GAMMA, MU_T, ...
            'VariableNames', {'subject','group','time','strategy', ...
              'pcommon','sigma_t','delta','nll','BIC','R2', ...
              'R2_ceiling','R2_norm','G2','G2_df','G2_p','n_trials', ...
              'n_soa_levels','PSS','SJ_width','peak_p', ...
              'n_restarts_converged','n_restarts','nll_spread', ...
              'nll_sel','BIC_sel','R2_sel','nll_mat','BIC_mat','R2_mat', ...
              'sigma_tp_fixed','lapse_fixed','gamma_fixed','mu_t_fixed'}) ]; %#ok<AGROW>

        figData{ti}  = [uSOA, W.pdata, nTr];
        figModel{ti} = [denseSOA, pDense];

        fprintf('  %-5s %-4s %-5s | %s | pc=%.3f  s_t=%6.1f  delta=%7.1f | R2=%.3f (ceil %.2f)  G2p=%.3f  conv=%d/%d\n', ...
                thisGrp, thisSubj, TIMES{ti}, win, ...
                W.paras(1), W.paras(2), W.paras(3), W.r2, r2Ceiling, pG2, ...
                W.nconv, NUM_RAND);
    end

    writetable(res, CSVFILE);

    plot_SJ_subject(figData, figModel, TIMES, thisSubj, thisGrp, OUTDIR);

    fprintf('[%d/%d] %s %s done  (%.1f min elapsed)\n', ...
            si, nSubj, thisGrp, thisSubj, toc(tStart)/60);
end

fprintf('\nAll done in %.1f min.  Results: %s\n', toc(tStart)/60, CSVFILE);

%% Multi-start diagnostic
fprintf('\nMulti-start diagnostic (restarts reaching the best solution):\n');
for c = 1:NUM_RAND
    n = sum(res.n_restarts_converged == c);
    fprintf('  %d/%d restarts : %3d fits (%.0f%%)\n', ...
            c, NUM_RAND, n, 100*n/height(res));
end
fprintf('  median = %.1f/%d\n', median(res.n_restarts_converged), NUM_RAND);

%% Goodness-of-fit summary
fprintf('\nGoodness of fit:\n');
fprintf('  R2            : median %.3f\n', median(res.R2, 'omitnan'));
fprintf('  R2 ceiling    : median %.3f   (binomial noise limit, n=10/level)\n', ...
        median(res.R2_ceiling, 'omitnan'));
fprintf('  R2 normalised : median %.3f   (share of explainable variance; %d/%d cells\n', ...
        median(res.R2_norm, 'omitnan'), sum(~isnan(res.R2_norm)), height(res));
fprintf('                  had a ceiling high enough for this to be meaningful)\n');
fprintf('  deviance test : %d/%d fits with p > .05 (model fits within noise)\n', ...
        sum(res.G2_p > 0.05), height(res));
fprintf('\nG2_p is the primary goodness-of-fit statistic.\n');
if median(res.n_restarts_converged) <= 2
    warning(['Most fits converged from only 1-2 starting points. ' ...
             'Increase NUM_RAND (RANDSEEDS has 10 entries available).']);
end
