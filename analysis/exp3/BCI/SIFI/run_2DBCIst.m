% Fit five candidate Bayesian causal-inference models to the SIFI-SOA data.
%
% Candidate models
%   Standard 2D BCI
%   Cross-task latency-constrained
%   Fully flexible sensory-temporal
%   Fixed-temporal constrained-numerosity
%   Fixed-temporal flexible-numerosity
%
% Each participant-time cell is fitted separately. Model averaging, model
% selection, and probability matching are compared by BIC. The script uses
% common random numbers and can resume from the output CSV.
%
% Requires BADS: https://github.com/acerbilab/bads

clear; clc;

scriptDir = fileparts(mfilename('fullpath'));
repositoryRoot = fileparts(fileparts(fileparts(fileparts(fileparts(scriptDir)))));
addpath(scriptDir);

SIFI_ROOT = fullfile(repositoryRoot, 'data', 'exp3', 'SIFI');
SJ_CSV    = fullfile(repositoryRoot, 'results', 'exp3', 'SJ_model', ...
                     'SJ_BCI_fits.csv');
OUTDIR    = fullfile(repositoryRoot, 'results', 'exp3', 'SIFI_model');
CSVFILE   = fullfile(OUTDIR, 'SIFI_model_fits.csv');

N_SIM      = 1000;      % simulated trials per condition (MC SE ~ .016)
NUM_RAND   = 5;         % random restarts per strategy
NUM_RAND_CV= 3;         % restarts inside each CV fold
STRA_LIST  = {'ave','sel','mat'};
DO_CV      = ~strcmpi(getenv('SIFI_SKIP_CV'), 'true');
% Set SIFI_SKIP_CV=true in the environment to omit cross-validation.
SIGMA_TP   = 300;       % must match the SJ model
MU_T       = 0;         % must match the SJ model

RANDSEEDS = [13, 24, 131, 113, 3, 7, 9, 10, 1461, 1890];
ZSEED     = 20240513;   % seed for the common random numbers
if max(NUM_RAND, NUM_RAND_CV) > numel(RANDSEEDS)
    error('The requested number of restarts exceeds the available seeds.');
end

% Parameter order: [pcommon sigmaV sigmaA sigmap mup sigma_t delta]
LB  = [0.001, 0.05, 0.05, 0.10, 0.0,   5, -300];
UB  = [0.999, 3.00, 3.00, 5.00, 3.0, 500,  300];
PLB = [0.02 , 0.30, 0.15, 0.50, 0.5,  20,  -80];
PUB = [0.98 , 2.20, 1.50, 3.00, 2.5, 200,   80];

% Values used wherever a parameter is held fixed.
FIXEDVALS = [0.5, 1.0, 0.33, 1.8, 1.5, 60, 0];

MODELS = struct( ...
  'name', {'Standard 2D BCI', ...
           'Cross-task latency-constrained', ...
           'Fully flexible sensory-temporal', ...
           'Fixed-temporal constrained-numerosity', ...
           'Fixed-temporal flexible-numerosity'}, ...
  'short_name', {'2D-BCI', 'Cross-task latency', 'Fully flexible', ...
                 'Fixed temporal constrained-N', 'Fixed temporal flexible-N'}, ...
  'temporal', {'freeboth', 'free', 'freeboth', 'fixed60', 'fixed60'}, ...
  'temporal_source', {'SIFI sigma_t and delta', 'SIFI sigma_t; SJ delta', ...
                      'SIFI sigma_t and delta', 'fixed sigma_t and delta', ...
                      'fixed sigma_t and delta'}, ...
  'is_standard', {true, false, false, false, false}, ...
  'free', {logical([1 1 0 0 0 1 1]), ...
           logical([1 1 1 0 0 1 0]), ...
           logical([1 1 1 0 0 1 1]), ...
           logical([1 1 0 1 1 0 0]), ...
           logical([1 1 1 1 1 0 0])});

if ~exist(SIFI_ROOT, 'dir')
    error('SIFI data directory not found: %s', SIFI_ROOT);
end
if ~exist(OUTDIR,'dir'); mkdir(OUTDIR); end
if isempty(which('bads'))
    error('BADS not found. Get it from https://github.com/acerbilab/bads and addpath(genpath(...)).');
end
badsOpts = bads('defaults');
badsOpts.Display = 'off';
badsOpts.UncertaintyHandling = false;   % common random numbers -> deterministic

if ~exist(SJ_CSV,'file')
    error('SJ fits not found at %s -- run run_SJfitting.m first.', SJ_CSV);
end
sjOpts = detectImportOptions(SJ_CSV, 'TextType','string');
sjOpts = setvartype(sjOpts, 'subject', 'string');
SJ = readtable(SJ_CSV, sjOpts);
sjSubject  = strtrim(string(SJ.subject));
SJ.subjnum = nan(height(SJ),1);
for ii = 1:height(SJ)
    if ismissing(sjSubject(ii)), continue; end
    tok = regexp(char(sjSubject(ii)), '^\s*(\d+)', 'tokens', 'once');
    if ~isempty(tok), SJ.subjnum(ii) = str2double(tok{1}); end
end
SJ.group = upper(strtrim(string(SJ.group)));
SJ.time  = lower(strtrim(string(SJ.time)));
if any(isnan(SJ.subjnum))
    warning('%d SJ rows have an unrecognised subject label and cannot be matched.', ...
            sum(isnan(SJ.subjnum)));
end
fprintf('Loaded %d SJ fits: ADHD=%d rows, TD=%d rows (valid IDs: ADHD=%d, TD=%d).\n', ...
        height(SJ), sum(SJ.group=="ADHD"), sum(SJ.group=="TD"), ...
        sum(SJ.group=="ADHD" & isfinite(SJ.subjnum)), ...
        sum(SJ.group=="TD"   & isfinite(SJ.subjnum)));

DATA = struct('group',{},'time',{},'subjnum',{},'trials',{},'nmiss',{});
GROUPS = {'TD', 'ADHD'};
TIMES  = {'pre', 'post'};

for gi = 1:numel(GROUPS)
    grp = string(GROUPS{gi});
    for ti = 1:numel(TIMES)
        tp = string(TIMES{ti});
        folder = fullfile(SIFI_ROOT, [GROUPS{gi} TIMES{ti}]);
        files = dir(fullfile(folder, 'processed_*.csv'));
        if isempty(files)
            error('No processed SIFI files found in %s', folder);
        end

        for i = 1:numel(files)
            fpath = fullfile(files(i).folder, files(i).name);
            T = readtable(fpath);
            if ~all(ismember({'F','B','SOA','response'}, T.Properties.VariableNames))
                warning('Required columns not found in %s; file skipped.', fpath);
                continue;
            end
            token = regexp(files(i).name, '\d+', 'match', 'once');
            if isempty(token)
                warning('No numeric participant ID in %s; file skipped.', fpath);
                continue;
            end
            sn = str2double(token);

            resp  = double(T.response);
            keep  = ismember(resp,[1 2]);
            nmiss = sum(~keep);
            trials = [double(T.F(keep)), double(T.B(keep)), ...
                      double(T.SOA(keep)), double(resp(keep) == 2)];

            DATA(end+1) = struct('group',grp,'time',tp,'subjnum',sn, ...
                                 'trials',trials,'nmiss',nmiss); %#ok<SAGROW>
        end
    end
end
fprintf('Loaded %d SIFI subject-cells.\n', numel(DATA));
RESULT_VARS = {'subject','group','time','model','strategy', ...
    'pcommon','sigmaV','sigmaA','sigmap','mup','sigma_t','delta', ...
    'free_pcommon','free_sigmaV','free_sigmaA','free_sigmap','free_mup', ...
    'free_sigma_t','free_delta','sigma_t_SJ','delta_SJ','temporal_source', ...
    'nll','BIC','k_free','R2','R2_ceiling','R2_norm','G2','G2_df','G2_p', ...
    'cv_loglik','n_restarts_converged','n_restarts','n_trials', ...
    'n_conditions','n_miss','n_sim'};

if exist(CSVFILE,'file')
    res = readtable(CSVFILE, 'TextType','string');
    missingVars = setdiff(RESULT_VARS, res.Properties.VariableNames);
    if ~isempty(missingVars)
        error('Existing output is missing columns: %s', strjoin(missingVars, ', '));
    end
    res.group = string(res.group); res.time = string(res.time);
    res.model = string(res.model); res.strategy = string(res.strategy);
    res.temporal_source = string(res.temporal_source);
    res = res(:, RESULT_VARS);
    fprintf('Resuming from %s (%d completed model fits).\n', CSVFILE, height(res));
else
    res = table();
end
tStart = tic;

for di = 1:numel(DATA)

    D   = DATA(di);
    agg = aggTrials(D.trials);
    N   = sum(agg(:,4));

    m = SJ.group==D.group & SJ.time==D.time & SJ.subjnum==D.subjnum;
    if ~any(m)
        warning('No SJ fit for %s %s subj %d -- skipped.', D.group, D.time, D.subjnum);
        continue;
    end
    sjRow = SJ(find(m,1), :);

    predStore = cell(numel(MODELS),1);

    for mi = 1:numel(MODELS)

        M = MODELS(mi);

        cfg = struct();
        cfg.free      = M.free;
        cfg.fixedvals = FIXEDVALS;
        if M.is_standard
            cfg.fixedvals(3) = 0.33;  % sigmaA
            cfg.fixedvals(4) = 1.2;   % sigmap
            cfg.fixedvals(5) = 1.4;   % mup
        end
        cfg.sigma_tp  = SIGMA_TP;
        cfg.mu_t      = MU_T;
        switch M.temporal
            case 'free'
                cfg.sigma_t = sjRow.sigma_t;  cfg.delta = sjRow.delta;
            case 'freeboth'
                cfg.sigma_t = sjRow.sigma_t;  cfg.delta = sjRow.delta;
            case 'fixed60'
                cfg.sigma_t = 60;             cfg.delta = 0;
            otherwise
                error('Unknown temporal specification: %s', M.temporal);
        end
        cfg.fixedvals(6) = cfg.sigma_t;
        cfg.fixedvals(7) = cfg.delta;

        nFree = sum(cfg.free);
        lb = LB(cfg.free); ub = UB(cfg.free);
        plb = PLB(cfg.free); pub = PUB(cfg.free);

        Z = makeZ(agg, N_SIM, cfg, ZSEED);

        % Resume at model granularity. Rebuild the prediction from the saved
        % parameters so figures still contain curves for skipped models.
        done = false(height(res),1);
        if ~isempty(res)
            done = res.subject==D.subjnum & res.group==D.group & ...
                   res.time==D.time & res.model==string(M.name);
        end
        if any(done)
            old = res(find(done,1,'last'),:);
            pSaved = [old.pcommon, old.sigmaV, old.sigmaA, old.sigmap, ...
                      old.mup, old.sigma_t, old.delta];
            [~, predStore{mi}] = simulate_2DBCIst(pSaved(cfg.free), agg, ...
                char(old.strategy), 'mll', cfg, Z);
            fprintf('  %-5s %-4s s%02d | %s | already in CSV -- skipped\n', ...
                    D.group, D.time, D.subjnum, M.name);
            continue;
        end

        allS = struct();
        for k = 1:numel(STRA_LIST)
            stra = STRA_LIST{k};
            bNLL = inf; bP = nan(1,nFree); aN = nan(1,NUM_RAND);
            for r = 1:NUM_RAND
                rng(RANDSEEDS(r),'twister');
                x0 = plb + rand(1,nFree).*(pub-plb);
                f  = @(x) simulate_2DBCIst(x, agg, stra, 'mll', cfg, Z);
                [xb, fb] = bads(f, x0, lb, ub, plb, pub, [], badsOpts);
                aN(r) = fb;
                if fb < bNLL, bNLL = fb; bP = xb; end
            end
            allS.(stra) = struct('p',bP,'nll',bNLL, ...
                                 'bic', nFree*log(N) + 2*bNLL, ...
                                 'nconv', sum(aN < bNLL + 0.01));
        end

        bics = cellfun(@(s) allS.(s).bic, STRA_LIST);
        [~, wi] = min(bics);
        win = STRA_LIST{wi};
        W   = allS.(win);

        [~, pm, pd, ntr, r2] = simulate_2DBCIst(W.p, agg, win, 'mll', cfg, Z);
        predStore{mi} = pm;

        % Binomial-noise ceiling and deviance goodness of fit.
        varObs   = var(pd,0);
        varNoise = mean(pd.*(1-pd)./ntr);
        r2Ceil   = NaN; r2Norm = NaN;
        if varObs > 0, r2Ceil = max(varObs-varNoise,0)/varObs; end
        if r2Ceil > 0.15, r2Norm = r2/r2Ceil; end

        kTwo = agg(:,5);
        t1 = kTwo.*log(max(pd,realmin));           t1(kTwo==0) = 0;
        t2 = (ntr-kTwo).*log(max(1-pd,realmin));   t2(ntr-kTwo==0) = 0;
        nllSat = -sum(t1+t2);
        G2   = 2*(W.nll - nllSat);
        dfG2 = size(agg,1) - nFree;
        pG2  = NaN; if dfG2 > 0, pG2 = 1 - gammainc(max(G2,0)/2, dfG2/2); end

        if DO_CV
            cvLL = 0;
            half = foldIndex(D.trials);
            for fold = 1:2
                aFit  = aggTrials(D.trials(half ~= fold, :));
                aTest = aggTrials(D.trials(half == fold, :));
                Zf = makeZ(aFit, N_SIM, cfg, ZSEED+fold);
                bN = inf; bPf = nan(1,nFree);
                for r = 1:NUM_RAND_CV
                    rng(RANDSEEDS(r),'twister');
                    x0 = plb + rand(1,nFree).*(pub-plb);
                    f  = @(x) simulate_2DBCIst(x, aFit, win, 'mll', cfg, Zf);
                    [xb, fb] = bads(f, x0, lb, ub, plb, pub, [], badsOpts);
                    if fb < bN, bN = fb; bPf = xb; end
                end
                Zt = makeZ(aTest, N_SIM, cfg, ZSEED+10+fold);
                cvLL = cvLL - simulate_2DBCIst(bPf, aTest, win, 'mll', cfg, Zt);
            end
        else
            cvLL = NaN;
        end

        pFull = cfg.fixedvals; pFull(cfg.free) = W.p;

        newRow = table( ...
            D.subjnum, string(D.group), string(D.time), string(M.name), string(win), ...
            pFull(1), pFull(2), pFull(3), pFull(4), pFull(5), pFull(6), pFull(7), ...
            double(cfg.free(1)), double(cfg.free(2)), double(cfg.free(3)), ...
            double(cfg.free(4)), double(cfg.free(5)), double(cfg.free(6)), ...
            double(cfg.free(7)), sjRow.sigma_t, sjRow.delta, ...
            string(M.temporal_source), ...
            W.nll, W.bic, nFree, r2, r2Ceil, r2Norm, G2, dfG2, pG2, cvLL, ...
            W.nconv, NUM_RAND, N, size(agg,1), D.nmiss, N_SIM, ...
            'VariableNames', RESULT_VARS);
        if width(res)==0, res = newRow;
        else,             res = [res; newRow]; %#ok<AGROW>
        end

        writetable(res, CSVFILE);

        fprintf('  %-5s %-4s s%02d | %s | %s | pc=%.3f sV=%.2f sA=%.2f st=%.1f d=%.1f | R2=%.3f (ceil %.2f) BIC=%7.1f\n', ...
                D.group, D.time, D.subjnum, M.name, win, ...
                pFull(1), pFull(2), pFull(3), pFull(6), pFull(7), r2, r2Ceil, W.bic);
    end

    writetable(res, CSVFILE);

    plot_SIFI_subject(agg, predStore, {MODELS.short_name}, D, OUTDIR);

    fprintf('[%d/%d] %s %s s%02d done (%.1f min)\n', di, numel(DATA), ...
            D.group, D.time, D.subjnum, toc(tStart)/60);
end

fprintf('\nAll done in %.1f min.  Results: %s\n', toc(tStart)/60, CSVFILE);

fprintf('\nModel summary\n');
for mi = 1:numel(MODELS)
    m = res.model == string(MODELS(mi).name);
    fprintf('%-38s k=%d  BIC %8.1f  R2 %.3f  R2norm %.3f  G2p>.05 %3d/%3d  cvLL %8.1f\n', ...
        MODELS(mi).short_name, median(res.k_free(m)), median(res.BIC(m)), ...
        median(res.R2(m),'omitnan'), median(res.R2_norm(m),'omitnan'), ...
        sum(res.G2_p(m) > .05), sum(m), median(res.cv_loglik(m),'omitnan'));
end

fprintf('\nMulti-start diagnostic: median %.1f/%d restarts reached the optimum\n', ...
        median(res.n_restarts_converged), NUM_RAND);
