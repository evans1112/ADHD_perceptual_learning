%% Parameter recovery for the Standard 2D BCI model (averaging only)
% All synthetic datasets are generated with model averaging and fitted with
% model averaging. This analysis tests recovery of the four focal parameters
% only; it does not perform decision-strategy recovery.

clear; clc;

scriptDir = fileparts(mfilename('fullpath'));
repositoryRoot = fileparts(fileparts(fileparts(fileparts(fileparts(scriptDir)))));
OUTDIR = fullfile(repositoryRoot, 'results', 'exp3', 'SIFI_model', ...
                  'parameter_recovery');
if ~exist(OUTDIR, 'dir'); mkdir(OUTDIR); end
addpath(scriptDir);
if isempty(which('bads'))
    error('BADS not found. Get it from https://github.com/acerbilab/bads and addpath(genpath(...)).');
end

N_DATASETS = 100;
N_SIM_GEN  = 10000;   % Monte Carlo samples/condition for data generation
N_SIM_FIT  = 1000;    % matches the empirical SIFI fitting analysis
N_RESTARTS = 5;       % matches the empirical SIFI fitting analysis
SEEDS = [13 24 131 113 3];
STRATEGY = 'ave';

% Parameter order: [pcommon sigmaV sigma_t delta]
TRUE_LO = [0.10 0.50  20 -80];
TRUE_HI = [0.90 2.00 150  80];

% Fitting bounds extend beyond the generating ranges.
LB  = [0.02 0.25   5 -140];
UB  = [0.98 2.50 220  140];
PLB = [0.08 0.40  15 -100];
PUB = [0.92 2.20 180  100];

cfg = struct();
cfg.free = logical([1 1 0 0 0 1 1]);
cfg.fixedvals = [0.5 1.0 0.33 1.2 1.4 60 0];
cfg.sigma_t = 60;
cfg.delta = 0;
cfg.sigma_tp = 300;
cfg.mu_t = 0;

% Experiment 3 SIFI design with 40 trials per condition.
soas = [-300 -200 -150 -100 -50 50 100 150 200 300]';
F = [ones(10,1); 2*ones(10,1); 1; 1; 2; 2];
B = [2*ones(10,1); 2*ones(10,1); 0; 1; 0; 1];
S = [soas; soas; 0; 0; 0; 0];
ntr = 40*ones(24,1);
agg0 = [F B S ntr zeros(24,1)];

% Stratified Latin-hypercube-like coverage of the requested true ranges.
rng(20260817,'twister');
u = zeros(N_DATASETS,4);
for j = 1:4
    u(:,j) = ((0:N_DATASETS-1)' + rand(N_DATASETS,1))/N_DATASETS;
    u(:,j) = u(randperm(N_DATASETS),j);
end
trueP = TRUE_LO + u.*(TRUE_HI-TRUE_LO);

badsOpts = bads('defaults');
badsOpts.Display = 'off';
badsOpts.UncertaintyHandling = false;

rows = table();
for i = 1:N_DATASETS
    % Generate accurate condition probabilities with averaging, then sample
    % one 40-trial binomial dataset per condition.
    Zg = makeZ(agg0, N_SIM_GEN, cfg, 70000+i);
    [~, pGen] = simulate_2DBCIst(trueP(i,:), agg0, STRATEGY, 'mll', cfg, Zg);
    rng(90000+i,'twister');
    kTwo = binornd(ntr, pGen);
    agg = [F B S ntr kTwo];

    % Fit the same averaging model, using fixed common random numbers.
    Zf = makeZ(agg, N_SIM_FIT, cfg, 80000+i);
    bestNLL = inf;
    bestP = nan(1,4);
    restartNLL = nan(N_RESTARTS,1);
    for r = 1:N_RESTARTS
        rng(SEEDS(r)+1000*i,'twister');
        x0 = PLB + rand(1,4).*(PUB-PLB);
        obj = @(x) simulate_2DBCIst(x, agg, STRATEGY, 'mll', cfg, Zf);
        [xb, fb] = bads(obj, x0, LB, UB, PLB, PUB, [], badsOpts);
        restartNLL(r) = fb;
        if fb < bestNLL
            bestNLL = fb;
            bestP = xb;
        end
    end

    % Compare the recovered and generating condition-probability surfaces.
    [~, pFit] = simulate_2DBCIst(bestP, agg0, STRATEGY, 'mll', cfg, Zg);
    c = corrcoef(pGen,pFit);
    probability_r2 = c(1,2)^2;
    probability_rmse = sqrt(mean((pFit-pGen).^2));
    n_restarts_at_best = sum(restartNLL <= bestNLL + 0.01);

    newRow = table(i, trueP(i,1), trueP(i,2), trueP(i,3), trueP(i,4), ...
        bestP(1), bestP(2), bestP(3), bestP(4), bestNLL, ...
        probability_r2, probability_rmse, n_restarts_at_best, ...
        'VariableNames', {'dataset','true_pcommon','true_sigmaV','true_sigma_t','true_delta', ...
        'recovered_pcommon','recovered_sigmaV','recovered_sigma_t','recovered_delta', ...
        'NLL','probability_R2','probability_RMSE','n_restarts_at_best'});
    rows = [rows; newRow]; %#ok<AGROW>
    writetable(rows, fullfile(OUTDIR, ...
        'standard_2DBCI_parameter_recovery_datasets.csv'));
    fprintf('[%03d/%03d] pC %.3f->%.3f  sV %.3f->%.3f  st %.1f->%.1f  d %.1f->%.1f\n', ...
        i,N_DATASETS,trueP(i,1),bestP(1),trueP(i,2),bestP(2), ...
        trueP(i,3),bestP(3),trueP(i,4),bestP(4));
end

% Parameter-level recovery statistics.
params = {'pcommon','sigmaV','sigma_t','delta'};
summary = table();
for j = 1:numel(params)
    p = params{j};
    x = rows.(['true_' p]);
    y = rows.(['recovered_' p]);
    rp = corr(x,y,'Type','Pearson');
    rs = corr(x,y,'Type','Spearman');
    beta = [ones(N_DATASETS,1) x]\y;
    bias = mean(y-x);
    mae = mean(abs(y-x));
    rmse = sqrt(mean((y-x).^2));
    summary = [summary; table(string(p),N_DATASETS,rp,rs,beta(1),beta(2),bias,mae,rmse, ...
        'VariableNames',{'parameter','n','pearson_r','spearman_rho','intercept','slope','bias','MAE','RMSE'})]; %#ok<AGROW>
end
writetable(summary, fullfile(OUTDIR, ...
    'standard_2DBCI_parameter_recovery_summary.csv'));

% Compact figure with identity lines.
labels = {'p_{common}','\sigma_V','\sigma_t (ms)','\delta (ms)'};
fig = figure('Color','w','Position',[100 100 1050 850]);
tiledlayout(2,2,'TileSpacing','compact','Padding','compact');
for j = 1:4
    nexttile;
    x = rows.(['true_' params{j}]);
    y = rows.(['recovered_' params{j}]);
    scatter(x,y,28,[0.22 0.48 0.68],'filled','MarkerFaceAlpha',0.68);
    hold on;
    lim = [min([x;y]) max([x;y])];
    pad = 0.05*max(diff(lim),eps);
    lim = lim + [-pad pad];
    plot(lim,lim,'--','Color',[0.25 0.25 0.25],'LineWidth',1.4);
    xlim(lim); ylim(lim); axis square;
    xlabel(['True ' labels{j}]); ylabel(['Recovered ' labels{j}]);
    title(sprintf('r = %.2f, MAE = %.2f',summary.pearson_r(j),summary.MAE(j)), ...
        'FontWeight','normal');
    set(gca,'FontName','Arial','FontSize',12,'LineWidth',1.2,'Box','off', ...
        'TickDir','out');
end
exportgraphics(fig, fullfile(OUTDIR, ...
    'standard_2DBCI_parameter_recovery.png'), 'Resolution',300);
exportgraphics(fig, fullfile(OUTDIR, ...
    'standard_2DBCI_parameter_recovery.pdf'), 'ContentType','vector');
close(fig);

fid = fopen(fullfile(OUTDIR, ...
    'standard_2DBCI_parameter_recovery_summary.txt'),'w');
if fid < 0
    error('Could not open the parameter-recovery summary file for writing.');
end
fprintf(fid,'Averaging-only parameter recovery\n');
fprintf(fid,'Datasets: %d; conditions: 24; trials/condition: 40; fit restarts: %d\n',N_DATASETS,N_RESTARTS);
fprintf(fid,'True ranges: pcommon [0.1,0.9], sigmaV [0.5,2.0], sigma_t [20,150] ms, delta [-80,80] ms\n\n');
for j = 1:height(summary)
    fprintf(fid,'%s: Pearson r=%.4f, Spearman rho=%.4f, slope=%.4f, bias=%.4f, MAE=%.4f, RMSE=%.4f\n', ...
        summary.parameter(j),summary.pearson_r(j),summary.spearman_rho(j),summary.slope(j), ...
        summary.bias(j),summary.MAE(j),summary.RMSE(j));
end
fprintf(fid,'\nMedian probability-surface R2: %.4f\n',median(rows.probability_R2));
fprintf(fid,'Median probability-surface RMSE: %.4f\n',median(rows.probability_RMSE));
fprintf(fid,'Median restarts within 0.01 NLL of best: %.1f/%d\n',median(rows.n_restarts_at_best),N_RESTARTS);
fclose(fid);

disp(summary);
fprintf('Median probability-surface R2: %.4f\n',median(rows.probability_R2));
