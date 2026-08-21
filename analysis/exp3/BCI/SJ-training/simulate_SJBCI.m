function [loss, pmodel, pdata, soas, ntrials, mr2] = simulate_SJBCI(paras, data, stra, fittype, fixparas)
% Bayesian causal-inference model for the simultaneity-judgment task.
%
% Temporal measurements have equal sensory noise:
%   x_V ~ N(0, sigma_t)
%   x_A ~ N(SOA + delta, sigma_t)
%
% Under a common cause, both measurements arise from one temporal source;
% under separate causes, they arise from independent sources with prior
% N(mu_t, sigma_tp). With d = x_A - x_V and
% M = (x_V + x_A)/2 - mu_t, the log evidence ratio is
%
%   R = K + A*d^2 + B*M^2
%   A = -1/(4*s^2) + 1/(4*(s^2 + p^2))
%   B =  1/(s^2 + p^2) - 1/(s^2 + 2*p^2)
%   K = log((s^2 + p^2)/(s*sqrt(s^2 + 2*p^2)))
%
% Model selection ('sel') reports simultaneity when P(C=1|x) > .5.
% Probability matching ('mat') averages P(C=1|x). Both predictions are
% evaluated by deterministic Gaussian quadrature.
%
% Inputs
%   paras:    [pcommon, sigma_t, delta], optionally followed by lapse, gamma
%   data:     [SOA, n_trials, n_simultaneous]
%   stra:     'sel' or 'mat'
%   fittype:  'mll' or 'sse'
%   fixparas: [sigma_tp, lapse, gamma, mu_t]
%
% Outputs
%   loss:     negative log likelihood or weighted SSE
%   pmodel:   predicted simultaneous-response probability
%   pdata:    observed simultaneous-response proportion
%   soas:     SOA levels
%   ntrials:  trials per SOA level
%   mr2:      squared Pearson correlation between pmodel and pdata

if nargin < 5 || isempty(fixparas), fixparas = [300, 0.02, 0.5, 0]; end
if nargin < 4 || isempty(fittype),  fittype  = 'mll';               end
if nargin < 3 || isempty(stra),     stra     = 'sel';               end
if numel(fixparas) < 3, fixparas(3) = 0.5; end
if numel(fixparas) < 4, fixparas(4) = 0;   end

sigma_tp = abs(fixparas(1));
mu_t     = fixparas(4);               % temporal prior mean, FIXED (see above)

% ---- free parameters (guarded) -------------------------------------------
pcommon = min(max(paras(1), 1e-6), 1 - 1e-6);
s       = max(abs(paras(2)), 1);      % ms, keep away from 0
delta   = paras(3);                   % latency offset / PSS
p       = sigma_tp;

if numel(paras) >= 5
    lapse = min(max(paras(4), 0), 1);
    gamma = min(max(paras(5), 0), 1);
else
    lapse = fixparas(2);
    gamma = fixparas(3);
end

soas    = data(:,1);
ntrials = data(:,2);
ksim    = data(:,3);
pdata   = ksim ./ max(ntrials, 1);

% ---- quadratic-form coefficients -----------------------------------------
A = -1/(4*s^2) + 1/(4*(s^2 + p^2));                 % < 0
B =  1/(s^2 + p^2) - 1/(s^2 + 2*p^2);               % > 0
K = log( (s^2 + p^2) / ( s * sqrt(s^2 + 2*p^2) ) );

logitPC = log(pcommon) - log(1 - pcommon);

eff  = soas(:) + delta;              % latency-corrected SOA
mu_d = eff;              sd_d = s*sqrt(2);
mu_M = eff/2 - mu_t;     sd_M = s/sqrt(2);

nSOA   = numel(soas);
pmodel = zeros(nSOA,1);

switch stra

    % ------------------------------------------------------------------
    case 'sel'      % model selection -> 1-D quadrature over M
    % ------------------------------------------------------------------
        nz = 241;
        z  = linspace(-6, 6, nz);
        w  = exp(-0.5*z.^2);  w = w / sum(w);

        T = -logitPC - K;                      % = log((1-pc)/pc) - K

        for j = 1:nSOA
            M  = mu_M(j) + sd_M * z;           % 1 x nz
            Q  = (B * M.^2 - T) / (-A);        % threshold on d^2
            ok = Q > 0;
            pd = zeros(1, nz);
            if any(ok)
                r  = sqrt(Q(ok));
                % 0.5*erfc(-x/sqrt(2)) == normcdf(x), but erfc is in base
                % MATLAB whereas normcdf needs the Statistics Toolbox
                pd(ok) = 0.5*erfc(-(( r - mu_d(j))/sd_d)/sqrt(2)) ...
                       - 0.5*erfc(-((-r - mu_d(j))/sd_d)/sqrt(2));
            end
            pmodel(j) = sum(w .* pd);
        end

    % ------------------------------------------------------------------
    case 'mat'      % probability matching -> 2-D quadrature over (d, M)
    % ------------------------------------------------------------------
        nz = 121;
        z  = linspace(-6, 6, nz);
        w  = exp(-0.5*z.^2);  w = w / sum(w);
        W  = w(:) * w(:).';                    % nz x nz outer product

        for j = 1:nSOA
            d = (mu_d(j) + sd_d * z).';        % nz x 1
            M =  mu_M(j) + sd_M * z;           % 1  x nz
            L = K + A*(d.^2) + B*(M.^2) + logitPC;
            % numerically stable logistic
            pC  = zeros(size(L));
            pos = L >= 0;
            pC(pos)  = 1 ./ (1 + exp(-L(pos)));
            e        = exp(L(~pos));
            pC(~pos) = e ./ (1 + e);
            pmodel(j) = sum(sum(W .* pC));
        end

    otherwise
        error('simulate_SJBCI:badStrategy', 'stra must be ''sel'' or ''mat''');
end

% ---- habit / lapse mixture -----------------------------------------------
pmodel = lapse*gamma + (1 - lapse) * pmodel;
pmodel = min(max(pmodel, 1e-9), 1 - 1e-9);

% ---- goodness of fit -----------------------------------------------------
nll = -sum( ksim .* log(pmodel) + (ntrials - ksim) .* log(1 - pmodel) );

if strcmp(fittype, 'mll')
    loss = nll;
else
    loss = sum( (pmodel - pdata).^2 .* ntrials );   % weighted SSE fallback
end

if nSOA > 2 && std(pdata) > 0 && std(pmodel) > 0
    c   = corrcoef(pmodel, pdata);
    mr2 = c(2,1)^2;
else
    mr2 = NaN;
end

if ~isfinite(loss), loss = 1e10; end
end
