function lTr = temporalLogRatio(ntV, ntA, sigma_t, sigma_tp, mu_t)
% Temporal log evidence ratio: log P(x_t|C=1) - log P(x_t|C=2).
%
%   lTr = temporalLogRatio(ntV, ntA, sigma_t, sigma_tp, mu_t)
%
% Common cause    : one source z ~ N(mu_t, sigma_tp) generates both onsets
% Separate causes : two independent sources drawn from the same prior
%
% Both temporal channels share sigma_t (the equal-noise reparameterisation),
% so every variance-only term is a scalar and the 2*pi factors cancel exactly,
% leaving one constant plus four quadratic terms.
%
% This quantity is precomputed when temporal parameters are fixed and
% recomputed during fitting when sigma_t or delta is free.

vt   = sigma_t.^2;
vtp  = sigma_tp.^2;
v12  = 2*vt;                 % variance of (ntV - ntA)
w    = vt/2 + vtp;           % variance of the mean onset plus the prior
vtp1 = vt + vtp;

Cst = 0.5 * log( (vtp1 .* vtp1) ./ (v12 .* w) );
muN = 0.5 * (ntV + ntA);

lTr = Cst - (ntV - ntA).^2 ./ (2*v12) ...
          - (muN - mu_t).^2 ./ (2*w) ...
          + (ntV - mu_t).^2 ./ (2*vtp1) ...
          + (ntA - mu_t).^2 ./ (2*vtp1);
end
