function Z = makeZ(agg, n, cfg, seed)
% Pre-draw common random numbers for deterministic likelihood evaluation.
%
% The temporal log evidence ratio is precomputed at the fixed temporal
% parameters. Raw temporal samples are also retained so that it can be
% recomputed when sigma_t or delta is estimated.
%
% INPUTS
%   agg   [ F , B , SOA , n_trials , k_two ]   one row per unique stimulus
%   n     simulated trials per condition
%   cfg   .sigma_t .delta .sigma_tp .mu_t  (.free optional)
%   seed  RNG seed for the draws
%
% OUTPUT
%   Z.zV .zA        K x n standard normals, numerosity channel
%   Z.ztV .ztA      K x n temporal samples at fixed parameter values
%   Z.rawtV .rawtA  K x n standard normals, temporal channel
%   Z.soa           K x 1 SOA
%   Z.match         K x n uniforms used by probability matching
%   Z.lTr           K x n temporal log evidence ratio

rs  = RandStream('mt19937ar', 'Seed', seed);
SOA = agg(:,3);
K   = size(agg,1);

Z.zV     = randn(rs, K, n);
Z.zA     = randn(rs, K, n);
Z.rawtV  = randn(rs, K, n);
Z.rawtA  = randn(rs, K, n);
Z.match  = rand(rs, K, n);
Z.soa    = SOA;

% Temporal channel at the fixed parameter values.
s_t  = max(abs(cfg.sigma_t), 1);
Z.ztV = 0                      + s_t .* Z.rawtV;
Z.ztA = SOA + cfg.delta        + s_t .* Z.rawtA;

Z.lTr = temporalLogRatio(Z.ztV, Z.ztA, s_t, abs(cfg.sigma_tp), cfg.mu_t);
end
