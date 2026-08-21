function agg = aggTrials(trials)
% Collapse trial-level SIFI data to one row per unique stimulus.
%
%   agg = aggTrials(trials)
%
%   trials  [ F , B , SOA , reported_two ]   one row per valid trial
%   agg     [ F , B , SOA , n_trials , k_reported_two ]
%
[u, ~, ic] = unique(trials(:,1:3), 'rows');
agg = [u, accumarray(ic, 1), accumarray(ic, trials(:,4))];
end
