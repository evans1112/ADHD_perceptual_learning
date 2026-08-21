function half = foldIndex(trials)
% Assign trials to two folds within each stimulus condition.
%
%   half = foldIndex(trials)      trials = [ F , B , SOA , reported_two ]
%
[~, ~, ic] = unique(trials(:,1:3), 'rows');
half = zeros(size(ic));
for c = 1:max(ic)
    idx = find(ic == c);
    half(idx) = mod(0:numel(idx)-1, 2) + 1;
end
end
