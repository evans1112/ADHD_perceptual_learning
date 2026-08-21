function plot_SIFI_subject(agg, predStore, modelNames, D, outdir)
% PLOT_SIFI_SUBJECT  One figure per SIFI subject-cell: the fission illusion
%                    rate against SOA, observed and predicted on the same axes.
%
%   Only the illusion condition is drawn (F1B2: one flash, two beeps), so the
%   y axis is literally P(illusion) -- the probability of reporting two
%   flashes when only one was presented.  The other 14 conditions still enter
%   the likelihood; they are simply not plotted.
%
%   agg        [ F , B , SOA , n_trials , k_reported_two ]
%   predStore  cell array, one predicted vector per model (same row order as agg)
%   modelNames cell array of model labels
%   D          struct with .group .time .subjnum
%
sel = (agg(:,1) == 1) & (agg(:,2) == 2);         % F1B2 = fission illusion
[x, o] = sort(agg(sel,3));
yd = agg(sel,5) ./ max(agg(sel,4),1);
yd = yd(o);

if strcmpi(D.group,'ADHD'), cData = [0.753 0.224 0.169];
else,                       cData = [0.169 0.169 0.169];
end
cMod = [0.18 0.46 0.71; ...
        0.85 0.37 0.01; ...
        0.47 0.25 0.62; ...
        0.30 0.60 0.30; ...
        0.64 0.42 0.18];
if numel(predStore) > size(cMod,1)
    extra = lines(numel(predStore) - size(cMod,1));
    cMod = [cMod; extra];
end

fig = figure('Color','w','Units','pixels','Position',[100 100 900 620], ...
             'Visible','off');
ax = axes(fig); hold(ax,'on');

h = gobjects(numel(predStore),1);
for mi = 1:numel(predStore)
    if isempty(predStore{mi}), continue; end
    ym = predStore{mi}(sel); ym = ym(o);
    h(mi) = plot(ax, x, ym, '-', 'Color', cMod(mi,:), 'LineWidth', 2.8);
end

plot(ax, x, yd, '-', 'Color', [cData 0.30], 'LineWidth', 1.4);
hd = plot(ax, x, yd, 'o', 'MarkerSize', 10, 'MarkerFaceColor', cData, ...
          'MarkerEdgeColor','w', 'LineWidth', 1.2);

xlim(ax,[-330 330]); ylim(ax,[0 1]);
xticks(ax,[-300 -150 0 150 300]); yticks(ax,0:0.25:1);
set(ax,'FontSize',19,'FontWeight','bold','LineWidth',1.8,'TickDir','out', ...
       'Box','off','XColor','k','YColor','k','TickLength',[0.018 0.018]);

xlabel(ax,'SOA (ms)','FontSize',22,'FontWeight','bold');
ylabel(ax,'P(illusion)','FontSize',22,'FontWeight','bold');

ok = isgraphics(h);
lg = legend(ax, [hd; h(ok)], [{'Data'}, modelNames(ok)], ...
            'Orientation','horizontal', 'Location','northoutside', ...
            'NumColumns',3, 'FontSize',13, 'Box','off');
lg.ItemTokenSize = [20 10];

% ---------------- save ----------------------------------------------------
stem = fullfile(outdir, sprintf('%s_%s_s%02d', char(D.group), char(D.time), D.subjnum));
if exist('exportgraphics','file')
    exportgraphics(fig, [stem '.png'], 'Resolution', 300);
    exportgraphics(fig, [stem '.pdf'], 'ContentType','vector');
else
    print(fig, [stem '.png'], '-dpng', '-r300');
    print(fig, [stem '.pdf'], '-dpdf', '-vector');
end
close(fig);
end
