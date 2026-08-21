function plot_SJ_subject(figData, figModel, LABELS, subj, grp, outdir)
% Plot observed and fitted SJ curves before and after training.
%
%   figData{i}  = [SOA, p_observed, n_trials]   (empty if that cell was skipped)
%   figModel{i} = [SOA_dense, p_predicted]
%   LABELS      = {'pre','post'}
%
nP = numel(LABELS);

if strcmpi(grp, 'ADHD')
    cModel = [0.753 0.224 0.169];   % #C0392B
else
    cModel = [0.169 0.169 0.169];   % #2B2B2B
end
cData = [0.35 0.35 0.35];

fig = figure('Color','w','Units','pixels', ...
             'Position',[100 100 520*nP 460], 'Visible','off');
tl = tiledlayout(fig, 1, nP, 'TileSpacing','compact', 'Padding','compact');

for i = 1:nP
    ax = nexttile(tl, i); hold(ax,'on');

    hM = []; hD = [];
    if ~isempty(figModel{i})
        hM = plot(ax, figModel{i}(:,1), figModel{i}(:,2), '-', ...
                  'Color', cModel, 'LineWidth', 3.2);
    end
    if ~isempty(figData{i})
        plot(ax, figData{i}(:,1), figData{i}(:,2), '-', ...
             'Color', [cData 0.30], 'LineWidth', 1.3);
        hD = plot(ax, figData{i}(:,1), figData{i}(:,2), 'o', ...
                  'MarkerSize', 9, 'MarkerFaceColor', cData, ...
                  'MarkerEdgeColor', 'w', 'LineWidth', 1.1);
    end

    text(ax, 0.04, 0.95, upper(LABELS{i}), 'Units','normalized', ...
         'FontSize', 18, 'FontWeight','bold', 'Color', [0.25 0.25 0.25], ...
         'HorizontalAlignment','left', 'VerticalAlignment','top');

    xlim(ax, [-330 330]);
    ylim(ax, [0 1]);
    xticks(ax, [-300 -150 0 150 300]);
    yticks(ax, 0:0.25:1);

    set(ax, 'FontSize', 18, 'FontWeight','bold', 'LineWidth', 1.8, ...
            'TickDir','out', 'Box','off', 'XColor','k', 'YColor','k', ...
            'TickLength',[0.020 0.020]);

    if i > 1, set(ax, 'YTickLabel', []); end

    if i == 1 && ~isempty(hM) && ~isempty(hD)
        lg = legend(ax, [hD hM], {'Data','Model'}, 'Location','southwest', ...
                    'FontSize', 15, 'Box','off');
        lg.ItemTokenSize = [20 10];
    end
end

xlabel(tl, 'SOA (ms)', 'FontSize', 22, 'FontWeight','bold');
ylabel(tl, 'P(simultaneous)', 'FontSize', 22, 'FontWeight','bold');

safe = regexprep(strtrim(char(subj)), '\s+', '_');
stem = fullfile(outdir, sprintf('%s_%s', char(grp), safe));

if exist('exportgraphics', 'file')
    exportgraphics(fig, [stem '.png'], 'Resolution', 300);
    exportgraphics(fig, [stem '.pdf'], 'ContentType','vector');
else
    print(fig, [stem '.png'], '-dpng', '-r300');
    print(fig, [stem '.pdf'], '-dpdf', '-vector');
end

close(fig);
end
