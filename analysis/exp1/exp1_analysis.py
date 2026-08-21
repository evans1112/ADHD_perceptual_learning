"""Experiment 1 analysis and figure generation.

The input files contain trial-level data from the visual-report SIFI task.
Response codes are 0 (omission), 1 (correct visual report), and 2
(illusion-consistent or otherwise incorrect visual report).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPOSITORY_ROOT / "data" / "exp1"
TD_DIR = DATA_DIR / "TD" / "visual"
ADHD_DIR = DATA_DIR / "ADHD" / "visual"
OUTPUT_DIR = REPOSITORY_ROOT / "results" / "exp1"


def setup_style():
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica Neue', 'Helvetica', 'DejaVu Sans'],
        'font.size': 11,
        'axes.titlesize': 13,
        'axes.titleweight': 'bold',
        'axes.labelsize': 12,
        'axes.labelweight': 'bold',
        'xtick.labelsize': 10.5,
        'ytick.labelsize': 10.5,
        'legend.fontsize': 9,
        'axes.linewidth': 1.8,
        'xtick.major.width': 1.8,
        'ytick.major.width': 1.8,
        'xtick.major.size': 5,
        'ytick.major.size': 5,
        'xtick.direction': 'out',
        'ytick.direction': 'out',
        'xtick.major.pad': 4,
        'ytick.major.pad': 4,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.08,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
    })


C = {
    'TD': '#2B2B2B',
    'ADHD': '#C0392B',
    'TD_fill': '#888888',
    'ADHD_fill': '#E57373',
    'bracket': '#1A1A1A',
}


STIMULI = ('F1', 'F2', 'F1B1', 'F2B2', 'F1B2', 'F2B1')
VALID_RESPONSE_CODES = {0, 1, 2}


def load_group(data_dir, group_name):
    files = sorted(data_dir.glob("sub*.xlsx"))
    if not files:
        raise FileNotFoundError(f"No subject files found in {data_dir}")
    subs = []
    for file_path in files:
        df = pd.read_excel(file_path)
        df.columns = [c.strip().lower() for c in df.columns]
        missing_columns = {'stimulus', 'response'} - set(df.columns)
        if missing_columns:
            missing = ', '.join(sorted(missing_columns))
            raise ValueError(f"{file_path.name} is missing required columns: {missing}")

        unexpected_stimuli = set(df['stimulus'].dropna()) - set(STIMULI)
        if unexpected_stimuli:
            raise ValueError(
                f"{file_path.name} contains unexpected stimulus labels: "
                f"{sorted(unexpected_stimuli)}"
            )
        unexpected_responses = set(df['response'].dropna()) - VALID_RESPONSE_CODES
        if unexpected_responses:
            raise ValueError(
                f"{file_path.name} contains unexpected response codes: "
                f"{sorted(unexpected_responses)}"
            )

        df['subject'] = file_path.stem
        df['group'] = group_name
        subs.append(df)
    print(f"  {group_name}: {len(subs)} subjects")
    return subs


def compute_metrics(df):
    valid = df[df['response'] != 0].copy()
    m = {
        'n_trials': len(df),
        'n_valid': len(valid),
        'missing_rate': 1 - len(valid) / len(df) if len(df) else np.nan,
    }
    for stim in STIMULI:
        all_trials = df[df['stimulus'] == stim]
        sub = valid[valid['stimulus'] == stim]
        n = len(sub)
        m[f'{stim}_acc'] = (sub['response'] == 1).sum() / n if n > 0 else np.nan
        m[f'{stim}_err'] = (sub['response'] == 2).sum() / n if n > 0 else np.nan
        m[f'{stim}_err_all'] = ((all_trials['response'] == 2).mean()
                                if len(all_trials) > 0 else np.nan)

    m['fission_rate'] = m['F1B2_err']
    m['fusion_rate'] = m['F2B1_err']

    f1b2 = valid[valid['stimulus'] == 'F1B2']
    f1b1 = valid[valid['stimulus'] == 'F1B1']
    hr = np.clip((f1b2['response'] == 2).mean(), 0.5/max(len(f1b2),1), 1-0.5/max(len(f1b2),1))
    fa = np.clip((f1b1['response'] == 2).mean(), 0.5/max(len(f1b1),1), 1-0.5/max(len(f1b1),1))
    m['d_fission'] = stats.norm.ppf(hr) - stats.norm.ppf(fa)
    m['c_fission'] = -0.5 * (stats.norm.ppf(hr) + stats.norm.ppf(fa))

    f2b1 = valid[valid['stimulus'] == 'F2B1']
    f2b2 = valid[valid['stimulus'] == 'F2B2']
    hr2 = np.clip((f2b1['response'] == 2).mean(), 0.5/max(len(f2b1),1), 1-0.5/max(len(f2b1),1))
    fa2 = np.clip((f2b2['response'] == 2).mean(), 0.5/max(len(f2b2),1), 1-0.5/max(len(f2b2),1))
    m['d_fusion'] = stats.norm.ppf(hr2) - stats.norm.ppf(fa2)
    m['c_fusion'] = -0.5 * (stats.norm.ppf(hr2) + stats.norm.ppf(fa2))

    return m


# Plotting helpers
def add_panel_label(ax, label, x=-0.18, y=1.10):
    ax.text(x, y, label, transform=ax.transAxes,
            fontsize=18, fontweight='bold', va='top', ha='left',
            color='#000000')


def add_bracket(ax, x1, x2, y, p, lw=1.5):
    h = (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.015
    ax.plot([x1, x1, x2, x2], [y-h, y, y, y-h], color=C['bracket'], lw=lw,
            clip_on=False)
    if p < 0.001:
        txt = '***'
    elif p < 0.01:
        txt = '**'
    elif p < 0.05:
        txt = '*'
    else:
        txt = 'n.s.'
    ax.text((x1+x2)/2, y + h*0.5, txt, ha='center', va='bottom',
            fontsize=12, fontweight='bold', color=C['bracket'])


def cohens_d(a, b):
    pooled = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)
    return (np.mean(a) - np.mean(b)) / pooled if pooled > 0 else 0


def welch_comparison(adhd, td):
    """Return a Welch test and confidence interval for ADHD minus TD."""
    adhd = np.asarray(adhd, dtype=float)
    td = np.asarray(td, dtype=float)
    result = stats.ttest_ind(adhd, td, equal_var=False)
    va = np.var(adhd, ddof=1)
    vt = np.var(td, ddof=1)
    se = np.sqrt(va / len(adhd) + vt / len(td))
    df = (va / len(adhd) + vt / len(td))**2 / (
        (va / len(adhd))**2 / (len(adhd) - 1)
        + (vt / len(td))**2 / (len(td) - 1)
    )
    diff = np.mean(adhd) - np.mean(td)
    ci_low, ci_high = stats.t.interval(0.95, df, loc=diff, scale=se)
    return result.statistic, df, result.pvalue, diff, ci_low, ci_high


def holm_adjust(p_values):
    """Apply Holm's sequential adjustment to a set of p-values."""
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    adjusted = np.empty_like(p_values)
    running_max = 0.0
    m = len(p_values)
    for rank, idx in enumerate(order):
        running_max = max(running_max, (m - rank) * p_values[idx])
        adjusted[idx] = min(1.0, running_max)
    return adjusted


# Panel A: task schematic
def plot_panel_A(save):
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.5, 5.5)
    ax.axis('off')

    conds = [
        ('F1B1', [1], [1], 'Congruent', '#444444'),
        ('F1B2', [1], [1, 2], 'Fission illusion', C['ADHD']),
        ('F2B1', [1, 2], [1], 'Fusion illusion', '#2471A3'),
        ('F2B2', [1, 2], [1, 2], 'Congruent', '#444444'),
    ]

    for i, (label, flashes, beeps, desc, color) in enumerate(conds):
        y = 3.8 - i * 1.05
        ax.text(0.8, y, label, fontsize=12, fontweight='bold', ha='left',
                va='center', color='#000', family='monospace')
        for j in range(len(flashes)):
            ax.plot(3.2 + j*0.55, y, 'o', color='#F4D03F', markersize=13,
                    markeredgecolor='#D4AC0D', markeredgewidth=1.5, zorder=5)
        ax.text(4.3, y, '+', fontsize=12, ha='center', va='center',
                color='#555', fontweight='bold')
        for j in range(len(beeps)):
            ax.plot(5.0 + j*0.55, y, 's', color='#5DADE2', markersize=10,
                    markeredgecolor='#2E86C1', markeredgewidth=1.5, zorder=5)
        ax.annotate('', xy=(7.2, y), xytext=(6.2, y),
                    arrowprops=dict(arrowstyle='->', color='#333', lw=2.0))
        ax.text(7.5, y, desc, fontsize=11, ha='left', va='center',
                color=color, fontweight='bold')

    ax.plot(2.5, -0.1, 'o', color='#F4D03F', markersize=9,
            markeredgecolor='#D4AC0D', markeredgewidth=1.2)
    ax.text(3.0, -0.1, 'Flash', fontsize=10, va='center', fontweight='bold', color='#333')
    ax.plot(4.8, -0.1, 's', color='#5DADE2', markersize=8,
            markeredgecolor='#2E86C1', markeredgewidth=1.2)
    ax.text(5.3, -0.1, 'Beep', fontsize=10, va='center', fontweight='bold', color='#333')

    add_panel_label(ax, 'A', x=0.0, y=1.02)
    fig.savefig(save, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved {save.name}")


# Panels B and C: illusion rates
def plot_panel_B(mdf, save):
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.8))

    for ax_i, (col, title, panel_lbl) in enumerate([
        ('fission_rate', 'Fission illusion (F1B2)', 'B'),
        ('fusion_rate', 'Fusion illusion (F2B1)', 'C'),
    ]):
        ax = axes[ax_i]
        td = mdf[mdf['group'] == 'TD'][col].dropna().values
        adhd = mdf[mdf['group'] == 'ADHD'][col].dropna().values

        for g_i, (data, grp) in enumerate([(td, 'TD'), (adhd, 'ADHD')]):
            x = g_i
            color = C[grp]
            fill = C[f'{grp}_fill']

            from scipy.stats import gaussian_kde
            if len(data) >= 3:
                kde = gaussian_kde(data, bw_method=0.35)
                yg = np.linspace(max(0, data.min()-0.08), min(1, data.max()+0.08), 150)
                dens = kde(yg)
                dens = dens / dens.max() * 0.38
                ax.fill_betweenx(yg, x + 0.06, x + 0.06 + dens,
                                 alpha=0.35, color=fill, linewidth=0)
                ax.plot(x + 0.06 + dens, yg, color=color, lw=1.2, alpha=0.7)

            rng = np.random.default_rng(42 + g_i + ax_i)
            jitter = rng.uniform(-0.22, -0.05, len(data))
            ax.scatter(x + jitter, data, s=28, color=fill, edgecolors=color,
                       linewidth=0.6, alpha=0.75, zorder=3)

            mean = np.mean(data)
            sem = stats.sem(data)
            ax.plot([x - 0.04, x + 0.04], [mean, mean], color=color,
                    lw=3.5, zorder=6, solid_capstyle='round')
            ax.plot([x, x], [mean - sem, mean + sem], color=color,
                    lw=2.0, zorder=5, solid_capstyle='round')

        _, _, p, _, _, _ = welch_comparison(adhd, td)
        y_top = max(td.max(), adhd.max()) + 0.08
        add_bracket(ax, 0, 1, y_top, p)

        d = cohens_d(adhd, td)
        ax.text(0.97, 0.03, f'd = {d:.2f}', transform=ax.transAxes,
                fontsize=9, ha='right', va='bottom', color='#666',
                fontstyle='italic')

        ax.set_xticks([0, 1])
        ax.set_xticklabels(['TD', 'ADHD'], fontweight='bold')
        ax.set_ylabel('Illusion rate', fontweight='bold')
        ax.set_title(title, fontsize=12, fontweight='bold', pad=10)
        ax.set_xlim(-0.55, 1.65)
        ax.set_ylim(-0.03, y_top + 0.15)

        add_panel_label(ax, panel_lbl)

    fig.tight_layout(w_pad=3)
    fig.savefig(save, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved {save.name}")


# Panel D: signal-detection sensitivity
def plot_panel_D(mdf, save):
    fig, ax = plt.subplots(figsize=(4.5, 3.8))

    positions = {'TD_fission': 0, 'TD_fusion': 0.8,
                 'ADHD_fission': 2.2, 'ADHD_fusion': 3.0}

    for key, x in positions.items():
        grp, ill = key.split('_')
        data = mdf[mdf['group'] == grp][f'd_{ill}'].dropna().values
        color = C[grp]
        fill = C[f'{grp}_fill']
        alpha = 0.9 if ill == 'fission' else 0.45

        mean = np.mean(data)
        sem = stats.sem(data)
        ax.bar(x, mean, width=0.65, color=color, alpha=alpha,
               edgecolor=color, linewidth=1.2, zorder=2)
        ax.errorbar(x, mean, yerr=sem, fmt='none', ecolor='#000',
                    elinewidth=1.5, capsize=4, capthick=1.5, zorder=4)

        seed = {'TD_fission': 101, 'TD_fusion': 102,
                'ADHD_fission': 103, 'ADHD_fusion': 104}[key]
        rng = np.random.default_rng(seed)
        jit = rng.uniform(-0.15, 0.15, len(data))
        ax.scatter(x + jit, data, s=18, color='white', edgecolors=color,
                   linewidth=0.7, alpha=0.65, zorder=3)

    td_f = mdf[mdf['group'] == 'TD']['d_fission'].dropna().values
    adhd_f = mdf[mdf['group'] == 'ADHD']['d_fission'].dropna().values
    _, p = stats.ttest_ind(td_f, adhd_f, equal_var=False)
    y_top = max(ax.get_ylim()[1], max(td_f.mean(), adhd_f.mean()) + 1.0)
    add_bracket(ax, 0, 2.2, y_top, p)

    ax.set_xticks([0.4, 2.6])
    ax.set_xticklabels(['TD', 'ADHD'], fontweight='bold')
    ax.set_ylabel("d'", fontweight='bold')
    ax.set_title("Sensitivity (d')", fontsize=13, fontweight='bold', pad=10)
    ax.axhline(0, color='#BBBBBB', lw=1.0, ls='--', zorder=0)

    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(facecolor='#555', alpha=0.9, label='Fission'),
        Patch(facecolor='#555', alpha=0.4, label='Fusion'),
    ], loc='upper right', fontsize=9, frameon=False)

    add_panel_label(ax, 'D')
    fig.tight_layout()
    fig.savefig(save, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved {save.name}")


# Panel E: accuracy by condition
def plot_panel_E(mdf, save):
    fig, ax = plt.subplots(figsize=(6, 3.5))

    conds = ['F1', 'F2', 'F1B1', 'F2B2', 'F1B2', 'F2B1']
    x = np.arange(len(conds))
    bw = 0.38

    for g_i, grp in enumerate(['TD', 'ADHD']):
        gdf = mdf[mdf['group'] == grp]
        means = [gdf[f'{c}_acc'].mean() for c in conds]
        sems = [gdf[f'{c}_acc'].sem() for c in conds]
        color = C[grp]
        offset = -bw/2 + g_i * bw

        ax.bar(x + offset, means, bw, color=color,
               alpha=0.7 if grp == 'TD' else 0.65,
               edgecolor=color, linewidth=1.0, label=grp, zorder=2)
        ax.errorbar(x + offset, means, yerr=sems, fmt='none',
                    ecolor='#000', elinewidth=1.3, capsize=3, capthick=1.3, zorder=3)

    ax.axvspan(3.55, 5.45, alpha=0.07, color='#E74C3C', zorder=0)
    ax.text(4.5, 1.03, 'Incongruent', fontsize=9, ha='center',
            color='#999', fontstyle='italic', fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(conds, fontweight='bold')
    ax.set_ylabel('Accuracy', fontweight='bold')
    ax.set_title('Accuracy across conditions', fontsize=13, fontweight='bold', pad=10)
    ax.set_ylim(0, 1.12)
    ax.legend(fontsize=10, frameon=False, loc='lower left')

    add_panel_label(ax, 'E')
    fig.tight_layout()
    fig.savefig(save, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved {save.name}")


# Composite figure
def plot_composite(mdf, save):
    from matplotlib.gridspec import GridSpec

    fig = plt.figure(figsize=(10, 11))
    gs = GridSpec(3, 2, figure=fig, hspace=0.42, wspace=0.38,
                  height_ratios=[1.0, 1.0, 0.85])

    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.set_xlim(0, 10)
    ax_a.set_ylim(-0.3, 5.0)
    ax_a.axis('off')
    conds = [
        ('F1B1', [1], [1], 'Congruent', '#444'),
        ('F1B2', [1], [1, 2], 'Fission', C['ADHD']),
        ('F2B1', [1, 2], [1], 'Fusion', '#2471A3'),
        ('F2B2', [1, 2], [1, 2], 'Congruent', '#444'),
    ]
    for i, (lab, fl, bp, desc, col) in enumerate(conds):
        y = 3.5 - i * 0.95
        ax_a.text(0.5, y, lab, fontsize=11, fontweight='bold', family='monospace',
                  ha='left', va='center', color='#000')
        for j in range(len(fl)):
            ax_a.plot(2.8+j*0.5, y, 'o', color='#F4D03F', ms=11,
                      mec='#D4AC0D', mew=1.3)
        ax_a.text(3.8, y, '+', fontsize=11, ha='center', va='center',
                  color='#555', fontweight='bold')
        for j in range(len(bp)):
            ax_a.plot(4.4+j*0.5, y, 's', color='#5DADE2', ms=8,
                      mec='#2E86C1', mew=1.3)
        ax_a.annotate('', xy=(6.4, y), xytext=(5.6, y),
                      arrowprops=dict(arrowstyle='->', color='#333', lw=1.8))
        ax_a.text(6.7, y, desc, fontsize=10.5, ha='left', va='center',
                  color=col, fontweight='bold')
    add_panel_label(ax_a, 'A', x=-0.02, y=1.02)

    ax_b = fig.add_subplot(gs[0, 1])
    _plot_illusion_panel(ax_b, mdf, 'fission_rate', 'Fission illusion (F1B2)')
    add_panel_label(ax_b, 'B')

    ax_c = fig.add_subplot(gs[1, 0])
    _plot_illusion_panel(ax_c, mdf, 'fusion_rate', 'Fusion illusion (F2B1)')
    add_panel_label(ax_c, 'C')

    ax_d = fig.add_subplot(gs[1, 1])
    _plot_dprime_panel(ax_d, mdf)
    add_panel_label(ax_d, 'D')

    ax_e = fig.add_subplot(gs[2, :])
    _plot_accuracy_panel(ax_e, mdf)
    add_panel_label(ax_e, 'E')

    fig.savefig(save, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved {save.name}")


def _plot_illusion_panel(ax, mdf, col, title):
    td = mdf[mdf['group'] == 'TD'][col].dropna().values
    adhd = mdf[mdf['group'] == 'ADHD'][col].dropna().values

    for g_i, (data, grp) in enumerate([(td, 'TD'), (adhd, 'ADHD')]):
        x = g_i
        color = C[grp]
        fill = C[f'{grp}_fill']

        from scipy.stats import gaussian_kde
        if len(data) >= 3:
            kde = gaussian_kde(data, bw_method=0.35)
            yg = np.linspace(max(0, data.min()-0.08), min(1, data.max()+0.08), 150)
            dens = kde(yg)
            dens = dens / dens.max() * 0.36
            ax.fill_betweenx(yg, x+0.06, x+0.06+dens, alpha=0.35,
                             color=fill, lw=0)
            ax.plot(x+0.06+dens, yg, color=color, lw=1.0, alpha=0.7)

        seed_offset = {'fission_rate': 0, 'fusion_rate': 10}[col]
        rng = np.random.default_rng(42 + g_i + seed_offset)
        jit = rng.uniform(-0.22, -0.05, len(data))
        ax.scatter(x+jit, data, s=24, color=fill, edgecolors=color,
                   lw=0.5, alpha=0.7, zorder=3)

        mean = np.mean(data)
        sem = stats.sem(data)
        ax.plot([x-0.04, x+0.04], [mean, mean], color=color,
                lw=3.2, zorder=6, solid_capstyle='round')
        ax.plot([x, x], [mean-sem, mean+sem], color=color,
                lw=1.8, zorder=5, solid_capstyle='round')

    _, _, p, _, _, _ = welch_comparison(adhd, td)
    y_top = max(td.max(), adhd.max()) + 0.08
    add_bracket(ax, 0, 1, y_top, p)

    d = cohens_d(adhd, td)
    ax.text(0.97, 0.03, f'd = {d:.2f}', transform=ax.transAxes,
            fontsize=8.5, ha='right', va='bottom', color='#666', fontstyle='italic')

    ax.set_xticks([0, 1])
    ax.set_xticklabels(['TD', 'ADHD'], fontweight='bold')
    ax.set_ylabel('Illusion rate', fontweight='bold')
    ax.set_title(title, fontsize=12, fontweight='bold', pad=8)
    ax.set_xlim(-0.55, 1.6)
    ax.set_ylim(-0.03, y_top + 0.14)


def _plot_dprime_panel(ax, mdf):
    positions = {'TD_fission': 0, 'TD_fusion': 0.75,
                 'ADHD_fission': 2.0, 'ADHD_fusion': 2.75}
    for key, x in positions.items():
        grp, ill = key.split('_')
        data = mdf[mdf['group'] == grp][f'd_{ill}'].dropna().values
        color = C[grp]
        alpha = 0.85 if ill == 'fission' else 0.4
        mean = np.mean(data)
        sem = stats.sem(data)
        ax.bar(x, mean, width=0.6, color=color, alpha=alpha,
               edgecolor=color, lw=1.0, zorder=2)
        ax.errorbar(x, mean, yerr=sem, fmt='none', ecolor='#000',
                    elinewidth=1.3, capsize=3.5, capthick=1.3, zorder=4)
        seed = {'TD_fission': 101, 'TD_fusion': 102,
                'ADHD_fission': 103, 'ADHD_fusion': 104}[key]
        rng = np.random.default_rng(seed)
        jit = rng.uniform(-0.13, 0.13, len(data))
        ax.scatter(x+jit, data, s=14, color='white', edgecolors=color,
                   lw=0.6, alpha=0.6, zorder=3)

    td_f = mdf[mdf['group'] == 'TD']['d_fission'].dropna().values
    adhd_f = mdf[mdf['group'] == 'ADHD']['d_fission'].dropna().values
    _, p = stats.ttest_ind(td_f, adhd_f, equal_var=False)
    y_top = max(td_f.mean(), adhd_f.mean()) + 1.2
    add_bracket(ax, 0, 2.0, y_top, p)

    ax.set_xticks([0.375, 2.375])
    ax.set_xticklabels(['TD', 'ADHD'], fontweight='bold')
    ax.set_ylabel("d'", fontweight='bold')
    ax.set_title("Sensitivity (d')", fontsize=12, fontweight='bold', pad=8)
    ax.axhline(0, color='#BBB', lw=0.8, ls='--', zorder=0)

    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(facecolor='#555', alpha=0.85, label='Fission'),
        Patch(facecolor='#555', alpha=0.35, label='Fusion'),
    ], fontsize=8.5, frameon=False, loc='upper right')


def _plot_accuracy_panel(ax, mdf):
    conds = ['F1', 'F2', 'F1B1', 'F2B2', 'F1B2', 'F2B1']
    x = np.arange(len(conds))
    bw = 0.36
    for g_i, grp in enumerate(['TD', 'ADHD']):
        gdf = mdf[mdf['group'] == grp]
        means = [gdf[f'{c}_acc'].mean() for c in conds]
        sems = [gdf[f'{c}_acc'].sem() for c in conds]
        color = C[grp]
        offset = -bw/2 + g_i * bw
        ax.bar(x+offset, means, bw, color=color,
               alpha=0.65 if grp == 'TD' else 0.6,
               edgecolor=color, lw=0.8, label=grp, zorder=2)
        ax.errorbar(x+offset, means, yerr=sems, fmt='none',
                    ecolor='#000', elinewidth=1.2, capsize=2.5, capthick=1.2, zorder=3)

    ax.axvspan(3.55, 5.45, alpha=0.06, color='#E74C3C', zorder=0)
    ax.text(4.5, 1.03, 'Incongruent', fontsize=8.5, ha='center',
            color='#999', fontstyle='italic', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(conds, fontweight='bold')
    ax.set_ylabel('Accuracy', fontweight='bold')
    ax.set_title('Accuracy across conditions', fontsize=12, fontweight='bold', pad=8)
    ax.set_ylim(0, 1.12)
    ax.legend(fontsize=9, frameon=False, loc='upper left')


# Statistical summary
def print_stats(mdf):
    print("\n" + "="*60)
    print("STATISTICAL SUMMARY")
    print("="*60)
    for grp in ['TD', 'ADHD']:
        g = mdf[mdf['group'] == grp]
        print(f"\n{grp} (n={len(g)})")
        print(f"  {'Missing':12s}: M={g['missing_rate'].mean():.3f} SD={g['missing_rate'].std():.3f}")
        for v, lb in [('fission_rate','Fission'), ('fusion_rate','Fusion'),
                      ('d_fission',"d' fis"), ('d_fusion',"d' fus"),
                      ('c_fission','c fis'), ('c_fusion','c fus')]:
            print(f"  {lb:12s}: M={g[v].mean():.3f} SD={g[v].std():.3f}")

    print("\nGroup comparisons (ADHD vs TD; all tests two-sided):")
    for v, lb in [('fission_rate','Fission'), ('fusion_rate','Fusion'),
                  ('d_fission',"d' fission"), ('d_fusion',"d' fusion"),
                  ('c_fission','c fission'), ('c_fusion','c fusion')]:
        td = mdf[mdf['group']=='TD'][v].dropna()
        adhd = mdf[mdf['group']=='ADHD'][v].dropna()
        t, df, pt, diff, ci_low, ci_high = welch_comparison(adhd, td)
        u, pu = stats.mannwhitneyu(adhd, td, alternative='two-sided')
        d = cohens_d(adhd.values, td.values)
        print(f"  {lb:14s}: t({df:.1f})={t:5.2f} p={pt:.4f} | "
              f"Δ={diff:+.3f} 95% CI [{ci_low:+.3f}, {ci_high:+.3f}] | "
              f"U={u:5.1f} p={pu:.4f} | d={d:.2f}")

    td_contrast = (mdf[mdf['group']=='TD']['fission_rate']
                   - mdf[mdf['group']=='TD']['fusion_rate']).dropna()
    adhd_contrast = (mdf[mdf['group']=='ADHD']['fission_rate']
                     - mdf[mdf['group']=='ADHD']['fusion_rate']).dropna()
    t, df, p, diff, ci_low, ci_high = welch_comparison(adhd_contrast, td_contrast)
    print("\nGroup × illusion-type interaction:")
    print(f"  t({df:.1f})={t:.2f} p={p:.4f} | Δcontrast={diff:+.3f} "
          f"95% CI [{ci_low:+.3f}, {ci_high:+.3f}]")

    conditions = ['F1', 'F2', 'F1B1', 'F2B2', 'F1B2', 'F2B1']
    accuracy_rows = []
    for condition in conditions:
        td = mdf[mdf['group']=='TD'][f'{condition}_acc'].dropna()
        adhd = mdf[mdf['group']=='ADHD'][f'{condition}_acc'].dropna()
        t, df, p, diff, ci_low, ci_high = welch_comparison(adhd, td)
        accuracy_rows.append((condition, t, df, p, diff, ci_low, ci_high))
    adjusted = holm_adjust([row[3] for row in accuracy_rows])
    print("\nAccuracy by condition (Holm correction across six conditions):")
    for row, p_holm in zip(accuracy_rows, adjusted):
        condition, t, df, p, diff, ci_low, ci_high = row
        print(f"  {condition:5s}: t({df:.1f})={t:5.2f} p={p:.4f} "
              f"p_Holm={p_holm:.4f} | Δ={diff:+.3f}")

    td_missing = mdf[mdf['group']=='TD']['missing_rate'].dropna()
    adhd_missing = mdf[mdf['group']=='ADHD']['missing_rate'].dropna()
    t, df, p, diff, ci_low, ci_high = welch_comparison(adhd_missing, td_missing)
    u, pu = stats.mannwhitneyu(adhd_missing, td_missing, alternative='two-sided')
    print("\nMissing-response check:")
    print(f"  t({df:.1f})={t:.2f} p={p:.4f} | Δ={diff:+.3f} "
          f"95% CI [{ci_low:+.3f}, {ci_high:+.3f}] | U={u:.1f} p={pu:.4f}")

    print("\nConservative all-presented-trials sensitivity analysis:")
    for v, label in [('F1B2_err_all', 'Fission'), ('F2B1_err_all', 'Fusion')]:
        td = mdf[mdf['group']=='TD'][v].dropna()
        adhd = mdf[mdf['group']=='ADHD'][v].dropna()
        t, df, p, diff, ci_low, ci_high = welch_comparison(adhd, td)
        u, pu = stats.mannwhitneyu(adhd, td, alternative='two-sided')
        print(f"  {label:8s}: t({df:.1f})={t:.2f} p={p:.4f} | "
              f"U={u:.1f} p={pu:.4f} | Δ={diff:+.3f}")


def main():
    setup_style()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Experiment 1: visual-report SIFI analysis")
    print("="*50)

    print("\nLoading...")
    td_subs = load_group(TD_DIR, 'TD')
    adhd_subs = load_group(ADHD_DIR, 'ADHD')

    print("\nComputing metrics...")
    rows = []
    for slist in [td_subs, adhd_subs]:
        for sdf in slist:
            m = compute_metrics(sdf)
            m['subject'] = sdf['subject'].iloc[0]
            m['group'] = sdf['group'].iloc[0]
            rows.append(m)
    mdf = pd.DataFrame(rows)
    print(f"  N = {len(mdf)} (TD={sum(mdf['group']=='TD')}, ADHD={sum(mdf['group']=='ADHD')})")

    print("\nGenerating figures...")
    plot_panel_A(OUTPUT_DIR / "Fig1A_schematic.pdf")
    plot_panel_B(mdf, OUTPUT_DIR / "Fig1BC_illusion.pdf")
    plot_panel_D(mdf, OUTPUT_DIR / "Fig1D_dprime.pdf")
    plot_panel_E(mdf, OUTPUT_DIR / "Fig1E_accuracy.pdf")

    plot_panel_A(OUTPUT_DIR / "Fig1A_schematic.png")
    plot_panel_B(mdf, OUTPUT_DIR / "Fig1BC_illusion.png")
    plot_panel_D(mdf, OUTPUT_DIR / "Fig1D_dprime.png")
    plot_panel_E(mdf, OUTPUT_DIR / "Fig1E_accuracy.png")

    plot_composite(mdf, OUTPUT_DIR / "Figure1_composite.pdf")
    plot_composite(mdf, OUTPUT_DIR / "Figure1_composite.png")

    print_stats(mdf)

    mdf.to_csv(OUTPUT_DIR / "Exp1_metrics.csv", index=False)
    print("\n  Saved Exp1_metrics.csv")
    print(f"\nResults written to {OUTPUT_DIR}")


if __name__ == '__main__':
    main()
