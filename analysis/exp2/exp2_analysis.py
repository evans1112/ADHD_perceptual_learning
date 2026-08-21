"""Experiment 2 analysis and figure generation.

Input workbooks contain trial-level stimulus labels and response codes from
the SIFI task with stimulus onset asynchrony (SOA) manipulation. Response
codes are 0 (omission), 1 (correct), and 2 (illusion-consistent or incorrect).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.optimize import curve_fit
from scipy.interpolate import interp1d
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPOSITORY_ROOT / "data" / "exp2"
TD_DIR = DATA_DIR / "TD"
ADHD_DIR = DATA_DIR / "ADHD"
OUTPUT_DIR = REPOSITORY_ROOT / "results" / "exp2"

SOAS = [-300, -200, -150, -100, -50, 50, 100, 150, 200, 300]
VALID_RESPONSE_CODES = {0, 1, 2}


def setup_style():
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica Neue', 'DejaVu Sans'],
        'font.size': 11,
        'axes.titlesize': 13, 'axes.titleweight': 'bold',
        'axes.labelsize': 12, 'axes.labelweight': 'bold',
        'xtick.labelsize': 10.5, 'ytick.labelsize': 10.5,
        'legend.fontsize': 10,
        'axes.linewidth': 1.8,
        'xtick.major.width': 1.8, 'ytick.major.width': 1.8,
        'xtick.major.size': 5, 'ytick.major.size': 5,
        'xtick.direction': 'out', 'ytick.direction': 'out',
        'axes.spines.top': False, 'axes.spines.right': False,
        'figure.dpi': 300, 'savefig.dpi': 300,
        'savefig.bbox': 'tight', 'savefig.pad_inches': 0.08,
        'figure.facecolor': 'white', 'axes.facecolor': 'white',
        'pdf.fonttype': 42, 'ps.fonttype': 42,
    })

C = {
    'TD': '#2B2B2B', 'ADHD': '#C0392B',
    'TD_light': '#888888', 'ADHD_light': '#E57373',
    'TD_fill': '#AAAAAA', 'ADHD_fill': '#F0A0A0',
}

def add_panel_label(ax, label, x=-0.14, y=1.08):
    ax.text(x, y, label, transform=ax.transAxes,
            fontsize=18, fontweight='bold', va='top', ha='left', color='#000')


def load_group(data_dir, group_name):
    files = sorted(data_dir.glob("sub*.xlsx")) + sorted(data_dir.glob("sob*.xlsx"))
    if not files:
        raise FileNotFoundError(f"No subject workbooks found in {data_dir}")
    subs = []
    for file_path in files:
        df = pd.read_excel(file_path)
        df.columns = [c.strip().lower() for c in df.columns]
        missing_columns = {'stimulus', 'response'} - set(df.columns)
        if missing_columns:
            missing = ', '.join(sorted(missing_columns))
            raise ValueError(
                f"{file_path.name} is missing required columns: {missing}"
            )
        if df[['stimulus', 'response']].isna().any().any():
            raise ValueError(
                f"{file_path.name} contains missing stimulus or response values"
            )

        df['stimulus'] = df['stimulus'].astype(str).str.strip()
        df['response'] = pd.to_numeric(df['response'], errors='raise')
        unexpected_responses = set(df['response']) - VALID_RESPONSE_CODES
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


def parse_soa(stim_name):
    """Extract the signed SOA from an F1B2 or F2B2 stimulus label."""
    s = str(stim_name)
    for prefix in ['F1B2', 'F2B2']:
        if s.startswith(prefix) and len(s) > len(prefix):
            return int(s[len(prefix):])
    return None


def compute_illusion_curve(df):
    """Compute illusion rate at each SOA for F1B2 conditions."""
    valid = df[df['response'] != 0].copy()
    f1b2 = valid[valid['stimulus'].str.startswith('F1B2')].copy()
    f1b2['soa'] = f1b2['stimulus'].apply(parse_soa)
    f1b2 = f1b2.dropna(subset=['soa'])

    curve = {}
    for soa in sorted(f1b2['soa'].unique()):
        sub = f1b2[f1b2['soa'] == soa]
        if len(sub) > 0:
            curve[int(soa)] = (sub['response'] == 2).mean()
    return curve


def gaussian_func(x, peak, sigma, baseline, mu):
    """Gaussian for fitting the illusion-SOA curve."""
    return baseline + (peak - baseline) * np.exp(-0.5 * ((x - mu) / sigma)**2)


def fit_gaussian(soa_values, illusion_values):
    """Fit the Gaussian curve and return its four parameters and R-squared."""
    x = np.array(soa_values, dtype=float)
    y = np.array(illusion_values, dtype=float)
    try:
        popt, _ = curve_fit(gaussian_func, x, y,
                   p0=[max(y), 150, min(y), 0],
                   bounds=([0, 10, 0, -300], [1, 500, 1, 300]),
                   maxfev=5000)
        y_pred = gaussian_func(x, *popt)
        ss_res = np.sum((y - y_pred)**2)
        ss_tot = np.sum((y - np.mean(y))**2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
        return popt[0], abs(popt[1]), popt[2], popt[3], r2
    except (RuntimeError, ValueError, FloatingPointError):
        return np.nan, np.nan, np.nan, np.nan, np.nan


def condition_error_rate(df, condition, prefix=False):
    """Error rate among valid responses for a condition or SOA series."""
    valid = df[df['response'] != 0]
    stimulus = valid['stimulus'].astype(str)
    rows = valid[stimulus.str.startswith(condition) if prefix
                 else stimulus.eq(condition)]
    return (rows['response'] == 2).mean() if len(rows) else np.nan


def welch_comparison(adhd, td):
    """Welch test plus mean-difference CI (ADHD minus TD)."""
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


def cohens_d(adhd, td):
    pooled = np.sqrt((np.var(adhd, ddof=1) + np.var(td, ddof=1)) / 2)
    return (np.mean(adhd) - np.mean(td)) / pooled if pooled > 0 else np.nan


def holm_adjust(p_values):
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    adjusted = np.empty_like(p_values)
    running_max = 0.0
    m = len(p_values)
    for rank, idx in enumerate(order):
        running_max = max(running_max, (m - rank) * p_values[idx])
        adjusted[idx] = min(1.0, running_max)
    return adjusted


def compute_subject_metrics(df):
    """Compute behavioral and temporal metrics for one participant."""
    curve = compute_illusion_curve(df)
    valid = df[df['response'] != 0]
    m = {
        'illusion_curve': curve,
        'n_trials': len(df),
        'n_valid': len(valid),
        'missing_rate': 1 - len(valid) / len(df) if len(df) else np.nan,
        'F1_err': condition_error_rate(df, 'F1'),
        'F2_err': condition_error_rate(df, 'F2'),
        'F1B1_err': condition_error_rate(df, 'F1B1'),
        'F2B2_err': condition_error_rate(df, 'F2B2', prefix=True),
    }

    for soa in SOAS:
        m[f'ill_{soa}'] = curve.get(soa, np.nan)

    if all(soa in curve for soa in SOAS):
        rates = np.array([curve[soa] for soa in SOAS], dtype=float)
        abs_soa = np.abs(np.array(SOAS, dtype=float)) / 100
        m['illusion_mean'] = np.mean(rates)
        m['temporal_slope'] = np.polyfit(abs_soa, rates, 1)[0]
        m['near_rate'] = np.mean(rates[np.abs(SOAS) <= 100])
        m['far_rate'] = np.mean(rates[np.abs(SOAS) >= 200])
        m['far_minus_near'] = m['far_rate'] - m['near_rate']
    else:
        m['illusion_mean'] = np.nan
        m['temporal_slope'] = np.nan
        m['near_rate'] = np.nan
        m['far_rate'] = np.nan
        m['far_minus_near'] = np.nan

    if len(curve) >= 5:
        soas_sorted = sorted(curve.keys())
        rates = [curve[s] for s in soas_sorted]
        peak, sigma, baseline, mu, r2 = fit_gaussian(soas_sorted, rates)
        m['gauss_mu'] = mu
        m['gauss_peak'] = peak
        m['gauss_sigma'] = sigma
        m['gauss_baseline'] = baseline
        m['gauss_r2'] = r2
        soas_sorted2 = sorted(curve.keys())
        rates_sorted2 = [curve[s] for s in soas_sorted2]
        peak_rate = max(rates_sorted2)
        threshold = peak_rate * 0.8

        f_interp = interp1d(soas_sorted2, rates_sorted2, kind='linear',
                           fill_value='extrapolate')
        soa_fine = np.arange(min(soas_sorted2), max(soas_sorted2) + 1, 1)
        rates_fine = f_interp(soa_fine)

        above_idx = np.where(rates_fine >= threshold)[0]
        if len(above_idx) >= 2:
            m['tbw_80'] = soa_fine[above_idx[-1]] - soa_fine[above_idx[0]]
        else:
            m['tbw_80'] = 0
    else:
        m['gauss_peak'] = m['gauss_sigma'] = m['gauss_baseline'] = m['gauss_mu'] = m['gauss_r2'] = np.nan
        m['tbw_80'] = np.nan

    return m


# Panel A: stimulus timing
def _draw_soa_schematic(ax, panel_x=-0.05, panel_y=1.05):
    """Draw one flash aligned with the first of two beeps."""
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis('off')

    x_sync, x_second = 3.0, 7.3
    y_flash, y_beep, y_soa, y_time = 4.55, 2.05, 3.25, 0.65

    ax.plot(x_sync, y_flash, 'o', color='#F4D03F', ms=24,
            mec='#D4AC0D', mew=2.2, zorder=5)
    ax.plot(x_sync, y_beep, 's', color='#5DADE2', ms=17,
            mec='#2E86C1', mew=1.8, zorder=5)
    ax.plot(x_second, y_beep, 's', color='#5DADE2', ms=17,
            mec='#2E86C1', mew=1.8, zorder=5)

    ax.text(x_sync, 5.35, 'Flash', fontsize=12, ha='center',
            fontweight='bold', color='#333333')
    ax.text(x_sync, 1.35, 'Beep 1', fontsize=11, ha='center',
            fontweight='bold', color='#2E86C1')
    ax.text(x_second, 1.35, 'Beep 2', fontsize=11, ha='center',
            fontweight='bold', color='#2E86C1')

    ax.plot([x_sync, x_sync], [y_beep + 0.38, y_flash - 0.48],
            color='#9B9B9B', lw=1.5, ls=(0, (3, 3)), zorder=1)
    ax.annotate('', xy=(x_second, y_soa), xytext=(x_sync, y_soa),
                arrowprops=dict(arrowstyle='<->', color=C['ADHD'], lw=2.4,
                                shrinkA=0, shrinkB=0))
    ax.text((x_sync + x_second) / 2, y_soa + 0.35, 'SOA', fontsize=12,
            ha='center', va='bottom', fontweight='bold', color=C['ADHD'])

    ax.annotate('', xy=(9.3, y_time), xytext=(0.7, y_time),
                arrowprops=dict(arrowstyle='->', color='#333333', lw=2.1))
    ax.text(9.55, y_time, 'Time', fontsize=11, va='center', ha='left',
            fontweight='bold', color='#555555')
    add_panel_label(ax, 'A', x=panel_x, y=panel_y)


def plot_panel_A(save):
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    _draw_soa_schematic(ax, panel_x=-0.02, panel_y=1.04)
    fig.savefig(save, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved {save.name}")


# Panel B: illusion rate by SOA
def plot_panel_B(mdf, save):
    fig, ax = plt.subplots(figsize=(5.5, 4.0))

    soa_arr = np.array(SOAS)
    for grp, color, fill_c, marker in [
        ('TD', C['TD'], C['TD_fill'], 'o'),
        ('ADHD', C['ADHD'], C['ADHD_fill'], 's')
    ]:
        gdf = mdf[mdf['group'] == grp]

        means = []
        sems = []
        for soa in SOAS:
            col = f'ill_{soa}'
            vals = gdf[col].dropna().values
            means.append(np.mean(vals))
            sems.append(stats.sem(vals))

        means = np.array(means)
        sems = np.array(sems)

        ax.fill_between(soa_arr, means - sems, means + sems,
                        alpha=0.15, color=color, linewidth=0)

        ax.plot(soa_arr, means, marker=marker, color=color, ms=8,
                lw=2.5, markerfacecolor=color, markeredgecolor='white',
                markeredgewidth=1.0, zorder=4, label=grp)

    ax.set_xlabel('SOA (ms)', fontweight='bold')
    ax.set_ylabel('Fission illusion rate', fontweight='bold')
    ax.set_title('Illusion rate as a function of SOA', fontsize=13,
                 fontweight='bold', pad=10)
    ax.set_xlim(-340, 340)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xticks([-300, -200, -100, 0, 100, 200, 300])
    ax.axhline(0, color='#DDD', lw=0.8, zorder=0)
    ax.axvline(0, color='#DDD', lw=0.8, ls=':', zorder=0)

    ax.legend(fontsize=10, frameon=False, loc='upper right')
    add_panel_label(ax, 'B')

    fig.tight_layout()
    fig.savefig(save, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved {save.name}")


# Panels C and D: participant-level temporal metrics
def _plot_metric_raincloud(ax, mdf, metric, ylabel, title, panel_label,
                           panel_x=-0.14):
    td = mdf[mdf['group'] == 'TD'][metric].dropna().values
    adhd = mdf[mdf['group'] == 'ADHD'][metric].dropna().values
    all_data = np.concatenate([td, adhd])
    data_range = max(np.ptp(all_data), 1e-3)

    for g_i, (data, grp) in enumerate([(td, 'TD'), (adhd, 'ADHD')]):
        x = g_i
        color = C[grp]
        fill = C[f'{grp}_fill']

        from scipy.stats import gaussian_kde
        if len(data) >= 3 and np.std(data) > 0:
            kde = gaussian_kde(data, bw_method=0.35)
            yg = np.linspace(data.min() - 0.05 * data_range,
                             data.max() + 0.05 * data_range, 150)
            dens = kde(yg)
            dens = dens / dens.max() * 0.38
            ax.fill_betweenx(yg, x + 0.06, x + 0.06 + dens,
                             alpha=0.35, color=fill, lw=0)
            ax.plot(x + 0.06 + dens, yg, color=color, lw=1.0, alpha=0.7)

        rng = np.random.default_rng(42 + g_i)
        jitter = rng.uniform(-0.22, -0.05, len(data))
        ax.scatter(x + jitter, data, s=26, color=fill, edgecolors=color,
                   lw=0.55, alpha=0.75, zorder=3)

        mean = np.mean(data)
        sem = stats.sem(data)
        ax.plot([x - 0.04, x + 0.04], [mean, mean], color=color,
                lw=3.3, zorder=6, solid_capstyle='round')
        ax.plot([x, x], [mean - sem, mean + sem], color=color,
                lw=1.9, zorder=5, solid_capstyle='round')

    _, _, p, _, _, _ = welch_comparison(adhd, td)
    d = cohens_d(adhd, td)
    y_top = np.max(all_data) + 0.12 * data_range
    h = 0.025 * data_range
    ax.plot([0, 0, 1, 1], [y_top-h, y_top, y_top, y_top-h],
            color='#1A1A1A', lw=1.5, clip_on=False)
    sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'n.s.'
    ax.text(0.5, y_top + 0.015 * data_range, sig, ha='center', va='bottom',
            fontsize=12, fontweight='bold', color='#1A1A1A')
    ax.text(0.97, 0.03, f'd = {d:.2f}', transform=ax.transAxes,
            fontsize=9, ha='right', va='bottom', color='#666', fontstyle='italic')

    ax.set_xticks([0, 1])
    ax.set_xticklabels(['TD', 'ADHD'], fontweight='bold')
    ax.set_ylabel(ylabel, fontweight='bold')
    ax.set_title(title, fontsize=13, fontweight='bold', pad=10)
    ax.set_xlim(-0.55, 1.65)
    add_panel_label(ax, panel_label, x=panel_x)


def plot_panel_C(mdf, save):
    fig, ax = plt.subplots(figsize=(3.8, 4.0))
    _plot_metric_raincloud(
        ax, mdf, 'temporal_slope',
        'Illusion-rate slope\n(per 100 ms |SOA|)',
        'Temporal tuning', 'C')
    fig.tight_layout()
    fig.savefig(save, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved {save.name}")


def plot_panel_D(mdf, save):
    fig, ax = plt.subplots(figsize=(3.8, 4.0))
    _plot_metric_raincloud(
        ax, mdf, 'tbw_80', r'TBW$_{80}$ (ms)',
        'Temporal binding\nwindow', 'D', panel_x=-0.24)
    fig.tight_layout()
    fig.savefig(save, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved {save.name}")


# Composite figure
def plot_composite(mdf, save):
    from matplotlib.gridspec import GridSpec

    fig = plt.figure(figsize=(10.8, 8.5))
    gs = GridSpec(2, 3, figure=fig, hspace=0.40, wspace=0.40,
                  width_ratios=[1.45, 1.4, 1.0])

    ax_a = fig.add_subplot(gs[0, 0])
    _draw_soa_schematic(ax_a, panel_x=-0.05, panel_y=1.05)

    ax_b = fig.add_subplot(gs[0, 1:])
    soa_arr = np.array(SOAS)
    for grp, color, marker in [('TD', C['TD'], 'o'), ('ADHD', C['ADHD'], 's')]:
        gdf = mdf[mdf['group'] == grp]
        means = np.array([gdf[f'ill_{s}'].dropna().mean() for s in SOAS])
        sems = np.array([gdf[f'ill_{s}'].dropna().sem() for s in SOAS])
        ax_b.fill_between(soa_arr, means-sems, means+sems, alpha=0.15, color=color, lw=0)
        ax_b.plot(soa_arr, means, marker=marker, color=color, ms=7, lw=2.5,
                  mfc=color, mec='white', mew=0.8, zorder=4, label=grp)
    ax_b.set_xlabel('SOA (ms)', fontweight='bold')
    ax_b.set_ylabel('Fission illusion rate', fontweight='bold')
    ax_b.set_title('Illusion rate × SOA', fontsize=13, fontweight='bold', pad=10)
    ax_b.set_xlim(-340, 340)
    ax_b.set_ylim(-0.02, 1.02)
    ax_b.set_xticks([-300, -200, -100, 0, 100, 200, 300])
    ax_b.axvline(0, color='#DDD', lw=0.8, ls=':', zorder=0)
    ax_b.legend(fontsize=10, frameon=False, loc='upper right')
    add_panel_label(ax_b, 'B')

    ax_c = fig.add_subplot(gs[1, 0:2])
    _plot_metric_raincloud(
        ax_c, mdf, 'temporal_slope',
        'Illusion-rate slope (per 100 ms |SOA|)',
        'Temporal tuning', 'C')

    ax_d = fig.add_subplot(gs[1, 2])
    _plot_metric_raincloud(
        ax_d, mdf, 'tbw_80', r'TBW$_{80}$ (ms)',
        'Temporal binding\nwindow', 'D', panel_x=-0.30)

    fig.savefig(save, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved {save.name}")


# Statistical analyses
def mixed_anova_soa(mdf):
    """Balanced 2 (group) × 10 (SOA) mixed ANOVA with GG correction."""
    columns = [f'ill_{soa}' for soa in SOAS]
    td = mdf[mdf['group']=='TD'][columns].to_numpy(dtype=float)
    adhd = mdf[mdf['group']=='ADHD'][columns].to_numpy(dtype=float)
    if td.shape != adhd.shape or np.isnan(td).any() or np.isnan(adhd).any():
        raise ValueError("Mixed ANOVA requires balanced, complete SOA data")

    y = np.vstack([td, adhd])
    n = td.shape[0]
    n_total, n_soa = y.shape
    group = np.array([0] * n + [1] * n)
    grand = y.mean()
    group_means = np.array([y[group == i].mean() for i in range(2)])
    subject_means = y.mean(axis=1)
    soa_means = y.mean(axis=0)
    group_soa_means = np.array([y[group == i].mean(axis=0) for i in range(2)])

    ss_group = n_soa * n * np.sum((group_means - grand)**2)
    ss_subject_group = n_soa * sum(
        np.sum((subject_means[group == i] - group_means[i])**2)
        for i in range(2))
    ss_soa = n_total * np.sum((soa_means - grand)**2)
    ss_interaction = n * sum(
        np.sum((group_soa_means[i] - group_means[i] - soa_means + grand)**2)
        for i in range(2))
    ss_error = sum(
        np.sum((y[group == i] - subject_means[group == i, None]
                - group_soa_means[i][None, :] + group_means[i])**2)
        for i in range(2))

    df_subject_group = n_total - 2
    df_soa = n_soa - 1
    df_error = df_subject_group * df_soa
    f_group = ss_group / (ss_subject_group / df_subject_group)
    f_soa = (ss_soa / df_soa) / (ss_error / df_error)
    f_interaction = (ss_interaction / df_soa) / (ss_error / df_error)

    residuals = np.vstack([
        y[group == i] - group_soa_means[i][None, :] for i in range(2)
    ])
    covariance = np.cov(residuals, rowvar=False, ddof=1)
    centering = np.eye(n_soa) - np.ones((n_soa, n_soa)) / n_soa
    cs = centering @ covariance
    epsilon = (np.trace(cs)**2
               / (df_soa * np.trace(cs @ cs)))
    gg_df1 = epsilon * df_soa
    gg_df2 = epsilon * df_error

    return {
        'group': (f_group, 1, df_subject_group,
                  stats.f.sf(f_group, 1, df_subject_group)),
        'soa': (f_soa, gg_df1, gg_df2,
                stats.f.sf(f_soa, gg_df1, gg_df2)),
        'interaction': (f_interaction, gg_df1, gg_df2,
                        stats.f.sf(f_interaction, gg_df1, gg_df2)),
        'epsilon': epsilon,
    }


def print_stats(mdf):
    print("\n" + "="*60)
    print("EXPERIMENT 2 — STATISTICAL SUMMARY")
    print("="*60)

    for grp in ['TD', 'ADHD']:
        g = mdf[mdf['group']==grp]
        print(f"\n{grp} (n={len(g)})")
        for variable, label in [
            ('missing_rate', 'Missing'),
            ('illusion_mean', 'Overall illusion'),
            ('temporal_slope', 'Temporal slope'),
            ('near_rate', 'Near-SOA rate'),
            ('far_rate', 'Far-SOA rate'),
            ('far_minus_near', 'Far − near'),
            ('tbw_80', 'TBW80'),
            ('gauss_sigma', 'Gaussian sigma'),
            ('gauss_r2', 'Gaussian R²'),
        ]:
            print(f"  {label:16s}: M={g[variable].mean():.3f} SD={g[variable].std():.3f}")

    print("\nPrimary Group × SOA analysis (Greenhouse–Geisser corrected):")
    anova = mixed_anova_soa(mdf)
    print(f"  GG epsilon = {anova['epsilon']:.3f}")
    for label, key in [('Group', 'group'), ('SOA', 'soa'),
                       ('Group × SOA', 'interaction')]:
        f_value, df1, df2, p = anova[key]
        print(f"  {label:12s}: F({df1:.2f}, {df2:.2f})={f_value:.3f} p={p:.6g}")

    print("\nGroup comparisons (ADHD minus TD; all tests two-sided):")
    for v, lb in [
        ('illusion_mean', 'Overall illusion'),
        ('temporal_slope', 'Temporal slope'),
        ('far_minus_near', 'Far − near'),
        ('tbw_80', 'TBW80'),
        ('gauss_sigma', 'Gaussian sigma'),
        ('gauss_peak', 'Gaussian peak'),
        ('gauss_baseline', 'Gaussian baseline'),
        ('gauss_r2', 'Gaussian R²'),
    ]:
        td = mdf[mdf['group']=='TD'][v].dropna()
        adhd = mdf[mdf['group']=='ADHD'][v].dropna()
        t, df, pt, diff, ci_low, ci_high = welch_comparison(adhd, td)
        u, pu = stats.mannwhitneyu(adhd, td, alternative='two-sided')
        d = cohens_d(adhd, td)
        print(f"  {lb:17s}: t({df:.1f})={t:5.2f} p={pt:.4f} | "
              f"Δ={diff:+.3f} 95% CI [{ci_low:+.3f}, {ci_high:+.3f}] | "
              f"U={u:5.1f} p={pu:.4f} | d={d:.2f}")

    print("\nPer-SOA group comparisons (Welch, two-sided, Holm corrected):")
    rows = []
    for soa in SOAS:
        td = mdf[mdf['group']=='TD'][f'ill_{soa}'].dropna()
        adhd = mdf[mdf['group']=='ADHD'][f'ill_{soa}'].dropna()
        t, df, p, diff, ci_low, ci_high = welch_comparison(adhd, td)
        rows.append((soa, td.mean(), adhd.mean(), diff, t, df, p))
    adjusted = holm_adjust([row[-1] for row in rows])
    for row, p_holm in zip(rows, adjusted):
        soa, td_mean, adhd_mean, diff, t, df, p = row
        print(f"  {soa:+4d} ms: TD={td_mean:.3f} ADHD={adhd_mean:.3f} "
              f"Δ={diff:+.3f} t({df:.1f})={t:.2f} p={p:.4f} p_Holm={p_holm:.4f}")

    print("\nControl-referenced illusion tests (F1B2 vs F1B1; paired, two-sided, Holm):")
    for group in ['TD', 'ADHD']:
        g = mdf[mdf['group']==group]
        tests = []
        for soa in SOAS:
            difference = g[f'ill_{soa}'] - g['F1B1_err']
            result = stats.ttest_1samp(difference, 0)
            tests.append((soa, difference.mean(), result.statistic, result.pvalue))
        adjusted = holm_adjust([row[-1] for row in tests])
        print(f"  {group}:")
        for row, p_holm in zip(tests, adjusted):
            soa, diff, t, p = row
            print(f"    {soa:+4d} ms: Δ={diff:+.3f} t={t:.2f} p={p:.4f} p_Holm={p_holm:.4f}")

    print("\nControl-condition and missing-response checks (Holm within controls):")
    controls = []
    for variable, label in [('F1_err', 'F1'), ('F2_err', 'F2'),
                            ('F1B1_err', 'F1B1'), ('F2B2_err', 'F2B2')]:
        td = mdf[mdf['group']=='TD'][variable].dropna()
        adhd = mdf[mdf['group']=='ADHD'][variable].dropna()
        t, df, p, diff, ci_low, ci_high = welch_comparison(adhd, td)
        controls.append((label, t, df, p, diff))
    adjusted = holm_adjust([row[3] for row in controls])
    for row, p_holm in zip(controls, adjusted):
        label, t, df, p, diff = row
        print(f"  {label:5s}: t({df:.1f})={t:.2f} p={p:.4f} "
              f"p_Holm={p_holm:.4f} Δ={diff:+.3f}")
    td = mdf[mdf['group']=='TD']['missing_rate'].dropna()
    adhd = mdf[mdf['group']=='ADHD']['missing_rate'].dropna()
    t, df, p, diff, ci_low, ci_high = welch_comparison(adhd, td)
    print(f"  Missing: t({df:.1f})={t:.2f} p={p:.4f} Δ={diff:+.3f} "
          f"95% CI [{ci_low:+.3f}, {ci_high:+.3f}]")


def main():
    setup_style()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Experiment 2: SIFI with SOA manipulation")
    print("=" * 45)

    print("\nLoading...")
    td_subs = load_group(TD_DIR, 'TD')
    adhd_subs = load_group(ADHD_DIR, 'ADHD')

    print("\nComputing metrics...")
    rows = []
    for slist in [td_subs, adhd_subs]:
        for sdf in slist:
            m = compute_subject_metrics(sdf)
            m['subject'] = sdf['subject'].iloc[0]
            m['group'] = sdf['group'].iloc[0]
            rows.append(m)
    mdf = pd.DataFrame(rows)
    print(f"  N = {len(mdf)} (TD={sum(mdf['group']=='TD')}, ADHD={sum(mdf['group']=='ADHD')})")

    good = mdf[mdf['gauss_r2'] >= 0.5]
    print(f"  Gaussian fits with R²≥0.5: {len(good)}")

    print("\nGenerating figures...")
    plot_panel_A(OUTPUT_DIR / "Fig2A_schematic.pdf")
    plot_panel_B(mdf, OUTPUT_DIR / "Fig2B_SOA_curves.pdf")
    plot_panel_C(mdf, OUTPUT_DIR / "Fig2C_temporal_tuning.pdf")
    plot_panel_D(mdf, OUTPUT_DIR / "Fig2D_TBW.pdf")

    plot_panel_A(OUTPUT_DIR / "Fig2A_schematic.png")
    plot_panel_B(mdf, OUTPUT_DIR / "Fig2B_SOA_curves.png")
    plot_panel_C(mdf, OUTPUT_DIR / "Fig2C_temporal_tuning.png")
    plot_panel_D(mdf, OUTPUT_DIR / "Fig2D_TBW.png")

    plot_composite(mdf, OUTPUT_DIR / "Figure2_composite.pdf")
    plot_composite(mdf, OUTPUT_DIR / "Figure2_composite.png")

    print_stats(mdf)

    mdf.drop(columns=['illusion_curve'], errors='ignore').to_csv(
        OUTPUT_DIR / "Exp2_metrics.csv", index=False)
    print("\n  Saved Exp2_metrics.csv\nDone.")


if __name__ == '__main__':
    main()
