"""Experiment 3 computational-modelling analyses and Figure 4.

This script creates one publication-ready 3 x 3 figure containing:
  A-C  SJ BCI parameter changes (p_common, sigma_t, delta)
  D-F  SIFI BCI parameter changes (p_common, sigma_t, sigma_V/sigma_A)
  G-H  SJ-SIFI Pearson correlations pooling all 100 retained pre/post observations
  I    SIFI decision-strategy transitions from pre- to post-training

SIFI parameters are taken from the Standard 2D BCI model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable
import re

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as MplPath
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy import stats


REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
MODEL_DIR = REPOSITORY_ROOT / "analysis" / "exp3" / "BCI"
SIFI_FILE = MODEL_DIR / "SIFI" / "SIFI_model_fits_wide.csv"
SJ_FILE = MODEL_DIR / "SJ-training" / "SJ_BCI_fits.csv"
OUTPUT_DIR = REPOSITORY_ROOT / "results" / "exp3"

GROUPS = ("TD", "ADHD")
TIMES = ("pre", "post")
EXPECTED_SUBJECTS = {"TD": 27, "ADHD": 23}
STANDARD_MODEL_SUFFIX = "standard_2D_BCI"

GROUP_COLORS = {"TD": "#353535", "ADHD": "#D15B52"}
STRATEGY_ORDER = ("ave", "sel", "mat")
STRATEGY_SHORT = {"ave": "Ave", "sel": "Sel", "mat": "Mat"}
STRATEGY_COLORS = {"ave": "#2A9D8F", "sel": "#5578A7", "mat": "#D77A61"}

PARAMETER_SPECS = {
    "SJ": (
        ("pcommon", r"Common-cause prior", r"$p_{\mathrm{common}}$"),
        ("sigma_t", r"Temporal noise", r"$\sigma_t$ (ms)"),
        ("delta", r"Latency offset", r"$\delta$ (ms)"),
    ),
    "SIFI": (
        ("pcommon", r"Common-cause prior", r"$p_{\mathrm{common}}$"),
        ("sigma_t", r"Temporal noise", r"$\sigma_t$ (ms)"),
        ("sigma_ratio", r"Sensory-noise ratio", r"$\sigma_V/\sigma_A$"),
    ),
}

FOCAL_SIFI_PARAMETERS = ("pcommon", "sigma_t")
SECONDARY_SIFI_PARAMETERS = ("sigma_ratio",)


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica Neue", "DejaVu Sans"],
        "font.size": 14.0,
        "axes.titlesize": 14.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 15.0,
        "axes.labelweight": "bold",
        "axes.linewidth": 1.75,
        "xtick.labelsize": 13.2,
        "ytick.labelsize": 13.2,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 5.5,
        "ytick.major.size": 5.5,
        "xtick.major.width": 1.65,
        "ytick.major.width": 1.65,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 400,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def extract_subject(value: object) -> float:
    match = re.search(r"\d+", str(value))
    return float(match.group()) if match else np.nan


def normalize_keys(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["subject"] = frame["subject"].map(extract_subject)
    frame["group"] = frame["group"].astype(str).str.strip().str.upper()
    frame["time"] = frame["time"].astype(str).str.strip().str.lower()
    return frame.dropna(subset=["subject", "group", "time"])


def validate_cells(frame: pd.DataFrame, name: str) -> None:
    if frame.duplicated(["group", "time", "subject"]).any():
        duplicate = frame.loc[
            frame.duplicated(["group", "time", "subject"], keep=False),
            ["group", "time", "subject"],
        ]
        raise ValueError(f"Duplicate {name} keys:\n{duplicate}")
    counts = frame.groupby(["group", "time"]).size()
    for group in GROUPS:
        for time in TIMES:
            n = int(counts.get((group, time), 0))
            expected = EXPECTED_SUBJECTS[group]
            if n != expected:
                raise ValueError(
                    f"{name} {group} {time}: expected {expected} rows, found {n}"
                )


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not SIFI_FILE.exists() or not SJ_FILE.exists():
        raise FileNotFoundError(f"Missing {SIFI_FILE} or {SJ_FILE}")

    sifi_wide = pd.read_csv(SIFI_FILE)
    sifi_fields = ("pcommon", "sigma_t", "sigmaV", "sigmaA", "delta", "strategy")
    source_columns = {
        field: f"{field}_{STANDARD_MODEL_SUFFIX}" for field in sifi_fields
    }
    required = {"subject", "group", "time", *source_columns.values()}
    missing = sorted(required.difference(sifi_wide.columns))
    if missing:
        raise ValueError(f"SIFI model file is missing columns: {', '.join(missing)}")
    sifi = sifi_wide[["subject", "group", "time", *source_columns.values()]].rename(
        columns={source: field for field, source in source_columns.items()}
    )
    sifi = normalize_keys(sifi)
    sj = normalize_keys(pd.read_csv(SJ_FILE, dtype={"subject": "string"}))
    validate_cells(sifi, "SIFI BCI")
    validate_cells(sj, "SJ BCI")

    numeric_sifi = ["pcommon", "sigma_t", "sigmaV", "sigmaA", "delta"]
    numeric_sj = ["pcommon", "sigma_t", "delta"]
    for column in numeric_sifi:
        sifi[column] = pd.to_numeric(sifi[column], errors="coerce")
    for column in numeric_sj:
        sj[column] = pd.to_numeric(sj[column], errors="coerce")
    sifi["sigma_ratio"] = sifi["sigmaV"] / sifi["sigmaA"]

    sifi_common = sifi[["group", "time", "subject", "pcommon", "sigma_t"]].rename(
        columns={"pcommon": "pcommon_SIFI", "sigma_t": "sigma_t_SIFI"}
    )
    sj_common = sj[["group", "time", "subject", "pcommon", "sigma_t"]].rename(
        columns={"pcommon": "pcommon_SJ", "sigma_t": "sigma_t_SJ"}
    )
    matched = sifi_common.merge(
        sj_common, on=["group", "time", "subject"], validate="one_to_one"
    )
    expected_matched = 2 * sum(EXPECTED_SUBJECTS.values())
    if len(matched) != expected_matched:
        raise ValueError(
            f"Expected {expected_matched} matched observations, found {len(matched)}"
        )
    return sifi, sj, matched


def holm_adjust(values: Iterable[float]) -> np.ndarray:
    p = np.asarray(list(values), dtype=float)
    adjusted = np.full(len(p), np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    order = valid[np.argsort(p[valid])]
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(order) - rank) * p[index])
        adjusted[index] = min(running, 1.0)
    return adjusted


def paired_parameter_statistics(sifi: pd.DataFrame, sj: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for task, frame in (("SJ", sj), ("SIFI BCI", sifi)):
        spec_key = "SIFI" if task.startswith("SIFI") else "SJ"
        parameters = [item[0] for item in PARAMETER_SPECS[spec_key]]
        for parameter in parameters:
            changes: dict[str, np.ndarray] = {}
            for group in GROUPS:
                wide = frame.loc[frame["group"].eq(group)].pivot(
                    index="subject", columns="time", values=parameter
                ).dropna()
                pre = wide["pre"].to_numpy(float)
                post = wide["post"].to_numpy(float)
                change = post - pre
                changes[group] = change
                paired_t = stats.ttest_rel(post, pre)
                wilcoxon = stats.wilcoxon(change, alternative="two-sided", method="auto")
                ci = stats.t.interval(
                    0.95, len(change) - 1, loc=np.mean(change), scale=stats.sem(change)
                )
                rows.append({
                    "task": task,
                    "parameter": parameter,
                    "effect": "post_minus_pre",
                    "group": group,
                    "n": len(change),
                    "pre_mean": np.mean(pre),
                    "pre_sd": np.std(pre, ddof=1),
                    "post_mean": np.mean(post),
                    "post_sd": np.std(post, ddof=1),
                    "estimate": np.mean(change),
                    "ci_low": ci[0],
                    "ci_high": ci[1],
                    "paired_t": paired_t.statistic,
                    "paired_t_df": paired_t.df,
                    "paired_t_p": paired_t.pvalue,
                    "wilcoxon_W": wilcoxon.statistic,
                    "wilcoxon_p": wilcoxon.pvalue,
                    "effect_size_dz": np.mean(change) / np.std(change, ddof=1),
                })

            td, adhd = changes["TD"], changes["ADHD"]
            interaction = stats.ttest_ind(adhd, td, equal_var=False)
            estimate = np.mean(adhd) - np.mean(td)
            se = np.sqrt(np.var(adhd, ddof=1) / len(adhd) + np.var(td, ddof=1) / len(td))
            ci = stats.t.interval(0.95, interaction.df, loc=estimate, scale=se)
            rows.append({
                "task": task,
                "parameter": parameter,
                "effect": "group_by_time",
                "group": "ADHD_minus_TD",
                "n": len(td) + len(adhd),
                "pre_mean": np.nan,
                "pre_sd": np.nan,
                "post_mean": np.nan,
                "post_sd": np.nan,
                "estimate": estimate,
                "ci_low": ci[0],
                "ci_high": ci[1],
                "paired_t": interaction.statistic,
                "paired_t_df": interaction.df,
                "paired_t_p": interaction.pvalue,
                "wilcoxon_W": np.nan,
                "wilcoxon_p": np.nan,
                "effect_size_dz": np.nan,
            })

    result = pd.DataFrame(rows)
    result["wilcoxon_p_holm_within_task"] = np.nan
    result["interaction_p_holm_within_task"] = np.nan
    result["holm_family"] = ""

    # Primary SIFI inference: the two focal Group x Time effects form one
    # correction family. Their four group-specific simple effects form a
    # separate family.
    sifi_focal = result["task"].eq("SIFI BCI") & result["parameter"].isin(
        FOCAL_SIFI_PARAMETERS
    )
    sifi_focal_within = sifi_focal & result["effect"].eq("post_minus_pre")
    result.loc[
        sifi_focal_within, "wilcoxon_p_holm_within_task"
    ] = holm_adjust(result.loc[sifi_focal_within, "wilcoxon_p"])
    result.loc[sifi_focal_within, "holm_family"] = (
        "SIFI focal within-group simple effects (4 tests)"
    )

    sifi_focal_interaction = sifi_focal & result["effect"].eq("group_by_time")
    result.loc[
        sifi_focal_interaction, "interaction_p_holm_within_task"
    ] = holm_adjust(result.loc[sifi_focal_interaction, "paired_t_p"])
    result.loc[sifi_focal_interaction, "holm_family"] = (
        "SIFI focal Group x Time effects (2 tests)"
    )

    # The sensory-noise ratio is secondary. Its two within-group tests are
    # adjusted together; the single interaction is a one-test family.
    sifi_secondary = result["task"].eq("SIFI BCI") & result["parameter"].isin(
        SECONDARY_SIFI_PARAMETERS
    )
    sifi_secondary_within = sifi_secondary & result["effect"].eq("post_minus_pre")
    result.loc[
        sifi_secondary_within, "wilcoxon_p_holm_within_task"
    ] = holm_adjust(result.loc[sifi_secondary_within, "wilcoxon_p"])
    result.loc[sifi_secondary_within, "holm_family"] = (
        "SIFI secondary within-group effects (2 tests)"
    )

    sifi_secondary_interaction = sifi_secondary & result["effect"].eq("group_by_time")
    result.loc[
        sifi_secondary_interaction, "interaction_p_holm_within_task"
    ] = holm_adjust(result.loc[sifi_secondary_interaction, "paired_t_p"])
    result.loc[sifi_secondary_interaction, "holm_family"] = (
        "SIFI secondary Group x Time effect (1 test)"
    )

    # SJ parameter analyses are secondary. Retain the original correction
    # scheme: six group-specific tests and three Group x Time tests.
    sj_within = result["task"].eq("SJ") & result["effect"].eq("post_minus_pre")
    result.loc[sj_within, "wilcoxon_p_holm_within_task"] = holm_adjust(
        result.loc[sj_within, "wilcoxon_p"]
    )
    result.loc[sj_within, "holm_family"] = "SJ within-group effects (6 tests)"

    sj_interaction = result["task"].eq("SJ") & result["effect"].eq("group_by_time")
    result.loc[sj_interaction, "interaction_p_holm_within_task"] = holm_adjust(
        result.loc[sj_interaction, "paired_t_p"]
    )
    result.loc[sj_interaction, "holm_family"] = "SJ Group x Time effects (3 tests)"

    result["p_holm"] = np.where(
        result["effect"].eq("post_minus_pre"),
        result["wilcoxon_p_holm_within_task"],
        result["interaction_p_holm_within_task"],
    )
    return result


def pearson_statistics(matched: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for parameter in ("pcommon", "sigma_t"):
        x = matched[f"{parameter}_SJ"].to_numpy(float)
        y = matched[f"{parameter}_SIFI"].to_numpy(float)
        keep = np.isfinite(x) & np.isfinite(y)
        x, y = x[keep], y[keep]
        r, p = stats.pearsonr(x, y)
        z = np.arctanh(np.clip(r, -0.999999, 0.999999))
        se = 1 / np.sqrt(len(x) - 3)
        ci = np.tanh([z - 1.96 * se, z + 1.96 * se])
        rows.append({
            "parameter": parameter,
            "n_independent_observations": len(x),
            "pearson_r": r,
            "pearson_p": p,
            "ci_low": ci[0],
            "ci_high": ci[1],
        })
    return pd.DataFrame(rows)


def strategy_transitions(sifi: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    transition_rows = []
    test_rows = []
    for group in GROUPS:
        wide = sifi.loc[sifi["group"].eq(group)].pivot(
            index="subject", columns="time", values="strategy"
        ).dropna()
        table = pd.crosstab(wide["pre"], wide["post"]).reindex(
            index=STRATEGY_ORDER, columns=STRATEGY_ORDER, fill_value=0
        )
        for source in STRATEGY_ORDER:
            for target in STRATEGY_ORDER:
                transition_rows.append({
                    "group": group,
                    "pre_strategy": source,
                    "post_strategy": target,
                    "count": int(table.loc[source, target]),
                })

        matrix = table.to_numpy(float)
        row_margin = matrix.sum(axis=1)
        col_margin = matrix.sum(axis=0)
        d = row_margin[:-1] - col_margin[:-1]
        covariance = np.zeros((len(STRATEGY_ORDER) - 1,) * 2)
        for i in range(len(STRATEGY_ORDER) - 1):
            covariance[i, i] = row_margin[i] + col_margin[i] - 2 * matrix[i, i]
            for j in range(len(STRATEGY_ORDER) - 1):
                if i != j:
                    covariance[i, j] = -(matrix[i, j] + matrix[j, i])
        rank = int(np.linalg.matrix_rank(covariance))
        statistic = float(d @ np.linalg.pinv(covariance) @ d) if rank else np.nan
        p_value = float(stats.chi2.sf(statistic, rank)) if rank else np.nan
        test_rows.append({
            "group": group,
            "n": len(wide),
            "n_changed": int((wide["pre"] != wide["post"]).sum()),
            "proportion_changed": float((wide["pre"] != wide["post"]).mean()),
            "stuart_maxwell_chi2": statistic,
            "df": rank,
            "p": p_value,
        })
    return pd.DataFrame(transition_rows), pd.DataFrame(test_rows)


def add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(-0.16, 1.13, label, transform=ax.transAxes, fontsize=18,
            fontweight="bold", va="top", ha="left")


def strengthen_axes(ax: plt.Axes) -> None:
    """Keep axes and numeric labels legible after journal-size reduction."""
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(1.75)
    ax.tick_params(axis="both", which="major", width=1.65, length=5.5,
                   labelsize=13.2, pad=4.5)
    for label in (*ax.get_xticklabels(), *ax.get_yticklabels()):
        label.set_fontweight("semibold")


def bottom_positions(ax: plt.Axes) -> np.ndarray:
    positions = np.array([0.0, 0.92, 2.15, 3.07])
    ax.set_xticks(positions)
    ax.set_xticklabels(["Pre", "Post", "Pre", "Post"])
    ax.text(np.mean(positions[:2]), -0.145, "TD", transform=ax.get_xaxis_transform(),
            color=GROUP_COLORS["TD"], ha="center", va="top",
            fontsize=13.0, fontweight="bold")
    ax.text(np.mean(positions[2:]), -0.145, "ADHD", transform=ax.get_xaxis_transform(),
            color=GROUP_COLORS["ADHD"], ha="center", va="top",
            fontsize=13.0, fontweight="bold")
    ax.set_xlim(-0.42, 3.53)
    return positions


def significance_symbol(p: float) -> str:
    if not np.isfinite(p) or p >= 0.05:
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    return "*"


def parameter_limits(parameter: str, values: np.ndarray) -> tuple[float, float]:
    values = values[np.isfinite(values)]
    if parameter == "pcommon":
        return -0.03, 1.04
    if parameter == "delta":
        bound = max(320, np.ceil(np.max(np.abs(values)) / 50) * 50)
        return -bound, bound
    if parameter == "sigma_ratio":
        return 0, max(10, np.ceil(np.max(values)))
    return 0, max(550, np.ceil(np.max(values) / 100) * 100)


def draw_half_raincloud(ax: plt.Axes, values: np.ndarray, x: float,
                        color: str, ymin: float, ymax: float,
                        jitter: np.ndarray) -> np.ndarray:
    """Draw subject points to the left and a half-density cloud to the right."""
    values = np.asarray(values, dtype=float)
    point_x = x + jitter
    ax.scatter(point_x, values, s=16, marker="o", color=color,
               alpha=0.48, linewidths=0, zorder=3)

    finite = values[np.isfinite(values)]
    if len(finite) > 2 and np.nanstd(finite) > 1e-10:
        span = ymax - ymin
        low = max(ymin, np.nanmin(finite) - 0.12 * span)
        high = min(ymax, np.nanmax(finite) + 0.12 * span)
        grid = np.linspace(low, high, 240)
        try:
            density = stats.gaussian_kde(finite, bw_method="scott")(grid)
            density = density / np.nanmax(density) * 0.31
            edge = x + 0.055 + density
            ax.fill_betweenx(grid, x + 0.055, edge, color=color,
                             alpha=0.13, linewidth=0, zorder=0)
            ax.plot(edge, grid, color=color, alpha=0.52, lw=1.45, zorder=1)
        except np.linalg.LinAlgError:
            pass
    return point_x


def plot_parameter_panel(ax: plt.Axes, frame: pd.DataFrame, task: str,
                         parameter: str, title: str, ylabel: str,
                         statistic_table: pd.DataFrame) -> None:
    positions = bottom_positions(ax)
    all_values = []
    wide_by_group: dict[str, pd.DataFrame] = {}
    for group in GROUPS:
        wide = frame.loc[frame["group"].eq(group)].pivot(
            index="subject", columns="time", values=parameter
        ).dropna().sort_index()
        wide_by_group[group] = wide
        all_values.extend(wide[["pre", "post"]].to_numpy().ravel())

    ymin, ymax = parameter_limits(parameter, np.asarray(all_values, dtype=float))
    ax.set_ylim(ymin, ymax)
    group_means = {}
    for group_index, group in enumerate(GROUPS):
        wide = wide_by_group[group]
        x = positions[group_index * 2: group_index * 2 + 2]
        rng = np.random.default_rng(20260814 + group_index)
        jitter = rng.uniform(-0.27, -0.08, len(wide))
        pre_x = draw_half_raincloud(
            ax, wide["pre"].to_numpy(), x[0], GROUP_COLORS[group],
            ymin, ymax, jitter,
        )
        post_x = draw_half_raincloud(
            ax, wide["post"].to_numpy(), x[1], GROUP_COLORS[group],
            ymin, ymax, jitter,
        )
        for subject_index, (_, row) in enumerate(wide.iterrows()):
            ax.plot([pre_x[subject_index], post_x[subject_index]],
                    [row["pre"], row["post"]], color=GROUP_COLORS[group],
                    lw=0.72, alpha=0.17, zorder=2)
        mean = wide[["pre", "post"]].mean().to_numpy()
        ci = 1.96 * wide[["pre", "post"]].sem().to_numpy()
        group_means[group] = (x, mean, ci)
        ax.plot(x, mean, color=GROUP_COLORS[group], lw=2.35, zorder=5)
        ax.errorbar(x, mean, yerr=ci, fmt="o", ms=7.4,
                    color=GROUP_COLORS[group], mfc=GROUP_COLORS[group],
                    mec="white", mew=1.1, capsize=3.4, elinewidth=1.55, zorder=6)

    if parameter == "delta":
        ax.axhline(0, color="#CFCFCF", lw=1.1, ls=(0, (3, 3)), zorder=0)
    ax.set_title(title, pad=9)
    ax.set_ylabel(ylabel)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    strengthen_axes(ax)

    visible_task = "SIFI BCI" if task == "SIFI" else task
    for group in GROUPS:
        row = statistic_table.loc[
            statistic_table["task"].eq(visible_task)
            & statistic_table["parameter"].eq(parameter)
            & statistic_table["group"].eq(group)
            & statistic_table["effect"].eq("post_minus_pre")
        ]
        if row.empty:
            continue
        symbol = significance_symbol(row["p_holm"].iloc[0])
        if symbol:
            x, mean, ci = group_means[group]
            y = min(ymax - 0.035 * (ymax - ymin), max(mean + ci) + 0.06 * (ymax - ymin))
            ax.plot([x[0], x[0], x[1], x[1]],
                    [y - 0.015 * (ymax-ymin), y, y, y - 0.015 * (ymax-ymin)],
                    color=GROUP_COLORS[group], lw=1.45, clip_on=False)
            ax.text(np.mean(x), y + 0.008 * (ymax-ymin), symbol,
                    color=GROUP_COLORS[group], ha="center", va="bottom",
                    fontsize=13.0, fontweight="bold")


def format_p(p: float) -> str:
    if p < 0.001:
        return "p < .001"
    return f"p = {p:.3f}".replace("0.", ".")


def regression_band(x: np.ndarray, y: np.ndarray, grid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    slope, intercept, _, _, _ = stats.linregress(x, y)
    fitted = intercept + slope * grid
    residual = y - (intercept + slope * x)
    dof = len(x) - 2
    residual_se = np.sqrt(np.sum(residual ** 2) / dof)
    se_mean = residual_se * np.sqrt(
        1 / len(x) + (grid - np.mean(x)) ** 2 / np.sum((x - np.mean(x)) ** 2)
    )
    critical = stats.t.ppf(0.975, dof)
    return fitted, fitted - critical * se_mean, fitted + critical * se_mean


def plot_correlation_panel(ax: plt.Axes, matched: pd.DataFrame,
                           parameter: str, correlation_table: pd.DataFrame) -> None:
    x_column = f"{parameter}_SJ"
    y_column = f"{parameter}_SIFI"
    for group in GROUPS:
        cell = matched.loc[matched["group"].eq(group)]
        ax.scatter(cell[x_column], cell[y_column], s=38, marker="o",
                   color=GROUP_COLORS[group], linewidth=0,
                   alpha=0.68, zorder=3)

    x = matched[x_column].to_numpy(float)
    y = matched[y_column].to_numpy(float)
    grid = np.linspace(np.nanmin(x), np.nanmax(x), 200)
    fitted, low, high = regression_band(x, y, grid)
    ax.fill_between(grid, low, high, color="#6886A8", alpha=0.14, lw=0, zorder=1)
    ax.plot(grid, fitted, color="#4F6F91", lw=2.2, zorder=2)
    stat_row = correlation_table.loc[correlation_table["parameter"].eq(parameter)].iloc[0]
    ax.text(0.04, 0.96,
            f"r = {stat_row.pearson_r:.2f}, {format_p(stat_row.pearson_p)}",
            transform=ax.transAxes, ha="left", va="top", fontsize=12.0)

    if parameter == "pcommon":
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel(r"SJ $p_{\mathrm{common}}$")
        ax.set_ylabel(r"SIFI $p_{\mathrm{common}}$")
        ax.set_title("Cross-task prior", pad=9)
    else:
        maximum = max(np.nanmax(x), np.nanmax(y))
        bound = max(550, np.ceil(maximum / 100) * 100)
        ax.set_xlim(0, bound)
        ax.set_ylim(0, bound)
        ax.set_xlabel(r"SJ $\sigma_t$ (ms)")
        ax.set_ylabel(r"SIFI $\sigma_t$ (ms)")
        ax.set_title("Cross-task temporal noise", pad=9)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    strengthen_axes(ax)


def node_intervals(counts: pd.Series, y_bottom: float, y_top: float,
                   gap: float = 0.014) -> tuple[dict[str, tuple[float, float]], float]:
    total = float(counts.sum())
    unit = (y_top - y_bottom - gap * (len(STRATEGY_ORDER) - 1)) / total
    intervals: dict[str, tuple[float, float]] = {}
    cursor = y_top
    for strategy in STRATEGY_ORDER:
        height = counts[strategy] * unit
        intervals[strategy] = (cursor - height, cursor)
        cursor -= height + gap
    return intervals, unit


def flow_patch(x0: float, x1: float, source: tuple[float, float],
               target: tuple[float, float], color: str) -> PathPatch:
    s0, s1 = source
    t0, t1 = target
    curve = (x1 - x0) * 0.43
    vertices = [
        (x0, s0),
        (x0 + curve, s0), (x1 - curve, t0), (x1, t0),
        (x1, t1),
        (x1 - curve, t1), (x0 + curve, s1), (x0, s1),
        (x0, s0),
    ]
    codes = [
        MplPath.MOVETO,
        MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        MplPath.LINETO,
        MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        MplPath.CLOSEPOLY,
    ]
    return PathPatch(MplPath(vertices, codes), facecolor=color,
                     edgecolor="none", alpha=0.50, zorder=1)


def draw_group_alluvial(ax: plt.Axes, transition: pd.DataFrame, group: str,
                        y_bottom: float, y_top: float) -> None:
    table = transition.loc[transition["group"].eq(group)].pivot(
        index="pre_strategy", columns="post_strategy", values="count"
    ).reindex(index=STRATEGY_ORDER, columns=STRATEGY_ORDER, fill_value=0)
    pre_counts = table.sum(axis=1)
    post_counts = table.sum(axis=0)
    pre_nodes, unit = node_intervals(pre_counts, y_bottom, y_top)
    post_nodes, _ = node_intervals(post_counts, y_bottom, y_top)
    pre_cursor = {key: pre_nodes[key][0] for key in STRATEGY_ORDER}
    post_cursor = {key: post_nodes[key][0] for key in STRATEGY_ORDER}
    x_left, x_right, node_width = 0.18, 0.76, 0.026

    for source in STRATEGY_ORDER:
        for target in STRATEGY_ORDER:
            count = float(table.loc[source, target])
            if count <= 0:
                continue
            height = count * unit
            source_segment = (pre_cursor[source], pre_cursor[source] + height)
            target_segment = (post_cursor[target], post_cursor[target] + height)
            ax.add_patch(flow_patch(x_left + node_width, x_right,
                                    source_segment, target_segment,
                                    STRATEGY_COLORS[source]))
            pre_cursor[source] += height
            post_cursor[target] += height

    for strategy in STRATEGY_ORDER:
        for x, interval, count, side in (
            (x_left, pre_nodes[strategy], int(pre_counts[strategy]), "left"),
            (x_right, post_nodes[strategy], int(post_counts[strategy]), "right"),
        ):
            low, high = interval
            ax.add_patch(Rectangle((x, low), node_width, high-low,
                                   color=STRATEGY_COLORS[strategy], zorder=3))
            if side == "left":
                ax.text(x - 0.018, (low+high)/2,
                        f"{STRATEGY_SHORT[strategy]} {count}",
                        ha="right", va="center", fontsize=10.7,
                        color=STRATEGY_COLORS[strategy], fontweight="bold")
            else:
                ax.text(x + node_width + 0.018, (low+high)/2,
                        f"{count} {STRATEGY_SHORT[strategy]}",
                        ha="left", va="center", fontsize=10.7,
                        color=STRATEGY_COLORS[strategy], fontweight="bold")
    ax.text(0.49, y_top + 0.024, group, color=GROUP_COLORS[group],
            fontsize=12.5, fontweight="bold", ha="center", va="bottom")


def plot_alluvial_panel(ax: plt.Axes, transition: pd.DataFrame) -> None:
    draw_group_alluvial(ax, transition, "TD", 0.57, 0.90)
    draw_group_alluvial(ax, transition, "ADHD", 0.08, 0.41)
    ax.text(0.193, 0.985, "Pre", ha="center", va="top", fontsize=12.0, fontweight="bold")
    ax.text(0.773, 0.985, "Post", ha="center", va="top", fontsize=12.0, fontweight="bold")
    ax.set_title("Decision strategy", pad=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")


def make_figure(sifi: pd.DataFrame, sj: pd.DataFrame, matched: pd.DataFrame,
                parameter_stats: pd.DataFrame, correlation_stats: pd.DataFrame,
                transition: pd.DataFrame) -> plt.Figure:
    setup_style()
    fig = plt.figure(figsize=(16.4, 15.0))
    grid = fig.add_gridspec(
        6, 3, height_ratios=[0.12, 1, 0.18, 1, 0.13, 1.13],
        width_ratios=[1, 1, 1.18], hspace=0.33, wspace=0.38,
    )
    sj_header = fig.add_subplot(grid[0, :])
    sifi_header = fig.add_subplot(grid[2, :])
    for header, text_label in (
        (sj_header, "SJ task — BCI model"),
        (sifi_header, "SIFI task — BCI model"),
    ):
        header.axis("off")
        header.text(0.5, 0.5, text_label, ha="center", va="center",
                    fontsize=18.0, fontweight="bold", color="#3F3F3F")
    axes = np.array([
        [fig.add_subplot(grid[1, c]) for c in range(3)],
        [fig.add_subplot(grid[3, c]) for c in range(3)],
        [fig.add_subplot(grid[5, c]) for c in range(3)],
    ])

    for column, (parameter, title, ylabel) in enumerate(PARAMETER_SPECS["SJ"]):
        plot_parameter_panel(axes[0, column], sj, "SJ", parameter, title, ylabel,
                             parameter_stats)
    for column, (parameter, title, ylabel) in enumerate(PARAMETER_SPECS["SIFI"]):
        plot_parameter_panel(axes[1, column], sifi, "SIFI", parameter, title, ylabel,
                             parameter_stats)
    plot_correlation_panel(axes[2, 0], matched, "pcommon", correlation_stats)
    plot_correlation_panel(axes[2, 1], matched, "sigma_t", correlation_stats)
    plot_alluvial_panel(axes[2, 2], transition)

    for label, ax in zip("ABCDEFGHI", axes.flat):
        add_panel_label(ax, label)

    legend = [
        Line2D([0], [0], color=GROUP_COLORS["TD"], marker="o", lw=0,
               ms=7.2, mfc=GROUP_COLORS["TD"], label="TD"),
        Line2D([0], [0], color=GROUP_COLORS["ADHD"], marker="o", lw=0,
               ms=7.2, mfc=GROUP_COLORS["ADHD"], label="ADHD"),
    ]
    fig.legend(handles=legend, ncol=2, frameon=False, loc="upper center",
               bbox_to_anchor=(0.51, 0.996), handlelength=1.3, columnspacing=2.4,
               fontsize=13.0)
    fig.subplots_adjust(left=0.082, right=0.982, top=0.957, bottom=0.070)
    return fig


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sifi, sj, matched = load_data()
    parameter_stats = paired_parameter_statistics(sifi, sj)
    correlation_stats = pearson_statistics(matched)
    transitions, strategy_stats = strategy_transitions(sifi)

    parameter_stats.to_csv(OUTPUT_DIR / "Exp3_modelling_parameter_tests.csv", index=False)
    correlation_stats.to_csv(OUTPUT_DIR / "Exp3_modelling_cross_task_correlations.csv", index=False)
    transitions.to_csv(OUTPUT_DIR / "Exp3_modelling_strategy_transitions.csv", index=False)
    strategy_stats.to_csv(OUTPUT_DIR / "Exp3_modelling_strategy_tests.csv", index=False)
    matched.to_csv(OUTPUT_DIR / "Exp3_modelling_matched_100_observations.csv", index=False)

    figure = make_figure(
        sifi, sj, matched, parameter_stats, correlation_stats, transitions
    )
    for suffix in ("pdf", "png", "svg"):
        figure.savefig(
            OUTPUT_DIR / f"Figure4_modelling_results.{suffix}",
            bbox_inches="tight", dpi=400,
        )
    plt.close(figure)

    print("Experiment 3 modelling figure complete")
    print(f"SIFI BCI rows: {len(sifi)}; SJ BCI rows: {len(sj)}; matched: {len(matched)}")
    print("\nPearson correlations (pre and post pooled as 100 independent observations):")
    print(correlation_stats.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("\nParameter tests:")
    print(parameter_stats[[
        "task", "parameter", "effect", "group", "estimate", "ci_low", "ci_high",
        "paired_t_p", "wilcoxon_p", "p_holm", "holm_family",
    ]].to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("\nStrategy transitions:")
    print(strategy_stats.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nOutputs: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
