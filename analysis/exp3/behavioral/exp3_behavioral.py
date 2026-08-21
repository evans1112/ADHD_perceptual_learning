"""Experiment 3 behavioural analysis and figure generation.

The analysis covers pre- and post-training SIFI, simultaneity-judgment (SJ),
and temporal-order-judgment (TOJ) data, together with the six daily adaptive
SJ-training sessions. The main figure presents SIFI transfer, SJ assessment,
and direction-specific training trajectories. TOJ results are retained in the
analysis outputs and shown in a separate supplementary figure.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import curve_fit


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = REPOSITORY_ROOT / "data" / "exp3"
SIFI_ROOT = DATA_ROOT / "SIFI"
TRAINING_ROOT = DATA_ROOT / "SJ-training"
OUTPUT_DIR = REPOSITORY_ROOT / "results" / "exp3"

GROUPS = ("TD", "ADHD")
TIMES = ("pre", "post")
EXCLUDED_SUBJECTS = {
    "TD": {19},
    "ADHD": {9, 16, 17, 24, 27},
}
TRAINING_DIRECTIONS = ("auditory-leading", "visual-leading")
TRAINING_SESSIONS = tuple(range(1, 7))
TERMINAL_TRIALS = 20

COLORS = {"TD": "#353535", "ADHD": "#D05A52"}
TIME_STYLE = {
    "pre": {"ls": "-", "marker": "o", "mfc": "auto"},
    "post": {"ls": "--", "marker": "s", "mfc": "white"},
}


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica Neue", "DejaVu Sans"],
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.labelweight": "semibold",
        "axes.linewidth": 1.3,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "xtick.major.width": 1.2,
        "ytick.major.width": 1.2,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 400,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def subject_number(path: Path) -> int:
    match = re.search(r"\d+", path.stem)
    if match is None:
        raise ValueError(f"No numeric subject ID in {path.name}")
    return int(match.group())


def file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def duplicate_rows(task: str, group: str, time: str, files: list[Path]) -> list[dict]:
    by_hash: dict[str, list[Path]] = {}
    for path in files:
        by_hash.setdefault(file_digest(path), []).append(path)
    rows = []
    for digest, paths in by_hash.items():
        if len(paths) > 1:
            rows.append({
                "task": task,
                "group": group,
                "time": time,
                "sha256": digest,
                "files": "; ".join(p.name for p in paths),
                "kept_id_for_sensitivity": subject_number(paths[0]),
                "excluded_ids_for_sensitivity": "; ".join(
                    str(subject_number(p)) for p in paths[1:]
                ),
            })
    return rows


def validate_subject_set(task: str, group: str, time: str, files: list[Path]) -> None:
    ids = [subject_number(path) for path in files]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate numeric IDs in {task} {group} {time}: {ids}")
    expected = set(range(1, 29)).difference(EXCLUDED_SUBJECTS[group])
    observed = set(ids)
    if observed != expected:
        warnings.warn(
            f"{task} {group} {time}: unexpected subject set; "
            f"missing={sorted(expected-observed)}, extra={sorted(observed-expected)}"
        )


def load_sifi() -> tuple[pd.DataFrame, list[dict]]:
    rows: list[pd.DataFrame] = []
    duplicates: list[dict] = []
    for group in GROUPS:
        for time in TIMES:
            folder = SIFI_ROOT / f"{group}{time}"
            files = sorted(folder.glob("processed_*.csv"), key=subject_number)
            if not files:
                raise FileNotFoundError(f"No processed SIFI files in {folder}")
            validate_subject_set("SIFI", group, time, files)
            duplicates.extend(duplicate_rows("SIFI", group, time, files))
            for path in files:
                raw = pd.read_csv(path)
                required = {"F", "B", "SOA", "response"}
                if not required.issubset(raw.columns):
                    raise ValueError(f"Missing {required- set(raw.columns)} in {path}")
                valid = raw.loc[
                    raw["response"].isin([1, 2])
                    & raw["F"].eq(1)
                    & raw["B"].eq(2)
                    & raw["SOA"].ne(0),
                    ["SOA", "response"],
                ].copy()
                valid = valid.rename(columns={"SOA": "soa"})
                valid["outcome"] = valid["response"].eq(2).astype(int)
                valid["correct"] = np.nan
                valid["subject"] = subject_number(path)
                valid["group"] = group
                valid["time"] = time
                valid["task"] = "SIFI"
                valid["source_file"] = str(path.relative_to(REPOSITORY_ROOT))
                rows.append(valid[[
                    "task", "group", "time", "subject", "soa", "outcome",
                    "correct", "source_file",
                ]])
    return pd.concat(rows, ignore_index=True), duplicates


def load_sj_or_toj(task: str) -> tuple[pd.DataFrame, list[dict]]:
    rows: list[pd.DataFrame] = []
    duplicates: list[dict] = []
    for group in GROUPS:
        for time in TIMES:
            folder = DATA_ROOT / task / f"{group}{time}"
            files = sorted(folder.glob("*.csv"), key=subject_number)
            if not files:
                raise FileNotFoundError(f"No {task} files in {folder}")
            validate_subject_set(task, group, time, files)
            duplicates.extend(duplicate_rows(task, group, time, files))
            for path in files:
                raw = pd.read_csv(path)
                required = {"SOA", "Flag", "Response"}
                if not required.issubset(raw.columns):
                    raise ValueError(f"Missing {required- set(raw.columns)} in {path}")
                valid = raw.loc[raw["Response"].isin([1, 2]), [
                    "SOA", "Flag", "Response",
                ]].copy()
                valid = valid.rename(columns={"SOA": "soa"})
                valid["outcome"] = valid["Response"].eq(2 if task == "SJ" else 1).astype(int)
                valid["correct"] = (
                    valid["Response"].eq(valid["Flag"]).astype(int)
                    if task == "TOJ" else np.nan
                )
                valid["subject"] = subject_number(path)
                valid["group"] = group
                valid["time"] = time
                valid["task"] = task
                valid["source_file"] = str(path.relative_to(REPOSITORY_ROOT))
                rows.append(valid[[
                    "task", "group", "time", "subject", "soa", "outcome",
                    "correct", "source_file",
                ]])
    return pd.concat(rows, ignore_index=True), duplicates


def load_training() -> pd.DataFrame:
    rows = []
    for group in GROUPS:
        for direction in TRAINING_DIRECTIONS:
            for session in TRAINING_SESSIONS:
                folder = TRAINING_ROOT / group / direction / f"session-{session}"
                files = sorted(folder.glob("subject-*.csv"), key=subject_number)
                if not files:
                    raise FileNotFoundError(f"No SJ-training files in {folder}")
                validate_subject_set("SJ-training", group, str(session), files)
                for path in files:
                    raw = pd.read_csv(path)
                    required = {"Code", "Type", "Response"}
                    if not required.issubset(raw.columns):
                        raise ValueError(f"Missing {required - set(raw.columns)} in {path}")

                    soa = pd.to_numeric(raw["Code"], errors="coerce")
                    adaptive = raw.loc[soa.notna()].copy()
                    adaptive["abs_soa"] = soa.loc[soa.notna()].abs().to_numpy()
                    if len(adaptive) < TERMINAL_TRIALS:
                        raise ValueError(
                            f"{path} has fewer than {TERMINAL_TRIALS} adaptive trials"
                        )
                    baseline = raw.loc[
                        raw["Code"].astype(str).str.strip().str.lower().eq("baseline")
                    ]
                    rows.append({
                        "group": group,
                        "subject": subject_number(path),
                        "direction": direction,
                        "session": session,
                        "terminal_level_ms": adaptive["abs_soa"].tail(TERMINAL_TRIALS).mean(),
                        "n_adaptive": len(adaptive),
                        "adaptive_accuracy": adaptive["Type"].eq("hit").mean(),
                        "adaptive_miss_rate": adaptive["Type"].eq("miss").mean(),
                        "n_baseline": len(baseline),
                        "baseline_accuracy": baseline["Type"].eq("hit").mean(),
                        "source_file": str(path.relative_to(REPOSITORY_ROOT)),
                    })
    training = pd.DataFrame(rows).sort_values(
        ["direction", "group", "subject", "session"]
    )
    expected_subjects = sum(
        28 - len(EXCLUDED_SUBJECTS[group]) for group in GROUPS
    )
    expected = (
        expected_subjects * len(TRAINING_DIRECTIONS) * len(TRAINING_SESSIONS)
    )
    if len(training) != expected:
        raise ValueError(f"Expected {expected} training cells, found {len(training)}")
    return training


def gaussian_curve(x: np.ndarray, baseline: float, amplitude: float,
                   mu: float, sigma: float) -> np.ndarray:
    return baseline + amplitude * np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def probit_curve(x: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    return stats.norm.cdf((x - mu) / sigma)


def r_squared(y: np.ndarray, prediction: np.ndarray) -> float:
    denominator = np.sum((y - np.mean(y)) ** 2)
    return float(1 - np.sum((y - prediction) ** 2) / denominator) if denominator > 0 else np.nan


def fit_curve(task: str, x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    if len(x) < 5:
        return {"pss_ms": np.nan, "window_ms": np.nan, "r2": np.nan}
    try:
        if task in ("SIFI", "SJ"):
            baseline0 = float(np.clip(np.min(y), 0.001, 0.70))
            amp0 = float(np.clip(np.max(y) - baseline0, 0.02, 0.90))
            p, _ = curve_fit(
                gaussian_curve, x, y,
                p0=[baseline0, amp0, float(x[np.argmax(y)]), 150.0],
                bounds=([0, 0, -500, 10], [0.85, 1.0, 500, 1000]),
                maxfev=30_000,
            )
            prediction = gaussian_curve(x, *p)
            return {
                "baseline": float(p[0]),
                "peak": float(p[0] + p[1]),
                "pss_ms": float(p[2]),
                "sigma_ms": float(p[3]),
                "window_ms": float(2 * np.sqrt(2 * np.log(2)) * p[3]),
                "r2": r_squared(y, prediction),
            }
        p, _ = curve_fit(
            probit_curve, x, y, p0=[0.0, 300.0],
            bounds=([-1500, 10], [1500, 2500]), maxfev=30_000,
        )
        prediction = probit_curve(x, *p)
        return {
            "baseline": 0.0,
            "peak": 1.0,
            "pss_ms": float(p[0]),
            "sigma_ms": float(p[1]),
            "window_ms": float(2 * stats.norm.ppf(0.75) * p[1]),
            "r2": r_squared(y, prediction),
        }
    except (RuntimeError, ValueError, FloatingPointError):
        return {"pss_ms": np.nan, "window_ms": np.nan, "r2": np.nan}


def subject_curves(trials: pd.DataFrame) -> pd.DataFrame:
    return (
        trials.groupby(["task", "group", "time", "subject", "soa"], as_index=False)
        .agg(rate=("outcome", "mean"), n_valid=("outcome", "size"))
    )


def make_subject_metrics(trials: pd.DataFrame, curves: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, cell in trials.groupby(["task", "group", "time", "subject"], sort=False):
        task, group, time, subject = keys
        curve = curves.loc[
            curves["task"].eq(task)
            & curves["group"].eq(group)
            & curves["time"].eq(time)
            & curves["subject"].eq(subject)
        ].sort_values("soa")
        fitted = fit_curve(task, curve["soa"].to_numpy(), curve["rate"].to_numpy())
        row = {
            "task": task,
            "group": group,
            "time": time,
            "subject": subject,
            "n_valid": len(cell),
            "response_rate": cell["outcome"].mean(),
            "accuracy": cell["correct"].mean() if task == "TOJ" else np.nan,
            **fitted,
        }
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["task", "group", "subject", "time"])


def cell_curve_matrix(curves: pd.DataFrame, task: str, group: str,
                      time: str, excluded: set[int] | None = None) -> pd.DataFrame:
    cell = curves.loc[
        curves["task"].eq(task)
        & curves["group"].eq(group)
        & curves["time"].eq(time)
    ]
    if excluded:
        cell = cell.loc[~cell["subject"].isin(excluded)]
    return cell.pivot(index="subject", columns="soa", values="rate").sort_index().sort_index(axis=1)


def percentile_ci(values: np.ndarray) -> tuple[float, float]:
    finite = np.asarray(values)[np.isfinite(values)]
    return tuple(np.percentile(finite, [2.5, 97.5])) if len(finite) else (np.nan, np.nan)


def bootstrap_tail_p(values: np.ndarray) -> float:
    finite = np.asarray(values)[np.isfinite(values)]
    if not len(finite):
        return np.nan
    p = 2 * min(np.mean(finite <= 0), np.mean(finite >= 0))
    return float(min(1.0, max(1 / (len(finite) + 1), p)))


def bootstrap_fit_change(curves: pd.DataFrame, task: str, group: str,
                         n_boot: int, seed: int,
                         excluded: set[int] | None = None) -> tuple[dict, pd.DataFrame]:
    pre = cell_curve_matrix(curves, task, group, "pre", excluded)
    post = cell_curve_matrix(curves, task, group, "post", excluded)
    common = pre.index.intersection(post.index)
    common_soa = pre.columns.intersection(post.columns)
    pre = pre.loc[common, common_soa]
    post = post.loc[common, common_soa]
    x = common_soa.to_numpy(float)
    observed_pre = fit_curve(task, x, pre.mean(axis=0).to_numpy())
    observed_post = fit_curve(task, x, post.mean(axis=0).to_numpy())

    rng = np.random.default_rng(seed)
    boot_rows = []
    for _ in range(n_boot):
        index = rng.integers(0, len(common), len(common))
        fit_pre = fit_curve(task, x, pre.to_numpy()[index].mean(axis=0))
        fit_post = fit_curve(task, x, post.to_numpy()[index].mean(axis=0))
        boot_rows.append({
            "pre_window_ms": fit_pre.get("window_ms", np.nan),
            "post_window_ms": fit_post.get("window_ms", np.nan),
            "delta_window_ms": fit_post.get("window_ms", np.nan) - fit_pre.get("window_ms", np.nan),
            "pre_pss_ms": fit_pre.get("pss_ms", np.nan),
            "post_pss_ms": fit_post.get("pss_ms", np.nan),
            "delta_pss_ms": fit_post.get("pss_ms", np.nan) - fit_pre.get("pss_ms", np.nan),
        })
    boot = pd.DataFrame(boot_rows)
    summary = {"task": task, "group": group, "n": len(common)}
    for parameter in ("window_ms", "pss_ms"):
        summary[f"pre_{parameter}"] = observed_pre.get(parameter, np.nan)
        summary[f"post_{parameter}"] = observed_post.get(parameter, np.nan)
        summary[f"delta_{parameter}"] = (
            observed_post.get(parameter, np.nan) - observed_pre.get(parameter, np.nan)
        )
        for time in TIMES:
            lo, hi = percentile_ci(boot[f"{time}_{parameter}"])
            summary[f"{time}_{parameter}_ci_low"] = lo
            summary[f"{time}_{parameter}_ci_high"] = hi
        lo, hi = percentile_ci(boot[f"delta_{parameter}"])
        summary[f"delta_{parameter}_ci_low"] = lo
        summary[f"delta_{parameter}_ci_high"] = hi
        summary[f"delta_{parameter}_p_boot"] = bootstrap_tail_p(boot[f"delta_{parameter}"])
    summary["pre_r2"] = observed_pre.get("r2", np.nan)
    summary["post_r2"] = observed_post.get("r2", np.nan)
    return summary, boot


def holm_adjust(p_values: pd.Series) -> pd.Series:
    p = p_values.to_numpy(float)
    result = np.full(len(p), np.nan)
    valid = np.where(np.isfinite(p))[0]
    order = valid[np.argsort(p[valid])]
    running = 0.0
    m = len(order)
    for rank, index in enumerate(order):
        running = max(running, (m - rank) * p[index])
        result[index] = min(running, 1.0)
    return pd.Series(result, index=p_values.index)


def paired_endpoint_stats(metrics: pd.DataFrame) -> pd.DataFrame:
    endpoints = [
        ("SIFI", "response_rate", "Fission illusion rate"),
        ("SJ", "response_rate", "Simultaneous-response rate"),
        ("SJ", "window_ms", "Individual SJ temporal window"),
        ("TOJ", "accuracy", "Order-judgment accuracy"),
        ("TOJ", "response_rate", "Visual-first response rate"),
        ("TOJ", "window_ms", "Individual TOJ uncertainty window"),
    ]
    rows = []
    for task, variable, label in endpoints:
        group_changes = {}
        for group in GROUPS:
            cell = metrics.loc[metrics["task"].eq(task) & metrics["group"].eq(group)]
            wide = cell.pivot(index="subject", columns="time", values=variable).dropna()
            pre, post = wide["pre"].to_numpy(), wide["post"].to_numpy()
            delta = post - pre
            test = stats.ttest_rel(post, pre)
            ci = stats.t.interval(
                0.95, len(delta) - 1, loc=np.mean(delta), scale=stats.sem(delta)
            )
            rows.append({
                "task": task, "endpoint": label, "effect": "post_minus_pre",
                "group": group, "n": len(delta),
                "pre_mean": np.mean(pre), "pre_sd": np.std(pre, ddof=1),
                "post_mean": np.mean(post), "post_sd": np.std(post, ddof=1),
                "estimate": np.mean(delta), "ci_low": ci[0], "ci_high": ci[1],
                "statistic": test.statistic, "df": test.df, "p": test.pvalue,
                "effect_size_dz": np.mean(delta) / np.std(delta, ddof=1),
            })
            group_changes[group] = delta
        td, adhd = group_changes["TD"], group_changes["ADHD"]
        test = stats.ttest_ind(adhd, td, equal_var=False)
        estimate = np.mean(adhd) - np.mean(td)
        se = np.sqrt(np.var(adhd, ddof=1) / len(adhd) + np.var(td, ddof=1) / len(td))
        ci = stats.t.interval(0.95, test.df, loc=estimate, scale=se)
        rows.append({
            "task": task, "endpoint": label, "effect": "group_by_time",
            "group": "ADHD_minus_TD", "n": len(td) + len(adhd),
            "pre_mean": np.nan, "pre_sd": np.nan,
            "post_mean": np.nan, "post_sd": np.nan,
            "estimate": estimate, "ci_low": ci[0], "ci_high": ci[1],
            "statistic": test.statistic, "df": test.df, "p": test.pvalue,
            "effect_size_dz": np.nan,
        })
    result = pd.DataFrame(rows)
    result["p_holm_within_endpoint"] = (
        result.groupby(["task", "endpoint"], group_keys=False)["p"].apply(holm_adjust)
    )
    result["p_holm_global"] = holm_adjust(result["p"])
    return result


def training_change_stats(training: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for direction in TRAINING_DIRECTIONS:
        changes = {}
        for group in GROUPS:
            cell = training.loc[
                training["direction"].eq(direction)
                & training["group"].eq(group)
            ].pivot(index="subject", columns="session", values="terminal_level_ms")
            delta = cell[6].to_numpy() - cell[1].to_numpy()
            test = stats.ttest_rel(cell[6], cell[1])
            ci = stats.t.interval(
                0.95, len(delta) - 1, loc=np.mean(delta), scale=stats.sem(delta)
            )
            rows.append({
                "direction": direction,
                "effect": "session_6_minus_session_1",
                "group": group,
                "n": len(delta),
                "session_1_mean": cell[1].mean(),
                "session_6_mean": cell[6].mean(),
                "estimate": np.mean(delta),
                "ci_low": ci[0],
                "ci_high": ci[1],
                "statistic": test.statistic,
                "df": test.df,
                "p": test.pvalue,
            })
            changes[group] = delta

        td = changes["TD"]
        adhd = changes["ADHD"]
        test = stats.ttest_ind(adhd, td, equal_var=False)
        estimate = np.mean(adhd) - np.mean(td)
        se = np.sqrt(np.var(adhd, ddof=1) / len(adhd) + np.var(td, ddof=1) / len(td))
        ci = stats.t.interval(0.95, test.df, loc=estimate, scale=se)
        rows.append({
            "direction": direction,
            "effect": "group_difference_in_change",
            "group": "ADHD_minus_TD",
            "n": len(td) + len(adhd),
            "session_1_mean": np.nan,
            "session_6_mean": np.nan,
            "estimate": estimate,
            "ci_low": ci[0],
            "ci_high": ci[1],
            "statistic": test.statistic,
            "df": test.df,
            "p": test.pvalue,
        })
    result = pd.DataFrame(rows)
    result["p_holm"] = holm_adjust(result["p"])
    return result


def exclusions_from_duplicates(duplicates: pd.DataFrame) -> dict[tuple[str, str], set[int]]:
    exclusions: dict[tuple[str, str], set[int]] = {}
    for _, row in duplicates.iterrows():
        ids = [int(x) for x in str(row["excluded_ids_for_sensitivity"]).split("; ") if x]
        exclusions.setdefault((row["task"], row["group"]), set()).update(ids)
    return exclusions


def group_curve_summary(curves: pd.DataFrame, task: str, group: str, time: str) -> pd.DataFrame:
    cell = curves.loc[
        curves["task"].eq(task)
        & curves["group"].eq(group)
        & curves["time"].eq(time)
    ]
    return cell.groupby("soa", as_index=False).agg(
        mean=("rate", "mean"), sem=("rate", "sem"), n=("rate", "size")
    )


def bootstrap_training_band(cell: pd.DataFrame, seed: int,
                            n_boot: int = 4000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    matrix = cell.pivot(
        index="subject", columns="session", values="terminal_level_ms"
    ).loc[:, TRAINING_SESSIONS]
    values = matrix.to_numpy(float)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(n_boot, len(values)))
    boot = values[indices].mean(axis=1)
    return (
        values.mean(axis=0),
        np.percentile(boot, 2.5, axis=0),
        np.percentile(boot, 97.5, axis=0),
    )


def add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(-0.15, 1.13, label, transform=ax.transAxes, fontsize=13,
            fontweight="bold", va="top", ha="left")


def plot_curve_panel(ax: plt.Axes, curves: pd.DataFrame, task: str,
                     ylabel: str) -> None:
    dense = np.linspace(-310, 310, 500)
    for group in GROUPS:
        color = COLORS[group]
        for time in TIMES:
            summary = group_curve_summary(curves, task, group, time)
            style = TIME_STYLE[time]
            fitted = fit_curve(task, summary["soa"].to_numpy(), summary["mean"].to_numpy())
            if task in ("SIFI", "SJ"):
                fitted_y = gaussian_curve(
                    dense, fitted["baseline"], fitted["peak"] - fitted["baseline"],
                    fitted["pss_ms"], fitted["sigma_ms"],
                )
            else:
                fitted_y = probit_curve(dense, fitted["pss_ms"], fitted["sigma_ms"])
            ax.plot(dense, fitted_y, color=color, ls=style["ls"], lw=1.8, zorder=2)
            mfc = color if style["mfc"] == "auto" else style["mfc"]
            ax.errorbar(
                summary["soa"], summary["mean"], yerr=summary["sem"],
                fmt=style["marker"], ms=3.6, mfc=mfc, mec=color, mew=0.9,
                ecolor=color, elinewidth=0.7, capsize=1.5, alpha=0.92, zorder=3,
            )
    ax.axvline(0, color="#D6D6D6", lw=0.8, zorder=0)
    if task == "TOJ":
        ax.axhline(0.5, color="#D6D6D6", lw=0.8, ls=":", zorder=0)
    ax.set_title(task, pad=5)
    ax.set_xlabel("SOA (ms)")
    ax.set_ylabel(ylabel)
    ax.set_xlim(-325, 325)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xticks([-300, -150, 0, 150, 300])
    ax.set_yticks([0, 0.5, 1.0])


def draw_bottom_positions(ax: plt.Axes) -> np.ndarray:
    positions = np.array([0.0, 0.82, 2.15, 2.97])
    ax.set_xticks(positions)
    ax.set_xticklabels(["Pre", "Post", "Pre", "Post"])
    ax.text(np.mean(positions[:2]), -0.20, "TD", transform=ax.get_xaxis_transform(),
            ha="center", va="top", color=COLORS["TD"], fontsize=8.5, fontweight="bold")
    ax.text(np.mean(positions[2:]), -0.20, "ADHD", transform=ax.get_xaxis_transform(),
            ha="center", va="top", color=COLORS["ADHD"], fontsize=8.5, fontweight="bold")
    ax.set_xlim(-0.45, 3.42)
    return positions


def plot_sifi_endpoint(ax: plt.Axes, metrics: pd.DataFrame) -> None:
    positions = draw_bottom_positions(ax)
    for gi, group in enumerate(GROUPS):
        cell = metrics.loc[
            metrics["task"].eq("SIFI") & metrics["group"].eq(group)
        ].pivot(index="subject", columns="time", values="response_rate").dropna()
        x = positions[gi * 2: gi * 2 + 2]
        for _, row in cell.iterrows():
            ax.plot(x, [row["pre"], row["post"]], color=COLORS[group],
                    lw=0.55, alpha=0.18, zorder=1)
            ax.scatter(x, [row["pre"], row["post"]], s=7,
                       color=COLORS[group], alpha=0.20, linewidths=0, zorder=2)
        means = cell[["pre", "post"]].mean().to_numpy()
        sem = cell[["pre", "post"]].sem().to_numpy()
        ci = 1.96 * sem
        ax.plot(x, means, color=COLORS[group], lw=1.8, zorder=3)
        ax.errorbar(x, means, yerr=ci, fmt="o", ms=5.2, mfc=COLORS[group],
                    mec="white", mew=0.8, color=COLORS[group], capsize=2.2,
                    elinewidth=1.1, zorder=4)
    ax.set_title("Fission rate", pad=5)
    ax.set_ylabel("Proportion")
    ax.set_ylim(0, 1.02)
    ax.set_yticks([0, 0.5, 1.0])


def plot_window_endpoint(ax: plt.Axes, metrics: pd.DataFrame,
                         task: str, title: str) -> None:
    positions = draw_bottom_positions(ax)
    plotted_values = []
    for gi, group in enumerate(GROUPS):
        cell = metrics.loc[
            metrics["task"].eq(task) & metrics["group"].eq(group)
        ].pivot(index="subject", columns="time", values="window_ms").dropna()
        x = positions[gi * 2: gi * 2 + 2]
        for _, row in cell.iterrows():
            values = [row["pre"], row["post"]]
            ax.plot(x, values, color=COLORS[group], lw=0.55,
                    alpha=0.16, zorder=1)
            ax.scatter(x, values, s=7, color=COLORS[group],
                       alpha=0.20, linewidths=0, zorder=2)
        means = cell[["pre", "post"]].mean().to_numpy()
        ci = 1.96 * cell[["pre", "post"]].sem().to_numpy()
        plotted_values.extend(cell[["pre", "post"]].to_numpy().ravel())
        ax.plot(x, means, color=COLORS[group], lw=1.8, zorder=3)
        ax.errorbar(x, means, yerr=ci, fmt="o", ms=5.2,
                    mfc=COLORS[group], mec="white", mew=0.8,
                    color=COLORS[group], capsize=2.2, elinewidth=1.1, zorder=4)
    ax.set_title(title, pad=5)
    ax.set_ylabel("Window (ms)")
    upper = max(plotted_values) * 1.05
    step = 500
    ax.set_ylim(0, max(1000, np.ceil(upper / step) * step))
    # The tested SOA span was 600 ms. Values above this line are extrapolated.
    ax.axhline(600, color="#BEBEBE", lw=0.8, ls=":", zorder=0)


def plot_training_trajectory(ax: plt.Axes, training: pd.DataFrame,
                             direction: str) -> None:
    sessions = np.asarray(TRAINING_SESSIONS, dtype=float)
    for group_index, group in enumerate(GROUPS):
        color = COLORS[group]
        cell = training.loc[
            training["direction"].eq(direction)
            & training["group"].eq(group)
        ]
        matrix = cell.pivot(
            index="subject", columns="session", values="terminal_level_ms"
        ).loc[:, TRAINING_SESSIONS]
        offset = -0.035 if group == "TD" else 0.035
        x = sessions + offset

        for _, values in matrix.iterrows():
            ax.plot(x, values.to_numpy(float), color=color, lw=0.45,
                    alpha=0.035, zorder=1)
            ax.scatter(x, values.to_numpy(float), s=7, color=color,
                       alpha=0.075, linewidths=0, zorder=2)

        mean, lower, upper = bootstrap_training_band(
            cell, seed=20260820 + 100 * group_index
            + (0 if direction == "auditory-leading" else 10)
        )
        ax.fill_between(x, lower, upper, color=color, alpha=0.13,
                        linewidth=0, zorder=3)
        ax.plot(x, mean, color=color, lw=2.5, marker="o", ms=5.8,
                mfc=color, mec="white", mew=0.9, zorder=4)

    title = "Auditory-leading" if direction == "auditory-leading" else "Visual-leading"
    ax.set_title(title, pad=6)
    ax.set_xlabel("Training day")
    ax.set_ylabel("Terminal SOA (ms)")
    ax.set_xlim(0.72, 6.28)
    ax.set_xticks(TRAINING_SESSIONS)
    ax.set_ylim(20, 310)
    ax.set_yticks([50, 100, 150, 200, 250, 300])
    ax.grid(axis="y", color="#E8E8E8", lw=0.7, zorder=0)


def plot_toj_accuracy_endpoint(ax: plt.Axes, metrics: pd.DataFrame) -> None:
    positions = draw_bottom_positions(ax)
    for group_index, group in enumerate(GROUPS):
        cell = metrics.loc[
            metrics["task"].eq("TOJ") & metrics["group"].eq(group)
        ].pivot(index="subject", columns="time", values="accuracy").dropna()
        x = positions[group_index * 2: group_index * 2 + 2]
        for _, row in cell.iterrows():
            ax.plot(x, [row["pre"], row["post"]], color=COLORS[group],
                    lw=0.55, alpha=0.16, zorder=1)
            ax.scatter(x, [row["pre"], row["post"]], s=8,
                       color=COLORS[group], alpha=0.22, linewidths=0, zorder=2)
        means = cell[["pre", "post"]].mean().to_numpy()
        ci = 1.96 * cell[["pre", "post"]].sem().to_numpy()
        ax.plot(x, means, color=COLORS[group], lw=1.9, zorder=3)
        ax.errorbar(x, means, yerr=ci, fmt="o", ms=5.4,
                    mfc=COLORS[group], mec="white", mew=0.8,
                    color=COLORS[group], capsize=2.3, elinewidth=1.2, zorder=4)
    ax.axhline(0.5, color="#B8B8B8", lw=1.0, ls=":", zorder=0)
    ax.set_title("Overall accuracy", pad=6)
    ax.set_ylabel("Proportion correct")
    ax.set_ylim(0.25, 1.01)
    ax.set_yticks([0.25, 0.50, 0.75, 1.00])


def figure_legend() -> list[Line2D]:
    return [
        Line2D([0], [0], color=COLORS["TD"], lw=2.5, marker="o", ms=4.8,
               mfc=COLORS["TD"], label="TD"),
        Line2D([0], [0], color=COLORS["ADHD"], lw=2.5, marker="o", ms=4.8,
               mfc=COLORS["ADHD"], label="ADHD"),
        Line2D([0], [0], color="#777777", lw=2.0, ls="-", marker="o", ms=4.5,
               mfc="#777777", label="Pre"),
        Line2D([0], [0], color="#777777", lw=2.0, ls="--", marker="s", ms=4.5,
               mfc="white", label="Post"),
    ]


def plot_figure(curves: pd.DataFrame, metrics: pd.DataFrame,
                training: pd.DataFrame, output_dir: Path) -> None:
    setup_style()
    fig, axes = plt.subplots(
        2, 3, figsize=(11.8, 6.55),
        gridspec_kw={"height_ratios": [1.04, 0.96], "hspace": 0.60, "wspace": 0.38},
    )
    plot_curve_panel(axes[0, 0], curves, "SIFI", "Fission response")
    plot_curve_panel(axes[0, 1], curves, "SJ", "Simultaneous response")
    plot_training_trajectory(axes[0, 2], training, "auditory-leading")
    plot_sifi_endpoint(axes[1, 0], metrics)
    plot_window_endpoint(axes[1, 1], metrics, "SJ", "SJ temporal window")
    plot_training_trajectory(axes[1, 2], training, "visual-leading")
    for label, ax in zip("ABCDEF", axes.flat):
        add_panel_label(ax, label)

    fig.legend(handles=figure_legend(), loc="upper center", bbox_to_anchor=(0.5, 1.015),
               ncol=4, frameon=False, handlelength=2.4, columnspacing=1.6)
    fig.subplots_adjust(top=0.90, bottom=0.12, left=0.075, right=0.985)
    for suffix in ("pdf", "png"):
        fig.savefig(output_dir / f"Figure3_behavioral.{suffix}", bbox_inches="tight", dpi=400)
    plt.close(fig)


def plot_toj_figure(curves: pd.DataFrame, metrics: pd.DataFrame,
                    output_dir: Path) -> None:
    setup_style()
    fig, axes = plt.subplots(1, 3, figsize=(11.7, 3.65),
                             gridspec_kw={"wspace": 0.38})
    plot_curve_panel(axes[0], curves, "TOJ", "Visual-first response")
    axes[0].set_title("TOJ response curves", pad=6)
    plot_toj_accuracy_endpoint(axes[1], metrics)
    plot_window_endpoint(axes[2], metrics, "TOJ", "TOJ uncertainty window")
    for label, ax in zip("ABC", axes):
        add_panel_label(ax, label)
    fig.legend(handles=figure_legend(), loc="upper center", bbox_to_anchor=(0.5, 1.045),
               ncol=4, frameon=False, handlelength=2.4, columnspacing=1.6)
    fig.subplots_adjust(top=0.80, bottom=0.22, left=0.07, right=0.985)
    for suffix in ("pdf", "png"):
        fig.savefig(output_dir / f"FigureS_TOJ_behavioral.{suffix}",
                    bbox_inches="tight", dpi=400)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bootstrap", type=int, default=3000,
                        help="Paired participant-bootstrap repetitions (default: 3000).")
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Experiment 3 behavioural analysis")
    print(f"Repository root: {REPOSITORY_ROOT}")
    sifi, duplicates_sifi = load_sifi()
    sj, duplicates_sj = load_sj_or_toj("SJ")
    toj, duplicates_toj = load_sj_or_toj("TOJ")
    training = load_training()
    trials = pd.concat([sifi, sj, toj], ignore_index=True)
    duplicates = pd.DataFrame(duplicates_sifi + duplicates_sj + duplicates_toj)
    if duplicates.empty:
        duplicates = pd.DataFrame(columns=[
            "task", "group", "time", "sha256", "files",
            "kept_id_for_sensitivity", "excluded_ids_for_sensitivity",
        ])
    duplicates.to_csv(OUTPUT_DIR / "Exp3_exact_duplicate_files.csv", index=False)

    curves = subject_curves(trials)
    metrics = make_subject_metrics(trials, curves)
    endpoint_stats = paired_endpoint_stats(metrics)
    training_stats = training_change_stats(training)

    summaries, bootstrap_draws = [], {}
    for task_index, task in enumerate(("SJ", "TOJ")):
        for group_index, group in enumerate(GROUPS):
            summary, draws = bootstrap_fit_change(
                curves, task, group, args.bootstrap,
                seed=20260814 + 100 * task_index + group_index,
            )
            summaries.append(summary)
            bootstrap_draws[(task, group)] = draws
    fit_summary = pd.DataFrame(summaries)

    # Bootstrap the difference between the two group-specific pre/post changes.
    interactions = []
    for task in ("SJ", "TOJ"):
        td = bootstrap_draws[(task, "TD")]
        adhd = bootstrap_draws[(task, "ADHD")]
        for parameter in ("window_ms", "pss_ms"):
            difference = adhd[f"delta_{parameter}"].to_numpy() - td[f"delta_{parameter}"].to_numpy()
            observed = (
                fit_summary.query("task == @task and group == 'ADHD'")[f"delta_{parameter}"].iloc[0]
                - fit_summary.query("task == @task and group == 'TD'")[f"delta_{parameter}"].iloc[0]
            )
            lo, hi = percentile_ci(difference)
            interactions.append({
                "task": task, "parameter": parameter,
                "effect": "ADHD_minus_TD_change", "estimate": observed,
                "ci_low": lo, "ci_high": hi, "p_boot": bootstrap_tail_p(difference),
            })
    interactions = pd.DataFrame(interactions)

    # Sensitivity analysis: drop the later-named copy in each exact-duplicate set.
    exclusions = exclusions_from_duplicates(duplicates)
    sensitivity = []
    for task_index, task in enumerate(("SJ", "TOJ")):
        for group_index, group in enumerate(GROUPS):
            summary, _ = bootstrap_fit_change(
                curves, task, group, max(1000, args.bootstrap // 2),
                seed=20261814 + 100 * task_index + group_index,
                excluded=exclusions.get((task, group), set()),
            )
            summary["excluded_subjects"] = "; ".join(
                map(str, sorted(exclusions.get((task, group), set())))
            )
            sensitivity.append(summary)
    sensitivity = pd.DataFrame(sensitivity)

    curves.to_csv(OUTPUT_DIR / "Exp3_behavioral_subject_curves.csv", index=False)
    metrics.to_csv(OUTPUT_DIR / "Exp3_behavioral_subject_metrics.csv", index=False)
    metrics.to_csv(OUTPUT_DIR / "Exp3_behavioral_metrics.csv", index=False)
    endpoint_stats.to_csv(OUTPUT_DIR / "Exp3_behavioral_statistics.csv", index=False)
    fit_summary.to_csv(OUTPUT_DIR / "Exp3_group_psychometric_estimates.csv", index=False)
    interactions.to_csv(OUTPUT_DIR / "Exp3_group_psychometric_interactions.csv", index=False)
    training.to_csv(OUTPUT_DIR / "Exp3_training_session_metrics.csv", index=False)
    training_stats.to_csv(OUTPUT_DIR / "Exp3_training_statistics.csv", index=False)
    sensitivity.to_csv(OUTPUT_DIR / "Exp3_duplicate_sensitivity.csv", index=False)
    sensitivity_metrics = metrics.copy()
    for (task, group), excluded_ids in exclusions.items():
        sensitivity_metrics = sensitivity_metrics.loc[~(
            sensitivity_metrics["task"].eq(task)
            & sensitivity_metrics["group"].eq(group)
            & sensitivity_metrics["subject"].isin(excluded_ids)
        )]
    paired_endpoint_stats(sensitivity_metrics).to_csv(
        OUTPUT_DIR / "Exp3_duplicate_sensitivity_statistics.csv", index=False
    )

    plot_figure(curves, metrics, training, OUTPUT_DIR)
    plot_toj_figure(curves, metrics, OUTPUT_DIR)

    print(f"Loaded {trials.shape[0]:,} valid trials from {metrics.shape[0]} subject-time cells.")
    print(f"Exact duplicate sets flagged: {len(duplicates)}")
    print("\nPrimary endpoint tests:")
    print(endpoint_stats[[
        "task", "endpoint", "group", "estimate", "ci_low", "ci_high",
        "statistic", "df", "p", "p_holm_within_endpoint", "p_holm_global",
        "effect_size_dz",
    ]].to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("\nGroup-level psychometric estimates:")
    print(fit_summary[[
        "task", "group", "n", "pre_window_ms", "post_window_ms",
        "delta_window_ms", "delta_window_ms_ci_low", "delta_window_ms_ci_high",
        "delta_window_ms_p_boot", "pre_pss_ms", "post_pss_ms",
    ]].to_string(index=False, float_format=lambda value: f"{value:.2f}"))
    print("\nTraining trajectory tests:")
    print(training_stats.to_string(
        index=False, float_format=lambda value: f"{value:.4f}"
    ))
    print(f"\nOutputs written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
