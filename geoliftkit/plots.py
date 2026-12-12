"""Publication-quality visualization suite for Bayesian STS Geo-Lift."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from geoliftkit.counterfactual import CounterfactualResult
from geoliftkit.placebo import PlaceboSuiteResult

plt.rcParams["text.parse_math"] = False
plt.rcParams["font.family"] = "DejaVu Sans"


def _fmt_currency_k(val: float, _pos: int) -> str:
    abs_v = abs(val)
    sign = "-" if val < 0 else ""
    if abs_v >= 1_000_000:
        return f"{sign}${abs_v / 1_000_000:.2f}M"
    if abs_v >= 1_000:
        return f"{sign}${abs_v / 1_000:.0f}K"
    return f"{sign}${abs_v:.0f}"


def plot_causal_impact_3panel(
    result: CounterfactualResult,
    output_path: Path,
) -> Path:
    """Create 3-panel CausalImpact-style Original / Pointwise / Cumulative chart."""
    plt.rcParams["text.parse_math"] = False
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    dates = pd.to_datetime(result.dates)
    split_dt = dates[result.intervention_day - 1]

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(13.5, 10.8),
        sharex=True,
        gridspec_kw={"height_ratios": [1.15, 1.0, 1.0], "hspace": 0.22},
    )

    fig.patch.set_facecolor("#FFFFFF")
    for ax in axes:
        ax.set_facecolor("#F8FAFC")
        ax.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.axvline(split_dt, color="#DC2626", linestyle="--", linewidth=1.6, zorder=4)

    # Panel 1: Original Observed vs Counterfactual
    ax1 = axes[0]
    ax1.fill_between(
        dates,
        result.counterfactual_lower,
        result.counterfactual_upper,
        color="#93C5FD",
        alpha=0.38,
        label="Counterfactual 95% Prediction Interval",
        zorder=2,
    )
    ax1.plot(
        dates,
        result.counterfactual_mean,
        color="#2563EB",
        linestyle="--",
        linewidth=2.0,
        label="Counterfactual Prediction (BSTS + Ridge)",
        zorder=3,
    )
    ax1.plot(
        dates,
        result.actual,
        color="#0F172A",
        linewidth=2.0,
        label=f"Observed ({result.target_name})",
        zorder=5,
    )
    ax1.set_title(
        "Panel 1: Observed Daily Revenue vs. Synthetic Counterfactual Trajectory",
        fontsize=11.5,
        fontweight="bold",
        loc="left",
        pad=8,
        color="#0F172A",
    )
    ax1.set_ylabel("Daily Revenue", fontsize=10, fontweight="bold", color="#334155")
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_currency_k))
    ax1.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=9)

    # Intervention vertical label placed cleanly in top-left of post-period with headroom
    y1_lo, y1_hi = ax1.get_ylim()
    ax1.set_ylim(y1_lo, y1_hi + (y1_hi - y1_lo) * 0.14)
    ax1.annotate(
        f"Campaign Launch\nDay {result.intervention_day} ({result.intervention_date})",
        xy=(split_dt, ax1.get_ylim()[1] * 0.96),
        xytext=(10, -4),
        textcoords="offset points",
        fontsize=8.8,
        fontweight="bold",
        color="#B91C1C",
        va="top",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FEF2F2", edgecolor="#FCA5A5", alpha=0.95),
    )

    # Panel 2: Pointwise Lift
    ax2 = axes[1]
    ax2.axhline(0.0, color="#475569", linestyle=":", linewidth=1.3, zorder=1)
    ax2.fill_between(
        dates,
        result.pointwise_lower,
        result.pointwise_upper,
        color="#6EE7B7",
        alpha=0.36,
        label="Pointwise 95% Interval",
        zorder=2,
    )
    ax2.plot(
        dates,
        result.pointwise_lift,
        color="#047857",
        linewidth=1.8,
        label="Daily Pointwise Lift (Actual - Counterfactual)",
        zorder=3,
    )
    ax2.set_title(
        "Panel 2: Daily Pointwise Causal Lift",
        fontsize=11.5,
        fontweight="bold",
        loc="left",
        pad=8,
        color="#0F172A",
    )
    ax2.set_ylabel("Daily Lift", fontsize=10, fontweight="bold", color="#334155")
    ax2.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_currency_k))
    ax2.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=9)

    # Panel 3: Cumulative Lift
    ax3 = axes[2]
    ax3.axhline(0.0, color="#475569", linestyle=":", linewidth=1.3, zorder=1)
    ax3.fill_between(
        dates,
        result.cumulative_lower,
        result.cumulative_upper,
        color="#C4B5FD",
        alpha=0.40,
        label="Cumulative 95% Interval",
        zorder=2,
    )
    ax3.plot(
        dates,
        result.cumulative_lift,
        color="#6D28D9",
        linewidth=2.2,
        label="Cumulative Revenue Lift",
        zorder=3,
    )
    ax3.set_title(
        "Panel 3: Cumulative Post-Intervention Revenue Lift",
        fontsize=11.5,
        fontweight="bold",
        loc="left",
        pad=8,
        color="#0F172A",
    )
    ax3.set_ylabel("Cumulative Lift", fontsize=10, fontweight="bold", color="#334155")
    ax3.set_xlabel("Date (2025-07-01 to 2025-12-27)", fontsize=10, fontweight="bold", color="#334155")
    ax3.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_currency_k))
    ax3.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=9)

    # Clean callout in pre-period area of Panel 3 so it never touches cumulative post-period curve
    summary_txt = (
        f"Post-Period Lift: {result.cumulative_lift_pct:+.2f}%\n"
        f"Cumulative: {_fmt_currency_k(result.cumulative_lift_abs, 0)} "
        f"[{_fmt_currency_k(result.cumulative_lift_ci_lower, 0)}, "
        f"{_fmt_currency_k(result.cumulative_lift_ci_upper, 0)}]\n"
        f"Tail p-value: {result.tail_p_value:.4f} | Pre-R2: {result.pre_r2:.3f}"
    )
    ax3.text(
        0.02,
        0.58,
        summary_txt,
        transform=ax3.transAxes,
        fontsize=9.2,
        color="#1E1B4B",
        va="center",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#EDE9FE", edgecolor="#A78BFA", alpha=0.95),
    )

    # Clean date ticks
    tick_indices = np.linspace(0, len(dates) - 1, 9, dtype=int)
    ax3.set_xticks(dates[tick_indices])
    ax3.set_xticklabels([d.strftime("%Y-%m-%d") for d in dates[tick_indices]], fontsize=9)

    fig.suptitle(
        f"Bayesian Structural Time-Series Counterfactual Impact — {result.target_name}",
        fontsize=14,
        fontweight="bold",
        color="#0F172A",
        y=0.985,
    )
    fig.subplots_adjust(top=0.925, bottom=0.065, left=0.09, right=0.97)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def plot_placebo_falsification(
    agg_result: CounterfactualResult,
    placebo_result: PlaceboSuiteResult,
    output_path: Path,
) -> Path:
    """Create 2-panel Spatial & Temporal Placebo Falsification figure."""
    plt.rcParams["text.parse_math"] = False
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.8))
    fig.patch.set_facecolor("#FFFFFF")
    for ax in (ax1, ax2):
        ax.set_facecolor("#F8FAFC")
        ax.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Left: Spatial Placebo Null Distribution (% Lift)
    spatial_lifts = np.array([r.cumulative_lift_pct for r in placebo_result.spatial_records])
    treated_pct = agg_result.cumulative_lift_pct

    ax1.hist(
        spatial_lifts,
        bins=10,
        color="#94A3B8",
        edgecolor="#334155",
        alpha=0.78,
        label=f"24 Control Market Placebos (mean={spatial_lifts.mean():+.2f}%)",
        zorder=2,
    )
    ax1.axvline(0.0, color="#475569", linestyle=":", linewidth=1.4, label="Zero Effect (0.0%)", zorder=3)
    ax1.axvline(
        treated_pct,
        color="#DC2626",
        linestyle="--",
        linewidth=2.4,
        label=f"Observed Treated Lift ({treated_pct:+.2f}%)",
        zorder=4,
    )

    x_min = min(float(spatial_lifts.min()) - 2.0, -4.0)
    x_max = max(treated_pct + 2.5, float(spatial_lifts.max()) + 2.0)
    ax1.set_xlim(x_min, x_max)
    ax1.set_title(
        "Spatial Placebo Null Distribution (24 Untouched Controls)",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
        color="#0F172A",
    )
    ax1.set_xlabel("Estimated Cumulative Lift (%)", fontsize=10, fontweight="bold", color="#334155")
    ax1.set_ylabel("Number of Control Markets", fontsize=10, fontweight="bold", color="#334155")
    ax1.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.5)

    stat_box = (
        f"Spatial Pass Rate (p > 0.10): {placebo_result.spatial_null_pass_rate * 100:.1f}%\n"
        f"Median Spatial p-value: {placebo_result.spatial_median_p_value:.3f}\n"
        f"Spatial Rank p-value: {placebo_result.spatial_empirical_rank_p:.4f}"
    )
    ax1.text(
        0.38,
        0.65,
        stat_box,
        transform=ax1.transAxes,
        fontsize=8.8,
        color="#0F172A",
        va="top",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFFFFF", edgecolor="#CBD5E1", alpha=0.95),
    )

    # Right: P-Value Calibration Comparison (Treated vs Temporal & Spatial Placebos)
    labels = [
        f"Campaign Treated\n({agg_result.target_name})",
        "Temporal Placebo\n(Aggregate Day 75)",
    ] + [
        f"Temporal Placebo\n({rec.target_name} Day 75)"
        for rec in placebo_result.temporal_records[1:]
    ] + ["Spatial Placebos\n(Median of 24 Controls)"]

    p_values = [
        agg_result.tail_p_value,
        placebo_result.temporal_records[0].tail_p_value,
    ] + [
        rec.tail_p_value for rec in placebo_result.temporal_records[1:]
    ] + [placebo_result.spatial_median_p_value]

    colors = ["#DC2626"] + ["#2563EB"] * len(placebo_result.temporal_records) + ["#0D9488"]

    y_pos = np.arange(len(labels))
    bars = ax2.barh(y_pos, p_values, color=colors, edgecolor="#1E293B", alpha=0.88, height=0.58, zorder=3)
    ax2.axvline(0.10, color="#B45309", linestyle="--", linewidth=1.8, label="Null Threshold (p = 0.10)", zorder=4)
    ax2.axvline(0.05, color="#991B1B", linestyle=":", linewidth=1.4, label="Significance (p = 0.05)", zorder=4)

    for bar, pval in zip(bars, p_values):
        if pval >= 0.85:
            x_text = pval - 0.025
            ha = "right"
            text_color = "#FFFFFF"
        elif pval < 0.12:
            x_text = 0.125
            ha = "left"
            text_color = "#0F172A"
        else:
            x_text = pval + 0.025
            ha = "left"
            text_color = "#0F172A"
        ax2.text(
            x_text,
            bar.get_y() + bar.get_height() / 2.0,
            f"p = {pval:.4f}",
            va="center",
            ha=ha,
            fontsize=8.8,
            fontweight="bold",
            color=text_color,
            zorder=5,
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=9, fontweight="bold", color="#1E293B")
    ax2.invert_yaxis()
    ax2.set_xlim(0.0, 1.05)
    ax2.set_xlabel("Empirical Posterior Tail p-Value", fontsize=10, fontweight="bold", color="#334155")
    ax2.set_title(
        "Falsification p-Value Calibration (Treated vs. Placebos)",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
        color="#0F172A",
    )
    ax2.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.5)

    fig.suptitle(
        "Spatial & Temporal Placebo Falsification Diagnostics",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
        y=0.98,
    )
    fig.subplots_adjust(top=0.85, bottom=0.13, left=0.06, right=0.98, wspace=0.34)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path
