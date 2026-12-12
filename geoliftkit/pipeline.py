"""End-to-end pipeline entrypoint for Bayesian STS Geo-Lift counterfactual engine."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

from geoliftkit.counterfactual import CounterfactualResult, fit_bayesian_sts_counterfactual
from geoliftkit.data_loader import load_market_data
from geoliftkit.placebo import run_placebo_suite
from geoliftkit.plots import plot_causal_impact_3panel, plot_placebo_falsification


def run_pipeline(
    project_root: Path | None = None,
    seed: int = 42,
    n_simulations: int = 2000,
    placebo_simulations: int = 1000,
) -> Dict[str, object]:
    """Run full geo-lift estimation, spatial/temporal placebos, charts, and snapshot export."""
    if project_root is None:
        project_root = Path(__file__).resolve().parent.parent

    dataset = load_market_data(raw_dir=project_root / "data" / "raw", seed=seed)

    # 1. Aggregate Treated counterfactual + per-market treated counterfactuals
    agg_result = fit_bayesian_sts_counterfactual(
        df=dataset.df,
        target_col=None,
        treated_cols=dataset.treated_markets,
        target_label="Aggregate_Treated",
        control_cols=dataset.control_markets,
        intervention_day=dataset.intervention_day,
        n_simulations=n_simulations,
        seed=seed,
    )

    market_results: Dict[str, CounterfactualResult] = {}
    for idx, mkt in enumerate(dataset.treated_markets):
        market_results[mkt] = fit_bayesian_sts_counterfactual(
            df=dataset.df,
            target_col=mkt,
            control_cols=dataset.control_markets,
            intervention_day=dataset.intervention_day,
            n_simulations=n_simulations,
            seed=seed + 10 + idx,
        )

    # 2. Spatial & Temporal Placebo Falsification Suite
    placebo_result = run_placebo_suite(
        df=dataset.df,
        treated_markets=dataset.treated_markets,
        control_markets=dataset.control_markets,
        intervention_day=dataset.intervention_day,
        temporal_placebo_day=75,
        treated_lift_pct=agg_result.cumulative_lift_pct,
        alpha_null_threshold=0.10,
        n_simulations=placebo_simulations,
        seed=seed,
    )

    # 3. Export charts
    images_dir = project_root / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    impact_chart = plot_causal_impact_3panel(
        agg_result, images_dir / "causal_impact_3panel.png"
    )
    placebo_chart = plot_placebo_falsification(
        agg_result, placebo_result, images_dir / "placebo_falsification.png"
    )

    # 4. Export readout snapshot
    assets_dir = project_root / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    snapshot = {
        "dataset": {
            "source": dataset.source,
            "n_days": int(len(dataset.df)),
            "start_date": str(dataset.df["date"].iloc[0].date()),
            "end_date": str(dataset.df["date"].iloc[-1].date()),
            "intervention_day": int(dataset.intervention_day),
            "intervention_date": dataset.intervention_date,
            "pre_days": int(dataset.intervention_day - 1),
            "post_days": int(len(dataset.df) - (dataset.intervention_day - 1)),
            "n_control_markets": len(dataset.control_markets),
            "n_treated_markets": len(dataset.treated_markets),
            "treated_markets": dataset.treated_markets,
            "true_planted_lift_pct": dataset.true_planted_lift,
        },
        "aggregate_impact": agg_result.to_summary_dict(),
        "market_impacts": {
            mkt: res.to_summary_dict() for mkt, res in market_results.items()
        },
        "placebo_falsification": placebo_result.to_summary_dict(),
        "artifacts": {
            "causal_impact_chart": str(impact_chart.relative_to(project_root)).replace("\\", "/"),
            "placebo_chart": str(placebo_chart.relative_to(project_root)).replace("\\", "/"),
        },
    }

    snapshot_path = assets_dir / "readout_snapshot.json"
    snapshot_path.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    return snapshot


if __name__ == "__main__":
    summary = run_pipeline()
    agg = summary["aggregate_impact"]
    plc = summary["placebo_falsification"]
    print("=== Bayesian STS Geo-Lift Readout ===")
    print(
        f"Aggregate Cumulative Lift: {agg['cumulative_lift_pct']:+.2f}% "
        f"(${agg['cumulative_lift_abs']:,.2f}, "
        f"95% CI [${agg['cumulative_lift_ci_lower']:,.2f}, ${agg['cumulative_lift_ci_upper']:,.2f}])"
    )
    print(
        f"Posterior Tail p-value: {agg['tail_p_value']:.6f} | "
        f"Pre-R2: {agg['pre_r2']:.4f} | Pre-MAPE: {agg['pre_mape']:.2f}%"
    )
    print(
        f"Spatial Placebo Pass Rate (p > 0.10): {plc['spatial_null_pass_rate']*100:.1f}% "
        f"(median p={plc['spatial_median_p_value']:.4f}, rank p={plc['spatial_empirical_rank_p']:.4f})"
    )
    print(
        f"Temporal Placebo (Day 75) p-value: {plc['temporal_aggregate_p_value']:.4f} "
        f"(pass rate={plc['temporal_null_pass_rate']*100:.1f}%)"
    )
