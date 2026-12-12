"""Spatial and temporal placebo falsification test suite."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd

from geoliftkit.counterfactual import fit_bayesian_sts_counterfactual


@dataclass
class SpatialPlaceboRecord:
    market: str
    cumulative_lift_abs: float
    cumulative_lift_pct: float
    tail_p_value: float
    pre_r2: float
    passed_null: bool

    def to_dict(self) -> Dict[str, object]:
        return {
            "market": self.market,
            "cumulative_lift_abs": round(float(self.cumulative_lift_abs), 2),
            "cumulative_lift_pct": round(float(self.cumulative_lift_pct), 4),
            "tail_p_value": round(float(self.tail_p_value), 6),
            "pre_r2": round(float(self.pre_r2), 4),
            "passed_null": bool(self.passed_null),
        }


@dataclass
class TemporalPlaceboRecord:
    target_name: str
    placebo_day: int
    placebo_date: str
    cumulative_lift_abs: float
    cumulative_lift_pct: float
    tail_p_value: float
    pre_r2: float
    passed_null: bool

    def to_dict(self) -> Dict[str, object]:
        return {
            "target_name": self.target_name,
            "placebo_day": int(self.placebo_day),
            "placebo_date": self.placebo_date,
            "cumulative_lift_abs": round(float(self.cumulative_lift_abs), 2),
            "cumulative_lift_pct": round(float(self.cumulative_lift_pct), 4),
            "tail_p_value": round(float(self.tail_p_value), 6),
            "pre_r2": round(float(self.pre_r2), 4),
            "passed_null": bool(self.passed_null),
        }


@dataclass
class PlaceboSuiteResult:
    spatial_records: List[SpatialPlaceboRecord]
    temporal_records: List[TemporalPlaceboRecord]
    spatial_null_pass_rate: float
    spatial_median_p_value: float
    spatial_mean_lift_pct: float
    spatial_std_lift_pct: float
    spatial_empirical_rank_p: float
    temporal_aggregate_p_value: float
    temporal_null_pass_rate: float

    def to_summary_dict(self) -> Dict[str, object]:
        return {
            "spatial_count": len(self.spatial_records),
            "spatial_null_pass_rate": round(float(self.spatial_null_pass_rate), 4),
            "spatial_median_p_value": round(float(self.spatial_median_p_value), 6),
            "spatial_mean_lift_pct": round(float(self.spatial_mean_lift_pct), 4),
            "spatial_std_lift_pct": round(float(self.spatial_std_lift_pct), 4),
            "spatial_empirical_rank_p": round(float(self.spatial_empirical_rank_p), 6),
            "temporal_aggregate_p_value": round(float(self.temporal_aggregate_p_value), 6),
            "temporal_null_pass_rate": round(float(self.temporal_null_pass_rate), 4),
            "spatial_placebos": [r.to_dict() for r in self.spatial_records],
            "temporal_placebos": [r.to_dict() for r in self.temporal_records],
        }


def run_placebo_suite(
    df: pd.DataFrame,
    treated_markets: List[str],
    control_markets: List[str],
    intervention_day: int = 121,
    temporal_placebo_day: int = 75,
    treated_lift_pct: float = 0.0,
    alpha_null_threshold: float = 0.10,
    n_simulations: int = 1000,
    seed: int = 42,
) -> PlaceboSuiteResult:
    """Run spatial (untouched controls) and temporal (pre-period Day 75) placebo tests."""
    # 1. Spatial Placebos: treat each control market as a fake target at intervention_day
    spatial_records: List[SpatialPlaceboRecord] = []
    for idx, placebo_mkt in enumerate(control_markets):
        donor_pool = [m for m in control_markets if m != placebo_mkt]
        res = fit_bayesian_sts_counterfactual(
            df=df,
            target_col=placebo_mkt,
            control_cols=donor_pool,
            intervention_day=intervention_day,
            n_simulations=n_simulations,
            seed=seed + idx + 1,
        )
        spatial_records.append(
            SpatialPlaceboRecord(
                market=placebo_mkt,
                cumulative_lift_abs=res.cumulative_lift_abs,
                cumulative_lift_pct=res.cumulative_lift_pct,
                tail_p_value=res.tail_p_value,
                pre_r2=res.pre_r2,
                passed_null=res.tail_p_value > alpha_null_threshold,
            )
        )

    spatial_pvals = np.array([r.tail_p_value for r in spatial_records], dtype=float)
    spatial_lifts = np.array([r.cumulative_lift_pct for r in spatial_records], dtype=float)
    spatial_null_pass_rate = float(np.mean([r.passed_null for r in spatial_records]))
    spatial_median_p = float(np.median(spatial_pvals))
    spatial_mean_lift = float(np.mean(spatial_lifts))
    spatial_std_lift = float(np.std(spatial_lifts, ddof=1)) if len(spatial_lifts) > 1 else 0.0

    # Permutation-style spatial rank p-value vs observed treated aggregate lift
    n_extreme = int(np.sum(np.abs(spatial_lifts) >= abs(treated_lift_pct)))
    spatial_empirical_rank_p = float((n_extreme + 1.0) / (len(spatial_lifts) + 1.0))

    # 2. Temporal Placebos: restrict to pre-period (Days 1..intervention_day-1), fake launch at Day 75
    pre_only_df = df.iloc[: intervention_day - 1].reset_index(drop=True)
    temporal_records: List[TemporalPlaceboRecord] = []

    # Aggregate treated temporal placebo
    agg_temp = fit_bayesian_sts_counterfactual(
        df=pre_only_df,
        target_col=None,
        treated_cols=treated_markets,
        target_label="Aggregate_Treated",
        control_cols=control_markets,
        intervention_day=temporal_placebo_day,
        n_simulations=n_simulations,
        seed=seed + 100,
    )
    temporal_records.append(
        TemporalPlaceboRecord(
            target_name="Aggregate_Treated",
            placebo_day=temporal_placebo_day,
            placebo_date=agg_temp.intervention_date,
            cumulative_lift_abs=agg_temp.cumulative_lift_abs,
            cumulative_lift_pct=agg_temp.cumulative_lift_pct,
            tail_p_value=agg_temp.tail_p_value,
            pre_r2=agg_temp.pre_r2,
            passed_null=agg_temp.tail_p_value > alpha_null_threshold,
        )
    )

    # Individual treated markets temporal placebos
    for idx, mkt in enumerate(treated_markets):
        mkt_temp = fit_bayesian_sts_counterfactual(
            df=pre_only_df,
            target_col=mkt,
            control_cols=control_markets,
            intervention_day=temporal_placebo_day,
            n_simulations=n_simulations,
            seed=seed + 200 + idx,
        )
        temporal_records.append(
            TemporalPlaceboRecord(
                target_name=mkt,
                placebo_day=temporal_placebo_day,
                placebo_date=mkt_temp.intervention_date,
                cumulative_lift_abs=mkt_temp.cumulative_lift_abs,
                cumulative_lift_pct=mkt_temp.cumulative_lift_pct,
                tail_p_value=mkt_temp.tail_p_value,
                pre_r2=mkt_temp.pre_r2,
                passed_null=mkt_temp.tail_p_value > alpha_null_threshold,
            )
        )

    temporal_null_pass_rate = float(np.mean([r.passed_null for r in temporal_records]))

    return PlaceboSuiteResult(
        spatial_records=spatial_records,
        temporal_records=temporal_records,
        spatial_null_pass_rate=spatial_null_pass_rate,
        spatial_median_p_value=spatial_median_p,
        spatial_mean_lift_pct=spatial_mean_lift,
        spatial_std_lift_pct=spatial_std_lift,
        spatial_empirical_rank_p=spatial_empirical_rank_p,
        temporal_aggregate_p_value=agg_temp.tail_p_value,
        temporal_null_pass_rate=temporal_null_pass_rate,
    )
