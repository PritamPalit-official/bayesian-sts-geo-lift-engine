"""Pytest verification suite for Bayesian STS Geo-Lift Counterfactual Engine."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from geoliftkit.counterfactual import fit_bayesian_sts_counterfactual
from geoliftkit.data_loader import (
    CONTROL_MARKETS,
    TREATED_MARKETS,
    generate_synthetic_geo_data,
    load_market_data,
)
from geoliftkit.pipeline import run_pipeline
from geoliftkit.placebo import run_placebo_suite


def test_deterministic_geo_data_generation():
    ds1 = generate_synthetic_geo_data(seed=42)
    ds2 = generate_synthetic_geo_data(seed=42)

    assert len(ds1.df) == 180
    assert str(ds1.df["date"].iloc[0].date()) == "2025-07-01"
    assert str(ds1.df["date"].iloc[-1].date()) == "2025-12-27"
    assert ds1.intervention_day == 121
    assert ds1.intervention_date == "2025-10-29"
    assert len(ds1.control_markets) == 24
    assert ds1.treated_markets == TREATED_MARKETS
    assert ds1.control_markets == CONTROL_MARKETS
    assert ds1.df.equals(ds2.df)
    assert 10.0 <= ds1.true_planted_lift["Aggregate"] <= 13.0


def test_auto_loader_fallback_and_csv(tmp_path: Path):
    # Empty directory falls back to deterministic DGP
    ds_fallback = load_market_data(raw_dir=tmp_path, seed=42)
    assert ds_fallback.source == "deterministic_synthetic_seed_42"
    assert len(ds_fallback.df) == 180

    # Presence of CSV in raw_dir triggers CSV auto-loading
    csv_path = tmp_path / "custom_markets.csv"
    ds_fallback.df.to_csv(csv_path, index=False)
    ds_loaded = load_market_data(raw_dir=tmp_path)
    assert str(csv_path) == ds_loaded.source
    assert len(ds_loaded.df) == 180
    assert ds_loaded.treated_markets == TREATED_MARKETS
    assert len(ds_loaded.control_markets) == 24


def test_counterfactual_recovers_planted_lift_and_intervals():
    ds = generate_synthetic_geo_data(seed=42)
    res = fit_bayesian_sts_counterfactual(
        df=ds.df,
        target_col=None,
        treated_cols=ds.treated_markets,
        target_label="Aggregate_Treated",
        control_cols=ds.control_markets,
        intervention_day=ds.intervention_day,
        n_simulations=1500,
        seed=42,
    )

    # Strong pre-period synthetic control fit
    assert res.pre_r2 >= 0.85
    assert res.pre_mape <= 3.5

    # Recovers ~+11.5% planted lift accurately
    assert 9.5 <= res.cumulative_lift_pct <= 13.5
    assert res.cumulative_lift_ci_lower < res.cumulative_lift_abs < res.cumulative_lift_ci_upper
    assert res.cumulative_lift_ci_lower > 0.0
    assert res.tail_p_value < 0.01
    assert res.posterior_prob_positive > 0.99
    assert np.allclose(res.cumulative_lift[:120], 0.0)


def test_individual_treated_markets_positive_lift():
    ds = generate_synthetic_geo_data(seed=42)
    for idx, mkt in enumerate(ds.treated_markets):
        res = fit_bayesian_sts_counterfactual(
            df=ds.df,
            target_col=mkt,
            control_cols=ds.control_markets,
            intervention_day=ds.intervention_day,
            n_simulations=1000,
            seed=100 + idx,
        )
        assert res.pre_r2 >= 0.80
        assert res.cumulative_lift_pct > 7.0
        assert res.tail_p_value < 0.05


def test_spatial_and_temporal_placebo_calibration():
    ds = generate_synthetic_geo_data(seed=42)
    agg = fit_bayesian_sts_counterfactual(
        df=ds.df,
        target_col=None,
        treated_cols=ds.treated_markets,
        target_label="Aggregate_Treated",
        control_cols=ds.control_markets,
        intervention_day=ds.intervention_day,
        n_simulations=1000,
        seed=42,
    )
    placebo = run_placebo_suite(
        df=ds.df,
        treated_markets=ds.treated_markets,
        control_markets=ds.control_markets,
        intervention_day=ds.intervention_day,
        temporal_placebo_day=75,
        treated_lift_pct=agg.cumulative_lift_pct,
        alpha_null_threshold=0.10,
        n_simulations=800,
        seed=42,
    )

    assert len(placebo.spatial_records) == 24
    # Well-calibrated false-positive control: majority (>75%) of spatial placebos have p > 0.10
    assert placebo.spatial_null_pass_rate >= 0.75
    assert placebo.spatial_median_p_value > 0.10
    assert placebo.spatial_empirical_rank_p < 0.05

    # Temporal placebo at Day 75 must not trigger a false alarm
    assert placebo.temporal_aggregate_p_value > 0.10
    assert placebo.temporal_null_pass_rate >= 0.75


def test_end_to_end_pipeline_artifacts(tmp_path: Path):
    snapshot = run_pipeline(
        project_root=tmp_path,
        seed=42,
        n_simulations=800,
        placebo_simulations=500,
    )
    assert (tmp_path / "assets" / "readout_snapshot.json").exists()
    assert (tmp_path / "images" / "causal_impact_3panel.png").exists()
    assert (tmp_path / "images" / "placebo_falsification.png").exists()

    loaded = json.loads((tmp_path / "assets" / "readout_snapshot.json").read_text(encoding="utf-8"))
    assert loaded["dataset"]["n_days"] == 180
    assert loaded["dataset"]["n_control_markets"] == 24
    assert loaded["dataset"]["n_treated_markets"] == 3
    assert loaded["aggregate_impact"]["tail_p_value"] < 0.01
    assert loaded["placebo_falsification"]["temporal_aggregate_p_value"] > 0.10
    assert snapshot["aggregate_impact"]["cumulative_lift_pct"] == loaded["aggregate_impact"]["cumulative_lift_pct"]
