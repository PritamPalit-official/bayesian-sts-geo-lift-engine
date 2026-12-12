"""Deterministic geo-market time-series loader and synthetic DGP."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

TREATED_MARKETS: List[str] = ["BLR_Metro", "MUM_Metro", "HYD_Metro"]
CONTROL_MARKETS: List[str] = [f"CTRL_{i:02d}" for i in range(1, 25)]

DEFAULT_START_DATE = "2025-07-01"
DEFAULT_NUM_DAYS = 180
DEFAULT_INTERVENTION_DAY = 121  # 1-indexed (Days 1..120 pre, Days 121..180 post)


@dataclass
class GeoLiftDataset:
    """Container for regional daily market time-series and experiment metadata."""

    df: pd.DataFrame
    treated_markets: List[str]
    control_markets: List[str]
    intervention_day: int
    intervention_date: str
    source: str
    true_planted_lift: Optional[Dict[str, float]] = None

    @property
    def pre_df(self) -> pd.DataFrame:
        return self.df.iloc[: self.intervention_day - 1].copy()

    @property
    def post_df(self) -> pd.DataFrame:
        return self.df.iloc[self.intervention_day - 1 :].copy()

    @property
    def treated_aggregate(self) -> pd.Series:
        return self.df[self.treated_markets].sum(axis=1)


def generate_synthetic_geo_data(
    seed: int = 42,
    n_days: int = DEFAULT_NUM_DAYS,
    intervention_day: int = DEFAULT_INTERVENTION_DAY,
    start_date: str = DEFAULT_START_DATE,
) -> GeoLiftDataset:
    """Deterministically generate 180 daily observations across 24 control and 3 treated markets.

    Includes shared macro trend, AR(1) macro market shocks, weekday seasonality,
    heterogeneous regional baselines, and a planted ~+11.5% cumulative revenue lift
    in the 3 treated markets (BLR_Metro, MUM_Metro, HYD_Metro) starting at Day 121.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start_date, periods=n_days, freq="D")
    t = np.arange(n_days, dtype=float)

    # Shared macro trend + gentle seasonal macro cycle
    macro_trend = 1.0 + 0.0012 * t + 0.045 * np.sin(2.0 * np.pi * t / 90.0)

    # Shared AR(1) macro shocks (e.g., pay-cycle, regional demand, campaign backdrop)
    shock_a = np.zeros(n_days)
    shock_b = np.zeros(n_days)
    for i in range(1, n_days):
        shock_a[i] = 0.65 * shock_a[i - 1] + rng.normal(0.0, 0.022)
        shock_b[i] = 0.55 * shock_b[i - 1] + rng.normal(0.0, 0.018)

    # Realistic weekday seasonality (Mon=0 ... Sun=6; peak Fri-Sun, trough Tue-Wed)
    dow = dates.day_of_week.to_numpy()
    weekday_weights = np.array([-0.03, -0.05, -0.04, 0.01, 0.06, 0.09, 0.05])
    weekday_effect = weekday_weights[dow]

    data: Dict[str, object] = {"date": dates}

    # Generate 24 Control markets
    for idx, mkt in enumerate(CONTROL_MARKETS):
        base_rev = rng.uniform(42_000.0, 115_000.0)
        load_trend = rng.uniform(0.85, 1.15)
        load_a = rng.uniform(0.6, 1.4)
        load_b = rng.uniform(0.5, 1.3)
        load_dow = rng.uniform(0.85, 1.20)

        # Idiosyncratic AR(1) noise (~1.6% daily CV)
        eps = np.zeros(n_days)
        for i in range(n_days):
            prev = eps[i - 1] if i > 0 else 0.0
            eps[i] = 0.25 * prev + rng.normal(0.0, 0.016)

        latent_idx = (
            load_trend * macro_trend
            + load_a * shock_a
            + load_b * shock_b
            + load_dow * weekday_effect
            + eps
        )
        series = np.maximum(base_rev * latent_idx, 1_000.0)
        data[mkt] = np.round(series, 2)

    # Generate 3 Treated markets from the same latent macro ecosystem + planted post-Day-121 lift
    treated_configs = {
        "BLR_Metro": {"base": 148_000.0, "target_lift": 0.122, "load_a": 1.15, "load_b": 0.90},
        "MUM_Metro": {"base": 165_000.0, "target_lift": 0.113, "load_a": 1.00, "load_b": 1.10},
        "HYD_Metro": {"base": 112_000.0, "target_lift": 0.109, "load_a": 0.90, "load_b": 1.00},
    }

    post_idx = np.arange(n_days) >= (intervention_day - 1)
    days_since_launch = np.maximum(np.arange(n_days) - (intervention_day - 1), 0)
    # Smooth campaign adoption ramp over first 5 days, stabilizing around 1.03x steady multiplier
    ramp = 1.0 - 0.35 * np.exp(-days_since_launch / 2.5)
    ramp_norm = ramp / ramp[post_idx].mean()

    planted_cf_total = 0.0
    planted_actual_total = 0.0
    true_lift_pct: Dict[str, float] = {}

    for mkt in TREATED_MARKETS:
        cfg = treated_configs[mkt]
        eps = np.zeros(n_days)
        for i in range(n_days):
            prev = eps[i - 1] if i > 0 else 0.0
            eps[i] = 0.20 * prev + rng.normal(0.0, 0.012)

        counterfactual = cfg["base"] * (
            1.02 * macro_trend
            + cfg["load_a"] * shock_a
            + cfg["load_b"] * shock_b
            + 1.02 * weekday_effect
            + eps
        )
        counterfactual = np.maximum(counterfactual, 1_000.0)

        lift_multiplier = np.where(post_idx, 1.0 + cfg["target_lift"] * ramp_norm, 1.0)
        observed = counterfactual * lift_multiplier

        data[mkt] = np.round(observed, 2)

        cf_post_sum = float(counterfactual[post_idx].sum())
        act_post_sum = float(observed[post_idx].sum())
        planted_cf_total += cf_post_sum
        planted_actual_total += act_post_sum
        true_lift_pct[mkt] = round((act_post_sum - cf_post_sum) / cf_post_sum * 100.0, 3)

    true_lift_pct["Aggregate"] = round(
        (planted_actual_total - planted_cf_total) / planted_cf_total * 100.0, 3
    )

    df = pd.DataFrame(data)
    intervention_date = str(dates[intervention_day - 1].date())

    return GeoLiftDataset(
        df=df,
        treated_markets=list(TREATED_MARKETS),
        control_markets=list(CONTROL_MARKETS),
        intervention_day=intervention_day,
        intervention_date=intervention_date,
        source="deterministic_synthetic_seed_42",
        true_planted_lift=true_lift_pct,
    )


def _load_csv_dataset(
    csv_path: Path,
    intervention_day: int = DEFAULT_INTERVENTION_DAY,
) -> GeoLiftDataset:
    """Load market time-series CSV from data/raw/ in wide or long format."""
    raw = pd.read_csv(csv_path)
    if "date" not in raw.columns:
        raise ValueError(f"CSV {csv_path} must contain a 'date' column.")

    raw["date"] = pd.to_datetime(raw["date"])

    if {"market", "revenue"}.issubset(raw.columns):
        # Long format: pivot to wide
        if "is_treated" in raw.columns:
            treated = sorted(raw.loc[raw["is_treated"].astype(bool), "market"].unique().tolist())
            controls = sorted(raw.loc[~raw["is_treated"].astype(bool), "market"].unique().tolist())
        else:
            treated = [m for m in TREATED_MARKETS if m in raw["market"].unique()]
            controls = sorted([m for m in raw["market"].unique() if m not in treated])
        wide = raw.pivot(index="date", columns="market", values="revenue").sort_index().reset_index()
    else:
        wide = raw.sort_values("date").reset_index(drop=True)
        market_cols = [c for c in wide.columns if c != "date"]
        treated = [m for m in TREATED_MARKETS if m in market_cols]
        if not treated:
            treated = [c for c in market_cols if c.startswith("TREATED_")]
        controls = [c for c in market_cols if c not in treated]

    if not treated or len(controls) < 2:
        raise ValueError(
            f"CSV {csv_path} must include at least 1 treated market and >=2 control markets."
        )

    intervention_date = str(wide["date"].iloc[intervention_day - 1].date())
    return GeoLiftDataset(
        df=wide,
        treated_markets=treated,
        control_markets=controls,
        intervention_day=intervention_day,
        intervention_date=intervention_date,
        source=str(csv_path),
        true_planted_lift=None,
    )


def load_market_data(
    raw_dir: Optional[Path] = None,
    seed: int = 42,
    intervention_day: int = DEFAULT_INTERVENTION_DAY,
) -> GeoLiftDataset:
    """Auto-load CSV from data/raw/ if present, otherwise generate deterministic geo-lift data."""
    if raw_dir is None:
        raw_dir = Path(__file__).resolve().parent.parent / "data" / "raw"

    if raw_dir.exists():
        csv_files = sorted(raw_dir.glob("*.csv"))
        if csv_files:
            return _load_csv_dataset(csv_files[0], intervention_day=intervention_day)

    return generate_synthetic_geo_data(seed=seed, intervention_day=intervention_day)
