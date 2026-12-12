"""Bayesian Structural Time-Series & Geo-Lift Counterfactual Engine."""

from geoliftkit.data_loader import (
    CONTROL_MARKETS,
    TREATED_MARKETS,
    GeoLiftDataset,
    load_market_data,
)
from geoliftkit.counterfactual import (
    CounterfactualResult,
    fit_bayesian_sts_counterfactual,
)
from geoliftkit.placebo import (
    PlaceboSuiteResult,
    run_placebo_suite,
)

__all__ = [
    "CONTROL_MARKETS",
    "TREATED_MARKETS",
    "GeoLiftDataset",
    "load_market_data",
    "CounterfactualResult",
    "fit_bayesian_sts_counterfactual",
    "PlaceboSuiteResult",
    "run_placebo_suite",
]
