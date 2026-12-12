"""Interactive Streamlit Geo-Lift Counterfactual & Placebo Diagnostics UI."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from geoliftkit.counterfactual import fit_bayesian_sts_counterfactual
from geoliftkit.data_loader import load_market_data
from geoliftkit.placebo import run_placebo_suite
from geoliftkit.plots import plot_causal_impact_3panel, plot_placebo_falsification

st.set_page_config(
    page_title="Bayesian STS Geo-Lift Counterfactual Engine",
    page_icon="📈",
    layout="wide",
)

PROJECT_ROOT = Path(__file__).resolve().parent


@st.cache_data(show_spinner="Fitting Bayesian Structural Time-Series & Placebo Suite...")
def _run_cached_analysis(intervention_day: int, temporal_placebo_day: int, seed: int):
    dataset = load_market_data(
        raw_dir=PROJECT_ROOT / "data" / "raw",
        seed=seed,
        intervention_day=intervention_day,
    )
    agg = fit_bayesian_sts_counterfactual(
        df=dataset.df,
        target_col=None,
        treated_cols=dataset.treated_markets,
        target_label="Aggregate_Treated",
        control_cols=dataset.control_markets,
        intervention_day=intervention_day,
        n_simulations=1500,
        seed=seed,
    )
    per_market = {
        mkt: fit_bayesian_sts_counterfactual(
            df=dataset.df,
            target_col=mkt,
            control_cols=dataset.control_markets,
            intervention_day=intervention_day,
            n_simulations=1500,
            seed=seed + idx + 1,
        )
        for idx, mkt in enumerate(dataset.treated_markets)
    }
    placebo = run_placebo_suite(
        df=dataset.df,
        treated_markets=dataset.treated_markets,
        control_markets=dataset.control_markets,
        intervention_day=intervention_day,
        temporal_placebo_day=temporal_placebo_day,
        treated_lift_pct=agg.cumulative_lift_pct,
        n_simulations=800,
        seed=seed,
    )
    return dataset, agg, per_market, placebo


st.title("Bayesian Structural Time-Series Geo-Lift Counterfactual Engine")
st.caption(
    "State-space synthetic control counterfactual inference with 24 donor control markets, "
    "3 treated metros (BLR_Metro, MUM_Metro, HYD_Metro), and spatial/temporal placebo falsification."
)

with st.sidebar:
    st.header("Experiment Controls")
    intervention_day = st.slider("Intervention Launch Day", min_value=90, max_value=145, value=121)
    temporal_placebo_day = st.slider("Temporal Placebo Day", min_value=45, max_value=85, value=75)
    seed = st.number_input("Deterministic Seed", min_value=1, max_value=9999, value=42, step=1)
    selected_target = st.selectbox(
        "Target Market View",
        options=["Aggregate_Treated", "BLR_Metro", "MUM_Metro", "HYD_Metro"],
    )

dataset, agg_res, market_res, placebo_res = _run_cached_analysis(
    int(intervention_day), int(temporal_placebo_day), int(seed)
)

active_res = agg_res if selected_target == "Aggregate_Treated" else market_res[selected_target]

col1, col2, col3, col4 = st.columns(4)
col1.metric(
    "Cumulative Lift (%)",
    f"{active_res.cumulative_lift_pct:+.2f}%",
    f"[{active_res.cumulative_lift_pct_lower:+.2f}%, {active_res.cumulative_lift_pct_upper:+.2f}%]",
)
col2.metric(
    "Cumulative Revenue Lift",
    f"${active_res.cumulative_lift_abs / 1e6:+.2f}M",
    f"Avg ${active_res.avg_daily_lift_abs / 1e3:+.1f}K / day",
)
col3.metric(
    "Posterior Tail p-Value",
    f"{active_res.tail_p_value:.4f}",
    f"P(lift > 0) = {active_res.posterior_prob_positive * 100:.1f}%",
)
col4.metric(
    "Pre-Period Fit (R² / MAPE)",
    f"{active_res.pre_r2:.3f}",
    f"MAPE {active_res.pre_mape:.2f}%",
)

tab1, tab2, tab3 = st.tabs(
    ["Counterfactual Trajectory", "Placebo Falsification Suite", "Market & Donor Breakdown"]
)

with tab1:
    tmp_impact = PROJECT_ROOT / "images" / f"streamlit_{selected_target}_impact.png"
    plot_causal_impact_3panel(active_res, tmp_impact)
    st.image(str(tmp_impact), use_container_width=True)

    ts_df = pd.DataFrame(
        {
            "date": active_res.dates,
            "actual": active_res.actual,
            "counterfactual": active_res.counterfactual_mean,
            "cf_lower_95": active_res.counterfactual_lower,
            "cf_upper_95": active_res.counterfactual_upper,
            "pointwise_lift": active_res.pointwise_lift,
            "cumulative_lift": active_res.cumulative_lift,
        }
    )
    st.dataframe(ts_df.tail(15), use_container_width=True)

with tab2:
    pcol1, pcol2, pcol3 = st.columns(3)
    pcol1.metric(
        "Spatial Placebo Pass Rate (p > 0.10)",
        f"{placebo_res.spatial_null_pass_rate * 100:.1f}%",
        f"{sum(r.passed_null for r in placebo_res.spatial_records)}/{len(placebo_res.spatial_records)} controls",
    )
    pcol2.metric(
        "Temporal Placebo (Aggregate Day 75)",
        f"p = {placebo_res.temporal_aggregate_p_value:.4f}",
        "PASS (Null)" if placebo_res.temporal_aggregate_p_value > 0.10 else "FLAG",
    )
    pcol3.metric(
        "Spatial Empirical Rank p-Value",
        f"{placebo_res.spatial_empirical_rank_p:.4f}",
        f"Median spatial p = {placebo_res.spatial_median_p_value:.3f}",
    )

    tmp_placebo = PROJECT_ROOT / "images" / "streamlit_placebo.png"
    plot_placebo_falsification(agg_res, placebo_res, tmp_placebo)
    st.image(str(tmp_placebo), use_container_width=True)

    st.subheader("Temporal Placebo Table")
    st.dataframe(
        pd.DataFrame([r.to_dict() for r in placebo_res.temporal_records]),
        use_container_width=True,
    )
    st.subheader("Spatial Placebo Table (24 Control Markets)")
    st.dataframe(
        pd.DataFrame([r.to_dict() for r in placebo_res.spatial_records]),
        use_container_width=True,
    )

with tab3:
    st.subheader("Per-Market Treated Summary")
    mkt_rows = [agg_res.to_summary_dict()] + [
        market_res[m].to_summary_dict() for m in dataset.treated_markets
    ]
    st.dataframe(
        pd.DataFrame(mkt_rows)[
            [
                "target_name",
                "cumulative_lift_pct",
                "cumulative_lift_abs",
                "cumulative_lift_ci_lower",
                "cumulative_lift_ci_upper",
                "tail_p_value",
                "pre_r2",
                "pre_mape",
            ]
        ],
        use_container_width=True,
    )
    st.subheader(f"Top Ridge Synthetic Control Weights ({selected_target})")
    weights_df = pd.DataFrame(
        list(active_res.top_control_weights.items()), columns=["Control Market", "Normalized Weight"]
    )
    st.bar_chart(weights_df.set_index("Control Market"))

    snapshot_file = PROJECT_ROOT / "assets" / "readout_snapshot.json"
    if snapshot_file.exists():
        st.download_button(
            "Download Readout Snapshot JSON",
            data=snapshot_file.read_text(encoding="utf-8"),
            file_name="readout_snapshot.json",
            mime="application/json",
        )
