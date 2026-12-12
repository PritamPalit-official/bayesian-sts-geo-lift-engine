"""Bayesian Structural Time-Series (State-Space + Regularized Synthetic Control) engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import BayesianRidge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.structural import UnobservedComponents


@dataclass
class CounterfactualResult:
    """Complete counterfactual estimation and posterior inference output."""

    target_name: str
    dates: List[str]
    intervention_day: int
    intervention_date: str
    actual: np.ndarray
    counterfactual_mean: np.ndarray
    counterfactual_lower: np.ndarray
    counterfactual_upper: np.ndarray
    pointwise_lift: np.ndarray
    pointwise_lower: np.ndarray
    pointwise_upper: np.ndarray
    cumulative_lift: np.ndarray
    cumulative_lower: np.ndarray
    cumulative_upper: np.ndarray
    post_actual_total: float
    post_counterfactual_total: float
    cumulative_lift_abs: float
    cumulative_lift_ci_lower: float
    cumulative_lift_ci_upper: float
    cumulative_lift_pct: float
    cumulative_lift_pct_lower: float
    cumulative_lift_pct_upper: float
    avg_daily_lift_abs: float
    tail_p_value: float
    posterior_prob_positive: float
    pre_r2: float
    pre_mape: float
    pre_rmse: float
    ridge_alpha: float
    top_control_weights: Dict[str, float] = field(default_factory=dict)

    def to_summary_dict(self) -> Dict[str, object]:
        """Serialize scalar inference summary for JSON snapshots and UI display."""
        return {
            "target_name": self.target_name,
            "intervention_day": int(self.intervention_day),
            "intervention_date": self.intervention_date,
            "post_actual_total": round(float(self.post_actual_total), 2),
            "post_counterfactual_total": round(float(self.post_counterfactual_total), 2),
            "cumulative_lift_abs": round(float(self.cumulative_lift_abs), 2),
            "cumulative_lift_ci_lower": round(float(self.cumulative_lift_ci_lower), 2),
            "cumulative_lift_ci_upper": round(float(self.cumulative_lift_ci_upper), 2),
            "cumulative_lift_pct": round(float(self.cumulative_lift_pct), 4),
            "cumulative_lift_pct_lower": round(float(self.cumulative_lift_pct_lower), 4),
            "cumulative_lift_pct_upper": round(float(self.cumulative_lift_pct_upper), 4),
            "avg_daily_lift_abs": round(float(self.avg_daily_lift_abs), 2),
            "tail_p_value": round(float(self.tail_p_value), 6),
            "posterior_prob_positive": round(float(self.posterior_prob_positive), 6),
            "pre_r2": round(float(self.pre_r2), 4),
            "pre_mape": round(float(self.pre_mape), 4),
            "pre_rmse": round(float(self.pre_rmse), 2),
            "ridge_alpha": round(float(self.ridge_alpha), 4),
            "top_control_weights": {
                k: round(float(v), 4) for k, v in self.top_control_weights.items()
            },
        }


def _build_synthetic_control_exog(
    y_pre: np.ndarray,
    X_pre: np.ndarray,
    X_post: np.ndarray,
    control_names: List[str],
    n_simulations: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, Dict[str, float]]:
    """Fit BayesianRidge on standardized pre-period controls and draw posterior control paths."""
    # Compute contiguous 5-block out-of-fold synthetic control predictions in pre-period
    # so the state-space model calibrates its variance on true out-of-sample tracking error.
    n_splits = min(5, max(2, len(y_pre) // 15))
    kf = KFold(n_splits=n_splits, shuffle=False)
    synth_pre_oof = np.zeros_like(y_pre, dtype=float)
    for train_idx, val_idx in kf.split(X_pre):
        fold_scaler = StandardScaler()
        X_tr_s = fold_scaler.fit_transform(X_pre[train_idx])
        X_va_s = fold_scaler.transform(X_pre[val_idx])
        fold_bridge = BayesianRidge(fit_intercept=True, compute_score=False)
        fold_bridge.fit(X_tr_s, y_pre[train_idx])
        synth_pre_oof[val_idx] = fold_bridge.predict(X_va_s)

    scaler = StandardScaler()
    X_pre_s = scaler.fit_transform(X_pre)
    X_post_s = scaler.transform(X_post)

    # Full pre-period BayesianRidge for post-period counterfactual & weight posterior
    bridge = BayesianRidge(fit_intercept=True, compute_score=False)
    bridge.fit(X_pre_s, y_pre)

    synth_pre = synth_pre_oof
    synth_post = bridge.predict(X_post_s)

    # Posterior covariance of weights: draw n_simulations synthetic control trajectories
    # Note: bridge.sigma_ is posterior covariance of coef_ (p x p)
    w_samples = rng.multivariate_normal(
        mean=bridge.coef_, cov=bridge.sigma_, size=n_simulations
    )  # (n_simulations, p)
    # Deviation around posterior mean prediction in post-period: shape (n_post, n_simulations)
    synth_post_delta = X_post_s @ (w_samples - bridge.coef_).T

    # Effective L2 regularization ratio alpha / lambda
    eff_alpha = float(bridge.lambda_ / max(bridge.alpha_, 1e-9))

    # Extract top-5 normalized absolute donor weights for diagnostics
    abs_coefs = np.abs(bridge.coef_)
    denom = float(abs_coefs.sum()) if abs_coefs.sum() > 0 else 1.0
    norm_weights = bridge.coef_ / denom
    order = np.argsort(abs_coefs)[::-1][:5]
    top_weights = {control_names[i]: float(norm_weights[i]) for i in order}

    return synth_pre, synth_post, synth_post_delta, eff_alpha, top_weights


def fit_bayesian_sts_counterfactual(
    df: pd.DataFrame,
    target_col: Optional[str],
    control_cols: List[str],
    intervention_day: int = 121,
    treated_cols: Optional[List[str]] = None,
    target_label: Optional[str] = None,
    n_simulations: int = 2000,
    seed: int = 42,
) -> CounterfactualResult:
    """Fit a State-Space Structural Time-Series + Ridge Synthetic Control counterfactual model.

    Uses strictly pre-intervention data (Days 1..intervention_day-1) to estimate:
      1. Regularized RidgeCV synthetic control composite across control markets.
      2. statsmodels UnobservedComponents (local level + 7-day seasonal + exog).
    Generates out-of-sample Kalman forecasts and Monte Carlo state-space posterior
    trajectories for Days intervention_day..T to compute pointwise lift, cumulative lift,
    95% prediction intervals, and empirical two-sided tail-area posterior p-values.
    """
    split_idx = intervention_day - 1
    if split_idx < 14 or split_idx >= len(df):
        raise ValueError(
            f"intervention_day={intervention_day} must leave >=14 pre-days and >=1 post-day."
        )

    if target_col is not None:
        y = df[target_col].to_numpy(dtype=float)
        name = target_label or target_col
    elif treated_cols:
        y = df[treated_cols].sum(axis=1).to_numpy(dtype=float)
        name = target_label or "Aggregate_Treated"
    else:
        raise ValueError("Either target_col or treated_cols must be provided.")

    X = df[control_cols].to_numpy(dtype=float)
    dates_str = [str(pd.Timestamp(d).date()) for d in df["date"]]

    y_pre, y_post = y[:split_idx], y[split_idx:]
    X_pre, X_post = X[:split_idx], X[split_idx:]
    n_post = len(y_post)

    rng = np.random.default_rng(seed)

    # 1. Bayesian Ridge synthetic control composite + weight posterior draws (strictly pre-period)
    synth_pre, synth_post, synth_post_delta, ridge_alpha, top_weights = _build_synthetic_control_exog(
        y_pre=y_pre,
        X_pre=X_pre,
        X_post=X_post,
        control_names=control_cols,
        n_simulations=n_simulations,
        rng=rng,
    )

    # Scale to ~100 for numerical stability in state-space MLE
    scale = float(np.mean(y_pre)) / 100.0
    if scale <= 0:
        scale = 1.0

    y_pre_norm = y_pre / scale
    exog_pre_norm = (synth_pre / scale).reshape(-1, 1)
    exog_post_norm = (synth_post / scale).reshape(-1, 1)

    # 2. Fit State-Space Structural Time Series (local level + 7-day seasonal + AR(1) + exog)
    sts_model = UnobservedComponents(
        endog=y_pre_norm,
        level="local level",
        seasonal=7,
        autoregressive=1,
        exog=exog_pre_norm,
    )
    sts_res = sts_model.fit(disp=False, maxiter=500)

    # Pre-period fitted values and diagnostics (skipping initial 7-day diffuse seasonal burn-in)
    burn = min(7, split_idx - 1)
    pre_pred_result = sts_res.get_prediction(start=0, end=split_idx - 1)
    pre_mean = np.asarray(pre_pred_result.predicted_mean, dtype=float) * scale
    pre_ci = np.asarray(pre_pred_result.conf_int(alpha=0.05), dtype=float) * scale

    eval_slice = slice(burn, split_idx)
    y_eval = y_pre[eval_slice]
    pred_eval = pre_mean[eval_slice]
    ss_res = float(np.sum((y_eval - pred_eval) ** 2))
    ss_tot = float(np.sum((y_eval - np.mean(y_eval)) ** 2))
    pre_r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    pre_mape = float(np.mean(np.abs(y_eval - pred_eval) / np.maximum(y_eval, 1e-6)) * 100.0)
    pre_rmse = float(np.sqrt(np.mean((y_eval - pred_eval) ** 2)))

    # Replace diffuse Kalman burn-in (days 0..6) with OOF synthetic control +/- 1.96*pre_rmse
    # so plots and pointwise intervals are not distorted by 1e6 diffuse initialization variance.
    pre_mean[:burn] = synth_pre[:burn]
    pre_ci[:burn, 0] = synth_pre[:burn] - 1.96 * pre_rmse
    pre_ci[:burn, 1] = synth_pre[:burn] + 1.96 * pre_rmse

    # 3. Out-of-sample post-period Kalman forecast
    post_fc = sts_res.get_forecast(steps=n_post, exog=exog_post_norm)
    post_mean = np.asarray(post_fc.predicted_mean, dtype=float) * scale

    # 4. Joint posterior predictive trajectories:
    #    State-space Kalman innovations (local level + AR(1) + seasonal + irregular)
    #    PLUS BayesianRidge synthetic-control weight posterior uncertainty scaled by beta_exog
    sim_norm = sts_res.simulate(
        nsimulations=n_post,
        repetitions=n_simulations,
        anchor="end",
        exog=exog_post_norm,
        rng=rng,
    )
    # sim_norm may have shape (n_post, 1, n_simulations) or (n_post, n_simulations)
    beta_exog = float(sts_res.params[-1]) if len(sts_res.params) > 0 else 1.0
    sim_paths = np.asarray(sim_norm, dtype=float).reshape(n_post, n_simulations) * scale
    sim_paths = sim_paths + beta_exog * synth_post_delta

    # Pointwise & cumulative trajectories
    cf_mean = np.concatenate([pre_mean, post_mean])
    cf_lower = np.concatenate([pre_ci[:, 0], np.percentile(sim_paths, 2.5, axis=1)])
    cf_upper = np.concatenate([pre_ci[:, 1], np.percentile(sim_paths, 97.5, axis=1)])

    pointwise_lift = y - cf_mean
    pointwise_lower = y - cf_upper
    pointwise_upper = y - cf_lower

    # Cumulative lift starts accumulating at intervention day (0 throughout pre-period)
    post_pointwise = y_post - post_mean
    post_sim_pointwise = y_post[:, np.newaxis] - sim_paths  # shape (n_post, n_simulations)
    post_sim_cum = np.cumsum(post_sim_pointwise, axis=0)    # shape (n_post, n_simulations)

    cum_lift = np.zeros_like(y)
    cum_lower = np.zeros_like(y)
    cum_upper = np.zeros_like(y)

    cum_lift[split_idx:] = np.cumsum(post_pointwise)
    cum_lower[split_idx:] = np.percentile(post_sim_cum, 2.5, axis=1)
    cum_upper[split_idx:] = np.percentile(post_sim_cum, 97.5, axis=1)

    post_actual_total = float(np.sum(y_post))
    post_cf_total = float(np.sum(post_mean))
    cum_lift_abs = float(post_actual_total - post_cf_total)

    final_sim_cum_lift = post_sim_cum[-1, :]
    cum_ci_lower = float(np.percentile(final_sim_cum_lift, 2.5))
    cum_ci_upper = float(np.percentile(final_sim_cum_lift, 97.5))

    cum_lift_pct = (cum_lift_abs / post_cf_total) * 100.0 if post_cf_total > 0 else 0.0
    sim_cf_totals = np.sum(sim_paths, axis=0)
    sim_lift_pcts = (post_actual_total - sim_cf_totals) / np.maximum(sim_cf_totals, 1e-6) * 100.0
    cum_pct_lower = float(np.percentile(sim_lift_pcts, 2.5))
    cum_pct_upper = float(np.percentile(sim_lift_pcts, 97.5))

    # Empirical two-sided tail-area posterior p-value (CausalImpact style)
    n_ge = int(np.sum(sim_cf_totals >= post_actual_total))
    n_le = int(np.sum(sim_cf_totals <= post_actual_total))
    one_sided_p = (min(n_ge, n_le) + 1.0) / (n_simulations + 1.0)
    tail_p_value = float(min(2.0 * one_sided_p, 1.0))
    posterior_prob_positive = float(np.mean(final_sim_cum_lift > 0.0))

    return CounterfactualResult(
        target_name=name,
        dates=dates_str,
        intervention_day=intervention_day,
        intervention_date=dates_str[split_idx],
        actual=y,
        counterfactual_mean=cf_mean,
        counterfactual_lower=cf_lower,
        counterfactual_upper=cf_upper,
        pointwise_lift=pointwise_lift,
        pointwise_lower=pointwise_lower,
        pointwise_upper=pointwise_upper,
        cumulative_lift=cum_lift,
        cumulative_lower=cum_lower,
        cumulative_upper=cum_upper,
        post_actual_total=post_actual_total,
        post_counterfactual_total=post_cf_total,
        cumulative_lift_abs=cum_lift_abs,
        cumulative_lift_ci_lower=cum_ci_lower,
        cumulative_lift_ci_upper=cum_ci_upper,
        cumulative_lift_pct=float(cum_lift_pct),
        cumulative_lift_pct_lower=cum_pct_lower,
        cumulative_lift_pct_upper=cum_pct_upper,
        avg_daily_lift_abs=float(cum_lift_abs / n_post),
        tail_p_value=tail_p_value,
        posterior_prob_positive=posterior_prob_positive,
        pre_r2=pre_r2,
        pre_mape=pre_mape,
        pre_rmse=pre_rmse,
        ridge_alpha=ridge_alpha,
        top_control_weights=top_weights,
    )
