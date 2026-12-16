# Bayesian Structural Time-Series Geo-Lift Counterfactual Engine

**Live Streamlit App:** [https://pritampalit-official-bayesian-sts-geo-lift-engine-app-behwcy.streamlit.app/](https://pritampalit-official-bayesian-sts-geo-lift-engine-app-behwcy.streamlit.app/)

A Bayesian Structural Time-Series (BSTS) and Regularized Synthetic Control engine (`geoliftkit`) for measuring regional campaign counterfactual lift, pointwise & cumulative posterior intervals, and automated spatial/temporal placebo falsification.

![Counterfactual 3-Panel Causal Impact](images/causal_impact_3panel.png)

## Architecture & Methodology

1. **Deterministic Geo-Market Panel (`geoliftkit/data_loader.py`)**:
   - Auto-loads wide or long CSV market time-series from `data/raw/` when present; otherwise deterministically generates **180 daily observations** (`seed=42`, `2025-07-01` to `2025-12-27`) across **24 untouched Control markets** (`CTRL_01`–`CTRL_24`) and **3 Treated intervention markets** (`BLR_Metro`, `MUM_Metro`, `HYD_Metro`).
   - Campaign intervention launches on **Day 121 (`2025-10-29`)** for 60 post-intervention days (`Days 121–180`), with shared macro trends, AR(1) demand shocks, weekday seasonality, and a planted aggregate lift of `+11.518%`.
2. **Bayesian State-Space Synthetic Control (`geoliftkit/counterfactual.py`)**:
   - Fits a **5-block contiguous out-of-fold `BayesianRidge`** synthetic control predictor strictly on the pre-intervention window (`Days 1–120`) to eliminate in-sample overfitting and capture weight posterior covariance.
   - Fits a **`statsmodels` `UnobservedComponents`** state-space model (`local level + 7-day seasonal + AR(1) + synthetic control exog`) via Kalman filter MLE, then draws **2,000 joint posterior predictive counterfactual trajectories** combining Kalman state innovations and `BayesianRidge` weight posterior uncertainty.
3. **Spatial & Temporal Placebo Falsification Suite (`geoliftkit/placebo.py`)**:
   - **Spatial Placebos**: Sequentially treats each of the 24 control markets as a fake intervention target at Day 121 (donor pool = remaining 23 controls).
   - **Temporal Placebos**: Restricts strictly to pre-period data (`Days 1–120`) and tests a fake launch at **Day 75 (`2025-09-13`)** across `Aggregate_Treated`, `BLR_Metro`, `MUM_Metro`, and `HYD_Metro`.

![Spatial & Temporal Placebo Falsification](images/placebo_falsification.png)

## Verified Readout (`assets/readout_snapshot.json`)

| Target / Diagnostic | Cumulative Lift (%) | Cumulative Lift ($) | 95% Prediction Interval ($) | Posterior Tail p-Value | Pre-Period R² / MAPE |
|---|---:|---:|---:|---:|---:|
| **Aggregate_Treated** | **+11.20%** (`11.1969%`) | **+$3,462,291.09** | `[$3,294,816.26, $3,623,888.95]` | `0.001000` | `0.9858` / `0.73%` |
| `BLR_Metro` | +12.08% (`12.0808%`) | +$1,299,582.44 | `[$1,232,531.05, $1,368,025.16]` | `0.001000` | `0.9696` / `1.05%` |
| `MUM_Metro` | +10.62% (`10.6186%`) | +$1,277,750.28 | `[$1,195,296.52, $1,359,346.31]` | `0.001000` | `0.9677` / `1.09%` |
| `HYD_Metro` | +10.91% (`10.9086%`) | +$886,800.18 | `[$828,777.50, $944,590.03]` | `0.001000` | `0.9724` / `1.00%` |

### Placebo Falsification Calibration

- **Spatial Placebos (24 Control Markets)**: `79.2%` null pass rate (`p > 0.10`), median spatial `p = 0.433566`, mean placebo lift `-0.0333%` (SD `0.9562%`), empirical spatial rank `p = 0.0400`.
- **Temporal Placebos (Fake Day 75 Launch, `2025-09-13`)**: `100.0%` null pass rate (`p > 0.10`):
  - `Aggregate_Treated`: `p = 0.855145` (`-0.0863%`)
  - `BLR_Metro`: `p = 0.669331` (`-0.4740%`)
  - `MUM_Metro`: `p = 0.891109` (`-0.0532%`)
  - `HYD_Metro`: `p = 0.561439` (`+0.2857%`)

## Quickstart

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt

# Run full counterfactual + placebo pipeline (exports snapshot & charts)
.\.venv\Scripts\python.exe -m geoliftkit.pipeline

# Run pytest verification suite (6/6 passing)
.\.venv\Scripts\pytest.exe -v

# Launch interactive Streamlit Geo-Lift UI
.\.venv\Scripts\streamlit.exe run app.py
```

## Project Structure

- `geoliftkit/data_loader.py` — Auto CSV loader (`data/raw/`) + deterministic 180-day 27-market DGP (`seed=42`).
- `geoliftkit/counterfactual.py` — 5-block OOF `BayesianRidge` + `UnobservedComponents` counterfactual inference engine.
- `geoliftkit/placebo.py` — Spatial (24 controls) and Temporal (Day 75) placebo falsification suite.
- `geoliftkit/plots.py` — 3-panel CausalImpact and Placebo Calibration charts (`text.parse_math=False`).
- `geoliftkit/pipeline.py` — End-to-end CLI pipeline producing `assets/readout_snapshot.json` and `images/*.png`.
- `app.py` — Interactive Streamlit Geo-Lift dashboard.
- `tests/test_bayesian_geolift.py` — 6 automated verification tests (`pytest.ini` sets `pythonpath = .`).
