# 🌡️ Temperature Forecasting — Feature Engineering & Time Series with Prophet

End-to-end time series forecasting pipeline on **10 years of daily minimum temperature records** from Melbourne, Australia — comparing a baseline Prophet model against a feature-enriched version to quantify the impact of systematic feature engineering.

---

## 🎯 What This Project Does

> *"How much does structured feature engineering actually improve a time series forecast — and which temporal signals matter most?"*

Builds two forecasting models: one using raw dates, one augmented with 15 engineered features — then evaluates both on a held-out year of data to measure the improvement.

---

## 🔬 Pipeline

**1. Data Quality & Cleaning**
- Detected and removed corrupt rows (bad data at row 3652)
- Identified non-numeric temperature values (question marks) and cleaned them via lambda transform
- Validated date parsing and column types across the full 10-year span

**2. Feature Engineering — 6 Techniques**

| Technique | Features Created |
|---|---|
| Date decomposition | `year`, `month`, `day`, `weekday` |
| Time-based | `hour`, `minute`, `second` |
| Lag features | `lag_1`, `lag_2`, `lag_3` |
| Rolling window | `rolling_mean`, `rolling_std` (7-day) |
| Expanding window | `expanding_mean`, `expanding_std` |
| Domain-specific | `weekend` flag |

ACF and PACF plots used to validate lag significance before inclusion.

**3. Model A — Prophet Baseline**
- Trained on raw date + temperature only
- No external regressors

**4. Model B — Prophet + Feature Regressors**
- All 15 engineered features added as custom regressors
- Tuned seasonality: additive mode, yearly + weekly components enabled
- `changepoint_prior_scale=0.01`, `holidays_prior_scale=0.05`

**5. Evaluation**
- Train: 1981–1988 | Test: 1989–1990
- Metrics: MAE, MSE, RMSE on held-out test set
- Forecast components plotted (trend, weekly, yearly seasonality)

---

## 💡 Key Finding

> Adding lag features, rolling statistics, and date decomposition to Prophet significantly reduces forecast error — lag features alone capture short-term autocorrelation that Prophet's built-in seasonality misses.

---

## 🛠️ Tech Stack

`Python` · `pandas` · `NumPy` · `Prophet` · `statsmodels` · `scikit-learn` · `Matplotlib` · `Seaborn` · `Plotly`

---

## 📁 Key Files

| File | Description |
|---|---|
| `temperature-forecasting-prophet.ipynb` | Full pipeline — EDA, feature engineering, both models, evaluation |
| `daily-minimum-temperatures-in-me.csv` | Daily minimum temps, Melbourne 1981–1990 |

> Dataset source: [Kaggle — Daily Minimum Temperatures in Melbourne](https://www.kaggle.com/datasets/paulbrabban/daily-minimum-temperatures-in-melbourne)

---

## 📊 Scale

| Metric | Value |
|---|---|
| Dataset | 3,650 daily records · 10 years (1981–1990) |
| Train / Test split | 1981–1988 / 1989–1990 |
| Engineered features | 15 across 6 techniques |
| Models compared | Prophet baseline vs. Prophet + regressors |
