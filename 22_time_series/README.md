# Module 22 — Time Series & Forecasting

**Tier** 2 · **Notebooks** 5 · **Prerequisites** 02, 04, 17

> Demand, vitals and outbreaks over time.

## Notebooks

| # | Notebook | Band | Goal | Dataset | Study | Clinical problem |
|---|----------|------|------|---------|-------|------------------|
| 01.01 | [Moving Averages & Exponential Smoothing](01_smoothing/01_moving_averages_exponential_smoothing.ipynb) | P4 | predict | `admissions` |  | Three years of daily ED attendances |
| 02.01 | [ARIMA Family — ACF/PACF, SARIMAX & VAR](02_arima/01_arima_family_acf_pacf_sarimax_var.ipynb) | P4 | predict | `admissions` |  | Attendances — order selection |
| 03.01 | [Prophet, TBATS & Theta](03_decomposition/01_prophet_tbats_theta.ipynb) | P4 | predict | `admissions` | `taylor2018` | Changepoints (a service redesign), multi-seasonality, benchmarks |
| 04.01 | [Deep Forecasting — DeepAR, N-BEATS, TFT, PatchTST & Foundation Models](04_deep/01_deep_forecasting_deepar_n_beats_tft_patchtst_foundation_models.ipynb) | P4 | predict | `admissions` |  | Probabilistic bed demand |
| 05.01 | [DTW, Matrix Profile & Changepoints](05_analysis/01_dtw_matrix_profile_changepoints.ipynb) | P4 | predict | `vitals` |  | Similar vital trajectories; recurring motifs; the moment deterioration began |

## Priority bands

- **P1** Diagnostics — Does this person have the condition? How sure are we?
- **P2** Treatment — What should we do for this person, and what will happen if we do?
- **P3** Efficacy — Did the intervention work, for whom, and by how much?
- **P4** Health tech — Can the system run safely, at scale, in real time?
- **P5** Military thread — Does it hold under austerity, mass casualty and a hostile clock?

## Conventions

Every notebook has seven parts, in order: hook · explainer (🗣️ plain, 💻 developer, 🔬 technical, once) · by hand on
ten patients or fewer · one block per pre-registered experiment · where it breaks · clinical reading · references.
Every number in the prose is one the code printed. `python scripts/validate.py 22_time_series` gates the module.
