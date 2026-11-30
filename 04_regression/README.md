# Module 04 — Regression

**Tier** 1 · **Notebooks** 9 · **Prerequisites** 00, 01, 02, 03

> Predicting continuous outcomes — LOS, dose, cost, biomarker trajectory.

## Notebooks

| # | Notebook | Band | Goal | Dataset | Study | Clinical problem |
|---|----------|------|------|---------|-------|------------------|
| 01.01 | [Simple Linear Regression — OLS & Diagnostics](01_simple_linear/01_simple_linear_regression_ols_diagnostics.ipynb) | P2 | decide | `admissions` | `shalizi2024` | Length of stay from severity score alone |
| 02.01 | [Multiple Linear Regression & Multicollinearity](02_multiple_linear/01_multiple_linear_regression_multicollinearity.ipynb) | P2 | explain | `admissions` |  | LOS from all admission features |
| 03.01 | [Bias–Variance & Overfitting](03_polynomial/01_biasvariance_overfitting.ipynb) | P2 | decide | `synthetic` |  | Dose–response with known quadratic truth, degrees 1–15 |
| 04.01 | [Ridge, Lasso & Elastic Net](04_regularised/01_ridge_lasso_elastic_net.ipynb) | P1 | predict | `screening` | `hastie2018` | A 50-biomarker panel, most weak |
| 05.01 | [Uncertainty Quantification](05_bayesian_linear/01_uncertainty_quantification.ipynb) | P3 | explain | `trial` |  | Only 40 patients in a pilot — how sure is the dose effect? |
| 06.01 | [Conditional Quantiles](06_quantile/01_conditional_quantiles.ipynb) | P4 | predict | `admissions` |  | 90th-percentile LOS for bed planning, not the mean |
| 07.01 | [RANSAC & Huber](07_robust/01_ransac_huber.ipynb) | P2 | decide | `admissions` |  | Admissions with 10% data-entry corruption |
| 08.01 | [Monotonic Constraints & Calibration](08_isotonic/01_monotonic_constraints_calibration.ipynb) | P1 | predict | `screening` |  | Calibrating a diagnostic model's probabilities |
| 09.01 | [Gaussian Process Regression — Kernels & Posterior](09_gaussian_process/01_gaussian_process_regression_kernels_posterior.ipynb) | P4 | predict | `vitals` |  | A patient's heart rate over 72 hours — periodic (circadian) and smooth |

## Priority bands

- **P1** Diagnostics — Does this person have the condition? How sure are we?
- **P2** Treatment — What should we do for this person, and what will happen if we do?
- **P3** Efficacy — Did the intervention work, for whom, and by how much?
- **P4** Health tech — Can the system run safely, at scale, in real time?
- **P5** Military thread — Does it hold under austerity, mass casualty and a hostile clock?

## Conventions

Every notebook has seven parts, in order: hook · explainer (🗣️ plain, 💻 developer, 🔬 technical, once) · by hand on
ten patients or fewer · one block per pre-registered experiment · where it breaks · clinical reading · references.
Every number in the prose is one the code printed. `python scripts/validate.py 04_regression` gates the module.
