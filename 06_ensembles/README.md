# Module 06 — Ensemble Methods

**Tier** 1 · **Notebooks** 10 · **Prerequisites** 05

> Why most deployed clinical risk models are gradient-boosted trees.

## Notebooks

| # | Notebook | Band | Goal | Dataset | Study | Clinical problem |
|---|----------|------|------|---------|-------|------------------|
| 01.01 | [Bootstrap Aggregating](01_bagging/01_bootstrap_aggregating.ipynb) | P2 | decide | `admissions` |  | One tree vs 100 for LOS |
| 02.01 | [Random Forest — Feature Subsampling, OOB & Tuning](02_random_forest/01_random_forest_feature_subsampling_oob_tuning.ipynb) | P2 | decide | `admissions` | `breiman2001` | Readmission from 15 features — correlated, noisy, irrelevant |
| 03.01 | [Extreme Randomisation](03_extra_trees/01_extreme_randomisation.ipynb) | P2 | decide | `admissions` |  | RF vs ET |
| 04.01 | [Adaptive Boosting](04_adaboost/01_adaptive_boosting.ipynb) | P1 | predict | `screening` |  | Diagnosis — the hard cases get reweighted |
| 05.01 | [Gradient Boosting — Function-Space Descent & Early Stopping](05_gradient_boosting/01_gradient_boosting_function_space_descent_early_stopping.ipynb) | P2 | decide | `admissions` |  | LOS — fitting residuals |
| 06.01 | [XGBoost — Regularised Boosting & Constraints](06_xgboost/01_xgboost_regularised_boosting_constraints.ipynb) | P2 | decide | `admissions` | `chen2016` | Readmission — the production baseline |
| 07.01 | [LightGBM & CatBoost](07_lightgbm_catboost/01_lightgbm_catboost.ipynb) | P4 | predict | `cohort` |  | Cohort at 100k rows — speed |
| 08.01 | [Binned Features (sklearn)](08_hist_gb/01_binned_features_sklearn.ipynb) | P2 | decide | `admissions` |  | Speed vs exact |
| 09.01 | [Stacking, Blending & Voting](09_stacking/01_stacking_blending_voting.ipynb) | P2 | decide | `admissions` |  | RF + GBM + logistic for readmission |
| 10.01 | [Isolation Forest & Rotation Forest](10_other_ensembles/01_isolation_forest_rotation_forest.ipynb) | P4 | predict | `admissions` |  | Anomalous admissions; rotated bagging |

## Priority bands

- **P1** Diagnostics — Does this person have the condition? How sure are we?
- **P2** Treatment — What should we do for this person, and what will happen if we do?
- **P3** Efficacy — Did the intervention work, for whom, and by how much?
- **P4** Health tech — Can the system run safely, at scale, in real time?
- **P5** Military thread — Does it hold under austerity, mass casualty and a hostile clock?

## Conventions

Every notebook has seven parts, in order: hook · explainer (🗣️ plain, 💻 developer, 🔬 technical, once) · by hand on
ten patients or fewer · one block per pre-registered experiment · where it breaks · clinical reading · references.
Every number in the prose is one the code printed. `python scripts/validate.py 06_ensembles` gates the module.
