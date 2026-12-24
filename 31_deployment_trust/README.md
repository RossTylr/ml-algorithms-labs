# Module 31 — Evidence, Deployment and Trust

**Tier** 3 · **Notebooks** 11 · **Prerequisites** 05, 28, 29

> What has to be true before a model that worked once is allowed near a second patient.

## Notebooks

| # | Notebook | Band | Goal | Dataset | Study | Clinical problem |
|---|----------|------|------|---------|-------|------------------|
| 01.01 | [Conformal Prediction](01_conformal/01_conformal_prediction.ipynb) | P1 | predict | `screening` |  | Can a screening model say "refer, unsure" with a guaranteed error rate? |
| 02.01 | [Dataset Shift & Monitoring](02_shift_monitoring/01_dataset_shift_monitoring.ipynb) | P4 | decide | `vitals` |  | How soon would a deterioration alert show it has drifted after a change of monitor or case mix? |
| 03.01 | [External Validation & Transportability](03_external_validation/01_external_validation_transportability.ipynb) | P3 | predict | `admissions` |  | Does a readmission model built at one site hold at the next? |
| 04.01 | [Imputation Compared](04_imputation/01_imputation_compared.ipynb) | P1 | predict | `admissions` |  | When lab results are missing because nobody ordered them, which method distorts risk least? |
| 05.01 | [Federated Learning & Differential Privacy](05_federated_privacy/01_federated_learning_differential_privacy.ipynb) | P4 | decide | `cohort` |  | Can three sites train one model without moving records, and what does the privacy cost in accuracy? |
| 06.01 | [Active Learning](06_active_learning/01_active_learning.ipynb) | P4 | decide | `notes` |  | Which notes should a clinician label next to make best use of an hour? |
| 07.01 | [Adversarial Robustness](07_adversarial/01_adversarial_robustness.ipynb) | P1 | predict | `imaging` |  | How small a change to a lesion image flips the classification? |
| 08.01 | [Serving & Training-Serving Skew](08_serving_skew/01_serving_training_serving_skew.ipynb) | P4 | explain | `admissions` |  | Why does a model score differently in the live system than in validation? |
| 09.01 | [Synthetic Data & Its Privacy Risk](09_synthetic_privacy/01_synthetic_data_its_privacy_risk.ipynb) | P3 | decide | `cohort` |  | Can a synthetic cohort stand in for the real one, and can a patient be re-identified from it? |
| 10.01 | [Uplift & Heterogeneous Treatment Effects](10_uplift/01_uplift_heterogeneous_treatment_effects.ipynb) | P2 | decide | `trial` |  | Which patients benefit from the intervention, not just whether the average does? |
| 11.01 | [Target Trial Emulation](11_target_trial/01_target_trial_emulation.ipynb) | P3 | explain | `prescribing` |  | Can routine prescribing data answer a question no trial has run? |

## Priority bands

- **P1** Diagnostics — Does this person have the condition? How sure are we?
- **P2** Treatment — What should we do for this person, and what will happen if we do?
- **P3** Efficacy — Did the intervention work, for whom, and by how much?
- **P4** Health tech — Can the system run safely, at scale, in real time?
- **P5** Military thread — Does it hold under austerity, mass casualty and a hostile clock?

## Conventions

Every notebook has seven parts, in order: hook · explainer (🗣️ plain, 💻 developer, 🔬 technical, once) · by hand on
ten patients or fewer · one block per pre-registered experiment · where it breaks · clinical reading · references.
Every number in the prose is one the code printed. `python scripts/validate.py 31_deployment_trust` gates the module.
