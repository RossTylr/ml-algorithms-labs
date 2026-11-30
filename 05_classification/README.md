# Module 05 — Classification

**Tier** 1 · **Notebooks** 9 · **Prerequisites** 04

> Diagnosis as decision boundary — what shapes can each classifier draw through a patient population?

## Notebooks

| # | Notebook | Band | Goal | Dataset | Study | Clinical problem |
|---|----------|------|------|---------|-------|------------------|
| 01.01 | [Logistic Regression — Sigmoid, Boundary & Regularisation](01_logistic/01_logistic_regression_sigmoid_boundary_regularisation.ipynb) | P1 | predict | `screening` |  | Disease present/absent from two biomarkers — the baseline that every 'radiologist-level' claim is measured against — in the spirit of Framingham-style risk scoring |
| 02.01 | [k-Nearest Neighbours — Distance, k & Scale](02_knn/01_k_nearest_neighbours_distance_k_scale.ipynb) | P1 | predict | `screening` |  | Patients like this patient — three diagnoses in 2D biomarker space |
| 03.01 | [Naive Bayes — Gaussian, Multinomial, Bernoulli & Complement](03_naive_bayes/01_naive_bayes_gaussian_multinomial_bernoulli_complement.ipynb) | P1 | predict | `notes` |  | Biomarkers (Gaussian); triage note words (Multinomial); symptom checklist (Bernoulli) |
| 04.01 | [Decision Trees — Splitting, Pruning & Gain Ratio](04_decision_trees/01_decision_trees_splitting_pruning_gain_ratio.ipynb) | P1 | predict | `screening` |  | A clinical decision rule learned from data — mixed features — in the spirit of Ottawa ankle rule style decision rules |
| 05.01 | [Support Vector Machines — Margin, Dual & Kernels](05_svm/01_support_vector_machines_margin_dual_kernels.ipynb) | P1 | predict | `synthetic` | `cortes1995` | Two clearly separable diagnoses |
| 06.01 | [LDA & QDA](06_discriminant/01_lda_qda.ipynb) | P1 | predict | `screening` |  | Biomarkers — equal vs unequal covariance between disease groups |
| 07.01 | [Online Linear Classifiers — Perceptron, SGD & Passive-Aggressive](07_online/01_online_linear_classifiers_perceptron_sgd_passive_aggressive.ipynb) | P1 | predict | `synthetic` |  | Separable, then XOR |
| 08.01 | [Centroid Classification](08_nearest_centroid/01_centroid_classification.ipynb) | P1 | predict | `screening` |  | The simplest diagnostic rule |
| 09.01 | [Probabilistic Classification](09_gp_classification/01_probabilistic_classification.ipynb) | P1 | predict | `synthetic` |  | A diagnosis with an honest uncertainty surface |

## Priority bands

- **P1** Diagnostics — Does this person have the condition? How sure are we?
- **P2** Treatment — What should we do for this person, and what will happen if we do?
- **P3** Efficacy — Did the intervention work, for whom, and by how much?
- **P4** Health tech — Can the system run safely, at scale, in real time?
- **P5** Military thread — Does it hold under austerity, mass casualty and a hostile clock?

## Conventions

Every notebook has seven parts, in order: hook · explainer (🗣️ plain, 💻 developer, 🔬 technical, once) · by hand on
ten patients or fewer · one block per pre-registered experiment · where it breaks · clinical reading · references.
Every number in the prose is one the code printed. `python scripts/validate.py 05_classification` gates the module.
