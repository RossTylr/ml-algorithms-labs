# Module 00 — Mathematical Foundations

**Tier** 1 · **Notebooks** 11 · **Prerequisites** None

> Every concept motivated by a clinical use. 'Why do I need this?' before 'What is this?'

## Notebooks

| # | Notebook | Band | Goal | Dataset | Study | Clinical problem |
|---|----------|------|------|---------|-------|------------------|
| 01.01 | [Vectors, Matrices & Operations](01_linear_algebra/01_vectors_matrices_operations.ipynb) | P1 | predict | `screening` |  | A patient as a vector of biomarkers; a lab panel as a matrix; similarity between patients as a dot product |
| 01.02 | [Eigenvalues & Decomposition](01_linear_algebra/02_eigenvalues_decomposition.ipynb) | P1 | predict | `screening` |  | Principal directions of variation in a biomarker cloud — which combinations of tests carry the signal |
| 01.03 | [SVD & Low-Rank Approximation](01_linear_algebra/03_svd_low_rank_approximation.ipynb) | P1 | predict | `imaging` | `shannon1948` | Compressing lesion patches — how many singular values preserve the lesion |
| 02.01 | [Derivatives, Chain Rule, Jacobians & Hessians](02_calculus/01_derivatives_chain_rule_jacobians_hessians.ipynb) | P2 | decide | `synthetic` |  | Dose-response surface — the steepest path to the therapeutic window |
| 03.01 | [Probability Fundamentals & Bayes](03_probability/01_probability_fundamentals_bayes.ipynb) | P1 | explain | `screening` |  | Screening a rare disease — prevalence, sensitivity, specificity, and what a positive result really means — in the spirit of Gigerenzer natural-frequency reasoning |
| 03.02 | [Distributions & Sampling](03_probability/02_distributions_sampling.ipynb) | P4 | predict | `admissions` |  | ED arrivals per hour (Poisson), LOS (log-normal), survival to event (exponential), test positivity (Binomial) |
| 03.03 | [MLE & MAP Estimation](03_probability/03_mle_map_estimation.ipynb) | P1 | predict | `screening` |  | Estimating a test's true positive rate from a validation sample |
| 04.01 | [Gradient Descent Variants](04_optimisation/01_gradient_descent_variants.ipynb) | P2 | decide | `cohort` |  | Fitting a risk score — batch, stochastic and mini-batch on a 10k-patient cohort |
| 04.02 | [Constrained Optimisation](04_optimisation/02_constrained_optimisation.ipynb) | P4 | predict | `synthetic` |  | Theatre scheduling — maximise cases under staff-hours and bed constraints |
| 05.01 | [Entropy, Divergence & Mutual Information](05_information_theory/01_entropy_divergence_mutual_information.ipynb) | P1 | explain | `screening` | `shannon1948` | How much does each test tell you? Information gain of a biomarker about disease status |
| 06.01 | [Stability, Precision & Solvers](06_numerical_methods/01_stability_precision_solvers.ipynb) | P4 | predict | `synthetic` |  | Where rounding kills — cumulative drug dosing, ill-conditioned risk models |

## Priority bands

- **P1** Diagnostics — Does this person have the condition? How sure are we?
- **P2** Treatment — What should we do for this person, and what will happen if we do?
- **P3** Efficacy — Did the intervention work, for whom, and by how much?
- **P4** Health tech — Can the system run safely, at scale, in real time?
- **P5** Military thread — Does it hold under austerity, mass casualty and a hostile clock?

## Conventions

Every notebook has seven parts, in order: hook · explainer (🗣️ plain, 💻 developer, 🔬 technical, once) · by hand on
ten patients or fewer · one block per pre-registered experiment · where it breaks · clinical reading · references.
Every number in the prose is one the code printed. `python scripts/validate.py 00_mathematical_foundations` gates the module.
