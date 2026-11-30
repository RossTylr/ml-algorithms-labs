# Module 26 — AutoML & NAS

**Tier** 3 · **Notebooks** 2 · **Prerequisites** 06, 15

> Automating the search.

## Notebooks

| # | Notebook | Band | Goal | Dataset | Study | Clinical problem |
|---|----------|------|------|---------|-------|------------------|
| 01.01 | [Hyperparameter Optimisation — Grid, Random, Bayesian & Hyperband](01_hpo/01_hyperparameter_optimisation_grid_random_bayesian_hyperband.ipynb) | P2 | decide | `admissions` |  | Readmission model tuning |
| 02.01 | [NAS, DARTS & AutoML Frameworks](02_nas/01_nas_darts_automl_frameworks.ipynb) | P1 | predict | `imaging` | `novikov2025` | Searching a lesion classifier; auto-sklearn on admissions |

## Priority bands

- **P1** Diagnostics — Does this person have the condition? How sure are we?
- **P2** Treatment — What should we do for this person, and what will happen if we do?
- **P3** Efficacy — Did the intervention work, for whom, and by how much?
- **P4** Health tech — Can the system run safely, at scale, in real time?
- **P5** Military thread — Does it hold under austerity, mass casualty and a hostile clock?

## Conventions

Every notebook has seven parts, in order: hook · explainer (🗣️ plain, 💻 developer, 🔬 technical, once) · by hand on
ten patients or fewer · one block per pre-registered experiment · where it breaks · clinical reading · references.
Every number in the prose is one the code printed. `python scripts/validate.py 26_automl` gates the module.
