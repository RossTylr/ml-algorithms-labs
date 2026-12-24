# Module 33 — Agents, Simulators and Foundation Models

**Tier** 3 · **Notebooks** 5 · **Prerequisites** 21, 22, 30

> Large, general tools held to the same small, specific test: do they beat what we already had?

## Notebooks

| # | Notebook | Band | Goal | Dataset | Study | Clinical problem |
|---|----------|------|------|---------|-------|------------------|
| 01.01 | [Agent Evaluation & Harness Design](01_agent_evaluation/01_agent_evaluation_harness_design.ipynb) | P4 | decide | `ledger` |  | When is a decision-support agent safe to leave unattended, measured on this repo's own build record? |
| 02.01 | [Learned Simulators Against a Hand-Built One](02_learned_simulators/01_learned_simulators_against_a_hand_built_one.ipynb) | P5 | decide | `evac` |  | Can a model learn the evacuation chain from event logs well enough to answer "what if one more vehicle"? |
| 03.01 | [Tabular Foundation Models Against Gradient Boosting](03_tabular_foundation/01_tabular_foundation_models_against_gradient_boosting.ipynb) | P1 | predict | `screening` |  | On a small clinical table, does a pretrained model beat a tuned one? |
| 04.01 | [Time-Series Foundation Models](04_series_foundation/01_time_series_foundation_models.ipynb) | P4 | predict | `vitals` |  | Does a pretrained forecaster beat a seasonal baseline on vital signs? |
| 05.01 | [Science About This Repo, Extended — Builder Errors & Reviewer Agreement](05_repo_science/01_science_about_this_repo_extended_builder_errors_reviewer_agreement.ipynb) | P4 | explain | `ledger` |  | What did the builder get wrong, and how often did two reviewers agree? |

## Priority bands

- **P1** Diagnostics — Does this person have the condition? How sure are we?
- **P2** Treatment — What should we do for this person, and what will happen if we do?
- **P3** Efficacy — Did the intervention work, for whom, and by how much?
- **P4** Health tech — Can the system run safely, at scale, in real time?
- **P5** Military thread — Does it hold under austerity, mass casualty and a hostile clock?

## Conventions

Every notebook has seven parts, in order: hook · explainer (🗣️ plain, 💻 developer, 🔬 technical, once) · by hand on
ten patients or fewer · one block per pre-registered experiment · where it breaks · clinical reading · references.
Every number in the prose is one the code printed. `python scripts/validate.py 33_agents_foundation` gates the module.
