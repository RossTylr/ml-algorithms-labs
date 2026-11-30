# Module 11 — Density Estimation

**Tier** 3 · **Notebooks** 2 · **Prerequisites** 02, 07

> Reference ranges and what 'normal' really looks like.

## Notebooks

| # | Notebook | Band | Goal | Dataset | Study | Clinical problem |
|---|----------|------|------|---------|-------|------------------|
| 01.01 | [Kernel Density Estimation — Bandwidth, Kernels & Multivariate](01_kde/01_kernel_density_estimation_bandwidth_kernels_multivariate.ipynb) | P1 | predict | `screening` |  | A biomarker's reference range by age |
| 02.01 | [GMM as Density & Normalising Flows](02_parametric_flows/01_gmm_as_density_normalising_flows.ipynb) | P1 | predict | `synthetic` |  | A multimodal lab distribution |

## Priority bands

- **P1** Diagnostics — Does this person have the condition? How sure are we?
- **P2** Treatment — What should we do for this person, and what will happen if we do?
- **P3** Efficacy — Did the intervention work, for whom, and by how much?
- **P4** Health tech — Can the system run safely, at scale, in real time?
- **P5** Military thread — Does it hold under austerity, mass casualty and a hostile clock?

## Conventions

Every notebook has seven parts, in order: hook · explainer (🗣️ plain, 💻 developer, 🔬 technical, once) · by hand on
ten patients or fewer · one block per pre-registered experiment · where it breaks · clinical reading · references.
Every number in the prose is one the code printed. `python scripts/validate.py 11_density_estimation` gates the module.
