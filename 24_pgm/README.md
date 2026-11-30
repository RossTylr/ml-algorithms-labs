# Module 24 — Probabilistic Graphical Models

**Tier** 3 · **Notebooks** 4 · **Prerequisites** 02, 23

> Disease progression and tracking as structured uncertainty.

## Notebooks

| # | Notebook | Band | Goal | Dataset | Study | Clinical problem |
|---|----------|------|------|---------|-------|------------------|
| 01.01 | [Bayesian Networks, MRFs & Belief Propagation](01_networks/01_bayesian_networks_mrfs_belief_propagation.ipynb) | P1 | predict | `screening` |  | A diagnostic network of symptoms and causes; pixel labelling |
| 02.01 | [HMMs — Forward/Backward, Viterbi, Baum-Welch](02_sequential/01_hmms_forward_backward_viterbi_baum_welch.ipynb) | P2 | decide | `vitals` |  | Hidden health state well/mild/severe from observed vitals |
| 02.02 | [CRFs](02_sequential/02_crfs.ipynb) | P1 | predict | `notes` |  | Entity labelling in notes |
| 03.01 | [Bayesian Filtering — Kalman, EKF, UKF & Particle Filters](03_filtering/01_bayesian_filtering_kalman_ekf_ukf_particle_filters.ipynb) | P5 | decide | `evac` |  | Tracking an evacuation vehicle from noisy position reports |

## Priority bands

- **P1** Diagnostics — Does this person have the condition? How sure are we?
- **P2** Treatment — What should we do for this person, and what will happen if we do?
- **P3** Efficacy — Did the intervention work, for whom, and by how much?
- **P4** Health tech — Can the system run safely, at scale, in real time?
- **P5** Military thread — Does it hold under austerity, mass casualty and a hostile clock?

## Conventions

Every notebook has seven parts, in order: hook · explainer (🗣️ plain, 💻 developer, 🔬 technical, once) · by hand on
ten patients or fewer · one block per pre-registered experiment · where it breaks · clinical reading · references.
Every number in the prose is one the code printed. `python scripts/validate.py 24_pgm` gates the module.
