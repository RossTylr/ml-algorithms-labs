# Module 07 — Clustering

**Tier** 2 · **Notebooks** 8 · **Prerequisites** 00, 03

> Finding patient phenotypes nobody labelled.

## Notebooks

| # | Notebook | Band | Goal | Dataset | Study | Clinical problem |
|---|----------|------|------|---------|-------|------------------|
| 01.01 | [K-Means Family — Lloyd, k Selection & Variants](01_kmeans/01_k_means_family_lloyd_k_selection_variants.ipynb) | P1 | explain | `cohort` |  | Population segments for proactive care |
| 02.01 | [Hierarchical Clustering — Linkage, Cutting & BIRCH](02_hierarchical/01_hierarchical_clustering_linkage_cutting_birch.ipynb) | P1 | predict | `synthetic` |  | Nested disease subtypes |
| 03.01 | [Density-Based Clustering — DBSCAN, OPTICS, HDBSCAN & Mean Shift](03_density/01_density_based_clustering_dbscan_optics_hdbscan_mean_shift.ipynb) | P1 | predict | `synthetic` |  | Phenotypes with irregular shapes and noise patients |
| 04.01 | [Gaussian Mixtures — EM & Model Selection](04_gmm/01_gaussian_mixtures_em_model_selection.ipynb) | P1 | predict | `synthetic` |  | Overlapping disease subgroups |
| 05.01 | [Spectral Clustering](05_graph_based/01_spectral_clustering.ipynb) | P1 | predict | `synthetic` |  | Interleaved trajectories |
| 05.02 | [Affinity Propagation](05_graph_based/02_affinity_propagation.ipynb) | P1 | predict | `cohort` |  | Exemplar patients |
| 06.01 | [Self-Organising Maps](06_other_clustering/01_self_organising_maps.ipynb) | P1 | predict | `cohort` |  | Topological map of a cohort |
| 06.02 | [CURE & CLARANS](06_other_clustering/02_cure_clarans.ipynb) | P4 | predict | `synthetic` |  | Non-spherical at scale |

## Priority bands

- **P1** Diagnostics — Does this person have the condition? How sure are we?
- **P2** Treatment — What should we do for this person, and what will happen if we do?
- **P3** Efficacy — Did the intervention work, for whom, and by how much?
- **P4** Health tech — Can the system run safely, at scale, in real time?
- **P5** Military thread — Does it hold under austerity, mass casualty and a hostile clock?

## Conventions

Every notebook has seven parts, in order: hook · explainer (🗣️ plain, 💻 developer, 🔬 technical, once) · by hand on
ten patients or fewer · one block per pre-registered experiment · where it breaks · clinical reading · references.
Every number in the prose is one the code printed. `python scripts/validate.py 07_clustering` gates the module.
