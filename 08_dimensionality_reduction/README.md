# Module 08 — Dimensionality Reduction

**Tier** 2 · **Notebooks** 8 · **Prerequisites** 00, 07

> Seeing a 50-biomarker patient in two dimensions without lying.

## Notebooks

| # | Notebook | Band | Goal | Dataset | Study | Clinical problem |
|---|----------|------|------|---------|-------|------------------|
| 01.01 | [Principal Component Analysis — Variance, Reconstruction & Variants](01_pca/01_principal_component_analysis_variance_reconstruction_variants.ipynb) | P1 | explain | `cohort` |  | 15 cohort features → 2D |
| 02.01 | [Truncated SVD, Factor Analysis & ICA](02_linear_other/01_truncated_svd_factor_analysis_ica.ipynb) | P1 | predict | `notes` |  | Note TF-IDF; latent symptom factors; separating mixed physiological signals |
| 02.02 | [NMF & LDA (Supervised)](02_linear_other/02_nmf_lda_supervised.ipynb) | P1 | predict | `imaging` |  | Lesion parts; disease-aware projection |
| 03.01 | [t-SNE & UMAP](03_manifold/01_t_sne_umap.ipynb) | P1 | predict | `imaging` |  | Lesion patches — perplexity and what the plot lies about |
| 03.03 | [Isomap, LLE, Spectral Embedding & MDS](03_manifold/03_isomap_lle_spectral_embedding_mds.ipynb) | P1 | predict | `synthetic` | `huh2024` | A curved manifold four ways; a patient-distance matrix with no features |
| 03.04 | [Random Projections](03_manifold/04_random_projections.ipynb) | P4 | predict | `cohort` |  | JL lemma on the cohort |
| 04.01 | [Autoencoders & VAEs for Reduction](04_neural/01_autoencoders_vaes_for_reduction.ipynb) | P1 | predict | `imaging` |  | Lesion patches — linear AE ≈ PCA, then non-linear |
| 05.01 | [Feature Selection — Filter, Wrapper & Embedded](05_feature_selection/01_feature_selection_filter_wrapper_embedded.ipynb) | P1 | predict | `screening` | `guyon2004` | Which tests carry information about outcome |

## Priority bands

- **P1** Diagnostics — Does this person have the condition? How sure are we?
- **P2** Treatment — What should we do for this person, and what will happen if we do?
- **P3** Efficacy — Did the intervention work, for whom, and by how much?
- **P4** Health tech — Can the system run safely, at scale, in real time?
- **P5** Military thread — Does it hold under austerity, mass casualty and a hostile clock?

## Conventions

Every notebook has seven parts, in order: hook · explainer (🗣️ plain, 💻 developer, 🔬 technical, once) · by hand on
ten patients or fewer · one block per pre-registered experiment · where it breaks · clinical reading · references.
Every number in the prose is one the code printed. `python scripts/validate.py 08_dimensionality_reduction` gates the module.
