# Module 01 — Programming & Data Foundations

**Tier** 1 · **Notebooks** 9 · **Prerequisites** 00

> The Python patterns health data work requires.

## Notebooks

| # | Notebook | Band | Goal | Dataset | Study | Clinical problem |
|---|----------|------|------|---------|-------|------------------|
| 01.01 | [Python Patterns for Health Data](01_python_patterns/01_python_patterns_for_health_data.ipynb) | P4 | predict | `synthetic` |  | Processing an HL7-style event stream — count, filter, transform |
| 02.01 | [NumPy — Arrays, Broadcasting, Linear Algebra & einsum](02_numpy/01_numpy_arrays_broadcasting_linear_algebra_einsum.ipynb) | P1 | predict | `imaging` |  | A lesion patch as an array — windowing, contrast, thresholding |
| 03.01 | [pandas — DataFrames, GroupBy, Merge & Reshape](03_pandas/01_pandas_dataframes_groupby_merge_reshape.ipynb) | P2 | decide | `admissions` |  | An admissions extract with gaps and mixed types |
| 04.01 | [Matplotlib, Seaborn & Plotly](04_visualisation/01_matplotlib_seaborn_plotly.ipynb) | P4 | predict | `vitals` |  | A week of vitals across a ward — which chart tells the story? |
| 05.01 | [Missing Values, Outliers & Coercion](05_data_wrangling/01_missing_values_outliers_coercion.ipynb) | P2 | decide | `admissions` |  | Deliberately messy admissions — MCAR/MAR/MNAR labs, impossible LOS, inconsistent dates |
| 06.01 | [SQL for Health Data](06_sql/01_sql_for_health_data.ipynb) | P4 | predict | `prescribing` |  | Patients–admissions–prescriptions in DuckDB |
| 07.01 | [Git Workflows for Analysis](07_git/01_git_workflows_for_analysis.ipynb) | P4 | predict | `synthetic` |  | Branching for model experiments; never committing PHI |
| 08.01 | [Reproducible Clinical Analysis](08_reproducibility/01_reproducible_clinical_analysis.ipynb) | P3 | explain | `trial` |  | A trial analysis that gives different p-values each run — then fixing it |
| 09.01 | [Testing, Modular Code & Packaging](09_software_engineering/01_testing_modular_code_packaging.ipynb) | P4 | predict | `synthetic` |  | A 500-line risk-score script → tested package |

## Priority bands

- **P1** Diagnostics — Does this person have the condition? How sure are we?
- **P2** Treatment — What should we do for this person, and what will happen if we do?
- **P3** Efficacy — Did the intervention work, for whom, and by how much?
- **P4** Health tech — Can the system run safely, at scale, in real time?
- **P5** Military thread — Does it hold under austerity, mass casualty and a hostile clock?

## Conventions

Every notebook has seven parts, in order: hook · explainer (🗣️ plain, 💻 developer, 🔬 technical, once) · by hand on
ten patients or fewer · one block per pre-registered experiment · where it breaks · clinical reading · references.
Every number in the prose is one the code printed. `python scripts/validate.py 01_programming_data_foundations` gates the module.
