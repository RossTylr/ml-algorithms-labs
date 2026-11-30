# Module 09 — Association Rules

**Tier** 2 · **Notebooks** 4 · **Prerequisites** 02

> Which drugs are co-prescribed, which comorbidities cluster, which combinations flag adverse events.

## Notebooks

| # | Notebook | Band | Goal | Dataset | Study | Clinical problem |
|---|----------|------|------|---------|-------|------------------|
| 01.01 | [Apriori — Support, Confidence, Lift & Itemsets](01_apriori/01_apriori_support_confidence_lift_itemsets.ipynb) | P2 | explain | `prescribing` |  | Co-prescription patterns across 10k patients — in the spirit of FAERS-style pharmacovigilance signals |
| 02.01 | [FP-Tree & Vertical Formats](02_fp_eclat/01_fp_tree_vertical_formats.ipynb) | P2 | decide | `prescribing` |  | Same, no candidate generation |
| 03.01 | [Conviction, Leverage & Zhang](03_metrics_sequential/01_conviction_leverage_zhang.ipynb) | P2 | decide | `prescribing` |  | Ranking adverse-event rules |
| 03.02 | [GSP & PrefixSpan](03_metrics_sequential/02_gsp_prefixspan.ipynb) | P2 | decide | `prescribing` |  | Prescription sequences over time — escalation patterns |

## Priority bands

- **P1** Diagnostics — Does this person have the condition? How sure are we?
- **P2** Treatment — What should we do for this person, and what will happen if we do?
- **P3** Efficacy — Did the intervention work, for whom, and by how much?
- **P4** Health tech — Can the system run safely, at scale, in real time?
- **P5** Military thread — Does it hold under austerity, mass casualty and a hostile clock?

## Conventions

Every notebook has seven parts, in order: hook · explainer (🗣️ plain, 💻 developer, 🔬 technical, once) · by hand on
ten patients or fewer · one block per pre-registered experiment · where it breaks · clinical reading · references.
Every number in the prose is one the code printed. `python scripts/validate.py 09_association_rules` gates the module.
