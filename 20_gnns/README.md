# Module 20 — Graph Neural Networks

**Tier** 3 · **Notebooks** 2 · **Prerequisites** 13, 15

> Learning on referral and comorbidity graphs.

## Notebooks

| # | Notebook | Band | Goal | Dataset | Study | Clinical problem |
|---|----------|------|------|---------|-------|------------------|
| 01.01 | [Message-Passing GNNs — GCN, GraphSAGE, GAT & GIN](01_message_passing/01_message_passing_gnns_gcn_graphsage_gat_gin.ipynb) | P4 | predict | `referrals` | `kipf2017` | Node classification on the referral network |
| 02.01 | [TGN & Heterogeneous GNNs](02_advanced/01_tgn_heterogeneous_gnns.ipynb) | P4 | predict | `referrals` |  | Evolving multi-type care networks |

## Priority bands

- **P1** Diagnostics — Does this person have the condition? How sure are we?
- **P2** Treatment — What should we do for this person, and what will happen if we do?
- **P3** Efficacy — Did the intervention work, for whom, and by how much?
- **P4** Health tech — Can the system run safely, at scale, in real time?
- **P5** Military thread — Does it hold under austerity, mass casualty and a hostile clock?

## Conventions

Every notebook has seven parts, in order: hook · explainer (🗣️ plain, 💻 developer, 🔬 technical, once) · by hand on
ten patients or fewer · one block per pre-registered experiment · where it breaks · clinical reading · references.
Every number in the prose is one the code printed. `python scripts/validate.py 20_gnns` gates the module.
