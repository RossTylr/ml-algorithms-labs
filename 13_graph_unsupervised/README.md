# Module 13 — Graph & Network (Unsupervised)

**Tier** 3 · **Notebooks** 3 · **Prerequisites** 00, 07

> Care pathways and referral networks as graphs.

## Notebooks

| # | Notebook | Band | Goal | Dataset | Study | Clinical problem |
|---|----------|------|------|---------|-------|------------------|
| 01.01 | [PageRank & HITS](01_ranking/01_pagerank_hits.ipynb) | P4 | explain | `referrals` | `page1998` | Which clinicians and units are the hubs of a referral network |
| 02.01 | [Louvain, Label Propagation & Girvan–Newman](02_communities/01_louvain_label_propagation_girvannewman.ipynb) | P4 | explain | `referrals` |  | Finding care communities |
| 03.01 | [DeepWalk, Node2Vec & Graph Autoencoders](03_embeddings/01_deepwalk_node2vec_graph_autoencoders.ipynb) | P4 | predict | `referrals` | `grover2016` | Units as vectors |

## Priority bands

- **P1** Diagnostics — Does this person have the condition? How sure are we?
- **P2** Treatment — What should we do for this person, and what will happen if we do?
- **P3** Efficacy — Did the intervention work, for whom, and by how much?
- **P4** Health tech — Can the system run safely, at scale, in real time?
- **P5** Military thread — Does it hold under austerity, mass casualty and a hostile clock?

## Conventions

Every notebook has seven parts, in order: hook · explainer (🗣️ plain, 💻 developer, 🔬 technical, once) · by hand on
ten patients or fewer · one block per pre-registered experiment · where it breaks · clinical reading · references.
Every number in the prose is one the code printed. `python scripts/validate.py 13_graph_unsupervised` gates the module.
