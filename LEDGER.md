# Build Ledger

Rows before 2026-10-29 record tokens under the earlier single-field definition; later rows sum the four usage fields (input, output, cache read, cache creation).

**Built** 1 · **Accepted** 0 (human) · **Revise cycles** 0 · **Blocked** 3 · **Median tokens/built** 143244 · **Median seconds/built** 1330

**pass^1** 1/3 (33%) — BUILT at the first attempt, over notebooks with any row  
**pass@3** 1/3 (33%) — BUILT within three attempts, over the same notebooks  
**Median usd/built** — (0 of 1 BUILT rows carry usd)

**Halts cleared** 0

| ts | id | attempt | verdict | gates | skeptic | abst | expl | tokens | usd | s | understood |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-11-30T22:44 | 00.01.01 | 3 | **BLOCKED** | 13/13 pass | REVISE | 0 | 0 | 429307 |  | 1092 |  |
| 2026-11-30T16:36 | 00.01.03 | 2 | **BLOCKED** | 14/14 pass | REVISE | 0 | 0 | 3463957 |  | 1052 |  |
| 2026-10-28T14:23 | 00.01.02 | 2 | **BLOCKED** | 13/13 pass | REVISE | 0 | 0 | 261613 |  | 874 |  |
| 2026-10-28T14:07 | 00.01.01 | 1 | **BUILT** | 13/11 pass | n/a (T0) | 0 | 0 | 143244 |  | 1330 |  |

## Blocked — do not retry without a manifest change

- `00.01.01` — F1 centring and rescaling mixed in the CENTRAL comparison; breaks blamed on units, untested;F2 by-hand heatmap narration picks D1-H1, while D2-H3 (0.82) beats every diseased pair;F3 cosine gain from noise columns read as a wider panel carrying direction
- `00.01.02` — F1 near-zero direction called least determined, but gap 0.817 makes it well identified;F2 eigenvalue sum 12.01 called trace of correlation (ddof mismatch, exact 12);F3 |cos| and AUC undefined in Plain/Clinical Reading
- `00.01.03` — F1 cell 14 title 'singular values fall off fast' false: sigma1/sigma256=12.1, 12 components for 50% and 124 for 90% of variation;F2 untested cause 'lesion aligns with early singular directions' contradicted: energy kept ahead of contrast at every rank;F3 Plain cell 33 uses 'basis' and a bare MSE undefined, and 'whole archive' is wrong (3000 noisy training patches)
