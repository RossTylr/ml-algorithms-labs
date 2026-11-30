# Build Ledger

Rows before 2026-10-29 record tokens under the earlier single-field definition; later rows sum the four usage fields (input, output, cache read, cache creation).

**Built** 1 · **Re-verdict to built** 1 (harness or human) · **Accepted** 0 (human) · **Revise cycles** 0 · **Blocked** 2 · **Findings standing** 3 · **Median tokens/built** 143244 · **Median seconds/built** 1330

**pass^1** 1/3 (33%) — BUILT at the first attempt, over notebooks with any row  
**pass@3** 1/3 (33%) — BUILT within three attempts, over the same notebooks  
**Median usd/built** — (0 of 1 BUILT rows carry usd)

**Halts cleared** 0

| ts | id | attempt | verdict | gates | skeptic | standing | abst | expl | tokens | usd | s | understood |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-11-30T22:56 | 00.01.01 | 3 · harness | **BUILT** | 15/15 pass | REVISE | 3 | 0 | 0 |  |  |  |  |
| 2026-11-30T22:44 | 00.01.01 | 3 | **BLOCKED** | 13/13 pass | REVISE |  | 0 | 0 | 429307 |  | 1092 |  |
| 2026-11-30T16:36 | 00.01.03 | 2 | **BLOCKED** | 14/14 pass | REVISE |  | 0 | 0 | 3463957 |  | 1052 |  |
| 2026-10-28T14:23 | 00.01.02 | 2 | **BLOCKED** | 13/13 pass | REVISE |  | 0 | 0 | 261613 |  | 874 |  |
| 2026-10-28T14:07 | 00.01.01 | 1 | **BUILT** | 13/11 pass | n/a (T0) |  | 0 | 0 | 143244 |  | 1330 |  |

## Blocked — do not retry without a manifest change

- `00.01.02` — F1 near-zero direction called least determined, but gap 0.817 makes it well identified;F2 eigenvalue sum 12.01 called trace of correlation (ddof mismatch, exact 12);F3 |cos| and AUC undefined in Plain/Clinical Reading
- `00.01.03` — F1 cell 14 title 'singular values fall off fast' false: sigma1/sigma256=12.1, 12 components for 50% and 124 for 90% of variation;F2 untested cause 'lesion aligns with early singular directions' contradicted: energy kept ahead of contrast at every rank;F3 Plain cell 33 uses 'basis' and a bare MSE undefined, and 'whole archive' is wrong (3000 noisy training patches)
