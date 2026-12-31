# AGENTS.md — ml-algorithms-labs (Health Data Science edition)

## What this repo is
A 34-module, 210-notebook curriculum teaching every major ML algorithm through clinical problems.
Every notebook: one method, one clinical question, seven parts, every number traced to an output, gated.

## The one rule
**One seat builds one notebook at a time. Everything else is silent.**
`scripts/validate.py` BOUNDS what may be claimed as built. It never generates tasks. Do not add
coordinators, readouts, trackers or plans — the manifest is the plan, the gate is the review.

## Source of truth
`curriculum/curriculum.yaml`. Modules, topics, notebooks, subjects, datasets, priority bands, gates.
One notebook per method, at most three experiments and five figures; merges are recorded in `curriculum/MERGES.md`.
Change the manifest, re-run `scripts/scaffold.py`; never hand-edit a README or INDEX.md.

## What a notebook is — seven parts
Every cell is tagged in its metadata with the part it belongs to (`scripts/contract.py`), in this order:

| Part | Cells | Holds |
|---|---|---|
| hook | 1 markdown | title block; the clinical question in two sentences; band; goal |
| (setup) | 1 code | `SEED = 42`, `set_style()`, imports from `shared/` and `datasets/` |
| explainer | 1 markdown | 🗣️ Plain · 💻 Developer · 🔬 Technical, once, for the method |
| by-hand | 1 markdown + 1 code | the method on ≤ 10 patients, worked by hand and confirmed in code |
| experiment | 3 per experiment | `### Experiment N — <name>`, its code, its result |
| failure | 1 code + 1 markdown | where the method breaks on this generator |
| clinical | 1 markdown | Results · What a clinician would do differently · What they must not conclude · Retrospective and synthetic |
| references | 1 markdown | from `refs:` |
| (review) | 1 markdown, written by the loop, never the builder | the reviewer's findings still standing after one revision round, verbatim and dated (`scripts/review.py`) |

The maths lives in `shared/methods/` (tested against hand-derived values); a notebook calls it. The quiz is a separate file.

## Build loop (the whole process)
```
1. python scripts/scaffold.py                 # idempotent; seven-part stubs for anything missing
2. open the next stub in build order           # python scripts/next.py; Tier 1 first (00–06, 29)
3. code every cell, then python scripts/execute.py <path>; read every output
4. write the prose from the outputs only
5. python scripts/validate.py <path>           # G1–G16 and HC-12; G12 and G15 always run
6. commit when the gates pass                   # message: "nb(04.01.01): built — 2 reviewer findings standing"
```
A notebook with `metadata.ml_mastery.status == "stub"` is unbuilt.
Status follows the verdict: the builder leaves `status: "stub"`; the loop sets `"built"` when every gate passes (the reviewer's remaining findings travel in the review cell) and `"blocked"` when a gate still fails after two builder attempts; only a human `/skeptic` PASS after a hand edit sets `"accepted"`, which counts as built but is tallied apart in the ledger.
Fix pass (`/fix-next`, after the build): one more revision for a built notebook whose review cell still holds findings, earliest in build order first (`scripts/next.py --fix`). A fresh builder works those findings only; a fresh reviewer checks the revision under the round-2 rules; the review cell is cleared on PASS or replaced on REVISE; status stays `built`; a revision that breaks a gate is reverted. Its records are kept apart from the build's (`learn/FIXLOG.md`, `learn/fixes.md`, ledger rows `by: fix`) because 29.06.01, 33.01.01 and 33.05.01 read the build's record as data; those three are not offered without `--meta`.
Live gates: G1 title · G2 seven parts tagged, in order, filled · G3 setup · G4 registers once, in the explainer · G5 figures rendered · G8 the clinical cell's four headings · G11 imports · G12 saved output from one run · G13 abstention · G14 pre-registration · G15 every number traced to an output · G16 the review cell, if any, last and not empty · HC-12 exactly one `# CENTRAL`. Warnings W1 (descriptive titles) and W2 (over 1,500 words outside the explainer).

## Working on a notebook
1. **Orient.** Read the hook cell (band, goal) and the experiments (`metadata.ml_mastery.experiments`). State them in one line before anything else.
2. **Say what BUILT means here.** Which gates bind (its `visuals_min`, its experiments in order, any `study:` figure) and what its `goal:` lets the clinical cell claim.
3. **Build only this notebook.** One path. No other notebook, generator or script changes in the same piece of work — except a function added to `shared/methods` with its test.
4. **Code, execute, then write.** Every number in the prose is one a code cell printed, at the digits printed. A cause no cell tested is not a result.
5. **Never expand scope.** A figure or experiment you need that the manifest does not list is a `⛔ Abstention` or an `(exploratory)` heading — never a manifest edit.
6. **Report plainly.** Say in plain language what changed and what a reader can now do that they could not before; then the gate ledger verbatim.

## Hard constraints
- HC-1 Self-contained: no notebook imports from another notebook. Only `shared/` and `datasets/`.
- HC-2 `SEED = 42`; `set_style()` in the setup cell.
- HC-3 Three registers, once, in the explainer: 🗣️ Plain · 💻 Developer · 🔬 Technical. No register markers anywhere else.
- HC-4 Minimum visuals per `curriculum.yaml` (`visuals:`, five unless fewer). Colourblind-safe `PALETTE`.
- HC-5 Every notebook ends with the clinical cell — Results, what a clinician would do differently, what they must not conclude, retrospective and synthetic — then references.
- HC-6 The clinical cell's "must not conclude" is specific to this method and this dataset; it says the result is retrospective and synthetic and the bar for practice is prospective.
- HC-7 Synthetic data only. `study:` entries are "in the spirit of" — never claim to reproduce a paper's numbers. Every generator parameter is an assumption, listed in [datasets/ASSUMPTIONS.md](datasets/ASSUMPTIONS.md).
- HC-8 British English. Patients, not users. Sensitivity/specificity, not just precision/recall.
- HC-9 Pre-registration: the experiments are the manifest's `experiments:` list, in order. Extras are headed `(exploratory)`.
- HC-10 Abstention beats padding: `⛔ Abstention — <experiment> — <specific reason>` is a legal, gate-accepted answer.
- HC-11 Goal discipline: the hook's `goal:` (predict / explain / decide) bounds every claim in the results and the clinical cell.
- HC-12 Figure titles report what was measured, not what the method usually does and not the axes. Exactly one code cell is marked `# CENTRAL`.
- HC-13 Every number in the prose, or typed into a figure title, appears in a saved code-cell output at the digits shown (G15). The 🔬 paragraph's notation and years are exempt.

## Registers — what each sounds like
- 🗣️ Plain: an analogy a nurse or section commander follows first time. Every term defined at first use. No claim the 🔬 paragraph does not support.
- 💻 Developer: pseudocode, API (the `shared.methods` call), complexity, memory. A dev could implement from it.
- 🔬 Technical: notation, objective, assumptions, convergence. Citeable.

## Manifest fields on every notebook
`band` P1–P5 · `goal` predict|explain|decide · `gds` 1–6 (Donoho) · `dataset` · `study` (library key: reproduce that paper's central figure, in spirit) · `refs` (library keys → References cell) · `visuals` · `experiments` (pre-registered, at most three) · `build: last` (29.meta only).
The library is `library/curated.yaml`; the builder reads a PDF only when `study:` names it, and only once: on first contact it writes `library/briefs/<key>.md`, which every later notebook citing that key reads instead.

## Priority bands (clinical framing, from the manifest)
P1 Diagnostics · P2 Treatment · P3 Efficacy · P4 Health tech / operations · P5 Military-medicine thread.
The band is in the hook. The clinical cell answers the band's question.

## Datasets (all synthetic, `datasets/__init__.py`)
screening · admissions · trial · vitals · prescribing · cohort · notes · referrals · imaging · evac · areas · ed_queue · synthetic.*
Each has a known generating mechanism. Use `return_truth=True` where offered to check the method against truth.
`datasets.baselines.clinician_baseline(name, df)` gives the rule-based human yardstick for the error-analysis experiment.

## Layout
```
curriculum/curriculum.yaml   manifest
curriculum/MERGES.md         what was merged and cut on 30 Nov 26, and why that left 183
scripts/contract.py          the seven parts, their tags, the clinical headings, the stub placeholders
scripts/scaffold.py          manifest → tree + seven-part stubs + READMEs + INDEX.md
scripts/execute.py           run a notebook in place with nbclient; print every output; save figures
scripts/validate.py          gates G1–G16, HC-12 (+W1, W2, W3 warnings)
scripts/review.py            writes or replaces a notebook's review cell
scripts/next.py              next stub in build order; teach-back on the jagged edge; --fix: next built notebook with findings standing
scripts/ledger.py            ledger.jsonl → LEDGER.md; digest recurrence report
scripts/run.sh               N × /build-next (SKILL=fix-next: N × /fix-next), each notebook in a fresh Claude Code session
learn/FIXLOG.md, fixes.md    the fix pass's log and digest, apart from LOOP.md and digest.md
scripts/show.py              a notebook as text (cells, parts, text outputs, no images); --changed against a copy
scripts/tokens.py            tokens one /build-next notebook used, from this session's transcripts
scripts/little_book.py       built 🗣️ paragraphs + # CENTRAL figures → LITTLE_BOOK.md
scripts/library.py           library/curated.yaml + listing.txt → INDEX.md; checks manifest keys
scripts/enrich_manifest.py   one-off, idempotent: goal/gds/study/refs/error-analysis
shared/methods/              from-scratch implementations, one module per Tier-1 family, hand-derived tests
shared/                      plotting · evaluation · explanation · experiment · rl
datasets/                    twelve clinical generators + synthetic/
NN_module/MM_topic/KK_notebook.ipynb
tests/                       generators, shared, methods, gates, harness
```

## Conventions
- Paths `NN_module/MM_topic/KK_slug.ipynb`; ids `NN.MM.KK` in notebook metadata. Ids are stable; a merged id is retired, not reused.
- Figures: `figsize=(12,6)` single, `shared.plotting.grid(n)` for panels. Title, labels, legend always.
- Code cells ≤ 30 lines.
- Commit per notebook. No batch commits of unvalidated work.
