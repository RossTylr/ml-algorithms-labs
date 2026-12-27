# ml-algorithms-labs

A curriculum of machine-learning algorithms, each taught through a clinical problem. Thirty-four modules, 210 notebooks — one per method — each in seven parts, every number in its prose traced to an output, and gated by a validator rather than by opinion.

Built and maintained by Ross Taylor as a working health-data-science reference and a structured route through the field. Synthetic data throughout; nothing here is, or derives from, a real patient record.

## Premise

Most machine-learning curricula teach the algorithm and then attach a toy example. This one starts from the clinic. Each notebook poses one of five questions — does this patient have the condition; what should be done and what will follow; did the intervention work and for whom; can the system run safely at scale; does it hold under austerity and a hostile clock — and answers it with one method on data whose generating mechanism is known. Because the mechanism is known, every method can be checked against the truth rather than against a benchmark score.

The military-medicine thread is woven through the other modules rather than isolated: triage imbalance, casualty-evacuation reinforcement learning, offline note models, deployed monitoring, facility placement.

## How a notebook reads

Seven parts, in the same order every time.

1. **Hook** — the clinical question in two sentences, with its priority band and its goal (predict, explain or decide).
2. **Explainer** — the method explained once, three ways, side by side:

   | Register | Written for | Sounds like |
   |---|---|---|
   | Plain | a nurse, a section commander, a manager | an analogy that works first time, with no undefined term |
   | Developer | an engineer new to ML | pseudocode, the API, cost in time and memory |
   | Technical | a postgraduate or a paper reader | notation, the objective, the assumptions, convergence |

3. **By hand** — the method on ten patients or fewer, worked through in the text and confirmed by the code beneath it.
4. **Experiments** — at most three, pre-registered in the manifest; each is a heading, its code, and what the output shows.
5. **Where it breaks** — the method pushed until it fails on this generator, and why.
6. **Clinical reading** — the results, what a clinician would do differently, what they must not conclude, and the reminder that the result is retrospective and synthetic and the bar for practice is prospective.
7. **References.**

Every notebook ends with its reviewer's standing findings: whatever the review still finds after one revision round is the last cell, verbatim and dated.

The code comes first and is run top to bottom; the prose is written from what it printed. Every number in the prose is one an output shows, at the digits shown, and the validator checks it. The from-scratch maths lives in `shared/methods`, tested against values worked out by hand, so a notebook calls it rather than re-deriving it.

Where a notebook recreates a known study it says so, as "in the spirit of", on synthetic data, with no claim to the paper's figures.

## Structure

| Area | Modules | Status |
|---|---|---|
| Foundations | 00 mathematics, 01 programming, 02 statistics, 03 data engineering | Tier 1 |
| Core supervised | 04 regression, 05 classification, 06 ensembles, 29 evaluation | Tier 1 |
| Unsupervised | 07 clustering, 08 dimensionality reduction, 09 association, 10 anomaly, 11 density, 12 text, 13 graphs, 14 semi-supervised | Tier 2–3 |
| Deep learning | 15 foundations, 16 CNNs, 17 sequences, 18 transformers, 19 generative, 20 GNNs | Tier 2–3 |
| Advanced | 21 reinforcement learning, 22 time series, 23 Bayesian, 24 graphical models, 25 meta-learning, 26 AutoML, 27 explainability, 28 specialised | Tier 2–3 |
| Evidence and deployment | 30 simulation, 31 evidence, deployment and trust, 32 clinical language models, 33 agents, simulators and foundation models | Tier 3 |

The full table is in [INDEX.md](INDEX.md). Tier 1 is built first.

## Datasets

All synthetic, seeded, and generated from a known mechanism in `datasets/`. Every numeric parameter behind them — prevalence, effect sizes, noise, mechanism coefficients, class counts — is listed in [datasets/ASSUMPTIONS.md](datasets/ASSUMPTIONS.md); none is doctrine or measured.

| Dataset | Use | What it holds |
|---|---|---|
| `screening` | diagnostics | biomarker panel with disease status; two strong markers, three weak, one collinear pair |
| `admissions` | treatment, operations | acute admissions with length of stay, readmission and mortality; repeat patients; one column that leaks by design |
| `trial` | efficacy | two-arm RCT with heterogeneous effect, adherence and censoring; true effect known |
| `vitals` | monitoring | hourly observations with labelled deterioration onsets and injected sensor faults |
| `prescribing` | treatment | medication baskets with comorbidities and adverse-event flags |
| `cohort` | population health | five latent risk segments |
| `notes` | text | template-generated triage notes with urgency and disposition |
| `referrals` | networks | clinician and team referral graph with site communities |
| `imaging` | vision | small lesion patches with ground-truth masks |
| `evac` | military thread | casualty-evacuation grid with terrain, threat lanes and a clock |
| `areas` | spatial | small-area counts with spatial and unstructured risk; facility sites |
| `ed_queue` | operations | emergency department attendance log; arrivals by hour, waits and treatment times for three clinicians |

`datasets.baselines` provides rule-based clinician proxies so that "better than a clinician" has a number.

## The library

A curated collection of papers underpins the curriculum (`library/`). Each notebook's `study:` field names the paper whose central figure it reproduces; `refs:` populate the References cell; the critique papers — on p-values, significance, the two cultures, GNN evaluation, time-series baselines, hallucination — are the reviewer's named checks. `library/INDEX.md` lists the catalogue and the two planning documents record how it was folded in. The first notebook to cite a `study:` paper reads its PDF and writes a short brief to `library/briefs/<key>.md`; every later notebook citing it reads the brief instead.

## Build process

The manifest `curriculum/curriculum.yaml` is the single source of truth. A script generates the tree and the stubs; a validator gates each notebook; a ledger records every attempt. There is no other process.

```
python scripts/scaffold.py                       # idempotent; stubs for anything missing
python scripts/next.py                           # next unbuilt notebook in build order
python scripts/execute.py <path>                 # run it top to bottom, save and print every output
python scripts/validate.py <path>                # gates G1–G15; --execute re-runs the notebook
python scripts/ledger.py summary                 # LEDGER.md
python scripts/little_book.py                    # LITTLE_BOOK.md from everything built
```

Gates: title metadata, the seven parts tagged and in order, setup and seed, three registers once in the explainer, rendered figure count, the clinical reading's four headings, no cross-notebook imports, saved output from one clean run, specific abstention, pre-registered experiments, every number traced to an output, one central figure. An abstention — a stated reason why a figure or experiment cannot be done honestly on synthetic data — is accepted by the gate; padding is not.

With Claude Code, `/build-next` runs the loop end to end: a builder fills the next stub, the validator gates it, a reviewer with no sight of the build attacks it, the ledger records the outcome, and the notebook is committed. `HARNESS.md` describes the design and the reasoning behind it.

## Quick start

```bash
git clone https://github.com/RossTylr/ml-algorithms-labs.git
cd ml-algorithms-labs
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements/dev.txt
python -m ipykernel install --user --name ml-algorithms-labs
pytest -q
python scripts/next.py
```

That is enough for the tests and the gates. To run every built notebook, use Python 3.12 or later and install `requirements/notebooks.txt` (on a Mac, LightGBM also needs `brew install libomp`); optional extras by topic are also in `requirements/`. Step-by-step instructions for the first session, including Claude Code in Cursor, are in [GETTING_STARTED.md](GETTING_STARTED.md).

## Layout

```
curriculum/curriculum.yaml   manifest
library/                     paper catalogue and planning documents
scripts/                     contract, scaffold, execute, validate, next, ledger, little_book, library
shared/methods/              from-scratch maths, one module per Tier-1 family, hand-derived tests
shared/                      plotting, evaluation, explanation, experiment, rl
datasets/                    generators, synthetic variants, clinician baselines
NN_module/MM_topic/KK.ipynb  notebooks
tests/                       generators, utilities, methods, gates, harness
```

## Licence

MIT.
