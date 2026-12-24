# Harness

How the notebooks get built: the loop, the agents, the gates, and the learning cadence that runs alongside. Companion to `AGENTS.md`, which governs what a notebook is; this document governs how the loop runs. Design decisions are numbered from D-1 and recorded inline with their reasoning; §9 records the revision of 30 Nov 26 that shrank the notebook to seven parts.

## 1. Origin and what was kept

The design borrows from the "AI research desk" pattern — a lead that plans, agents that run tests, a sceptic that tries to break every result, a ledger that remembers what failed. Stripped of its product, four mechanisms survive scrutiny and three do not.

| Mechanism | Kept | Form here |
|---|---|---|
| Fixed verdict contract — the verdict is computed, never argued | Yes | `scripts/validate.py` returns BUILT, REVISE or BLOCKED |
| Role separation — the agent that built the work never grades it | Yes | a reviewer in a fresh context that has not seen the build |
| Ledger memory — every attempt logged with its verdict; a failure is a result, not retried without a new reason | Yes | `ledger.jsonl` and `LEDGER.md`; three failures block the notebook until the manifest changes |
| Sweep, never guess — one configuration proves nothing | Already present | the manifest's pre-registered experiments require sweeps and failure modes |
| A lead that plans | No | the manifest is the plan and `scripts/next.py` is deterministic; a planning agent generates work, which is the drift the harness exists to prevent |
| A librarian | No | each notebook's `study:` and `refs:` are set in advance |
| A scout that checks data first | No | the generators are proven once, in `tests/` |

**D-1.** Two agents — a builder and a reviewer — and nothing else. Each additional seat is a place for process to begin producing tasks. Two is the minimum that gives role separation.

**D-2.** The reviewer bounds; it does not block. It may output only PASS, or REVISE with at most three substantiated findings, scoped to the notebook in hand. A REVISE earns one revision round; the findings a second review still raises stand in the notebook's last cell and in the digest, and narrow what the notebook may be taken to show. A reviewer that can say "a notebook on X is also needed" is a planner by another name. It may also mark a named check `Unknown — <what it would need to decide>`: the Unknown goes to the digest, never to the notebook, and never forces a revision, so the reviewer is not pushed to guess a finding or a pass.

## 2. The loop

```
next.py ──> stub ──> builder ──> validate.py ──> reviewer ──> builder ──> validate.py ──> reviewer ──> review cell ──> ledger ──> commit
                        ^            |  FAIL       REVISE: one     once                  findings that remain
                        └────────────┘             revision round                        stand in the notebook
                  one more builder attempt; a gate still failing is BLOCKED
```

| Verdict | Meaning | Decided by | Then |
|---|---|---|---|
| BUILT | every gate passes | the validator | reviewer once; on REVISE one revision round and the reviewer once more; findings that remain are appended verbatim as the last cell, tagged `review`, and to the digest; status `built`; ledger `findings_standing: N`; committed `nb(<id>): built — N reviewer findings standing`, or `PASS G1–G16, skeptic PASS` when none |
| REVISE | the reviewer has one to three substantiated findings | the reviewer | one revision round with the same builder, re-auditing every sentence in the parts the findings touch; never terminal, never a block |
| BLOCKED | a gate still fails after two builder attempts, or a dependency cannot be installed | the validator, through the loop | status `blocked`; committed `nb(<id>): <title> — BLOCKED attempt N`; with a count the run moves to the next stub, unless this row wrote `learn/HALT` |
| ACCEPTED | a person's `/skeptic` PASS on a built or blocked notebook, every gate passing | a human, through `/skeptic` | status `accepted`; the review cell removed (its findings stay in the digest); ledger `by=human`; treated as built, counted apart |

**D-17.** BUILT is the gates; the reviewer's remaining findings travel with the notebook instead of blocking it. — The exemplar went three review rounds and drew nine substantiated findings, every one about reasoning (an untested cause, a figure read selectively, a qualifier wrong in its exceptions) and none a number G15 could catch; each round fixed its three and the next found three more. A reviewer that can always find three more is not a stop condition. What it can do is narrow what may be claimed, and a notebook that carries its own critique tells the reader exactly where to doubt it.

**Stopping.** A run given a count stops when the count is spent or when `learn/HALT` exists. `ledger.py add` writes that file as soon as the last two ledger rows, from any run, are BLOCKED, naming both notebooks, what failed and the time. `/build-next` and `scripts/loop.sh` check for it before anything else, so it stops every later run and every later `/loop` firing until a person clears it with `python scripts/ledger.py clear-halt "<what you did>"` (GETTING_STARTED E1). Clearing is a ledger row of its own, `halt_cleared` by a human, and it resets the window: only rows after the last one count, so a single BLOCKED after a clearing does not halt and two in a row do. The halt is cleared only by a person at a terminal: sessions are denied the command, so `by: human` on a halt_cleared row is enforced, not requested, and `clear-halt` itself refuses unless its stdin is a terminal, which a session's commands do not have. Every notebook attempted counts toward the count. `scripts/loop.sh` applies the same rules in T0.

**D-3.** The validator runs before the reviewer, so the expensive model is not spent on a notebook with no figures.

**D-4.** Revisions return to the same builder context rather than a fresh one; the notebook is already loaded.

**D-7.** A BLOCKED notebook is committed exactly as a BUILT one is. A failed attempt is a result, not an absence: the ledger row and the digest findings describe a notebook, and the ledger must point at a commit that holds it as the reviewer saw it. Left uncommitted, its quiz and digest entry are swept into the next notebook's commit under the wrong id, and the notebook itself survives only as a dirty file that a reset discards. So the stop comes after the commit, never before it: when the row is the second BLOCKED in a row, `learn/HALT` goes in that same commit, and the morning reader sees it in `git log` as well as on disk. Clearing is committed the same way, on its own: `ledger.py clear-halt` writes its row, removes the file and commits just those as `halt cleared: <reason>`, and the window for the next halt starts after that row.

**D-8.** `/build-next N` is not wrapped in `/goal`, because BUILT is decided by the ledger row, not by an evaluator model.

**D-9.** No Stop hook. The skill already runs the validator before the reviewer, and a second route to the same gate is process weight.

**Human acceptance.** A BLOCKED or BUILT notebook may be edited by hand. `/skeptic <path>`, typed by a person, with a PASS verdict and validate.py passing makes it ACCEPTED: the review cell is removed, status `"accepted"`, a ledger row with verdict ACCEPTED, `findings_standing: 0` and `by=human` (`ledger.py add` refuses ACCEPTED without `--by human`), `scripts/little_book.py`, and a commit `nb(<id>): <title> — ACCEPTED by human, skeptic PASS`. A REVISE on a built notebook replaces its review cell with the new findings and leaves it built. Only the /skeptic skill does either. Accepted counts as built for validate.py (`--built-only`), the Little Book and G12, and `next.py` never selects it; the ledger counts it apart from BUILT so that pass^1 and pass@3 measure the agents, not the hand-fix.

## 3. Three configurations, tried in order

**T0 — headless.** `scripts/loop.sh N` makes one `claude -p` call per notebook, gates it, records it, commits it. No agents, no reviewer. This measures the floor: whether one prompt plus `AGENTS.md` plus the stub produces a gate-passing notebook, and at what cost in tokens and time.

**T1 — agents.** `/build-next` in Claude Code runs the full loop: `.claude/agents/builder.md` fills the stub, the validator gates it, `.claude/agents/skeptic.md` reviews it in a fresh context, the ledger records the outcome, the notebook is committed. Every builder runs on the stronger model; there is no routing by tier (§9). This is the working configuration and the whole interface is one command.

**T2 — parallel seats.** Notebooks are independent by construction, so several builders can run in separate git worktrees on separate modules, each with its own queue: `next.py --module NN`, or a lane, the id prefixes in that worktree's git-ignored `scratch/lane` (`--module` overrides it). Three lanes run now: lane A is the interactive `/build-next` session on `main`; lane B is `scripts/run.sh` in `../lane-b` on branch `lane-b`; lane C is `scripts/run.sh` in `../lane-c` on branch `lane-c`. The notebooks are disjoint, but every build also edits shared files, so each has one merge rule:
- `.gitattributes`: `merge=union` (both sides' new lines kept) for `ledger.jsonl`, `learn/LOOP.md`, `learn/LESSONS.md`, `learn/digest.md` and `tests/test_methods.py`; `merge=ours` for `LEDGER.md` and `LITTLE_BOOK.md`, which are regenerated after the merge.
- In every clone, `git config merge.conflictStyle diff3` and `git config merge.ours.driver true`. Without diff3, git refines a union hunk by matching the two sides' shared lines, which loses blank lines between digest entries or interleaves them, and it reports no conflict.
- `shared/methods/__init__.py` finds its modules itself (pkgutil), so adding a module edits no shared list.
- `run.sh` exports `CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS=0`: a headless session otherwise stops its subagents after 10 minutes, and with them every builder.
- `tests/test_harness.py` tests the lane filter and three branches merged one after the other (lane B, then lane C, then lane B again after its fast-forward), each build adding a digest entry, a ledger row and a test.

*Merge*, when a lane-B or lane-C batch is done — only between lane A's notebooks, with `main` clean and that lane's own `run.sh` finished; the other lane's `run.sh` may keep running. One lane at a time: merge, check, commit, push and fast-forward it before starting on the other. Below, `lane-x` and `../lane-x` are the finished lane's branch and folder.
1. `git merge --no-ff --no-commit lane-x`.
2. `python scripts/ledger.py summary`, then `python scripts/little_book.py`.
3. Trim `learn/LESSONS.md` to 25 bullets, then `git add -u`.
4. Check that no test name appears twice in `tests/test_methods.py`; run the full tests and `python scripts/validate.py --all --built-only`.
5. If all pass: commit, push `main`, then `git -C ../lane-x merge --ff-only main`. Otherwise `git merge --abort` and tell Ross. If both lanes added different functions to one module, keep both; if they wrote the same name differently, abort and ask.
6. Write that lane's next batch to `../lane-x/scratch/lane` and start it. A batch whose prerequisite modules are not yet built and merged waits until they are. A lane that runs out of work waits for the lane it needs; it never takes another lane's notebooks.

*Stops.* `learn/HALT` in any lane stops that lane; the file stays and is not merged, and Ross is told. Any other early stop of a lane's `run.sh` (`../lane-x/scratch/run/run.log`): start the same command again, which resumes from `learn/LOOP.md`; if it stops twice in a row without a commit, leave it and tell Ross. "Pause" and "carry on" from Ross mean every lane; after he uses a usage reset, restart lane B's and lane C's `run.sh`, which may be sleeping until the old reset time. Nothing else is committed in `../lane-b` or `../lane-c` while `run.sh` runs there, a lane is never merged or fast-forwarded while its own `run.sh` runs, `lane-b` and `lane-c` are never pushed, and there is no fourth lane. When every lane is done and merged, each notebook built since the lanes started (23 Dec, `2fd3a4b`) that quotes a wall-clock time is listed and re-run alone, with no other lane running: timings measured beside other lanes are slowed by them. Prose or figure titles that no longer match are corrected and validated, and each notebook is committed on its own. Then the build-last notebook follows, then both worktrees, the `lane-b` and `lane-c` branches and `scratch/lane` are removed.

**D-5.** Parallelism is permitted; a coordinator is not. If two seats ever need to talk, the design is wrong.

**Unattended.** Overnight runs are local: `claude --permission-mode auto`, then `/loop 90m /build-next 2` with `caffeinate` holding the machine awake (GETTING_STARTED Part F). `/loop` needs the session open and expires after seven days. The count bounds one firing, not the night. `learn/HALT` is what stops a bad night, because it outlives the firing that wrote it. The ledger and the learning queue are what a returning reader sees in the morning.

### Why no coordinator works

Heylighen (2016; `library:heylighen2016`) defines stigmergy as coordination through traces left in a shared medium rather than messages between agents. That is this harness exactly: builder and reviewer never address each other; they read and write the repository — stub, notebook, ledger, digest, next stub. A coordinator would be a second medium competing with the first. Test H11 enforces it: no agent file may name another agent.

Anthropic's *Building effective agents* (`library:anthropic2024`) describes the builder–reviewer pair as an evaluator–optimiser loop and recommends one further pattern, routing by task type. `/build-next` routed by tier until both first attempts failed on Tier-1 notebooks, which routing had sent to the weaker model; it no longer routes (§9).

## 4. Learning alongside the build

The author is learning the material while the machine writes it. Three mechanisms fall out of the loop without extra prompts.

**Quiz per notebook.** The builder's last act is `learn/queue/NN.MM.KK.quiz.md`: five questions derived from the notebook's explainer, by-hand example and experiment results, a sixth where a paper is being reproduced — *what did the paper claim that this synthetic reproduction could not test?* — each with a two-step hints ladder. Score is correct answers less half a point per hint, recorded in the ledger (Nori et al. 2025, *Sequential Diagnosis*: accuracy and the cost of information requested).

**Reviewer digest.** The reviewer's substantiated findings accumulate in `learn/digest.md`, newest first. Each is a place a strong model got the technical register subtly wrong or let a clinical reading overclaim. Read in sequence they form a syllabus of real pitfalls.

**Teach-back on the jagged edge.** Where the reviewer last returned REVISE on a topic — and otherwise every fifth notebook — the builder leaves the explainer's plain-language paragraph blank. The author writes it; `/skeptic` grades it against the developer and technical registers. Dell'Acqua et al. (2023) showed that model capability has a jagged edge across tasks that look equally hard; those edges are where a human explanation is worth most.

**The Little Book.** `scripts/little_book.py` stitches every built notebook's plain paragraph and its one central figure into `LITTLE_BOOK.md`, in build order, after Fleuret (2024). It is regenerated on every build and is the thing to read away from a screen.

**The closing notebook.** `29.meta.1` is built last, from the ledger and digest, as data: which methods the builder got wrong first time, which registers slipped, where clinical readings overclaimed. Donoho's sixth division — science about data science — applied to the repository itself.

**D-6.** Learning artefacts are written by the builder in the same run, not by a third agent. A tutor agent would begin proposing curricula.

**D-10.** Findings that recur in `learn/digest.md` become one line in `AGENTS.md` or `builder.md`, decided by a human after each multi-notebook run, never by the loop.

Morning cadence, fifteen minutes: read the ledger, take the quizzes, read the digest, record the scores. The build continues whether or not this happens; the learning compounds if it does.

## 5. The prompt set

| Prompt | Effect |
|---|---|
| `/build-next` | one notebook through the full loop |
| `/build-next N` | N notebooks in sequence; BLOCKED is committed and the run moves on; `learn/HALT` stops it |
| `/loop 90m /build-next 2` | overnight, local: `/build-next 2` every 90 minutes while the session stays open; expires after seven days |
| `/skeptic <path>` | the reviewer alone, on any notebook including one edited by hand |
| `claude -p "Read AGENTS.md. Build <path> in place; then run python scripts/validate.py <path> and fix failures."` | the headless floor, no agents |

If a sixth kind of prompt becomes necessary, the need belongs in the manifest or `AGENTS.md`, not in a prompt.

## 6. Tests

| Test | Condition | Configuration |
|---|---|---|
| H1 | `next.py` returns `00.01.01` on a fresh scaffold | T0 |
| H2 | `loop.sh 1` produces a notebook passing every gate, G1–G15, at first attempt | T0 |
| H3 | the same notebook re-executes clean (`validate.py --execute`) | T0 |
| H4 | the ledger holds one line with attempt 1 and token and time fields populated | T0 |
| H5 | `/build-next` runs builder, validator, reviewer and commit with no human input | T1 |
| H6 | the reviewer, given a notebook with a planted false technical claim, returns REVISE naming it | T1 |
| H7 | after the exemplar 00.01.01 passes and a person has read it, `/build-next 5` over the next five Tier-1 stubs, each a seven-part notebook with G12 and G15 binding, yields at least four of five BUILT, none BLOCKED: the test for unattended running. Beside it, pass^1 for the five: — (not yet run) | T1 |
| H8 | median tokens per BUILT notebook under 150k; median wall time under twelve minutes | T1 |
| H9 | two worktree seats on modules 04 and 05 complete three each and merge cleanly | T2 |
| H10 | the overnight `/loop` produces at least three BUILT lines by morning | unattended |
| H11 | no agent file names another agent | `tests/test_harness.py` |
| H12 | every live gate fails on its planted defect, and the built 00.01.01 passes them all | `tests/test_gates_detect.py` |

H1, H11 and H12 are automated. H2–H4 are the first evening's work; H5–H8 the first week; H9–H10 only if H7 holds.

**pass^1 beside H7.** H7 decides whether the loop may run unattended; pass^1 for the same five, from `python scripts/ledger.py summary`, decides what comes next. 4–5 → the overnight loop (GETTING_STARTED Part F); 3 → fold the digest into `builder.md` (D-10), five more watched, then overnight; 0–2 → rework the builder brief before any further run. Overnight still needs H7, which pass^1 alone does not give: four first-time passes and one BLOCKED is pass^1 4 but fails H7. The summary counts pass^1 over every notebook with a row, so the five's figure is its BUILT-at-first-attempt count after the run less the count before it.

## 7. Components

```
scripts/contract.py          the seven parts and their cell tags; read by scaffold.py and validate.py
scripts/execute.py           runs a notebook in place with nbclient and prints every output
scripts/review.py            writes, replaces or clears a notebook's review cell — its reviewer's standing findings
scripts/next.py              next stub in build order; --module; teach-back flag
scripts/loop.sh              T0 loop
scripts/ledger.py            ledger.jsonl and LEDGER.md
scripts/little_book.py       LITTLE_BOOK.md
.claude/agents/builder.md    the builder
.claude/agents/skeptic.md    the reviewer: fresh context, PASS or REVISE with at most three findings, named checks
.claude/skills/build-next/   the loop as a slash command
.claude/skills/skeptic/      the reviewer as a slash command
learn/                       quiz queue, digest, quiz template; HALT when the build has stopped
shared/methods/              the maths the notebooks call, tested against hand-derived values
```

## 8. Risks

| | Risk | Mitigation |
|---|---|---|
| R1 | Reviewer drift — the reviewer tries to be helpful and suggests additions | forbidden in the agent file; output truncated to three findings; the phrase "could also" in the digest is the leak to watch for |
| R2 | Gate gaming — five trivial plots satisfy the visual count | the reviewer's brief asks whether each figure carries the argument; a specific abstention is a legal alternative to padding (Kalai et al. 2025) |
| R3 | Register collapse — the plain register drifts into developer prose with analogies attached | the reviewer tests the plain paragraph against a reader with no background, first time |
| R4 | Clinical overclaim — a clinical reading implying a synthetic result transfers to practice | the reviewer's LEVEL check (the results and the clinical cell claim only synthetic-mechanism correctness) and FORMULA check (the "must not conclude" clause is specific to this notebook's method and dataset, not boilerplate), with PROSPECTIVE: the result is retrospective and synthetic and the bar is prospective (Rajpurkar et al. 2022) |
| R5 | Cost runaway when unattended | `/build-next` and `loop.sh` take a count, but `/loop` re-fires them, so the count does not bound a night; two BLOCKED ledger rows in a row write `learn/HALT`, which stops every later firing until a person clears it; a night that keeps building is bounded only by closing the session or the seven-day expiry; the ledger tracks tokens, and weekly usage % is recorded before and after a run (GETTING_STARTED C4) |

## 9. The seven-part revision (30 Nov 26)

Two of two first attempts under the old contract ended BLOCKED (00.01.02, 00.01.03; `learn/digest.md` rounds 1–7). Neither failed on code. Both failed on prose that outran the evidence: a number no cell printed, a cause no cell tested, a term no plain paragraph defined, a title stating what theory predicts rather than what the run measured. The harness stayed; the contract shrank.

**D-11.** One notebook per method, at most three experiments and five figures (`curriculum/MERGES.md`) — every claim is a place to be wrong, and the failed notebooks carried more claims than a reviewer could clear in two rounds.
**D-12.** A notebook is seven tagged parts: hook, explainer, by-hand, experiments, failure, clinical, references — objectives, the RFI block, connections and takeaways were prose that no gate or reader could check against anything.
**D-13.** G12 and G15 are mandatory: outputs saved from one top-to-bottom run, and every number in the prose equals one an output shows — every wrong number the reviewer found was one no cell had printed.
**D-14.** The maths lives in `shared/methods`, each function tested against a value derived by hand — a method derived once and tested cannot be re-derived wrongly inside each notebook.
**D-15.** The builder runs on the stronger model for every tier, executes before it writes, and writes from the outputs only — the failures were in Tier-1 prose, which tier routing had given to the weaker model.
**D-16.** A REVISE re-audits every sentence in each part its findings touch, and an exemplar passes the loop before anything loops — fixing only the named sentence left its neighbours wrong round after round, and a passing notebook teaches the pattern better than a brief.
