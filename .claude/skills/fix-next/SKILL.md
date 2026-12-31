---
name: fix-next
description: One more revision for a built ml-algorithms-labs notebook that still carries reviewer findings — the next in build order (earliest first) — through a fresh builder on its standing findings → gates → a fresh reviewer's check of that revision → review cell replaced or cleared → ledger → commit. Optional count argument; for runs, SKILL=fix-next scripts/run.sh N gives each notebook a fresh session.
---
# /fix-next [N]

Run this loop N times (default 1). Every notebook taken counts toward N, whatever came of it.

The build gave each notebook one revision; what its second review still found stands in its review cell. This pass gives
each such notebook one more revision, aimed at those findings only, and one check of that revision. Then the review cell
holds what is left: cleared on PASS, replaced on REVISE. There is no further round in this pass. Status stays `built`
throughout: only a person's `/skeptic` PASS makes a notebook `accepted`.

The fix pass keeps its own records, apart from the build's, because three notebooks (29.06.01, 33.01.01, 33.05.01) read the
build's record as their data:
- **Log:** `learn/FIXLOG.md`, one line per step. Never write to `learn/LOOP.md`.
- **Digest:** `learn/fixes.md`, via `ledger.py digest-add --to learn/fixes.md`. Never write to `learn/digest.md`.
- **Ledger:** `ledger.jsonl` rows with `--by fix`. `next.py --fix` skips a notebook whose latest row is a fix row, so each
  notebook is taken once.
- The notebooks whose dataset is `ledger` are not offered (`next.py --fix` leaves them out without `--meta`). Fixing one
  means re-running it on a record this pass changes, so a person decides when; do not pass `--meta` unless Ross says so.

Stop rules:
- `learn/HALT` stops this run and every later one until a person clears it. Never clear, create or remove it yourself.
- Two reverts in a row (step R): stop the run and report both. Do not go on to a third notebook.
- The Mac unplugged at 6% or less: at the next step boundary, append a `PAUSED` line to `learn/FIXLOG.md` naming the step to
  resume at, stop every process you started, and stop.
- A usage limit: the work is on disk; the next session resumes at step 0.

This session launches, validates, records and commits. It does not do the builder's or the reviewer's work:
- **The launch lines below are the whole brief.** The builder's own brief holds the revision rules (scope, re-execution,
  output comparison, W2, the review cell, teach-back placeholders, `shared/methods` functions keep their results).
- **No heartbeats, cron jobs or status checks.** A subagent or background command that finishes wakes this session by itself.
- **`learn/FIXLOG.md` gets one line per step**, appended in the same command as the step it records (with
  `pmset -g batt | grep -Eo '[0-9]+%; [a-z ]+'`), ending with where to resume.
- **Reviewer output goes by file, never retyped.**
- **Between steps, say nothing** beyond the report at the end.

0. If `learn/HALT` exists, print it and stop. If the last line of `learn/LOOP.md` does not say the build loop is finished or
   paused, another session may be building: stop and say so. If `git status` shows uncommitted work and
   `scratch/<id>/pre-revision.ipynb` exists for the id in the last lines of `learn/FIXLOG.md`, a fix was interrupted: resume
   at the step those lines name (a builder that cannot be reached is relaunched fresh with step 3's launch line, after
   `cp scratch/<id>/pre-revision.ipynb <path>`). Any other uncommitted work: stop and say what it is. Otherwise go on.
1. `python scripts/next.py --fix --json` → path, id, title, standing (the number of findings now in its review cell). On
   `NONE`, report `fix pass: none left` and stop.
2. Set up, in one command: `rm -rf scratch/<id> && mkdir -p scratch/<id> && date +%s > scratch/<id>/.t0 &&
   python scripts/review.py <path> --print > scratch/<id>/standing.txt && cp <path> scratch/<id>/pre-revision.ipynb`.
   B = the standing count from step 1.
3. Launch a fresh **builder** subagent with exactly: "Revise `<path>`. Findings: `scratch/<id>/standing.txt`. Pre-revision
   copy: `scratch/<id>/pre-revision.ipynb`. Scratch: `scratch/<id>/`." Wait for its gate ledger.
4. Checks:
   - `python scripts/validate.py <path> --execute`. If any ✗, send the ✗ lines to the SAME builder (SendMessage) once and
     validate again. Still ✗ → step R. W2 printed: send it to the same builder to cut; that alone is not a second pass.
   - If `git status` shows `shared/` or `tests/` changed: `.venv/bin/ruff check shared datasets scripts` and the full
     `python -m pytest -q tests`. A failure goes to the same builder once; still failing → step R.
   - `git status` must show nothing outside the notebook, `shared/methods/`, `tests/test_methods.py` and
     `learn/queue/<id>.quiz.md`. Anything else → step R.
5. Launch a fresh **skeptic** subagent with exactly: "Skeptic review of `<path>`. Round 2: the round-1 findings are in
   `scratch/<id>/standing.txt` and the notebook before the revision is `scratch/<id>/pre-revision.ipynb`. Write your output
   to `scratch/<id>/check.txt`." Read VERDICT from that file.
6. Review cell: on PASS, `python scripts/review.py <path> --clear`; on REVISE,
   `python scripts/review.py <path> --findings scratch/<id>/check.txt`. Then `python scripts/validate.py <path>` (G16).
   A = the number of F-lines in check.txt (0 on PASS).
7. Digest: `python scripts/ledger.py digest-add --to learn/fixes.md --id <id> --summary "fix: <B> → <A> standing; <which
   of the B were fixed, which stand, what is new>" --lesson "<one sentence: the general mistake behind what still stands>"
   scratch/<id>/check.txt scratch/<id>/standing.txt`. A lesson general and not already in `learn/LESSONS.md` is merged into
   its closest bullet; the file stays at 25 bullets.
8. `python scripts/tokens.py --id <id>` → `subagents <n>`, `main <n>`. Then `python scripts/ledger.py add --id <id> --path
   <path> --by fix --attempt <builder passes that changed the notebook> --verdict BUILT --gates "<✓>/<✓ + ✗> pass" --skeptic
   <PASS|REVISE> --findings-standing <A> --findings "<check.txt's F1;F2;F3, or empty>" --tokens <subagents> --tokens-main
   <main> --seconds <now − scratch/<id>/.t0>`.
9. `python scripts/little_book.py`. Then `git add <path> learn/ shared/methods/ tests/test_methods.py ledger.jsonl LEDGER.md
   LITTLE_BOOK.md` and commit `fix(<id>): <B> → <A> reviewer findings standing` (with the attribution trailer). Then
   `git fetch -q origin`; if behind, `git pull --rebase -q`; `git push -q origin main` (never force). Then
   `rm -rf scratch/<id>`.
10. If `learn/HALT` now exists, print it and stop.

R. Revert (gates or tests still failing after the builder's second pass, or a change outside scope): put back what this fix
   changed: `cp scratch/<id>/pre-revision.ipynb <path>` and `git checkout -- shared/methods tests/test_methods.py`, and
   `git checkout -- learn/queue/<id>.quiz.md` if it is tracked. `git status` must then show only learn/FIXLOG.md. Run
   `python scripts/validate.py <path>`: it passes, as it did before. Then `ledger.py add ... --by fix --attempt <passes>
   --verdict BUILT --gates "<the failing ledger's counts>" --skeptic n/a --findings-standing <B> --findings "fix reverted:
   <the failing gate or test names>"`. Commit with `git add learn/ ledger.jsonl LEDGER.md`, message `fix(<id>): reverted — <B> reviewer findings still standing`. The notebook
   keeps its review cell and is not offered again in this pass.

Report one line per notebook: `<id> fix <B>→<A> attempts=<n> check=<PASS|REVISE|reverted>`. On `NONE`: `fix pass: none
left`. Nothing else.
