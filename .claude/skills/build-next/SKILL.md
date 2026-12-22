---
name: build-next
description: Build the next unbuilt ml-algorithms-labs notebook through builder → validate → skeptic → one revision by a fresh builder → skeptic on the revision → review cell → ledger → commit. BUILT is the gates; the reviewer's remaining findings travel with the notebook. Optional count argument; for runs, scripts/run.sh N gives each notebook a fresh session.
---
# /build-next [N]

Run this loop N times (default 1). Every notebook attempted counts toward N, whatever its verdict.
For more than one notebook, `scripts/run.sh N` is the way: it starts a fresh session for each, so no notebook pays to carry
the last one's context. Nothing the loop needs lives in this session; it is all on disk.

BUILT means every gate passes. The reviewer bounds, it does not block: it gets one revision round, and whatever it still
finds after that is written into the notebook as its last cell, tagged `review`, and into the digest. BLOCKED means a gate
still fails after two builder attempts, or a dependency cannot be installed — nothing else.

Stop rules:
- With N given, BLOCKED does not stop the run: the notebook is committed (step 11) and the loop moves to the next stub.
- `learn/HALT` stops this run and every later one until a person clears it with `ledger.py clear-halt`. Never clear or remove it yourself.
- The Mac unplugged at 6% or less: at the next step boundary, append a `PAUSED` line to `learn/LOOP.md` naming the step to resume at, stop every process you started, and stop.

This session launches, validates, records and commits. It does not do the builder's or the reviewer's work:
- **The launch lines below are the whole brief.** No manifest restatement, generator probes, lessons or advice: the builder reads the manifest, the generator, `learn/LESSONS.md` and the digest itself.
- **No heartbeats, cron jobs or status checks.** A subagent or background command that finishes wakes this session by itself: wait for it.
- **`learn/LOOP.md` gets one line per step** — started, gates, each review round, revision, verdict, pause — appended in the same command as the step it records (with `pmset -g batt | grep -Eo '[0-9]+%; [a-z ]+'`), ending with where to resume. It is read only at step 0.
- **Reviewer output goes by file, never retyped.** The reviewer writes `scratch/<id>/round<n>.txt`; every later step reads that file.
- **Between steps, say nothing** beyond the report at the end.

0. If `learn/HALT` exists, print its contents and stop. If `git status` shows uncommitted work on a stub notebook, a run was interrupted: read the last lines of `learn/LOOP.md` for that id and resume at the step they name (a builder that cannot be reached is relaunched fresh with its step's launch line). Otherwise go on.
1. `python scripts/next.py --json` → path, id, title, teachback.
2. `rm -rf scratch/<id> && mkdir -p scratch/<id> && date +%s > scratch/<id>/.t0` — this run's scratch, created fresh before the builder starts. Launch the **builder** subagent with exactly: "Build `<path>`. teachback=<flag>. Scratch: `scratch/<id>/`." — the agent's own model, for every tier. Wait for its gate ledger. That is builder attempt 1.
3. Gates: `python scripts/validate.py <path> --execute`. If any ✗, send the ✗ lines to the SAME builder (SendMessage) once — builder attempt 2 — and validate again. If a gate still fails → BLOCKED (go to step 8). A dependency that cannot be installed → BLOCKED. If W2 is printed (prose over 1,500 words outside the explainer), send the W2 line to the same builder to cut before review, with any ✗ lines or alone; that alone is not a new attempt, and a W2 that remains is not a block.
4. Launch the **skeptic** subagent (fresh) with: "Skeptic review of `<path>`. Round 1. Write your output to `scratch/<id>/round1.txt`." Read VERDICT from that file. If PASS → step 7 with no findings standing.
5. If REVISE: `cp <path> scratch/<id>/pre-revision.ipynb`. Launch a NEW **builder** subagent — fresh, never the one from step 2 — with exactly: "Revise `<path>`. Findings: `scratch/<id>/round1.txt`. Pre-revision copy: `scratch/<id>/pre-revision.ipynb`. Scratch: `scratch/<id>/`." Its own brief holds the revision rules: the F-lines only (a U-line is never a revision), their cells plus every cell whose numbers derive from an output the revision changes, a fresh execute and an output comparison if code changed, no other cell, W2 clear at the end. Then gates as in step 3, with this builder: `validate.py` runs on the whole notebook, so G15 traces every number in every cell, not only the cells in scope. A gate failure gets one more pass from this builder; a second → BLOCKED.
6. Launch the **skeptic** again (fresh, a new subagent) with: "Skeptic review of `<path>`. Round 2: the round-1 findings are in `scratch/<id>/round1.txt` and the notebook before the revision is `scratch/<id>/pre-revision.ipynb`. Write your output to `scratch/<id>/round2.txt`." There is no second revision: its F-lines are the findings that stand.
7. Standing findings. If step 6 returned REVISE, run `python scripts/review.py <path> --findings scratch/<id>/round2.txt`: it appends the last cell, markdown, tagged `review`, headed "## Reviewer's findings", dated, the F-lines verbatim with their evidence (U-lines dropped). Then `python scripts/validate.py <path>` — G16 checks the cell is last and not empty. N = the number of findings standing (0 if a review returned PASS).
8. Digest: `python scripts/ledger.py digest-add --id <id> --summary "<verdict; N standing (which, from which round); one sentence on what the notebook does>" --lesson "<one sentence: the general mistake behind the standing findings>" scratch/<id>/round2.txt scratch/<id>/round1.txt` (the round files that exist, newest first; for BLOCKED, the ✗ lines in a file). It puts the entry at the top of `learn/digest.md` with every round's F- and U-lines verbatim. If the lesson is general and not already in `learn/LESSONS.md`, add it there as one bullet; keep that file to 25 bullets by merging or dropping the least general.
9. `python scripts/tokens.py --id <id>` → `subagents <n>` and `main <n>`. Then `python scripts/ledger.py add --id <id> --path <path> --attempt <builder attempts> --verdict <BUILT|BLOCKED> --gates "<✓ count>/<✓ + ✗ count> pass" --skeptic <PASS|REVISE|n/a> --findings-standing <N> --findings "<the standing F1;F2;F3…, or the ✗ lines from validate.py if the gates blocked it>" --tokens <subagents> --tokens-main <main> --seconds <now − scratch/<id>/.t0>`. Builder attempts count every builder pass that changed the notebook: the build, a gate fix, the revision. Once the row is written, `ledger.py add` itself writes `learn/HALT` if the last two ledger rows overall, from any run, are BLOCKED.
10. Set status from the verdict — `built` on BUILT, `blocked` on BLOCKED: `python -c 'import json,sys;p,s=sys.argv[1:];nb=json.load(open(p));nb["metadata"]["ml_mastery"]["status"]=s;open(p,"w").write(json.dumps(nb,indent=1,ensure_ascii=False))' <path> <built|blocked>`
11. `python scripts/little_book.py`, then commit either verdict with `git add <path> learn/ library/briefs/ shared/methods/ tests/test_methods.py ledger.jsonl LEDGER.md LITTLE_BOOK.md`, then:
    - BUILT, none standing: `git commit -m "nb(<id>): built — PASS G1–G16, skeptic PASS"`
    - BUILT, N standing: `git commit -m "nb(<id>): built — <N> reviewer findings standing"`
    - BLOCKED: `git commit -m "nb(<id>): <title> — BLOCKED attempt <n>"` — a failed attempt is a result; the ledger row must point at a commit that holds it.

    Then `rm -rf scratch/<id>`, whatever the verdict. Nothing in it is committed (`scratch/` is git-ignored).
12. If `learn/HALT` now exists, print it and stop, whatever is left of N. Step 11 has already committed it with the notebook, so the halt is in `git log` too.

Report one line per notebook: `<id> <verdict> attempts=<n> skeptic=<last verdict> standing=<N>`. If `learn/HALT` stops the run, one more line: `stopped: learn/HALT`. Nothing else. Do not summarise the notebook. Do not suggest what to build next.
