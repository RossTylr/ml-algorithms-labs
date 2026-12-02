---
name: build-next
description: Build the next unbuilt ml-algorithms-labs notebook through builder → validate → skeptic → one revision → skeptic → review cell → ledger → commit. BUILT is the gates; the reviewer's remaining findings travel with the notebook. Optional count argument.
---
# /build-next [N]

Run this loop N times (default 1). Every notebook attempted counts toward N, whatever its verdict.

BUILT means every gate passes. The reviewer bounds, it does not block: it gets one revision round, and whatever it still
finds after that is written into the notebook as its last cell, tagged `review`, and into the digest. BLOCKED means a gate
still fails after two builder attempts, or a dependency cannot be installed — nothing else.

Stop rules:
- With N given, BLOCKED does not stop the run: the notebook is committed (step 11) and the loop moves to the next stub.
- `learn/HALT` stops this run and every later one until a person clears it with `ledger.py clear-halt`. Never clear or remove it yourself.

0. If `learn/HALT` exists, print its contents and stop.
1. `python scripts/next.py --json` → path, id, title, teachback.
2. `rm -rf scratch/<id> && mkdir -p scratch/<id>` — this run's scratch, created fresh before the builder starts. Launch the **builder** subagent with: "Build `<path>`. teachback=<flag>. Scratch: `scratch/<id>/`." — the agent's own model, for every tier. Wait for its gate ledger. That is builder attempt 1.
3. Gates: `python scripts/validate.py <path> --execute`. If any ✗, send the ✗ lines to the SAME builder (SendMessage) once — builder attempt 2 — and validate again. If a gate still fails → BLOCKED (go to step 8). A dependency that cannot be installed → BLOCKED.
4. Launch the **skeptic** subagent (fresh) with: "Skeptic review of `<path>`." Parse VERDICT. If PASS → step 7 with no findings standing.
5. If REVISE: `cp <path> scratch/<id>/pre-revision.ipynb`. Send F1–F3 verbatim (not U-lines — an Unknown is never a revision) to the same builder, with: "Fix each finding. Your scope is the cells these findings name, plus every cell whose numbers derive from an output this revision changes, wherever it sits. If code changed, execute again from the top, then compare every code cell's output with `scratch/<id>/pre-revision.ipynb`; for each output that changed, re-audit against the new output every cell that quotes a number the old output printed. In the named cells, re-audit every sentence against the saved outputs, not only the sentence named. Change no other cell." Then gates as in step 3: `validate.py` runs on the whole notebook, so G15 traces every number in every cell, not only the cells in scope. A gate failure gets one more builder pass; a second → BLOCKED.
6. Launch the **skeptic** again (fresh, a new subagent) with the same prompt. There is no second revision: its F-lines are the findings that stand.
7. Standing findings. If step 6 returned REVISE, write its output to a file and run `python scripts/review.py <path> --findings <file>`: it appends the last cell, markdown, tagged `review`, headed "## Reviewer's findings", dated, the F-lines verbatim with their evidence (U-lines dropped). Then `python scripts/validate.py <path>` — G16 checks the cell is last and not empty. N = the number of findings standing (0 if a review returned PASS).
8. Append every review round's F- and U-lines to `learn/digest.md` under a `## <id>` heading, newest first, saying which findings stand in the notebook.
9. `python scripts/ledger.py add --id <id> --path <path> --attempt <builder attempts> --verdict <BUILT|BLOCKED> --gates "<✓ count>/<✓ + ✗ count> pass" --skeptic <PASS|REVISE|n/a> --findings-standing <N> (stored as `findings_standing`) --findings "<the standing F1;F2;F3, or the ✗ lines from validate.py if the gates blocked it>" --tokens <total> --seconds <elapsed>` — tokens = input_tokens + output_tokens + cache_read_input_tokens + cache_creation_input_tokens from each usage block, summed over every builder and skeptic run. Once the row is written, `ledger.py add` itself writes `learn/HALT` if the last two ledger rows overall, from any run, are BLOCKED.
10. Set status from the verdict — `built` on BUILT, `blocked` on BLOCKED: `python -c 'import json,sys;p,s=sys.argv[1:];nb=json.load(open(p));nb["metadata"]["ml_mastery"]["status"]=s;open(p,"w").write(json.dumps(nb,indent=1,ensure_ascii=False))' <path> <built|blocked>`
11. `python scripts/little_book.py`, then commit either verdict with `git add <path> learn/ library/briefs/ shared/methods/ tests/test_methods.py ledger.jsonl LEDGER.md LITTLE_BOOK.md`, then:
    - BUILT, none standing: `git commit -m "nb(<id>): built — PASS G1–G16, skeptic PASS"`
    - BUILT, N standing: `git commit -m "nb(<id>): built — <N> reviewer findings standing"`
    - BLOCKED: `git commit -m "nb(<id>): <title> — BLOCKED attempt <n>"` — a failed attempt is a result; the ledger row must point at a commit that holds it.

    Then `rm -rf scratch/<id>`, whatever the verdict. Nothing in it is committed (`scratch/` is git-ignored).
12. If `learn/HALT` now exists, print it and stop, whatever is left of N. Step 11 has already committed it with the notebook, so the halt is in `git log` too.

Report one line per notebook: `<id> <verdict> attempts=<n> skeptic=<last verdict> standing=<N>`. If `learn/HALT` stops the run, one more line: `stopped: learn/HALT`. Nothing else. Do not summarise the notebook. Do not suggest what to build next.
