---
name: build-next
description: Build the next unbuilt ml-algorithms-labs notebook through builder → validate → skeptic → ledger → commit. Optional count argument.
---
# /build-next [N]

Run this loop N times (default 1). Every notebook attempted counts toward N, whatever its verdict.

Stop rules:
- With N given, BLOCKED does not stop the run: the notebook is committed (step 10) and the loop moves to the next stub.
- `learn/HALT` stops this run and every later one until a person clears it with `ledger.py clear-halt`. Never clear or remove it yourself.

0. If `learn/HALT` exists, print its contents and stop.
1. `python scripts/next.py --json` → path, id, title, teachback.
2. Launch the **builder** subagent with: "Build `<path>`. teachback=<flag>." — the agent's own model, for every tier. Wait for its gate ledger.
3. `python scripts/validate.py <path>` — if FAIL, send the failing gates back to the SAME builder (SendMessage) once; if still FAIL, once more; then BLOCKED.
4. Launch the **skeptic** subagent (fresh) with: "Skeptic review of `<path>`." Parse VERDICT.
5. If REVISE: send F1–F3 verbatim (not U-lines — an Unknown is never a revision) to the same builder, with: "Fix each finding. Then re-audit every sentence in each part these findings touch against the saved outputs, not only the sentence named; change nothing in any other part; if code changed, execute again from the top."; re-run step 3 and step 4 once. If still REVISE → BLOCKED.
6. Append skeptic findings and Unknowns (F- and U-lines, if any) to `learn/digest.md` under a `## <id>` heading, newest first.
7. `python scripts/ledger.py add --id <id> --path <path> --attempt <n> --verdict <BUILT|BLOCKED> --gates "<✓ count>/<✓ + ✗ count> pass" --skeptic <PASS|REVISE|n/a> --findings "<F1;F2;F3, or the ✗ lines from validate.py if the gates blocked it>" --tokens <total> --seconds <elapsed>` — tokens = input_tokens + output_tokens + cache_read_input_tokens + cache_creation_input_tokens from each usage block, summed over every builder and skeptic run. Once the row is written, `ledger.py add` itself writes `learn/HALT` if the last two ledger rows overall, from any run, are BLOCKED: the two ids, their failing gates or reviewer checks, and the time.
8. Set status from the verdict — `built` on BUILT, `blocked` on BLOCKED: `python -c 'import json,sys;p,s=sys.argv[1:];nb=json.load(open(p));nb["metadata"]["ml_mastery"]["status"]=s;open(p,"w").write(json.dumps(nb,indent=1,ensure_ascii=False))' <path> <built|blocked>`
9. `python scripts/little_book.py` (regenerates LITTLE_BOOK.md from everything built).
10. Commit either verdict with `git add <path> learn/ library/briefs/ ledger.jsonl LEDGER.md LITTLE_BOOK.md`, then:
    - BUILT: `git commit -m "nb(<id>): built — PASS G1–G15, skeptic PASS"`
    - BLOCKED: `git commit -m "nb(<id>): <title> — BLOCKED attempt <n>"` — a failed attempt is a result; the ledger row must point at a commit that holds it.
11. If `learn/HALT` now exists, print it and stop, whatever is left of N. Step 10 has already committed it with the notebook, so the halt is in `git log` too.

Report one line per notebook: `<id> <verdict> attempts=<n> skeptic=<verdict>`. If `learn/HALT` stops the run, one more line: `stopped: learn/HALT`. Nothing else. Do not summarise the notebook. Do not suggest what to build next.
