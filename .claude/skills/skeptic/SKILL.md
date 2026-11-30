---
name: skeptic
description: Run the skeptic subagent alone on a given notebook path (including one Ross edited by hand) and append findings to learn/digest.md. Typed by a person on a built notebook, PASS marks it accepted and REVISE replaces its reviewer's findings.
---
# /skeptic <path>

1. Launch the **skeptic** subagent with: "Skeptic review of `<path>`."
2. Print its output verbatim.
3. Append it to `learn/digest.md` under `## <path> — <date>`, newest first.
4. A person's verdict. Only when a person typed `/skeptic` (never inside /build-next, a scheduled task or another agent), and `python scripts/validate.py <path>` passes:
   - **PASS on a built, accepted or blocked notebook** → accepted. Its findings no longer stand: `python scripts/review.py <path> --clear` (every earlier round stays in the digest); then
     - `python -c 'import json,sys;p,s=sys.argv[1:];nb=json.load(open(p));nb["metadata"]["ml_mastery"]["status"]=s;open(p,"w").write(json.dumps(nb,indent=1,ensure_ascii=False))' <path> accepted`
     - `python scripts/ledger.py add --id <id> --path <path> --attempt <the id's last ledger attempt + 1> --verdict ACCEPTED --gates "<✓ count>/<✓ + ✗ count> pass" --skeptic PASS --findings-standing 0 --by human`
     - `python scripts/little_book.py`
     - `git add <path> learn/ ledger.jsonl LEDGER.md LITTLE_BOOK.md && git commit -m "nb(<id>): <title> — ACCEPTED by human, skeptic PASS"`
   - **REVISE on a built notebook** → its findings replace the review cell; status stays built:
     - write the output to a file; `python scripts/review.py <path> --findings <file>`; `python scripts/validate.py <path>` (G16)
     - `python scripts/ledger.py add --id <id> --path <path> --attempt <the id's last ledger attempt> --verdict BUILT --gates "<✓ count>/<✓ + ✗ count> pass" --skeptic REVISE --findings-standing <N> --by human --findings "<F1;F2;F3>"`
     - `git add <path> learn/ ledger.jsonl LEDGER.md && git commit -m "nb(<id>): <title> — review by human /skeptic, <N> reviewer findings standing"`

   In every other case — REVISE on a blocked notebook, a status of stub, a gate failing — change no status and record nothing beyond step 3.
Nothing else.
