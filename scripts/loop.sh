#!/usr/bin/env bash
# loop.sh — T0 harness. N × (next → claude -p → validate → ledger → commit). No subagents, no skeptic.
# Usage: scripts/loop.sh [N] [--execute]
# Same stop rules as /build-next: learn/HALT stops it before a notebook starts. BLOCKED is committed; with N given the
# run moves on, unless that row wrote learn/HALT (ledger.py add does, when the last two rows of any run are BLOCKED).
# Only a person clears it: python scripts/ledger.py clear-halt "<what you did>".
set -euo pipefail
cd "$(dirname "$0")/.."
N=1; COUNT=""; EXEC=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --execute) EXEC="--execute" ;;
    *) N="$1"; COUNT=1 ;;
  esac
  shift
done
for _ in $(seq 1 "$N"); do
  if [[ -f learn/HALT ]]; then cat learn/HALT; exit 1; fi
  REC=$(python scripts/next.py --json) || { echo "nothing left to build"; exit 0; }
  P=$(echo "$REC" | python -c 'import json,sys;print(json.load(sys.stdin)["path"])')
  ID=$(echo "$REC" | python -c 'import json,sys;print(json.load(sys.stdin)["id"])')
  TITLE=$(echo "$REC" | python -c 'import json,sys;print(json.load(sys.stdin)["title"])')
  TB=$(echo "$REC" | python -c 'import json,sys;print(json.load(sys.stdin)["teachback"])')
  echo "▶ $ID  $P  (teachback=$TB)"
  T0=$(date +%s); rm -f "/tmp/build_${ID}"_a*.json
  for ATTEMPT in 1 2 3; do
    claude -p --permission-mode acceptEdits --allowedTools "Bash(python scripts/validate.py:*)" \
      --output-format json \
      "Read AGENTS.md and .claude/agents/builder.md. Build the notebook at $P in place, in the order builder.md gives: code from shared/methods and datasets, python scripts/execute.py $P, prose from the printed outputs only, Plain sweep, titles that report what was measured. Keep the seven parts and their cell tags, meet its visuals_min, leave metadata.ml_mastery.status as \"stub\". Teachback=$TB (if true, the explainer's 🗣️ Plain paragraph is '_teachback: Ross writes this_'). Mark one code cell # CENTRAL. Write learn/queue/$ID.quiz.md per learn/QUIZ_TEMPLATE.md. Then run: python scripts/validate.py $P $EXEC and fix anything that fails before finishing." \
      > "/tmp/build_${ID}_a$ATTEMPT.json" || true
    if python scripts/validate.py "$P" $EXEC > "/tmp/gate_$ID.txt"; then VER=BUILT; break; else VER=REVISE; fi
  done
  [[ "$VER" == "REVISE" ]] && VER=BLOCKED
  python -c 'import json,sys;p,s=sys.argv[1:];nb=json.load(open(p));nb["metadata"]["ml_mastery"]["status"]=s;open(p,"w").write(json.dumps(nb,indent=1,ensure_ascii=False))' "$P" "$(echo "$VER" | tr 'A-Z' 'a-z')"
  # tokens over every attempt: all four usage fields (cache reads dominate)
  TOK=$(python -c 'import json,sys;K=("input_tokens","output_tokens","cache_read_input_tokens","cache_creation_input_tokens");D=[json.loads(t) for t in (open(f).read() for f in sys.argv[1:]) if t.lstrip().startswith("{")];print(sum(d.get("usage",{}).get(k) or 0 for d in D for k in K))' "/tmp/build_${ID}"_a*.json 2>/dev/null || echo 0)
  python scripts/ledger.py add --id "$ID" --path "$P" --attempt "$ATTEMPT" --verdict "$VER" \
    --gates "$(grep -c '✓' "/tmp/gate_$ID.txt")/$(grep -cE '✓|✗' "/tmp/gate_$ID.txt") pass" --skeptic "n/a (T0)" \
    --tokens "$TOK" --seconds $(( $(date +%s) - T0 )) \
    --findings "$(grep '✗' "/tmp/gate_$ID.txt" | tr '\n' ';' | head -c 300)"
  git add "$P" learn/ library/briefs/ ledger.jsonl LEDGER.md
  if [[ "$VER" == "BUILT" ]]; then
    git commit -qm "nb($ID): built — PASS G1–G15" || true
  else
    git commit -qm "nb($ID): $TITLE — BLOCKED attempt $ATTEMPT" || true
    echo "✗ $ID BLOCKED after $ATTEMPT attempts"
    if [[ -f learn/HALT ]]; then echo "stopped: learn/HALT"; cat learn/HALT; exit 1; fi
    if [[ -z "$COUNT" ]]; then exit 1; fi
  fi
done
