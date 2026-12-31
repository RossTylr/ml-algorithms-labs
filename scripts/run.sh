#!/usr/bin/env bash
# run.sh — N × /build-next (or SKILL=fix-next: N × /fix-next), each notebook in a fresh Claude Code session.
# A session that has built several notebooks carries all of them in every turn; a fresh one starts small, and everything
# the loop needs (manifest, ledger, digest, learn/LOOP.md, the notebook) is on disk.
#
# Usage: scripts/run.sh [N]                  N notebooks, default 1. Log and each session's JSON: scratch/run/.
#        SKILL=fix-next scripts/run.sh [N]   the fix pass; stops cleanly when next.py --fix has none left.
# Stops, before a notebook starts, on: learn/HALT · the Mac unplugged at 6% or less · a session that ends without a
# commit for a reason other than a usage limit. After a usage limit it waits for the reset and starts a fresh session,
# which resumes the interrupted notebook from learn/LOOP.md or learn/FIXLOG.md (step 0 of either skill).
set -uo pipefail
cd "$(dirname "$0")/.."
# A headless session stops its background subagents after 10 minutes by default, which would kill every builder.
export CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS=0
N=${1:-1}
SKILL=${SKILL:-build-next}
PY=${PY:-.venv/bin/python}; [[ -x "$PY" ]] || PY=python3
CLAUDE=${CLAUDE:-claude}
OUT=scratch/run; mkdir -p "$OUT"
caffeinate -is -w $$ &  # awake between sessions too; on mains only, and a closed lid without a display still sleeps
log() { echo "$(date '+%a %d %b %H:%M') — run.sh: $*" | tee -a "$OUT/run.log"; }

done_n=0; waits=0
while (( done_n < N )); do
  [[ -f learn/HALT ]] && { cat learn/HALT; log "stopped: learn/HALT"; exit 1; }
  if pmset -g batt | grep -q "Battery Power"; then
    pct=$(pmset -g batt | grep -Eo '[0-9]+%' | head -1 | tr -d %)
    (( pct <= 6 )) && { log "stopped: unplugged at ${pct}%"; exit 1; }
  fi
  if [[ "$SKILL" == fix-next ]] && ! "$PY" scripts/next.py --fix > /dev/null 2>&1; then
    log "done: fix pass has none left after $done_n notebook(s)"; exit 0
  fi
  before=$(git rev-parse HEAD)
  f="$OUT/$(date +%Y%m%d-%H%M%S).json"
  log "session $((done_n + 1)) of $N started"
  "$CLAUDE" -p "/$SKILL" --permission-mode auto --output-format json < /dev/null > "$f" 2>> "$OUT/run.log"
  if [[ "$(git rev-parse HEAD)" != "$before" ]] && git log -1 --format=%s | grep -qE '^(nb|fix)\('; then
    log "$(git log -1 --format=%s)"
    done_n=$((done_n + 1)); waits=0
    continue
  fi
  result=$(python3 -c 'import json,sys
try: d=json.load(open(sys.argv[1]))
except Exception: print("no result"); sys.exit()
print(str(d.get("result") or d.get("subtype") or "")[:300])' "$f")
  if grep -qiE 'limit|rate.?limit|overloaded|529' <<<"$result" && (( waits < 24 )); then
    reset=$(grep -Eo '\|[0-9]{10}' <<<"$result" | tr -d '|' | head -1)
    secs=$(( ${reset:-0} > $(date +%s) ? reset - $(date +%s) + 60 : 1800 ))
    waits=$((waits + 1)); log "usage limit (${result:0:120}); waiting ${secs}s, then a fresh session resumes"
    sleep "$secs"; continue
  fi
  log "stopped: the session ended without a notebook commit — ${result}"
  exit 1
done
log "done: $N notebook(s)"
