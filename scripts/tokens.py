#!/usr/bin/env python3
"""tokens.py — tokens one /build-next notebook used, read from this machine's Claude Code transcripts.

    python scripts/tokens.py --id <id>          # inside the /build-next session that built <id>

The session's transcript is found from $CLAUDE_CODE_SESSION_ID (set in every Claude Code session's shell). The notebook
starts at the last command that writes `> scratch/<id>/.t0` (build-next step 2); transcripts are append-only, so everything
after that line in the file is this notebook's. Two sums, each over input + output + cache read + cache creation, each
message counted once by its id:
  subagents — every subagent this session launched after that line (builders and reviewers: the ledger's `tokens`)
  main      — this session's own messages after that line (the ledger's `tokens_main`)
Timestamps are not used to choose: a resumed session can restamp old records.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIELDS = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")


def project_dir(root: Path = ROOT) -> Path:
    return Path.home() / ".claude" / "projects" / re.sub(r"[^A-Za-z0-9]", "-", str(root))


def records(path: Path) -> list[dict]:
    out = []
    for line in path.read_text(errors="replace").splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(rec, dict):
            out.append(rec)
    return out


def total(recs: list[dict]) -> int:
    seen: dict[str, int] = {}
    for rec in recs:
        msg = rec.get("message")
        if isinstance(msg, dict) and msg.get("usage") and msg.get("id"):
            seen[msg["id"]] = sum(int(msg["usage"].get(k) or 0) for k in FIELDS)
    return sum(seen.values())


def tool_uses(rec: dict):
    msg = rec.get("message")
    content = msg.get("content") if isinstance(msg, dict) else None
    for c in content if isinstance(content, list) else []:
        if isinstance(c, dict) and c.get("type") == "tool_use":
            yield c


def start_index(recs: list[dict], mark: str) -> int:
    """Index of the last record with a tool call whose input matches `mark` (a regex)."""
    hits = [i for i, r in enumerate(recs) for t in tool_uses(r)
            if re.search(mark, json.dumps(t.get("input", {}), ensure_ascii=False))]
    if not hits:
        raise LookupError(f"no tool call matches {mark!r} in this session's transcript")
    return hits[-1]


def count(session: str, nid: str, pdir: Path, mark: str | None = None) -> tuple[int, int]:
    recs = records(pdir / f"{session}.jsonl")
    mine = recs[start_index(recs, mark or rf">\s*scratch/{re.escape(nid)}/\.t0"):]
    launched = {t["id"] for r in mine for t in tool_uses(r)}
    subs = 0
    for meta in (pdir / session / "subagents").glob("*.meta.json"):
        try:
            tid = json.loads(meta.read_text()).get("toolUseId")
        except (json.JSONDecodeError, OSError):
            continue
        transcript = meta.with_name(meta.name.replace(".meta.json", ".jsonl"))
        if tid in launched and transcript.exists():
            subs += total(records(transcript))
    return subs, total(mine)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True, help="the notebook id; the command that wrote scratch/<id>/.t0 marks the start")
    ap.add_argument("--session", default=os.environ.get("CLAUDE_CODE_SESSION_ID"), help="default: this session")
    a = ap.parse_args()
    if not a.session:
        sys.exit("tokens: no session id (run inside the Claude Code session, or pass --session)")
    try:
        subs, main_ = count(a.session, a.id, project_dir())
    except LookupError as e:
        sys.exit(f"tokens: {e}; step 2 writes it with `date +%s > scratch/<id>/.t0`")
    print(f"subagents {subs}\nmain {main_}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
