#!/usr/bin/env python3
"""ledger.py — append a build record; regenerate LEDGER.md.

    python scripts/ledger.py add --id 00.01.01 --path ... --attempt 1 --verdict BUILT \
        --gates "13/13 pass" --skeptic REVISE --findings-standing 2 --tokens 91000 --seconds 540
    python scripts/ledger.py summary
    python scripts/ledger.py digest     # each named check, by distinct notebooks raised against (D-10); edits no file
    python scripts/ledger.py digest-add --id 00.01.01 --summary "..." --lesson "..." round2.txt round1.txt
                                        # a new entry at the top of learn/digest.md, each round file verbatim
    python scripts/ledger.py digest-add --to learn/fixes.md --id ... check.txt standing.txt   # the fix pass's own digest
    python scripts/ledger.py clear-halt "<what you did>"   # a person at a terminal, after reading learn/HALT; records, removes, commits
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEDGER = ROOT / "ledger.jsonl"
MD = ROOT / "LEDGER.md"
DIGEST = ROOT / "learn" / "digest.md"
HALT = ROOT / "learn" / "HALT"
CLEARED = "halt_cleared"  # the one row kind that is an event, not a notebook
# A finding names its check first: "F1: GOAL — …" from the reviewer, "- F1 GOAL …" in older entries. U-lines are not findings.
FINDING = re.compile(r"\s*(?:[-*]\s+)?F\d+:?\s+(G-gate|[A-Z][A-Z0-9-]+|🔬|🗣)")
# /build-next heads an entry with the id, /skeptic with the path; both name the same notebook.
NB_PATH = re.compile(r"(\d\d)_[^/]+/(\d\d)_[^/]+/(\d\d)_")


def read_rows(path) -> list[dict]:
    path = Path(path)
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


def should_halt(path) -> bool:
    """True when the last two rows of the ledger at `path` are BLOCKED, whichever runs wrote them. A halt_cleared row
    resets the window: only rows after the last one count."""
    rows = read_rows(path)
    start = max((i + 1 for i, r in enumerate(rows) if r.get("kind") == CLEARED), default=0)
    last = rows[start:][-2:]
    return len(last) == 2 and all(r.get("verdict") == "BLOCKED" for r in last)


def write_halt() -> None:
    """learn/HALT names what stopped the build. /build-next and loop.sh will not start while it exists; only a person clears it."""
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    lines = [f"HALT {ts} — the last two ledger rows are BLOCKED"]
    lines += [f"{r['id']} — gates {r['gates']} — skeptic {r['skeptic']} — {r['findings'] or 'no failure recorded'}" for r in read_rows(LEDGER)[-2:]]
    lines.append('Fix or accept what this names, then: python scripts/ledger.py clear-halt "<what you did>"')
    HALT.write_text("\n".join(lines) + "\n")


def clear_halt(reason: str) -> None:
    """A person has dealt with learn/HALT: record it as a ledger row, remove the file, and commit those alone."""
    if not sys.stdin.isatty():  # a Claude Code session's commands have no terminal; a person's do
        print("clear-halt must be run by a person at a terminal", file=sys.stderr)
        sys.exit(2)
    reason = reason.strip()
    if not HALT.exists():
        sys.exit("ledger: there is no learn/HALT to clear")
    if not reason:
        sys.exit('ledger: say what you did: python scripts/ledger.py clear-halt "<what you did>"')
    rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "kind": CLEARED, "by": "human", "reason": reason}
    with LEDGER.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    summary()
    git = lambda *args: subprocess.run(["git", *args], cwd=ROOT, check=True)
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", "learn/HALT"], cwd=ROOT, capture_output=True).returncode == 0
    if tracked:
        git("rm", "-q", "-f", "learn/HALT")
    else:
        HALT.unlink()  # written but never committed: nothing for git to remove
    # these paths only, so nothing else that happens to be staged rides along under this subject
    git("commit", "-q", "-m", f"halt cleared: {reason}", "--", "ledger.jsonl", "LEDGER.md", *(["learn/HALT"] if tracked else []))


def add(a) -> None:
    if a.verdict == "ACCEPTED" and a.by != "human":
        sys.exit("ledger: ACCEPTED is a human /skeptic PASS — it needs --by human")
    rec = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "id": a.id, "path": a.path, "attempt": a.attempt, "verdict": a.verdict,
        "gates": a.gates, "skeptic": a.skeptic, "findings": a.findings,
        "tokens": a.tokens, "tokens_main": getattr(a, "tokens_main", None), "usd": a.usd, "seconds": a.seconds, "understood": None,
        "abstained": a.abstained, "exploratory": a.exploratory, "by": a.by,
        "findings_standing": a.findings_standing,
    }
    with LEDGER.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    if should_halt(LEDGER):
        write_halt()
    summary()


def summary() -> list[str]:
    rows = read_rows(LEDGER)
    cleared = [r for r in rows if r.get("kind") == CLEARED]  # a person's event, never counted as a notebook
    recs = [r for r in rows if "kind" not in r]
    # the agents' record: rows a builder run wrote. A re-verdict by the harness or a person changes a status, not what the
    # agents did, so it is counted apart and kept out of pass^1, pass@3 and the medians.
    built = [r for r in recs if r["verdict"] == "BUILT" and r.get("by", "builder") == "builder"]
    reverdict = [r for r in recs if r["verdict"] == "BUILT" and r.get("by", "builder") not in ("builder", "fix")]
    fixes = [r for r in recs if r.get("by") == "fix"]  # /fix-next rows: one more revision of a built notebook, counted apart
    latest = {r["id"]: r for r in recs}
    blocked = [r for r in latest.values() if r["verdict"] == "BLOCKED"]  # a later ACCEPTED row (human PASS) lifts it
    accepted = {r["id"] for r in recs if r["verdict"] == "ACCEPTED"}  # counted apart, so pass^1 / pass@3 stay the agent's
    revise = [r for r in recs if r["verdict"] == "REVISE"]
    tok = sorted(r["tokens"] for r in built if r.get("tokens"))
    main_tok = sorted(r["tokens_main"] for r in built if r.get("tokens_main"))
    sec = sorted(r["seconds"] for r in built if r.get("seconds"))
    usd = sorted(r["usd"] for r in built if r.get("usd") is not None)
    med = lambda xs: xs[len(xs) // 2] if xs else "—"
    # pass^1: BUILT at attempt 1; pass@3: BUILT at any attempt — both over every notebook with a row
    ids = set(latest)
    first = {r["id"] for r in built if r["attempt"] == 1}
    ever = {r["id"] for r in built}
    rate = lambda s: f"{len(s)}/{len(ids)} ({100 * len(s) / len(ids):.0f}%)" if ids else "—"
    head = [
        "# Build Ledger", "",
        "Rows before 2026-10-29 record tokens under the earlier single-field definition; later rows sum the four "
        "usage fields (input, output, cache read, cache creation).", "",
        f"**Built** {len(built)} · **Re-verdict to built** {len(reverdict)} (harness or human) · **Accepted** {len(accepted)} (human) · "
        f"**Fix pass** {len(fixes)} · **Revise cycles** {len(revise)} · **Blocked** {len(blocked)} · "
        f"**Findings standing** {sum((r.get('findings_standing') or 0) for r in latest.values())} · "
        f"**Median tokens/built** {med(tok)} (builders and reviewers) · **Median main-session tokens/built** {med(main_tok)} "
        f"({len(main_tok)} of {len(built)} BUILT rows carry it) · **Median seconds/built** {med(sec)}", "",
        f"**pass^1** {rate(first)} — BUILT at the first attempt, over notebooks with any row  ",
        f"**pass@3** {rate(ever)} — BUILT within three attempts, over the same notebooks  ",
        f"**Median usd/built** {med(usd)} ({len(usd)} of {len(built)} BUILT rows carry usd)", "",
        f"**Halts cleared** {len(cleared)}" + (f" — last {cleared[-1]['ts'][:16]}, by a person: {cleared[-1]['reason']}" if cleared else ""), "",
    ]
    lines = head + [
        "| ts | id | attempt | verdict | gates | skeptic | standing | abst | expl | tokens | usd | s | understood |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in reversed(recs[-200:]):
        by = f" · {r['by']}" if r.get("by", "builder") != "builder" else ""
        lines.append(f"| {r['ts'][:16]} | {r['id']} | {r['attempt']}{by} | **{r['verdict']}** | {r['gates']} | {r['skeptic']} | {'' if r.get('findings_standing') is None else r['findings_standing']} | {r.get('abstained', 0)} | {r.get('exploratory', 0)} | {r.get('tokens') or ''} | {r.get('usd') or ''} | {r.get('seconds') or ''} | {r.get('understood') if r.get('understood') is not None else ''} |")
    if blocked:
        lines += ["", "## Blocked — do not retry without a manifest change", ""]
        lines += [f"- `{r['id']}` — {r['findings']}" for r in blocked]
    if cleared:
        lines += ["", "## Halts cleared — by a person; the halt window restarts after each", ""]
        lines += [f"- {r['ts'][:16]} — {r['reason']}" for r in cleared]
    MD.write_text("\n".join(lines) + "\n")
    return head


def digest() -> None:
    """Print each named check with the distinct notebooks it was raised against, most first. The D-10 report; reads only."""
    raised: dict[str, set[str]] = {}
    notebook = None
    for line in DIGEST.read_text().splitlines() if DIGEST.exists() else []:
        if line.startswith("## "):
            m = NB_PATH.search(line)
            notebook = ".".join(m.groups()) if m else line[3:].strip()
        elif notebook and (m := FINDING.match(line)):
            raised.setdefault(m[1], set()).add(notebook)
    for check, ids in sorted(raised.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        print(f"{len(ids):>3}  {check}")


def digest_add(nid: str, summary: str, lesson: str, rounds: list[str], path=None) -> None:
    """Put a new entry at the top of the digest (newest first): `## <id>`, the summary, the lesson, then each round file
    verbatim under "Round n:", newest first. The round number comes from the file name (round2.txt → Round 2)."""
    path = Path(path or DIGEST)
    text = path.read_text() if path.exists() else "# Skeptic Digest\n\n"
    parts = [f"## {nid}", "", summary.strip(), ""]
    if lesson.strip():
        parts += [f"Lesson: {lesson.strip()}", ""]
    for f in rounds:
        m = re.search(r"round(\d+)", Path(f).name)
        body = [l for l in Path(f).read_text().strip().splitlines() if not l.strip().startswith("```")]
        parts += [f"Round {m[1]}:" if m else f"{Path(f).name}:", *body, ""]
    entry = "\n".join(parts) + "\n"
    i = text.find("\n## ")
    path.write_text(text[: i + 1] + entry + text[i + 1:] if i >= 0 else text.rstrip("\n") + "\n\n" + entry)


def main() -> int:
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("add")
    for k in ["id", "path", "verdict", "gates", "skeptic"]:
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--attempt", type=int, default=1); p.add_argument("--findings", default="")
    p.add_argument("--tokens", type=int); p.add_argument("--usd", type=float); p.add_argument("--seconds", type=int)
    p.add_argument("--abstained", type=int, default=0); p.add_argument("--exploratory", type=int, default=0)
    p.add_argument("--by", default="builder", help="builder; human for a person's /skeptic; harness for a re-verdict; fix for /fix-next")
    p.add_argument("--findings-standing", type=int, help="reviewer findings left in the notebook's review cell")
    p.add_argument("--tokens-main", type=int, help="the /build-next session's own tokens (scripts/tokens.py)")
    sub.add_parser("summary")
    sub.add_parser("digest", help="recurrence report from learn/digest.md, for the D-10 decision; edits no file")
    d = sub.add_parser("digest-add", help="a new entry at the top of learn/digest.md, the round files verbatim")
    d.add_argument("--id", required=True); d.add_argument("--summary", required=True); d.add_argument("--lesson", default="")
    d.add_argument("--to", help="the digest file (default learn/digest.md; the fix pass writes learn/fixes.md)")
    d.add_argument("rounds", nargs="*", help="reviewer output files, newest first (scratch/<id>/round2.txt round1.txt)")
    c = sub.add_parser("clear-halt", help="a person has dealt with learn/HALT: record it, remove the file, commit both")
    c.add_argument("reason", help="what you did")
    a = ap.parse_args()
    if a.cmd == "add":
        add(a)
    elif a.cmd == "digest":
        digest()
    elif a.cmd == "digest-add":
        digest_add(a.id, a.summary, a.lesson, a.rounds, path=a.to and ROOT / a.to)
    elif a.cmd == "clear-halt":
        clear_halt(a.reason)
    else:
        print("\n".join(summary()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
