#!/usr/bin/env python3
"""next.py — print the path of the next unbuilt stub in build order. Deterministic. No planning.

Build order: topics without an `order:` in the manifest first — tier (1→3), then module id, then topic — and then the topics
with one, by that number, whatever their tier. Within a topic, by notebook.
Eligible: metadata.ml_mastery.status == "stub" and a stub placeholder still in it — `_objective_` (the old stub) or any
of the seven-part placeholders in scripts/contract.py. The status decides: "built", "accepted" (a human PASS) and
"blocked" are never selected, and ledger history does not exclude an id — a notebook reset to stub is eligible again.

Teach-back: when the previous notebook in the same topic has findings_standing >= 2 on its latest ledger row; else every
fifth notebook built.

    python scripts/next.py                 # one path
    python scripts/next.py --n 5           # five paths
    python scripts/next.py --module 04     # restrict to a module
    python scripts/next.py --json          # path + id + title + teachback flag
    python scripts/next.py --fix --json    # the fix pass (/fix-next): next built notebook still carrying findings

Fix pass (--fix): status "built", a review cell holding at least one F-line, and a latest ledger row not written by a fix
(`by: fix`), in the same build order. A notebook the fix pass has taken is not offered again until a later row (a rebuild,
a person's /skeptic) supersedes its fix row. Notebooks whose dataset is the repo's own record (`ledger`) are held back
unless --meta: fixing one re-runs it on a record the fix pass itself is changing.

Lane: if scratch/lane exists (git-ignored, one per worktree), only notebooks whose id starts with one of its
space-separated prefixes are offered — whole id parts, so `13` takes 13.03.01 and `28.05` takes 28.05.01, but `1` takes
neither. --module overrides the lane. Two worktrees with disjoint lanes build disjoint notebooks (HARNESS.md T2).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import contract as C
import nbformat
from manifest import ManifestError, load_manifest

ROOT = Path(__file__).resolve().parent.parent
LEDGER = ROOT / "ledger.jsonl"
LANE = ROOT / "scratch" / "lane"


def lane_prefixes() -> tuple[str, ...]:
    """This worktree's lane: the id prefixes in scratch/lane, or () when there is none (every notebook is offered)."""
    return tuple(LANE.read_text().split()) if LANE.exists() else ()


def in_lane(nid: str, prefixes: tuple[str, ...]) -> bool:
    """True when there is no lane, or the id is a prefix or starts with one followed by a dot (whole id parts)."""
    return not prefixes or any(nid == p or nid.startswith(p.rstrip(".") + ".") for p in prefixes)


def unbuilt(nb) -> bool:
    """Status stub, and a stub placeholder still present."""
    if nb.metadata.get("ml_mastery", {}).get("status") != "stub":
        return False
    return any("_objective_" in c.source or any(p in c.source for p in C.PLACEHOLDERS) for c in nb.cells)


TEACHBACK_STANDING = 2  # findings standing on the previous notebook in the topic that call for a teach-back


def standing() -> dict[str, int]:
    """Each notebook's findings_standing on its latest ledger row (the jagged edge); a row without one counts 0."""
    if not LEDGER.exists():
        return {}
    last = {}
    for r in map(json.loads, filter(str.strip, LEDGER.read_text().splitlines())):
        if "id" in r:  # a halt_cleared row is an event, not a notebook
            last[r["id"]] = r.get("findings_standing") or 0
    return last


def built_count() -> int:
    """Notebooks done: any BUILT row, or an ACCEPTED row (human PASS) — counted once each."""
    if not LEDGER.exists():
        return 0
    return len({r["id"] for r in map(json.loads, filter(str.strip, LEDGER.read_text().splitlines())) if r.get("verdict") in ("BUILT", "ACCEPTED")})


def topics_in_order(manifest: dict):
    """(module, topic number, topic) in build order: topics without an `order:` first, by tier, module and topic."""
    return sorted(((m, i, t) for m in manifest["modules"] for i, t in enumerate(m["topics"], 1)),
                  key=lambda x: (x[2].get("order", 0), x[0]["tier"], float(x[0].get("order", x[0]["id"])), x[1]))


def last_rows() -> dict[str, dict]:
    """Each notebook's latest ledger row."""
    if not LEDGER.exists():
        return {}
    return {r["id"]: r for r in map(json.loads, filter(str.strip, LEDGER.read_text().splitlines())) if "id" in r}


def review_findings(nb) -> int:
    """F-lines in the notebook's review cell: its reviewer's findings still standing (0 with no review cell)."""
    import review
    cell = next((c for c in nb.cells if C.part(c) == C.REVIEW), None)
    return len(review.standing(cell.source)) if cell else 0


def fix_candidates(manifest: dict, module: str | None, lane: tuple[str, ...] = (), meta: bool = False):
    """Built notebooks still carrying findings that the fix pass has not taken, in build order (see the module doc)."""
    last = last_rows()
    for m, i, t in topics_in_order(manifest):
        if module and m["id"] != module:
            continue
        for p in sorted((ROOT / f"{m['id']}_{m['slug']}" / f"{i:02d}_{t['slug']}").glob("*.ipynb")):
            nb = nbformat.read(p, as_version=4)
            meta_ = nb.metadata.get("ml_mastery", {})
            nid = meta_.get("id", "")
            if meta_.get("status") != "built" or not in_lane(nid, lane):
                continue
            if (meta_.get("dataset") == "ledger" and not meta) or last.get(nid, {}).get("by") == "fix":
                continue
            if n := review_findings(nb):
                yield p, meta_, nb.cells[0].source.splitlines()[0].lstrip("# ").strip(), n


def candidates(manifest: dict, module: str | None, lane: tuple[str, ...] = ()):
    topics = topics_in_order(manifest)
    total = sum(len(t["notebooks"]) for m in manifest["modules"] for t in m["topics"])
    n_built = built_count()
    for m, i, t in topics:
        if module and m["id"] != module:
            continue
        prev = None  # id of the notebook before this one in the topic
        for p in sorted((ROOT / f"{m['id']}_{m['slug']}" / f"{i:02d}_{t['slug']}").glob("*.ipynb")):
            nb = nbformat.read(p, as_version=4)
            meta = nb.metadata.get("ml_mastery", {})
            before, prev = prev, meta.get("id")
            if not unbuilt(nb):  # built, accepted, blocked: never selected; the status decides, not the ledger
                continue
            if not in_lane(meta.get("id", ""), lane):
                continue  # another worktree's lane
            if meta.get("build") == "last" and n_built < total - 1:
                continue  # 29.meta.1 waits until everything else is BUILT
            yield p, meta, nb.cells[0].source.splitlines()[0].lstrip("# ").strip(), before


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--module")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--fix", action="store_true", help="the fix pass: built notebooks still carrying reviewer findings")
    ap.add_argument("--meta", action="store_true", help="with --fix: offer the notebooks whose dataset is the ledger too")
    a = ap.parse_args()
    try:
        manifest = load_manifest()
    except ManifestError as e:
        print(e, file=sys.stderr); return 1
    lane = () if a.module else lane_prefixes()  # --module overrides the lane
    if a.fix:
        out = [{"path": str(p.relative_to(ROOT)), "id": meta["id"], "title": title, "standing": n}
               for _, (p, meta, title, n) in zip(range(a.n), fix_candidates(manifest, a.module, lane, a.meta))]
        if not out:
            print("NONE", file=sys.stderr); return 1
        for rec in out:
            print(json.dumps(rec) if a.json else rec["path"])
        return 0
    base = built_count()
    last = standing()
    out = []
    for i, (p, meta, title, before) in enumerate(candidates(manifest, a.module, lane)):
        if i >= a.n:
            break
        rel = str(p.relative_to(ROOT))
        teachback = last.get(before, 0) >= TEACHBACK_STANDING or (base + i + 1) % 5 == 0
        out.append({"path": rel, "id": meta["id"], "title": title, "band": meta.get("band"), "visuals_min": meta.get("visuals_min"), "teachback": teachback})
    if not out:
        print("NONE", file=sys.stderr); return 1
    for rec in out:
        print(json.dumps(rec) if a.json else rec["path"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
