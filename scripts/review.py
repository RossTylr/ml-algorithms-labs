#!/usr/bin/env python3
"""review.py — a notebook carries its reviewer's standing findings as its last cell: markdown, tagged `review`, headed
"## Reviewer's findings", dated, the reviewer's F-lines verbatim with their evidence (G16 checks its place).

    python scripts/review.py <path> --findings <file> [--date YYYY-MM-DD]   # set: replaces the review cell, or appends one
    python scripts/review.py <path> --clear                                  # remove it (a person's /skeptic PASS)
    python scripts/review.py <path> --print                                  # print its F-lines (the fix pass's input)

The findings file is the reviewer's output, or any text holding its F-lines. Only F-lines (and lines continuing them)
are kept; VERDICT, U-lines (Unknowns are never findings) and ATTEMPTS are dropped. Prints the number now standing.
/build-next writes it after the last review round; /skeptic, typed by a person, replaces or clears it; /fix-next reads it
with --print, then replaces or clears it after its check.
"""
from __future__ import annotations

import argparse
import re
import sys
from datetime import date
from pathlib import Path

import contract as C
import nbformat
from nbformat.v4 import new_markdown_cell

ROOT = Path(__file__).resolve().parent.parent
F_LINE = re.compile(r"^\s*F\d+:")
OTHER = re.compile(r"^\s*(?:U\d+:|VERDICT:|ATTEMPTS:|```)")


def standing(text: str) -> list[str]:
    """The F-lines of a reviewer's output, each with any lines that continue it, verbatim."""
    out, cur = [], None
    for line in text.splitlines():
        if F_LINE.match(line):
            cur = [line.strip()]
            out.append(cur)
        elif OTHER.match(line) or not line.strip():
            cur = None
        elif cur is not None:
            cur.append(line.strip())
    return ["\n".join(f) for f in out]


def review_cell(findings: list[str], on: str):
    head = (f"{C.REVIEW_HEADING}\n\n*Standing after review on {on}: the reviewer's findings, verbatim, with its evidence. "
            "They bound what this notebook may be taken to show. Every round is in learn/digest.md.*")
    cell = new_markdown_cell(head + "\n\n" + "\n\n".join(findings))
    cell.metadata["tags"] = [C.REVIEW]
    return cell


def set_review(nb, findings: list[str], on: str) -> None:
    """Replace the review cell with these findings, or append one; with no findings, remove it."""
    clear_review(nb)
    if findings:
        nb.cells.append(review_cell(findings, on))


def clear_review(nb) -> None:
    nb.cells = [c for c in nb.cells if C.part(c) != C.REVIEW]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--findings", help="file holding the reviewer's output")
    g.add_argument("--clear", action="store_true")
    g.add_argument("--print", action="store_true", help="print the review cell's F-lines, one blank line apart; change nothing")
    ap.add_argument("--date", default=date.today().isoformat())
    a = ap.parse_args()
    path = Path(a.path) if Path(a.path).is_absolute() else ROOT / a.path
    nb = nbformat.read(path, as_version=4)
    if a.print:
        cell = next((c for c in nb.cells if C.part(c) == C.REVIEW), None)
        print("\n\n".join(standing(cell.source)) if cell else "")
        return 0
    found = [] if a.clear else standing(Path(a.findings).read_text())
    set_review(nb, found, a.date)
    nbformat.write(nb, path)
    print(f"review: {len(found)} finding(s) standing in {path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
