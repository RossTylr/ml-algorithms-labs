#!/usr/bin/env python3
"""show.py — a notebook as text: every cell with its index, part tag and source, and each code cell's text output.
No images, no JSON, nothing run. For reading a built notebook without paging through base64.

    python scripts/show.py <path>                     # every cell
    python scripts/show.py <path> --changed <old>     # only cells whose source, text output or figures differ from <old>
    python scripts/show.py <path> --cells 3 7 16      # these cells only

A cell's figures are counted, not shown: open the PNGs that execute.py saves to look at them.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import contract as C
import nbformat

ROOT = Path(__file__).resolve().parent.parent
LIMIT = 4000  # characters of text output per cell, as execute.py prints


def text_out(cell) -> str:
    out = []
    for o in cell.get("outputs", []):
        if o.get("output_type") == "stream":
            out.append(o.get("text", ""))
        elif o.get("output_type") == "error":
            out.append(f"{o.get('ename')}: {o.get('evalue')}")
        else:
            d = o.get("data", {})
            if not any(k.startswith("image/") for k in d):
                out.append(d.get("text/plain", ""))
    return "".join(out).rstrip()


def figures(cell) -> list[str]:
    return [hashlib.md5(o["data"]["image/png"].encode()).hexdigest()[:8]
            for o in cell.get("outputs", []) if "image/png" in o.get("data", {})]


def changes(new, old) -> dict[int, str]:
    """Index → what changed, for every cell of `new` that differs from the cell at the same index in `old`."""
    out = {}
    for i, c in enumerate(new.cells):
        if i >= len(old.cells):
            out[i] = "new cell"
            continue
        o = old.cells[i]
        what = [k for k, a, b in (("source", c.source, o.source), ("text output", text_out(c), text_out(o)),
                                  ("figures", figures(c), figures(o))) if a != b]
        if what:
            out[i] = ", ".join(what) + " changed"
    if len(old.cells) > len(new.cells):
        out[len(new.cells)] = f"{len(old.cells) - len(new.cells)} cell(s) removed at the end"
    return out


def show(nb, keep=None, notes=None) -> str:
    lines = []
    for i, c in enumerate(nb.cells):
        if keep is not None and i not in keep:
            continue
        note = f" — {notes[i]}" if notes and i in notes else ""
        lines.append(f"===== [cell {i} · {C.part(c) or 'untagged'} · {c.cell_type}]{note}")
        lines.append(c.source.rstrip())
        if c.cell_type == "code":
            txt = text_out(c)
            if txt:
                lines.append("----- output")
                lines.append(txt if len(txt) <= LIMIT else txt[:LIMIT] + f"\n… ({len(txt) - LIMIT} more characters)")
            n = len(figures(c))
            if n:
                lines.append(f"----- {n} figure(s)")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--changed", metavar="OLD", help="show only cells that differ from this copy of the notebook")
    ap.add_argument("--cells", type=int, nargs="+", help="show only these cell indices")
    a = ap.parse_args()
    path = Path(a.path) if Path(a.path).is_absolute() else ROOT / a.path
    nb = nbformat.read(path, as_version=4)
    keep, notes = (set(a.cells) if a.cells else None), None
    if a.changed:
        notes = changes(nb, nbformat.read(a.changed, as_version=4))
        keep = set(notes) if keep is None else keep & set(notes)
        print(f"{len(notes)} cell(s) differ from {a.changed}: " + "; ".join(f"{i} ({w})" for i, w in sorted(notes.items())))
    print(show(nb, keep, notes))
    return 0


if __name__ == "__main__":
    sys.exit(main())
