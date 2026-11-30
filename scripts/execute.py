#!/usr/bin/env python3
"""execute.py — run a notebook top to bottom in one fresh kernel with nbclient, save the outputs into it, and print
every output so the writer can read them before writing a word of prose.

    python scripts/execute.py path/to/notebook.ipynb          # run in place, print outputs, save figures
    python scripts/execute.py path/to/notebook.ipynb --quiet  # run in place, print only the summary

Each code cell is printed as `[cell i · part] text output`, then the paths of its figures, saved as PNG under
/tmp/nbrun/<id>/ so they can be opened and looked at. Exit 1 if a cell raised: the outputs up to that cell are still
saved, and the error is printed. This is the run G12 checks for (saved output on every code cell, counts 1..k).
"""
from __future__ import annotations

import argparse
import base64
import sys
from pathlib import Path

import contract as C
import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

ROOT = Path(__file__).resolve().parent.parent


def text_of(o) -> str:
    if o.get("output_type") == "stream":
        return o.get("text", "")
    if o.get("output_type") == "error":
        return f"{o.get('ename')}: {o.get('evalue')}"
    d = o.get("data", {})
    return d.get("text/plain", "") if not any(k.startswith("image/") for k in d) else ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    path = Path(a.path) if Path(a.path).is_absolute() else ROOT / a.path
    nb = nbformat.read(path, as_version=4)
    nid = nb.metadata.get("ml_mastery", {}).get("id", path.stem)
    # the kernel starts in the notebook's folder, as it does in Jupyter and under validate.py --execute
    client = NotebookClient(nb, timeout=a.timeout, kernel_name="ml-algorithms-labs", resources={"metadata": {"path": str(path.parent)}})
    failed = None
    try:
        client.execute()
    except CellExecutionError as e:
        failed = str(e).strip().splitlines()[-1][:300]
    nbformat.write(nb, path)

    figdir = Path("/tmp/nbrun") / nid
    figdir.mkdir(parents=True, exist_ok=True)
    for old in figdir.glob("*.png"):
        old.unlink()
    n_fig = 0
    for i, c in enumerate(nb.cells):
        if c.cell_type != "code":
            continue
        figs = []
        for k, o in enumerate(c.get("outputs", [])):
            png = o.get("data", {}).get("image/png")
            if png:
                f = figdir / f"cell{i:02d}_{k}.png"
                f.write_bytes(base64.b64decode(png))
                figs.append(str(f))
        n_fig += len(figs)
        if not a.quiet:
            txt = "".join(text_of(o) for o in c.get("outputs", [])).rstrip()
            print(f"[cell {i} · {C.part(c) or 'untagged'}] {'(no text output)' if not txt else ''}")
            if txt:
                print(txt if len(txt) < 4000 else txt[:4000] + f"\n… ({len(txt) - 4000} more characters)")
            for f in figs:
                print(f"  figure: {f}")
    print(f"\nexecute: {nid} — {n_fig} figure(s) saved to {figdir}" + (f" — FAILED: {failed}" if failed else " — clean"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
