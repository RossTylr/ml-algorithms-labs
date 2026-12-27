#!/usr/bin/env python3
"""
validate.py — Gate a notebook (or a module, or the whole repo) against the seven-part contract (scripts/contract.py).

Each gate is a pure function over the notebook JSON, its saved outputs included. Output is a ledger: one line per gate,
PASS/FAIL, with the reason. Exit code 1 if any gate fails. This is the only quality process: it BOUNDS what may be
claimed as built. It never generates tasks.

Usage:
    python scripts/validate.py path/to/notebook.ipynb
    python scripts/validate.py 04_regression              # every notebook in the module
    python scripts/validate.py --all
    python scripts/validate.py --all --execute            # G12 also re-executes each notebook (slow)
    python scripts/validate.py --all --built-only         # only status "built" or "accepted"

Live gates:
  G1    title cell carries Module, Notebook, Prerequisites, Estimated time, Priority band
  G2    every cell tagged with its part; the seven parts present, in order; no stub placeholder left
  G3    setup: set_style and SEED = 42
  G4    🗣️ 💻 🔬 each once, in the explainer cell, and in no other markdown cell
  G5    rendered figures in the saved outputs ≥ visuals_min (a specific abstention relieves one, at most two)
  G8    the clinical cell has its four headings: Results · What a clinician would do differently ·
        What they must not conclude · Retrospective and synthetic
  G11   no import of another notebook; only shared/ and datasets/
  G12   every code cell has saved output, none an error, run top to bottom in one kernel; --execute also re-runs it
  G13   every ⛔ Abstention names the experiment and gives a specific reason (Kalai 2025)
  G14   experiment headings are the manifest's pre-registered list; extras say (exploratory) (Box 1976)
  G15   every number in the markdown, or typed into a figure title, appears in a code cell's saved output at the
        digits shown; the 🔬 paragraph, title metadata, experiment headings, references and years are exempt
  G16   a `review` cell — the reviewer's standing findings — if present, is the last cell and holds more than its heading
  HC-12 exactly one code cell is marked # CENTRAL — the figure LITTLE_BOOK.md carries
Warnings (never fail): W1 figure titles that describe rather than state a finding (Knaflic) · W2 markdown outside the
explainer over 1,500 words · W3 sentences in an experiment result, failure or clinical cell that give a cause
("because", "which is why", "caused by", "due to", "so that") without naming the cell that tests it or saying "one reading
is" / "untested here" — always printed, with its count and the sentences.
The review cell is the reviewer's words, not the notebook's: G2's ordering, G4, G13, G14, G15 and W2 do not read it.
Retired with the seven-part contract: G6 failure-modes heading, G7 RFI block, G9 connections, G10 takeaways, and the
old G2 learning objectives.

Abstention format, in a markdown cell where the figure/finding would have been:
  ⛔ Abstention — <experiment name> — <reason, ≥25 chars, specific>
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from decimal import Decimal, InvalidOperation
from pathlib import Path

import contract as C
import nbformat
import yaml

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "curriculum" / "curriculum.yaml"
# "accepted" = a human /skeptic PASS after a hand edit; validate treats it as built everywhere
BUILT = ("built", "accepted")

MARKERS = ("🗣", "💻", "🔬")  # register markers without the variation selector, so both spellings count
IMAGE_TYPES = ("image/png", "image/svg+xml", "image/jpeg")
ORDER = {t: i for i, t in enumerate(C.TAGS)}


def md_text(nb) -> str:
    """The notebook's own markdown: every markdown cell except the reviewer's `review` cell."""
    return "\n".join(c.source for c in nb.cells if c.cell_type == "markdown" and C.part(c) != C.REVIEW)


def code_text(nb) -> str:
    return "\n".join(c.source for c in nb.cells if c.cell_type == "code")


ABSTAIN_LINE = re.compile(r"^⛔\s*Abstention\b.*$", re.M)
# separators: em dash or colon, or a hyphen with space either side — so "rank-deficient panels" is one experiment name
ABSTAIN_RE = re.compile(r"^⛔\s*Abstention(?:\s*[—:]\s*|\s+-\s+)(?P<exp>.+?)(?:\s*[—:]\s*|\s+-\s+)(?P<reason>.+)$")
VAGUE = re.compile(r"too (complex|hard|difficult)|out of scope|not enough time|beyond this notebook", re.I)


def abstentions(nb) -> list[tuple[str, str, bool]]:
    """(experiment, reason, specific?) for every ⛔ Abstention line. Specific = reason ≥25 chars and not a vague phrase;
    a line that does not parse into experiment and reason is not specific."""
    out = []
    for line in ABSTAIN_LINE.findall(md_text(nb)):
        m = ABSTAIN_RE.match(line)
        exp, reason = (m.group("exp").strip(), m.group("reason").strip()) if m else (line, "")
        out.append((exp, reason, len(reason) >= 25 and not VAGUE.search(reason)))
    return out


EXP_HEADING = re.compile(r"^###\s*Experiment\s*\d+\s*[:—–-]\s*(.+)$", re.M)


def experiment_headings(nb) -> list[str]:
    return [h.strip() for h in EXP_HEADING.findall(md_text(nb))]


def exploratory(nb) -> list[str]:
    """Experiment headings not in the manifest's pre-registered list and not marked (exploratory)."""
    reg = [e.lower() for e in nb.metadata.get("ml_mastery", {}).get("experiments", [])]
    out = []
    for h in experiment_headings(nb):
        if "(exploratory)" in h.lower():
            continue
        if not any(h.lower().startswith(r[:40]) or r.startswith(h.lower()[:40]) for r in reg):
            out.append(h)
    return out


TITLE_CALL = re.compile(r"(?:set_title|suptitle|plt\.title|\btitle\s*=)\s*\(?\s*([frbFRB]{0,2})(\"\"\"|'''|\"|')(.*?)\2", re.S)


def figure_titles(source: str) -> list[str]:
    """Figure-title string literals in a code cell; in an f-string the {fields} are computed, so they are removed."""
    out = []
    for prefix, _, body in TITLE_CALL.findall(source):
        out.append(re.sub(r"\{[^{}]*\}", " ", body) if "f" in prefix.lower() else body)
    return out


def descriptive_titles(nb) -> list[str]:
    """Figure titles that describe rather than state a finding — warn only."""
    bad = []
    for t in (t for c in nb.cells if c.cell_type == "code" for t in figure_titles(c.source)):
        words = t.lower().split()
        if len(t) >= 6 and (" vs " in f" {t.lower()} " or " by " in f" {t.lower()} ") and len(words) <= 6:
            bad.append(t)
    return bad


def count_figures(nb) -> int:
    """Rendered figures: image outputs saved in code cells."""
    return sum(1 for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", [])
               if any(k in o.get("data", {}) for k in IMAGE_TYPES))


# ── G15: numbers traced to outputs ─────────────────────────────────────────────────────────────────────────────────
NUMBER = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?([eE][-+]?\d+)?(?![\w])")


def numbers(text: str) -> list[tuple[str, Decimal]]:
    """(as written, value) for every number in text; thousands separators and signs ignored."""
    out = []
    for m in NUMBER.finditer(text):
        raw = m.group(0)
        try:
            out.append((raw, Decimal(raw.replace(",", ""))))
        except InvalidOperation:
            continue
    return out


def output_text(cell) -> str:
    parts = []
    for o in cell.get("outputs", []):
        if o.get("output_type") == "stream":
            parts.append(o.get("text", ""))
        elif o.get("output_type") in ("execute_result", "display_data"):
            d = o.get("data", {})
            parts += [d.get("text/plain", ""), d.get("text/markdown", ""), re.sub(r"<[^>]+>", " ", d.get("text/html", ""))]
    return "\n".join(p if isinstance(p, str) else "".join(p) for p in parts)


def claimable(cell) -> str:
    """The part of a markdown cell whose numbers must trace to an output."""
    tag, s = C.part(cell), cell.source
    if tag in ("references", C.REVIEW):
        return ""
    if tag == "hook":  # the title block is metadata; the question after it is checked
        s = s.split("**Dataset**", 1)[-1].split("\n", 1)[-1] if "**Dataset**" in s else ""
    if tag == "explainer" and "🔬" in s:  # 🔬 notation is exempt
        s = s.split("🔬", 1)[0]
    s = re.sub(r"```.*?```", " ", s, flags=re.S)                 # fenced code
    s = re.sub(r"`[^`]*`", " ", s)                               # inline code
    s = re.sub(r"https?://\S+", " ", s)                           # links
    s = re.sub(r"^\s*#{1,6}\s*Experiment\s*\d+.*$", " ", s, flags=re.M)  # pre-registered experiment headings
    s = re.sub(r"\bExperiments?\s+\d+(?:\s*(?:,|and|to|–|-)\s*\d+)*", " ", s)  # cross-references to them
    s = re.sub(r"^\s*\d+\.\s", " ", s, flags=re.M)                # ordered-list markers
    s = re.sub(r"\$\$.*?\$\$|\$[^$\n]+\$", lambda m: re.sub(r"[_^]\{[^}]*\}|[_^]\d+", " ", m.group(0)), s, flags=re.S)  # math sub/superscripts
    return s


def is_year(raw: str) -> bool:
    return raw.isdigit() and 1900 <= int(raw) <= 2099


def untraced(nb) -> dict[str, list[str]]:
    """cell label → numbers in markdown or typed into a figure title that no code cell's output shows."""
    pool = {v for c in nb.cells if c.cell_type == "code" for _, v in numbers(output_text(c))}
    out = {}
    for i, c in enumerate(nb.cells):
        texts = [(f"cell {i}", claimable(c))] if c.cell_type == "markdown" else [(f"cell {i} title", t) for t in figure_titles(c.source)]
        for label, text in texts:
            miss = [raw for raw, v in numbers(text) if not is_year(raw) and v not in pool]
            if miss:
                out.setdefault(label, []).extend(dict.fromkeys(miss))
    return out


# ── W3: causes that name no test ───────────────────────────────────────────────────────────────────────────────────
CAUSE = re.compile(r"\b(because|which is why|caused by|due to|so that)\b", re.I)
NAMED_TEST = re.compile(r"\b(Experiments?\s+\d+|cells?\s+\d+|by[- ]hand|Where it breaks|failure cell)\b", re.I)
HEDGED = re.compile(r"\b(one reading is|untested here)\b", re.I)


def untested_causes(nb) -> list[str]:
    """Sentences in experiment-result, failure and clinical markdown that give a cause, name no testing cell and are not
    hedged as one reading or untested."""
    out = []
    for c in nb.cells:
        if c.cell_type != "markdown" or C.part(c) not in ("experiment", "failure", "clinical"):
            continue
        text = re.sub(r"`[^`]*`", " ", c.source)
        for block in text.split("\n"):
            block = re.sub(r"^\s*(?:[-*]|\d+\.)\s+", "", block).strip()
            if not block or block.startswith("#"):
                continue
            for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(*_\"“])", block):
                if CAUSE.search(sent) and not NAMED_TEST.search(sent) and not HEDGED.search(sent):
                    out.append(sent.strip())
    return out


# ── gates ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def gate_results(nb, path: Path, gates: dict, execute: bool) -> list[tuple[str, bool, str]]:
    code = code_text(nb)
    meta = nb.metadata.get("ml_mastery", {})
    visuals_min = int(meta.get("visuals_min", 5))
    tags = [C.part(c) for c in nb.cells]
    out = []

    # G1 title cell
    first = nb.cells[0].source if nb.cells else ""
    ok = all(k in first for k in ["**Module**", "**Notebook**", "**Prerequisites**", "**Estimated time**", "**Priority band**"])
    out.append(("G1", ok, "title metadata present" if ok else "title cell missing one of Module/Notebook/Prerequisites/Estimated time/Priority band"))

    # G2 seven parts, tagged, in order, filled
    untagged = [i for i, t in enumerate(tags) if t is None]
    seq = [(i, t) for i, t in enumerate(tags) if t and t != C.REVIEW]  # G16 places the review cell
    late = next((seq[k][0] for k in range(1, len(seq)) if ORDER[seq[k][1]] < ORDER[seq[k - 1][1]]), None)
    before = {seq[k][0]: seq[k - 1][1] for k in range(1, len(seq))}
    missing = [p for p in C.PARTS if p not in tags]
    stubby = [i for i, c in enumerate(nb.cells) if any(p in c.source for p in C.PLACEHOLDERS)]
    why = (f"untagged cells {untagged[:6]}" if untagged else f"cell {late} '{tags[late]}' after '{before[late]}'" if late is not None
           else f"missing parts {missing}" if missing else f"stub placeholder left in cells {stubby[:6]}" if stubby
           else "seven parts in order")
    out.append(("G2", not (untagged or late is not None or missing or stubby), why))

    # G3 setup
    ok = "set_style" in code and re.search(r"SEED\s*=\s*42", code) is not None
    out.append(("G3", ok, "set_style + SEED=42" if ok else "setup cell incomplete"))

    # G4 registers once, in the explainer only
    expl = [c for c in nb.cells if c.cell_type == "markdown" and C.part(c) == "explainer"]
    counts = [sum(c.source.count(m) for c in expl) for m in MARKERS]
    stray = [i for i, c in enumerate(nb.cells) if c.cell_type == "markdown" and C.part(c) not in ("explainer", C.REVIEW)
             and any(m in c.source for m in MARKERS)]
    why = ("no explainer cell" if not expl else f"{len(expl)} explainer cells" if len(expl) > 1
           else f"explainer has {dict(zip(C.REGISTERS, counts))}, not one of each" if counts != [1, 1, 1]
           else f"register marker outside the explainer in cells {stray[:6]}" if stray else "three registers, once, in the explainer")
    out.append(("G4", len(expl) == 1 and counts == [1, 1, 1] and not stray, why))

    # G5 visuals — rendered figures; a specific abstention relieves one figure each (max two)
    abst = abstentions(nb)
    relief = min(2, sum(1 for _, _, ok in abst if ok))
    nfig = count_figures(nb)
    out.append(("G5", nfig >= visuals_min - relief, f"{nfig}/{visuals_min} figures rendered" + (f" (−{relief} abstained)" if relief else "")))

    # G8 clinical cell and its four headings
    clin = [c for c in nb.cells if c.cell_type == "markdown" and C.part(c) == "clinical"]
    src = clin[0].source if len(clin) == 1 else ""
    lacking = [h for h in C.CLINICAL_HEADINGS if not re.search(rf"^###\s*{re.escape(h)}\s*$", src, re.M | re.I)]
    filled = not any(p in src for p in C.PLACEHOLDERS)
    why = (f"{len(clin)} clinical cells" if len(clin) != 1 else f"missing headings {lacking}" if lacking
           else "clinical cell still holds its placeholder" if not filled else "four headings present")
    out.append(("G8", len(clin) == 1 and not lacking and filled, why))

    # G11 imports
    bad = re.findall(r"^\s*(?:from|import)\s+(\d{2}_\w+)", code, re.M)
    out.append(("G11", not bad, "no cross-notebook imports" if not bad else f"imports {bad}"))

    # G12 saved outputs from one clean top-to-bottom run; --execute re-runs it
    cells = [(i, c) for i, c in enumerate(nb.cells) if c.cell_type == "code"]
    empty = [i for i, c in cells if not c.get("outputs")]
    errors = [i for i, c in cells if any(o.get("output_type") == "error" for o in c.get("outputs", []))]
    runs = [c.get("execution_count") for _, c in cells]
    in_order = runs == list(range(1, len(cells) + 1))
    why = (f"no saved output in cells {empty[:6]}" if empty else f"error output in cells {errors[:6]}" if errors
           else f"execution counts {runs[:8]}… not 1..{len(cells)}: not one top-to-bottom run" if not in_order
           else "every code cell has saved output from one run")
    ok = not empty and not errors and in_order
    if ok and execute:
        with tempfile.TemporaryDirectory() as tmp:
            r = subprocess.run(
                [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
                 f"--ExecutePreprocessor.timeout={os.environ.get('G12_CELL_SECONDS', '600')}", "--output-dir", tmp, "--output", "executed", str(path)],
                capture_output=True, text=True, cwd=ROOT,
            )
        ok = r.returncode == 0
        why = "every code cell has saved output; re-executes clean" if ok else r.stderr.strip().splitlines()[-1][:120]
    out.append(("G12", ok, why))

    # G13 abstentions must be specific
    vague = [e for e, _, ok in abst if not ok]
    out.append(("G13", not vague, f"{len(abst)} abstention(s), all specific" if not vague else f"non-specific abstention for {vague}"))

    # G14 pre-registration: experiment headings ⊆ manifest list unless marked (exploratory)
    extra = exploratory(nb)
    out.append(("G14", not extra, "experiments match manifest" if not extra else f"unregistered: {extra[:2]}"))

    # G15 every number in the prose or typed into a figure title is one an output shows
    miss = untraced(nb)
    why = "every number traced to an output" if not miss else "untraced — " + "; ".join(
        f"{k}: {', '.join(v[:6])}" for k, v in list(miss.items())[:6])
    out.append(("G15", not miss, why))

    # G16 the reviewer's standing findings, if any, close the notebook
    rev = [i for i, c in enumerate(nb.cells) if C.part(c) == C.REVIEW]
    body = [nb.cells[i].source.replace(C.REVIEW_HEADING, "").strip() for i in rev]
    standing = sum(len(re.findall(r"^\s*F\d+:", b, re.M)) for b in body)
    why = ("no review cell" if not rev else f"review cell {[i for i in rev if i != len(nb.cells) - 1][0]} is not the last cell"
           if any(i != len(nb.cells) - 1 for i in rev) else "review cell is empty" if not all(body)
           else f"review cell last; {standing} finding(s) standing")
    out.append(("G16", all(i == len(nb.cells) - 1 for i in rev) and all(body), why))

    # HC-12 exactly one code cell marked # CENTRAL
    n = sum(1 for c in nb.cells if c.cell_type == "code" and "# CENTRAL" in c.source)
    out.append(("HC-12", n == 1, f"{n} cell(s) marked # CENTRAL"))

    # W1 figure titles (warning only, never fails)
    desc = descriptive_titles(nb)
    if desc:
        out.append(("W1", True, f"warn: descriptive titles {desc[:2]}"))

    # W2 prose outside the explainer (warning only)
    words = sum(len(c.source.split()) for c in nb.cells if c.cell_type == "markdown" and C.part(c) not in ("explainer", C.REVIEW))
    if words > 1500:
        out.append(("W2", True, f"warn: {words:,} words of markdown outside the explainer (over 1,500)"))
    # W3 causes that name no test (warning only, always printed)
    causes = untested_causes(nb)
    out.append(("W3", True, f"warn: {len(causes)} causal sentence(s) name no test" + ("".join(f"\n         · {x}" for x in causes) if causes else "")))
    return out


def validate_one(path: Path, gates: dict, execute: bool, quiet: bool = False) -> bool:
    nb = nbformat.read(path, as_version=4)
    results = gate_results(nb, path, gates, execute)
    passed = all(ok for _, ok, _ in results)
    if not quiet:
        rel = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
        print(f"\n{'PASS' if passed else 'FAIL'}  {rel}")
        for g, ok, why in results:
            print(f"  {'✓' if ok else '✗'} {g:<4} {why}")
    return passed


def status(path: Path) -> str | None:
    return nbformat.read(path, as_version=4).metadata.get("ml_mastery", {}).get("status")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("target", nargs="?", help="notebook path or module directory")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--execute", action="store_true", help="G12 also re-executes each notebook")
    ap.add_argument("--built-only", action="store_true", help="only status built or accepted; blocked and stub are excluded")
    args = ap.parse_args()

    with MANIFEST.open() as f:
        gates = yaml.safe_load(f)["gates"]

    if args.all:
        paths = sorted(p for p in ROOT.glob("[0-9][0-9]_*/**/*.ipynb") if ".ipynb_checkpoints" not in p.parts)
    elif args.target:
        t = ROOT / args.target
        paths = [t] if t.suffix == ".ipynb" else sorted(t.glob("**/*.ipynb"))
    else:
        ap.print_help()
        return 2

    if args.built_only:
        paths = [p for p in paths if status(p) in BUILT]

    results = [validate_one(p, gates, args.execute) for p in paths]
    n_pass = sum(results)
    print(f"\n{n_pass}/{len(results)} notebooks pass all gates")
    return 0 if n_pass == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
