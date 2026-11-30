"""H12 — every live gate fails on its planted defect. The scaffold stub for 00.01.01 is filled with the least that passes
every gate — prose, part tags, saved outputs from one run — then one defect is injected, and validate.py must fail with
that gate, and only that gate, named. The built 00.01.01 is the positive control once it is built to the seven-part
contract (a notebook built before it is skipped). G12's re-execution runs in the `execute` tier (tests/test_execute.py)."""
import os
import sys

import nbformat
import pytest
import yaml
from nbformat.v4 import new_markdown_cell, new_output

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import contract as C  # noqa: E402
import review  # noqa: E402
import scaffold  # noqa: E402
import validate  # noqa: E402

MAN = yaml.safe_load(open(os.path.join(ROOT, "curriculum", "curriculum.yaml")))
BUILT = os.path.join(ROOT, "00_mathematical_foundations/01_linear_algebra/01_vectors_matrices_operations.ipynb")
LIVE = {"G1", "G2", "G3", "G4", "G5", "G8", "G11", "G12", "G13", "G14", "G15", "G16", "HC-12"}
PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="


def _gates(nb, path):
    return {g: (ok, why) for g, ok, why in validate.gate_results(nb, path, MAN["gates"], False)}


def _failing(nb, path):
    return {g for g, (ok, _) in _gates(nb, path).items() if not ok}


FILLED = {
    "explainer": "## The method\n\n🗣️ **Plain**\n\nEach patient is an arrow; arrows pointing the same way are alike.\n\n"
                 "💻 **Developer**\n\n`np.dot(a, b)`, linear in the number of tests.\n\n"
                 "🔬 **Technical**\n\n$\\cos\\theta = a^\\top b / (\\|a\\|_2 \\|b\\|_2)$, bounded by 1 in absolute value.",
    "by-hand": "## By hand\n\nThree patients, worked by hand: the dot product is 14.",
    "result": "The output shows a similarity of 0.5 between the first two patients.",
    "failure": "## Where it breaks\n\nWith the tests unscaled the similarity is 0.5 for every pair.",
    "clinical": "## Clinical Reading\n\n### Results\n\n- Dot product 14; similarity 0.5.\n\n"
                "### What a clinician would do differently\n\nLook again at patients the panel calls alike.\n\n"
                "### What they must not conclude\n\nThat similar panels mean the same diagnosis.\n\n"
                "### Retrospective and synthetic\n\nRetrospective and synthetic; the bar for practice is prospective.",
}


def _minimal():
    """The 00.01.01 stub, every placeholder filled, every code cell carrying saved output from one run."""
    m = MAN["modules"][0]; t = dict(m["topics"][0], idx=1)
    e = dict(t["notebooks"][0]); e["slug"] = scaffold.slugify(e["title"])
    nb = scaffold.stub_notebook(m, t, e, MAN["meta"], MAN["priority_bands"], scaffold.load_library())
    run = 0
    for c in nb.cells:
        tag = C.part(c)
        if c.cell_type == "markdown":
            if tag == "hook":
                c.source = c.source.split(C.HOOK_Q)[0] + "Which patients look alike on the panel? And how alike?"
            elif tag in ("explainer", "by-hand", "failure", "clinical"):
                c.source = FILLED[tag]
            elif c.source == C.RESULT:
                c.source = FILLED["result"]
        else:
            run += 1
            c.execution_count = run
            c.outputs = [new_output("stream", name="stdout", text="SEED = 42\n14\n0.5\n")]
            if tag != C.SETUP:
                c.source += "fig, ax = plt.subplots()\n"
                c.outputs.append(new_output("display_data", data={"image/png": PNG, "text/plain": "<Figure>"}))
    _code(nb, "Experiment 1").source = "# CENTRAL\n" + _code(nb, "Experiment 1").source
    return nb


@pytest.fixture
def minimal(tmp_path):
    p = tmp_path / "minimal.ipynb"
    nbformat.write(_minimal(), p)
    return p


def _inject(path, change):
    nb = nbformat.read(path, as_version=4)
    change(nb)
    out = path.with_name(f"defect_{path.stem}.ipynb"); nbformat.write(nb, out)
    return nbformat.read(out, as_version=4), out


def _md(nb, needle):
    return next(c for c in nb.cells if c.cell_type == "markdown" and needle in c.source)


def _code(nb, needle):
    return next(c for c in nb.cells if c.cell_type == "code" and needle in c.source)


def _tag(nb, tag):
    return next(c for c in nb.cells if C.part(c) == tag)


def _edit(cell, old, new):
    assert old in cell.source, (old, cell.source)
    cell.source = cell.source.replace(old, new)


def _before_failure(nb, cell, tag="experiment"):
    cell.metadata["tags"] = [tag]
    nb.cells.insert(nb.cells.index(_tag(nb, "failure")), cell)


FINDINGS = ("VERDICT: REVISE\nF1: 🔬 — cell 2 — the 🗣️ claim is false because the run shows 0.5428 — evidence\n"
            "F2: FIGURES — cell 4 — title picks one pair — D2–H3 0.82\nU1: TRUTH — Unknown — needs an oracle\nATTEMPTS: 1")


def _review_before_references(nb):
    review.set_review(nb, review.standing(FINDINGS), "2026-11-30")
    nb.cells.insert(nb.cells.index(_tag(nb, "references")), nb.cells.pop())


def _empty_review(nb):
    review.set_review(nb, review.standing(FINDINGS), "2026-11-30")
    nb.cells[-1].source = C.REVIEW_HEADING + "\n\n"


def _swap_failure_and_clinical(nb):
    clin = _tag(nb, "clinical"); nb.cells.remove(clin)
    nb.cells.insert(nb.cells.index(_tag(nb, "failure")), clin)


DEFECTS = {
    "G1 title without priority band": ("G1", lambda nb: _edit(_tag(nb, "hook"), "**Priority band**", "**Band**")),
    "G2 an untagged cell": ("G2", lambda nb: _md(nb, "## Where it breaks").metadata.update(tags=[])),
    "G2 clinical before failure": ("G2", _swap_failure_and_clinical),
    "G2 a missing part": ("G2", lambda nb: nb.cells.remove(_tag(nb, "references"))),
    "G2 a stub placeholder left in": ("G2", lambda nb: setattr(_md(nb, FILLED["result"]), "source", C.RESULT)),
    "G3 SEED = 7": ("G3", lambda nb: _edit(_code(nb, "SEED"), "SEED = 42", "SEED = 7")),
    "G4 explainer without Technical": ("G4", lambda nb: setattr(_tag(nb, "explainer"), "source", FILLED["explainer"].split("🔬")[0])),
    "G4 a register outside the explainer": ("G4", lambda nb: _edit(_md(nb, "## Where it breaks"), "With", "🗣️ With")),
    "G5 one figure short": ("G5", lambda nb: _code(nb, "FAILURE").outputs.pop()),
    "G8 clinical without must-not-conclude": ("G8", lambda nb: _edit(_tag(nb, "clinical"), "### What they must not conclude", "### What follows")),
    "G11 import of another notebook": ("G11", lambda nb: _edit(_code(nb, "Experiment 2"), "fig, ax", "from 04_regression.x import fit_ols\nfig, ax")),
    "G12 a code cell without output": ("G12", lambda nb: setattr(_code(nb, "SEED"), "outputs", [])),
    "G12 an error output": ("G12", lambda nb: _code(nb, "SEED").outputs.append(new_output("error", ename="E", evalue="e", traceback=[]))),
    "G12 not one top-to-bottom run": ("G12", lambda nb: setattr(_code(nb, "SEED"), "execution_count", 9)),
    "G13 abstention reason under 25 chars": ("G13", lambda nb: _before_failure(nb, new_markdown_cell("⛔ Abstention — rank-deficient panels (redundant tests) — no time"))),
    "G13 abstention with a VAGUE reason": ("G13", lambda nb: _before_failure(nb, new_markdown_cell("⛔ Abstention — scaling the panel changes the geometry — this is out of scope for the notebook as written"))),
    "G14 unregistered experiment heading": ("G14", lambda nb: _before_failure(nb, new_markdown_cell("### Experiment 4 — a bonus sweep nobody registered"))),
    "G15 a number no output shows": ("G15", lambda nb: _edit(_md(nb, FILLED["result"]), "0.5", "0.73")),
    "G15 a number typed into a figure title": ("G15", lambda nb: _edit(_code(nb, "Experiment 3"), "fig, ax = plt.subplots()", "fig, ax = plt.subplots()\nax.set_title('Sensitivity reaches 0.91')")),
    "G16 review cell not last": ("G16", _review_before_references),
    "G16 review cell empty": ("G16", _empty_review),
    "HC-12 two cells marked CENTRAL": ("HC-12", lambda nb: setattr(_code(nb, "Experiment 2"), "source", "# CENTRAL\n" + _code(nb, "Experiment 2").source)),
    "HC-12 no cell marked CENTRAL": ("HC-12", lambda nb: _edit(_code(nb, "# CENTRAL"), "# CENTRAL\n", "")),
}


def test_every_live_gate_has_a_planted_defect():
    assert {g for g, _ in DEFECTS.values()} == LIVE


def test_minimal_stub_passes_every_gate(minimal):
    nb = nbformat.read(minimal, as_version=4)
    assert _failing(nb, minimal) == set(), _gates(nb, minimal)
    assert LIVE <= set(_gates(nb, minimal))


def test_unfilled_stub_fails(tmp_path):
    m = MAN["modules"][0]; t = dict(m["topics"][0], idx=1)
    e = dict(t["notebooks"][0]); e["slug"] = scaffold.slugify(e["title"])
    p = tmp_path / "stub.ipynb"; nbformat.write(scaffold.stub_notebook(m, t, e, MAN["meta"], MAN["priority_bands"], scaffold.load_library()), p)
    assert {"G2", "G5", "G8", "G12", "HC-12"} <= _failing(nbformat.read(p, as_version=4), p)


@pytest.mark.parametrize("case", DEFECTS)
def test_gate_detects_its_defect(minimal, case):
    gate, change = DEFECTS[case]
    nb, path = _inject(minimal, change)
    assert _failing(nb, path) == {gate}, _gates(nb, path)


def test_g15_exempts_notation_metadata_headings_and_years(minimal):
    def change(nb):
        _edit(_tag(nb, "explainer"), "bounded by 1", "bounded by 1 and 0.613")
        _edit(_md(nb, FILLED["result"]), "The output", "As in Experiment 3 and after Shannon (1948), with $x_{37}$, the output")
    nb, path = _inject(minimal, change)
    assert _failing(nb, path) == set(), _gates(nb, path)


def test_g15_matches_digits_shown_not_rounded(minimal):
    def change(nb):
        _code(nb, "Experiment 1").outputs[0].text = "0.950000\n1,400\n0.9512\n"
        _edit(_md(nb, FILLED["result"]), "0.5", "0.95 over 1400 patients (and 0.951)")
    nb, path = _inject(minimal, change)
    ok, why = _gates(nb, path)["G15"]
    assert not ok and "0.951" in why and "0.95," not in why and "1400" not in why, why


def test_review_cell_is_the_reviewers_words_not_the_notebooks(minimal):
    """A review cell quotes register markers, numbers no output shows and causes: G4, G15 and W2 do not read it."""
    nb, path = _inject(minimal, lambda nb: review.set_review(nb, review.standing(FINDINGS), "2026-11-30"))
    assert _failing(nb, path) == set(), _gates(nb, path)
    assert _gates(nb, path)["G16"][1] == "review cell last; 2 finding(s) standing"
    assert "U1" not in nb.cells[-1].source and C.part(nb.cells[-1]) == C.REVIEW


def test_w3_counts_causes_that_name_no_test(minimal):
    def change(nb):
        _edit(_md(nb, FILLED["result"]), "patients.", "patients. It is high because the panel is wide. "
              "It is high because of scale (Experiment 2). One reading is that it is high because of age. "
              "Length matters because short vectors are noisy, untested here.")
        _edit(_md(nb, "## Where it breaks"), "pair.", "pair, which is why ranking fails.")
    nb, path = _inject(minimal, change)
    ok, why = _gates(nb, path)["W3"]
    assert ok and why.startswith("warn: 2 causal sentence(s) name no test"), why
    assert "because the panel is wide" in why and "which is why ranking fails" in why and "Experiment 2" not in why


def test_built_00_01_01_passes_every_gate():
    nb = nbformat.read(BUILT, as_version=4)
    if nb.metadata.get("ml_mastery", {}).get("status") not in validate.BUILT:
        pytest.skip("00.01.01 is not built")
    if not any(C.part(c) for c in nb.cells):
        pytest.skip("00.01.01 was built before the seven-part contract")
    assert _failing(nb, BUILT) == set(), _gates(nb, BUILT)
    assert LIVE <= set(_gates(nb, BUILT))
