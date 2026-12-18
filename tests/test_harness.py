"""H11 — stigmergy: no agent file names another agent. H1 — next.py returns the first stub on a fresh scaffold."""
import json
import os
import re
import shutil
import subprocess
import sys

import yaml

ROOT = os.path.join(os.path.dirname(__file__), "..")

def test_h11_agents_do_not_name_each_other():
    agents = {f[:-3] for f in os.listdir(os.path.join(ROOT, ".claude", "agents")) if f.endswith(".md")}
    for a in agents:
        body = open(os.path.join(ROOT, ".claude", "agents", f"{a}.md")).read().split("---", 2)[-1]
        for other in agents - {a}:
            assert not re.search(rf"\b{other}\b", body, re.I), f"{a}.md names {other}"

def test_h1_next_is_first_stub(tmp_path):
    # a fresh scaffold, not the live tree (where 00.01.01 is already built)
    for d in ("scripts", "curriculum", "library", "datasets"):  # the manifest loader checks library keys and dataset exports
        shutil.copytree(os.path.join(ROOT, d), tmp_path / d, ignore=shutil.ignore_patterns("__pycache__"))
    subprocess.run([sys.executable, "scripts/scaffold.py", "--module", "00"], capture_output=True, cwd=tmp_path, check=True)
    out = subprocess.run([sys.executable, "scripts/next.py"], capture_output=True, text=True, cwd=tmp_path).stdout.strip()
    assert out.endswith("00_mathematical_foundations/01_linear_algebra/01_vectors_matrices_operations.ipynb")

def test_little_book_runs_on_empty_repo():
    r = subprocess.run([sys.executable, "scripts/little_book.py"], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0 and os.path.exists(os.path.join(ROOT, "LITTLE_BOOK.md"))

def test_should_halt_on_the_last_two_rows_of_any_run(tmp_path):
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from ledger import should_halt
    path = tmp_path / "ledger.jsonl"
    def ledger(*verdicts):
        rows = [{"kind": v, "by": "human", "reason": "test"} if v == "halt_cleared" else {"id": f"00.01.{i:02d}", "verdict": v}
                for i, v in enumerate(verdicts)]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return path
    assert should_halt(ledger("BUILT", "BLOCKED", "BLOCKED"))
    assert not should_halt(ledger("BLOCKED", "BUILT", "BLOCKED"))
    assert not should_halt(ledger("BLOCKED"))
    assert not should_halt(tmp_path / "no_ledger.jsonl")
    # clearing resets the window: only rows after the last halt_cleared count
    assert not should_halt(ledger("BLOCKED", "BLOCKED", "halt_cleared", "BLOCKED"))
    assert should_halt(ledger("BLOCKED", "halt_cleared", "BLOCKED", "BLOCKED"))

def test_clear_halt_refuses_without_a_terminal(tmp_path):
    # a throwaway repo with a halt in place, so only the terminal rule stands between the command and a commit
    (tmp_path / "scripts").mkdir()
    (tmp_path / "learn").mkdir()
    shutil.copy(os.path.join(ROOT, "scripts", "ledger.py"), tmp_path / "scripts")
    row = {"ts": "2026-11-30T00:00:00+00:00", "id": "00.01.01", "path": "x.ipynb", "attempt": 1, "verdict": "BLOCKED",
           "gates": "8/14 pass", "skeptic": "n/a", "findings": "", "by": "builder"}  # complete, so a run without the rule commits
    (tmp_path / "ledger.jsonl").write_text(json.dumps(row) + "\n")
    (tmp_path / "LEDGER.md").write_text("")
    (tmp_path / "learn" / "HALT").write_text("HALT\n")
    def git(*args):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
                              cwd=tmp_path, capture_output=True, text=True, check=True).stdout
    git("init", "-q")
    git("add", ".")
    git("commit", "-qm", "init")
    head, rows = git("rev-parse", "HEAD"), (tmp_path / "ledger.jsonl").read_text()
    r = subprocess.run([sys.executable, "scripts/ledger.py", "clear-halt", "test"], cwd=tmp_path,
                       stdin=subprocess.DEVNULL, capture_output=True, text=True)
    assert r.returncode == 2 and "clear-halt must be run by a person at a terminal" in r.stderr
    assert (tmp_path / "ledger.jsonl").read_text() == rows and (tmp_path / "learn" / "HALT").exists()
    assert git("rev-parse", "HEAD") == head and git("status", "--porcelain") == ""


def test_review_cell_set_replace_clear():
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import contract as C
    import review
    from nbformat.v4 import new_markdown_cell, new_notebook
    nb = new_notebook(cells=[new_markdown_cell("# t")])
    out = "VERDICT: REVISE\nF1: GOAL — cell 3 — x — evidence\n  continued evidence\nF2: LEVEL — cell 9 — y — z\nU1: TRUTH — Unknown — w\nATTEMPTS: 2"
    found = review.standing(out)
    assert found == ["F1: GOAL — cell 3 — x — evidence\ncontinued evidence", "F2: LEVEL — cell 9 — y — z"]
    review.set_review(nb, found, "2026-11-30")
    assert len(nb.cells) == 2 and C.part(nb.cells[-1]) == C.REVIEW and nb.cells[-1].source.startswith(C.REVIEW_HEADING)
    assert "2026-11-30" in nb.cells[-1].source and "U1" not in nb.cells[-1].source
    review.set_review(nb, found[:1], "2026-12-01")  # a person's /skeptic REVISE replaces it
    assert len(nb.cells) == 2 and "F2" not in nb.cells[-1].source
    review.clear_review(nb)  # a person's /skeptic PASS clears it
    assert len(nb.cells) == 1


def test_ledger_records_findings_standing_and_keeps_reverdicts_out_of_agent_metrics(tmp_path, monkeypatch):
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import argparse

    import ledger
    monkeypatch.setattr(ledger, "LEDGER", tmp_path / "ledger.jsonl")
    monkeypatch.setattr(ledger, "MD", tmp_path / "LEDGER.md")
    monkeypatch.setattr(ledger, "HALT", tmp_path / "HALT")
    def add(**kw):
        base = dict(id="00.01.01", path="p", attempt=1, verdict="BUILT", gates="13/13 pass", skeptic="REVISE", findings="",
                    tokens=None, usd=None, seconds=None, abstained=0, exploratory=0, by="builder", findings_standing=None)
        ledger.add(argparse.Namespace(**{**base, **kw}))
    add(id="00.01.02", verdict="BLOCKED", attempt=2)
    add(id="00.01.02", verdict="BUILT", attempt=2, by="harness", findings_standing=3)
    add(id="00.01.03", findings_standing=2)
    rows = ledger.read_rows(tmp_path / "ledger.jsonl")
    assert [r["findings_standing"] for r in rows] == [None, 3, 2]
    head = "\n".join(ledger.summary())
    assert "**Built** 1 ·" in head and "**Re-verdict to built** 1" in head and "**Findings standing** 5" in head
    assert "**pass^1** 1/2" in head  # the harness re-verdict is not the agents' pass


def test_next_eligibility_is_status_not_ledger_history(tmp_path):
    # a fresh scaffold of module 00 whose ledger has a BLOCKED row for 00.01.01
    for d in ("scripts", "curriculum", "library", "datasets"):
        shutil.copytree(os.path.join(ROOT, d), tmp_path / d, ignore=shutil.ignore_patterns("__pycache__"))
    subprocess.run([sys.executable, "scripts/scaffold.py", "--module", "00"], capture_output=True, cwd=tmp_path, check=True)
    row = {"ts": "2026-11-30T00:00:00+00:00", "id": "00.01.01", "path": "x", "attempt": 2, "verdict": "BLOCKED"}
    (tmp_path / "ledger.jsonl").write_text(json.dumps(row) + "\n")
    nxt = lambda: subprocess.run([sys.executable, "scripts/next.py"], capture_output=True, text=True, cwd=tmp_path).stdout.strip()
    assert nxt().endswith("01_linear_algebra/01_vectors_matrices_operations.ipynb")  # status stub: returned
    p = tmp_path / "00_mathematical_foundations/01_linear_algebra/01_vectors_matrices_operations.ipynb"
    nb = json.loads(p.read_text()); nb["metadata"]["ml_mastery"]["status"] = "blocked"; p.write_text(json.dumps(nb))
    assert nxt().endswith("01_linear_algebra/02_eigenvalues_decomposition.ipynb")  # status blocked: skipped


def test_next_topic_order_comes_after_the_rest_and_overrides_tier(tmp_path):
    # modules 00 (tier 1) and 11 (tier 3): topics with no `order:` first, then by it across modules, notebooks in sequence
    for d in ("scripts", "curriculum", "library", "datasets"):
        shutil.copytree(os.path.join(ROOT, d), tmp_path / d, ignore=shutil.ignore_patterns("__pycache__"))
    for m in ("00", "11"):
        subprocess.run([sys.executable, "scripts/scaffold.py", "--module", m], capture_output=True, cwd=tmp_path, check=True)
    path = tmp_path / "curriculum" / "curriculum.yaml"
    man = yaml.safe_load(path.read_text())
    want = {"00.01": 3, "11.02": 1, "11.01": 2}
    for m in man["modules"]:
        for i, t in enumerate(m["topics"], 1):
            t.pop("order", None)
            if f"{m['id']}.{i:02d}" in want:
                t["order"] = want[f"{m['id']}.{i:02d}"]
    path.write_text(yaml.safe_dump(man, allow_unicode=True, sort_keys=False))
    out = subprocess.run([sys.executable, "scripts/next.py", "--n", "99", "--json"], capture_output=True, text=True, cwd=tmp_path).stdout
    ids = [json.loads(r)["id"] for r in out.splitlines()]
    assert ids[0] == "00.02.01" and not any(i.startswith(tuple(want)) for i in ids[:-5])
    assert ids[-5:] == ["11.02.01", "11.01.01", "00.01.01", "00.01.02", "00.01.03"]


def test_next_teachback_previous_in_topic_then_every_fifth(tmp_path):
    # a fresh scaffold of module 00; teach-back when the previous notebook in the topic has ≥ 2 findings standing, else every fifth
    for d in ("scripts", "curriculum", "library", "datasets"):
        shutil.copytree(os.path.join(ROOT, d), tmp_path / d, ignore=shutil.ignore_patterns("__pycache__"))
    subprocess.run([sys.executable, "scripts/scaffold.py", "--module", "00"], capture_output=True, cwd=tmp_path, check=True)
    la = tmp_path / "00_mathematical_foundations/01_linear_algebra"
    def built(name):
        p = la / name; nb = json.loads(p.read_text()); nb["metadata"]["ml_mastery"]["status"] = "built"; p.write_text(json.dumps(nb))
    def ledger(*rows):  # (id, verdict, skeptic, findings_standing)
        (tmp_path / "ledger.jsonl").write_text("".join(json.dumps(
            {"id": i, "verdict": v, "skeptic": s, "findings_standing": n}) + "\n" for i, v, s, n in rows))
    def nxt():
        r = json.loads(subprocess.run([sys.executable, "scripts/next.py", "--json"], capture_output=True, text=True, cwd=tmp_path).stdout)
        return r["id"], r["teachback"]
    built("01_vectors_matrices_operations.ipynb")
    ledger(("00.01.01", "BUILT", "REVISE", 2))
    assert nxt() == ("00.01.02", True)   # previous in the topic: 2 standing
    ledger(("00.01.01", "BUILT", "REVISE", 1))
    assert nxt() == ("00.01.02", False)  # 1 standing: a REVISE alone no longer triggers
    ledger(("00.01.01", "BUILT", "REVISE", 3), ("00.01.01", "ACCEPTED", "PASS", 0))
    assert nxt() == ("00.01.02", False)  # its latest row counts: a human PASS cleared the findings
    ledger(("00.01.01", "BUILT", "PASS", 0), *[(f"00.09.0{k}", "BUILT", "PASS", 0) for k in (1, 2, 3)])
    assert nxt() == ("00.01.02", True)   # four built: the next is the fifth
    built("02_eigenvalues_decomposition.ipynb"); built("03_svd_low_rank_approximation.ipynb")
    ledger(("00.01.01", "BUILT", "PASS", 0), ("00.01.02", "BUILT", "PASS", 0), ("00.01.03", "BUILT", "REVISE", 3))
    assert nxt() == ("00.02.01", False)  # first in its topic: another topic's findings do not carry over
