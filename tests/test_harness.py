"""H11 — stigmergy: no agent file names another agent. H1 — next.py returns the first stub on a fresh scaffold."""
import json
import os
import re
import shutil
import subprocess
import sys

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
