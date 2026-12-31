"""H11 — stigmergy: no agent file names another agent. H1 — next.py returns the first stub on a fresh scaffold."""
import ast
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


def test_digest_add_puts_the_entry_first_and_the_recurrence_report_counts_it(tmp_path, monkeypatch):
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import ledger
    digest = tmp_path / "digest.md"
    digest.write_text("# Skeptic Digest\n\nNewest first.\n\n## 00.01.01\n\nRound 1:\nF1: GOAL — cell 3 — old — evidence\n")
    r1, r2 = tmp_path / "round1.txt", tmp_path / "round2.txt"
    r1.write_text("```\nVERDICT: REVISE\nF1: DOMINGOS — cell 5 — a — b\nF2: BOX — cell 7 — c — d\nATTEMPTS: 1\n```\n")
    r2.write_text("VERDICT: REVISE\nF1: LEVEL — cell 16 — e — f\nU1: RASHOMON — Unknown — g\n")
    ledger.digest_add("00.01.02", "BUILT — 1 standing.", "One lesson.", [str(r2), str(r1)], path=digest)
    text = digest.read_text()
    assert text.index("## 00.01.02") < text.index("## 00.01.01") and text.startswith("# Skeptic Digest\n\nNewest first.\n\n## 00.01.02")
    assert text.index("Round 2:") < text.index("Round 1:") and "```" not in text and "Lesson: One lesson." in text
    monkeypatch.setattr(ledger, "DIGEST", digest)
    ledger.digest()  # parses without error; the checks below are counted by notebook


def test_show_changed_lists_only_cells_that_differ(tmp_path):
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import show
    from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook, new_output
    def nb(text, out):
        c = new_code_cell("print(1)", outputs=[new_output("stream", name="stdout", text=out)])
        return new_notebook(cells=[new_markdown_cell("hook"), c, new_markdown_cell(text)])
    old, new = nb("result 0.81", "0.81\n"), nb("result 0.84", "0.84\n")
    assert show.changes(new, old) == {1: "text output changed", 2: "source changed"}
    assert show.changes(old, old) == {}
    out = show.show(new, keep={2})
    assert "[cell 2 · untagged · markdown]" in out and "print(1)" not in out


def test_tokens_counts_from_the_t0_command_and_only_subagents_launched_after_it(tmp_path):
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import tokens
    def msg(mid, n, tools=()):
        content = [{"type": "tool_use", "id": t, "name": name, "input": inp} for t, name, inp in tools]
        return json.dumps({"message": {"id": mid, "usage": {"input_tokens": n, "output_tokens": 1}, "content": content}})
    sub = tmp_path / "s1" / "subagents"
    sub.mkdir(parents=True)
    (tmp_path / "s1.jsonl").write_text("\n".join([
        msg("a", 100, [("t-old", "Agent", {"prompt": "Build x"})]),                     # an earlier notebook
        msg("b", 10, [("t-start", "Bash", {"command": "date +%s > scratch/01.01.01/.t0"})]),
        msg("b", 20),                                                                    # the same message, final usage
        msg("c", 30, [("t-new", "Agent", {"prompt": "Build y"})]),
        msg("d", 40, [("t-end", "Bash", {"command": "echo $(( $(date +%s) - $(cat scratch/01.01.01/.t0) ))"})])]))
    for name, tid, n in (("agent-old", "t-old", 1000), ("agent-new", "t-new", 5)):
        (sub / f"{name}.meta.json").write_text(json.dumps({"toolUseId": tid}))
        (sub / f"{name}.jsonl").write_text(msg(name, n))
    assert tokens.count("s1", "01.01.01", tmp_path) == (6, 21 + 31 + 41)  # reading .t0 at the end is not a start


def test_next_lane_offers_only_its_prefixes_and_module_overrides_it(tmp_path):
    # modules 00 and 11: scratch/lane narrows the queue to whole id parts; --module overrides it (HARNESS.md T2)
    for d in ("scripts", "curriculum", "library", "datasets"):
        shutil.copytree(os.path.join(ROOT, d), tmp_path / d, ignore=shutil.ignore_patterns("__pycache__"))
    for m in ("00", "11"):
        subprocess.run([sys.executable, "scripts/scaffold.py", "--module", m], capture_output=True, cwd=tmp_path, check=True)
    def ids(*args):
        out = subprocess.run([sys.executable, "scripts/next.py", "--n", "999", "--json", *args],
                             capture_output=True, text=True, cwd=tmp_path).stdout
        return [json.loads(r)["id"] for r in out.splitlines()]
    every = ids()
    assert any(i.startswith("00.") for i in every) and any(i.startswith("11.") for i in every)
    (tmp_path / "scratch").mkdir()
    lane = tmp_path / "scratch" / "lane"
    lane.write_text("11.02\n")
    assert ids() == [i for i in every if i.startswith("11.02.")] != []
    lane.write_text("00.01 11")
    assert ids() == [i for i in every if i.startswith(("00.01.", "11."))]
    lane.write_text("1")  # whole id parts: "1" is not module 11
    r = subprocess.run([sys.executable, "scripts/next.py"], capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 1 and r.stdout == ""
    lane.write_text("11")
    assert ids("--module", "00") == [i for i in every if i.startswith("00.")]  # --module overrides the lane


def test_three_lanes_merge_one_after_another_with_every_digest_entry_ledger_row_and_test_whole(tmp_path):
    # the repo's .gitattributes and T2's git config. Lanes b and c fork from main; each build adds a digest entry at
    # the top, a ledger row and a test. a merges b, builds again, merges c; b fast-forwards, builds, and a merges it again.
    def git(*a):
        return subprocess.run(["git", *a], cwd=tmp_path, capture_output=True, text=True, check=True)
    git("init", "-q", "-b", "main")
    for k, v in (("user.name", "t"), ("user.email", "t@t"), ("commit.gpgsign", "false"),
                 ("merge.conflictStyle", "diff3"), ("merge.ours.driver", "true")):
        git("config", k, v)
    shutil.copy(os.path.join(ROOT, ".gitattributes"), tmp_path / ".gitattributes")
    (tmp_path / "learn").mkdir(); (tmp_path / "tests").mkdir()
    head = "# Skeptic Digest\n\nNewest first.\n\n"
    old = "## 10.01.01\n\nBUILT; 0 standing.\n\nRound 1:\nVERDICT: PASS\n"
    def entry(nid, n, word):  # shares most of its lines with the other lanes' entries, as real entries do
        return (f"## {nid}\n\nBUILT; {n} standing.\n\nLesson: {word}.\n\nRound 2:\nVERDICT: REVISE\nF1: 🔬 — cell 2 — {word} two\n\n"
                f"Round 1:\nVERDICT: REVISE\nF1: 🔬 — cell 2 — {word} one\n\n")
    def test(word):
        return f"\n\ndef test_{word}():\n    assert 1 + 1 == 2\n"
    base = {"learn/digest.md": head + old, "ledger.jsonl": '{"id": "10.01.01"}\n',
            "tests/test_methods.py": "import math\n\n\ndef test_base():\n    assert math.pi > 3\n", "LEDGER.md": "base\n"}
    def read(p):
        return (tmp_path / p).read_text()
    def write(files):
        for p, s in files.items():
            (tmp_path / p).write_text(s)
    def build(br, nid, n, word):  # one notebook's edits to the shared files, committed on branch br
        git("checkout", "-q", br)
        write({"learn/digest.md": read("learn/digest.md").replace(head, head + entry(nid, n, word), 1),
               "ledger.jsonl": read("ledger.jsonl") + json.dumps({"id": nid}) + "\n",
               "tests/test_methods.py": read("tests/test_methods.py") + test(word), "LEDGER.md": f"{br} {nid}\n"})
        git("commit", "-qam", nid)
    def merge(br):  # T2 step 1, then the commit of step 5
        git("checkout", "-q", "a")
        r = subprocess.run(["git", "merge", "--no-ff", "--no-commit", br], cwd=tmp_path, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        assert not any(m in read(p) for p in base for m in ("<<<<<<<", "|||||||", ">>>>>>>"))
        git("commit", "-qm", f"merge {br}")
    write(base); git("add", "-A"); git("commit", "-qm", "base")
    for br in "abc":
        git("branch", br, "main")
    builds = [("a", "13.03.01", 1, "alpha"), ("b", "20.01.01", 2, "beta"), ("c", "17.01.01", 0, "gamma"),
              ("a", "14.02.01", 1, "delta"), ("b", "19.01.01", 3, "epsilon"), ("a", "16.02.01", 0, "zeta")]
    E = {b[1]: entry(*b[1:]) for b in builds}
    for b in builds[:3]:
        build(*b)
    merge("b")
    assert read("learn/digest.md") == head + E["13.03.01"] + E["20.01.01"] + old  # every entry whole, blank lines included
    build(*builds[3])  # lane A builds on between merges
    merge("c")
    assert read("learn/digest.md") == head + E["14.02.01"] + E["13.03.01"] + E["20.01.01"] + E["17.01.01"] + old
    git("checkout", "-q", "b"); git("merge", "-q", "--ff-only", "a")  # step 5's fast-forward, then lane B's next batch
    build(*builds[4]); build(*builds[5])
    merge("b")
    order = ["16.02.01", "19.01.01", "14.02.01", "13.03.01", "20.01.01", "17.01.01"]
    assert read("learn/digest.md") == head + "".join(E[i] for i in order) + old
    ids = [json.loads(x)["id"] for x in read("ledger.jsonl").splitlines()]
    assert ids == ["10.01.01", "13.03.01", "20.01.01", "14.02.01", "17.01.01", "16.02.01", "19.01.01"]
    src = read("tests/test_methods.py")
    ast.parse(src)
    assert src == base["tests/test_methods.py"] + "".join(test(w) for w in ("alpha", "beta", "delta", "gamma", "zeta", "epsilon"))
    names = re.findall(r"^def (test_\w+)", src, re.M)
    assert len(names) == len(set(names)) == 7  # T2 step 4: no test name twice
    assert read("LEDGER.md") == "a 16.02.01\n"  # ours: LEDGER.md is regenerated after the merge


def test_next_fix_offers_built_notebooks_with_findings_once_in_build_order(tmp_path):
    # a fresh scaffold of module 00: the fix pass takes built notebooks whose review cell holds F-lines, each once
    for d in ("scripts", "curriculum", "library", "datasets"):
        shutil.copytree(os.path.join(ROOT, d), tmp_path / d, ignore=shutil.ignore_patterns("__pycache__"))
    subprocess.run([sys.executable, "scripts/scaffold.py", "--module", "00"], capture_output=True, cwd=tmp_path, check=True)
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import nbformat
    import review
    la = tmp_path / "00_mathematical_foundations/01_linear_algebra"
    def built(name, findings=(), dataset=None):
        p = la / name; nb = nbformat.read(p, as_version=4); nb.metadata["ml_mastery"]["status"] = "built"
        if dataset:
            nb.metadata["ml_mastery"]["dataset"] = dataset
        review.set_review(nb, list(findings), "2026-12-31"); nbformat.write(nb, p)
    def fix(*args):
        r = subprocess.run([sys.executable, "scripts/next.py", "--fix", "--json", "--n", "99", *args], capture_output=True, text=True, cwd=tmp_path)
        return [(json.loads(l)["id"], json.loads(l)["standing"]) for l in r.stdout.splitlines()]
    def ledger(*rows):
        (tmp_path / "ledger.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    built("01_vectors_matrices_operations.ipynb", ["F1: GOAL — cell 3 — a — b", "F2: LEVEL — cell 16 — c — d"])
    built("02_eigenvalues_decomposition.ipynb")  # built, no review cell: nothing to fix
    built("03_svd_low_rank_approximation.ipynb", ["F1: BOX — cell 2 — e — f"], dataset="ledger")
    assert fix() == [("00.01.01", 2)]  # the notebook whose data is the ledger is held back
    assert fix("--meta") == [("00.01.01", 2), ("00.01.03", 1)]
    ledger({"id": "00.01.01", "verdict": "BUILT", "by": "fix", "findings_standing": 2})
    assert fix("--meta") == [("00.01.03", 1)]  # taken once: its latest row is a fix row
    ledger({"id": "00.01.01", "verdict": "BUILT", "by": "fix"}, {"id": "00.01.01", "verdict": "BUILT", "by": "builder"})
    assert fix() == [("00.01.01", 2)]  # a later row (a rebuild) supersedes the fix row
    out = subprocess.run([sys.executable, "scripts/review.py", str(la / "01_vectors_matrices_operations.ipynb"), "--print"],
                         capture_output=True, text=True, cwd=tmp_path).stdout
    assert out.strip() == "F1: GOAL — cell 3 — a — b\n\nF2: LEVEL — cell 16 — c — d"


def test_ledger_counts_fix_rows_apart_from_reverdicts(tmp_path, monkeypatch):
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import argparse

    import ledger
    monkeypatch.setattr(ledger, "LEDGER", tmp_path / "ledger.jsonl")
    monkeypatch.setattr(ledger, "MD", tmp_path / "LEDGER.md")
    monkeypatch.setattr(ledger, "HALT", tmp_path / "HALT")
    def add(**kw):
        base = dict(id="00.01.01", path="p", attempt=2, verdict="BUILT", gates="13/13 pass", skeptic="REVISE", findings="",
                    tokens=None, usd=None, seconds=None, abstained=0, exploratory=0, by="builder", findings_standing=3)
        ledger.add(argparse.Namespace(**{**base, **kw}))
    add()
    add(attempt=1, skeptic="PASS", by="fix", findings_standing=0)
    head = "\n".join(ledger.summary())
    assert "**Built** 1 ·" in head and "**Re-verdict to built** 0" in head and "**Fix pass** 1" in head
    assert "**Findings standing** 0" in head  # the fix row is the latest: its count is what stands
