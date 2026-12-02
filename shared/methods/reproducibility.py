"""shared.methods.reproducibility — reproducible clinical analysis (module 01, Reproducibility, 01): where run-to-run
variation in a trial analysis comes from, and how to pin it. The Monte Carlo standard error of a permutation p-value; the
generator's own per-patient treatment effect, the truth an estimate is checked against; a trial analysis script, run in a
brand-new Python process under a chosen hash seed; notebook cells run in a real Jupyter kernel in any order, with the run
numbers a saved notebook would show; and the one-top-to-bottom-run check that scripts/validate.py's G12 applies.

The permutation test itself is shared.methods.statistics.permutation_test: its `seed` goes to np.random.default_rng, so
an int starts a fresh seeded stream, a Generator is used (and advanced) as it is, and None draws fresh entropy from the
operating system — whatever np.random.seed set."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np

__all__ = ["monte_carlo_se", "generator_effect", "trial_script", "run_fresh", "run_cells", "in_order"]

N_PERM = 2000
# the trial analysis a fresh process runs: the trial CSV on stdin; {rng} sets up the random numbers, {sites} orders the
# per-site loop; a p-value for all patients, milder (baseline below average), more severe, then each site; JSON out
_SCRIPT = '''import io, json, sys
import numpy as np
import pandas as pd
from shared.methods import statistics as st
df = pd.read_csv(io.BytesIO(sys.stdin.buffer.read()))
{rng}
def p_value(d):
    t = (d.arm == "treatment").to_numpy()
    return st.permutation_test(d.outcome_12w.to_numpy()[t], d.outcome_12w.to_numpy()[~t], {n_perm}, seed=rng)
out = {{"all patients": p_value(df), "milder": p_value(df[df.baseline_score < 0]),
       "more severe": p_value(df[df.baseline_score >= 0])}}
for site in {sites}:
    out[site] = p_value(df[df.site == site])
print(json.dumps(out))
'''


def monte_carlo_se(p, n_perm: int):
    """Monte Carlo standard error of a permutation p-value estimated from n_perm random relabellings.

    🗣️ Plain: a p-value worked out from 2,000 random shuffles is itself an estimate, like a poll of 2,000 people; ask
    again with other shuffles and it moves, typically by about this much. Four times the shuffles halves the wobble.
    💻 Developer: sqrt(p * (1 - p) / n_perm), elementwise for an array p; O(1) per value.
    🔬 Technical: given the data, each random relabelling reaches the observed gap independently with probability p (the
    exact permutation p-value), so B·p̂ ~ Binomial(B, p) and SD(p̂) = √(p(1 − p)/B); p̂ is plugged in for p.

    Hand-derived: monte_carlo_se(0.05, 2000) = √(0.05 · 0.95 / 2000) = √0.00002375 = 0.0048734;
    monte_carlo_se(0.5, 100) = 0.05; monte_carlo_se(0, 100) = 0.
    """
    p = np.asarray(p, float)
    out = np.sqrt(p * (1 - p) / n_perm)
    return float(out) if out.ndim == 0 else out


def generator_effect(baseline, adherence, true_effect: float = -0.35, slope: float = 0.4):
    """Each treated patient's true effect on the 12-week symptom score under datasets.load_trial's mechanism.

    🗣️ Plain: the made-up trial decides each treated patient's benefit before any outcome is drawn: a base effect, larger
    for patients who start more severe, scaled down by how much of the treatment they took. Its average over the treated
    patients is the answer the trial's estimate is trying to find.
    💻 Developer: true_effect * (1 + slope * baseline) * adherence, elementwise; O(n). It is load_trial's own line
    (datasets/__init__.py: `effect = true_effect * (1 + 0.4 * baseline) * adherence`); the extract records baseline and
    adherence to 2 decimals, so this is the mechanism at the recorded values.
    🔬 Technical: τᵢ = τ(1 + γbᵢ)aᵢ with τ = −0.35 SD and γ = 0.4 (load_trial's return_truth). Under randomisation the
    mean of τᵢ over the treated patients is an unbiased stand-in for the trial's average effect of being allocated
    treatment, the quantity a difference in mean outcome between the arms estimates.

    Hand-derived: generator_effect(0, 1) = −0.35; generator_effect(1, 0.5) = −0.35 · 1.4 · 0.5 = −0.245;
    generator_effect(−2.5, 1) = 0 (the effect vanishes 2.5 SD below average severity).
    """
    return true_effect * (1 + slope * np.asarray(baseline, float)) * np.asarray(adherence, float)


def trial_script(rng: str, sites: str, n_perm: int = N_PERM) -> str:
    """The trial analysis as a stand-alone Python script: permutation p-values for all patients, two severity subgroups
    and each site, with the random numbers set up by `rng` and the sites visited in the order `sites` gives.

    🗣️ Plain: the whole analysis written out as one file, so a brand-new copy of Python can run it with nothing else.
    The two lines that differ between versions are the one that sets up the random numbers and the one that decides
    the order the sites are analysed in.
    💻 Developer: _SCRIPT.format(rng=rng, sites=sites, n_perm=n_perm). The script reads the trial CSV (columns arm,
    baseline_score, site, outcome_12w) from stdin and prints JSON {analysis: p}. Every p-value calls
    statistics.permutation_test(..., seed=rng): rng = np.random.default_rng(42) is one stream shared by every analysis,
    so each one's shuffles depend on how many were drawn before it; rng = 42 gives each analysis its own fresh stream.
    🔬 Technical: with a shared stream, analysis j starts from the stream's state after every draw of the analyses before
    it, so p̂ⱼ depends on their order; with a seed per call, p̂ⱼ depends on (data, seed) only.

    Hand-derived: on four patients — treatment outcomes 1 (baseline −1) and 2 (baseline 1), control 3 (−1) and 4 (1),
    all at site "A" — run_fresh(trial_script("rng = 42", "sorted(set(df.site))"), csv) is {"all patients": 1/3 (2 of
    the 6 relabellings reach the gap of 2), "milder": 1.0, "more severe": 1.0, "A": 1/3}.
    """
    return _SCRIPT.format(rng=rng, sites=sites, n_perm=n_perm)


def run_fresh(source: str, data: bytes = b"", hash_seed: int | None = None, cwd: str | None = None):
    """Run a Python script in a brand-new Python process, with data on its standard input; return the JSON it prints.

    🗣️ Plain: hand the analysis to a new copy of Python that has never seen this notebook, with nothing remembered and
    no leftover variables, and read back its answer. Each new copy of Python shuffles the order of unordered
    collections (sets) its own way; hash_seed fixes that shuffle so a run can be replayed exactly.
    💻 Developer: subprocess.run([sys.executable, '-c', source], input=data, cwd=cwd, env=os.environ plus
    PYTHONHASHSEED=str(hash_seed), or without PYTHONHASHSEED when None, so Python picks one at random); json.loads of
    stdout, or {'error': last line of stderr}. With -c, the working folder is on sys.path, so `shared` imports when cwd
    is the repository root. O(cost of the script) plus process start-up.
    🔬 Technical: evaluates the script in a new interpreter sharing nothing with the caller but the environment
    variables, the installed packages and the file system. PYTHONHASHSEED keys the SipHash of str and bytes; the
    iteration order of a set of strings (or a dict built from one) follows those hashes, while an int hashes to itself.

    Hand-derived: run_fresh("import json, sys; print(json.dumps(len(sys.stdin.buffer.read())))", b"abc") == 3;
    run_fresh("import json; print(json.dumps(list({'a', 'b', 'c', 'd', 'e'})))", hash_seed=k) is the same list each time
    for the same k, and differs between some k.
    """
    env = {k: v for k, v in os.environ.items() if k != "PYTHONHASHSEED"}
    if hash_seed is not None:
        env["PYTHONHASHSEED"] = str(hash_seed)
    r = subprocess.run([sys.executable, "-c", source], input=data, cwd=cwd, env=env, capture_output=True)
    out = r.stdout.decode().strip()
    return json.loads(out) if r.returncode == 0 and out else {"error": (r.stderr.decode().strip().splitlines() or ["no output"])[-1]}


def run_cells(sources, order, cwd: str | None = None, probe: str | None = None, kernel: str = "ml-algorithms-labs",
              timeout: int = 120) -> dict:
    """Run notebook cells in a fresh Jupyter kernel in any order; return what the saved notebook would show.

    🗣️ Plain: a notebook's kernel is its memory. Every cell that runs changes what it remembers, and a cell run again
    works on whatever is in memory now, not on what was there when it first ran. This runs the cells in the order given,
    as an analyst clicking up and down the page might, and reports what the saved notebook would show: each cell's last
    printout and, in square brackets, when it last ran.
    💻 Developer: nbformat.v4.new_notebook of code cells; with nbclient.NotebookClient(...).setup_kernel(): for i in
    order: execute_cell(cells[i], i); after each step the expression `probe` is evaluated silently (user_expressions,
    which does not advance the run number). Returns {'counts': [run number per cell, None if never run], 'outputs':
    [each cell's text output as saved], 'probe': [probe's value after each step, as text] or None}. O(sum of the
    cells' costs) plus kernel start-up.
    🔬 Technical: the kernel state is a namespace S; a cell is a map cᵢ: S → S × output; an order σ gives
    S_σ = c_σm ∘ … ∘ c_σ1(S₀). The saved notebook shows, for each cell, its output at its last run in σ and that run's
    index; Restart & Run All is σ = (1, …, k). Two orders reach the same state only when the cells they swap commute.

    Hand-derived: run_cells(['x = 1', 'x = x + 1', 'print(x)'], [0, 1, 1, 2], probe='x') gives counts [1, 3, 4],
    outputs ['', '', '3'] and probe ['1', '2', '3', '3']; with order [0, 1, 2], counts [1, 2, 3] and outputs ['', '', '2'].
    """
    import nbformat
    from nbclient import NotebookClient
    from nbclient.util import run_sync

    nb = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(s) for s in sources])
    client = NotebookClient(nb, kernel_name=kernel, timeout=timeout, resources={"metadata": {"path": cwd or os.getcwd()}})
    seen = [] if probe else None
    with client.setup_kernel(stderr=subprocess.DEVNULL):          # the kernel's own start-up log, not the cells' output
        for i in order:
            client.execute_cell(nb.cells[i], i)
            if probe:
                rep = run_sync(client.kc.execute_interactive)("", silent=True, user_expressions={"v": probe}, timeout=timeout)
                v = rep["content"]["user_expressions"]["v"]
                seen.append(v["data"]["text/plain"] if v.get("status") == "ok" else f"{v.get('ename')}")
    text = lambda c: "".join(o.get("text", "") if o.get("output_type") == "stream" else o.get("data", {}).get("text/plain", "")
                             if o.get("output_type") != "error" else f"{o.get('ename')}: {o.get('evalue')}" for o in c.outputs)
    return {"counts": [c.execution_count for c in nb.cells], "outputs": [text(c).strip() for c in nb.cells], "probe": seen}


def in_order(counts) -> bool:
    """True when a saved notebook's run numbers read 1, 2, …, k down the page: one run from the top.

    🗣️ Plain: each code cell in a saved notebook shows, in square brackets, when it was run. If they read 1, 2, 3 … down
    the page, the notebook was run once, top to bottom, in a fresh kernel; any other pattern means some cells were run
    out of turn, run again or skipped, and the saved results may come from a memory the page does not show.
    💻 Developer: list(counts) == list(range(1, len(counts) + 1)); O(k). It is the condition scripts/validate.py's G12
    applies to every notebook in this repository.
    🔬 Technical: tests σ = (1, …, k) from the last-run indices alone. It is necessary, not sufficient, for the saved
    outputs to be one run's: a cell edited after it ran keeps its count and its old output.

    Hand-derived: in_order([1, 2, 3]) is True; in_order([1, 4, 3, 5]) is False; in_order([1, None]) is False.
    """
    return list(counts) == list(range(1, len(counts) + 1))
