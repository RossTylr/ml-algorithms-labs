# novikov2025 — study brief

## Citation
Novikov, A., Vũ, N., Eisenberger, M., et al. and Balog, M. (2025). AlphaEvolve: a coding agent for scientific and algorithmic discovery. Google DeepMind white paper, arXiv:2506.13131v1.

## Central figure
Figure 8, ablations. x: fraction of the compute budget, 0–100%. y: the target metric aggregated over targets, higher is better; left, low-rank tensor decompositions for matrix multiplication; right, kissing-number configurations. Lines: the full method; no evolution (the same initial program fed to the model every time); no context in the prompt; on the left also no meta-prompt evolution, no full-file evolution, small base model only. Shades: within-target standard deviation, averaged over three runs from different seeds.

Method (Figure 2): sample a parent and "inspirations" from a database of scored programs, let language models (Gemini 2.0 Flash and Pro) propose a code diff, score the child with the user's `evaluate`, add it to the database, repeat.

Claim: "each of the components is responsible for a significant improvement in the results."

## Result
Improved the best known rank for 14 matrix-multiplication tensors, including 48 scalar multiplications for 4 × 4 complex matrices (Strassen's recursion needs 49). On over 50 open mathematical problems it matched the best known construction in about 75% and beat it in about 20%. A scheduling heuristic recovers 0.7% of Google's fleet-wide compute, confirmed after roll-out. Stated limitation: only problems with an automated evaluator.

## What synthetic data cannot test
- That a language model proposing edits, rather than a fixed random mutation, is what makes evolution work: a notebook's mutations involve no language model.
- Results resting on an exact evaluator. A clinical classifier's evaluator is a validation score on finite patients, so "better" carries sampling error the paper's evaluators do not.
- That a found solution holds after deployment: the scheduling heuristic was checked across the real fleet; synthetic patients have no deployment.

## Reproduce in spirit
1. Build a search space small enough to train every member several times, so each member's accuracy on fresh patients is known.
2. Search it at one budget three ways: evolution (mutate a good member of a growing database), no evolution (mutate the initial program every time), random draws.
3. Plot the best found against fraction of budget, over many search replicates, with spread.
4. Score each pick on fresh patients, not by its own search score.
