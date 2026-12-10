# breiman2001 — study brief

## Citation
Breiman, L. (2001). Random Forests. *Machine Learning* 45, 5–32.

## Central figure
Figure 1, sonar data (60 inputs, 208 examples; 80 repeats with 10% held out; 100 trees). x-axis: F, the inputs drawn at random at each node (1–50). Top: out-of-bag strength and correlation against F. Bottom: test-set and out-of-bag error (%) against F. Past F ≈ 4 strength is flat while correlation keeps rising; both errors dip from F = 1 to about 4–8, then rise slowly, the out-of-bag curve the steadier. Claim: error is set by the trees' strength and their correlation, so the randomness should cut correlation and keep strength; out-of-bag estimates can choose F with no test set.

## Result
Adding trees does not overfit: the error converges almost surely (Theorem 1.2). PE* ≤ ρ̄(1 − s²)/s² (Theorem 2.3), s the mean margin of right-class over wrong-class votes, ρ̄ the trees' mean margin correlation; Breiman calls it "likely to be loose". Unpruned trees on bootstrap samples with F = 1 or int(log₂M + 1) matched AdaBoost on 20 data sets (Table 2), and the two F differed by under 1% on average. Out-of-bag estimates use about a third of the trees, so they overstate error unless run past convergence. With 5% of labels flipped, forests degraded far less than AdaBoost (Table 4). §10 ranks variables by noising each in the out-of-bag data; two variables carrying the same information both look important, yet the second adds nothing once the first is in.

## What synthetic data cannot test
- The benchmark against AdaBoost on real data sets.
- Whether real readmission favours small F: here we chose the share of irrelevant items.
- Whether importance reveals mechanism in medical data: we can check it only because we wrote the generator.
- Robustness to wrong labels (Table 4): this generator mislabels no one.
- The multi-class strength (eq. 9): readmission has two classes.

## Reproduce in spirit
1. Grow forests for F = 1 to all items on shared resamples.
2. Estimate strength and correlation out of bag and on new patients (Fig. 1, top).
3. Set out-of-bag error beside new-patient error; choose F out of bag (Fig. 1, bottom).
4. Compare ρ̄(1 − s²)/s² with the error it bounds.
5. Noise each item out of bag to rank importance (§10).
