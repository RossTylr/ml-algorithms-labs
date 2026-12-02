# wasserstein2016 — study brief

## Citation
Wasserstein, R. L., and Lazar, N. A. (2016). The ASA's Statement on p-Values: Context, Process, and Purpose. *The American Statistician* 70(2), 129–133. doi:10.1080/00031305.2016.1154108

## Central figure
The paper has no figure. Its centre is a definition and six principles (Section 3). A p-value is the probability, under a specified statistical model, that a summary of the data would be equal to or more extreme than the one observed. (1) p-values can indicate how incompatible the data are with a specified model, including its assumptions. (2) They do not measure the probability that the hypothesis is true, or that the data arose by chance alone. (3) Conclusions and decisions should not rest only on whether p passes a threshold. (4) Proper inference needs full reporting. (5) A p-value does not measure the size or importance of an effect. (6) By itself it is a poor measure of evidence: p near 0.05 is weak evidence, and a large p is not evidence for the null. Any figure built in its spirit is ours.

## Result
A consensus statement, not a study ("Nothing in the ASA statement is new"); it leaves out alternative hypotheses, error types and power on purpose. Section 4 names supplements: intervals, likelihood ratios, Bayes factors, decision models, false discovery rates. "No single index should substitute for scientific reasoning."

## What synthetic data cannot test
- Principle 4 is about what researchers choose to report; a generator with pre-registered analyses cannot show it, only the arithmetic of multiplicity.
- Principle 3's context (design, measurement quality, outside evidence) does not exist in a generator.
- Here the null is true or false by construction, so p can be set beside the truth (principle 2); on real patients the truth is never known.
- Uniform p under the null rests on independence and random allocation, which a generator guarantees and real data may not.

## Reproduce in spirit
1. Run many trials where the null is true by construction: p is uniform, p ≤ 0.05 about 5% of the time (principles 1–2).
2. Repeat one small study with a known effect: show how far p moves between draws (principles 3, 6).
3. Show the same effect giving different p at different precision, and tests with different assumptions disagreeing (principles 5, 1).
4. Report the estimate and its interval beside every p.
