# guyon2004 — study brief

## Citation
Guyon, I. and Elisseeff, A. (2003). An Introduction to Variable and Feature Selection. *Journal of Machine Learning Research* 3, 1157–1182 (the library key says 2004).

## Central figure
Figure 3, "A variable useless by itself can be useful together with others", led in by Figures 1–2. Each panel is a scatter-plot matrix of two variables for two classes, with each variable's class-wise histogram on the diagonal; the axes are the variables' values. (a) One variable's class histograms overlap completely, yet beside the other it separates the classes better than the useful one alone. (b) XOR: four clumps at the corners of a unit square; neither variable separates the classes, the pair does. Figures 1–2: averaging two independent "redundant" variables gains √2 in separation; very high correlation does not mean no complementarity. Claim: scoring variables one at a time (a filter, such as correlation with the target) can discard variables that matter beside others.

## Result
An editorial survey, not a trial. Taxonomy: filters rank variables apart from the predictor; wrappers score subsets by a predictor's held-out performance (greedy forward or backward search); embedded methods select while training (ℓ1 or ℓ0 penalties, recursive elimination). Feature construction: products of variables for interdependence; square root, log or inverse before a correlation. Validation: a separate test set; random "probe" variables as a stopping rule. Advice: try the simplest things first, with a linear predictor and a correlation ranking as baselines; sophisticated selection helped, "but the improvements are not always significant".

## What synthetic data cannot test
- Whether real admissions hold variables useless alone but useful together: a generator holds only the dependencies written into it.
- The paper's regime: thousands of variables, often under 100 examples; here, nine features and thousands of patients.
- Stability of a selection across samples, sites and years: generated patients are independent draws from one fixed equation.
- Causes: selection finds predictors, not mechanisms; a generator's equation is known, so the question never arises.

## Reproduce in spirit
1. Construct a feature (a product of two variables) and score it alone: |correlation| with the outcome (filter).
2. Score it in context: held-out error removed when added beside the other features (wrapper).
3. Show where the two disagree, both ways, and use the generator's equation to say which was right.
4. Put the disagreement in a figure.
