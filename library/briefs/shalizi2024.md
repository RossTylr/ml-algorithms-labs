# shalizi2024 — study brief

## Citation
Shalizi, C. R. (2024). *The Truth about Linear Regression*. Lecture notes, Carnegie Mellon University (draft, May 2024); chapters 3, 6, 8, 18.

## Central figure
Figure 8.6 (with 8.5): Chicago daily deaths (vertical) against daily mean temperature (horizontal, °F), the least-squares line, 95% confidence limits for the mean (dashed) and 95% prediction limits (solid). The confidence band is narrow, widening slightly away from mean temperature; the prediction band is far wider, its width mostly σ̂, the scatter about the line. Claim: a prediction interval does not shrink to zero as n grows; coverage far from nominal in some region of x is "a Bad Sign" (8.2.1).

## Result
A textbook. Residuals against the predictor should be a constant-width blur around zero; changing width or curvature means non-constant variance or a wrong form (6.1; Figs 6.2–6.4). s²_pred(x) = σ̂²(1 + 1/n + (x − x̄)²/(n s²_X)) (8.20). Transforming the response changes what coefficients mean: g⁻¹ of the fitted g(Y) is not E[Y | X] (8.14), but prediction limits transform back exactly (8.27); a log is justified when causes multiply (6.3). Leverage depends only on x; Cook's D grows with leverage and residual (18.38). Table 18.1: one outlying point moved a slope from 1.84 to 1.67; Fig. 18.7: apparent outliers may mean the wrong pattern; change the model before deleting. The slope is an expected difference between groups, not the effect of changing X (3.1.4).

## What synthetic data cannot test
- Whether a log model is true of real stays (multiplying causes) or a fan comes from an omitted predictor: the generator writes the outcome as exp(linear), so the log is right by construction.
- The slope as a causal effect: the generator puts the predictor in the outcome's formula, so slope and effect coincide by construction; in real records the slope is an expected difference (3.1.4).
- Correlated noise over time (Figs 6.5–6.6): generated patients are independent.
- Whether an outlier is an error or another population (18.6): a planted point's origin is known; a real one needs its records investigated.

## Reproduce in spirit
1. Draw the line with 95% confidence and prediction bands (Figs 8.5–8.6); count coverage by region of x.
2. Plot residuals and their size against the predictor (Figs 6.2, 6.4).
3. Refit on log(y); transform the limits back; recount coverage.
4. Add one extreme point; compare the lines (Table 18.1); read its leverage and Cook's distance.
