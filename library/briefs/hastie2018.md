# hastie2018 — study brief

## Citation
Hastie, T., Tibshirani, R. and Tibshirani, R. J. *Best Subset, Forward Stepwise, or Lasso? Analysis and Recommendations Based on Extensive Comparisons.* Preprint; the copy read is undated (library key: 2018).

## Central figure
The library says "Fig. 1 relative risk vs SNR". In the PDF, Figure 1 is degrees of freedom against nonzeros; relative risk against SNR is the top-left panel of Figures 5–8. Horizontal: SNR = Var f(x)/Var ε, 0.05 to 6 (log). Vertical: relative risk RR = (β̂ − β₀)ᵀΣ(β̂ − β₀)/β₀ᵀΣβ₀ (0 perfect, 1 the null model; not a risk ratio). Lines: best subset, forward stepwise, lasso, relaxed lasso; mean of 10 repetitions ± 1 SE; ρ = 0.35; first s coefficients 1, rest 0. Figure 2: RR against nonzeros at SNR 0.7 and 2.0. Claim: neither dominates; the less aggressive lasso wins at low SNR, best subset at high.

## Result
Settings (n, p, s): (100, 10, 5), (500, 100, 5), (50, 1000, 5), (100, 1000, 10), three correlations; tuning on a validation set of size n. Relative test error curves of lasso and best subset crossed near SNR 1.22 (low setting), 0.42 (medium), often never with p = 1000. Forward stepwise ≈ best subset; the relaxed lasso was best overall. Tuned for prediction, the lasso kept far more nonzeros than the truth. Realistic proportion of variance explained is argued to be about 0.2 (SNR 0.25), and absolute differences in it between methods are small. Best subset had 3 minutes per subset size.

## What synthetic data cannot test
- A real panel's SNR: a generator fixes it; "real PVE is often near 0.2" needs real data.
- Whether real effects are exactly or only weakly sparse: a generator writes its zeros in.
- Real correlation structure: a generator holds only the dependence written into it.
- Support recovery when E(y | x) is not linear, which the authors flag as a target that may rank methods differently.

## Reproduce in spirit
1. Fix a sparse truth with a known best linear predictor β₀; score RR on new patients.
2. Move along the signal axis. If the generator fixes SNR, varying n is only a stand-in: n·SNR is the information in the orthogonal Gaussian sequence model, but with p fixed, n/p moves too (least squares' risk goes as p/(n − p − 1), not p/n).
3. Tune each penalty by cross-validation; plot RR (mean ± SE) for the less and more aggressive methods.
4. Count nonzeros against the true support.
