# macnab2022 — study brief

## Citation
MacNab, Y. C. (2022). Bayesian disease mapping: Past, present, and future. *Spatial Statistics* 50, 100593.

## Central figure
A review, so the centre is Table 1, not a map: the models in common use for log relative risks, each by its mean and variance given the neighbours. The intrinsic CAR (iCAR) draws an area towards the plain average of its neighbours, with variance σ²/(number of neighbours). BYM (Besag, York and Mollié, 1991) adds an unstructured part: ψ = ψs + ψh. MBYM (MacNab, 2011) rewrites this as √λ·ψs + √(1−λ)·ψh, so that one weight λ splits the spatial from the unstructured. The proper CAR and Leroux CAR complete the five.

Figure 1 is the paper's own example: posterior relative risks for the 87 counties of Minnesota from COVID-19 counts (January 2020 to February 2021), under two adaptive CARs, with and without five covariates.

Claim: raw ratios of observed to expected counts are unstable when counts are small; borrowing strength steadies them, and a full Bayesian fit carries the doubt through.

## Result
None of the five models wins in every situation, so prior sensitivity analysis is part of the job. BYM is "highly parameterized": its two scales need informative or weakly informative priors. A single smoothing setting gives smooth maps and misses sharp local differences, which adaptive CARs (Table 3) try to allow. In the Minnesota weekly data the adaptive models gave similar risks (Table 5, DIC).

## What synthetic data cannot test
- Whether a real disease varies smoothly between neighbours: our generator makes it do so.
- Whether an area's excess has a cause that could be acted on; omitted covariates are the paper's reading of both parts.
- Expected counts that are wrong, through census error or migration; ours are exact.
- Irregular borders, and infection that crosses them.
- Change over weeks, the paper's main example.

## Reproduce in spirit
1. Put observed and expected counts on a 7 × 7 grid; neighbours share an edge or a corner.
2. Fit the two-part model, iCAR plus unstructured, with one weight for the split.
3. Map the raw ratio, the smoothed risk and the chance of a raised risk side by side.
4. Report the weight with its range, under several priors.
5. Show which areas moved most, and what a lone high area looks like after smoothing.
