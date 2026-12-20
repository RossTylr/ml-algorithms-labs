# taylor2018 — study brief

## Citation
Taylor, S. J. and Letham, B. (2018). Forecasting at Scale. *The American Statistician* 72(1), 37–45. doi:10.1080/00031305.2017.1380080.

## Central figure
Figure 7: forecast horizon (30–180 days) against smoothed mean absolute percentage error, five methods, one Facebook series, nine simulated forecast dates. Prophet, on default settings, runs at about 20%, below ets, snaive, tbats and auto.arima at every horizon. Claim: a decomposable regression beats automated procedures on a series with strong weekly and yearly seasons and trend changes. Figures 3 and 4 show the forecasts behind it.

**The manifest asks for a changepoint prior sweep. The paper has none.** It describes the knob in words (3.1.3, 3.1.4, 3.4): τ "directly controls the flexibility" of the trend; as τ goes to 0 the fit becomes one straight line; as τ grows "training error will drop" while projected intervals widen. Our sweep tests those sentences; it reproduces no figure.

## Result
y(t) = trend + seasons + holidays + error. The trend is a joined-up line whose slope changes by δⱼ at S candidate dates, δⱼ ~ Laplace(0, τ); seasons are Fourier series (10 yearly waves, 3 weekly) with normal priors; fitted as a most probable (MAP) estimate by L-BFGS. On choosing τ: "there likely is not enough historical data to select the best regularization parameters via cross-validation", so defaults, adjusted by an analyst. Known dates of product changes can be given as changepoints. In Figure 4's third forecast "the model has not yet learned that the trend has changed".

## What synthetic data cannot test
- Whether Prophet wins on real series: one Facebook series and no hospital here; our seasons have nearly Prophet's own form.
- The analyst in the loop, the paper's main proposal: it reports "only anecdotal empirical evidence" for it.
- Holidays, outliers and real trend changes: the generator has none, and any we add has the shape we chose.

## Reproduce in spirit
1. Sweep τ from very stiff to very loose on series with no change, a step and a bend, and show training error beside later error.
2. Refit at a run of past dates, each time with only the days before (the paper's simulated historical forecasts).
3. Pick τ from those past forecasts alone and price that choice against the default.
4. Tell the model a known date, as the paper allows, and tell a rival too.
