"""shared.methods.kde — kernel density estimation from scratch (11.01.01, Kernel Density Estimation): a smooth curve
for how readings are spread, made by putting a small bump (the kernel) on every patient's reading and adding the bumps
up. The width of the bumps (the bandwidth) comes from Silverman's rule of thumb, from Scott's rule (any number of
dimensions, a full bandwidth matrix) or from likelihood cross-validation. The curve's share below a value and its
quantiles give a reference range; the integrated squared error scores it against a known true curve.
In two dimensions the Gaussian estimate is sliced at one value of its first column (age) to give the conditional
quantiles of its second (a reference range by age).

Conventions. Every one-dimensional kernel is scaled to variance 1, so the bandwidth h is the standard deviation of each
bump whatever the kernel (as in R's density()): gaussian φ(u); epanechnikov 3/(4√5)·(1 − u²/5) on |u| ≤ √5; box
1/(2√3) on |u| ≤ √3. Weights, where a function takes them, must be non-negative and are rescaled to sum to 1. In d
dimensions the kernel is Gaussian with covariance H, the bandwidth matrix. Logs are natural. Cross-validation holds
three n × n tables at once (8·n² bytes each: 23 MB at 1,700 patients).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.special import ndtr

__all__ = ["kernel_pdf", "kernel_cdf", "kde_pdf", "kde_cdf", "kde_quantile", "silverman_bandwidth", "scott_bandwidth",
           "likelihood_cv", "ise", "kde_nd_pdf", "conditional_mixture", "conditional_quantile"]

KERNELS = ("gaussian", "epanechnikov", "box")
_R5, _R3, _SQ2PI = math.sqrt(5.0), math.sqrt(3.0), math.sqrt(2.0 * math.pi)
_CHUNK = 4_000_000  # kernel evaluations held in memory at once


def _kernel(kernel: str) -> str:
    if kernel not in KERNELS:
        raise ValueError(f"kernel must be one of {KERNELS}, not {kernel!r}")
    return kernel


def _weights(n: int, weights) -> np.ndarray:
    if weights is None:
        return np.full(n, 1.0 / n)
    w = np.asarray(weights, float).ravel()
    if w.size != n or (w < 0).any() or w.sum() <= 0:
        raise ValueError("weights must be non-negative, one per reading, and not all zero")
    return w / w.sum()


def _out(x: np.ndarray, flat: np.ndarray):
    return flat.reshape(x.shape) if x.ndim else float(flat[0])


def kernel_pdf(u, kernel: str = "gaussian"):
    """The height of one bump at u standard deviations from its centre: the kernel K(u), scaled to variance 1.

    🗣️ Plain: the shape of the small heap of sand each patient's reading adds to the pile: a bell (gaussian), a
    rounded dome that stops dead (epanechnikov) or a flat brick (box). Every shape is scaled to the same spread, so a
    bandwidth means the same width whichever shape is used.
    💻 Developer: gaussian exp(−u²/2)/√(2π); epanechnikov 3/(4√5)·(1 − u²/5) where |u| ≤ √5, else 0; box 1/(2√3)
    where |u| ≤ √3, else 0. Vectorised, O(len(u)).
    🔬 Technical: each K is a symmetric probability density with ∫u²K(u)du = 1; R(K) = ∫K² is 1/(2√π) = 0.2821
    (gaussian), 3/(5√5) = 0.2683 (epanechnikov) and 1/(2√3) = 0.2887 (box). At equal variance the AMISE-optimal
    bandwidth scales as R(K)^(1/5), so the three need bandwidths within 2% of one another. The epanechnikov kernel
    has the smallest AMISE (Epanechnikov 1969); for the same AMISE the gaussian needs about 5% more readings and the
    box about 8% more (Silverman 1986, Table 3.1: efficiencies 0.951 and 0.930).

    Hand-derived: kernel_pdf(0) = 1/√(2π) = 0.39894228; kernel_pdf(1) = 0.24197072; kernel_pdf(0, 'epanechnikov') =
    3/(4√5) = 0.33541020; kernel_pdf(0, 'box') = 1/(2√3) = 0.28867513; kernel_pdf(√5, 'epanechnikov') = 0.
    """
    u = np.asarray(u, float)
    k = _kernel(kernel)
    if k == "gaussian":
        out = np.exp(-0.5 * u * u) / _SQ2PI
    elif k == "epanechnikov":
        out = np.where(np.abs(u) <= _R5, 0.75 / _R5 * (1.0 - u * u / 5.0), 0.0)
    else:
        out = np.where(np.abs(u) <= _R3, 0.5 / _R3, 0.0)
    return out if out.ndim else float(out)


def kernel_cdf(u, kernel: str = "gaussian"):
    """The share of one bump lying below u standard deviations from its centre: ∫ K up to u.

    🗣️ Plain: of the sand one patient adds, how much lies to the left of a point. Adding these shares over all
    patients gives the share of the whole pile below the point, which is what a reference range is read from.
    💻 Developer: gaussian Φ(u); epanechnikov ½ + ¾(v − v³/3) with v = u/√5 clipped to [−1, 1]; box (u + √3)/(2√3)
    clipped to [0, 1]. Vectorised, O(len(u)).
    🔬 Technical: 𝒦(u) = ∫_{−∞}^u K(t) dt, the distribution function of the unit-variance kernel; continuous and
    non-decreasing, 𝒦(0) = ½ by symmetry.

    Hand-derived: kernel_cdf(0) = 0.5 for every kernel; kernel_cdf(√5/2, 'epanechnikov') = ½ + ¾(0.5 − 0.125/3) =
    0.84375; kernel_cdf(√3/2, 'box') = 0.75; kernel_cdf(1.959964) = 0.975.
    """
    u = np.asarray(u, float)
    k = _kernel(kernel)
    if k == "gaussian":
        out = ndtr(u)
    elif k == "epanechnikov":
        v = np.clip(u / _R5, -1.0, 1.0)
        out = 0.5 + 0.75 * (v - v ** 3 / 3.0)
    else:
        out = np.clip((u + _R3) / (2.0 * _R3), 0.0, 1.0)
    return out if np.ndim(out) else float(out)


def _sum_kernel(x, data, h, kernel, weights, fn):
    x = np.asarray(x, float)
    d = np.asarray(data, float).ravel()
    w = _weights(d.size, weights)
    if h <= 0:
        raise ValueError("bandwidth h must be positive")
    flat = x.ravel()
    out = np.empty(flat.size)
    step = max(1, _CHUNK // max(d.size, 1))
    for s in range(0, flat.size, step):
        out[s:s + step] = fn((flat[s:s + step, None] - d[None, :]) / h, kernel) @ w
    return x, out


def kde_pdf(x, data, h: float, kernel: str = "gaussian", weights=None):
    """The kernel density estimate at x: the bumps of width h on every reading, added up and scaled to area 1.

    🗣️ Plain: drop a small heap of sand of width h on each healthy patient's reading and look at the height of the
    pile at x. Where readings crowd together the heaps pile up; where they are sparse the pile is low. A narrow h
    gives a jagged pile that copies the patients seen; a wide h smears it into a low, broad mound.
    💻 Developer: f(x) = Σᵢ wᵢ K((x − xᵢ)/h)/h, with wᵢ = 1/n unless weights are given; an (m × n) kernel table,
    built in chunks; O(m·n) time, O(min(m·n, 4·10⁶)) memory.
    🔬 Technical: f̂_h(x) = Σᵢ wᵢ h⁻¹K((x − xᵢ)/h) (Rosenblatt 1956; Parzen 1962). For a twice-differentiable f and
    unit-variance K, E f̂_h(x) = f(x) + ½h²f″(x) + o(h²) and Var f̂_h(x) = R(K)f(x)/(nh) + o(1/(nh)) with equal
    weights, so f̂_h is consistent at x if h → 0 and nh → ∞. The estimate's variance is the sample's (divisor n) plus
    h².

    Hand-derived: data [0, 1, 3], h = 1, gaussian: f(1) = (φ(1) + φ(0) + φ(2))/3 = (0.24197072 + 0.39894228 +
    0.05399097)/3 = 0.23163466. One reading at 0 with h = 2: f(0) = φ(0)/2 = 0.19947114.
    """
    x, out = _sum_kernel(x, data, h, kernel, weights, kernel_pdf)
    return _out(x, out / h)


def kde_cdf(x, data, h: float, kernel: str = "gaussian", weights=None):
    """The share of the kernel density estimate below x: each bump's share below x, added up.

    🗣️ Plain: the share of the whole sand pile lying to the left of x. Read the other way round, the reading below
    which 2.5% of the pile lies and the reading below which 97.5% lies fence off the middle 95%: a reference range.
    💻 Developer: F(x) = Σᵢ wᵢ 𝒦((x − xᵢ)/h), 𝒦 = kernel_cdf; chunked like kde_pdf; O(m·n).
    🔬 Technical: F̂_h(x) = ∫_{−∞}^x f̂_h = Σᵢ wᵢ 𝒦((x − xᵢ)/h), a continuous distribution function: the empirical
    one convolved with the kernel. E F̂_h(x) = F(x) + ½h²f′(x) + o(h²) for a smooth F.

    Hand-derived: data [0, 1, 3], h = 1, gaussian: F(1) = (Φ(1) + Φ(0) + Φ(−2))/3 = (0.84134475 + 0.5 +
    0.02275013)/3 = 0.45469829.
    """
    x, out = _sum_kernel(x, data, h, kernel, weights, kernel_cdf)
    return _out(x, out)


def kde_quantile(data, q, h: float, kernel: str = "gaussian", weights=None, tol: float = 1e-10):
    """Quantiles of the kernel density estimate: the reading below which a share q of the estimated curve lies.

    🗣️ Plain: walk along the readings from the left until a share q of the sand pile is behind you. With q = 0.025
    and 0.975 the two stopping points are the lower and upper limits of a 95% reference range drawn from the curve,
    rather than counted off the patients one by one.
    💻 Developer: bisection on F(x) = q, vectorised over q, starting from [min(data) − 12h, max(data) + 12h], until
    the bracket is narrower than tol (about 40 steps); each step O(len(q)·n).
    🔬 Technical: Q̂(q) = inf{x : F̂_h(x) ≥ q}, the generalised inverse of kde_cdf; unique where f̂_h > 0, which holds
    everywhere for the gaussian kernel. A wide h stretches the estimate, whose variance is the sample's plus h², so
    the gaussian kernel's limits move out by roughly a factor √(1 + h²/s²).

    Hand-derived: one reading at 0, h = 2, gaussian: Q(0.975) = 2 × 1.959964 = 3.91992797; one reading at 0, h = 1,
    box: Q(0.75) = √3/2 = 0.86602540; readings [0, 10], h = 1, box: Q(0.25) = 0 (the middle of the first brick).
    """
    q = np.asarray(q, float)
    d = np.asarray(data, float).ravel()
    w = _weights(d.size, weights)
    lo = np.full(q.shape, d.min() - 12.0 * h)
    hi = np.full(q.shape, d.max() + 12.0 * h)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        below = np.asarray(kde_cdf(mid, d, h, kernel, w)) < q
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        if np.max(hi - lo) < tol:
            break
    out = 0.5 * (lo + hi)
    return out if out.ndim else float(out)


def silverman_bandwidth(x) -> float:
    """Silverman's rule of thumb for the bandwidth: 0.9 × min(SD, IQR/1.34) × n^(−1/5).

    🗣️ Plain: a quick, no-search choice of bump width. It asks how widely the readings are spread (the SD, or the
    spread of the middle half if that is smaller) and how many patients there are, and gives the width that would be
    about right if the readings formed a bell curve, trimmed a little so that a lopsided or two-humped spread is not
    smoothed flat.
    💻 Developer: s = SD (divisor n − 1); IQR from numpy's default quartiles; a = min(s, IQR/1.34), or s if that is
    0; return 0.9·a·n^(−0.2). O(n log n). Matches R's bw.nrd0 whenever the readings have any spread.
    🔬 Technical: Silverman (1986, eq. 3.31). With a gaussian kernel and a Normal f of SD σ, the AMISE-optimal
    bandwidth is (4/3)^(1/5)·σ·n^(−1/5) = 1.06σn^(−1/5) (eq. 3.28). IQR/1.34 estimates σ for a Normal f and is
    smaller than s for heavy tails or skew; the factor 0.9 < 1.06 guards against oversmoothing two humps. So for a
    Normal f the rule gives about 0.85 of the AMISE-optimal width, whose AMISE is about 5% above the optimum.

    Hand-derived: x = [1, 2, 3, 4, 5]: s = √2.5 = 1.58113883; IQR = 4 − 2 = 2, 2/1.34 = 1.49253731; 5^(−0.2) =
    0.72477966; h = 0.9 × 1.49253731 × 0.72477966 = 0.97358462.
    """
    x = np.asarray(x, float).ravel()
    if x.size < 2:
        raise ValueError("need at least two readings")
    s = x.std(ddof=1)
    q75, q25 = np.percentile(x, [75, 25])
    a = min(s, (q75 - q25) / 1.34) or s
    if a <= 0:
        raise ValueError("readings have no spread")
    return float(0.9 * a * x.size ** -0.2)


def scott_bandwidth(X, diagonal: bool = False) -> np.ndarray:
    """Scott's rule for a gaussian kernel in d dimensions: the bandwidth matrix H = n^(−2/(d+4)) × the data's covariance.

    🗣️ Plain: in two dimensions each bump is a small hill on a map (age across, reading up). Scott's rule shapes
    every hill like the whole scatter of patients, shrunk by an amount that depends only on how many patients there
    are: if older patients read higher, the hills lean the same way. With diagonal=True the hills are kept upright.
    💻 Developer: S = np.cov(X, rowvar=False, ddof=1); zero its off-diagonal if diagonal; return n^(−2/(d+4))·S, a
    (d × d) array. O(n·d²). The same matrix as scipy.stats.gaussian_kde(X.T).covariance (its 'scott' factor).
    🔬 Technical: Scott (1992, ch. 6): for a Normal f the AMISE-optimal bandwidth along axis k is close to
    σ_k·n^(−1/(d+4)) (the constant (4/(d+2))^(1/(d+4)) is 1 at d = 2 and 1.06 at d = 1); H = n^(−2/(d+4))Σ̂ uses
    the full covariance, so the kernel is tilted along the data's correlation. In one dimension the rule gives
    s·n^(−1/5).

    Hand-derived: X = [[0, 0], [2, 0], [0, 2], [2, 2]]: Σ̂ = (4/3)·I, n^(−1/3) = 4^(−1/3) = 0.62996052, so H =
    0.83994737·I; x = [1, 2, 3, 4, 5]: H = 2.5 × 5^(−0.4) = 1.31326390, h = 1.14597727.
    """
    X = np.asarray(X, float)
    X = X[:, None] if X.ndim == 1 else X
    n, d = X.shape
    S = np.atleast_2d(np.cov(X, rowvar=False, ddof=1))
    if diagonal:
        S = np.diag(np.diag(S))
    return n ** (-2.0 / (d + 4)) * S


def likelihood_cv(data, hs, kernel: str = "gaussian") -> dict:
    """Likelihood cross-validation: the bandwidth, among hs, under which each reading is best predicted by the curve
    built from all the other readings.

    🗣️ Plain: hide one patient, build the curve from everyone else, and ask how high the curve stands at the hidden
    patient's reading; repeat for every patient and average the logs of those heights. Too narrow a width leaves each
    hidden patient in a gap between other patients' heaps; too wide a width spreads every heap thin. The width with
    the best average wins.
    💻 Developer: D = xᵢ − xⱼ (n × n); for each h: K = kernel_pdf(D/h)/h with a zero diagonal; f₋ᵢ = row sums/(n − 1);
    score(h) = mean log f₋ᵢ. Returns dict(h, index, hs, score); the first h wins a tie. O(len(hs)·n²) time, O(n²)
    memory.
    🔬 Technical: leave-one-out likelihood CV (Habbema, Hermans and van den Broek 1974; Duin 1976). Each term has
    expectation E log f̂₋ᵢ(Xᵢ) = ∫ f log f − E KL(f ‖ f̂_{n−1}), with f̂_{n−1} an estimate from n − 1 readings, so
    maximising the score targets the expected Kullback–Leibler loss, not squared error. With a compact kernel a
    reading with no neighbour within its support scores log 0 = −∞. If every reading is tied with another (readings
    rounded to few digits), the score rises without limit as h → 0, so the smallest h offered wins.

    Hand-derived: data [0, 1, 3], gaussian, h = 1: f₋₀(0) = (φ(1) + φ(3))/2 = 0.12320129, f₋₁(1) = (φ(1) + φ(2))/2 =
    0.14798085, f₋₂(3) = (φ(3) + φ(2))/2 = 0.02921141; score = mean log = −2.51260140. At h = 2 the score is
    −2.13353768, so of hs [1, 2] the rule picks 2.
    """
    d = np.asarray(data, float).ravel()
    n = d.size
    if n < 2:
        raise ValueError("need at least two readings")
    hs = np.asarray(hs, float).ravel()
    k = _kernel(kernel)
    D = d[:, None] - d[None, :]
    D2 = D * D if k == "gaussian" else None
    score = np.empty(hs.size)
    for j, h in enumerate(hs):
        K = np.exp(D2 * (-0.5 / (h * h))) / (_SQ2PI * h) if k == "gaussian" else kernel_pdf(D / h, k) / h
        np.fill_diagonal(K, 0.0)
        with np.errstate(divide="ignore"):
            score[j] = np.log(K.sum(1) / (n - 1)).mean()
    best = int(np.argmax(score))
    return {"h": float(hs[best]), "index": best, "hs": hs, "score": score}


def _trapezoid(y, x) -> float:
    y, x = np.asarray(y, float), np.asarray(x, float)
    return float(((y[1:] + y[:-1]) * np.diff(x)).sum() / 2.0)


def ise(grid, f_hat, f_true) -> float:
    """Integrated squared error: the area of the squared gap between an estimated curve and the true one.

    🗣️ Plain: at every reading on a fine ruler, how far the estimated curve sits above or below the true curve,
    squared so that misses either way count, and added up along the ruler. Zero means the curves coincide. Only a
    simulation can compute it, because only there is the true curve known.
    💻 Developer: trapezoid rule on (f_hat − f_true)² over the grid; O(len(grid)). The grid must cover where either
    curve has mass.
    🔬 Technical: ISE(h) = ∫ (f̂_h − f)² dx for one sample; its expectation is the MISE, whose large-sample form, the
    AMISE R(K)/(nh) + ¼h⁴R(f″), is what the normal-reference rules minimise.

    Hand-derived: grid [0, 1, 2], f_hat [0, 1, 0], f_true [0, 0, 0]: ½(0 + 1)·1 + ½(1 + 0)·1 = 1.
    """
    return _trapezoid((np.asarray(f_hat, float) - np.asarray(f_true, float)) ** 2, grid)


def kde_nd_pdf(points, data, H) -> np.ndarray:
    """The gaussian kernel density estimate in d dimensions at the given points, with bandwidth matrix H.

    🗣️ Plain: on a map with age across and the reading up, every patient adds a small hill shaped by H; the height
    of all the hills together at a spot says how crowded healthy patients are there. Lines of equal height (contours)
    ring the crowded middle, like contours on a hill map.
    💻 Developer: L = cholesky(H); whiten points and data by L⁻¹; f(p) = mean over i of exp(−‖L⁻¹(p − xᵢ)‖²/2) /
    ((2π)^(d/2)·det L); chunked over points; O(m·n·d) time.
    🔬 Technical: f̂_H(p) = n⁻¹ Σᵢ φ_H(p − xᵢ), φ_H the N(0, H) density (Scott 1992, ch. 6; Wand and Jones 1995,
    ch. 4). H must be symmetric positive definite.

    Hand-derived: data [[0, 0]], H = I: f(0, 0) = 1/(2π) = 0.15915494, f(1, 0) = e^(−½)/(2π) = 0.09653235; data
    [[0, 0], [2, 0]], H = I: f(1, 0) = 0.09653235 (each hill is 1 away).
    """
    X = np.atleast_2d(np.asarray(data, float))
    P = np.atleast_2d(np.asarray(points, float))
    L = np.linalg.cholesky(np.atleast_2d(np.asarray(H, float)))
    Xw, Pw = np.linalg.solve(L, X.T).T, np.linalg.solve(L, P.T).T
    norm = 1.0 / ((2 * math.pi) ** (X.shape[1] / 2) * float(np.prod(np.diag(L))) * len(X))
    out = np.empty(len(P))
    step = max(1, _CHUNK // max(len(X), 1))
    for s in range(0, len(P), step):
        d2 = ((Pw[s:s + step, None, :] - Xw[None, :, :]) ** 2).sum(-1)
        out[s:s + step] = np.exp(-0.5 * d2).sum(1) * norm
    return out


def conditional_mixture(data, a, H) -> dict:
    """The two-dimensional gaussian estimate sliced at first-column value a: a weighted mix of bell curves for the
    second column.

    🗣️ Plain: to read the range at age a off the age-and-reading map, look only along the line at age a. Every
    patient's hill crosses that line as a bell curve; patients whose age is near a cross it high and count a lot,
    patients far from a count little. If the hills lean (Scott's rule tilts them with the data), each bell is centred
    a little up or down from the patient's own reading, along the lean.
    💻 Developer: wᵢ ∝ exp(−(a − aᵢ)²/(2H₁₁)); mᵢ = yᵢ + (H₁₂/H₁₁)(a − aᵢ); sd = √(H₂₂ − H₁₂²/H₁₁); n_eff = 1/Σwᵢ²
    (the number of equally weighted patients the slice is worth). Returns dict(weights (k × n), means (k × n), sd,
    n_eff (k)) for k values of a; O(k·n).
    🔬 Technical: for f̂_H with H = [[H₁₁, H₁₂], [H₁₂, H₂₂]], f̂(y | a) = Σᵢ wᵢ(a) φ(y; mᵢ(a), H₂₂ − H₁₂²/H₁₁), the
    Normal conditioning formula applied to each kernel. With H ∝ Σ̂ (Scott), H₁₂/H₁₁ is the sample least-squares
    slope of the second column on the first. With H₁₂ = 0 the weighted mean of the mᵢ is the Nadaraya–Watson
    estimate (Nadaraya 1964; Watson 1964).

    Hand-derived: data [[0, 0], [2, 2]], H = [[1, 0.5], [0.5, 1]], a = 1: weights ½, ½; means 0 + 0.5·1 = 0.5 and
    2 + 0.5·(−1) = 1.5; sd = √0.75 = 0.86602540; n_eff = 2.
    """
    X = np.asarray(data, float)
    a = np.atleast_1d(np.asarray(a, float))
    H = np.asarray(H, float)
    h11, h12, h22 = H[0, 0], H[0, 1], H[1, 1]
    z = a[:, None] - X[None, :, 0]
    logw = -0.5 * z * z / h11
    w = np.exp(logw - logw.max(1, keepdims=True))
    w /= w.sum(1, keepdims=True)
    return {"weights": w, "means": X[None, :, 1] + (h12 / h11) * z, "sd": float(math.sqrt(h22 - h12 * h12 / h11)),
            "n_eff": 1.0 / (w * w).sum(1)}


def conditional_quantile(data, a, q, H) -> np.ndarray:
    """Quantiles of the second column given the first, read off the two-dimensional gaussian estimate: a reference
    range at each age.

    🗣️ Plain: slice the age-and-reading map at age a (conditional_mixture) and walk along the slice until 2.5% and
    then 97.5% of it lies behind you: the range for healthy patients of that age. Repeat at every age and the limits
    become two lines that can rise or fall with age.
    💻 Developer: for each a: m = conditional_mixture(data, a, H); kde_quantile(m['means'][k], q, m['sd'],
    weights=m['weights'][k]). Returns a (len(a) × len(q)) array; O(len(a)·len(q)·n·40).
    🔬 Technical: Q̂(q | a) = inf{y : F̂(y | a) ≥ q}, F̂(y | a) = Σᵢ wᵢ(a) Φ((y − mᵢ(a))/s), s² = H₂₂ − H₁₂²/H₁₁. A
    joint density's contour is not a conditional quantile: the contour through a point mixes the age density in.

    Hand-derived: data [[0, 0]], H = [[1, 0.5], [0.5, 1]], a = 2: one bell, mean 0 + 0.5·2 = 1, sd √0.75, so
    Q(0.975 | 2) = 1 + 0.86602540 × 1.959964 = 2.69737860; data [[0, 0], [2, 2]], H = [[1, 0.5], [0.5, 1]]:
    Q(0.5 | 1) = 1 (two bells at 0.5 and 1.5, equally weighted).
    """
    q = np.atleast_1d(np.asarray(q, float))
    m = conditional_mixture(data, a, H)
    return np.array([np.atleast_1d(kde_quantile(m["means"][k], q, m["sd"], "gaussian", m["weights"][k]))
                     for k in range(len(m["weights"]))])
