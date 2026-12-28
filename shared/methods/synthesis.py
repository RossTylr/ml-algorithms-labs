"""shared.methods.synthesis — synthetic patient records and the membership attack that tests them, from scratch (module
31, 31.09.01).

Two synthesisers. `smoothed_bootstrap` is a Gaussian kernel density sampler: it picks a real record at random and adds
noise whose spread is h times the real records' spread, so h is the dial between copying patients (h = 0) and blurring
them; Scott's rule (`kde.scott_bandwidth`) gives h = n^(−1/(d+4)). `gaussian_synthesiser` keeps only each class's mean
and covariance and draws from a normal bell per class, so no record is carried over. The attack, `membership_scores`,
asks of each target record how close the released synthetic cohort comes to it: alone (distance to the closest
synthetic record) or against how close a reference sample of real patients, known not to be in the cohort, comes.

Conventions. X is (n, d), one row per patient, columns already on the scale distances are to be taken on (nothing here
rescales). y, where given, is one label per row and travels with its record. Distances are Euclidean. A higher
membership score means "more likely in the real cohort"."""
from __future__ import annotations

import numpy as np

from . import anomaly as _an
from . import mixtures as _mx

__all__ = ["smoothed_bootstrap", "gaussian_synthesiser", "membership_scores"]

SEED = 42
_TINY = 1e-12  # a distance of exactly 0 (a copied record) is read as this, so its log stays finite


def smoothed_bootstrap(X, n: int, h: float, y=None, seed: int = SEED, cov=None) -> dict:
    """n synthetic records, each a real record picked at random with Gaussian noise added: a kernel density sampler.

    🗣️ Plain: to make up a patient, pick a real patient at random (the same one may be picked twice), then nudge every
    reading by a random amount. The size of the nudge is h times the real patients' usual spread. With h = 0 nothing is
    nudged and the "synthetic" cohort is a set of copies of real patients; the larger h, the further each made-up
    patient sits from the real one it came from. The label (here, high need or not) is copied from that patient.
    💻 Developer: rng = default_rng(seed); source = rng.integers(0, len(X), n); Σ̂ = np.cov(X, rowvar=False)
    unless cov is given, Σ̂ = VΛVᵀ (eigh, negative Λ set to 0); X̃ = X[source] + h·(ε Λ^½) Vᵀ, ε ~ N(0, I). Returns {"X", "y", "source"} (y
    None if not given). O(n·d² + d³) time, O(n·d) memory; h = 0 skips the noise.
    🔬 Technical: X̃ ~ f̂_H(x) = (1/m)Σᵢ N(x | xᵢ, H), H = h²Σ̂, the Gaussian kernel density estimate with bandwidth matrix H
    (Scott's rule: h = m^(−1/(d+4))); with labels, (x̃, ỹ) is drawn from the estimate whose kernel is N(·, H) on x and a
    point mass on y. Cov(X̃) = ((m−1)/m)Σ̂ + H, so every spread is inflated by h². As h → 0, f̂_H tends to the empirical
    distribution: each training record appears with probability 1 − (1 − 1/m)ⁿ, 1 − e⁻¹ = 0.632 when n = m is large.

    Hand-derived: X = [[0], [10]], h = 0.2: Σ̂ = 50 (ddof 1), H = 0.04 × 50 = 2; over 200,000 records the mean is 5 and
    the variance 25 + 2 = 27 (to 1%); h = 0 returns X[source] exactly.
    """
    X = np.asarray(X, float)
    X = X[:, None] if X.ndim == 1 else X
    rng = np.random.default_rng(seed)
    source = rng.integers(0, len(X), int(n))
    Xs = X[source].copy()
    if h > 0:
        S = np.atleast_2d(np.cov(X, rowvar=False) if cov is None else np.asarray(cov, float))
        val, vec = np.linalg.eigh(S)                          # a square root that also takes a singular Σ̂ (a constant item)
        Xs += h * (rng.standard_normal((int(n), X.shape[1])) * np.sqrt(np.clip(val, 0, None))) @ vec.T
    return {"X": Xs, "y": None if y is None else np.asarray(y)[source], "source": source}


def gaussian_synthesiser(X, y, n: int, seed: int = SEED, reg: float = 1e-9) -> dict:
    """n synthetic records from one normal bell per class: each class keeps only its share, mean and covariance.

    🗣️ Plain: summarise the real patients of each kind (here, high need or not) by three things: how many there are, their
    average readings and how the readings spread and move together. Then make up patients from those summaries alone. No
    real patient's readings are carried over, only the summaries, so a made-up patient is not a nudged copy of anyone.
    💻 Developer: for each class c: π_c = mean(y == c), μ_c = X[y == c].mean(0), Σ_c = np.cov(X[y == c], rowvar=False) +
    reg·I; then mixtures.sample(π, μ, Σ, n, seed) and map each bell's number back to its class. Returns {"X", "y"}.
    O(n·d² + k·d³) time, O(n·d) memory.
    🔬 Technical: x̃ | ỹ = c ~ N(μ̂_c, Σ̂_c), ỹ ~ Categorical(π̂): the quadratic-discriminant model's generative fit, by
    ancestral sampling. Its first two moments within each class match the data's (in expectation); anything beyond them
    (several groups within a class, skew, rounding) is lost.

    Hand-derived: class 0 at (0, 0), (2, 0), (0, 2), (2, 2) and class 1 the same shifted by (10, 0): each class has
    covariance (4/3)·I, means (1, 1) and (11, 1); over 200,000 records half are class 1, and each class's mean and
    variances come back to 0.02.
    """
    X, y = np.asarray(X, float), np.asarray(y)
    X = X[:, None] if X.ndim == 1 else X
    classes = np.unique(y)
    w = np.array([(y == c).mean() for c in classes])
    mu = np.array([X[y == c].mean(0) for c in classes])
    cov = np.array([np.atleast_2d(np.cov(X[y == c], rowvar=False)) + reg * np.eye(X.shape[1]) for c in classes])
    Xs, lab = _mx.sample(w, mu, cov, int(n), seed=seed)
    return {"X": Xs, "y": classes[lab]}


def membership_scores(targets, synth, reference=None) -> np.ndarray:
    """An attacker's score for each target record: how much closer the synthetic cohort comes to it than chance would.

    🗣️ Plain: the attacker holds one patient's record and the released synthetic cohort, and asks whether that patient
    was among the real patients the cohort was made from. Alone, the clue is distance: the closer the nearest made-up
    patient, the likelier the patient was used. But patients with common readings always have made-up patients near
    them. So, given a reference sample of real patients known not to have been used, the score becomes how many times
    nearer the closest made-up patient is than the closest reference patient.
    💻 Developer: d_S = anomaly.nearest(synth, targets, 1); with no reference, return −d_S; otherwise d_R = nearest(reference,
    targets, 1) and return log d_R − log d_S, a distance of 0 read as 1e−12. A k-d tree per cohort: O((m + t) log m) for t
    targets and m records, O(t) memory. Feed the scores to evaluation.auc_midrank and sensitivity_at_specificity.
    🔬 Technical: s(x) = −min_j ‖x − x̃_j‖ (distance to closest record), or s(x) = log d_R(x) − log d_S(x) = (1/d)·log of
    the ratio of one-nearest-neighbour density estimates f̂_S(x)/f̂_R(x) in d items when |S| = |R|, a crude form of the density-ratio
    attack (van Breugel et al. 2023). If S is drawn from the population independently of the cohort, s has the same law
    for members and non-members and its AUC is ½; a score's AUC above ½ is evidence the cohort leaks membership.

    Hand-derived: targets 0 and 3, synth [1], reference [4]: d_S = 1, 2 and d_R = 4, 1, so alone −1, −2; with the
    reference ln 4 − ln 1 = 1.386 and ln 1 − ln 2 = −0.693.
    """
    T = np.asarray(targets, float)
    T = T[:, None] if T.ndim == 1 else T
    S = np.asarray(synth, float)
    S = S[:, None] if S.ndim == 1 else S
    dS = _an.nearest(S, T, 1)[0][:, 0]
    if reference is None:
        return -dS
    R = np.asarray(reference, float)
    R = R[:, None] if R.ndim == 1 else R
    dR = _an.nearest(R, T, 1)[0][:, 0]
    return np.log(np.maximum(dR, _TINY)) - np.log(np.maximum(dS, _TINY))
