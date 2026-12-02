"""shared.methods.charts — what a chart keeps of a ward's vitals, and what a reader can get back from it (module 01,
visualisation, 01).

A chart first reduces the data (a stat: a mean over patients, a median over hours, nothing), then maps each number to a
position or a colour (a scale), then draws a mark. This module holds the reductions a chart's most prominent mark
shows (`readings`), the scales (`linear_scale`, `colour_index`, `decode_colormap`), the colour arithmetic used to ask
whether two marks can be told apart, including by a reader with colour-vision deficiency (`srgb_to_lab`, `delta_e`,
`simulate_cvd`, `closest_pair`), the share of a rendered figure's ink that is data (`ink_share`), and two counts a
reader of the result needs (`misranked`, `steps_to_see_all`). The drawing itself is matplotlib, seaborn or plotly,
called from the notebook."""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["ward_matrix", "readings", "linear_scale", "colour_index", "decode_colormap", "srgb_to_lab", "delta_e",
           "simulate_cvd", "closest_pair", "ink_share", "misranked", "steps_to_see_all"]

# sRGB (D65) → CIE XYZ, and the D65 white point (IEC 61966-2-1; CIE 15)
_RGB_TO_XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                        [0.2126729, 0.7151522, 0.0721750],
                        [0.0193339, 0.1191920, 0.9503041]])
_WHITE = np.array([0.95047, 1.0, 1.08883])
# Machado, Oliveira & Fernandes (2009), severity 1.0, applied to linear RGB; every row sums to 1, so greys stay grey
_CVD = {
    "protanopia": np.array([[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]]),
    "deuteranopia": np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]]),
    "tritanopia": np.array([[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]]),
}


def ward_matrix(df, vital: str = "hr") -> pd.DataFrame:
    """Long hourly vitals → one row per patient, one column per hour, for one vital.

    🗣️ Plain: the ward's observation charts laid side by side as one table: a line per patient, a box per hour.
    💻 Developer: df.pivot(index='patient_id', columns='hour', values=vital); rows sorted by patient_id, columns by hour.
    O(n·T) time and memory for n patients and T hours. Missing readings stay NaN.
    🔬 Technical: X ∈ ℝ^{n×T}, X[i, t] = the vital of patient i at hour t; every chart in the notebook is a function of X.

    Hand-derived: two patients × two hours, hr 70, 72 (patient 0) and 90, 95 (patient 1) → [[70, 72], [90, 95]].
    """
    return df.pivot(index="patient_id", columns="hour", values=vital).sort_index().sort_index(axis=1)


def readings(W, day: int = 24) -> pd.DataFrame:
    """The one number per patient that each chart's most prominent mark shows: week mean, median, maximum, last-day
    mean and rise (last-day mean minus first-day mean).

    🗣️ Plain: what a reader would take away about each patient from each kind of chart. A bar shows the patient's
    average for the week; a box's middle line, the median (the middle reading once all are put in order); the top dot
    of a strip of dots, the highest reading; the right-hand end of a line or of a heatmap row, the last day's level;
    a slope from day 1 to the last day, how far the patient has risen against their own start.
    💻 Developer: W is an n × T DataFrame (ward_matrix); NaN-aware means and medians along axis 1; the first and last
    `day` columns give the first and last days. Returns an n × 5 DataFrame indexed like W. O(n·T).
    🔬 Technical: mean_i = mean_t X[i,t]; median_i = median_t X[i,t]; max_i = max_t X[i,t];
    last_i = mean_{t > T−d} X[i,t]; rise_i = last_i − mean_{t ≤ d} X[i,t], with d = `day`. Each reading is invariant to
    re-ordering the patients; mean, median and max are also invariant to re-ordering the hours, so they cannot show when.

    Hand-derived: W = [[1, 2, 3, 4], [4, 4, 4, 4]], day = 2 → mean [2.5, 4], median [2.5, 4], max [4, 4],
    last [3.5, 4], rise [2, 0].
    """
    X = pd.DataFrame(W)
    first, last = X.iloc[:, :day].mean(axis=1), X.iloc[:, -day:].mean(axis=1)
    return pd.DataFrame({"mean": X.mean(axis=1), "median": X.median(axis=1), "max": X.max(axis=1),
                         "last": last, "rise": last - first})


def linear_scale(v, domain, out):
    """Map a data value to a position: the straight-line scale every axis uses.

    🗣️ Plain: a ruler. If the axis runs from 60 to 140 beats a minute over 400 dots of screen, a heart rate of 110 sits
    five-eighths of the way up: 250 dots.
    💻 Developer: out0 + (v − d0)/(d1 − d0)·(out1 − out0); vectorised over v. O(1) per value. matplotlib's
    ax.transData does this for each axis, then adds the axes' offset on the canvas.
    🔬 Technical: the affine map s(v) = r₀ + (v − d₀)(r₁ − r₀)/(d₁ − d₀), d₀ ≠ d₁; it preserves order and ratios of
    differences, so equal steps in data are equal steps on the page.

    Hand-derived: v = 110, domain (60, 140), out (0, 400) → 0 + 50/80·400 = 250.
    """
    (d0, d1), (r0, r1) = domain, out
    return r0 + (np.asarray(v, float) - d0) / (d1 - d0) * (r1 - r0)


def colour_index(v, lo, hi, n: int = 256):
    """Which of a colour map's n colours a value gets, as matplotlib picks it.

    🗣️ Plain: the colour key beside a heatmap is a strip of n colours from low to high; a value takes the colour of the
    strip's box it falls in.
    💻 Developer: floor((v − lo)/(hi − lo)·n), with the top value put in the last box and anything outside clipped to
    the ends (Normalize, then Colormap.__call__). Vectorised; O(1) per value.
    🔬 Technical: k(v) = min(n − 1, max(0, ⌊n(v − lo)/(hi − lo)⌋)); the map is a step function with n equal steps, so
    values closer than (hi − lo)/n may share a colour.

    Hand-derived: v = 110, lo 60, hi 140, n 256 → ⌊0.625 · 256⌋ = 160; v = 140 → 255; v = 30 → 0.
    """
    k = np.floor((np.asarray(v, float) - lo) / (hi - lo) * n)
    return np.clip(k, 0, n - 1).astype(int)


def decode_colormap(rgb, lut, lo, hi, chunk: int = 4096) -> np.ndarray:
    """Read a value back off a rendered colour: the nearest of the colour map's colours, as its box's middle value.

    🗣️ Plain: hold a pixel against the colour key and read off the number next to the closest colour.
    💻 Developer: rgb (..., 3) and lut (n, 3) on the same 0–255 or 0–1 scale; squared distance to every lut row, argmin,
    then lo + (k + ½)/n·(hi − lo). Processed `chunk` pixels at a time: O(pixels·n) time, O(chunk·n) memory.
    🔬 Technical: v̂ = lo + (k* + ½)(hi − lo)/n, k* = argmin_k ‖c − lut_k‖₂; exact to half a box width for a pixel drawn
    with one colour of the map; a pixel blended from several colours decodes to the map colour nearest the blend, which
    for a map that is nearly straight in RGB is near the average of the blended values.

    Hand-derived: lut = [[0, 0, 0], [128, 128, 128], [255, 255, 255]], lo 0, hi 30: pixel (120, 130, 125) → box 1 → 15;
    pixel (250, 250, 250) → box 2 → 25.
    """
    c = np.asarray(rgb, float)
    L = np.asarray(lut, float)
    flat, n = c.reshape(-1, 3), len(L)
    k = np.empty(len(flat), dtype=int)
    for s in range(0, len(flat), chunk):
        block = flat[s:s + chunk]
        k[s:s + chunk] = ((block[:, None, :] - L[None, :, :]) ** 2).sum(-1).argmin(-1)
    return (lo + (k + 0.5) / n * (hi - lo)).reshape(c.shape[:-1])


def _linear(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _encode(c):
    c = np.clip(np.asarray(c, float), 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def srgb_to_lab(rgb) -> np.ndarray:
    """sRGB colours (0–1) → CIE L*a*b*, the colour space built so that equal distances look roughly equally different.

    🗣️ Plain: re-describe a screen colour as lightness (0 black to 100 white) and two colour directions (green to red,
    blue to yellow), so that the distance between two colours says how different they look.
    💻 Developer: undo the sRGB gamma, multiply by the sRGB→XYZ matrix (D65), divide by the white point, apply the cube-
    root curve. Vectorised over (..., 3). O(1) per colour.
    🔬 Technical: L* = 116 f(Y/Yₙ) − 16, a* = 500[f(X/Xₙ) − f(Y/Yₙ)], b* = 200[f(Y/Yₙ) − f(Z/Zₙ)],
    f(t) = t^{1/3} for t > (6/29)³ else t/(3(6/29)²) + 4/29; D65 white (0.95047, 1, 1.08883) (CIE 15).

    Hand-derived: white (1, 1, 1) → (100, 0, 0); pure red (1, 0, 0) → (53.24, 80.09, 67.20).
    """
    xyz = _linear(rgb) @ _RGB_TO_XYZ.T / _WHITE
    d = 6 / 29
    f = np.where(xyz > d ** 3, np.cbrt(xyz), xyz / (3 * d * d) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


def delta_e(a, b) -> np.ndarray:
    """How different two sRGB colours look: the straight-line distance between them in L*a*b* (CIE 1976 ΔE*ab).

    🗣️ Plain: one number for how far apart two colours look; 0 means the same colour, about 2 is the smallest difference
    most people can see side by side, and black against white is 100.
    💻 Developer: ‖lab(a) − lab(b)‖₂ with srgb_to_lab; broadcasts over (..., 3). O(1) per pair.
    🔬 Technical: ΔE*ab = √(ΔL*² + Δa*² + Δb*²) (CIE 1976); perceptually uneven in saturated blues and for small marks,
    which later formulas (CIEDE2000) correct; used here only to rank pairs of colours.

    Hand-derived: white against black → 100; a colour against itself → 0.
    """
    return np.linalg.norm(srgb_to_lab(a) - srgb_to_lab(b), axis=-1)


def simulate_cvd(rgb, kind: str = "deuteranopia") -> np.ndarray:
    """What an sRGB colour looks like to a reader with one kind of colour-vision deficiency (full strength).

    🗣️ Plain: about 1 man in 12 sees red and green as closer than other readers do. This turns each colour into the
    colour such a reader would see, so two chart colours can be checked for them too.
    💻 Developer: linearise sRGB, multiply by Machado's 3 × 3 matrix for `kind` ('protanopia', 'deuteranopia',
    'tritanopia'), clip to [0, 1], re-encode. Vectorised over (..., 3). O(1) per colour.
    🔬 Technical: c' = γ(clip(M_kind · γ⁻¹(c))), M from Machado, Oliveira & Fernandes (2009) at severity 1.0, applied in
    linear RGB; each row of M sums to 1, so greys are unchanged. A model of dichromacy, not of any one reader.

    Hand-derived: mid grey (0.5, 0.5, 0.5) is unchanged; pure red (1, 0, 0) under deuteranopia → linear
    (0.367322, 0.280085, 0) → sRGB (0.640, 0.566, 0).
    """
    return _encode(_linear(rgb) @ _CVD[kind].T)


def closest_pair(colours, kind: str | None = None) -> tuple[float, int, int]:
    """The two colours in a set that look most alike, and how alike (ΔE*ab), optionally as seen with a colour-vision
    deficiency.

    🗣️ Plain: of all the colours on a chart, the two a reader is most likely to confuse.
    💻 Developer: optional simulate_cvd, then delta_e over every pair i < j; returns (smallest ΔE, i, j). O(k²) for k
    colours.
    🔬 Technical: min_{i<j} ΔE*ab(φ(cᵢ), φ(cⱼ)) with φ the identity or the dichromat simulation; a chart's colours can be
    told apart no better than this pair.

    Hand-derived: black, white and black again → (0, 0, 2); black and white alone → (100, 0, 1).
    """
    c = np.asarray(colours, float)[:, :3]
    if kind:
        c = simulate_cvd(c, kind)
    d = delta_e(c[:, None, :], c[None, :, :])
    d[np.tril_indices(len(c))] = np.inf
    i, j = np.unravel_index(np.argmin(d), d.shape)
    return float(d[i, j]), int(i), int(j)


def ink_share(full, without, background=(255, 255, 255), counts: bool = False):
    """The share of a rendered figure's inked pixels that are data: every pixel whose colour the data marks change.

    🗣️ Plain: print the chart twice, once with the lines and dots and once with only the frame, grid, shading, labels
    and key; every inked dot that looks different between the two prints is data ink, including a line drawn across a
    shaded band. The share is data dots over all inked dots.
    💻 Developer: full and without are (H, W, 3 or 4) uint8 renders of the same figure (fig.canvas.buffer_rgba), the
    second with the data artists hidden; a pixel is inked if any colour channel of `full` differs from `background`, and
    data if it is inked and any channel differs between the two renders. Returns data / inked, or
    (share, data pixels, inked pixels) with counts=True. O(H·W).
    🔬 Technical: with I = {p : full_p ≠ bg} and D = {p ∈ I : full_p ≠ without_p}, share = |D|/|I|; Tufte's data-ink
    ratio counted in pixels. A data pixel over shading or a grid line is in D; a non-data pixel drawn on top of the data
    (a legend box, a label) leaves the pixel unchanged and is not.

    Hand-derived: a 2 × 2 render with three inked pixels, of which two change when the data are hidden → 2/3; a
    1 × 2 render whose two black data pixels sit on a grey grid pixel and on white → both change → 1.
    """
    bg = np.asarray(background)
    f, w = np.asarray(full)[..., :3], np.asarray(without)[..., :3]
    inked = (f != bg).any(-1)
    data = inked & (f != w).any(-1)
    share = float(data.sum() / inked.sum())
    return (share, int(data.sum()), int(inked.sum())) if counts else share


def misranked(y_true, score) -> tuple[np.ndarray, np.ndarray]:
    """The patients a ranking gets out of order: ill ones below the highest-scoring well one, and well ones above the
    lowest-scoring ill one.

    🗣️ Plain: if a reader went down the chart's list from the top, the ill patients they would reach only after a well
    one, and the well ones they would reach before the last ill one.
    💻 Developer: boolean y_true; returns (indices of positives with score < max over negatives, indices of negatives
    with score > min over positives). O(n).
    🔬 Technical: P_low = {i : yᵢ = 1, sᵢ < max_{y=0} s}, N_high = {j : yⱼ = 0, sⱼ > min_{y=1} s}; both are empty if and
    only if the classes are separated, which is when AUC = 1 (auc_rank) with no ties across them.

    Hand-derived: y = [1, 1, 0, 0], score = [5, 2, 3, 1] → ill patient 1 sits below well patient 2, and well patient 2
    sits above ill patient 1: ([1], [2]).
    """
    y, s = np.asarray(y_true).astype(bool), np.asarray(score, float)
    return np.flatnonzero(y & (s < s[~y].max())), np.flatnonzero(~y & (s > s[y].min()))


def steps_to_see_all(order, positive) -> int:
    """Slider positions a reader views, from the first, until every patient in `positive` has been on screen.

    🗣️ Plain: a slider shows one patient at a time; this counts how far along it you must go before you have looked at
    every patient who is deteriorating.
    💻 Developer: 1 + the largest position in `order` held by a member of `positive`; 0 if none is. O(n).
    🔬 Technical: S = max{k : order_k ∈ P} + 1 (positions counted from 0); for a random order of n patients with m in
    P, E[S] = m(n + 1)/(m + 1).

    Hand-derived: order [3, 1, 0, 2], positive {1, 2} → patient 2 is at position 3 → 4 steps.
    """
    pos = set(positive)
    at = [k for k, p in enumerate(order) if p in pos]
    return max(at) + 1 if at else 0
