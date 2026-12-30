"""shared.methods.extraction — scoring a structured record written from a note against the note's known contents, from
scratch in NumPy (module 32, Clinical Language Models, 05 Structured Extraction, 32.05.01): read a written record back into
its fields, label every field against the known answer (right, wrong, missed, abstained, invented, unsure), compare list
fields item by item, withhold what the extractor itself was unsure of, and grade with a stated confidence target.

Conventions. A record is a sequence of words written in a fixed order: some single-word fields, then one list closed by an
end word, then more single-word fields. A field the note does not state has the known value `none` ("not stated"); writing
`none` there is the right answer, and writing anything else is an invention. `unsure` is a separate word, written only by
`withhold`: it claims nothing about the note and hands the field to a person. Values are compared with ==, so any hashable
value works; a list field is compared as a set (order and repeats ignored)."""
from __future__ import annotations

import numpy as np

__all__ = ["read_record", "field_outcomes", "list_agreement", "withhold", "confidence_score"]

SEED = 42
RIGHT = ("right", "abstained")
WRONG = ("wrong", "missed", "invented")


def read_record(words, before, end, after, blank="-") -> dict:
    """Split one written record into its fields: single words first, then a list up to the end word, then single words.

    🗣️ Plain: read the form back box by box. The first boxes hold one entry each, then comes a list that stops at the word
    that closes it, then the last boxes. A form that stops early leaves its later boxes empty, and an empty box is scored as
    wrong, not as "not stated".
    💻 Developer: words = sequence; before, after = field names; end = the word that closes the list. Returns {name: word} for
    before and after, and {'list': [...]} for the list. If end never comes, the list runs to the last word and every field
    in after is blank. O(len(words)).
    🔬 Technical: a deterministic parse of the fixed layout b_1 … b_m · l_1 … l_k · end · a_1 … a_r; no repair is attempted,
    so a record that breaks the layout scores as written.

    Hand-derived: ['54', 'for a week', 'cough', 'fever', '<end>', 'obs stable'] with before ('age', 'onset'), end '<end>',
    after ('finding',) → age '54', onset 'for a week', list ['cough', 'fever'], finding 'obs stable'; ['54'] → onset '-',
    list [], finding '-'.
    """
    w, m = list(words), len(before)
    out = {f: (w[i] if i < len(w) else blank) for i, f in enumerate(before)}
    j = w.index(end, m) if end in w[m:] else len(w)
    out["list"] = w[m:j]
    out |= {f: (w[j + 1 + i] if j + 1 + i < len(w) else blank) for i, f in enumerate(after)}
    return out


def field_outcomes(written, known, none="not stated", unsure="unsure") -> np.ndarray:
    """Label each written field against the known answer: right, wrong, missed, abstained, invented or unsure.

    🗣️ Plain: mark each box of the form against what the note really says. If the note gives the value: the same value is
    *right*, a different one *wrong*, "not stated" *missed* (the note did say). If the note does not give it: "not stated" is
    *abstained*, the right answer, and any value is *invented*. "Unsure" means the extractor handed the box to a person.
    💻 Developer: written, known: (n,) of hashable values (strings, numbers, frozensets for list fields). Returns (n,) str.
    Vectorised comparison through object arrays; O(n).
    🔬 Technical: with c the known value and ŷ the written one: c ≠ ∅: right if ŷ = c, missed if ŷ = ∅, unsure if ŷ = ?,
    else wrong; c = ∅: abstained if ŷ = ∅, unsure if ŷ = ?, else invented. Right and abstained are the correct outcomes.

    Hand-derived: written (54, 'not stated', 32, 'not stated', 'unsure', 61), known (54, 70, 'not stated', 'not stated', 61,
    62) → right, missed, invented, abstained, unsure, wrong.
    """
    y, c = np.empty(len(written), object), np.empty(len(known), object)
    y[:], c[:] = list(written), list(known)
    stated = c != none
    return np.select([y == unsure, stated & (y == c), stated & (y == none), stated, y == none],
                     ["unsure", "right", "missed", "wrong", "abstained"], "invented")


def list_agreement(written, known) -> dict:
    """Agreement of written lists with the known lists, item by item, order and repeats ignored.

    🗣️ Plain: for the list of symptoms, count what the form left out (*omitted*) and what it added that the note never said
    (*extra*). The list is exactly right only when it holds the same symptoms as the note, in any order.
    💻 Developer: written, known: sequences of n lists. Returns {'exact' (n,) bool, 'omitted' (n,) int, 'extra' (n,) int,
    'sensitivity' (pooled share of known items written), 'precision' (pooled share of distinct written items that are known)}.
    O(total items).
    🔬 Technical: with sets W_i and K_i: exact = 1[W_i = K_i]; omitted |K_i \\ W_i|; extra |W_i \\ K_i|; sensitivity
    Σ|W_i ∩ K_i| / Σ|K_i|; precision Σ|W_i ∩ K_i| / Σ|W_i| (nan when nothing was written).

    Hand-derived: written [['a', 'b'], ['a', 'a', 'c'], ['d']], known [['b', 'a'], ['a', 'b', 'c'], ['e']] → exact T, F, F;
    omitted 0, 1, 1; extra 0, 0, 1; sensitivity 4/6 = 0.666667; precision 4/5 = 0.8.
    """
    W, K = [set(w) for w in written], [set(k) for k in known]
    both = np.array([len(w & k) for w, k in zip(W, K)])
    nw, nk = np.array([len(w) for w in W]), np.array([len(k) for k in K])
    return {"exact": np.array([w == k for w, k in zip(W, K)]), "omitted": nk - both, "extra": nw - both,
            "sensitivity": both.sum() / nk.sum() if nk.sum() else float("nan"),
            "precision": both.sum() / nw.sum() if nw.sum() else float("nan")}


def withhold(written, chance, t: float, unsure="unsure") -> np.ndarray:
    """Hand a field to a person ('unsure') wherever the extractor's own chance for what it wrote is below t.

    🗣️ Plain: a bar for sureness. Below it, the box is not filled in; it goes to a person to check. The bar only works if the
    extractor is less sure when it is wrong, which has to be measured, not assumed.
    💻 Developer: written (n,) values, chance (n,) in [0, 1]; returns (n,) object array: written where chance ≥ t, else
    unsure. t = 0 withholds nothing; t > 1 withholds everything. O(n).
    🔬 Technical: the abstention rule ŷ_t = ŷ if p̂(ŷ) ≥ t else ?, with p̂ the model's own (uncalibrated) probability for the
    value it wrote.

    Hand-derived: written ('54', 'for a week', '32'), chance (0.999, 0.909, 0.958), t = 0.95 → '54', 'unsure', '32'.
    """
    y = np.empty(len(written), object)
    y[:] = list(written)
    return np.where(np.asarray(chance, float) >= t, y, unsure)


def confidence_score(outcomes, t: float) -> float:
    """Mean grade per field when a wrong answer costs t/(1 − t), a right one earns 1 and 'unsure' earns 0.

    🗣️ Plain: a marking scheme that says up front how sure an answer must be to be worth giving. With t = 0.9, a wrong box
    costs 9 marks and an empty "unsure" box costs nothing, so a box is worth filling only when the chance of being right is
    above 0.9. With t = 0 a wrong box costs nothing, so filling every box always pays: guessing is never punished.
    💻 Developer: outcomes from field_outcomes; returns the mean of +1 (right, abstained), −t/(1 − t) (wrong, missed,
    invented), 0 (unsure). 0 ≤ t < 1. O(n).
    🔬 Technical: Kalai et al. (2025) propose stating a confidence target t in an evaluation's instructions: answering with
    probability q of being right then scores q − (1 − q)·t/(1 − t) in expectation, positive exactly when q > t, so the best
    policy answers only above t. t = 0 is binary grading, under which abstaining is never better than guessing.

    Hand-derived: (right, invented, unsure, abstained) at t = 0.75 → (1 − 3 + 0 + 1)/4 = −0.25; at t = 0 → 2/4 = 0.5.
    """
    o = np.asarray(outcomes, object)
    return float(np.mean(np.select([np.isin(o, RIGHT), np.isin(o, WRONG)], [1.0, -t / (1 - t)], 0.0)))
