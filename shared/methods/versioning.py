"""shared.methods.versioning — git workflows for analysis (module 01, Git, 01): a weekly admissions extract that carries
patient identifiers; git's object model written out from scratch (content-addressed blobs, trees and commits, branches,
merge base, the three-way merge, loose and packed storage, history rewriting); DVC's pointer-and-cache model; a scanner
for NHS numbers; and the deterioration model a configuration file describes, scored on held-out weeks.

No generator in datasets/ emits a weekly extract with identifiers, so one is made here from a seed and every parameter
of it is an assumption (EXTRACT, RISK). NHS numbers are drawn from the 999 range, which the NHS keeps for testing.
Object ids follow git's object format exactly (SHA-1 of "<type> <length>\\0" + content), so a blob, tree or commit made
here has the id `git hash-object` gives the same bytes. Storage is a model: loose objects are zlib level 1 of the
object, as git writes them; the pack is zlib level 6 of each blob or of a line-level delta against the same file in the
parent commit, where git's own packing uses byte-level deltas against bases it picks by a size-and-name heuristic
(git_pack_bytes hands the same commits to git itself and returns the size of its pack, to check the model).
DVC is modelled, not run: md5 of each file, a cache keyed by md5, and a small pointer file committed to git."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import zlib
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd

from . import classification as cl
from . import evaluation as ev

__all__ = ["nhs_check_digit", "find_nhs_numbers", "admissions_extract", "extract_csv", "object_id", "Repo", "merge3",
           "line_delta", "delta_inserts", "git_pack_bytes", "dvc_add", "dvc_checkout", "run_config", "run_script",
           "run_isolated"]

SEED = 42
# ASSUMED: one year of weekly admissions; ages, vital signs and lactate drawn around a shared severity z ~ N(0, 1)
EXTRACT = {"per_week": 400, "start": "2025-01-06", "age": (65, 17), "hr": (85, 8, 12), "rr": (18, 2, 3),
           "sbp": (125, -6, 18), "lactate": (0.2, 0.25, 0.35)}
# ASSUMED: logit P(deterioration within 48 h) is linear in the recorded values (so a full logistic model is correct)
RISK = {"intercept": -2.6, "age": 0.03, "hr": 0.03, "rr": 0.12, "sbp": -0.012, "lactate": 1.5,
        "centre": {"age": 65, "hr": 85, "rr": 18, "sbp": 125, "lactate": 1.3}}
WEIGHTS = (10, 9, 8, 7, 6, 5, 4, 3, 2)
NHS_RE = re.compile(rb"(?<![0-9])([0-9]{3})[ -]?([0-9]{3})[ -]?([0-9]{4})(?![0-9])")


def nhs_check_digit(first9: str) -> int | None:
    """The check digit an NHS number's first nine digits require, or None when no digit can make them valid.

    🗣️ Plain: the tenth digit of an NHS number is a checksum of the other nine, so most mistyped numbers fail it. It
    also lets a program pick NHS numbers out of other ten-digit strings, though about one random string in eleven
    passes by chance.
    💻 Developer: s = Σ dᵢ·wᵢ with weights 10…2; r = s mod 11; check = 11 − r, with 11 → 0 and 10 → None. O(1).
    🔬 Technical: the modulus-11 scheme of the NHS Data Dictionary; it detects every single-digit error and every
    transposition of adjacent digits. Of the 10⁹ nine-digit stems, those with r = 1 (check 10) have no valid number.

    Hand-derived: 943476591 → 9·10 + 4·9 + 3·8 + 4·7 + 7·6 + 6·5 + 5·4 + 9·3 + 1·2 = 299; 299 mod 11 = 2; check 9, so
    9434765919 is valid. 100000000 → 10; 10 mod 11 = 10; check 1. 000000006 → 6·2 = 12; 12 mod 11 = 1; 11 − 1 = 10,
    so None: no tenth digit makes it valid.
    """
    r = sum(int(d) * w for d, w in zip(first9, WEIGHTS)) % 11
    c = 11 - r
    return 0 if c == 11 else None if c == 10 else c


def find_nhs_numbers(data: bytes) -> set:
    """Every NHS number in a file's bytes: ten digits (optionally spaced 3-3-4) whose last digit is the right check.

    🗣️ Plain: the check a pre-commit scan would run: read the file, pick out every ten-digit number, keep those whose
    last digit is the right checksum of the first nine.
    💻 Developer: regex (?<!digit)ddd[ -]?ddd[ -]?dddd(?!digit) over bytes, then nhs_check_digit on each distinct
    candidate; returns the set of 10-digit strings. O(size of file).
    🔬 Technical: a classifier of strings, not of patients: sensitivity is 1 for well-formed numbers in the two
    layouts; specificity on random ten-digit strings is about 10/11, since about 1 in 11 passes the check by chance.

    Hand-derived: b"id 9434765919, 943 476 5919; 9434765918; 19434765919" → {"9434765919"} (the second is the same
    number spaced; the third fails the check; the fourth is eleven digits).
    """
    found = {b"".join(m) for m in NHS_RE.findall(data)}
    return {s.decode() for s in found if nhs_check_digit(s[:9].decode()) == int(s[9:10])}


def _nhs_numbers(n: int, seed: int) -> np.ndarray:
    """n distinct valid NHS numbers from the 999 test range, in a seeded random order."""
    stem = np.arange(1_000_000)
    digits = (stem[:, None] // 10 ** np.arange(5, -1, -1)) % 10
    r = (243 + digits @ np.array(WEIGHTS[3:])) % 11                      # 9·10 + 9·9 + 9·8 = 243
    ok = r != 1
    check = np.where(r == 0, 0, 11 - r)
    valid = 9_990_000_000 + stem[ok] * 10 + check[ok]
    return np.random.default_rng((seed, 0)).permutation(valid)[:n]


def admissions_extract(weeks: int = 52, per_week: int | None = None, seed: int = SEED, return_truth: bool = False):
    """A cumulative weekly extract of admissions, identifiers included, with each patient's true risk on request.

    🗣️ Plain: the file a hospital's data warehouse hands the analytics team each week: one row per admission so far,
    with the patient's NHS number and date of birth (which identify them), their age, first observations, first
    lactate (a blood test that rises when tissues are short of oxygen) and whether they deteriorated within 48 hours.
    💻 Developer: week w uses default_rng((seed, w)), so extract(w) is exactly the first rows of extract(w + 1): the file
    only grows. Columns nhs_number, date_of_birth, admitted, week, age, hr, rr, sbp, lactate, deteriorated. O(n).
    With return_truth=True, also the true probability of deterioration for each row.
    🔬 Technical: z ~ N(0, 1) per admission; hr = 85 + 8z + N(0, 12²), rr = 18 + 2z + N(0, 3²), sbp = 125 − 6z +
    N(0, 18²), ln lactate = 0.2 + 0.25z + N(0, 0.35²), all rounded as charted; age ~ N(65, 17²) clipped to 18–100;
    logit P(deteriorated) = RISK['intercept'] + Σ RISK[k]·(x_k − centre_k), linear in the recorded values.

    Hand-derived: a patient at every centre (age 65, hr 85, rr 18, sbp 125, lactate 1.3) has risk σ(−2.6) = 0.0691;
    admissions_extract(2, 3) has 6 rows, weeks [1, 1, 1, 2, 2, 2], and its first 3 rows equal admissions_extract(1, 3).
    """
    per_week = per_week or EXTRACT["per_week"]
    ids, start, rows = _nhs_numbers(weeks * per_week, seed), np.datetime64(EXTRACT["start"]), []
    for w in range(1, weeks + 1):
        g, n = np.random.default_rng((seed, w)), per_week
        z = g.normal(0, 1, n)
        age = np.clip(np.round(g.normal(*EXTRACT["age"], n)), 18, 100).astype(int)
        hr = np.round(85 + 8 * z + g.normal(0, 12, n)).astype(int)
        rr = np.clip(np.round(18 + 2 * z + g.normal(0, 3, n)), 8, 40).astype(int)
        sbp = np.clip(np.round(125 - 6 * z + g.normal(0, 18, n)), 70, 220).astype(int)
        lac = np.round(np.exp(0.2 + 0.25 * z + g.normal(0, 0.35, n)), 1)
        adm = start + np.timedelta64(7 * (w - 1), "D") + g.integers(0, 7, n).astype("timedelta64[D]")
        dob = adm - (age * 365.25 + g.integers(0, 365, n)).astype(int).astype("timedelta64[D]")
        df = pd.DataFrame({"nhs_number": ids[(w - 1) * n: w * n], "date_of_birth": dob.astype(str), "admitted": adm.astype(str),
                           "week": w, "age": age, "hr": hr, "rr": rr, "sbp": sbp, "lactate": lac})
        df["p_true"] = _risk(df)
        df["deteriorated"] = (g.random(n) < df["p_true"]).astype(int)
        rows.append(df)
    out = pd.concat(rows, ignore_index=True)
    truth = out.pop("p_true").to_numpy()
    return (out, truth) if return_truth else out


def _risk(df) -> np.ndarray:
    c = RISK["centre"]
    z = RISK["intercept"] + sum(RISK[k] * (np.asarray(df[k], float) - c[k]) for k in c)
    return cl.sigmoid(z)


def extract_csv(df, stamp: str | None = None) -> bytes:
    """The extract as the bytes of a CSV file; with stamp, an extract_date column on every row, as many warehouses add.

    🗣️ Plain: what is actually saved on disk. Adding the date the extract was run to every row changes every row,
    even for patients whose record did not change.
    💻 Developer: df.to_csv(index=False, lineterminator='\\n').encode(); stamp appends extract_date=stamp. O(n).
    🔬 Technical: a deterministic serialisation, so equal frames give equal bytes and so equal hashes; any change to a
    value, a column or the row order gives different bytes.

    Hand-derived: a frame with a = [1, 2] gives b"a\\n1\\n2\\n" (6 bytes); with stamp "2025-01-06",
    b"a,extract_date\\n1,2025-01-06\\n2,2025-01-06\\n".
    """
    d = df if stamp is None else df.assign(extract_date=stamp)
    return d.to_csv(index=False, lineterminator="\n").encode()


def object_id(kind: str, data: bytes) -> str:
    """Git's id for an object: SHA-1 of a header ("blob", "tree" or "commit", a space, the length, a zero byte) + data.

    🗣️ Plain: a fingerprint of a file's exact bytes: 40 characters worked out from the contents alone. The same bytes
    always give the same fingerprint; change one character and the fingerprint is completely different. It cannot be
    turned back into the file.
    💻 Developer: hashlib.sha1(f"{kind} {len(data)}\\0".encode() + data).hexdigest(); O(len(data)). Equals
    `git hash-object -t <kind> --stdin`.
    🔬 Technical: content addressing: id = H(type ‖ len ‖ 0x00 ‖ content), H = SHA-1 (160 bits). Equal content → equal
    id, so storage deduplicates; a different id for any change relies on collision resistance, which git hardens with
    SHA-1 collision detection (and offers SHA-256 repositories).

    Hand-derived: object_id("blob", b"hello world\\n") = 3b18e512dba79e4c8300dd08aeb37f8e728b8dad and
    object_id("tree", b"") = 4b825dc642cb6eb9a060e54bf8d69288fbee4904, the ids git prints for the same bytes.
    """
    return hashlib.sha1(f"{kind} {len(data)}\0".encode() + data).hexdigest()


def _varint(n: int) -> bytes:
    out = bytearray()
    while True:
        out.append((n & 0x7F) | (0x80 if n > 0x7F else 0))
        n >>= 7
        if not n:
            return bytes(out)


def _read_varint(b: bytes, i: int) -> tuple[int, int]:
    n = shift = 0
    while True:
        n |= (b[i] & 0x7F) << shift
        shift += 7
        i += 1
        if not b[i - 1] & 0x80:
            return n, i


def line_delta(base: bytes, target: bytes) -> bytes:
    """A delta that rebuilds target from base: copy runs of base's lines, insert the lines base does not have.

    🗣️ Plain: instead of storing this week's file again, store "lines 1 to 8,000 as last week, then these 400 new
    ones". When most lines are unchanged that is small; when every line has changed it is the whole file again.
    💻 Developer: index base's lines (first occurrence); walk target: a line found in base starts a copy, extended while
    the next lines also match; other lines are buffered as an insert. Ops: b'C' + varint(start) + varint(count), or
    b'I' + varint(nbytes) + bytes. O(lines) expected time, O(lines of base) memory. _apply_delta inverts it.
    🔬 Technical: a copy/insert edit script at line granularity (git's packfile deltas are the same idea at byte
    granularity). |delta| ≈ |new lines| + O(copy runs); a change touching every line makes |delta| ≈ |target|.

    Hand-derived: base b"a\\nb\\nc\\n", target b"a\\nb\\nc\\nd\\n" → b"C\\x00\\x03" + b"I\\x02d\\n" (copy 3 lines from line 0,
    insert "d\\n"), 7 bytes; _apply_delta(base, delta) gives target back.
    """
    b, t = base.splitlines(keepends=True), target.splitlines(keepends=True)
    where = {}
    for i, line in enumerate(b):
        where.setdefault(line, i)
    out, lit, j = bytearray(), bytearray(), 0
    while j < len(t):
        i = where.get(t[j])
        if i is None:
            lit += t[j]
            j += 1
            continue
        k = 1
        while j + k < len(t) and i + k < len(b) and b[i + k] == t[j + k]:
            k += 1
        if lit:
            out += b"I" + _varint(len(lit)) + lit
            lit = bytearray()
        out += b"C" + _varint(i) + _varint(k)
        j += k
    if lit:
        out += b"I" + _varint(len(lit)) + lit
    return bytes(out)


def _apply_delta(base: bytes, delta: bytes) -> bytes:
    b, out, i = base.splitlines(keepends=True), bytearray(), 0
    while i < len(delta):
        op, i = delta[i:i + 1], i + 1
        if op == b"C":
            s, i = _read_varint(delta, i)
            k, i = _read_varint(delta, i)
            out += b"".join(b[s:s + k])
        else:
            n, i = _read_varint(delta, i)
            out += delta[i:i + n]
            i += n
    return bytes(out)


def delta_inserts(base: bytes, target: bytes) -> list:
    """Where in target the new bytes fall: the (start, stop) byte ranges that a line_delta against base has to store.

    🗣️ Plain: lay this week's file beside last week's and mark every stretch that last week's file does not hold. A few
    short marks mean little has to be stored again; one mark from start to finish means the whole file does.
    💻 Developer: decode line_delta(base, target): a copy moves the position on by the copied lines' bytes; an insert
    is one (start, stop) range. O(size of both files). The ranges' total length ÷ len(target) is the share that is new.
    🔬 Technical: the complement in target of the lines that also occur in base, wherever they sit there, so a line that
    only moved is not new. Lines end at newline or carriage-return bytes; in compressed bytes those fall at arbitrary
    places, so a line there is just the stretch up to the next such byte.

    Hand-derived: base b"a\\nb\\nc\\n", target b"x\\na\\nb\\ny\\nc\\n" → [(0, 2), (6, 8)]: x and y are new, 4 of the 10 bytes; a
    target equal to base gives [].
    """
    b, d, out, i, at = base.splitlines(keepends=True), line_delta(base, target), [], 0, 0
    while i < len(d):
        op, i = d[i:i + 1], i + 1
        if op == b"C":
            s, i = _read_varint(d, i)
            k, i = _read_varint(d, i)
            at += sum(map(len, b[s:s + k]))
        else:
            n, i = _read_varint(d, i)
            out.append((at, at + n))
            at, i = at + n, i + n
    return out


def _hunks(base: list, side: list) -> list:
    return [(i1, i2, side[j1:j2]) for tag, i1, i2, j1, j2 in SequenceMatcher(None, base, side, autojunk=False).get_opcodes()
            if tag != "equal"]


def merge3(base: list, ours: list, theirs: list, labels=("ours", "theirs")) -> tuple[list, int]:
    """Three-way merge of lists of lines: (merged lines, number of conflicts), with git's conflict markers.

    🗣️ Plain: compare each analyst's copy with the version they both started from. A line only one of them changed
    takes their change; a stretch both changed differently (or changed right next to each other) is a conflict, shown
    with both versions for a person to decide.
    💻 Developer: diff base→ours and base→theirs (difflib opcodes) into hunks (i1, i2, new lines) in base coordinates;
    sweep them in order, grouping hunks that overlap or touch; a group from one side is applied; a group from both
    sides is applied once if both give the same text, else emitted between <<<<<<< ours / ======= / >>>>>>> theirs.
    O(n·m) worst case for the diffs, as difflib.
    🔬 Technical: diff3-style merge relative to the merge base. Hunks with intervals [i1, i2) from opposite sides
    conflict when they intersect or are adjacent (git's default: at least one unchanged line must separate them);
    identical edits on both sides merge cleanly. A clean merge says the edits touched different lines, not that the
    merged file means what either author validated.

    Hand-derived: base [a, b, c, d, e]; ours changes b → B; theirs changes d → D → [a, B, c, D, e], 0 conflicts. With
    theirs changing c → C instead (adjacent to b) → 1 conflict, as `git merge-file` gives.
    """
    hs = sorted([(i1, i2, new, 0) for i1, i2, new in _hunks(base, ours)] + [(i1, i2, new, 1) for i1, i2, new in _hunks(base, theirs)],
                key=lambda h: (h[0], h[1]))
    out, pos, n_conf, k = [], 0, 0, 0
    while k < len(hs):
        group, lo, hi = [hs[k]], hs[k][0], hs[k][1]
        k += 1
        while k < len(hs) and hs[k][0] <= hi:
            group.append(hs[k])
            hi = max(hi, hs[k][1])
            k += 1
        out += base[pos:lo]
        sides = [[h for h in group if h[3] == s] for s in (0, 1)]
        text = [_apply_hunks(base, lo, hi, side) for side in sides]
        if not sides[0] or not sides[1] or text[0] == text[1]:
            out += text[0] if sides[0] else text[1]
        else:
            out += [f"<<<<<<< {labels[0]}\n"] + text[0] + ["=======\n"] + text[1] + [f">>>>>>> {labels[1]}\n"]
            n_conf += 1
        pos = hi
    return out + base[pos:], n_conf


def _apply_hunks(base, lo, hi, hunks):
    out, pos = [], lo
    for i1, i2, new, _ in hunks:
        out += base[pos:i1] + list(new)
        pos = i2
    return out + base[pos:hi]


class Repo:
    """An in-memory git repository: blobs, trees and commits by SHA-1, branches, merges, sizes and history rewriting.

    🗣️ Plain: a filing system that never throws anything away. Each save (a commit) files a copy of every changed
    file under its fingerprint, and a slip listing the fingerprints, the author, the time and the previous slip. A
    branch is a bookmark on one slip; a merge is a slip with two previous slips. Deleting a file only means the next
    slip leaves it out: the old copy stays filed under the old slips.
    💻 Developer: R = Repo(); c = R.commit('main', {'config.yaml': b'...'}, 'msg'); R.branch('b', 'main');
    R.merge('main', 'b', 'msg') → (commit id or None, {path: text with markers}); R.files(ref); R.log(ref);
    R.merge_base(a, b); R.loose_bytes(); R.packed_bytes(); R.history_blobs(); R.rewrite_without(path) → (new Repo,
    {old id: new id}); R.clone(). Committing hashes each file once (O(bytes)); storage keeps every distinct blob.
    🔬 Technical: objects are immutable and named by object_id; a tree is the sorted list of (mode, name, id); a commit
    is (tree, parents, author, committer, message), so the history is a DAG in which each id commits to all of its
    ancestors. Refs are the only mutable state. Loose size: zlib level 1 of each object, git's default for loose
    objects. Packed size: zlib level 6 of each blob, or of a line_delta against the same path in the first parent,
    whichever is smaller (a model of git's packfile). Author and time are fixed per commit (a clock that advances one
    hour per commit) so ids repeat from run to run; real git stamps the wall clock.

    Hand-derived: Repo().commit('main', {}, 'empty') makes the empty tree 4b825dc642cb6eb9a060e54bf8d69288fbee4904; a
    one-file commit {'a.txt': b'hello world\\n'} stores blob 3b18e512dba79e4c8300dd08aeb37f8e728b8dad.
    """

    def __init__(self, author: str = "Analyst <analyst@example.nhs.uk>", t0: int = 1736150400):
        self.author, self.clock = author, t0
        self.objects, self.packed, self.refs, self.order = {}, {}, {}, []

    def _put(self, kind: str, data: bytes, base: bytes | None = None) -> str:
        oid = object_id(kind, data)
        if oid not in self.objects:
            self.objects[oid] = (kind, zlib.compress(f"{kind} {len(data)}\0".encode() + data, 1))
            full = len(zlib.compress(data, 6))
            self.packed[oid] = full if base is None else min(full, len(zlib.compress(line_delta(base, data), 6)))
        return oid

    def read(self, oid: str) -> tuple[str, bytes]:
        kind, z = self.objects[oid]
        return kind, zlib.decompress(z).split(b"\0", 1)[1]

    def _tree_entries(self, tid: str) -> dict:
        data, out, i = self.read(tid)[1], {}, 0
        while i < len(data):
            sp, nul = data.index(b" ", i), data.index(b"\0", i)
            out[data[sp + 1:nul].decode()] = data[nul + 1:nul + 21].hex()
            i = nul + 21
        return out

    def _commit_fields(self, cid: str) -> dict:
        head, msg = self.read(cid)[1].split(b"\n\n", 1)
        f = {"parents": [], "message": msg.decode().rstrip("\n")}
        for line in head.decode().splitlines():
            k, v = line.split(" ", 1)
            if k == "parent":
                f["parents"].append(v)
            else:
                f[k] = v
        f["when"] = int(f["author"].rsplit(" ", 2)[1])
        return f

    def commit(self, branch: str, files: dict, message: str, parents: list | None = None, when: int | None = None) -> str:
        parents = ([self.refs[branch]] if branch in self.refs else []) if parents is None else parents
        before = self.files(parents[0]) if parents else {}
        ents = [(name, self._put("blob", data, before.get(name))) for name, data in sorted(files.items())]
        tree = self._put("tree", b"".join(b"100644 " + n.encode() + b"\0" + bytes.fromhex(i) for n, i in ents))
        if when is None:
            self.clock += 3600
            when = self.clock
        sig = f"{self.author} {when} +0000"
        body = f"tree {tree}\n" + "".join(f"parent {p}\n" for p in parents) + f"author {sig}\ncommitter {sig}\n\n{message}\n"
        cid = self._put("commit", body.encode())
        if cid not in self.order:
            self.order.append(cid)
        self.refs[branch] = cid
        return cid

    def resolve(self, ref: str) -> str:
        return self.refs.get(ref, ref)

    def files(self, ref: str) -> dict:
        tree = self.read(self.resolve(ref))[1].split(b"\n", 1)[0].split()[1].decode()
        return {name: self.read(i)[1] for name, i in self._tree_entries(tree).items()}

    def parents(self, ref: str) -> list:
        return self._commit_fields(self.resolve(ref))["parents"]

    def log(self, ref: str) -> list:
        """Commit ids reachable from ref, newest first (by commit time)."""
        return sorted(self.ancestors(ref), key=lambda c: -self._commit_fields(c)["when"])

    def ancestors(self, ref: str) -> set:
        seen, stack = set(), [self.resolve(ref)]
        while stack:
            c = stack.pop()
            if c not in seen:
                seen.add(c)
                stack += self.parents(c)
        return seen

    def merge_base(self, a: str, b: str) -> str | None:
        common = self.ancestors(a) & self.ancestors(b)
        best = [c for c in common if not any(c in self.ancestors(d) - {d} for d in common)]
        return max(best, key=lambda c: self._commit_fields(c)["when"]) if best else None

    def branch(self, name: str, at: str) -> str:
        self.refs[name] = self.resolve(at)
        return self.refs[name]

    def merge(self, into: str, other: str, message: str) -> tuple[str | None, dict]:
        a, b = self.resolve(into), self.resolve(other)
        base = self.merge_base(a, b)
        if base == b:
            return a, {}                                                   # already merged
        if base == a:
            self.refs[into] = b                                            # fast-forward: no new commit
            return b, {}
        fb, fa, fo = self.files(base), self.files(a), self.files(b)
        merged, conflicts = {}, {}
        for p in sorted(set(fb) | set(fa) | set(fo)):
            x, o, t = fb.get(p), fa.get(p), fo.get(p)
            if o == t or t == x:
                res = o
            elif o == x:
                res = t
            elif o is None or t is None:
                conflicts[p], res = "modified on one side, deleted on the other", None
            else:
                lines, n = merge3(*(s.decode().splitlines(keepends=True) for s in (x, o, t)), labels=(into, other))
                res = "".join(lines).encode()
                if n:
                    conflicts[p] = "".join(lines)
            if res is not None:
                merged[p] = res
        if conflicts:
            return None, conflicts                                         # git stops; nothing is committed
        return self.commit(into, merged, message, parents=[a, b]), {}

    def loose_bytes(self) -> int:
        return sum(len(z) for _, z in self.objects.values())

    def packed_bytes(self) -> int:
        return sum(self.packed.values())

    def history_blobs(self):
        """The contents of every blob reachable from any branch, each once."""
        seen = set()
        for c in set().union(*(self.ancestors(r) for r in self.refs)) if self.refs else ():
            tree = self.read(c)[1].split(b"\n", 1)[0].split()[1].decode()
            for i in self._tree_entries(tree).values():
                if i not in seen:
                    seen.add(i)
                    yield self.read(i)[1]

    def clone(self) -> "Repo":
        r = Repo(self.author, self.clock)
        r.objects, r.packed, r.refs, r.order = dict(self.objects), dict(self.packed), dict(self.refs), list(self.order)
        return r

    def rewrite_without(self, path: str) -> tuple["Repo", dict]:
        new, idmap = Repo(self.author, self.clock), {}
        for c in self.order:
            f = self._commit_fields(c)
            files = {k: v for k, v in self.files(c).items() if k != path}
            idmap[c] = new.commit("_", files, f["message"], parents=[idmap[p] for p in f["parents"]], when=f["when"])
        new.refs = {b: idmap[c] for b, c in self.refs.items()}
        return new, idmap


def git_pack_bytes(repo: Repo) -> int:
    """The size of the pack git itself makes of a Repo's commits: a check on Repo.packed_bytes, which is a model.

    🗣️ Plain: hand the same commits to git itself, let it check them and squeeze them into the one file it would send to
    anyone who copies the project, and weigh that file.
    💻 Developer: in a temporary folder, git init --bare; write every loose object (Repo already keeps git's own format)
    under its id and point the branches; git fsck --full --strict (ValueError if git rejects an id or a link); git repack
    -a -d -f on one thread, so the size repeats; return the bytes of the .pack file. Needs git on the PATH; the user's git
    settings and GIT_* variables are left out, so no other repository is read or touched. O(bytes) plus git's delta search.
    🔬 Technical: git deltas at byte level, against bases it picks by type, name and size, and deflates the result, where
    packed_bytes takes a line delta against the first parent. Agreement on one history is evidence for the model there,
    not for other files.

    Hand-derived: one empty commit is two objects, the empty tree and the commit's text. The pack is a 12-byte header, 1
    byte + 8 (nothing, deflated), 2 bytes + the deflated text, and a 20-byte trailer: 43 bytes + the deflated text.
    """
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_DEFAULT_HASH="sha1")
    with tempfile.TemporaryDirectory() as d:
        def git(*args):
            r = subprocess.run(["git", f"--git-dir={d}", *args], cwd=d, env=env, capture_output=True, text=True)
            if r.returncode:
                raise ValueError(f"git {' '.join(args)}: {(r.stderr or r.stdout).strip()}")
        git("init", "--quiet", "--bare")
        for oid, (_, z) in repo.objects.items():
            folder = Path(d, "objects", oid[:2])
            folder.mkdir(exist_ok=True)
            (folder / oid[2:]).write_bytes(z)
        for name, cid in repo.refs.items():
            ref = Path(d, "refs", "heads", name)
            ref.parent.mkdir(parents=True, exist_ok=True)
            ref.write_text(cid + "\n")
        git("fsck", "--full", "--strict")
        git("-c", "pack.threads=1", "repack", "-a", "-d", "-f", "--quiet")
        return sum(p.stat().st_size for p in Path(d, "objects", "pack").glob("*.pack"))


def dvc_add(cache: dict, data, path: str) -> bytes:
    """Put a file (bytes) or a folder ({name: bytes}) in DVC's cache by md5 and return the pointer file git commits.

    🗣️ Plain: a cloakroom ticket. The data goes into a separate store, filed under its fingerprint; git keeps only the
    ticket: the fingerprint, the size and the name. The ticket says nothing about any patient, and the same data
    always gets the same ticket.
    💻 Developer: h = md5(bytes); cache.setdefault(h, bytes); pointer = b"outs:\\n- md5: h\\n  size: n\\n  hash:
    md5\\n  path: p\\n". A folder caches each file by its md5 and a JSON manifest [{md5, relpath}] under md5 + ".dir",
    so a file unchanged since the last version is stored once. O(bytes) time; the cache grows by each distinct file.
    🔬 Technical: content addressing like git's, with md5 and no deltas or compression: every distinct file version is
    stored whole. The pointer's md5 pins the exact bytes, so (code commit, pointer) determines the input of a run.

    Hand-derived: dvc_add({}, b"hello world\\n", "x.csv") → md5 6f5902ac237024bdd0c176cb93063dc4, size 12; adding the
    same bytes again leaves the cache at one entry of 12 bytes.
    """
    if isinstance(data, dict):
        man = [{"md5": hashlib.md5(v).hexdigest(), "relpath": k} for k, v in sorted(data.items())]
        for e, v in zip(man, (data[k] for k in sorted(data))):
            cache.setdefault(e["md5"], v)
        blob = json.dumps(man).encode()
        h = hashlib.md5(blob).hexdigest() + ".dir"
        cache.setdefault(h, blob)
        size, extra = sum(len(v) for v in data.values()), f"  nfiles: {len(data)}\n"
    else:
        h, size, extra = hashlib.md5(data).hexdigest(), len(data), ""
        cache.setdefault(h, data)
    return f"outs:\n- md5: {h}\n  size: {size}\n{extra}  hash: md5\n  path: {path}\n".encode()


def dvc_checkout(cache: dict, pointer: bytes):
    """The bytes (or {name: bytes} for a folder) a pointer file names, checked against its md5.

    🗣️ Plain: hand in the ticket, get back exactly the file that was filed, and check it is the same file.
    💻 Developer: parse md5 from the pointer; fetch cache[md5] (for a .dir, each file in the manifest); recompute md5
    and raise ValueError on a mismatch. O(bytes).
    🔬 Technical: retrieval by content address with verification: the bytes returned hash to the pointer's md5.

    Hand-derived: dvc_checkout(cache, dvc_add(cache, b"hello world\\n", "x.csv")) == b"hello world\\n"; a cache entry
    altered to b"hello world!\\n" raises ValueError.
    """
    h = re.search(rb"md5: (\S+)", pointer).group(1).decode()
    if h.endswith(".dir"):
        return {e["relpath"]: dvc_checkout(cache, f"md5: {e['md5']}".encode()) for e in json.loads(cache[h])}
    data = cache[h]
    if hashlib.md5(data).hexdigest() != h:
        raise ValueError(f"cache entry {h} does not match its md5")
    return data


def _parse_config(config: bytes) -> dict:
    cfg = {}
    for line in config.decode().splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            k, v = (s.strip() for s in line.split(":", 1))
            cfg[k] = [s.strip() for s in v.split(",")] if k == "features" else float(v)
    return cfg


def run_config(config: bytes, data: bytes, test_weeks: int = 12, n_iter: int = 2000) -> dict:
    """Fit the deterioration model a config file describes on an extract's early weeks; score its last weeks.

    🗣️ Plain: the analysis script. It reads which measurements to use, how much extra weight to give patients who
    deteriorated, and the risk at which to raise an alert; learns from the earlier weeks; then predicts for patients
    in the last weeks, who were not used to learn, and checks the predictions against what happened.
    💻 Developer: config lines "features: a, b", "weight_positive: w", "threshold: t" ('#' comments). Read the CSV
    bytes; test = the last test_weeks weeks; standardise on the training rows; repeat each training deterioration w
    times; classification.logistic_fit; predict; AUC by evaluation.auc_rank, sensitivity and specificity of p ≥ t by
    evaluation.diagnostic_metrics. Returns a dict with auc, sensitivity, specificity, alerts_per_week, p, y, alert,
    rows (test row positions). Deterministic: the same two byte strings give the same numbers. O(n_iter·n·d).
    🔬 Technical: maximum likelihood logistic regression with integer case weights (weighting deteriorations by w
    multiplies the fitted odds by about w and leaves the ranking, and so the AUC, almost unchanged); temporal hold-out.

    Hand-derived: an extract in which deteriorated = 1 exactly when lactate > 2 (a perfect separator) gives held-out
    AUC 1.0 with features: lactate.
    """
    cfg = _parse_config(config)
    df = pd.read_csv(io.BytesIO(data))
    test = (df["week"] > df["week"].max() - test_weeks).to_numpy()
    X, y = df[cfg["features"]].to_numpy(float), df["deteriorated"].to_numpy()
    mu, sd = X[~test].mean(0), X[~test].std(0)
    Z = (X - mu) / sd
    tr = np.flatnonzero(~test)
    tr = np.concatenate([tr] + [tr[y[tr] == 1]] * (int(cfg.get("weight_positive", 1)) - 1))
    beta = cl.logistic_fit(Z[tr], y[tr], n_iter=n_iter)
    p = cl.logistic_predict_proba(Z[test], beta)
    alert = p >= cfg["threshold"]
    m = ev.diagnostic_metrics(y[test], alert)
    return {"auc": ev.auc_rank(y[test], p), "sensitivity": m["sensitivity"], "specificity": m["specificity"],
            "alerts_per_week": alert.sum() / test_weeks, "p": p, "y": y[test], "alert": alert, "rows": np.flatnonzero(test)}


# The analysis as a file that can be committed: train(config bytes, data bytes) with numpy and pandas only, so a commit
# that holds it holds the whole fit. The arithmetic is run_config's step for step (classification.logistic_fit,
# logistic_predict_proba, evaluation.auc_rank and diagnostic_metrics), so the two give identical floats.
TRAIN_PY = r"""# train.py: the deterioration model, self-contained (numpy and pandas only). train(config, data) -> dict
import io
import numpy as np
import pandas as pd


def settings(config):
    cfg = {}
    for line in config.decode().splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            k, v = (s.strip() for s in line.split(":", 1))
            cfg[k] = [s.strip() for s in v.split(",")] if k == "features" else float(v)
    return cfg


def sigmoid(z):
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1 / (1 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1 + ez)
    return out


def train(config, data, test_weeks=12, n_iter=2000, lr=0.5, l2=0.0):
    cfg = settings(config)
    df = pd.read_csv(io.BytesIO(data))
    test = (df["week"] > df["week"].max() - test_weeks).to_numpy()
    X, y = df[cfg["features"]].to_numpy(float), df["deteriorated"].to_numpy()
    mu, sd = X[~test].mean(0), X[~test].std(0)
    Z = (X - mu) / sd
    tr = np.flatnonzero(~test)
    tr = np.concatenate([tr] + [tr[y[tr] == 1]] * (int(cfg.get("weight_positive", 1)) - 1))
    A, yt = np.column_stack([np.ones(len(tr)), Z[tr]]), np.asarray(y[tr], float)
    beta, pen = np.zeros(A.shape[1]), np.r_[0.0, np.ones(A.shape[1] - 1)]
    for _ in range(n_iter):                                   # gradient descent on the log loss
        beta -= lr * (A.T @ (sigmoid(A @ beta) - yt) / len(yt) + l2 * pen * beta)
    p = np.atleast_1d(sigmoid(np.column_stack([np.ones(int(test.sum())), Z[test]]) @ beta))
    yb, alert = y[test].astype(bool), p >= cfg["threshold"]
    auc = float(((p[yb][:, None] > p[~yb][None, :]) + 0.5 * (p[yb][:, None] == p[~yb][None, :])).mean())
    tp, fn, tn, fp = (yb & alert).sum(), (yb & ~alert).sum(), (~yb & ~alert).sum(), (~yb & alert).sum()
    return {"auc": auc, "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp), "alerts_per_week": alert.sum() / test_weeks,
            "p": p, "y": y[test], "alert": alert, "rows": np.flatnonzero(test)}
"""

_RUNNER = r"""
import base64, json, sys
import numpy as np
b = {k: base64.b64decode(v) for k, v in json.loads(sys.stdin.read()).items()}
ns = {"__name__": "train"}
try:
    exec(compile(b["source"], "train.py", "exec"), ns)
    r = ns["train"](b["config"], b["data"])
    out = {k: float(r[k]) for k in ("auc", "sensitivity", "specificity", "alerts_per_week")}
    out["p"] = base64.b64encode(np.asarray(r["p"], "<f8").tobytes()).decode()
except Exception as e:
    out = {"error": f"{type(e).__name__}: {e}"}
print(json.dumps(out))
"""


def run_script(source: bytes | str, config: bytes, data: bytes) -> dict:
    """Run a committed train.py in this process: execute its source, call its train(config, data).

    🗣️ Plain: re-run the analysis exactly as the commit holds it: the analysis file, the settings file and the data,
    and nothing else from this notebook.
    💻 Developer: ns = {}; exec(compile(source, 'train.py', 'exec'), ns); return ns['train'](config, data). The source
    may import anything the current process can import, so code outside the commit can still change the result.
    O(cost of train).
    🔬 Technical: evaluates f(config, data) where f is defined by the committed source alone, except for whatever the
    source imports (Python, NumPy, pandas, and any library a thin train.py delegates to).

    Hand-derived: run_script(b"def train(c, d):\n    return {'auc': len(c) + len(d)}\n", b"ab", b"cde") == {"auc": 5};
    run_script(TRAIN_PY, config, data) gives the same probabilities as run_config(config, data), float for float.
    """
    ns = {"__name__": "train"}
    exec(compile(source, "train.py", "exec"), ns)
    return ns["train"](config, data)


def run_isolated(source: bytes | str, config: bytes, data: bytes, python: str | None = None) -> dict:
    """Run a committed train.py in a fresh, isolated Python process that sees only the commit's files and the data.

    🗣️ Plain: hand the analysis file, the settings and the data to a brand-new copy of Python that knows nothing of
    this notebook or its helper code, and ask for the predictions back. If the commit leans on code it does not hold,
    this run fails instead of quietly using that code.
    💻 Developer: subprocess.run([python, '-I', '-c', runner]) with a JSON bundle (base64 source, config, data) on
    stdin; -I (isolated mode) leaves the current folder, user site-packages and PYTHON* variables out of the path, so
    only the interpreter's installed packages (here numpy and pandas) are importable. Returns {'auc', 'sensitivity',
    'specificity', 'alerts_per_week', 'p'} with p rebuilt bit for bit from its float64 bytes, or {'error': 'Type:
    message'}. O(cost of train) plus process start-up.
    🔬 Technical: evaluates the committed f(config, data) in a new interpreter: same machine, same installed versions,
    no shared state with the caller. Agreement is evidence that the commit and the pointer carry everything the run
    needs except the interpreter and its installed packages, which stay outside the commit.

    Hand-derived: run_isolated(b"def train(c, d):\n    return {'auc': 1, 'sensitivity': 1, 'specificity': 1,
    'alerts_per_week': 0, 'p': [0.25, 0.5]}\n", b"", b"")['p'] == [0.25, 0.5]; a source that imports shared.methods
    returns {'error': "ModuleNotFoundError: No module named 'shared'"}.
    """
    bundle = json.dumps({k: base64.b64encode(v.encode() if isinstance(v, str) else v).decode()
                         for k, v in (("source", source), ("config", config), ("data", data))})
    r = subprocess.run([python or sys.executable, "-I", "-c", _RUNNER], input=bundle, capture_output=True, text=True)
    out = json.loads(r.stdout) if r.stdout.strip() else {"error": r.stderr.strip().splitlines()[-1]}
    if "p" in out:
        out["p"] = np.frombuffer(base64.b64decode(out["p"]), "<f8")
    return out
