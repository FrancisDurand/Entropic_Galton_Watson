"""Exactness test of the entropic word sampler (profile_sampler/words.py):
chi-square test against the uniform law on all the words with the given
letter counts, with every node forced to be small, sparse or dense, and the
dense nodes run with tiny blocks (table decoding and sparse decoding).

    python3 tests/chi2_words.py [samples] [--seed S]
"""
import argparse
import itertools
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from profile_sampler import rng, words  # noqa: E402


def all_words(counts):
    letters = "".join(x * c for x, c in counts)
    return sorted(set("".join(p) for p in itertools.permutations(letters)))


def run(counts, S, kind, B=None, label=""):
    words.FORCE_KIND = kind
    words.FORCE_B = B
    allw = all_words(counts)
    Z = len(allw)
    got = Counter()
    st = {}
    b0 = rng.bits_used()
    for _ in range(S):
        got["".join(words.sample_word(counts, st))] += 1
    bits = (rng.bits_used() - b0) / S
    words.FORCE_KIND = None
    words.FORCE_B = None
    assert set(got) <= set(allw), "wrong letter counts"
    E = S / Z
    chi2 = sum((got.get(w, 0) - E) ** 2 / E for w in allw)
    df = Z - 1
    try:
        from scipy.stats import chi2 as C
        pv = C.sf(chi2, df)
    except ImportError:
        pv = float("nan")
    H = words.log2_multinomial([c for _, c in counts])
    name = ",".join(f"{x}{c}" for x, c in counts)
    extra = f" table blocks {st.get('table_blocks', 0)}" if kind == "dense" else ""
    print(f"{name:14s} {kind:6s}{label:12s} Z={Z:5d} chi2={chi2:8.1f} df={df:5d} "
          f"p-value={pv:.4f}  bits/word {bits:6.2f} (H = {H:.2f}){extra}")
    return pv


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("samples", type=int, nargs="?", default=20000)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    rng.seed(a.seed)
    S = a.samples
    cases = [[("a", 3), ("b", 2), ("c", 2)],
             [("a", 5), ("b", 4)],
             [("a", 9), ("b", 1)],
             [("a", 4), ("b", 2), ("c", 1), ("d", 1)]]
    for counts in cases:
        run(counts, S, "small")
        run(counts, S, "sparse")
        run(counts, S, "dense", B=3, label=" (B=3)")      # table decoding when p >= delta
        run(counts, S, "dense", B=5, label=" (B=5)")      # sparse decoding when p < delta
        run(counts, S, "dense", label=" (default B)")     # default blocks (B = 64), sparse decoding
    words.TABLE_LIMIT = 0
    run(cases[0], S, "dense", B=3, label=" (no table)")
