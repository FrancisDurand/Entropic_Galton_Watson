"""Exactness test: sample many objects of a small size n and compare with the
uniform law on ALL objects of size n (chi-square test).

    python3 tests/chi2_objects.py <family> <n> <samples> [--seed S] [--stress]
                                  [--words small|sparse|dense] [--B B]
                                  [--fill entropic|fisher-yates]

--stress sends every draw through the certified rejection samplers of
laws.py and through the interpolated splits, even at small sizes.
--words forces the kind of every node of the entropic word sampler (at small
sizes every node is small otherwise), and --B the entropy of its blocks.
"""
import argparse
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from profile_sampler import get_family, sample_profile, fill, rng, laws, profile, words  # noqa: E402


def run(family, n, S, seed=1, stress=False, kind=None, B=None, method="entropic"):
    fam = get_family(family)
    if stress:
        laws.SMALL_LIMIT = 0
        profile.INTERP_MIN = 2
    words.FORCE_KIND = kind
    words.FORCE_B = B
    rng.seed(seed)
    allw = fam.all_words(n)
    Z = len(allw)
    got = Counter()
    for _ in range(S):
        P, _ = sample_profile(fam, n)
        got[fill(fam, P, method=method)] += 1
    unknown = set(got) - set(allw)
    assert not unknown, f"not objects: {list(unknown)[:5]}"
    E = S / Z
    chi2 = sum((got.get(w, 0) - E) ** 2 / E for w in allw)
    df = Z - 1
    z = (chi2 - df) / (2 * df) ** 0.5
    try:
        from scipy.stats import chi2 as C
        pv = C.sf(chi2, df)
    except ImportError:
        pv = float("nan")
    print(f"{family} n={n}: Z_n={Z} objects, {S} samples, chi2={chi2:.1f}, df={df}, "
          f"(chi2-df)/sqrt(2df)={z:+.2f}, p-value={pv:.4f}"
          + f"  [fill {method}" + (f", nodes {kind}" if kind else "") + (f", B={B}" if B else "")
          + ("" if not stress else ", stress") + "]")
    return pv


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("family")
    ap.add_argument("n", type=int)
    ap.add_argument("samples", type=int)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--stress", action="store_true")
    ap.add_argument("--words", choices=["small", "sparse", "dense"])
    ap.add_argument("--B", type=int)
    ap.add_argument("--fill", default="entropic", choices=["entropic", "fisher-yates"])
    a = ap.parse_args()
    run(a.family, a.n, a.samples, a.seed, a.stress, a.words, a.B, a.fill)
