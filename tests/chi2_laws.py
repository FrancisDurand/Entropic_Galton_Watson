"""Exactness of the certified Poisson, binomial and hypergeometric samplers
(chi-square against the exact probability mass functions).  SMALL_LIMIT is
set to 0, so that every draw goes through the envelope rejection sampler.

    python3 tests/chi2_laws.py [samples] [--seed S]
"""
import argparse
import math
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from flint import arb  # noqa: E402
from profile_sampler import rng, laws  # noqa: E402


def chi2(name, draws, pmf):
    S = len(draws)
    got = Counter(draws)
    support = sorted(set(got) | {k for k in range(min(got) - 5, max(got) + 6) if pmf(k) > 0})
    # pool the cells with expectation < 5
    cells, acc_o, acc_e = [], 0, 0.0
    for k in support:
        acc_o += got.get(k, 0)
        acc_e += S * pmf(k)
        if acc_e >= 5:
            cells.append((acc_o, acc_e))
            acc_o, acc_e = 0, 0.0
    tail = S - sum(o for o, _ in cells) - acc_o
    rest_e = S - sum(e for _, e in cells)
    cells.append((acc_o + tail, rest_e))
    c2 = sum((o - e) ** 2 / e for o, e in cells if e > 0)
    df = len(cells) - 1
    try:
        from scipy.stats import chi2 as C
        pv = C.sf(c2, df)
    except ImportError:
        pv = float("nan")
    print(f"{name:40s} chi2={c2:8.1f} df={df:3d} p-value={pv:.4f}")
    return pv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("samples", type=int, nargs="?", default=20000)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    rng.seed(a.seed)
    laws.SMALL_LIMIT = 0
    S = a.samples
    for lam in (3, 40, 1000):
        chi2(f"Poisson({lam})", [laws.poisson(lam) for _ in range(S)],
             lambda k: math.exp(k * math.log(lam) - lam - math.lgamma(k + 1)) if k >= 0 else 0)
    for R, num, den in ((30, 1, 3), (500, 2, 7), (2000, 1, 1000)):
        p = num / den
        pf = lambda prec, num=num, den=den: arb(num) / den
        chi2(f"Binomial({R}, {num}/{den})", [laws.binomial(R, pf) for _ in range(S)],
             lambda k: math.comb(R, k) * p ** k * (1 - p) ** (R - k) if 0 <= k <= R else 0)
    for T, K, r in ((60, 25, 30), (1000, 300, 500), (5000, 40, 2500)):
        chi2(f"Hypergeometric({T}, {K}, {r})", [laws.hypergeometric(T, K, r) for _ in range(S)],
             lambda k: math.comb(K, k) * math.comb(T - K, r - k) / math.comb(T, r)
             if 0 <= k <= min(K, r) and r - k <= T - K else 0)


if __name__ == "__main__":
    main()
