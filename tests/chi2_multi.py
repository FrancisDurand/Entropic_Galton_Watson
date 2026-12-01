"""Exactness test of the sampler with several critical components (parallel
sinks, profile_sampler/multi.py): sample many objects of a small size n and
compare with the uniform law on ALL the objects of size n (chi-square).

    python3 tests/chi2_multi.py <n> <samples> [--exc none|tight|paper]
                                [--stress] [--seed S]

--exc   exceptional region: none (only the iteration Mark-Dock-Unpoint),
        tight (default) or paper; at small n most frames are exceptional,
        so tight/paper mostly test the exceptional branch.
--stress  the dockings with D >= 3 go through Unveil and the certified coin
        (eps = 1/4 for the comb family, so that D0 = 3), and the certified
        rejection samplers and interpolated splits are used at all sizes.
--lam L   FreeForest cutoff D_K = max(D0, L K^2) (default 16); with L = 1
        and --stress, the free forests with D >= max(3, K^2) also go through
        Unveil (C is then about 10 times larger: slow).
Every coin is also checked to be <= 1 (multi.CHECK).
"""
import argparse
import os
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from profile_sampler import rng, laws, profile, multi  # noqa: E402
from profile_sampler.specs import CombTernary  # noqa: E402
from profile_sampler.fill import fill_compressed  # noqa: E402


def run(n, S, exc="none", stress=False, seed=1, lam=16):
    spec = CombTernary()
    eps = None
    multi.LAMBDA = lam
    if stress:
        laws.SMALL_LIMIT = 0
        profile.INTERP_MIN = 2
        eps = {"comb": 0.25}
    multi.CHECK = True
    multi.violations.clear()
    rng.seed(seed)
    smp = multi.ParallelSampler(spec, n, eps=eps, exc=exc)
    allw = spec.all_words(n)
    Z = len(allw)
    got = Counter()
    st = multi.MultiStats()
    t0 = time.perf_counter()
    for _ in range(S):
        (frame, P), st = smp.sample(st)
        got[fill_compressed(spec, frame, P)] += 1
    dt = time.perf_counter() - t0
    unknown = set(got) - set(allw)
    assert not unknown, f"not objects: {list(unknown)[:5]}"
    E = S / Z
    chi2 = sum((got.get(w, 0) - E) ** 2 / E for w in allw)
    df = Z - 1
    try:
        from scipy.stats import chi2 as C
        pv = C.sf(chi2, df)
    except ImportError:
        pv = float("nan")
    print(f"{spec.name} n={n}: Z_n={Z} objects, {S} samples, chi2={chi2:.1f}, df={df}, "
          f"p-value={pv:.4f}  [exc {exc}{', stress' if stress else ''}{f', LAMBDA={lam}' if lam != 16 else ''}] "
          f"{dt:.0f} s, {st.iterations / S:.0f} iterations/sample, "
          f"coin violations: {len(multi.violations)}")
    used = dict(st.used)
    used["exceptional branch"] = st.exc_samples
    print("    branches reached: " + ", ".join(f"{k} {v}" for k, v in sorted(used.items())))
    multi.CHECK = False
    return pv


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("n", type=int)
    ap.add_argument("samples", type=int)
    ap.add_argument("--exc", default="none", choices=["none", "tight", "paper"])
    ap.add_argument("--stress", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--lam", type=int, default=16)
    a = ap.parse_args()
    run(a.n, a.samples, a.exc, a.stress, a.seed, a.lam)
