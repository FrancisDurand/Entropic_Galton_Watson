"""Several critical components (comb-ternary): cost of the sampler against n.

    python3 benchmarks/run_multi.py [--reps R] [--kmax K] [--out DIR]

For n = 10^2, ..., 10^K (default K = 5) and R objects each (default 5), writes
multi.csv in DIR (default benchmarks/results): number of iterations of
Mark-Dock-Unpoint, time and random bits of the profile phase, time and bits
of the filling phase, and which family carries the size.
"""
import argparse
import csv
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from profile_sampler import rng, multi  # noqa: E402
from profile_sampler.specs import CombTernary  # noqa: E402
from profile_sampler.fill import fill_compressed, log2_arrangements  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--kmax", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "results"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    spec = CombTernary()
    rng.seed(a.seed)
    rows = []
    for k in range(2, a.kmax + 1):
        n = 10 ** k
        t0 = time.perf_counter()
        smp = multi.ParallelSampler(spec, n)
        t_setup = time.perf_counter() - t0
        for r in range(a.reps):
            b0 = rng.bits_used()
            t0 = time.perf_counter()
            (frame, P), st = smp.sample()
            tp = time.perf_counter() - t0
            b1 = rng.bits_used()
            t0 = time.perf_counter()
            w = fill_compressed(spec, frame, P)
            tf = time.perf_counter() - t0
            assert spec.check_word(w) == n
            K = spec.K(frame)
            sizes = [multi.profile_size(f, Pi) if k_ else 0
                     for f, Pi, k_ in zip(spec.sinks, P, K)]
            H = sum(log2_arrangements(Pi) for Pi, k_ in zip(P, K) if k_)
            rows.append(dict(n=n, rep=r, setup=round(t_setup, 4), iterations=st.iterations,
                             exceptional=st.exc_samples, t_profile=round(tp, 4),
                             bits_profile=b1 - b0, t_fill=round(tf, 4),
                             bits_fill=rng.bits_used() - b1, log2_arr=round(H, 1),
                             frame_k=frame[0], size_comb=sizes[0], size_ternary=sizes[1]))
            print(rows[-1], flush=True)
    with open(os.path.join(a.out, "multi.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    main()
