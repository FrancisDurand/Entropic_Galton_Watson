"""Benchmarks: timings and random bits of the two phases.

    python3 benchmarks/run_benchmarks.py [--quick] [--out DIR]

Produces, in DIR (default benchmarks/results):
  profile_phase.csv  profile phase only, n = 10^k for k up to 100
  both_phases.csv    both phases, n = 10^k for k up to 7 (6 with --quick)
  profile_phase.pdf  time and random bits of the profile phase against log10 n
  fill_phase.pdf     time of the two phases against n (log-log)
  bits.pdf           random bits of the fill (entropic word sampler, and
                     Fisher-Yates for comparison) and of both phases, relative
                     to log2|Arr(P)| and to the first-order entropy n log2(1/rho)
"""
import argparse
import csv
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from profile_sampler import get_family, sample_profile, fill, log2_arrangements, rng, Stats  # noqa: E402

FAMILIES = ("comb", "running")


def admissible(fam, n):
    while not fam.admissible(n):
        n += 1
    return n


def profile_phase(path, ks, reps, seed):
    rows = []
    for name in FAMILIES:
        fam = get_family(name)
        rng.seed(seed)
        for k in ks:
            n = admissible(fam, 10 ** k)
            for r in range(reps):
                st = Stats()
                b0 = rng.bits_used()
                t0 = time.perf_counter()
                P, st = sample_profile(fam, n, 1.0, st)
                t = time.perf_counter() - t0
                rows.append(dict(family=name, log10_n=k, rep=r, t_profile=t,
                                 t_kappa=st.t_kappa if r == 0 else 0.0,
                                 iterations=st.iterations, unveil_rounds=st.unveil_rounds,
                                 distinct_pieces=len(P.items()), bits=rng.bits_used() - b0))
                print(f"profile  {name:8s} 10^{k:<3d} rep {r}: {t:7.3f} s, "
                      f"{st.iterations} it., {rows[-1]['bits']} bits", flush=True)
    _write(path, rows)
    return rows


def both_phases(path, ks, reps, seed):
    rows = []
    for name in FAMILIES:
        fam = get_family(name)
        rng.seed(seed)
        for k in ks:
            n = admissible(fam, 10 ** k)
            for r in range(reps):
                b0 = rng.bits_used()
                t0 = time.perf_counter()
                P, st = sample_profile(fam, n)
                tp = time.perf_counter() - t0
                b1 = rng.bits_used()
                fs = {}
                t0 = time.perf_counter()
                w = fill(fam, P, fs)
                tf = time.perf_counter() - t0
                assert fam.check_word(w) == n
                b2 = rng.bits_used()
                fill(fam, P, method="fisher-yates")      # for comparison only
                rows.append(dict(family=name, n=n, log10_n=k, rep=r, t_profile=tp, t_fill=tf,
                                 t_shuffle=fs["t_shuffle"], t_cyc=fs["t_cyc"],
                                 t_decode=fs["t_decode"], pieces=fs["pieces"],
                                 bits_profile=b1 - b0, bits_fill=b2 - b1,
                                 bits_fill_fisher_yates=rng.bits_used() - b2,
                                 log2_arr=log2_arrangements(P),
                                 first_order_entropy=n * fam.log2_inv_rho))
                print(f"both     {name:8s} 10^{k:<3d} rep {r}: profile {tp:7.3f} s, "
                      f"fill {tf:7.3f} s", flush=True)
    _write(path, rows)
    return rows


def _write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _mean(rows, key, by):
    out = {}
    for r in rows:
        out.setdefault(r[by], []).append(float(r[key]))
    xs = sorted(out)
    return xs, [sum(out[x]) / len(out[x]) for x in xs]


def plots(outdir, prof, both):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for name in FAMILIES:
        rs = [r for r in prof if r["family"] == name]
        xs, ys = _mean(rs, "t_profile", "log10_n")
        ax[0].plot(xs, ys, "o-", label=name)
        xs, ys = _mean(rs, "bits", "log10_n")
        ax[1].plot(xs, ys, "o-", label=name)
    ax[0].set_xlabel("log10 n"); ax[0].set_ylabel("time (s)")
    ax[0].set_title("profile phase: time")
    ax[1].set_xlabel("log10 n"); ax[1].set_ylabel("random bits")
    ax[1].set_title("profile phase: random bits")
    for a in ax:
        a.legend(); a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "profile_phase.pdf"))

    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for name in FAMILIES:
        rs = [r for r in both if r["family"] == name]
        xs, yf = _mean(rs, "t_fill", "n")
        _, yp = _mean(rs, "t_profile", "n")
        ax.loglog(xs, yf, "o-", label=f"{name}: filling phase")
        ax.loglog(xs, yp, "s--", label=f"{name}: profile phase")
    ax.set_xlabel("n"); ax.set_ylabel("time (s)"); ax.grid(alpha=.3, which="both")
    ax.legend(fontsize=8); ax.set_title("both phases")
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "fill_phase.pdf"))

    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for name in FAMILIES:
        rs = [r for r in both if r["family"] == name]
        xs, H = _mean(rs, "first_order_entropy", "n")
        _, fe = _mean(rs, "bits_fill", "n")
        _, fy = _mean(rs, "bits_fill_fisher_yates", "n")
        _, la = _mean(rs, "log2_arr", "n")
        _, bp = _mean(rs, "bits_profile", "n")
        ax.semilogx(xs, [a / h for a, h in zip(fe, la)], "o-",
                    label=f"{name}: entropic fill / log2|Arr(P)|")
        ax.semilogx(xs, [(a + b) / h for a, b, h in zip(fe, bp, H)], "s--",
                    label=f"{name}: both phases / H")
        print(f"{name}: Fisher-Yates fill / H = " +
              ", ".join(f"{a / h:.2f}" for a, h in zip(fy, H)))
    ax.axhline(1, color="k", lw=.8)
    ax.set_xlabel("n"); ax.set_ylabel("random bits / entropy")
    ax.grid(alpha=.3, which="both"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "bits.pdf"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "results"))
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.quick:
        ks_prof, ks_both, reps = [3, 10, 30, 100], [3, 4, 5, 6], 2
    else:
        ks_prof, ks_both, reps = [3, 5, 10, 20, 30, 50, 70, 100], [3, 4, 5, 6, 7], 5
    prof = profile_phase(os.path.join(a.out, "profile_phase.csv"), ks_prof, reps, a.seed)
    both = both_phases(os.path.join(a.out, "both_phases.csv"), ks_both, reps, a.seed)
    try:
        plots(a.out, prof, both)
        print(f"figures written to {a.out}")
    except ImportError:
        print("matplotlib not available: CSV files only")


if __name__ == "__main__":
    main()
