"""Command line.

    python3 -m profile_sampler profile <n>        profile of a uniform object of size n
    python3 -m profile_sampler tree <n> [--out F] profile + preorder word, timings, bits
    python3 -m profile_sampler words <n> <count>  sampled words, one per line
    python3 -m profile_sampler bench <kmin> <kmax> <reps>
                                                  both phases, n ~ 10^k (CSV)
    python3 -m profile_sampler profbench <kmin> <kmax> <step> <reps>
                                                  profile phase only, n ~ 10^k (CSV)
Options: --family comb|running (default comb), --seed S (default 1),
         --eps E (Sportiello's epsilon, default 1).
n may be written 10^100+1.
"""
import argparse
import math
import sys
import time

from flint import ctx

from . import rng
from .family import get_family, FAMILIES
from .profile import sample_profile, Stats
from .fill import fill, log2_arrangements


def parse_n(s):
    s = s.replace("**", "^")
    if "^" not in s:
        return int(s)
    base, rest = s.split("^", 1)
    for op in "+-":
        if op in rest:
            e, d = rest.split(op, 1)
            v = int(base) ** int(e)
            return v + int(d) if op == "+" else v - int(d)
    return int(base) ** int(rest)


def admissible_pow10(fam, k):
    n = 10 ** k
    while not fam.admissible(n):
        n += 1
    return n


def run_profile(fam, n, eps):
    st = Stats()
    b0 = rng.bits_used()
    t0 = time.perf_counter()
    P, st = sample_profile(fam, n, eps, st)
    return P, st, time.perf_counter() - t0, rng.bits_used() - b0


def cmd_profile(fam, a):
    n = parse_n(a.n)
    P, st, tp, bits = run_profile(fam, n, a.eps)
    print(f"family {fam.name}, n = {n}")
    print(f"profile phase: {tp:.3f} s (of which {st.t_kappa:.3f} s to certify kappa, "
          f"{st.kappa_boxes} intervals), {st.iterations} iteration(s), {st.landed} landed, "
          f"{st.unveil_rounds} unveil rounds")
    print(f"certified log kappa = {st.log_kappa:.4f}, working precision {rng.WORK_PREC} bits, "
          f"{bits} random bits, {rng.precision_raises} precision raises")
    print(f"pieces: {P.pieces()}   ({len(P.items())} distinct)\n")
    prec = rng.WORK_PREC
    with ctx.workprec(prec):
        mean = fam.mean_atoms(prec)
        print(f"{'piece':14s} count   [count - n p_u / E(v)  (first-order expectation)]")
        for t, ct in P.items():
            e = int((fam.p(t, prec) * n / mean).mid().floor().unique_fmpz())
            print(f"{fam.piece_name(t):14s} {ct}   [{ct - e:+d}]")


def cmd_tree(fam, a):
    n = parse_n(a.n)
    P, st, tp, bits_p = run_profile(fam, n, a.eps)
    b0 = rng.bits_used()
    fs = {}
    t0 = time.perf_counter()
    w = fill(fam, P, fs, method=a.fill)
    tf = time.perf_counter() - t0
    bits_f = rng.bits_used() - b0
    size = fam.check_word(w)
    print(f"family {fam.name}, n = {n}   pieces = {fs['pieces']}   distinct pieces = {len(P.items())}")
    print(f"profile phase : {tp:10.6f} s  ({st.iterations} iterations; kappa certified in {st.t_kappa:.3f} s)")
    print(f"fill phase    : {tf:10.6f} s  (arrangement {fs['t_shuffle']:.3f}, cyclic shift {fs['t_cyc']:.3f}, "
          f"decode {fs['t_decode']:.3f})")
    print(f"profile share : {100 * tp / (tp + tf):.4f} % of the total time")
    H = log2_arrangements(P)
    print(f"random bits   : {bits_p} (profile) + {bits_f} (fill, {a.fill})")
    print(f"entropy       : log2|Arr(P)| = {H:.0f} bits (fill reads {bits_f / H:.4f} times this); "
          f"n log2(1/rho) = {n * fam.log2_inv_rho:.0f}")
    if "words" in fs:
        ws = fs["words"]
        print(f"word sampler  : nodes small {ws.get('small', 0)}, sparse {ws.get('sparse', 0)}, "
              f"dense {ws.get('dense', 0)}; {ws.get('dense_blocks', 0)} blocks, "
              f"{ws.get('dense_insertions', 0)} final insertions")
    print(f"check         : {'valid word' if size == n else 'INVALID'} (size {size})")
    if a.out:
        with open(a.out, "w") as f:
            f.write(w + "\n")
        print(f"word written to {a.out}")
    elif len(w) <= 200:
        print(f"word          : {w}")


def cmd_words(fam, a):
    n = parse_n(a.n)
    for _ in range(a.count):
        P, _, _, _ = run_profile(fam, n, a.eps)
        w = fill(fam, P, method=a.fill)
        if fam.check_word(w) != n:
            sys.exit("invalid word")
        print(w)


def cmd_bench(fam, a):
    print("family,n,rep,t_profile,t_kappa,t_fill,t_shuffle,t_cyc,t_decode,iterations,"
          "bits_profile,bits_fill,log2_arr,first_order_entropy,profile_share")
    for k in range(a.kmin, a.kmax + 1):
        n = admissible_pow10(fam, k)
        for r in range(a.reps):
            P, st, tp, bp = run_profile(fam, n, a.eps)
            b0 = rng.bits_used()
            fs = {}
            t0 = time.perf_counter()
            w = fill(fam, P, fs, method=a.fill)
            tf = time.perf_counter() - t0
            bf = rng.bits_used() - b0
            if fam.check_word(w) != n:
                sys.exit("invalid word")
            print(f"{fam.name},{n},{r},{tp:.6f},{st.t_kappa if r == 0 else 0:.6f},{tf:.6f},"
                  f"{fs['t_shuffle']:.6f},{fs['t_cyc']:.6f},{fs['t_decode']:.6f},{st.iterations},"
                  f"{bp},{bf},{log2_arrangements(P):.1f},{n * fam.log2_inv_rho:.1f},{tp / (tp + tf):.6f}",
                  flush=True)


def cmd_profbench(fam, a):
    print("family,log10_n,rep,t_profile,t_kappa,iterations,landed,unveil_rounds,distinct_pieces,bits")
    for k in range(a.kmin, a.kmax + 1, a.step):
        n = admissible_pow10(fam, k)
        for r in range(a.reps):
            P, st, tp, bp = run_profile(fam, n, a.eps)
            print(f"{fam.name},{k},{r},{tp:.6f},{st.t_kappa if r == 0 else 0:.6f},{st.iterations},"
                  f"{st.landed},{st.unveil_rounds},{len(P.items())},{bp}", flush=True)


def cmd_multi(a):
    """Several critical components (parallel sinks): --spec comb-ternary."""
    from . import multi
    from .specs import SPECS
    from .fill import fill_compressed
    spec = SPECS[a.spec]()
    n = parse_n(a.n)
    t0 = time.perf_counter()
    smp = multi.ParallelSampler(spec, n, exc=a.exc)
    t_setup = time.perf_counter() - t0
    if a.action == "info":
        print(f"spec {spec.name}, n = {n}: C = {float(smp.C):.3f}, alpha = {float(smp.alpha):.4f}, "
              f"exceptional region: {a.exc} (t_max = {smp.tmax}, K_max = {smp.Kmax})")
        for s_ in smp.sinks:
            print(f"  sink {s_.fam.name:8s}: eps = {float(s_.eps)}, D0 = {s_.D0}, "
                  f"certified c = {math.exp(-float(s_.logcinv)):.4f} on [D0, {s_.Dmax}] "
                  f"({s_.boxes} boxes)")
        with ctx.workprec(128):
            print(f"  c0 = {float(smp.c0(128).mid()):.4g}, iteration constant c0/Z = "
                  f"{float(smp.const(128).mid()):.4g}, eps_E = {float(smp.eps_E(128).mid()) if smp.tmax is not None else 0:.3g}")
        print(f"  setup (certification) {t_setup:.3f} s")
        return
    count = a.count if a.action == "words" else 1
    for _ in range(count):
        b0 = rng.bits_used()
        t0 = time.perf_counter()
        st = multi.MultiStats()
        (frame, P), st = smp.sample(st)
        tp = time.perf_counter() - t0
        bp = rng.bits_used() - b0
        t0 = time.perf_counter()
        w = fill_compressed(spec, frame, P)
        tf = time.perf_counter() - t0
        bf = rng.bits_used() - b0 - bp
        if spec.check_word(w) != n:
            sys.exit("invalid word")
        if a.action == "words":
            print(w)
            continue
        K = spec.K(frame)
        print(f"spec {spec.name}, n = {n}")
        print(f"frame         : {frame} (t = {spec.t(frame)} atoms, anchors {dict(zip([f.name for f in spec.sinks], K))})")
        for f, Pi, k in zip(spec.sinks, P, K):
            if k:
                print(f"forest {f.name:7s}: {k} trees, {multi.profile_size(f, Pi)} atoms, "
                      f"{Pi.pieces()} pieces ({len(Pi.items())} distinct)")
        print(f"profile phase : {tp:.4f} s, {st.iterations} iterations, {bp} random bits "
              f"(setup {t_setup:.3f} s)")
        print(f"fill phase    : {tf:.4f} s, {bf} random bits")
        print(f"check         : valid word of size {n}")
        if len(w) <= 200:
            print(f"word          : {w}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="profile_sampler")
    ap.add_argument("--family", default="comb", choices=sorted(FAMILIES))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--eps", type=float, default=1.0)
    ap.add_argument("--fill", default="entropic", choices=["entropic", "fisher-yates"],
                    help="sampler of the arrangement of the pieces")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("profile"); p.add_argument("n")
    p = sub.add_parser("tree"); p.add_argument("n"); p.add_argument("--out")
    p = sub.add_parser("words"); p.add_argument("n"); p.add_argument("count", type=int)
    p = sub.add_parser("bench")
    p.add_argument("kmin", type=int); p.add_argument("kmax", type=int); p.add_argument("reps", type=int)
    p = sub.add_parser("multi", help="several critical components (parallel sinks)")
    p.add_argument("action", choices=["tree", "words", "info"])
    p.add_argument("n")
    p.add_argument("count", type=int, nargs="?", default=1)
    p.add_argument("--spec", default="comb-ternary")
    p.add_argument("--exc", default="tight", choices=["tight", "paper", "none"])
    p = sub.add_parser("profbench")
    for x in ("kmin", "kmax", "step", "reps"):
        p.add_argument(x, type=int)
    a = ap.parse_args(argv)
    rng.seed(a.seed)
    if a.cmd == "multi":
        return cmd_multi(a)
    fam = get_family(a.family)
    {"profile": cmd_profile, "tree": cmd_tree, "words": cmd_words,
     "bench": cmd_bench, "profbench": cmd_profbench}[a.cmd](fam, a)


if __name__ == "__main__":
    main()
