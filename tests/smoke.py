"""Fast smoke test (about half a minute): short, fixed-seed versions of the
exactness tests, and a few runs at large sizes.

    python3 tests/smoke.py

It fails (exit code 1) if an output is not a valid object of the requested
size, if a coin parameter exceeds 1, or if a chi-square p-value is below
1e-3. The seeds are fixed, so the result is deterministic; this checks that
the installation works, not the exactness of the sampler, which is what the
longer tests of run_tests.sh are for.
"""
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = sys.executable

RUNS = [
    ("laws", [os.path.join(HERE, "chi2_laws.py"), "2000"]),
    ("words", [os.path.join(HERE, "chi2_words.py"), "1000"]),
    ("objects comb", [os.path.join(HERE, "chi2_objects.py"), "comb", "11", "2000"]),
    ("objects running", [os.path.join(HERE, "chi2_objects.py"), "running", "8", "2000"]),
    ("several components", [os.path.join(HERE, "chi2_multi.py"), "12", "300"]),
    ("profile, n = 10^100+1", ["-m", "profile_sampler", "profile", "10^100+1"]),
    ("tree, n = 10^5", ["-m", "profile_sampler", "--family", "running", "tree", "10^5"]),
    ("several components, n = 10^3", ["-m", "profile_sampler", "multi", "tree", "10^3"]),
]


def main():
    failed = []
    t0 = time.perf_counter()
    for name, args in RUNS:
        t = time.perf_counter()
        r = subprocess.run([PY] + args, cwd=ROOT, capture_output=True, text=True)
        out = r.stdout + r.stderr
        pvals = [float(x) for x in re.findall(r"p-value=([0-9.]+)", out)]
        problems = []
        if r.returncode != 0:
            problems.append(f"exit code {r.returncode}")
        if "INVALID" in out or "invalid word" in out:
            problems.append("invalid output")
        if re.search(r"coin violations: [1-9]", out):
            problems.append("coin above 1")
        if any(p < 1e-3 for p in pvals):
            problems.append(f"p-value {min(pvals):.2g} < 1e-3")
        status = "ok" if not problems else "FAILED (" + ", ".join(problems) + ")"
        extra = f", {len(pvals)} p-values, min {min(pvals):.3f}" if pvals else ""
        print(f"{name:32s} {status}  [{time.perf_counter() - t:.1f} s{extra}]", flush=True)
        if problems:
            failed.append(name)
            print(out[-2000:])
    print(f"total {time.perf_counter() - t0:.1f} s: "
          + ("all smoke tests passed" if not failed else f"{len(failed)} failed: {', '.join(failed)}"))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
