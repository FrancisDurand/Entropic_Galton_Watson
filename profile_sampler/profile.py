"""The profile phase: Batch, Split, Unveil (Section 4 of the paper) and the
docking of a single tree (Section 5, Theorem "One critical component").

Exactness.  The tilt x is an exact dyadic number, so the tilted step law,
its normaliser M and the acceptance rate r(N) are exact reals.  kappa is
an exact number (exp of a dyadic) CERTIFIED to satisfy r(N) <= 1 for every
landed profile N (see certify_kappa).  All random decisions are exact
(rng.py, laws.py).  The rules that only affect the running time (batch
sizes, split positions) are computed approximately: by the exactness theorem
of unveiling, any rule computed from the revealed information keeps the
output law exact.
"""
import math
import time
from fractions import Fraction

from flint import ctx

from . import rng, laws

INTERP_MIN = 64       # interpolated splits above this chunk size (0: always halve)


class Profile:
    """Counts of the non-steepest steps (types 0, 1, ...) and of the
    steepest step, with the running sums of f, v and h."""

    __slots__ = ("fam", "c", "steep", "size", "F", "V", "H")

    def __init__(self, fam):
        self.fam = fam
        self.c = {}
        self.steep = 0
        self.size = self.F = self.V = self.H = 0

    def add_count(self, t, b):
        if b == 0:
            return
        fam = self.fam
        nb = self.c.get(t, 0) + b
        if nb:
            self.c[t] = nb
        else:
            del self.c[t]
        self.size += b
        self.F += b * fam.f(t)
        self.V += b * fam.v(t)
        self.H += b * fam.h(t)

    def add(self, Q, sign=1):
        for t, b in Q.c.items():
            self.add_count(t, sign * b)
        self.steep += sign * Q.steep

    def copy(self):
        P = Profile(self.fam)
        P.add(self)
        return P

    def pieces(self):
        return self.size + self.steep

    def atoms(self):
        return self.V + self.fam.v0 * self.steep

    def items(self):
        """(type, count) pairs, steepest step first (type -1)."""
        out = [(-1, self.steep)] if self.steep else []
        return out + sorted(self.c.items())


# ---------------------------------------------------------------------------
# Batch and Split
# ---------------------------------------------------------------------------
def batch(fam, lam):
    """Profile of Poisson(lam) i.i.d. steps of the tilted law: draw the
    length, then distribute it among the types by successive binomials."""
    B = Profile(fam)
    R = laws.poisson(lam)
    t = 0
    last = getattr(fam, "n_types", None)       # finite families: last type
    while R > 0:
        if last is not None and t == last - 1:
            b = R                                # P(type = t | type >= t) = 1
        else:
            b = laws.binomial(R, lambda prec, t=t: fam.cond_prob(t, prec))
        B.add_count(t, b)
        R -= b
        t += 1
    return B


def split(C, r):
    """Profile of the first r steps of a uniform arrangement of C
    (multivariate hypergeometric, by successive univariate draws)."""
    D = Profile(C.fam)
    T, rem = C.size, r
    for t, ct in sorted(C.c.items()):
        if rem == 0:
            break
        d = laws.hypergeometric(T, ct, rem)
        D.add_count(t, d)
        rem -= d
        T -= ct
    return D


# ---------------------------------------------------------------------------
# Unveil, with interpolated splits
# ---------------------------------------------------------------------------
class Stats:
    def __init__(self):
        self.iterations = self.landed = self.unveil_rounds = 0
        self.log_kappa = 0.0
        self.t_kappa = 0.0
        self.kappa_boxes = 0


def _cut(P, C, r, X, st):
    """Split the chunk C after r steps; keep the part containing the crossing.
    Returns (P, C, crossed_in_first_part)."""
    D = split(C, r)
    st.unveil_rounds += 1
    if P.F + D.F >= X:
        return P, D, True
    P.add(D)
    C.add(D, -1)
    return P, C, False


def _interp_round(P, C, X, st):
    """One interpolation round (two splits around the predicted crossing)."""
    fam = C.fam
    c = C.size
    fbar = C.F / c
    s2 = sum(ct * (fam.f(t) - fbar) ** 2 for t, ct in C.c.items()) / c
    delta = max(1.0, math.sqrt(s2 * c) * math.log(c + 1))
    g = X - P.F
    rp = min(c, math.ceil((g + delta) / fbar))
    rm = max(0, math.floor((g - delta) / fbar))
    did, first = False, True
    if 0 < rp < C.size:
        did = True
        P, C, first = _cut(P, C, rp, X, st)
    if first and 0 < rm < C.size:
        did = True
        P, C, _ = _cut(P, C, rm, X, st)
    return P, C, did


def unveil(fam, X, st):
    """Profile of the i.i.d. tilted walk up to the first time its f-sum
    reaches X (the step that crosses included)."""
    P = Profile(fam)
    while True:                                     # forward phase
        B = batch(fam, 2 * (X - P.F) + 2)
        st.unveil_rounds += 1
        if P.F + B.F < X:
            P.add(B)
        else:
            C = B
            break
    while C.size >= 2:                              # rewinding phase
        done = False
        if INTERP_MIN and C.size > INTERP_MIN:
            P, C, done = _interp_round(P, C, X, st)
        if not done:
            P, C, _ = _cut(P, C, C.size // 2, X, st)
    P.add(C)
    return P


# ---------------------------------------------------------------------------
# Certified kappa
# ---------------------------------------------------------------------------
# For a landed profile with k non-steepest steps and m steepest ones,
#   r/kappa = (1/k) NB_k(m) (M/p_ne)^k prod_u cosh(x ut_u)^(-N_u)
#          <= Bd(k) := (1/k) NBmax(k) (M/p_ne)^k cosh(x D/k)^(-k)
# (Jensen, since the ut_u sum to D = n - v0), where NB_k is the negative
# binomial law of the number of steepest steps.  On an integer interval
# [k1, k2]: NBmax(k) is non-increasing (NB_{k+1} = NB_k * Geometric),
# k log(M/p_ne) is non-decreasing (M >= p_ne), and k log cosh(y/k) is
# non-increasing.  So
#   log Bd(k) <= k2 c1 - log k1 + log NBmax(k1) - k2 log cosh(y/k2) =: U.
# A branch-and-bound over intervals gives max_k log Bd <= max U, rigorously,
# whatever the stopping rule; kappa = exp(-upper bound of max U).
class _KappaCtx:
    def __init__(self, fam, D, prec):
        with ctx.workprec(prec):
            self.prec = prec
            self.lps = fam.log_pstar(prec)
            self.lpne = fam.log_pne(prec)
            self.c1 = fam.logM(prec) - self.lpne
            self.y = fam.tilt(prec) * D
            ps = float(fam.p(-1, 53).mid())
            self.ps = ps

    def log_nbmax(self, k):
        """Upper bound of log max_m NB_k(m), NB_k(m) = C(k+m-1, m) p_ne^k p*^m."""
        prec = self.prec
        c = (k * self.ps - 1) / (1 - self.ps)      # NB(m+1) >= NB(m) iff m <= c
        m0 = max(0, math.floor(c) + 1)
        best = None
        with ctx.workprec(prec):
            for m in {max(0, m0 - 1), m0, m0 + 1}:   # log-concave: mode is m0 (+-1)
                v = (rng.to_arb(k + m).lgamma() - rng.to_arb(k).lgamma()
                     - rng.to_arb(m + 1).lgamma() + self.lpne * k + self.lps * m)
                best = v if best is None else best.max(v)
        return best

    def ubox(self, k1, k2):
        with ctx.workprec(self.prec):
            return (self.log_nbmax(k1) + self.c1 * k2 - rng.to_arb(k1).log()
                    - k2 * (self.y / k2).cosh().log())


def certify_kappa(fam, D, kmax, st):
    """Exact dyadic log kappa with r(N) <= 1 for every landed profile."""
    kc = _KappaCtx(fam, D, rng.WORK_PREC)
    boxes = []
    best = None
    tol = Fraction(1, 100)

    def new_box(a, b):
        nonlocal best
        U = rng.upper_dyadic(kc.ubox(a, b))
        lb = rng.lower_dyadic(kc.ubox(a, a))
        best = lb if best is None or lb > best else best
        boxes.append([a, b, U])

    # initial partition: about 400 log-spaced intervals
    lk = math.log(kmax) if kmax > 1 else 0.0
    a = 1
    for i in range(1, 401):
        if a > kmax:
            break
        b = kmax if i == 400 else min(kmax, int(math.exp(lk * i / 400)))
        if b < a:
            continue
        new_box(a, b)
        a = b + 1
    # branch and bound
    for _ in range(200000):
        imax = max(range(len(boxes)), key=lambda i: boxes[i][2])
        k1, k2, U = boxes[imax]
        if U - best <= tol or k1 == k2:
            break
        mid = math.isqrt(k1 * k2)
        mid = min(max(mid, k1), k2 - 1)
        boxes[imax] = [k1, mid, rng.upper_dyadic(kc.ubox(k1, mid))]
        new_box(mid + 1, k2)
    st.kappa_boxes = len(boxes)
    return -max(b[2] for b in boxes)


# ---------------------------------------------------------------------------
# The single critical component: dock one tree of size n
# ---------------------------------------------------------------------------
_kappa_cache = {}


def sample_profile(fam, n, eps=1.0, st=None):
    """Profile of a uniform object of size n (one critical component
    containing the root type): repeat DockForest(1, n) until success."""
    if st is None:
        st = Stats()
    if not fam.admissible(n):
        raise ValueError(f"n = {n} is not admissible for the family {fam.name}")
    rng.WORK_PREC = 2 * n.bit_length() + 64
    D = n - fam.v0                       # diagonal sum
    out = Profile(fam)
    if D == 0:                           # the single steepest piece
        out.steep = 1
        return out, st
    X = D // fam.g                       # target of the f-sum
    xd = min(eps / math.sqrt(D), fam.x_max)
    fam.set_tilt(Fraction(xd))           # an exact dyadic number

    key = (fam.name, n, eps)
    if key not in _kappa_cache:
        t0 = time.perf_counter()
        lk = certify_kappa(fam, D, X, st)        # k <= X since f >= 1
        _kappa_cache[key] = (lk, time.perf_counter() - t0, st.kappa_boxes)
    log_kappa, st.t_kappa, st.kappa_boxes = _kappa_cache[key]
    st.log_kappa = float(log_kappa)

    while True:
        N = unveil(fam, X, st)
        st.iterations += 1
        if N.F != X or N.H < -1:
            continue                     # did not land on the diagonal
        st.landed += 1
        m = N.H + 1                      # number of steepest steps

        def r(prec, N=N, m=m):
            """r(N) = kappa (k+m-1)!/(k! m!) p*^m M^k prod cosh(x ut_u)^(-N_u)."""
            with ctx.workprec(prec):
                k = N.size
                v = (rng.to_arb(log_kappa) + rng.to_arb(k + m).lgamma()
                     - rng.to_arb(k + 1).lgamma() - rng.to_arb(m + 1).lgamma()
                     + fam.log_pstar(prec) * m + fam.logM(prec) * k)
                for t, ct in N.c.items():
                    v -= fam.logcosh(t, prec) * ct
                return v.exp()

        if rng.bernoulli(r):
            N.steep = m
            return N, st
