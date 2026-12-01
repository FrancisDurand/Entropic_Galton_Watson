"""Exact Poisson, binomial and hypergeometric variables, with arbitrarily
large parameters.

Each law is discrete log-concave, with unnormalised log-mass l(k).  We draw
by rejection from an envelope e(k) >= exp(l(k)) whose parameters are EXACT
dyadic numbers, chosen as certified upper bounds:

  - a window [a, b] certified to contain the mode (l(a) > l(a-1) and
    l(b+1) < l(b)), and lstar >= max l;
  - a flat part exp(lstar) on [bL, bR], with bL <= a and bR >= b;
  - a right tail exp(lstar + LR + (k - bR) DR) for k > bR, where
    lstar + LR >= l(bR) and DR >= l(bR+1) - l(bR), DR < 0 (valid by
    concavity of l); the left tail likewise.

Because the envelope parameters are exact numbers, the proposal law and the
acceptance probability exp(l(k)) / e(k) are exact reals, and all the random
decisions are taken exactly by lazy comparison (rng.py).  The output law is
therefore exactly the target law.  This is the rejection sampler of Devroye
for discrete log-concave laws, made exact.
"""
import math
from fractions import Fraction

from flint import arb, ctx

from . import rng

SMALL_LIMIT = 24    # below this, draw directly; set to 0 to test the envelope

POIS, BINO, HYPG = 0, 1, 2


def _lfact(k, prec):
    """Ball for log k!."""
    with ctx.workprec(prec):
        return rng.to_arb(k + 1).lgamma()


class _Law:
    def __init__(self, kind, lo, hi, lam=0, R=0, pf=None, T=0, K=0, r=0):
        self.kind, self.lo, self.hi = kind, lo, hi       # hi = None: infinite
        self.lam, self.R, self.pf, self.T, self.K, self.r = lam, R, pf, T, K, r

    def below_hi(self, k):
        return self.hi is None or k < self.hi

    # unnormalised log-mass
    def ell(self, k, prec):
        with ctx.workprec(prec):
            if self.kind == POIS:
                return rng.to_arb(self.lam).log() * k - _lfact(k, prec)
            if self.kind == BINO:
                p = self.pf(prec)
                return (k * (p / (1 - p)).log() - _lfact(k, prec)
                        - _lfact(self.R - k, prec))
            T, K, r = self.T, self.K, self.r
            return -(_lfact(k, prec) + _lfact(K - k, prec) + _lfact(r - k, prec)
                     + _lfact(T - K - r + k, prec))

    # p(k+1)/p(k) as an exact fraction (Poisson, hypergeometric)
    def ratio_int(self, k):
        if self.kind == POIS:
            return self.lam, k + 1
        T, K, r = self.T, self.K, self.r
        return (K - k) * (r - k), (k + 1) * (T - K - r + k + 1)

    def logstep(self, k, prec):
        """Ball for log(p(k+1)/p(k))."""
        with ctx.workprec(prec):
            if self.kind == BINO:
                p = self.pf(prec)
                return ((self.R - k) * p / ((k + 1) * (1 - p))).log()
            num, den = self.ratio_int(k)
            return (rng.to_arb(num) / rng.to_arb(den)).log()

    def step_sign(self, k):
        """Certified sign of l(k+1) - l(k): +1, -1, or 0 (tie or not certified)."""
        if self.kind != BINO:
            num, den = self.ratio_int(k)
            return (num > den) - (num < den)
        prec = rng.WORK_PREC
        while prec <= 8 * rng.WORK_PREC:          # sign of (R+1) p - (k+1)
            with ctx.workprec(prec):
                s = (self.R + 1) * self.pf(prec) - (k + 1)
                if s > 0:
                    return 1
                if s < 0:
                    return -1
            prec *= 2
        return 0

    def ub_ell(self, k):
        return rng.upper_dyadic(self.ell(k, rng.WORK_PREC))

    def ub_step(self, k, neg=False):
        s = self.logstep(k, rng.WORK_PREC)
        return rng.upper_dyadic(-s if neg else s)


def _tail_weight(L, D, prec):
    """exp(L + D) / (1 - exp(D)): weight of a geometric tail."""
    with ctx.workprec(prec):
        d = rng.to_arb(D)
        return (rng.to_arb(L) + d).exp() / (-d.expm1())


def _lc_sample(law, mguess, sd):
    """Exact rejection sampler for a discrete log-concave law (see top)."""
    lo, hi = law.lo, law.hi
    m = max(mguess, lo)
    if hi is not None:
        m = min(m, hi)
    # 1. window [a, b] certified to contain the mode
    a = max(m - 2, lo)
    b = m + 2 if hi is None else min(m + 2, hi)
    while a > lo and law.step_sign(a - 1) <= 0:
        a = max(a - (b - a + 1), lo)
    while law.below_hi(b) and law.step_sign(b) >= 0:
        b = b + (b - a + 1)
        if hi is not None:
            b = min(b, hi)
    lstar = max(law.ub_ell(k) for k in range(a, b + 1))   # >= max l (log-concavity)
    # 2. tails
    s = max(2, math.ceil(sd)) if sd == sd else 2
    bR = max(m + s, b)
    if hi is not None:
        bR = min(bR, hi)
    right = law.below_hi(bR)
    LR = DR = None
    while right:
        DR = law.ub_step(bR)
        if DR < 0:
            LR = law.ub_ell(bR) - lstar
            break
        bR += s
        if hi is not None and bR >= hi:
            bR, right = hi, False
    bL = max(min(m - s, a), lo)
    left = bL > lo
    LL = DL = None
    while left:
        DL = law.ub_step(bL - 1, neg=True)            # >= l(bL-1) - l(bL)
        if DL < 0:
            LL = law.ub_ell(bL) - lstar
            break
        bL -= s
        if bL <= lo:
            bL, left = lo, False
    W = bR - bL + 1

    def mix(which):
        def f(prec):
            with ctx.workprec(prec):
                wC = rng.to_arb(W)
                wR = _tail_weight(LR, DR, prec) if right else arb(0)
                wL = _tail_weight(LL, DL, prec) if left else arb(0)
                tot = wC + wR + wL
                return wC / tot if which == 1 else (wC + wR) / tot
        return f

    # 3. rejection loop (all decisions exact)
    while True:
        U = rng.LazyUniform()
        if U.less(mix(1)):
            part = 0
        elif right and left:
            part = 1 if U.less(mix(2)) else 2
        else:
            part = 1 if right else 2
        if part == 0:
            k = bL + rng.below(W)
            off = lstar
        else:
            G = rng.geometric(DR if part == 1 else DL)
            w = G + 1
            k = bR + w if part == 1 else bL - w
            if k < lo or (hi is not None and k > hi):
                continue
            off = lstar + (LR + w * DR if part == 1 else LL + w * DL)

        def acc(prec, k=k, off=off):
            with ctx.workprec(prec):
                return (law.ell(k, prec) - rng.to_arb(off)).exp()

        if rng.bernoulli(acc):
            return k


# ---------------------------------------------------------------------------
# the three laws
# ---------------------------------------------------------------------------
def poisson(lam):
    """Poisson variable of integer mean lam."""
    if lam == 0:
        return 0
    law = _Law(POIS, 0, None, lam=lam)
    return _lc_sample(law, lam, math.isqrt(lam))


def binomial(R, pf):
    """Binomial(R, p), where p in (0, 1) is an exact real given by a ball
    function pf(prec)."""
    if R == 0:
        return 0
    if R <= SMALL_LIMIT:
        return sum(rng.bernoulli(pf) for _ in range(R))
    law = _Law(BINO, 0, R, R=R, pf=pf)
    with ctx.workprec(rng.WORK_PREC):
        p = pf(rng.WORK_PREC)
        mg = int(((R + 1) * p).mid().floor().unique_fmpz())
        sd = float((R * p * (1 - p)).mid())
    return _lc_sample(law, mg, math.sqrt(max(sd, 0.0)))


def hypergeometric(T, K, r):
    """Number of good items among r draws without replacement from T items,
    of which K are good."""
    if K == 0 or r == 0:
        return 0
    if K == T:
        return r
    if r == T:
        return K
    small, big = (K, r) if K <= r else (r, K)
    if small <= SMALL_LIMIT:      # draw the small set item by item (symmetric)
        c, pop, good = 0, T, big
        for _ in range(small):
            if rng.below(pop) < good:
                c += 1
                good -= 1
            pop -= 1
        return c
    law = _Law(HYPG, max(0, r - (T - K)), small, T=T, K=K, r=r)
    mg = (r + 1) * (K + 1) // (T + 2)
    var = Fraction(r * K * (T - K) * (T - r), T * T * (T - 1))
    return _lc_sample(law, mg, math.sqrt(float(var)))
