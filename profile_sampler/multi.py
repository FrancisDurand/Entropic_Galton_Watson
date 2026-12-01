"""Several critical components: parallel nonlinear sinks.

Implementation of the iteration "mark, dock, unpoint" of the paper (Section
"Several critical components", Algorithm Iteration and Theorem "Mark, dock,
unpoint") in the regime of Section "Marking sink anchors" WITHOUT top
component (Hypothesis "Parallel sinks", theta = 0): the frame (the part of
the object above the sink anchors) is subcritical and drawn explicitly by a
pointed Boltzmann sampler; the slots are the forests of the r sink
families; the marks are the sink anchors.

    repeat:
      with probability eps_E: exceptional branch (Lemma "Exceptional branch")
      otherwise one Iteration(n):
        (frame, marked anchor)  <- pointed frame sampler
        fail if the frame is exceptional (t > t_max or K > K_max) or t > n
        forest of every other family <- FreeForest(K_i), size cap n
                                        (or a padding coin 1/C if K_i = 0)
        forest of the marked family  <- DockForest(K_a, remaining size)
        accept with probability c0 / S(sigma)          (unpointing)

Exactness only uses explicit factors and certified bounds:

* DockForest(K, m) returns a forest profile P with probability exactly
  pi_K(P) / B(K, D), D = m - v0 K, where B(K, D) = K c^-1 D^-3/2 for
  D >= D0 and B = 1 for D < D0.  The constant c is CERTIFIED (by interval
  branch-and-bound over (k, D), see certify_c) so that the acceptance factor
  R_K(P) <= B(K, D) for every forest profile with D0 <= D <= Dmax.
* FreeForest(K) returns P (of size <= n) with probability exactly
  pi_K(P) / C.  It takes the small-forest branch with probability alpha
  (the paper: a fair bit, alpha = 1/2) and uses the cutoff
  D_K = max(D0, LAMBDA K^2) (the paper's L = 1/LAMBDA).  The two coins are
  at most 1 as soon as C >= 1/alpha and C >= A / (1 - alpha), with
  A = max_i 2 (1 + 1/D0_i)^(3/2) c_i^-1 / sqrt(LAMBDA), by
  D^-1/2 - (D+1)^-1/2 >= (D+1)^-3/2 / 2 and K / sqrt(D_K) <= LAMBDA^-1/2;
  alpha = 1/(1+A) balances them, C ~ 1 + A.  One constant C for all
  families; a padding coin 1/C replaces it when K_i = 0.
* The mark weight is S = C^-(r-1) sum_{i: K_i >= 1} beta_i, beta_i = c_i
  D_i^(3/2) if D_i >= D0_i and beta_i = K_i otherwise; c0 is the lower bound
  of S on the non-exceptional objects of size n given in ParallelSampler.
* The small targets (D < D0 in DockForest, D < D_K in FreeForest) and the
  exceptional branch use exact rational tables of the tree series phi
  (families with rational step probabilities, Family.phi_series), and the
  recursive method (exact_forest).

Differences with the paper, none of which affects exactness:
* The exceptional region may be the paper's {t > n/2 or K > n/(4 v0)},
  a smaller one {t > n/8 or K > n/(8 v0)} (default; larger c0), or empty
  (then c0 is the n-independent bound C^-(r-1) min(1, min_i c_i D0_i^3/2),
  valid for every object: useful for tests at small n only).
* c0 is given by a general formula valid for every n (the paper states it
  for n >= 4 r D0), slightly sharper than the paper's (Hoelder's inequality
  over the families instead of "some family has D_i >= n / (4r)").
* FreeForest: alpha and LAMBDA as above.
* Sportiello's epsilon may differ between families (each family has its own
  tilt x_D = eps / sqrt(D), rounded down to 32 significant bits, its own D0
  and its own certified c).
"""
import heapq
import math
from fractions import Fraction

from flint import arb, ctx, fmpq

from . import rng
from .profile import Profile, unveil, Stats

LAMBDA = 16        # FreeForest cutoff D_K = max(D0, LAMBDA K^2)
CHECK = False      # tests: verify that every coin is <= 1 (records violations)
violations = []


def coin_(f, name):
    """Bernoulli of parameter f (a function of the precision), exact; with
    CHECK, record the coins whose parameter may exceed 1."""
    if CHECK:
        v = f(rng.WORK_PREC)
        # a violation: certainly > 1, or not certified <= 1 although its
        # midpoint is above 1 by more than the radius of the ball (a
        # parameter equal to 1, e.g. c0 = S, gives a ball containing 1)
        if v > 1 or (not (v <= 1) and float(v.mid()) > 1 + 2 * float(v.rad()) + 1e-30):
            violations.append((name, float(v.mid())))
    return rng.bernoulli(f)


# ---------------------------------------------------------------------------
# exact decisions with rational thresholds
# ---------------------------------------------------------------------------
def _num_den(x):
    if isinstance(x, Fraction):
        return x.numerator, x.denominator
    if isinstance(x, int):
        return x, 1
    return int(x.p), int(x.q)


def less_q(U, x):
    """Exact decision U < x for a lazy uniform U and a rational x."""
    num, den = _num_den(x)
    if num <= 0:
        return False
    if num >= den:
        return True
    if U.k == 0:
        U.reveal()
    while True:
        a, k = U.a, U.k
        if (a + 1) * den <= num << k:
            return True
        if a * den >= num << k:
            return False
        U.reveal()


def categorical_q(weights, scale=1):
    """Index i with probability scale * weights[i] (exact rationals, total
    times scale <= 1); None with the remaining probability."""
    U = rng.LazyUniform()
    s = fmpq(scale) if not isinstance(scale, fmpq) else scale
    cum = fmpq(0)
    for i, w in enumerate(weights):
        if w == 0:
            continue
        cum += w
        if less_q(U, s * cum):
            return i
    return None


def categorical_arb(wfun, m):
    """Index i in [0, m) with probability w_i / sum(w), where wfun(prec)
    returns balls for the nonnegative weights (exact lazy decisions)."""
    memo = {}

    def cums(prec):
        if prec not in memo:
            with ctx.workprec(prec):
                w = wfun(prec)
                tot = sum(w[1:], w[0])
                c, out = arb(0), []
                for x in w:
                    c = c + x
                    out.append(c / tot)
            memo[prec] = out
        return memo[prec]

    U = rng.LazyUniform()
    for i in range(m - 1):
        if U.less(lambda prec, i=i: cums(prec)[i]):
            return i
    return m - 1


def _q_arb(x, prec):
    num, den = _num_den(x)
    with ctx.workprec(prec):
        return arb(num) / arb(den)


# ---------------------------------------------------------------------------
# exact forests of small diagonal sum (recursive method)
# ---------------------------------------------------------------------------
def forest_prob(fam, K, d):
    """P(K critical trees have diagonal sum d) = [y^d] phi^K (exact)."""
    if d < 0:
        return fmpq(0)
    if K == 0:
        return fmpq(1 if d == 0 else 0)
    return fam.power_series(K, d)[d]


def exact_forest(fam, K, d):
    """Profile of K critical trees conditioned on their diagonal sum being
    d, drawn exactly: the pieces are chosen one by one in preorder, a piece u
    with probability p_u [y^(d' - ut(u))] phi^(h - 1 + holes(u)) /
    [y^d'] phi^h when h trees of total diagonal sum d' remain."""
    P = Profile(fam)
    types = fam.types_upto(d)
    info = [(t, fam.ut(t), fam.holes(t), fam.p_q(t)) for t in types]
    ps = fam.p_q(-1)
    tables = {}

    def pw(ell):                       # [y^j] phi^ell, j <= d
        if ell not in tables:
            tables[ell] = fam.power_series(ell, d)
        return tables[ell]

    h, rem = K, d
    while h > 0:
        if rem == 0:                   # the remaining trees are steepest pieces
            P.steep += h
            break
        tot = pw(h)[rem]
        opts, w = [-1], [ps * pw(h - 1)[rem]]
        for t, u, ho, p in info:
            if u <= rem:
                opts.append(t)
                w.append(p * pw(h - 1 + ho)[rem - u])
        i = categorical_q(w, 1 / tot)
        if i is None:                  # cannot happen: the weights add up to tot
            raise RuntimeError("exact_forest: inconsistent tables")
        t = opts[i]
        if t < 0:
            P.steep += 1
            h -= 1
        else:
            P.add_count(t, 1)
            ho, u = fam.holes(t), fam.ut(t)
            h += ho - 1
            rem -= u
    return P


# ---------------------------------------------------------------------------
# the tilt and the certified constant c
# ---------------------------------------------------------------------------
def tilt_for(D, eps):
    """x_D = eps / sqrt(D) rounded down to 32 significant bits (an exact
    dyadic number, non-increasing in D, >= (1 - 2^-31) eps / sqrt(D))."""
    a = Fraction(eps) ** 2 / D
    s = 31 - (a.numerator.bit_length() - a.denominator.bit_length()) // 2
    while True:
        v = a * 4 ** s if s >= 0 else a / 4 ** (-s)
        q = math.isqrt(v.numerator // v.denominator)
        if q >= 1 << 32:
            s -= 1
        elif q < 1 << 31:
            s += 1
        else:
            return Fraction(q, 1 << s) if s >= 0 else Fraction(q << (-s))


def _log_nbmax(k, ps, lps, lpne, prec):
    """Upper bound of log max_m NB_k(m), NB_k(m) = C(k+m-1, m) p_ne^k p*^m."""
    c = (k * ps - 1) / (1 - ps)
    m0 = max(0, math.floor(c) + 1)
    best = None
    with ctx.workprec(prec):
        for m in {max(0, m0 - 1), m0, m0 + 1}:
            v = (arb(k + m).lgamma() - arb(k).lgamma() - arb(m + 1).lgamma()
                 + lpne * k + lps * m)
            best = v if best is None else best.max(v)
    return best


def certify_c(fam, eps, D0, Dmax, tol=0.02, prec=96, max_boxes=200000):
    """Certified upper bound L (exact dyadic) of
        sup { D^(3/2) R_K(P) / K : D0 <= D <= Dmax, P forest profile with
              diagonal sum D, tilt x_D }
    so that c = exp(-L).  Uses R_K/K <= Bd_D(k) = (1/k) NBmax(k)
    (M(x_D)/p_ne)^k cosh(x_D D / k)^-k (Jensen; k = number of
    non-steepest steps), and a branch-and-bound over boxes [k1,k2] x [D1,D2]:
    on a box, log(D^3/2 Bd_D(k)) <= 3/2 log D2 - log k1 + log NBmax(k1)
    + k2 log(M(x_D1)/p_ne) - k2 log cosh(ylo/k2), ylo = (1-2^-31) eps sqrt(D1),
    since every term is monotone in k and in D.  The result is the largest
    upper bound over a partition of the domain, whatever the stopping rule."""
    g = fam.g
    with ctx.workprec(prec):
        pstar = fam.p(-1, prec)
        lps = pstar.log()
        lpne = (1 - pstar).log()
        ps = float(pstar.mid())
        epsa = rng.to_arb(Fraction(eps))
        shrink = 1 - arb(2) ** -31
    LM, NB = {}, {}

    def lm(D1):
        if D1 not in LM:
            with ctx.workprec(prec):
                x = rng.to_arb(tilt_for(D1, eps))
                LM[D1] = fam.logM_at(x, prec) - lpne
        return LM[D1]

    def nb(k1):
        if k1 not in NB:
            NB[k1] = _log_nbmax(k1, ps, lps, lpne, prec)
        return NB[k1]

    def ub(k1, k2, D1, D2):
        with ctx.workprec(prec):
            ylo = shrink * epsa * arb(D1).sqrt()
            v = (arb(D2).log() * 3 / 2 - arb(k1).log() + nb(k1) + lm(D1) * k2
                 - k2 * (ylo / k2).cosh().log())
            return float(v.upper()), v

    def point(k, D):
        with ctx.workprec(prec):
            x = rng.to_arb(tilt_for(D, eps))
            v = (arb(D).log() * 3 / 2 - arb(k).log() + nb(k) + lm(D) * k
                 - k * (x * D / k).cosh().log())
            return float(v.mid())

    heap = []
    best = -math.inf

    def push(k1, k2, D1, D2):
        nonlocal best
        k2 = min(k2, D2 // g)
        if k1 > k2:
            return
        u, v = ub(k1, k2, D1, D2)
        if k1 <= D1 // g:
            best = max(best, point(k1, D1))
        heapq.heappush(heap, (-u, k1, k2, D1, D2, v))

    D1 = D0
    while D1 <= Dmax:
        D2 = min(Dmax, 2 * D1 - 1)
        k1 = 1
        while k1 <= D2 // g:
            k2 = 2 * k1 - 1
            push(k1, k2, D1, D2)
            k1 = k2 + 1
        D1 = D2 + 1
    nbox = len(heap)
    ltol = math.log1p(tol)
    while nbox < max_boxes:
        mu, k1, k2, D1, D2, v = heap[0]
        if -mu <= best + ltol or (k1 == k2 and D1 == D2):
            break
        heapq.heappop(heap)
        if D2 > D1 and (k2 == k1 or math.log(D2 / D1) >= math.log(k2 / k1)):
            Dm = max(D1, min(D2 - 1, math.isqrt(D1 * D2)))
            push(k1, k2, D1, Dm)
            push(k1, k2, Dm + 1, D2)
        else:
            km = max(k1, min(k2 - 1, math.isqrt(k1 * k2)))
            push(k1, km, D1, D2)
            push(km + 1, k2, D1, D2)
        nbox += 1
    top = max(heap, key=lambda b: b[0] * -1)
    L = rng.upper_dyadic(top[5])
    return L, nbox, best


# ---------------------------------------------------------------------------
# one sink family: docking and free forests
# ---------------------------------------------------------------------------
class Sink:
    """A sink family with its parameters: eps, D0, certified c (for
    D0 <= D <= Dmax)."""

    def __init__(self, fam, eps, Dmax):
        self.fam = fam
        self.eps = Fraction(eps)
        self.D0 = fam.D0(float(eps))
        self.Dmax = max(Dmax, self.D0)
        self.logcinv, self.boxes, self.best = certify_c(fam, self.eps, self.D0, self.Dmax)

    def c(self, prec):
        with ctx.workprec(prec):
            return (-rng.to_arb(self.logcinv)).exp()

    def A_needed(self):
        """Dyadic upper bound of 2 (1 + 1/D0)^(3/2) c^-1 / sqrt(LAMBDA)."""
        with ctx.workprec(128):
            v = (2 * (1 + arb(1) / self.D0) ** 1.5 * rng.to_arb(self.logcinv).exp()
                 / arb(LAMBDA).sqrt())
        return rng.upper_dyadic(v)

    def beta(self, K, D, prec):
        """K / B(K, D): c D^3/2 if D >= D0, K otherwise."""
        with ctx.workprec(prec):
            if D >= self.D0:
                return self.c(prec) * arb(D) ** 1.5
            return arb(K)

    def log_r_over_K(self, N, kstar, prec):
        """log(R_K(P) / K) = log[(k+k*-1)!/(k! k*!) p*^k* M^k prod cosh^-N]."""
        fam = self.fam
        with ctx.workprec(prec):
            k = N.size
            v = (arb(k + kstar).lgamma() - arb(k + 1).lgamma() - arb(kstar + 1).lgamma()
                 + fam.log_pstar(prec) * kstar + fam.logM(prec) * k)
            for t, ct in N.c.items():
                v -= fam.logcosh(t, prec) * ct
            return v

    def _land(self, D, K, st):
        """Unveil(D) for the cosh-tilted law; the landed profile and k*, or None."""
        fam = self.fam
        if D % fam.g:
            return None, None
        fam.set_tilt(tilt_for(D, self.eps))
        X = D // fam.g
        N = unveil(fam, X, st)
        if N.F != X or N.H + K < 0:
            return None, None
        return N, N.H + K

    def dock(self, K, m, st):
        """DockForest(K, m): P with probability pi_K(P) / B(K, D), or None."""
        fam = self.fam
        D = m - fam.v0 * K
        if D < 0:
            return None
        if D < self.D0:                               # small target: exact
            if not less_q(rng.LazyUniform(), forest_prob(fam, K, D)):
                return None
            st.use(f"{fam.name}: dock, exact (D < D0)")
            return exact_forest(fam, K, D)
        N, kstar = self._land(D, K, st)
        if N is None:
            return None
        st.use(f"{fam.name}: dock, landed")

        def coin(prec, N=N, kstar=kstar):
            with ctx.workprec(prec):
                return (self.log_r_over_K(N, kstar, prec) - rng.to_arb(self.logcinv)
                        + arb(D).log() * 1.5).exp()

        if not coin_(coin, "docking"):
            return None
        N.steep = kstar
        return N

    def free(self, K, cap, C, alpha, st):
        """FreeForest(K) with size cap: P (size <= cap) with probability
        pi_K(P) / C, or None.  One shot."""
        fam = self.fam
        v0 = fam.v0
        DK = max(self.D0, LAMBDA * K * K)
        if less_q(rng.LazyUniform(), alpha):          # small-forest branch
            dmax = min(DK - 1, cap - v0 * K)
            if dmax < 0:
                return None
            w = fam.power_series(K, dmax)[:dmax + 1]
            sc = 1 / (alpha * C)
            d = categorical_q(w, fmpq(sc.numerator, sc.denominator))
            if d is None:
                return None
            st.use(f"{fam.name}: free, exact (D < D_K)")
            return exact_forest(fam, K, d)
        D = sqrt_proposal(DK, cap - v0 * K)           # D = floor(D_K / U^2)
        if D is None:
            return None
        N, kstar = self._land(D, K, st)
        if N is None:
            return None
        st.use(f"{fam.name}: free, landed")

        def coin(prec, N=N, kstar=kstar):
            with ctx.workprec(prec):
                gK = arb(DK).sqrt() * (1 / arb(D).sqrt() - 1 / arb(D + 1).sqrt())
                return (self.log_r_over_K(N, kstar, prec) + arb(K).log()
                        - rng.to_arb(C * (1 - alpha)).log() - gK.log()).exp()

        if not coin_(coin, "free forest"):
            return None
        N.steep = kstar
        return N


def sqrt_proposal(DK, Dcap):
    """D = floor(D_K / U^2) for U uniform on (0, 1], so that
    P(D = d) = sqrt(D_K) (d^-1/2 - (d+1)^-1/2) for d >= D_K; None as soon as
    it is certain that D > Dcap.  Exact (integer comparisons)."""
    U = rng.LazyUniform()
    U.reveal()
    while True:
        a, k = U.a, U.k
        lo = (DK << (2 * k)) // ((a + 1) ** 2)       # min of floor(D_K/U^2)
        if lo > Dcap:
            return None
        if a > 0 and (DK << (2 * k)) // (a * a) == lo:
            return lo
        U.reveal()


def profile_size(fam, P):
    return P.V + fam.v0 * P.steep


def profile_diag(fam, P, K):
    return profile_size(fam, P) - fam.v0 * K


# ---------------------------------------------------------------------------
# the sampler
# ---------------------------------------------------------------------------
class MultiStats(Stats):
    def __init__(self):
        super().__init__()
        self.fail = {}
        self.exc_entries = 0
        self.exc_samples = 0

        self.used = {}

    def count(self, what):
        self.fail[what] = self.fail.get(what, 0) + 1

    def use(self, what):
        self.used[what] = self.used.get(what, 0) + 1


class ParallelSampler:
    """Exact sampler of the compressed objects of size n of a specification
    with parallel nonlinear sinks (see the module docstring).

    spec provides: sinks (families), vbar0, t(frame), K(frame) (tuple of
    anchor counts per family), w(frame, prec), Z(prec) (= a Y, the
    normaliser of the pointed frame law), sample_pointed() -> (frame, i),
    exceptional_frames(n, tmax, Kmax), Wbar_E(prec, tmax, Kmax),
    assemble(frame, forests)."""

    def __init__(self, spec, n, eps=None, exc="tight"):
        self.spec, self.n = spec, n
        rng.WORK_PREC = 2 * n.bit_length() + 64
        eps = eps or {}
        self.sinks = [Sink(f, eps.get(f.name, 1), n) for f in spec.sinks]
        self.r = len(self.sinks)
        A = max(s.A_needed() for s in self.sinks)
        # alpha ~ 1/(1+A), a dyadic number; C >= max(1/alpha, A/(1-alpha))
        self.alpha = Fraction(round(2 ** 20 / (1 + float(A))), 2 ** 20)
        Cq = max(1 / self.alpha, A / (1 - self.alpha))
        self.C = Fraction(-(-Cq.numerator * 2 ** 20 // Cq.denominator), 2 ** 20)
        vb = spec.vbar0
        if exc == "none":
            self.tmax = self.Kmax = None
        elif exc == "paper":
            self.tmax, self.Kmax = n // 2, n // (4 * vb)
        elif exc == "tight":
            self.tmax, self.Kmax = n // 8, n // (8 * vb)
        else:
            raise ValueError(exc)
        self.exc = exc
        Dlow = -1 if self.tmax is None else n - self.tmax - vb * self.Kmax
        # families with D_i < D0_i carry at most D0_i - 1 of it
        self.Dbig = Dlow - sum(s.D0 - 1 for s in self.sinks)
        self.exc_frames = (spec.exceptional_frames(n, self.tmax, self.Kmax)
                           if self.tmax is not None else [])
        self._G = None

    # --- constants -----------------------------------------------------------
    def c0(self, prec):
        """Lower bound of S(sigma) on the non-exceptional objects of size n.

        Always: some family has K_i >= 1, and its beta_i is K_i >= 1 (if
        D_i < D0_i) or c_i D_i^3/2 >= c_i D0_i^3/2: S >= C^-(r-1) m1 with
        m1 = min(1, min_i c_i D0_i^3/2).
        Non-exceptional objects: sum_i D_i >= Dlow = n - tmax - vbar0 Kmax;
        the families I with D_i >= D0_i carry at least Dbig = Dlow -
        sum_i (D0_i - 1), and by Hoelder sum_{i in I} c_i D_i^3/2 >=
        (sum_I D_i)^3/2 (sum_i c_i^-2)^-1/2: S >= C^-(r-1) m2."""
        with ctx.workprec(prec):
            Cp = rng.to_arb(self.C) ** -(self.r - 1)
            m1 = arb(1)
            for s in self.sinks:
                m1 = m1.min(s.c(prec) * arb(s.D0) ** 1.5)
            if self.Dbig > 0:
                inv = sum((1 / s.c(prec) ** 2 for s in self.sinks), arb(0))
                m2 = arb(self.Dbig) ** 1.5 / inv.sqrt()
                m1 = m1.max(m2)
            return Cp * m1

    def const(self, prec):
        """The iteration returns sigma with probability const * pi~(sigma)."""
        with ctx.workprec(prec):
            return self.c0(prec) / self.spec.Z(prec)

    def is_exceptional(self, frame):
        if self.tmax is None:
            return False
        return self.spec.t(frame) > self.tmax or sum(self.spec.K(frame)) > self.Kmax

    # --- one iteration --------------------------------------------------------
    def iteration(self, st):
        spec, n, C = self.spec, self.n, self.C
        frame, a = spec.sample_pointed()
        t, K = spec.t(frame), spec.K(frame)
        if self.is_exceptional(frame) or t > n:
            st.count("exceptional frame")
            return None
        P = [None] * self.r
        used = t
        for i, s in enumerate(self.sinks):
            if i == a:
                continue
            if K[i] == 0:                                  # padding coin 1/C
                if not less_q(rng.LazyUniform(), Fraction(1) / C):
                    st.count("padding coin")
                    return None
                continue
            Pi = s.free(K[i], n, C, self.alpha, st)
            if Pi is None:
                st.count("free forest")
                return None
            P[i] = Pi
            used += profile_size(s.fam, Pi)
        if used > n:
            st.count("too large")
            return None
        Pa = self.sinks[a].dock(K[a], n - used, st)
        if Pa is None:
            st.count("docking")
            return None
        P[a] = Pa
        st.landed += 1

        def unpoint(prec):
            with ctx.workprec(prec):
                S = arb(0)
                for i, s in enumerate(self.sinks):
                    if K[i] >= 1:
                        S += s.beta(K[i], profile_diag(s.fam, P[i], K[i]), prec)
                S *= rng.to_arb(C) ** -(self.r - 1)
                return self.c0(prec) / S

        if not coin_(unpoint, "unpointing"):
            st.count("unpointing")
            return None
        return frame, P

    # --- exceptional branch -------------------------------------------------------
    def _sizes_table(self, frame):
        """Exact weights of the size vectors (m_i) with sum n - t:
        prod_i P(K_i trees of family i have size m_i)."""
        spec, n = self.spec, self.n
        rest = n - spec.t(frame)
        K = spec.K(frame)
        series = []
        for s, k in zip(self.sinks, K):
            fam = s.fam
            row = [fmpq(0)] * (rest + 1)
            for m in range(fam.v0 * k, rest + 1):
                row[m] = forest_prob(fam, k, m - fam.v0 * k)
            series.append(row)
        return series

    def G(self):
        """G(frame) = P(the forests of the frame have total size n - t)."""
        if self._G is None:
            out = []
            for fr in self.exc_frames:
                rows = self._sizes_table(fr)
                conv = rows[0]
                for row in rows[1:]:
                    new = [fmpq(0)] * len(conv)
                    for i, x in enumerate(conv):
                        if x == 0:
                            continue
                        for j in range(len(conv) - i):
                            if row[j] != 0:
                                new[i + j] += x * row[j]
                    conv = new
                out.append(conv[-1] if conv else fmpq(0))
            self._G = out
        return self._G

    def W_E(self, prec):
        with ctx.workprec(prec):
            tot = arb(0)
            for fr, gv in zip(self.exc_frames, self.G()):
                if gv != 0:
                    tot += self.spec.w(fr, prec) * _q_arb(gv, prec)
            return tot

    def eps_E(self, prec):
        with ctx.workprec(prec):
            cW = self.const(prec) * self.spec.Wbar_E(prec, self.tmax, self.Kmax)
            return cW / (1 + cW)

    def sample_exceptional(self):
        """Exact sample of pi~ restricted to the exceptional objects of size n."""
        frames, G = self.exc_frames, self.G()
        idx = [i for i, gv in enumerate(G) if gv != 0]
        j = categorical_arb(lambda prec: [self.spec.w(frames[i], prec) * _q_arb(G[i], prec)
                                          for i in idx], len(idx))
        frame = frames[idx[j]]
        rows = self._sizes_table(frame)
        rest = self.n - self.spec.t(frame)
        # sizes, family by family: m_i with probability proportional to
        # row_i[m_i] * (convolution of the remaining rows)[rest - m_i]
        sizes = []
        for i in range(len(rows)):
            tail = [fmpq(1)] + [fmpq(0)] * rest
            for row in rows[i + 1:]:
                new = [fmpq(0)] * (rest + 1)
                for a_, x in enumerate(tail):
                    if x != 0:
                        for b_ in range(rest + 1 - a_):
                            if row[b_] != 0:
                                new[a_ + b_] += x * row[b_]
                tail = new
            w = [rows[i][m] * tail[rest - m] for m in range(rest + 1)]
            tot = sum(w, fmpq(0))
            m = categorical_q(w, 1 / tot)
            sizes.append(m)
            rest -= m
        K = self.spec.K(frame)
        P = []
        for s, k, m in zip(self.sinks, K, sizes):
            P.append(exact_forest(s.fam, k, m - s.fam.v0 * k) if k else None)
        return frame, P

    # --- the sampler -----------------------------------------------------------
    def sample(self, st=None):
        """(frame, forest profiles) of a uniform object of size n."""
        if st is None:
            st = MultiStats()
        has_exc = bool(self.exc_frames) or self.tmax is not None
        while True:
            st.iterations += 1
            if has_exc and rng.bernoulli(self.eps_E):
                st.exc_entries += 1

                def coin(prec):
                    with ctx.workprec(prec):
                        e = self.eps_E(prec)
                        return (1 - e) * self.const(prec) * self.W_E(prec) / e

                if coin_(coin, "exceptional"):
                    st.exc_samples += 1
                    return self.sample_exceptional(), st
                st.count("exceptional coin")
                continue
            out = self.iteration(st)
            if out is not None:
                return out, st
