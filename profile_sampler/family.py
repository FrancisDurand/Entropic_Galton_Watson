"""Families: a critical component cut at an anchor type, seen through its pieces.

A family provides everything the sampler needs (Section 3 of the paper):

- the steps of the pieces, indexed by an integer type t >= 0 (non-steepest
  steps) and t = -1 (the steepest step), with their number of atoms v(t),
  their height h(t) = (number of anchor leaves) - 1 and their diagonal
  coordinate ut(t) = v(t) + v0 h(t) >= 1 (ut(-1) = 0);
- g = gcd of the diagonal coordinates, and the coordinate f(t) = ut(t)/g
  used by Unveil;
- the untilted step probabilities p(t), the tilted law p(t) cosh(x ut(t))/M
  for an exact dyadic tilt x, its normaliser M, and the conditional
  probabilities P(type = t | type >= t) used by Batch, all as Arb balls at
  any precision (so that every random decision is exact);
- the word of each piece, cut at its anchor leaves, for the filling phase,
  and the grammar, to check the output and to enumerate small objects.

The two families below both consist of a "binary" piece and of "combs" whose
weights are geometric in their number of teeth; this gives closed forms for
M and for the tails of the tilted law.  Another family is added by writing a
subclass of Family with the same methods.
"""
import math
from fractions import Fraction
from functools import lru_cache

from flint import arb, ctx, fmpq, fmpq_series


class Grammar:
    """A specification given by its letters: letter -> (type, atoms,
    [children types, in order]); used to check outputs and to enumerate
    the small objects."""
    root = "A"
    letters = {}

    def check_word(self, w):
        """Return the size of the object of preorder word w, or -1."""
        stack, size = [self.root], 0
        for x in w:
            if not stack or x not in self.letters:
                return -1
            typ, atoms, children = self.letters[x]
            if stack.pop() != typ:
                return -1
            size += atoms
            stack.extend(reversed(children))
        return size if not stack else -1

    def all_words(self, n):
        """All preorder words of objects of size n (small n, for tests)."""
        return _words(self, self.root, n)


class Family(Grammar):
    name = "abstract"
    root = "A"          # root type of the grammar (= the anchor type here)
    v0 = 1              # atoms of the steepest piece
    g = 1               # gcd of the diagonal coordinates
    x_max = 0.2         # largest tilt used
    letters = {}        # letter -> (type, atoms, [children types, in order])

    # --- steps -------------------------------------------------------------
    def f(self, t):
        return self.ut(t) // self.g

    def ut(self, t):
        return self.v(t) + self.v0 * self.h(t)

    def holes(self, t):
        return self.h(t) + 1

    def admissible(self, n):
        return n >= self.v0 and (n - self.v0) % self.g == 0

    # --- tilt ----------------------------------------------------------------
    def set_tilt(self, x):
        assert isinstance(x, Fraction)
        self.x = x

    def tilt(self, prec):
        with ctx.workprec(prec):
            return arb(self.x.numerator) / arb(self.x.denominator)

    def logM(self, prec):
        with ctx.workprec(prec):
            return self.M(prec).log()

    def log_pstar(self, prec):
        with ctx.workprec(prec):
            return self.p(-1, prec).log()

    def log_pne(self, prec):
        with ctx.workprec(prec):
            return (1 - self.p(-1, prec)).log()

    def logcosh(self, t, prec):
        with ctx.workprec(prec):
            return (self.tilt(prec) * self.ut(t)).cosh().log()

    def logM_at(self, x, prec):
        """log M(x) for an arbitrary tilt x (an Arb ball)."""
        with ctx.workprec(prec):
            return self.M_at(x, prec).log()

    def M(self, prec):
        return self.M_at(self.tilt(prec), prec)

    def D0(self, eps):
        """Smallest diagonal target docked by Unveil: D0 >= 3 and
        eps / sqrt(D0) <= x_max (Section 5 of the paper)."""
        return max(3, math.ceil(eps * eps / (self.x_max * self.x_max)))

    # --- exact series of a tree, by its diagonal sum ----------------------------
    # phi(y) = sum_j P(a critical tree has diagonal sum j) y^j satisfies
    # phi = sum_u p_u y^ut(u) phi^holes(u).  Only for families whose step
    # probabilities are rational (method p_q); the coefficients are then
    # exact rationals (python-flint fmpq_series).
    def phi_series(self, N):
        """Coefficients [y^j] phi, j <= N, as exact rationals."""
        cache = self.__dict__.setdefault("_phi_cache", {})
        best = max((M for M in cache if M >= N), default=None)
        if best is not None:
            return cache[best][:N + 1]
        old = ctx.cap
        ctx.cap = N + 1
        try:
            y = fmpq_series([0, 1])
            phi = fmpq_series([self.p_q(-1)])
            for _ in range(N + 1):          # one more exact coefficient per round
                phi = self.phi_rhs(phi, y)
            co = list(phi.coeffs())
        finally:
            ctx.cap = old
        co += [fmpq(0)] * (N + 1 - len(co))
        cache[N] = co
        return co

    def power_series(self, K, N):
        """Coefficients [y^j] phi^K, j <= N (exact rationals)."""
        cache = self.__dict__.setdefault("_pow_cache", {})
        co = cache.get(K)
        if co is None or len(co) <= N:
            if len(cache) > 2000:
                cache.clear()
            M = max(N, 2 * len(co) if co else N)       # grow geometrically
            old = ctx.cap
            ctx.cap = M + 1
            try:
                phi = fmpq_series(self.phi_series(M))
                co = list((phi ** K).coeffs()) if K > 0 else [fmpq(1)]
            finally:
                ctx.cap = old
            co = co + [fmpq(0)] * (M + 1 - len(co))
            cache[K] = co
        return co[:N + 1]

    def types_upto(self, N):
        """Non-steepest types t with ut(t) <= N."""
        out = []
        t = 0
        while True:
            if self.ut(t) <= N:
                out.append(t)
            elif t >= 1:
                break
            t += 1
            if t > N + 1:
                break
        return out


@lru_cache(None)
def _words(fam, typ, n):
    out = []
    for x, (t, atoms, children) in fam.letters.items():
        if t != typ or atoms > n:
            continue
        out += [x + rest for rest in _seq(fam, tuple(children), n - atoms)]
    return tuple(out)


@lru_cache(None)
def _seq(fam, types, n):
    if not types:
        return ("",) if n == 0 else ()
    out = []
    for m in range(n + 1):
        for w1 in _words(fam, types[0], m):
            for w2 in _seq(fam, types[1:], n - m):
                out.append(w1 + w2)
    return tuple(out)


class GeometricCombFamily(Family):
    """A binary piece (type 0) and combs with j teeth (type j >= 1, steepest
    comb: type -1), where the tilted weight of comb j is
    p(j) cosh(x ut(j)) = c (a^j + b^j),  a = r e^{s x},  b = r e^{-s x}.
    Subclasses define params(prec) -> (p_bin, ut_bin, c, r, s, p_star)."""

    def _ab(self, prec, x=None):
        p_bin, ut_bin, c, r, s, p_star = self.params(prec)
        if x is None:
            x = self.tilt(prec)
        return r * (s * x).exp(), r * (-s * x).exp()

    def M_at(self, x, prec):
        with ctx.workprec(prec):
            p_bin, ut_bin, c, r, s, p_star = self.params(prec)
            a, b = self._ab(prec, x)
            return (p_bin * (ut_bin * x).cosh()
                    + c * (a / (1 - a) + b / (1 - b)))

    def cond_prob(self, t, prec):
        """P(type = t | type >= t) under the tilted law (binary first)."""
        key = (t, prec, self.x)
        cache = self.__dict__.setdefault("_cp_cache", {})
        v = cache.get(key)
        if v is None:
            if len(cache) > 100000:
                cache.clear()
            v = cache[key] = self._cond_prob(t, prec)
        return v

    def _cond_prob(self, t, prec):
        with ctx.workprec(prec):
            p_bin, ut_bin, c, r, s, p_star = self.params(prec)
            if t == 0:
                return p_bin * (ut_bin * self.tilt(prec)).cosh() / self.M(prec)
            a, b = self._ab(prec)
            aj, bj = a ** t, b ** t
            return (aj + bj) / (aj / (1 - a) + bj / (1 - b))

    def p(self, t, prec):
        """Untilted step probability (t = -1: steepest)."""
        with ctx.workprec(prec):
            p_bin, ut_bin, c, r, s, p_star = self.params(prec)
            if t < 0:
                return p_star
            if t == 0:
                return p_bin
            return 2 * c * r ** t

    def mean_atoms(self, prec=53):
        """E[v] under the untilted law (exact ball): an object of size n has
        about n / E[v] pieces.  Uses v(j) = j + comb_offset for the combs."""
        with ctx.workprec(prec):
            p_bin, ut_bin, c, r, s, p_star = self.params(prec)
            beta = self.comb_offset
            combs = 2 * c * (r / (1 - r) ** 2 + beta * r / (1 - r))
            return self.v0 * p_star + self.v(0) * p_bin + combs


    def p_q(self, t):
        """Exact rational step probability (only if rational_params exists)."""
        p_bin, ut_bin, c, r, s, p_star = self.rational_params()
        if t < 0:
            return p_star
        if t == 0:
            return p_bin
        return 2 * c * r ** t

    def phi_rhs(self, phi, y):
        """sum_u p_u y^ut(u) phi^holes(u) for fmpq series (comb j has
        ut = alpha j + beta and holes = gamma j + delta)."""
        p_bin, ut_bin, c, r, s, p_star = self.rational_params()
        al, be, ga, de = self.comb_shape
        z = r * y ** al * phi ** ga
        return (p_star + p_bin * y ** ut_bin * phi ** self.holes(0)
                + 2 * c * y ** be * phi ** de * z / (1 - z))


class CombFamily(GeometricCombFamily):
    """A = Z A^2 + Z B,  B = Z + Z A B   (letters a, b, c, d).

    Cut at A, a piece is a binary node "a##" (step (1, 1)) or a comb
    "b (d#)^j c" with j teeth (step (j+2, j-1)); the steepest step is the
    comb "bc".  rho = 4^(1/3)/3, tau = 1/(3 rho): p(binary) = 1/3,
    p(comb j) = (4/9) 3^-j, p(steepest) = 4/9.  Diagonal coordinates are
    multiples of 3, so the admissible sizes are n = 2 (mod 3)."""

    name = "comb"
    v0, g = 2, 3
    letters = {"a": ("A", 1, ["A", "A"]), "b": ("A", 1, ["B"]),
               "c": ("B", 1, []), "d": ("B", 1, ["A", "B"])}
    log2_inv_rho = math.log2(3 / 4 ** (1 / 3))
    comb_offset = 2          # comb j has j + 2 atoms

    comb_shape = (3, 0, 1, 0)   # comb j: ut = 3j, holes = j

    def params(self, prec):
        with ctx.workprec(prec):
            return (arb(1) / 3, 3, arb(2) / 9, arb(1) / 3, 3, arb(4) / 9)

    def rational_params(self):
        return (fmpq(1, 3), 3, fmpq(2, 9), fmpq(1, 3), 3, fmpq(4, 9))

    def v(self, t):
        return 2 if t < 0 else (1 if t == 0 else t + 2)

    def h(self, t):
        return -1 if t < 0 else (1 if t == 0 else t - 1)

    def segments(self, t):
        if t < 0:
            return ["bc"]
        if t == 0:
            return ["a", "", ""]
        return ["bd"] + ["d"] * (t - 1) + ["c"]

    def piece_name(self, t):
        return "comb j=0" if t < 0 else ("binary" if t == 0 else f"comb j={t}")


class RunningExample(GeometricCombFamily):
    """The running example of the paper:  A = Z B + Z A^2,  B = 1 + Z B
    (letters a: A -> Z A A, b: A -> Z B, c: B -> 1, d: B -> Z B).

    Cut at A, a piece is a binary node "a##" (step (1, 1)) or "b d^j c"
    (step (1+j, -1)); the steepest step is "bc".
    rho = (sqrt(17) - 1)/8, tau = 1/(2 rho): p(binary) = 1/2,
    p(j) = 2 rho^(2+j), p(steepest) = 2 rho^2.  Every n >= 1 is admissible."""

    name = "running"
    v0, g = 1, 1
    letters = {"a": ("A", 1, ["A", "A"]), "b": ("A", 1, ["B"]),
               "c": ("B", 0, []), "d": ("B", 1, ["B"])}
    log2_inv_rho = math.log2(8 / (math.sqrt(17) - 1))
    comb_offset = 1          # b d^j c has j + 1 atoms

    def params(self, prec):
        with ctx.workprec(prec):
            rho = (arb(17).sqrt() - 1) / 8
            return (arb(1) / 2, 2, rho * rho, rho, 1, 2 * rho * rho)

    def v(self, t):
        return 1 if t < 0 else (1 if t == 0 else t + 1)

    def h(self, t):
        return 1 if t == 0 else -1

    def segments(self, t):
        if t == 0:
            return ["a", "", ""]
        return ["b" + "d" * max(t, 0) + "c"]

    def piece_name(self, t):
        return "bc" if t < 0 else ("binary" if t == 0 else f"b d^{t} c")


class TernaryFamily(Family):
    """Ternary trees  T = Z + Z T^3  (letters x: T -> Z T T T, y: T -> Z),
    cut at T: an internal node (type 0, step (1, 2)) or a leaf (steepest
    step (1, -1)).  rho = 2^(2/3)/3, tau = 2^(-1/3): p(internal) = 1/3,
    p(leaf) = 2/3.  The diagonal coordinate of an internal node is 3, so a
    forest with K trees and diagonal sum D has exactly D/3 internal nodes:
    its profile is determined by its size.  (Same rho as the comb family.)"""

    name = "ternary"
    root = "T"
    n_types = 1         # a single non-steepest type
    v0, g = 1, 3
    x_max = 1.0
    letters = {"x": ("T", 1, ["T", "T", "T"]), "y": ("T", 1, [])}
    log2_inv_rho = math.log2(3 / 4 ** (1 / 3))

    def v(self, t):
        return 1

    def h(self, t):
        return 2 if t == 0 else -1

    def types_upto(self, N):
        return [0] if N >= 3 else []

    def p_q(self, t):
        return fmpq(2, 3) if t < 0 else fmpq(1, 3)

    def p(self, t, prec):
        with ctx.workprec(prec):
            return arb(2) / 3 if t < 0 else arb(1) / 3

    def M_at(self, x, prec):
        with ctx.workprec(prec):
            return (3 * x).cosh() / 3

    def cond_prob(self, t, prec):
        with ctx.workprec(prec):
            return arb(1)

    def phi_rhs(self, phi, y):
        return fmpq(2, 3) + fmpq(1, 3) * y ** 3 * phi ** 3

    def mean_atoms(self, prec=53):
        with ctx.workprec(prec):
            return arb(1)

    def segments(self, t):
        return ["y"] if t < 0 else ["x", "", "", ""]

    def piece_name(self, t):
        return "leaf" if t < 0 else "internal"


FAMILIES = {"comb": CombFamily, "running": RunningExample}


def get_family(name):
    return FAMILIES[name]()
