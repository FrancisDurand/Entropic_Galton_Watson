"""Random bits, lazy uniforms and exact elementary decisions.

Every random decision of the sampler has the form "U < x", where U is a
uniform variable on [0, 1) and x is a real number given by a function
``f(prec)`` that returns an Arb ball containing x, computed at precision
``prec``.  U is revealed lazily, through its first k binary digits: it lies
in [a 2^-k, (a+1) 2^-k).  The decision is taken as soon as this interval and
the ball of x are disjoint; otherwise more digits of U are revealed, or x is
recomputed at a higher precision.  The decision is therefore exact: it is the
one that the infinite-precision uniform would take.  The only idealisation
left is the pseudo-random generator that supplies the bits.

Every bit drawn from the generator is counted (``bits_used``).
"""
from fractions import Fraction
import random

from flint import arb, ctx

CHUNK = 32          # digits of a lazy uniform revealed at a time

_rng = random.Random(1)
_bits_used = 0
precision_raises = 0

# starting precision (bits) for the evaluation of thresholds; the sampler
# sets it from the size n (see profile.sample_profile)
WORK_PREC = 128


def seed(s):
    """Reset the generator and the bit counter."""
    global _rng, _bits_used, precision_raises
    _rng = random.Random(s)
    _bits_used = 0
    precision_raises = 0


def bits_used():
    return _bits_used


def bits(b):
    """b fresh random bits, as an integer in [0, 2^b)."""
    global _bits_used
    if b <= 0:
        return 0
    _bits_used += b
    return _rng.getrandbits(b)


def below(bound):
    """Exact uniform integer in [0, bound), by rejection."""
    if bound <= 1:
        return 0
    b = (bound - 1).bit_length()
    while True:
        x = bits(b)
        if x < bound:
            return x


# ---------------------------------------------------------------------------
# exact dyadic numbers <-> balls
# ---------------------------------------------------------------------------
def to_arb(q):
    """Exact ball for an integer or a dyadic Fraction (current precision is
    raised locally so that the conversion is exact)."""
    if isinstance(q, int):
        with ctx.workprec(max(ctx.prec, q.bit_length() + 8)):
            return arb(q)
    num, den = q.numerator, q.denominator
    assert den & (den - 1) == 0, "not a dyadic number"
    with ctx.workprec(max(ctx.prec, num.bit_length() + 8)):
        return arb(num) / arb(den)


def _dyadic_prec(x):
    return max(2 * WORK_PREC, x.mid().bits() + 64)


def upper_dyadic(x):
    """Exact dyadic Fraction >= every point of the ball x."""
    with ctx.workprec(_dyadic_prec(x)):
        m, e = x.upper().man_exp()
    m, e = int(m), int(e)
    return Fraction(m * 2 ** e) if e >= 0 else Fraction(m, 2 ** (-e))


def lower_dyadic(x):
    with ctx.workprec(_dyadic_prec(x)):
        m, e = x.lower().man_exp()
    m, e = int(m), int(e)
    return Fraction(m * 2 ** e) if e >= 0 else Fraction(m, 2 ** (-e))


# ---------------------------------------------------------------------------
# lazy uniforms
# ---------------------------------------------------------------------------
class LazyUniform:
    """U in [a 2^-k, (a+1) 2^-k), digits revealed on demand."""

    __slots__ = ("a", "k")

    def __init__(self):
        self.a = 0
        self.k = 0

    def reveal(self, c=CHUNK):
        self.a = (self.a << c) | bits(c)
        self.k += c

    def bounds(self, prec):
        with ctx.workprec(max(prec, self.k + 16)):
            scale = arb(2) ** (-self.k)
            return arb(self.a) * scale, arb(self.a + 1) * scale

    def less(self, f):
        """Exact decision of U < x, where f(prec) returns a ball containing x."""
        global precision_raises
        prec = WORK_PREC
        x = f(prec)
        if self.k == 0:
            self.reveal()
        while True:
            if x.is_finite():
                lo, hi = self.bounds(prec)
                if hi <= x:          # U < hi <= x   (comparisons are certain)
                    return True
                if lo >= x:          # U >= lo >= x
                    return False
                coarse_u = x.rad() < arb(2) ** (-self.k)
            else:
                coarse_u = False
            if coarse_u:
                self.reveal()
            else:
                prec *= 2
                precision_raises += 1
                x = f(prec)


def bernoulli(f):
    """One-shot Bernoulli variable of parameter x (given by f)."""
    return LazyUniform().less(f)


def geometric(D):
    """G = floor(log(U) / D) for a fresh uniform U and an exact dyadic D < 0
    (a Fraction): P(G >= g) = exp(g D), a geometric variable of ratio e^D."""
    U = LazyUniform()
    U.reveal()
    prec = WORK_PREC
    while True:
        if U.a == 0:            # need U > 0
            U.reveal()
            continue
        with ctx.workprec(prec):
            lo, hi = U.bounds(prec)
            d = to_arb(D)
            y1 = hi.log() / d        # log(U)/D is decreasing in U
            y2 = lo.log() / d
            y = y1.union(y2).floor()
            g = y.unique_fmpz()
        if g is not None:
            return max(int(g), 0)
        U.reveal()
        prec += CHUNK
