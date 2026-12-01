"""Specifications with several critical components.

CombTernary: a subcritical top above two nonlinear sinks critical at the
same radius.

    R = Z A  +  Z T  +  Z R A T          (top, subcritical)
    A = Z A^2 + Z B,   B = Z + Z A B     (sink 1: the comb system)
    T = Z + Z T^3                        (sink 2: ternary trees)

Letters (preorder words): q: R -> Z R A T, r: R -> Z A, s: R -> Z T;
a: A -> Z A A, b: A -> Z B, c: B -> Z, d: B -> Z A B;
x: T -> Z T T T, y: T -> Z.

The dependency graph has three strongly connected components: {R} (linear,
subcritical), {A, B} and {T} (nonlinear sinks).  Both sinks have the
dominant singularity rho = 2^(2/3)/3 = 0.52913..., with values
tau_A = A(rho) = 2^(-2/3) and tau_T = T(rho) = 2^(-1/3); their Jacobian
blocks have spectral radius 1 there.  The top is subcritical:
rho tau_A tau_T = 2^(-1/3)/3 = 0.2646 < 1.  So Hypothesis "Parallel sinks"
holds with r = 2 sinks and no top component: the size of a large object
goes into one of the two forests, the other one being small.

A frame (the part above the sink anchors) is a chain of k nodes q ended by
r or s: it has t = k + 1 atoms, K_A = k + [end r] anchors of type A and
K_T = k + [end s] anchors of type T.  Its weight is
w = rho^(k+1) tau_A^K_A tau_T^K_T = rho q^k tau_end, q = rho tau_A tau_T.
"""
from flint import arb, ctx

from .family import CombFamily, TernaryFamily, Grammar


class CombTernary(Grammar):
    name = "comb-ternary"
    root = "R"
    letters = {"q": ("R", 1, ["R", "A", "T"]), "r": ("R", 1, ["A"]),
               "s": ("R", 1, ["T"]),
               "a": ("A", 1, ["A", "A"]), "b": ("A", 1, ["B"]),
               "c": ("B", 1, []), "d": ("B", 1, ["A", "B"]),
               "x": ("T", 1, ["T", "T", "T"]), "y": ("T", 1, [])}
    vbar0 = 2                     # max of the v0 of the sinks (comb: 2, ternary: 1)

    def __init__(self):
        self.sinks = [CombFamily(), TernaryFamily()]

    # --- constants --------------------------------------------------------------
    @staticmethod
    def consts(prec):
        with ctx.workprec(prec):
            c2 = arb(2).root(3)                    # 2^(1/3)
            rho = c2 * c2 / 3
            tA = 1 / (c2 * c2)
            tT = 1 / c2
            return rho, tA, tT, rho * tA * tT

    # --- frames: (k, e), e = 0 (ends with r: A anchor), 1 (ends with s) -----
    @staticmethod
    def t(frame):
        return frame[0] + 1

    @staticmethod
    def K(frame):
        k, e = frame
        return (k + (e == 0), k + (e == 1))

    def w(self, frame, prec):
        k, e = frame
        with ctx.workprec(prec):
            rho, tA, tT, q = self.consts(prec)
            return rho * q ** k * (tA if e == 0 else tT)

    def Z(self, prec):
        """sum over (frame, anchor) of w = rho (tau_A + tau_T) (1+q)/(1-q)^2."""
        with ctx.workprec(prec):
            rho, tA, tT, q = self.consts(prec)
            return rho * (tA + tT) * (1 + q) / (1 - q) ** 2

    def sample_pointed(self):
        """(frame, family of the marked anchor), with probability w / Z for
        each (frame, anchor): k with P(k) = (2k+1) q^k (1-q)^2/(1+q), the end
        with probability proportional to tau_end, a uniform anchor."""
        from . import rng

        def F(j):                                  # P(k <= j)
            def f(prec):
                with ctx.workprec(prec):
                    rho, tA, tT, q = self.consts(prec)
                    tail = q ** (j + 1) * ((2 * j + 3) * (1 - q) + 2 * q) / (1 + q)
                    return 1 - tail
            return f

        U = rng.LazyUniform()
        k = 0
        while not U.less(F(k)):
            k += 1

        def pA(prec):
            with ctx.workprec(prec):
                rho, tA, tT, q = self.consts(prec)
                return tA / (tA + tT)

        e = 0 if rng.bernoulli(pA) else 1
        KA, KT = self.K((k, e))
        i = 0 if rng.below(KA + KT) < KA else 1
        return (k, e), i

    # --- exceptional frames --------------------------------------------------------
    def _kE(self, tmax, Kmax):
        """Smallest k such that (k, e) is exceptional (t > tmax or K > Kmax);
        K = 2k + 1 for both ends."""
        k = 0
        while k + 1 <= tmax and 2 * k + 1 <= Kmax:
            k += 1
        return k

    def exceptional_frames(self, n, tmax, Kmax):
        kE = self._kE(tmax, Kmax)
        return [(k, e) for k in range(kE, n) for e in (0, 1)]

    def Wbar_E(self, prec, tmax, Kmax):
        """Total frame weight of the exceptional frames (>= W_E, since the
        forest weights are probabilities)."""
        kE = self._kE(tmax, Kmax)
        with ctx.workprec(prec):
            rho, tA, tT, q = self.consts(prec)
            return rho * (tA + tT) * q ** kE / (1 - q)

    # --- reconstruction --------------------------------------------------------------
    @staticmethod
    def assemble(frame, forests):
        """Preorder word: q^k, the end letter, the end anchor's tree, then for
        the nodes q from the deepest to the root: its A tree, its T tree."""
        k, e = frame
        A, T = iter(forests[0]), iter(forests[1])
        out = ["q" * k, "r" if e == 0 else "s", next(A) if e == 0 else next(T)]
        for _ in range(k):
            out.append(next(A))
            out.append(next(T))
        return "".join(out)


SPECS = {"comb-ternary": CombTernary}
