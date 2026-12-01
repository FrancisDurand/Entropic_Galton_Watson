"""The filling phase, Fill(P, 1) (Section 3 of the paper):

1. a uniform arrangement of the pieces of the profile;
2. the cyclic shift that makes it an excursion (cyclic lemma): start right
   after the first minimum of the partial heights;
3. Lukasiewicz decoding: graft each piece on the leftmost free anchor leaf,
   which writes the preorder word of the object.

Step 1 uses, by default, the first-order entropic sampler of words with
prescribed letter counts of Bodini and Durand (arXiv:2611.30332, module
``words``): it reads (1 + O(1/log n)) log2 |Arr(P)| bits on average.  The
Fisher-Yates shuffle (``method="fisher-yates"``), exact but not entropic
(about |P| log2 |P| bits), is kept for comparison.
"""
import math
import time
from array import array

from . import rng, words


def shuffle_codes(P):
    """The pieces of P as an array of type codes, in uniform random order."""
    codes = array("l")
    for t, ct in P.items():
        codes.extend(array("l", [t]) * ct)
    below = rng.below
    for i in range(len(codes) - 1, 0, -1):      # Fisher-Yates
        j = below(i + 1)
        codes[i], codes[j] = codes[j], codes[i]
    return codes


def entropic_codes(P, stats=None):
    """The pieces of P in uniform random order, by the entropic word sampler."""
    return array("l", words.sample_word(list(P.items()), stats))


def rotate_to_excursion(fam, codes):
    """Cyclic shift starting right after the first minimum of the heights."""
    S, Smin, imin = 0, 1, 0
    h = {}
    for i, t in enumerate(codes):
        ht = h.get(t)
        if ht is None:
            ht = h[t] = fam.h(t)
        S += ht
        if S < Smin:
            Smin, imin = S, i + 1
    if S != -1:
        raise RuntimeError(f"total height {S} != -1")
    return codes[imin:] + codes[:imin]


def decode(fam, codes):
    """Lukasiewicz decoding into the preorder word."""
    segs = {}
    out = []
    it = iter(codes)
    first = next(it)
    stack = [(first, 0)]
    while stack:
        t, s = stack.pop()
        sg = segs.get(t)
        if sg is None:
            sg = segs[t] = fam.segments(t)
        out.append(sg[s])
        if s < len(sg) - 1:                 # an anchor leaf: graft the next piece
            stack.append((t, s + 1))
            stack.append((next(it), 0))
    if next(it, None) is not None:
        raise RuntimeError("decoding did not use every piece")
    return "".join(out)


def log2_arrangements(P):
    """log2 |Arr(P)|: the entropy of the arrangement (lower bound on the
    expected number of bits of any exact sampler of it)."""
    lg = math.lgamma
    return (lg(P.pieces() + 1) - sum(lg(ct + 1) for _, ct in P.items())) / math.log(2)


def fill(fam, P, stats=None, method="entropic"):
    """Preorder word of a uniform object with profile P."""
    t0 = time.perf_counter()
    if method == "entropic":
        ws = {} if stats is not None else None
        codes = entropic_codes(P, ws)
        if stats is not None:
            stats["words"] = ws
    elif method == "fisher-yates":
        codes = shuffle_codes(P)
    else:
        raise ValueError(method)
    t1 = time.perf_counter()
    codes = rotate_to_excursion(fam, codes)
    t2 = time.perf_counter()
    w = decode(fam, codes)
    t3 = time.perf_counter()
    if stats is not None:
        stats.update(t_shuffle=t1 - t0, t_cyc=t2 - t1, t_decode=t3 - t2,
                     pieces=len(codes))
    return w


# ---------------------------------------------------------------------------
# forests with K >= 1 roots (several critical components)
# ---------------------------------------------------------------------------
def rotate_forest(fam, codes, K):
    """A uniform choice among the K cyclic shifts of codes that are forest
    words (cyclic lemma): the shifts starting right after the first hitting
    times of the levels m, m+1, ..., m+K-1, where m is the minimum of the
    partial heights (heights go down by at most 1)."""
    S, first = 0, {}
    h = {}
    for i, t in enumerate(codes):
        ht = h.get(t)
        if ht is None:
            ht = h[t] = fam.h(t)
        S += ht
        if S < 0 and S not in first:
            first[S] = i + 1
    if S != -K:
        raise RuntimeError(f"total height {S} != {-K}")
    m = min(first)
    i = first[m + rng.below(K)] % len(codes)
    return codes[i:] + codes[:i]


def decode_forest(fam, codes, K):
    """Lukasiewicz decoding of a forest word into K preorder words."""
    segs = {}
    it = iter(codes)
    trees = []
    for _ in range(K):
        out = []
        stack = [(next(it), 0)]
        while stack:
            t, s = stack.pop()
            sg = segs.get(t)
            if sg is None:
                sg = segs[t] = fam.segments(t)
            out.append(sg[s])
            if s < len(sg) - 1:
                stack.append((t, s + 1))
                stack.append((next(it), 0))
        trees.append("".join(out))
    if next(it, None) is not None:
        raise RuntimeError("decoding did not use every piece")
    return trees


def fill_forest(fam, P, K, method="entropic"):
    """K preorder words: K critical trees with profile P, in uniform order."""
    if K == 0:
        return []
    if method == "entropic":
        codes = entropic_codes(P)
    else:
        codes = shuffle_codes(P)
    return decode_forest(fam, rotate_forest(fam, codes, K), K)


def fill_compressed(spec, frame, profiles, method="entropic"):
    """Preorder word of the object with this frame and these forest profiles."""
    K = spec.K(frame)
    forests = [fill_forest(f, P, k, method) if k else []
               for f, P, k in zip(spec.sinks, profiles, K)]
    return spec.assemble(frame, forests)
