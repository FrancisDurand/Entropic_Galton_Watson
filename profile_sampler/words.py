"""Entropic sampling of words with prescribed letter counts.

Implementation of Algorithm 1 of

    O. Bodini, F. Durand, First-order entropic sampling of words with
    prescribed letter counts in linear time, arXiv:2611.30332.

The word is written as a Huffman tree of independent uniform binary words,
one per internal node (Lemma 2.2), and each node word is sampled by one of
three samplers:

* small node (s < T_n = ceil(n^(1/4))): one uniform rank, decoded in the
  combinatorial number system;
* sparse node (a^4 < s^3): insertions with recycling (Algorithm 2): the rank
  of each inserted one among the ones is given back to the source;
* dense node (a^4 >= s^3): MergeShuffle driven by blocks (Algorithms 3, 4):
  the type of a block (its number of ones) is drawn by the Knuth-Yao walk on
  the exact binary expansions of the binomial probabilities, its rank by the
  recycling source, and the rank is decoded by the table of typical blocks
  or by the sparse decoding.

All uniform integers come from recycling sources (Section 3), one per node.
Every random bit is read through ``rng.bits`` and is counted.

Exactness does not depend on the parameters (block entropy B, block length
S, thresholds, table limit); they only affect the number of bits and the
running time.  Differences with the paper, all of them on such parameters:

* B = max(B_MIN, floor(log2 N / 8)).  The paper takes floor(log2 N / 8),
  which is at most 3 for every N < 2^32, so that the up to 2 bits lost by the
  Knuth-Yao walk at each block would dominate; B_MIN = 64 by default.  As
  in the paper, the relative excess of bits per block is at most
  (2 + 2(g+1)2^-g) / B; with B = 64 it is a constant (about 3.2 %), and
  first-order entropy (B -> infinity) only holds from N = 2^512 on.
* The table of typical blocks is built only if it has at most TABLE_LIMIT
  entries (with B >= 64 it never is); otherwise every block goes through the
  sparse decoding, which computes the same word (the table is a device for
  the bit-RAM cost bound of the paper, not for exactness).
* Draw(1) returns 0 without touching the source (the paper's Draw(1) would
  only move fresh bits into the source earlier).
"""
import math
from bisect import bisect_right
from heapq import heappush, heappop

from . import rng

G = 8                    # refill parameter g of the recycling source
B_MIN = 64               # lower bound on the entropy of a block (bits)
TABLE_LIMIT = 1 << 14    # largest table of typical blocks that is built

# test hooks: force the kind of every node ('small', 'sparse', 'dense'),
# force the block entropy B
FORCE_KIND = None
FORCE_B = None


# ---------------------------------------------------------------------------
# recycling source (Section 3)
# ---------------------------------------------------------------------------
class RecyclingSource:
    """Holds (m, u) with u uniform on {0, ..., m-1} given everything visible."""

    __slots__ = ("m", "u")

    def __init__(self):
        self.m = 1
        self.u = 0

    def draw(self, L):
        """Uniform integer of {0, ..., L-1}."""
        if L <= 1:
            return 0
        m, u = self.m, self.u
        thr = L << G
        while True:
            if m < thr:
                # the paper reads one bit at a time while m < 2^g L; the
                # number k of bits read is a function of m, so they are read
                # at once
                k = thr.bit_length() - m.bit_length()
                if (m << k) < thr:
                    k += 1
                m <<= k
                u = (u << k) | rng.bits(k)
            q, r = divmod(m, L)
            qL = m - r
            if u < qL:
                u, x = divmod(u, L)
                self.m, self.u = q, u
                return x
            m, u = r, u - qL

    def absorb(self, j, a):
        """Give back an integer j uniform on {0, ..., a-1}, independent of u."""
        self.m *= a
        self.u = self.u * a + j


def insert(W, x, src):
    """Insert(W, x): p uniform in {0..L}, append x, exchange positions p, L."""
    L = len(W)
    p = src.draw(L + 1)
    W.append(x)
    W[p], W[L] = W[L], W[p]
    return p


# ---------------------------------------------------------------------------
# combinatorial number system
# ---------------------------------------------------------------------------
def unrank(s, t, rho):
    """word(t, rho): the binary word of length s with t ones of rank rho
    (ones at u_1 < ... < u_t with rho = sum C(u_i, i) if t <= s/2,
    complement of word(s - t, rho) otherwise), as a bytearray."""
    a, one = (t, 1) if 2 * t <= s else (s - t, 0)
    w = bytearray([1 - one]) * s
    hi = s
    comb = math.comb
    for i in range(a, 0, -1):
        lo, h = i - 1, hi - 1          # largest u in [i-1, hi-1], C(u, i) <= rho
        while lo < h:
            mid = (lo + h + 1) >> 1
            if comb(mid, i) <= rho:
                lo = mid
            else:
                h = mid - 1
        rho -= comb(lo, i)
        hi = lo
        w[lo] = one
    return w


# ---------------------------------------------------------------------------
# node samplers
# ---------------------------------------------------------------------------
def small_node(s, a, src):
    """Uniform word of W(s - a, a): one rank, decoded."""
    return unrank(s, a, src.draw(math.comb(s, a)))


class _Fenwick:
    __slots__ = ("t", "n")

    def __init__(self, n):
        self.n = n
        self.t = [0] * (n + 1)

    def add(self, i):
        t, n = self.t, self.n
        i += 1
        while i <= n:
            t[i] += 1
            i += i & -i

    def prefix(self, i):
        """Number of ones at positions < i."""
        t = self.t
        s = 0
        while i > 0:
            s += t[i]
            i -= i & -i
        return s


def recycled_insertion(c0, k, src):
    """Algorithm 2: uniform word of W(c0, k), ones inserted one by one; the
    rank of each new one among the ones is absorbed by the source."""
    n = c0 + k
    W = bytearray(n)          # W[0:L] is the current word; zeros beyond
    fen = _Fenwick(n)
    L = c0
    for t in range(k):
        p = src.draw(L + 1)
        # W' = W.1 with positions p and L exchanged
        if p < L and W[p] == 0:
            W[p] = 1
            fen.add(p)
        else:                 # p == L, or W[p] = 1 moves to position L
            W[L] = 1
            fen.add(L)
        L += 1
        j = fen.prefix(p)     # rank of the one at p among the ones of W'
        src.absorb(j, t + 1)
    return W


def h2(x):
    return -x * math.log2(x) - (1 - x) * math.log2(1 - x)


class BlockSampler:
    """Algorithm 4: blocks of S independent letters of law (1 - p, p),
    p = c1 / N, drawn as (type by Knuth-Yao, rank by the source)."""

    def __init__(self, c0, c1, src):
        N = c0 + c1
        self.src = src
        p = c1 / N
        B = FORCE_B if FORCE_B is not None else max(B_MIN, (N.bit_length() - 1) // 8)
        self.B = B
        S = max(1, math.ceil(B / h2(p)))
        self.S = S
        # exact type probabilities q_t = Nt[t] / Z
        self.Z = N ** S
        self.Nt = [math.comb(S, t) * c1 ** t * c0 ** (S - t) for t in range(S + 1)]
        self.levels = [None]                    # levels[d] = L_d
        self.cols = {}                          # i -> [C(u, i) for u < S]
        self.binS = [math.comb(S, t) for t in range(S + 1)]
        # table of the typical blocks (only for p >= delta)
        self.table = None
        delta = 1.0 / (B * math.log2(B)) if B >= 2 else 1.0
        if p >= delta:
            cap = 1 << (4 * B + 4)
            typical = [t for t in range(S + 1) if self.binS[t] <= cap]
            size = sum(self.binS[t] for t in typical)
            if size <= TABLE_LIMIT:
                self.table = {t: [bytes(self._sparse_decode(t, r)) for r in range(self.binS[t])]
                              for t in typical}
        self.n_table = 0
        self.n_sparse = 0

    def level(self, d):
        lv = self.levels
        while len(lv) <= d:
            e = len(lv)
            Z = self.Z
            lv.append([t for t, x in enumerate(self.Nt) if ((x << e) // Z) & 1])
        return lv[d]

    def knuth_yao(self):
        """Type of a block, by the Knuth-Yao walk (fresh bits)."""
        pos = 0
        d = 0
        while True:
            d += 1
            Ld = self.level(d)
            pos = 2 * pos + rng.bits(1)
            if pos < len(Ld):
                return Ld[pos]
            pos -= len(Ld)

    def _col(self, i):
        c = self.cols.get(i)
        if c is None:
            c = self.cols[i] = [math.comb(u, i) for u in range(self.S)]
        return c

    def _sparse_decode(self, A, rho):
        S = self.S
        a, one = (A, 1) if 2 * A <= S else (S - A, 0)
        w = bytearray([1 - one]) * S
        hi = S
        for i in range(a, 0, -1):
            col = self._col(i)
            u = bisect_right(col, rho, i - 1, hi) - 1
            rho -= col[u]
            hi = u
            w[u] = one
        return w

    def block(self):
        A = self.knuth_yao()
        rho = self.src.draw(self.binS[A])
        if self.table is not None:
            row = self.table.get(A)
            if row is not None:
                self.n_table += 1
                return row[rho], A
        self.n_sparse += 1
        return self._sparse_decode(A, rho), A


def dense_merge(c0, c1, src, stats=None):
    """Algorithm 3 with the block sampler of Algorithm 4: uniform word of
    W(c0, c1), c0 >= c1 >= 1."""
    bs = BlockSampler(c0, c1, src)
    S = bs.S
    w = bytearray()
    R0, R1 = c0, c1
    blocks = 0
    while True:
        blk, A = bs.block()
        blocks += 1
        if A <= R1 and S - A <= R0:            # the whole block fits
            w += blk
            R1 -= A
            R0 -= S - A
            continue
        stop = False
        for x in blk:                          # letter by letter until overflow
            if x:
                if R1 == 0:
                    stop = True
                    break
                R1 -= 1
            else:
                if R0 == 0:
                    stop = True
                    break
                R0 -= 1
            w.append(x)
        if stop:
            break
    M = R0 + R1
    for x, R in ((0, R0), (1, R1)):
        for _ in range(R):
            insert(w, x, src)
    if stats is not None:
        stats["dense_blocks"] = stats.get("dense_blocks", 0) + blocks
        stats["dense_insertions"] = stats.get("dense_insertions", 0) + M
        stats["table_blocks"] = stats.get("table_blocks", 0) + bs.n_table
        stats["B"] = max(stats.get("B", 0), bs.B)
    return w


# ---------------------------------------------------------------------------
# Algorithm 1
# ---------------------------------------------------------------------------
def _quarter_root_ceil(n):
    """T_n = ceil(n^(1/4))."""
    t = math.isqrt(math.isqrt(n))
    while t ** 4 < n:
        t += 1
    return t


def node_kind(s, a, Tn):
    if FORCE_KIND is not None:
        return FORCE_KIND
    if s < Tn:
        return "small"
    return "sparse" if a ** 4 < s ** 3 else "dense"


def node_word(s, a, Tn, stats=None):
    """Uniform word of W(s - a, a), 1 <= a <= s/2, with its own source."""
    src = RecyclingSource()
    kind = node_kind(s, a, Tn)
    if stats is not None:
        stats[kind] = stats.get(kind, 0) + 1
    if kind == "small":
        return small_node(s, a, src)
    if kind == "sparse":
        return recycled_insertion(s - a, a, src)
    return dense_merge(s - a, a, src, stats)


def huffman(counts):
    """Huffman tree of the positive counts, deterministic ties.

    Returns the list of internal nodes in creation order, each as
    (s, minority_child, other_child); leaves are ('leaf', letter) and internal
    nodes are ('node', index)."""
    heap = []
    for i, (letter, c) in enumerate(counts):
        heappush(heap, (c, i, ("leaf", letter)))
    nodes = []
    nxt = len(counts)
    while len(heap) > 1:
        c1, _, x = heappop(heap)     # c1 <= c2: x is the minority child m(v)
        c2, _, y = heappop(heap)
        nodes.append((c1 + c2, c1, x, y))
        heappush(heap, (c1 + c2, nxt, ("node", len(nodes) - 1)))
        nxt += 1
    return nodes


def sample_word(counts, stats=None):
    """Uniform word over the letters of ``counts`` (a list of pairs
    (letter, count), counts >= 1) with these counts, as a list of letters."""
    counts = [(x, c) for x, c in counts if c > 0]
    if not counts:
        return []
    if len(counts) == 1:
        x, c = counts[0]
        return [x] * c
    n = sum(c for _, c in counts)
    Tn = _quarter_root_ceil(n)
    nodes = huffman(counts)
    bw = [node_word(s, a, Tn, stats) for s, a, _, _ in nodes]
    leaf = dict(counts)
    seq = [None] * len(nodes)

    def get(ref):
        kind, v = ref
        if kind == "leaf":
            return [v] * leaf[v]
        w = seq[v]
        seq[v] = None
        return w

    for v, (s, a, x, y) in enumerate(nodes):      # assembly (Lemma 2.2)
        nx = iter(get(x)).__next__                # minority child: letter 1
        ny = iter(get(y)).__next__
        seq[v] = [nx() if b else ny() for b in bw[v]]
        bw[v] = None
    return seq[-1]


def log2_multinomial(cs):
    """log2 of the multinomial coefficient (sum cs)! / prod c!."""
    lg = math.lgamma
    return (lg(sum(cs) + 1) - sum(lg(c + 1) for c in cs)) / math.log(2)
