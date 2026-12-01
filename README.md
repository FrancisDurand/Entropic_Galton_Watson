# Profile sampler (Python)

Companion code of the paper *Entropic sampling of exact-size context-free
trees in linear time* (O. Bodini, F. Durand). It implements the sampler of the
paper for a specification with **one critical component containing the root
type** (Section 5, Theorem "One critical component"), and, for
**several critical components** in the regime of parallel nonlinear sinks,
the iteration "mark, dock, unpoint" (Sections 6 and 7, see below). It is a proof of
concept, written to show that the algorithm can be implemented and to measure
its two phases. It is not optimised. It was written with AI assistance (see
"AI assistance" below).

- **Profile phase.** Batch, Split, Unveil with interpolated splits
  (Section 4) and the docking of one tree, with Sportiello's diagonal reduction
  and anticipated acceptance (Section 5). All the rejections happen here, on
  profiles.
- **Filling phase.** A uniform arrangement of the pieces, the cyclic shift,
  and the Łukasiewicz decoding into the preorder word (Section 3). The
  arrangement is drawn by the first-order entropic sampler of words with
  prescribed letter counts of O. Bodini and F. Durand (arXiv:2611.30332).

## Exactness

The output has **exactly** the uniform law on the objects of size n. The only
idealisation is the pseudo-random generator that supplies the bits (Python's
Mersenne Twister, through `random.getrandbits`).

- **Lazy uniforms** (`rng.py`). Every random decision has the form "U < x".
  Here U is a uniform variable revealed 32 binary digits at a time. The real
  number x is computed as a ball (an interval guaranteed to contain x) with
  Arb, through `python-flint`, at any requested precision. The decision is
  taken only when the interval of U and the ball of x are disjoint. Otherwise
  more digits are revealed, or x is recomputed at a higher precision.
- **Poisson, binomial, hypergeometric** (`laws.py`). Rejection from a
  log-concave envelope whose parameters are exact dyadic numbers, chosen as
  certified upper bounds. The proposal and the acceptance probability are
  therefore exact reals, decided lazily.
- **Exact tilt, certified κ** (`profile.py`). The tilt x = min(ε/√D, 0.2) is
  an exact dyadic number. The constant κ that makes the acceptance rate at
  most 1 is certified by a branch-and-bound over intervals of k, using the
  bound of Lemma "Bound on the acceptance factor".
- **Running-time rules are free.** Batch sizes and split positions only
  affect efficiency (exactness theorem of unveiling), so they are computed in
  floating point.

## Entropic filling phase

`words.py` implements Algorithm 1 of *First-order entropic sampling of words
with prescribed letter counts in linear time* (arXiv:2611.30332):

- the word is written as a Huffman tree of independent uniform binary words,
  one per internal node;
- **small nodes** (length s < ⌈n^{1/4}⌉): one uniform rank, decoded in the
  combinatorial number system;
- **sparse nodes** (a⁴ < s³ ones): insertions at uniform positions, the rank
  of each inserted one among the ones being given back to the source
  (Algorithm 2);
- **dense nodes**: MergeShuffle driven by blocks (Algorithms 3, 4). The type
  of a block is drawn by the Knuth–Yao walk on the exact binary expansions of
  the binomial probabilities, its rank by the recycling source. The rank is
  decoded by the table of typical blocks, or by the sparse decoding;
- every uniform integer comes from a **recycling source** (one per node),
  which keeps the unused part of its draws and absorbs the ranks given back.

Exactness does not depend on the parameters. Two of them differ from the
paper, for practical sizes:

- The block entropy is B = max(64, ⌊log₂N/8⌋). The paper's ⌊log₂N/8⌋ is
  at most 3 for N < 2³², and the up to 2 bits that the Knuth–Yao walk wastes
  per block would then dominate. With B = 64 the excess per block is bounded
  by a constant (at most (2 + 2(g+1)2^{−g})/B ≈ 3.2 %). The bound
  1 + O(1/log n) of the paper only holds from N = 2⁵¹² on.
- The table of typical blocks is only built when it has at most 2¹⁴ entries
  (never, with B = 64). Otherwise the sparse decoding is used, which computes
  the same word. The table is a device for the bit-RAM cost bound of the
  paper. It plays no role in exactness, and it is irrelevant to Python's
  running time.

Measured (comb family, mean of 3 runs at a fixed profile): the filling phase
reads about 1.05 log₂|Arr(P)| bits at n = 10⁶ and 1.03 log₂|Arr(P)| at
n = 10⁷. Fisher–Yates reads about 14 log₂|Arr(P)| bits, in about the same
time. Most of the remaining excess comes from the final insertions of
MergeShuffle and the Knuth–Yao walks. The Fisher–Yates shuffle is still
available (`--fill fisher-yates`, `fill(..., method="fisher-yates")`).

The word sampler can be used on its own:

    from profile_sampler import sample_word
    sample_word([("a", 4000), ("b", 2000), ("c", 7)])     # list of letters

## Families

| name | specification | admissible n |
|---|---|---|
| `comb` | A = Z A² + Z B, B = Z + Z A B | n ≡ 2 (mod 3), n ≥ 2 |
| `running` | A = Z B + Z A², B = 1 + Z B (running example of the paper) | n ≥ 1 |
| `ternary` | T = Z + Z T³ (used as a sink of `comb-ternary`, below) | n ≡ 1 (mod 3) |

Cut at A, the first two families consist of a binary piece and of combs whose
weights are geometric in their number of teeth. This gives closed forms for
the tilted normaliser M and for the tails of the tilted law (`family.py`). The
ternary family has a single piece besides the steepest one, so the profile of
a ternary forest is determined by its size. Another family is added by
subclassing `Family`. (`comb` and `running` can be sampled on their own with
the commands below; `ternary` is only used within `comb-ternary`.)

## Several critical components: parallel sinks

`multi.py` implements the iteration *Mark, dock, unpoint* of the paper
(Theorem "Mark, dock, unpoint"), in the regime of Section "Marking sink
anchors" **without top component** (Hypothesis "Parallel sinks", ϑ = 0):

1. draw the frame (everything above the sink anchors) with a marked
   anchor, by a pointed Boltzmann sampler;
2. draw the forest of every other sink family with `FreeForest` (one shot,
   factor 1/C, size cap n), or flip a padding coin 1/C if it has no anchor;
3. dock the forest of the marked family on the remaining size with
   `DockForest(K, m)` (Unveil on the cosh-tilted law, acceptance factor
   R_K / B(K, D));
4. accept with probability c₀ / S(σ), S being the mark weight;

with the exceptional branch of Lemma "Exceptional branch" for the frames
with t > t_max or K > K_max. The small targets (D < D₀ in docking,
D < D_K in FreeForest) and the exceptional branch are sampled exactly, from
exact rational tables of the tree series (python-flint `fmpq_series`).

**Certified constants.** B(K, D) = K c⁻¹ D^{-3/2} needs one constant c per
family, valid for all D₀ ≤ D ≤ n. `certify_c` obtains it by an interval
branch-and-bound over boxes of (k, D), from the profile bound of
Lemma "Bound on the acceptance factor" (Jensen, maximal negative binomial
mass). It takes a few hundredths of a second. C, c₀ and the exceptional
probability ε_E are then explicit.

**Parameters that differ from the paper.** None affects exactness. They are
only explicit factors, checked to keep every coin ≤ 1.

- FreeForest takes its small branch with probability α ≈ 1/(1+A) (the
  paper: ½), and uses the cut-off D_K = max(D₀, 16K²) (the paper's L = 1/16).
  This gives C ≈ 5 instead of about 34 for the example below.
- c₀ is a general lower bound valid for every n (Hölder's inequality over
  the families), slightly sharper than the paper's.
- The default exceptional region is {t > n/8 or K > n/(8 v̄₀)}
  (`--exc paper` gives {t > n/2 or K > n/(4 v̄₀)}, `--exc none` an empty one,
  with an n-independent c₀: for tests at small n only).
- Each family has its own ε (and so its own D₀ and c).

**Restrictions.** The specification must have no top component, and the
sink families must have rational step probabilities (for the exact tables).

### The example `comb-ternary`

    R = Z A + Z T + Z R A T        (top: subcritical)
    A = Z A² + Z B,  B = Z + Z A B  (sink 1: the comb system)
    T = Z + Z T³                    (sink 2: ternary trees)

Three strongly connected components: {R} (linear, subcritical), {A, B} and
{T} (nonlinear sinks). Both sinks are critical at the same radius
ρ = 2^{2/3}/3 ≈ 0.5291 (their Jacobian blocks have spectral radius 1 there),
with τ_A = A(ρ) = 2^{-2/3} and τ_T = T(ρ) = 2^{-1/3}. The top is
subcritical: ρ τ_A τ_T = 2^{-1/3}/3 ≈ 0.265 < 1. An object is a chain of
k + 1 R-nodes carrying k + [end = A] comb trees and k + [end = T] ternary
trees, and its size goes into one of the two forests. The step laws are
rational (comb: 1/3 for the binary node, (4/9) 3^{-j} for the comb with j
teeth; ternary: 1/3 and 2/3), and the two families are cut differently
(v₀ = 2 and 1, infinitely many steps and a single one). Every n ≥ 2 except
n = 4 is the size of some object.

**Tests and measurements.** Chi-square tests against all the objects of
size n pass (p-values from 0.04 to 0.998 over 32 runs at n = 9, 12, 14, 15,
including 16 independent seeds whose p-values pass a uniformity test, KS
p = 0.89). They cover the
iteration alone, the exceptional branch (both regions), every docking
through Unveil (stress mode) and FreeForest through Unveil (Λ = 1). No coin
was ever above 1. Up to n = 10⁵, the number of iterations per object does
not grow with n. It is very variable (from 1 to a few thousand, a few
hundred on average), and the profile phase takes from 1 ms to a few
seconds. As expected, one forest carries almost all the size. **Random bits:** the
profile phase reads 10⁴ to 6·10⁵ bits per object (each coin reveals 32 bits
of its uniform at a time, over hundreds of iterations). This does not grow
with n, but at n = 10⁵ it is still comparable to the filling phase (about
1.1 log₂|Arr| ≈ 10⁵ bits). So the sampler is only entropic in practice for
much larger n.

    python3 -m profile_sampler multi info 10^4       # constants of the sampler
    python3 -m profile_sampler multi tree 10^4       # one object, timings, bits
    python3 -m profile_sampler multi words 15 5      # five uniform objects of size 15

## Installation

    pip install python-flint scipy matplotlib

Only `python-flint` (≥ 0.9, the version the code was tested with) is
required, with Python ≥ 3.8. `scipy` gives the p-values of the tests, and
`matplotlib` the figures of the benchmarks.

## Usage

    python3 -m profile_sampler profile 10^100+1             # profile of a uniform object of size 10^100+1
    python3 -m profile_sampler tree 1000001                 # both phases, timings, random bits
    python3 -m profile_sampler --family running tree 10^6
    python3 -m profile_sampler words 17 5                   # five uniform objects of size 17
    python3 -m profile_sampler bench 3 6 3 > bench.csv      # both phases, n ~ 10^3..10^6
    python3 -m profile_sampler profbench 3 100 10 3 > prof.csv   # profile phase only

The options `--family`, `--seed S` and `--eps E` (Sportiello's ε, default 1)
come before the command, as does `--fill entropic|fisher-yates` (the sampler
of the arrangement, entropic by default).

From Python:

    from profile_sampler import CombFamily, sample_profile, fill
    fam = CombFamily()
    P, stats = sample_profile(fam, 10**6 + 1)
    word = fill(fam, P)

## Benchmarks

    python3 benchmarks/run_benchmarks.py --quick     # about 20 s
    python3 benchmarks/run_benchmarks.py             # n up to 10^7 and 10^100, a few minutes
    python3 benchmarks/run_multi.py                  # several components (comb-ternary), n up to 10^5

The first one writes CSV files and three figures in `benchmarks/results/`:

- the time and random bits of the profile phase against log₁₀ n, up to
  n = 10^100;
- the time of both phases against n (the filling phase is linear);
- the random bits of the filling phase relative to log₂|Arr(P)|, and of both
  phases relative to the first-order entropy n log₂(1/ρ).

Indicative timings on our machine: the profile phase of an object of size
10^100+1 takes about 2 s (0.15 s of which certify κ); an object of size 10^6
is sampled in under a second.

## Tests

    python3 tests/smoke.py     # fast smoke test, about 30 s
    ./run_tests.sh             # exactness tests, about 20 minutes

`tests/smoke.py` runs short, fixed-seed versions of the tests below and a few
runs at large sizes; it checks that the installation works. The exactness
tests are the following.

- `tests/chi2_laws.py`: chi-square tests of the Poisson, binomial and
  hypergeometric samplers against their exact mass functions, with every draw
  sent through the envelope rejection.
- `tests/chi2_multi.py <n> <samples> [--exc none|tight|paper] [--stress]`:
  chi-square test of the sampler with several critical components
  (`comb-ternary`) against the uniform law on all its objects of size n.
  `--exc none` tests the iteration alone, `tight`/`paper` mostly the
  exceptional branch at these sizes. `--stress` sends every docking and free
  forest with D ≥ 3 through Unveil and the certified coins. Every coin is
  checked to be ≤ 1.
- `tests/chi2_words.py`: chi-square tests of the word sampler against the
  uniform law on all the words with given letter counts. Every node is forced
  to be small, sparse or dense, and dense nodes run with tiny blocks, so that
  both decodings (table and sparse) are used.
- `tests/chi2_objects.py <family> <n> <samples>`: chi-square test of the
  sampled objects against the uniform law on **all** the objects of size n,
  enumerated from the grammar. With `--stress`, every draw goes through the
  certified rejection samplers and the interpolated splits, even at small
  sizes. With `--words small|sparse|dense` (and `--B`), the word sampler
  uses this kind of node everywhere. At small sizes every node is otherwise
  small.

## Files

| file | content |
|---|---|
| `profile_sampler/rng.py` | bit source and counter, lazy uniforms, exact comparisons, geometric variables, uniform integers |
| `profile_sampler/laws.py` | certified Poisson, binomial, hypergeometric |
| `profile_sampler/family.py` | families: steps, exact tilted probabilities, pieces, grammar |
| `profile_sampler/profile.py` | profiles, Batch, Split, Unveil, certified κ, docking |
| `profile_sampler/multi.py` | several critical components: DockForest(K, m), FreeForest, certified c, Mark-Dock-Unpoint, exceptional branch |
| `profile_sampler/specs.py` | specifications with several critical components (`comb-ternary`) |
| `profile_sampler/words.py` | entropic sampler of words with prescribed letter counts |
| `profile_sampler/fill.py` | arrangement, cyclic shift, decoding |
| `profile_sampler/__main__.py` | command line |
| `benchmarks/run_benchmarks.py` | timings and random bits of the two phases |
| `benchmarks/run_multi.py` | several components: iterations, time and bits against n |
| `tests/` | exactness tests and smoke test |

## AI assistance

This code was written with the assistance of large language models (Claude, by
Anthropic), under the direction of the authors, who checked it. Its exactness
is tested by the chi-square tests above, against exact mass functions and
against the uniform law on all the objects of small sizes.

## Licence

MIT, see `LICENSE`.
