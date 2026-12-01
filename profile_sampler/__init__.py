"""Profile-based exact-size sampler of context-free trees (single critical
component), companion code of the paper "Entropic sampling of exact-size
context-free trees in linear time"."""
from .family import CombFamily, RunningExample, get_family, FAMILIES
from .profile import sample_profile, Profile, Stats
from .fill import fill, log2_arrangements
from . import rng, words
from .words import sample_word
from .specs import SPECS, CombTernary
from .multi import ParallelSampler
from .fill import fill_compressed

__all__ = ["CombFamily", "RunningExample", "get_family", "FAMILIES",
           "sample_profile", "Profile", "Stats", "fill", "log2_arrangements",
           "rng", "words", "sample_word", "sample",
           "SPECS", "CombTernary", "ParallelSampler", "fill_compressed"]


def sample(fam, n, eps=1.0, seed=None):
    """Preorder word of a uniform object of size n."""
    if seed is not None:
        rng.seed(seed)
    P, _ = sample_profile(fam, n, eps)
    return fill(fam, P)
