"""
The Li and Stephens HMM on a tree sequence.
"""

from _tsls import MISSING_DATA, LibraryError, MatchImpossible

from ._version import __version__
from .matching import (
    Backward,
    CompressedMatrix,
    Forward,
    Index,
    MatchingManager,
    SampledPath,
    Sampler,
    Sweep,
    Viterbi,
    ViterbiMatch,
)
from .model import (
    THRESHOLD_TOLERANCE,
    mismatch_odds,
    mismatch_probability,
    path_threshold,
    read_genetic_map,
    recombination_probabilities,
    recombination_probability,
    switch_odds,
)

__all__ = [
    "MISSING_DATA",
    "THRESHOLD_TOLERANCE",
    "Backward",
    "CompressedMatrix",
    "Forward",
    "Index",
    "LibraryError",
    "MatchImpossible",
    "MatchingManager",
    "SampledPath",
    "Sampler",
    "Sweep",
    "Viterbi",
    "ViterbiMatch",
    "__version__",
    "mismatch_odds",
    "mismatch_probability",
    "path_threshold",
    "read_genetic_map",
    "recombination_probabilities",
    "recombination_probability",
    "switch_odds",
]
