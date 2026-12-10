"""
The Li and Stephens HMM on a tree sequence.
"""

from _tsls import MISSING_DATA, LibraryError, MatchImpossible

from ._version import __version__
from .matching import (
    AlleleProbabilities,
    Backward,
    CompressedMatrix,
    Forward,
    Index,
    PathSampler,
    SampledPath,
    Viterbi,
    ViterbiManager,
    ViterbiPath,
    allele_probabilities,
    backward,
    forward,
    sample_path,
    viterbi,
    viterbi_matrix,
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
    "AlleleProbabilities",
    "Backward",
    "CompressedMatrix",
    "Forward",
    "Index",
    "LibraryError",
    "MatchImpossible",
    "PathSampler",
    "SampledPath",
    "Viterbi",
    "ViterbiManager",
    "ViterbiPath",
    "__version__",
    "allele_probabilities",
    "backward",
    "forward",
    "mismatch_odds",
    "mismatch_probability",
    "path_threshold",
    "read_genetic_map",
    "recombination_probabilities",
    "recombination_probability",
    "sample_path",
    "switch_odds",
    "viterbi",
    "viterbi_matrix",
]
