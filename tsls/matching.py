"""
The Li and Stephens HMM on a tree sequence.
"""

import collections
import concurrent.futures
import dataclasses
import itertools
import logging
import operator
import queue
import threading

import numpy as np
import tskit

import _tsls

logger = logging.getLogger(__name__)


def _alleles_table(alleles, num_sites):
    """
    Return the specified alleles as the table that a tsls.Index keeps: a
    read-only 2D array of strings with a row for each site, in which
    trailing empty strings are padding. alleles is either the alleles of
    every site (1D) or this table (2D).
    """
    table = np.array(alleles, dtype=object)
    if table.ndim == 1 and all(isinstance(allele, str) for allele in table):
        table = np.broadcast_to(table, (num_sites, len(table)))
    elif table.ndim != 2:
        raise ValueError(
            "alleles must be strings: the alleles of every site (1D), or a "
            "row of alleles for each site (2D)"
        )
    elif table.shape[0] != num_sites:
        raise ValueError(
            f"Per-site alleles must have one row for each of the {num_sites} sites"
        )
    table.setflags(write=False)
    return table


def _tskit_alleles(ts):
    """
    Return the table of the alleles of each site of the tree sequence as
    tskit numbers them, in the form that a tsls.Index keeps: the ancestral
    state, then the derived states in order of their first appearance at
    the site.
    """
    sites = ts.tables.sites
    mutations = ts.tables.mutations
    rows = [
        [state]
        for state in tskit.unpack_strings(
            sites.ancestral_state, sites.ancestral_state_offset
        )
    ]
    derived_states = tskit.unpack_strings(
        mutations.derived_state, mutations.derived_state_offset
    )
    for site, state in zip(mutations.site.tolist(), derived_states):
        if state not in rows[site]:
            rows[site].append(state)
    # Every site has at least two allele indices
    width = max((len(row) for row in rows), default=0)
    table = np.full((len(rows), max(width, 2)), "", dtype=object)
    for j, row in enumerate(rows):
        table[j, : len(row)] = row
    table.setflags(write=False)
    return table


def _hmm_tables(ts):
    """
    Return the dictionary encoding of the tables of the specified tree
    sequence, with only what the HMM needs: the nodes, edges, sites and
    mutations without their metadata, and the indexes. The columns are
    views of the tree sequence's memory, so nothing is copied here.
    """
    tables = ts.tables
    nodes = tables.nodes
    edges = tables.edges
    sites = tables.sites
    mutations = tables.mutations
    indexes = tables.indexes
    no_bytes = np.array([], dtype=np.int8)
    no_offset = np.zeros(1, dtype=np.uint64)
    no_ids = np.array([], dtype=np.int32)
    no_values = np.array([], dtype=np.float64)
    return {
        "sequence_length": ts.sequence_length,
        # The individual and population of a node refer to tables that are
        # left empty, so they are left out.
        "nodes": {"flags": nodes.flags, "time": nodes.time},
        "edges": {
            "left": edges.left,
            "right": edges.right,
            "parent": edges.parent,
            "child": edges.child,
        },
        "sites": {
            "position": sites.position,
            "ancestral_state": sites.ancestral_state,
            "ancestral_state_offset": sites.ancestral_state_offset,
        },
        # tskit checks the mutation parents when it builds a tree sequence.
        # The times are left out, so that they are all unknown.
        "mutations": {
            "site": mutations.site,
            "node": mutations.node,
            "parent": mutations.parent,
            "derived_state": mutations.derived_state,
            "derived_state_offset": mutations.derived_state_offset,
        },
        "indexes": {
            "edge_insertion_order": indexes.edge_insertion_order,
            "edge_removal_order": indexes.edge_removal_order,
        },
        "individuals": {"flags": np.array([], dtype=np.uint32)},
        "migrations": {
            "left": no_values,
            "right": no_values,
            "node": no_ids,
            "source": no_ids,
            "dest": no_ids,
            "time": no_values,
        },
        "populations": {"metadata": no_bytes, "metadata_offset": no_offset},
        "provenances": {
            "timestamp": no_bytes,
            "timestamp_offset": no_offset,
            "record": no_bytes,
            "record_offset": no_offset,
        },
    }


class Index(_tsls.Index):
    """
    The read-only data that the HMM needs from a tskit tree sequence: a copy
    of the tree sequence in the form the HMM reads, with its alleles encoded
    as integers. An Index does not change after it is built, so it can be
    shared between the objects that run the algorithms, including those in
    different threads, and is then only built once.

    By default the alleles are numbered at each site as tskit does: the
    ancestral state is 0 and derived states are numbered from 1 in order of
    their first appearance at the site. This default gives every site at
    least two allele indices, so a site with one state has two.

    Otherwise, ``alleles`` gives the alleles, and every state is its index
    among the alleles of its site. It is an array of strings, or anything
    that numpy converts to one, and is either:

    - 1D: the alleles of every site; or
    - 2D: a row of alleles for each site. Trailing empty strings in a row
      are padding.

    The number of alleles at a site is then the number in its row, and a
    haplotype can have any of them at the site, whether or not they are in
    the tree sequence there. Every ancestral and derived state must be
    among the alleles of its site, the alleles of a site must be unique, and
    a site can have at most 127 alleles.

    :param tskit.TreeSequence ts: The tree sequence.
    :param alleles: The alleles, as described above. The default is to
        number the alleles at each site as tskit does.

    The attributes of an Index are:

    - ``ts``: the :class:`tskit.TreeSequence`.
    - ``alleles``: a read-only 2D array of strings with a row for each
      site, padded with empty strings: ``alleles[j, a]`` is allele ``a`` of
      site ``j``, whichever way the alleles were specified.
    - ``num_alleles``: an array of the number of alleles at each site,
      which sets the emission probabilities (see
      :func:`tsls.mismatch_odds`).
    - ``num_tree_nodes``: an array of the number of nodes in the tree at
      each site: the nodes with a parent or at least one child there, which
      are the nodes that a haplotype can copy at the site.
    """

    def __init__(self, ts, *, alleles=None):
        flat_alleles = None
        num_alleles = None
        self.ts = ts
        self._alleles = None
        if alleles is not None:
            table = _alleles_table(alleles, ts.num_sites)
            present = table != ""
            if np.any(present[:, 1:] & ~present[:, :-1]):
                raise ValueError(
                    "Empty strings in alleles must come after all the alleles "
                    "of a site (they are padding)"
                )
            flat_alleles = table[present].tolist()
            num_alleles = np.sum(present, axis=1).astype(np.uint64)
            self._alleles = table
        super().__init__(_hmm_tables(ts), alleles=flat_alleles, num_alleles=num_alleles)

    @property
    def alleles(self):
        if self._alleles is None:
            # With the default numbering the table is only made if it is used
            self._alleles = _tskit_alleles(self.ts)
        return self._alleles


class CompressedMatrix:
    """
    The values computed by the Viterbi, forward or backward algorithm:
    :meth:`tsls.Forward.run` and :meth:`tsls.Backward.run`
    return one, and :meth:`tsls.Viterbi.run_matrix` returns one with the
    :class:`tsls.Path`. At each site it stores a
    list of (node, value) pairs, and the value of a node in the tree is the
    value of its nearest ancestor (including itself) in this list.

    Viterbi values are scaled by the best score at each matched site.

    The attributes of a CompressedMatrix are:

    - ``ts``: the :class:`tskit.TreeSequence`.
    - ``normalisation_factor``: an array of the normalisation factor of
      each site. It is zero at the sites outside the window of a Viterbi
      run, which have no values.
    - ``offsets``: an array with one more value than there are sites. The
      pairs of site j are ``offsets[j]`` to ``offsets[j + 1]`` of ``nodes``
      and ``values``.
    - ``nodes``, ``values``: arrays of the node and the value of each pair.
    - ``flags``: for Viterbi, an array that is 1 for each pair whose node
      can use an optimal recombination transition at the site. For forward and
      backward it is None.
    - ``num_sites``: the number of sites.
    """

    def __init__(self, ts, normalisation_factor, offsets, nodes, values, flags=None):
        self.ts = ts
        self.normalisation_factor = normalisation_factor
        self.offsets = offsets
        self.nodes = nodes
        self.values = values
        self.flags = flags

    @property
    def num_sites(self):
        return len(self.normalisation_factor)

    @property
    def log_likelihood(self):
        """
        Sum of the logs of the normalisation factors of the sites of the
        run: every site, or the sites of the window of a Viterbi run. For
        a forward matrix this is the log likelihood of the haplotype, and
        for a Viterbi matrix that of the most likely path, including the
        weight that the path starts with. See :ref:`sec_likelihood_model`
        for their interpretation.
        """
        # A site of the run has values, and a site outside the window of a
        # Viterbi run has none, and a factor of zero
        in_run = self.offsets[1:] > self.offsets[:-1]
        return float(np.sum(np.log(self.normalisation_factor[in_run])))

    def get_site(self, site):
        """
        Return the pairs stored for a site.

        :param int site: The site.
        :return: The ``(nodes, values)`` tuple of arrays.
        """
        start = self.offsets[site]
        stop = self.offsets[site + 1]
        return self.nodes[start:stop], self.values[start:stop]

    def decode(self, nodes=None):
        """
        Return the values of the selected nodes at every site as a dense array.

        For a windowed Viterbi run, use :meth:`get_site` within the window.
        Decoding requires stored values at every site with active nodes.

        :param nodes: The nodes. The default is every node.
        :return: An array with a row for each site and a column for each
            of the nodes. Nodes that are not in the tree at a site have the
            value 0.
        """
        N = self.ts.num_nodes
        if nodes is None:
            nodes = np.arange(N)
        nodes = np.asarray(nodes, dtype=np.int32)
        D = np.zeros((self.num_sites, len(nodes)))
        for tree in self.ts.trees():
            # The parent array has an extra entry for the virtual root, which
            # is the parent of the roots (index -1) and never has a value.
            parent = tree.parent_array
            in_tree = (parent[:N] != -1) | (tree.num_children_array[:N] > 0)
            for site in tree.sites():
                site_nodes, site_values = self.get_site(site.id)
                value = np.full(N + 1, np.nan)
                value[site_nodes] = site_values
                # Each node takes the value of its nearest ancestor with a
                # value: at each step, copy values from the ancestor and move
                # up a level, so this takes as many steps as the tree is deep.
                ancestor = parent.copy()
                unset = np.where(in_tree & np.isnan(value[:N]))[0]
                while len(unset) > 0:
                    if np.any(ancestor[unset] == -1):
                        raise ValueError("Node in tree with no stored ancestor")
                    value[unset] = value[ancestor[unset]]
                    ancestor[unset] = parent[ancestor[unset]]
                    unset = unset[np.isnan(value[unset])]
                D[site.id] = np.where(in_tree[nodes], value[nodes], 0)
        return D


@dataclasses.dataclass(frozen=True)
class ViterbiStats:
    """
    Statistics of a run of the Viterbi algorithm, which are the ``stats``
    of the :class:`tsls.Path` that it returns. They describe the work of
    the run, and can change between versions of tsls.

    A node is listed at a site if it has a value of its own there: the
    other nodes have the value of their nearest listed ancestor. The means
    other than ``mean_traceback_size`` are over the sites of the run.
    """

    mean_traceback_size: float
    """
    The number of nodes that the traceback stores at a site, averaged over
    all the sites of the tree sequence.
    """
    mean_num_values: float
    """The mean number of nodes listed after a site."""
    max_num_values: int
    """The largest number of nodes listed after a site."""
    mean_num_updated: float
    """The mean number of nodes whose values are computed at a site."""
    mean_delta_size: float
    """
    The mean number of changes to the listed nodes that a site records
    for the traceback.
    """
    num_sparse_sites: int
    """
    The number of sites that were processed sparsely (see
    ``sparse_min_sites`` of :meth:`tsls.Viterbi.run`).
    """


class Path:
    """
    A copying path for a haplotype through the nodes of a tree sequence,
    and the haplotype it gives: the most likely path, from the Viterbi
    algorithm (:meth:`tsls.Viterbi.run`, :func:`tsls.viterbi`), or a path
    drawn from the posterior distribution (:meth:`tsls.PathSampler.run`,
    :func:`tsls.sample_path`).

    The path covers ``[x, y)``, where x is the position of site ``start``
    (0 if ``start`` is 0) and y is the position of site ``end`` (the
    sequence length if ``end`` is the number of sites). Each breakpoint is
    the position of the first site copied from the next segment.

    A breakpoint of a Viterbi path can often be moved without changing the
    likelihood of the path, as when the nodes either side of it have the
    same alleles at the sites around it. The path has one of the equally
    likely breakpoints, and ``left_min`` and ``left_max`` give the range of
    them: the breakpoint at ``left`` can be at the position of any site in
    ``[left_min, left_max]``, with the rest of the path as it is. The range
    stops at the first site on each side at which moving the breakpoint
    would change the likelihood. At a site where the haplotype is missing,
    it never does. Likelihoods that differ by no more than rounding count
    as the same (see :ref:`sec_likelihood_model`).

    The attributes of a Path are:

    - ``left``, ``right``, ``parent``: arrays with one value for each
      segment of the path, **from right to left** along the sequence:
      ``parent`` is copied over ``[left, right)``.
    - ``matched_haplotype``: the haplotype of the path, with
      :data:`tsls.MISSING_DATA` at the sites outside ``[start, end)``.
    - ``start``, ``end``: the sites matched, ``[start, end)``.
    - ``left_min``, ``left_max``: for a Viterbi path, arrays with one value
      for each segment, the first and last positions that the breakpoint
      at ``left`` can have. Both are ``left`` for the last segment listed,
      whose left end is the start of the path. They are None for a path
      drawn from the posterior, whose breakpoints are drawn among their
      positions in proportion to probability.
    - ``stats``: for a Viterbi path, the :class:`tsls.ViterbiStats` of the
      run. Otherwise None.
    """

    def __init__(
        self,
        left,
        right,
        parent,
        matched_haplotype,
        start,
        end,
        *,
        left_min=None,
        left_max=None,
        stats=None,
    ):
        self.left = left
        self.right = right
        self.parent = parent
        self.matched_haplotype = matched_haplotype
        self.start = start
        self.end = end
        self.left_min = left_min
        self.left_max = left_max
        self.stats = stats


# What Viterbi.run_matrix and PathSampler.run return
PathAndMatrix = collections.namedtuple("PathAndMatrix", ["path", "matrix"])
PathAndLogLikelihood = collections.namedtuple(
    "PathAndLogLikelihood", ["path", "log_likelihood"]
)


# The likelihood models, and what the library calls them
_MODELS = {
    "all_nodes": _tsls.MODEL_ALL_NODES,
    "tree_nodes": _tsls.MODEL_TREE_NODES,
    "conserving": _tsls.MODEL_CONSERVING,
}


def _model_code(model):
    """
    Return the library's code for the likelihood model with the specified
    name.
    """
    if not isinstance(model, str) or model not in _MODELS:
        names = ", ".join(f'"{name}"' for name in _MODELS)
        raise ValueError(f"Unknown model {model!r}: the models are {names}")
    return _MODELS[model]


def _site_probability(probability, num_sites):
    """
    Return the specified probability as an array with a value for each
    site, if it is one value for all of them.
    """
    if np.ndim(probability) == 0:
        probability = np.full(num_sites, probability, dtype=np.float64)
    return probability


def _check_index(index):
    if not isinstance(index, Index):
        raise TypeError("index must be a tsls.Index")


class Viterbi(_tsls.Viterbi):
    """
    The Viterbi algorithm of the Li and Stephens HMM, which finds a most
    likely copying path for a haplotype through the nodes of a tree
    sequence.

    Each run takes an int8 haplotype array with one entry per site. Each
    entry is an allele index or :data:`tsls.MISSING_DATA`. Recombination and
    mismatch can each be a scalar or an array with one entry per site. Mismatch
    gives the probability of each particular alternative allele.

    The values of the nodes at a site are scaled by the largest. A value
    that would be less than the smallest positive normal float64 is set to
    it, so that no value underflows to zero.

    A run can be made faster with a ``prune_threshold``: at each site,
    the nodes whose values are below it are no longer followed. A path
    whose likelihood is at least the threshold times that of the best path
    is never lost, so that the result is exact whenever the best path is
    known to be that likely. :func:`tsls.path_threshold` gives the
    threshold for a number of mismatches and switches. See
    :ref:`sec_pruning` for a worked example, and
    :ref:`sec_likelihood_model` for the details.

    Reuse a Viterbi across runs in one thread. For concurrent runs, share
    the :class:`tsls.Index` and create one Viterbi per thread, or use
    :class:`tsls.ViterbiManager`.

    :param tsls.Index index: The index of the tree sequence to match
        against.
    :param str model: The likelihood model, which sets the nodes that a
        recombination chooses among: ``"all_nodes"`` (the default), every
        node of the tree sequence, of which those that are not in the tree
        at the site are lost; ``"tree_nodes"``, the nodes in the tree at
        the site; or ``"conserving"``, the nodes in the tree at the site,
        with a node that leaves the tree before the site recombining for
        certain, so that no probability is lost. See
        :ref:`sec_likelihood_model`.

    The attributes of a Viterbi are:

    - ``index``: the :class:`tsls.Index`.
    - ``model``: the name of the likelihood model.
    - ``total_memory``: the memory held for the traceback, in bytes. This
      grows to what the largest run needed, and is kept for the runs after
      it. The rest of the working memory is not counted: it is in
      proportion to the number of nodes, and does not change.
    """

    def __init__(self, index, *, model="all_nodes", extended_checks=False):
        # extended_checks is for the tests of tsls, and can change at any
        # time: it checks the internal state as the algorithm runs, which
        # is slow.
        _check_index(index)
        self.index = index
        self.model = model
        super().__init__(
            index, model=_model_code(model), extended_checks=extended_checks
        )

    def _path(self, result, start, end):
        """
        Return the Path for the result of a run on the sites [start, end).
        """
        path_len, left, right, parent, matched, left_min, left_max = result[:7]
        return Path(
            left[:path_len],
            right[:path_len],
            parent[:path_len],
            matched,
            start,
            end,
            left_min=left_min[:path_len],
            left_max=left_max[:path_len],
            # In the order that _tsls.Viterbi returns them
            stats=ViterbiStats(*result[7]),
        )

    def run(
        self,
        h,
        recombination,
        mismatch,
        start=0,
        end=None,
        *,
        prune_threshold=None,
        sparse_min_sites=None,
        seed=None,
    ):
        """
        Run the Viterbi algorithm on a haplotype over the sites
        ``[start, end)``, and return the copying path and the haplotype it
        gives. Among equally likely paths, which one is returned is not
        specified, and can change between versions of tsls. The paths that
        differ only in where a breakpoint is are described by the
        ``left_min`` and ``left_max`` of the :class:`tsls.Path`.

        :param h: The haplotype.
        :param recombination: The recombination probability at each site.
        :param mismatch: The probability of each alternative allele at each site.
        :param int start: The first site to match.
        :param int end: One past the last site to match. The default is the
            number of sites.
        :param float prune_threshold: Stop following the nodes whose values
            are below this, as a fraction of the value of the best node at
            the site. See :class:`tsls.Viterbi`. The default is 0, which
            follows every node.
        :param int sparse_min_sites: Tune when to use sparse processing. A site
            where few nodes change can be processed sparsely, without
            visiting the others, once the nodes of its tree have been
            numbered. A tree is numbered if it has at least this many
            sites to match, so 1 numbers every tree, and a number larger
            than the number of sites numbers none. The default is 16.
        :param int seed: The default, ``None``, gives a deterministic path.
            With an unsigned 64-bit seed, draw uniformly among optimal copying
            nodes at the last site, then among optimal predecessors of each
            chosen node. Ties use exact equality of computed log costs.
            Repeating the call with the same inputs, method, settings and seed
            reproduces the path within a version. For independent draws across
            haplotypes, use a separate seed for each. Changing the method,
            ``sparse_min_sites``, or ``prune_threshold`` can change the path for
            the same seed. See :ref:`sec_viterbi_ties`.
        :return: The :class:`tsls.Path`, with its ``left_min``,
            ``left_max`` and ``stats``.
        :raises tsls.MatchImpossible: If no path has a likelihood above zero.
        """
        if end is None:
            end = self.index.ts.num_sites
        options = {"seed": seed}
        if prune_threshold is not None:
            options["prune_threshold"] = prune_threshold
        if sparse_min_sites is not None:
            options["sparse_min_sites"] = sparse_min_sites
        result = super().run(
            h,
            _site_probability(recombination, self.index.ts.num_sites),
            _site_probability(mismatch, self.index.ts.num_sites),
            start,
            end,
            **options,
        )
        return self._path(result, start, end)

    def run_matrix(
        self,
        h,
        recombination,
        mismatch,
        start=0,
        end=None,
        *,
        prune_threshold=None,
        seed=None,
    ):
        """
        Run the Viterbi algorithm as :meth:`run` does, and also return
        the values stored in the traceback. Every site is processed in
        full, so this is slower than :meth:`run`.

        :param h: The haplotype.
        :param recombination: The recombination probability at each site.
        :param mismatch: The probability of each alternative allele at each site.
        :param int start: The first site to match.
        :param int end: One past the last site to match. The default is the
            number of sites.
        :param float prune_threshold: As for :meth:`run`.
        :param int seed: As for :meth:`run`.
        :return: A named tuple ``(path, matrix)``: the :class:`tsls.Path`
            that :meth:`run` returns, and the :class:`tsls.CompressedMatrix`
            of the values stored in the traceback.
        :raises tsls.MatchImpossible: If no path has a likelihood above zero.
        """
        if end is None:
            end = self.index.ts.num_sites
        options = {"seed": seed}
        if prune_threshold is not None:
            options["prune_threshold"] = prune_threshold
        result = super().run_matrix(
            h,
            _site_probability(recombination, self.index.ts.num_sites),
            _site_probability(mismatch, self.index.ts.num_sites),
            start,
            end,
            **options,
        )
        matrix = CompressedMatrix(self.index.ts, *result[8])
        return PathAndMatrix(self._path(result, start, end), matrix)


class LogLikelihood(_tsls.LogLikelihood):
    """Compute haploid log likelihoods without sampling or storing a matrix.

    Use this when you need only the log likelihood or when exact zeros
    matter. The calculation uses log space and applies no numerical floor
    to small weights. Use :class:`Forward` if you also need the matrix.

    The index, model and rates are as for :class:`PathSampler`. Use a separate
    workspace per thread.
    """

    def __init__(self, index, *, model="all_nodes", extended_checks=False):
        _check_index(index)
        self.index = index
        self.model = model
        super().__init__(
            index, model=_model_code(model), extended_checks=extended_checks
        )

    def run(self, h, recombination, mismatch, start=0, end=None):
        """Return the log sum of path weights over sites [start, end).

        Raise :class:`tsls.MatchImpossible` if every path has zero weight.
        """
        m = self.index.ts.num_sites
        return super().run(
            h,
            _site_probability(recombination, m),
            _site_probability(mismatch, m),
            start,
            m if end is None else end,
        )


class PathSampler(_tsls.PathSampler):
    """
    Draws copying paths for a haplotype from their posterior distribution
    under the Li and Stephens HMM: each run is a pass of the forward
    algorithm and a stochastic traceback. It uses log weights, and
    preserves zero-probability transitions and emissions.

    The haplotype and the rates of a run are as for :class:`tsls.Viterbi`.
    Reuse a PathSampler across runs in one thread. For concurrent runs, share
    the :class:`tsls.Index` and create one PathSampler per thread.

    :param tsls.Index index: The index of the tree sequence to match
        against.
    :param str model: The likelihood model, as for :class:`tsls.Viterbi`.

    The attributes of a PathSampler are:

    - ``index``: the :class:`tsls.Index`.
    - ``model``: the name of the likelihood model.
    """

    def __init__(self, index, *, model="all_nodes", extended_checks=False):
        _check_index(index)
        self.index = index
        self.model = model
        super().__init__(
            index, model=_model_code(model), extended_checks=extended_checks
        )

    def run(self, h, recombination, mismatch, start=0, end=None, *, seed):
        """
        Draw a copying path with probability proportional to its weight for
        the observed haplotype over ``[start, end)``.
        Every copying node, including an internal node or a leaf that
        inherits its forward value, is drawn with its posterior probability
        under the PathSampler's model.

        :param h: The haplotype.
        :param recombination: The recombination probability at each site.
        :param mismatch: The probability of each alternative allele at each site.
        :param int start: The first site to match.
        :param int end: One past the last site. The default is the number of sites.
        :param int seed: An unsigned 64-bit seed for reproducible draws.
        :return: A named tuple ``(path, log_likelihood)``: the
            :class:`tsls.Path`, and the log likelihood of the haplotype
            over ``[start, end)``, which is the log of the sum of the
            weights of all its copying paths, and not of this path alone.
            Sampling computes it in log space, so for the same sites it can
            differ from that of :meth:`tsls.Forward.run` when that method
            floors zero or very small forward values.
        :raises tsls.MatchImpossible: If the haplotype has zero likelihood.
        """
        m = self.index.ts.num_sites
        if end is None:
            end = m
        k, left, right, parent, matched, ll = super().run(
            h,
            _site_probability(recombination, m),
            _site_probability(mismatch, m),
            start,
            end,
            seed=seed,
        )
        path = Path(left[:k], right[:k], parent[:k], matched, start, end)
        return PathAndLogLikelihood(path, ll)


class Forward(_tsls.Forward):
    """
    The forward algorithm of the Li and Stephens HMM, which gives the
    likelihood of each node at each site of a haplotype, given its alleles
    up to the site.

    The haplotype and the rates of a run are as for :class:`tsls.Viterbi`.
    The values of the nodes at a site are scaled by their sum. A value that
    would be less than the smallest positive normal float64 is set to it,
    so that no value underflows to zero.

    Reuse a Forward across runs in one thread. For concurrent runs, share
    the :class:`tsls.Index` and create one Forward per thread.

    :param tsls.Index index: The index of the tree sequence to match
        against.
    :param str model: The likelihood model, as for :class:`tsls.Viterbi`.

    The attributes of a Forward are:

    - ``index``: the :class:`tsls.Index`.
    - ``model``: the name of the likelihood model.
    """

    def __init__(self, index, *, model="all_nodes", extended_checks=False):
        _check_index(index)
        self.index = index
        self.model = model
        super().__init__(
            index, model=_model_code(model), extended_checks=extended_checks
        )

    def run(self, h, recombination, mismatch):
        """
        Run the forward algorithm on a haplotype.

        :param h: The haplotype.
        :param recombination: The recombination probability at each site.
        :param mismatch: The probability of each alternative allele at each site.
        :return: The :class:`tsls.CompressedMatrix` of forward
            values, scaled at each site.
        :raises tsls.MatchImpossible: If the haplotype has a likelihood of zero.
        """
        arrays = super().run(
            h,
            _site_probability(recombination, self.index.ts.num_sites),
            _site_probability(mismatch, self.index.ts.num_sites),
        )
        return CompressedMatrix(self.index.ts, *arrays)


class Backward(_tsls.Backward):
    """
    The backward algorithm of the Li and Stephens HMM, which gives the
    likelihood of the alleles of a haplotype after each site, given the
    node at the site. A run is scaled by the normalisation factors of a
    :class:`tsls.Forward` run on the same haplotype.

    The haplotype and the rates of a run are as for :class:`tsls.Viterbi`.
    Reuse a Backward across runs in one thread. For concurrent runs, share
    the :class:`tsls.Index` and create one Backward per thread.

    :param tsls.Index index: The index of the tree sequence to match
        against.
    :param str model: The likelihood model, as for :class:`tsls.Viterbi`.
        It must be the model of the Forward whose normalisation factors
        the runs are given.

    The attributes of a Backward are:

    - ``index``: the :class:`tsls.Index`.
    - ``model``: the name of the likelihood model.
    """

    def __init__(self, index, *, model="all_nodes", extended_checks=False):
        _check_index(index)
        self.index = index
        self.model = model
        super().__init__(
            index, model=_model_code(model), extended_checks=extended_checks
        )

    def run(self, h, recombination, mismatch, normalisation_factor):
        """
        Run the backward algorithm on a haplotype, scaled by the
        normalisation factors of its forward matrix. The product of the
        two matrices gives the probability that each site was copied from
        each node.

        :param h: The haplotype.
        :param recombination: The recombination probability at each site.
        :param mismatch: The probability of each alternative allele at each site.
        :param normalisation_factor: The ``normalisation_factor`` array of
            the :class:`tsls.CompressedMatrix` that :meth:`tsls.Forward.run`
            returned for the haplotype, with the same rates, from a Forward
            with the same index and model. Nothing checks that it is.
        :return: The :class:`tsls.CompressedMatrix` of backward
            probabilities.
        """
        arrays = super().run(
            h,
            _site_probability(recombination, self.index.ts.num_sites),
            _site_probability(mismatch, self.index.ts.num_sites),
            normalisation_factor,
        )
        return CompressedMatrix(self.index.ts, *arrays)


class AlleleProbabilities(_tsls.AlleleProbabilities):
    """
    The probability that each site of a haplotype was copied from a node
    with each allele, by the forward and backward algorithms of
    :class:`tsls.Forward` and :class:`tsls.Backward`, without storing
    either matrix. See :meth:`run`.

    The solver uses subtree probability sums and replays blocks of sites
    as described in :ref:`sec_diploid_checkpoints`. Its working memory is
    local to a run. Reuse an AlleleProbabilities across runs in one
    thread. For concurrent runs, share the :class:`tsls.Index` and create
    one AlleleProbabilities per thread.

    :param tsls.Index index: The index of the tree sequence to match
        against.
    :param str model: The likelihood model, as for :class:`tsls.Viterbi`.

    The attributes of an AlleleProbabilities are:

    - ``index``: the :class:`tsls.Index`.
    - ``model``: the name of the likelihood model.
    """

    def __init__(self, index, *, model="all_nodes"):
        _check_index(index)
        self.index = index
        self.model = model
        super().__init__(index, model=_model_code(model))

    def run(self, h, recombination, mismatch):
        r"""
        Return the probability that each site of a haplotype was copied
        from a node with each allele, given the alleles of the haplotype.
        This is the sum, over the nodes with the allele at the site, of the
        product of the forward and backward values that
        :meth:`tsls.Forward.run` and :meth:`tsls.Backward.run` give, up
        to rounding and their numerical floor. The solver preserves
        zero emissions and defers updates for entire subtrees whose
        donors share an allele. A missing observation gives all donors
        the same emission.

        :param h: The haplotype: an int8 array with an allele index or
            :data:`tsls.MISSING_DATA` for each site.
        :param recombination: The recombination probability at each site:
            a scalar or an array with one entry per site.
        :param mismatch: The probability of each alternative allele at each
            site: a scalar or an array with one entry per site.
        :return: A tuple ``(probabilities, normalisation_factor)``.
            ``probabilities[j, a]`` is the probability that site ``j`` was
            copied from a node with allele ``a`` of ``index.alleles[j]``.
            It has a column for each allele of the site with the most
            alleles (``max(index.num_alleles)``). Each row sums to 1 up to
            rounding, so a probability can be a little below 0 or above 1.
            ``normalisation_factor`` contains the forward normalisation
            factors. The sum of their logs is the log likelihood.
        :raises tsls.MatchImpossible: If the haplotype has a likelihood of zero.
        """
        return super().run(
            h,
            _site_probability(recombination, self.index.ts.num_sites),
            _site_probability(mismatch, self.index.ts.num_sites),
        )


@dataclasses.dataclass
class DiploidResult:
    """
    The result of :meth:`tsls.Diploid.run`.

    - ``genotype_probabilities[j, k]`` gives the probability of k copies
      of allele 1 at site j. Observed counts are fixed. Missing counts
      are imputed from the two copied nodes.
    - ``same_phase[i]`` is the probability that observed heterozygotes i
      and i + 1 in site order carry allele 1 on the same homolog.
    - ``haplotypes`` has two rows of phased observations. Missing calls
      stay missing. The first heterozygote fixes the labels. Switching
      when the probability of the same phase is below one half minimises
      the expected number of switch errors.
    - ``normalisation_factor`` holds the forward normalisation at each site.
    """

    genotype_probabilities: np.ndarray
    same_phase: np.ndarray
    haplotypes: np.ndarray
    normalisation_factor: np.ndarray

    @property
    def dosage(self):
        """Expected count of allele 1 at each site."""
        p = self.genotype_probabilities
        return p[:, 1] + 2 * p[:, 2]

    @property
    def log_likelihood(self):
        """Sum of the logs of the forward normalisation factors."""
        return float(np.log(self.normalisation_factor).sum())


class Diploid(_tsls.Diploid):
    """
    Jointly impute and phase biallelic genotypes.

    The homologs copy independently under the specified model. Each
    observed heterozygote couples their paths. See :ref:`sec_likelihood_model`
    for the approximation. Reuse an object for successive runs. For
    concurrent runs, share the index and use one object per thread.

    :param tsls.Index index: An index with two allele indices at every site.
    :param str model: The likelihood model, as for :class:`tsls.Viterbi`.
    """

    def __init__(self, index, *, model="all_nodes"):
        _check_index(index)
        self.index = index
        self.model = model
        super().__init__(index, model=_model_code(model))

    def run(self, genotypes, recombination, mismatch, *, rank=4):
        """
        Return a :class:`tsls.DiploidResult` for one unphased individual.

        :param genotypes: An integer vector of allele 1 counts (0, 1 or 2),
            or :data:`tsls.MISSING_DATA`, with one entry per site.
        :param recombination: The recombination probability per homolog,
            a scalar or an array with one entry per site.
        :param mismatch: The mismatch probability per homolog, a scalar or
            an array with one entry per site.
        :param int rank: Maximum number of pairs of haploid donor vectors
            per direction. Use a positive power of two (default 4). Rank
            one merges after every heterozygote except the first. Each
            doubling keeps one more phase choice explicit and can double
            vector storage. See :ref:`sec_diploid_rank` for the approximation
            and :ref:`sec_diploid_checkpoints` for memory use and replay.
        :raises tsls.MatchImpossible: If the genotype sequence has zero weight.
        """
        m = self.index.ts.num_sites
        rank = operator.index(rank)
        if rank <= 0 or rank & (rank - 1):
            raise ValueError("rank must be a positive power of two")
        g = _genotypes(genotypes, m)
        gp, links, norm = super().run(
            g, _site_probability(recombination, m), _site_probability(mismatch, m), rank
        )
        het = np.flatnonzero(g == 1)
        same = links[het[:-1]]
        phased = np.tile(g // 2, (2, 1))
        if len(het):
            phased[0, het] = np.cumsum(np.r_[0, same < 0.5]) % 2
            phased[1, het] = 1 - phased[0, het]
        return DiploidResult(gp, same, phased, norm)


def _genotypes(genotypes, m):
    g = np.asarray(genotypes)
    if g.shape != (m,) or (
        m and (g.dtype.kind not in "iu" or g.min() < -1 or g.max() > 2)
    ):
        raise ValueError("Expected one integer genotype (-1, 0, 1 or 2) per site")
    g = g.astype(np.int8, copy=False)
    return g


@dataclasses.dataclass
class DiploidPathResult:
    """An exact labelled phase draw, its two paths and the genotype log likelihood."""

    haplotypes: np.ndarray
    paths: tuple[Path, Path]
    log_likelihood: float


@dataclasses.dataclass
class DiploidPathProposal:
    """An importance sample. Impossible phases have no paths and weight zero."""

    haplotypes: np.ndarray
    paths: tuple[Path, Path] | None
    log_phase_probability: float
    log_importance_weight: float


@dataclasses.dataclass
class _PhaseTable:
    terminal: np.ndarray
    merges: np.ndarray

    def draw(self, rng, hets, *, proposal=False):
        if hets == 0:
            return np.empty(0, dtype=np.int8), 0.0
        # The newest retained relative orientation occupies the highest bit.
        # Reading the low bit of each merge in reverse recovers one older
        # link. There is exactly one route for every labelled phase.
        mass = self.terminal / self.terminal.sum()
        if proposal:
            mass = 0.99 * mass + 0.01 / len(mass)
        state = int(rng.choice(len(mass), p=mass))
        log_q = np.log(mass[state]) - np.log(2)
        bits = np.empty(hets, dtype=np.int8)
        bits[0] = rng.integers(2)
        for j in range(len(self.merges) + 1, hets):
            bits[j] = (state >> (j - len(self.merges) - 1)) & 1
        for j in range(len(self.merges), 0, -1):
            p = 0.99 * self.merges[j - 1, state] + 0.005
            bit = int(rng.random() >= p)
            log_q += np.log(1 - p if bit else p)
            bits[j] = bit
            state = (2 * state + bit) % len(mass)
        return (np.cumsum(bits) % 2).astype(np.int8), float(log_q)


def _oriented(g, het, bits):
    phase = np.tile(g // 2, (2, 1))
    phase[0, het] = bits
    phase[1, het] = 1 - bits
    return phase


def _sample_rng(seed):
    seed = operator.index(seed)
    if not 0 <= seed < 1 << 64:
        raise OverflowError("seed must fit in an unsigned 64-bit integer")
    return np.random.default_rng(seed)


class DiploidPathSampler:
    """Sample paired copying paths given unphased biallelic observations.

    Inputs follow :class:`Diploid`. Use one sampler per worker and share the
    index. Exact runs allow up to twelve observed heterozygotes. For longer
    queries :meth:`propose` gives experimental weighted samples.
    """

    def __init__(self, index, *, model="all_nodes"):
        self.index = index
        self.model = model
        self._diploid = Diploid(index, model=model)
        self._sampler = PathSampler(index, model=model)

    def _exact(self, g, het, r, mu):
        if len(het) > 12:
            raise ValueError("Exact sampling supports at most 12 heterozygotes")
        rank = 1 << max(0, len(het) - 1)
        # Affine maps grow quadratically with rank. On wider queries
        # enumerate in log space with a single reusable haploid workspace.
        if rank <= 8:
            try:
                terminal, merges, norm = self._diploid._phase_weights(g, r, mu, rank)
                return _PhaseTable(terminal, merges), float(np.log(norm).sum())
            except _tsls.MatchImpossible:
                # A nonzero phase can underflow in the linear recurrence.
                pass
        mass = np.full(rank, -np.inf)
        for state in range(rank):
            bits = np.array([0] + [(state >> i) & 1 for i in range(len(het) - 1)])
            h, k = _oriented(g, het, np.cumsum(bits[: len(het)]) % 2)
            try:
                mass[state] = sum(
                    self._sampler.run(x, r, mu, seed=1).log_likelihood for x in (h, k)
                )
            except _tsls.MatchImpossible:
                continue
        total = np.logaddexp.reduce(mass)
        if not np.isfinite(total):
            raise _tsls.MatchImpossible("No compatible phase")
        table = _PhaseTable(np.exp(mass - total), np.empty((0, rank)))
        return table, float(total + (np.log(2) if len(het) else 0))

    def run(self, genotypes, recombination, mismatch, *, seed):
        """Return a :class:`DiploidPathResult` with a random global labelling.

        Missing calls remain missing in haplotypes. Read the inherited
        alleles from each path's matched_haplotype.
        """
        return self.run_many(genotypes, recombination, mismatch, num_draws=1, seed=seed)[
            0
        ]

    def run_many(self, genotypes, recombination, mismatch, *, num_draws, seed):
        """Return a list of independent exact draws, sharing the phase calculation."""
        num_draws = operator.index(num_draws)
        if num_draws < 1:
            raise ValueError("num_draws must be positive")
        rng = _sample_rng(seed)
        m = self.index.ts.num_sites
        g = _genotypes(genotypes, m)
        het = np.flatnonzero(g == 1)
        r = _site_probability(recombination, m)
        mu = _site_probability(mismatch, m)
        table, ll = self._exact(g, het, r, mu)
        path_rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
        draws = []
        for _ in range(num_draws):
            bits, _ = table.draw(rng, len(het))
            phase = _oriented(g, het, bits)
            paths = tuple(
                self._sampler.run(
                    h, r, mu, seed=int(path_rng.bit_generator.random_raw())
                ).path
                for h in phase
            )
            draws.append(DiploidPathResult(phase, paths, ll))
        return draws

    def propose(
        self, genotypes, recombination, mismatch, *, seed, rank=4, method="merges"
    ):
        """Return a :class:`DiploidPathProposal` for importance sampling.

        Use recorded merge probabilities or the adjacent-link baseline
        (method="links"). Mix 1% uniform mass into every choice. The log
        weight corrects the proposed labelled phase using two exact
        conditional haploid likelihoods. Never discard and redraw a
        zero-weight outcome when estimating evidence.
        """
        rng = _sample_rng(seed)
        m = self.index.ts.num_sites
        g = _genotypes(genotypes, m)
        r = _site_probability(recombination, m)
        mu = _site_probability(mismatch, m)
        het = np.flatnonzero(g == 1)
        rank = operator.index(rank)
        if rank < 1 or rank & (rank - 1):
            raise ValueError("rank must be a positive power of two")
        if method == "merges":
            terminal, merges, _ = self._diploid._phase_weights(g, r, mu, rank)
            table = _PhaseTable(terminal, merges)
        elif method == "links":
            links = self._diploid.run(g, r, mu, rank=rank).same_phase
            table = _PhaseTable(np.ones(1), links[:, None])
        else:
            raise ValueError("method must be 'merges' or 'links'")
        bits, log_q = table.draw(rng, len(het), proposal=True)
        phase = _oriented(g, het, bits)
        try:
            pair = [
                self._sampler.run(h, r, mu, seed=int(rng.bit_generator.random_raw()))
                for h in phase
            ]
        except _tsls.MatchImpossible:
            return DiploidPathProposal(phase, None, log_q, -np.inf)
        weight = sum(x.log_likelihood for x in pair) - log_q
        return DiploidPathProposal(phase, tuple(x.path for x in pair), log_q, weight)


# The functions below run an algorithm once. Each builds the index of the
# tree sequence and the working memory of the algorithm for the one run.


def viterbi(
    ts,
    h,
    recombination,
    mismatch,
    start=0,
    end=None,
    *,
    model="all_nodes",
    prune_threshold=None,
    seed=None,
):
    """
    Run the Viterbi algorithm on a haplotype against a tree sequence, over
    the sites ``[start, end)``, and return the most likely copying path.

    This builds a :class:`tsls.Index` of the tree sequence, with the
    alleles numbered as tskit numbers them, and a :class:`tsls.Viterbi`,
    for the one run. To run more than one haplotype against a tree
    sequence, or to number the alleles in another way, build them once and
    call :meth:`tsls.Viterbi.run`, which also documents the arguments in
    full.

    :param tskit.TreeSequence ts: The tree sequence to match against.
    :param h: The haplotype: an int8 array with an allele index or
        :data:`tsls.MISSING_DATA` for each site.
    :param recombination: The recombination probability at each site: a
        scalar or an array with one entry per site.
    :param mismatch: The probability of each alternative allele at each
        site: a scalar or an array with one entry per site.
    :param int start: The first site to match.
    :param int end: One past the last site to match. The default is the
        number of sites.
    :param str model: The likelihood model, as for :class:`tsls.Viterbi`.
    :param float prune_threshold: As for :meth:`tsls.Viterbi.run`.
    :param int seed: As for :meth:`tsls.Viterbi.run`.
    :return: The :class:`tsls.Path`, with its ``left_min``, ``left_max``
        and ``stats``.
    :raises tsls.MatchImpossible: If no path has a likelihood above zero.
    """
    return Viterbi(Index(ts), model=model).run(
        h,
        recombination,
        mismatch,
        start,
        end,
        prune_threshold=prune_threshold,
        seed=seed,
    )


def viterbi_matrix(
    ts,
    h,
    recombination,
    mismatch,
    start=0,
    end=None,
    *,
    model="all_nodes",
    prune_threshold=None,
    seed=None,
):
    """
    Run the Viterbi algorithm as :func:`tsls.viterbi` does, and also return
    the values stored in the traceback. Every site is processed in full, so
    this is slower than :func:`tsls.viterbi`.

    This builds a :class:`tsls.Index` and a :class:`tsls.Viterbi` for the
    one run: see :func:`tsls.viterbi` and :meth:`tsls.Viterbi.run_matrix`.
    The arguments are those of :func:`tsls.viterbi`.

    :return: A named tuple ``(path, matrix)``: the :class:`tsls.Path`
        that :func:`tsls.viterbi` returns, and the
        :class:`tsls.CompressedMatrix` of the values stored in the
        traceback.
    :raises tsls.MatchImpossible: If no path has a likelihood above zero.
    """
    return Viterbi(Index(ts), model=model).run_matrix(
        h,
        recombination,
        mismatch,
        start,
        end,
        prune_threshold=prune_threshold,
        seed=seed,
    )


def log_likelihood(
    ts, h, recombination, mismatch, start=0, end=None, *, model="all_nodes"
):
    """
    Return the haploid log likelihood over sites ``[start, end)``.

    This builds a :class:`tsls.Index` and a :class:`tsls.LogLikelihood`.
    For repeated calculations, build them once and call
    :meth:`tsls.LogLikelihood.run`.

    :param tskit.TreeSequence ts: The tree sequence to match against.
    :param h: The haplotype, as for :func:`tsls.viterbi`.
    :param recombination: The recombination probability at each site.
    :param mismatch: The probability of each alternative allele at each site.
    :param int start: The first site to match.
    :param int end: One past the last site. The default is the number of sites.
    :param str model: The likelihood model, as for :class:`tsls.Viterbi`.
    :return: The log sum of path weights.
    :raises tsls.MatchImpossible: If every path has zero weight.
    """
    return LogLikelihood(Index(ts), model=model).run(
        h, recombination, mismatch, start, end
    )


def sample_path(
    ts, h, recombination, mismatch, start=0, end=None, *, seed, model="all_nodes"
):
    """
    Draw a copying path for a haplotype against a tree sequence, over the
    sites ``[start, end)``, from the posterior distribution of the paths.

    This builds a :class:`tsls.Index` and a :class:`tsls.PathSampler` for
    the one draw: see :func:`tsls.viterbi`. To draw more than one path,
    build them once and call :meth:`tsls.PathSampler.run`.

    :param tskit.TreeSequence ts: The tree sequence to match against.
    :param h: The haplotype, as for :func:`tsls.viterbi`.
    :param recombination: The recombination probability at each site.
    :param mismatch: The probability of each alternative allele at each site.
    :param int start: The first site to match.
    :param int end: One past the last site. The default is the number of sites.
    :param int seed: An unsigned 64-bit seed for reproducible draws.
    :param str model: The likelihood model, as for :class:`tsls.Viterbi`.
    :return: A named tuple ``(path, log_likelihood)``: the
        :class:`tsls.Path`, and the log likelihood of the haplotype over
        ``[start, end)``, as for :meth:`tsls.PathSampler.run`.
    :raises tsls.MatchImpossible: If the haplotype has zero likelihood.
    """
    return PathSampler(Index(ts), model=model).run(
        h, recombination, mismatch, start, end, seed=seed
    )


def forward(ts, h, recombination, mismatch, *, model="all_nodes"):
    """
    Run the forward algorithm on a haplotype against a tree sequence.

    This builds a :class:`tsls.Index` and a :class:`tsls.Forward` for the
    one run: see :func:`tsls.viterbi`. To run more than one haplotype,
    build them once and call :meth:`tsls.Forward.run`.

    :param tskit.TreeSequence ts: The tree sequence to match against.
    :param h: The haplotype, as for :func:`tsls.viterbi`.
    :param recombination: The recombination probability at each site.
    :param mismatch: The probability of each alternative allele at each site.
    :param str model: The likelihood model, as for :class:`tsls.Viterbi`.
    :return: The :class:`tsls.CompressedMatrix` of forward values, scaled
        at each site.
    :raises tsls.MatchImpossible: If the haplotype has a likelihood of zero.
    """
    return Forward(Index(ts), model=model).run(h, recombination, mismatch)


def backward(ts, h, recombination, mismatch, normalisation_factor, *, model="all_nodes"):
    """
    Run the backward algorithm on a haplotype against a tree sequence,
    scaled by the normalisation factors of its forward matrix.

    This builds a :class:`tsls.Index` and a :class:`tsls.Backward` for the
    one run: see :func:`tsls.viterbi`. To run more than one haplotype,
    build them once and call :meth:`tsls.Backward.run`.

    :param tskit.TreeSequence ts: The tree sequence to match against.
    :param h: The haplotype, as for :func:`tsls.viterbi`.
    :param recombination: The recombination probability at each site.
    :param mismatch: The probability of each alternative allele at each site.
    :param normalisation_factor: The ``normalisation_factor`` array of the
        :class:`tsls.CompressedMatrix` that :func:`tsls.forward` returned
        for the same tree sequence, haplotype, probabilities and model.
        Nothing checks that it is.
    :param str model: The likelihood model, as for :class:`tsls.Viterbi`.
    :return: The :class:`tsls.CompressedMatrix` of backward probabilities.
    """
    return Backward(Index(ts), model=model).run(
        h, recombination, mismatch, normalisation_factor
    )


def allele_probabilities(ts, h, recombination, mismatch, *, model="all_nodes"):
    """
    Return the probability that each site of a haplotype was copied from a
    node of a tree sequence with each allele, given the alleles of the
    haplotype.

    This builds a :class:`tsls.Index` and a
    :class:`tsls.AlleleProbabilities` for the one run: see
    :func:`tsls.viterbi`. To run more than one haplotype, build them once
    and call :meth:`tsls.AlleleProbabilities.run`, which also documents the
    result in full.

    :param tskit.TreeSequence ts: The tree sequence to match against.
    :param h: The haplotype, as for :func:`tsls.viterbi`.
    :param recombination: The recombination probability at each site.
    :param mismatch: The probability of each alternative allele at each site.
    :param str model: The likelihood model, as for :class:`tsls.Viterbi`.
    :return: A tuple ``(probabilities, normalisation_factor)``:
        ``probabilities[j, a]`` is the probability that site ``j`` was
        copied from a node with allele ``a``, and ``normalisation_factor``
        is the array that :func:`tsls.forward` gives for the haplotype.
    :raises tsls.MatchImpossible: If the haplotype has a likelihood of zero.
    """
    return AlleleProbabilities(Index(ts), model=model).run(h, recombination, mismatch)


def diploid(ts, genotypes, recombination, mismatch, *, model="all_nodes", rank=4):
    """
    Impute and phase an unphased genotype vector against a tree sequence.

    This builds a :class:`tsls.Index` and a :class:`tsls.Diploid` for
    one run. See :meth:`tsls.Diploid.run` for the inputs and result.
    The likelihood model defaults to ``all_nodes``. The ``rank`` cap
    is a positive power of two (default 4) giving the maximum number of
    donor vector pairs per direction. See :ref:`sec_diploid_rank`.
    """
    return Diploid(Index(ts), model=model).run(
        genotypes, recombination, mismatch, rank=rank
    )


class ViterbiManager:
    """
    Runs matches against a :class:`tsls.Index` in worker threads. Each
    match is given a :class:`tsls.Viterbi` that no other match is using. The
    Viterbis are kept between matches, so that their working memory is
    allocated once, and the traceback memory that they hold can be limited.

    .. code-block:: python

        def run_match(viterbi, h):
            return viterbi.run(h, recombination, mismatch)

        with tsls.ViterbiManager(index, num_threads=8) as manager:
            for match in manager.run(run_match, haplotypes):
                ...

    The manager is a context manager, which calls :meth:`close` at the end
    of the ``with`` block to stop the threads and free the Viterbis.

    With a ``memory_limit``, a match is not started while the Viterbis hold
    more than the limit in total and another match is running, and a Viterbi
    frees its traceback memory when it ends or is about to start a match
    over the limit. Below the limit, nothing is freed. The limit holds back
    new matches, and not the ones that are running, so the total can go
    over it while they finish. A match always starts when no other is
    running, so one match can take more than the limit, and a limit that is
    too small runs the matches one at a time. The limit applies to the
    ``total_memory`` of each :class:`tsls.Viterbi`, which is not available on
    Windows: there, any limit runs the matches one at a time.

    :param tsls.Index index: The index of the tree sequence to match
        against.
    :param str model: The likelihood model of the Viterbis, as for
        :class:`tsls.Viterbi`.
    :param int num_threads: The number of worker threads. The default is 0,
        which runs the matches in the calling thread.
    :param int memory_limit: The limit on the traceback memory of the Viterbis,
        in bytes. The default is no limit.

    The attributes of a ViterbiManager are:

    - ``index``: the :class:`tsls.Index`.
    - ``model``: the name of the likelihood model.
    - ``num_threads``: the number of worker threads.
    - ``memory_limit``: the memory limit, or None.
    - ``total_memory``: the sum of the ``total_memory`` of its Viterbis.
    """

    def __init__(self, index, *, model="all_nodes", num_threads=0, memory_limit=None):
        if not isinstance(index, Index):
            raise TypeError("index must be a tsls.Index")
        _model_code(model)
        if num_threads < 0:
            raise ValueError("num_threads must be at least 0")
        if memory_limit is not None and memory_limit < 0:
            raise ValueError("memory_limit must be at least 0")
        self.index = index
        self.model = model
        self.num_threads = num_threads
        self.memory_limit = memory_limit
        self._executor = None
        if num_threads > 0:
            self._executor = concurrent.futures.ThreadPoolExecutor(
                num_threads, thread_name_prefix="tsls-match"
            )
        self._closed = False
        # Guards the fields below, and the memory of the Viterbis that are not
        # running. Matches waiting for memory are notified when one ends.
        self._condition = threading.Condition()
        # All the Viterbis, which are made as they are needed, and the ones
        # that no match is using.
        self._viterbis = []
        self._idle = []
        self._num_running = 0

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def close(self):
        """
        Stop the worker threads and free the Viterbis, after the matches that
        are running have ended. The manager cannot be used afterwards.
        """
        self._closed = True
        if self._executor is not None:
            self._executor.shutdown(cancel_futures=True)
        self._viterbis.clear()
        self._idle.clear()

    @property
    def total_memory(self):
        return sum(viterbi.total_memory for viterbi in self._viterbis)

    def _over_limit(self):
        return self.memory_limit is not None and self.total_memory > self.memory_limit

    def _match(self, function, item):
        """
        Return the value of the function for the item, called with a Viterbi
        that no other match is using, when the memory limit allows the
        match to start.
        """
        with self._condition:
            if len(self._idle) > 0:
                viterbi = self._idle.pop()
            else:
                viterbi = Viterbi(self.index, model=self.model)
                self._viterbis.append(viterbi)
            if self._over_limit():
                viterbi._release_memory()
                while self._over_limit() and self._num_running > 0:
                    logger.debug("Over memory limit: match waiting")
                    self._condition.wait()
            self._num_running += 1
        try:
            return function(viterbi, item)
        finally:
            with self._condition:
                self._num_running -= 1
                if self._over_limit():
                    viterbi._release_memory()
                self._idle.append(viterbi)
                self._condition.notify_all()

    def run(self, function, work):
        """
        Run ``function(viterbi, item)`` for each item of work, and return an
        iterator over the values that it returns, **in the order that the
        matches finish**. The function is called in a worker thread with a
        :class:`tsls.Viterbi`, which it can run any number of times, and must
        not use after it returns. To tell the results apart, return the
        item or its key with the result.

        The work is any iterable. It is read in the calling thread, and at
        most ``2 * num_threads`` items ahead of the results that have been
        consumed, so a generator is consumed as the matches are run.

        If the function or the work raises an exception, it is raised here
        when the matches that are running have ended: their results are
        lost, and the matches that have not started are not run. Closing
        the iterator early stops the run in the same way. The manager can
        be used again afterwards.

        :param function: The function to call for each item, with a
            Viterbi and the item.
        :param work: An iterable of the items.
        :return: An iterator over the values returned by the function.
        """
        if self._closed:
            raise RuntimeError("The ViterbiManager is closed")
        if self._executor is None:
            for item in work:
                yield self._match(function, item)
            return
        work = iter(work)
        # Each future is put on the queue when its match ends or is
        # cancelled.
        done = queue.SimpleQueue()
        pending = set()
        # A match is kept waiting for each thread, so that a thread does
        # not wait for the results to be consumed.
        max_pending = 2 * self.num_threads
        try:
            while True:
                for item in itertools.islice(work, max_pending - len(pending)):
                    future = self._executor.submit(self._match, function, item)
                    future.add_done_callback(done.put)
                    pending.add(future)
                if len(pending) == 0:
                    break
                future = done.get()
                pending.remove(future)
                yield future.result()
        finally:
            for future in pending:
                future.cancel()
            for _ in pending:
                done.get()
