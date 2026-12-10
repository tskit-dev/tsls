"""
Run tsls's Viterbi algorithm on the benchmark workloads.

A Matcher is set up once for a tree sequence and model parameters, and its
match(h, start, end) method runs Viterbi for one query haplotype over sites
[start, end), returning the (left, right, parent, matched, stats) tuple:

- left, right, parent: the copying path as arrays of genome coordinates
  and node IDs, in left-to-right order;
- matched: the haplotype of the path at each site;
- stats: the statistics of the run (memory, traceback and list sizes).

Model parameters
----------------
The model dicts give rho and weight_by_n as tsinfer's engine took them.
With weight_by_n=False, as in sc2ts, rho is the odds of switching to a
given node, and tsls is given r = tsls.recombination_probability(rho, n),
which has the same Viterbi paths (see docs/likelihood_model.md). Here n
is the number of nodes of the tsls model: all the nodes of the tree
sequence for "all_nodes", and those in the tree at each site for the
others, so that the odds are the same in every model. With
weight_by_n=True, rho is the recombination probability whatever the
model, as in tsinfer, and so the models differ. rho can
also be an array of per-site probabilities (tsls.recombination_probabilities),
as tsinfer computes from a recombination rate or genetic map. We choose
rho as sc2ts does (solve_num_mismatches), so that k mismatches cost about
the same as one recombination.

tsinfer and sc2ts trees have a vestigial root, node 0, above node 1. We
remove node 0's edges so that it is never copied, which makes node IDs the
same as in the paths tsinfer found.
"""

import numpy as np
import tsls

ALLELES = ("A", "C", "G", "T")
MISSING = -1


def solve_num_mismatches(k, num_alleles=4):
    """
    Return the (mu, rho) tuple such that k mismatches have about the same
    likelihood as a single recombination, with recombination probabilities
    not weighted by n. Copied from sc2ts.inference.solve_num_mismatches.
    """
    assert k > 1
    assert num_alleles > 1
    mu = 0.0125
    denom = mu**k + (1 - (num_alleles - 1) * mu) ** k
    rho = mu**k / denom
    # Add a tiny bit of extra mass so that we deterministically recombine
    rho += rho * 0.1
    rho = max(rho, 1e-200)
    return mu, rho


def path_log_likelihood(h, num_segments, matched, mu, rho):
    """
    Return the log likelihood of a path with the specified number of segments
    and matched haplotype under the unweighted model, dropping the constant
    factors for staying on the same node. Missing sites count as matches, as
    in the engines.
    """
    num_alleles = len(ALLELES)
    non_missing = h != MISSING
    num_mismatches = np.sum(h[non_missing] != matched[non_missing])
    return (
        (num_segments - 1) * np.log(rho)
        + num_mismatches * np.log(mu)
        + (len(h) - num_mismatches) * np.log(1 - (num_alleles - 1) * mu)
    )


def site_num_alleles(ts, alleles):
    """
    Return the number of alleles at each site, as the engines count them for
    the emission probabilities: the number of alleles if a list is given,
    and otherwise the distinct states at the site, with at least 2.
    """
    if alleles is not None:
        return np.full(ts.num_sites, len(alleles))
    num_alleles = np.zeros(ts.num_sites, dtype=int)
    for site in ts.sites():
        states = {site.ancestral_state} | {m.derived_state for m in site.mutations}
        num_alleles[site.id] = max(2, len(states))
    return num_alleles


class NodeSpans:
    """
    The intervals over which each node of a tree sequence is in the tree:
    those of the edges that it is the parent or the child of.
    """

    def __init__(self, ts):
        node = np.concatenate([ts.edges_parent, ts.edges_child])
        left = np.concatenate([ts.edges_left, ts.edges_left])
        right = np.concatenate([ts.edges_right, ts.edges_right])
        order = np.lexsort((left, node))
        self.node = node[order]
        self.left = left[order]
        self.right = right[order]

    def in_every_tree(self, u, a, b):
        """
        Return whether node u is in every tree from the tree at position a
        to the tree at position b, where a <= b.
        """
        start, stop = np.searchsorted(self.node, [u, u + 1])
        left = self.left[start:stop]
        right = self.right[start:stop]
        keep = (right > a) & (left <= b)
        left, right = left[keep], right[keep]
        if len(left) == 0 or left[0] > a:
            return False
        # The intervals are in order of their left ends, so there is a gap
        # where one starts after the end of all of those before it
        covered = np.maximum.accumulate(right)
        return bool(np.all(left[1:] <= covered[:-1]) and covered[-1] > b)


def model_path_log_likelihood(
    h,
    matched,
    left,
    positions,
    start,
    end,
    *,
    rho,
    mu,
    n,
    num_alleles,
    parent=None,
    spans=None,
):
    """
    Return the log likelihood of a Viterbi path over sites [start, end)
    under the engines' model, with per-site rates: a switch at a site has
    probability rho / n, staying has probability 1 - rho + rho / n, and
    the emission is 1 - (A - 1) mu for a match (or missing data) and mu for
    a mismatch, where A is the number of alleles at the site. n is one
    number or an array with one for each site (Matcher.num_nodes). left
    holds the left coordinates of the path's segments; each one after the
    first is the position of a site at which the path switches. The initial
    probability is the same for every path and is left out.

    In the "conserving" model, a switch out of a node that is not in every
    tree from the site before is forced, and has probability 1 / n. Give
    parent, the node of each segment in the order of left, and spans, the
    NodeSpans of the tree sequence matched against, to score a path in that
    model. Without them every switch has probability rho / n.
    """
    sites = np.arange(start, end)
    left = np.asarray(left)
    switch = np.isin(positions[sites], left[1:])
    switch[0] = False
    rho = rho[sites]
    n = np.broadcast_to(n, positions.shape)[sites]
    stay = np.log(1 - rho + rho / n)
    with np.errstate(divide="ignore"):
        # A switch that is not forced has no probability where rho is 0
        switched = np.log(rho / n)
    if spans is not None:
        for k in range(1, len(left)):
            j = np.searchsorted(positions, left[k])
            if start < j < end and not spans.in_every_tree(
                parent[k - 1], positions[j - 1], positions[j]
            ):
                switched[j - start] = -np.log(n[j - start])
    transition = np.where(switch, switched, stay)
    transition[0] = 0
    mu = mu[sites]
    hs = h[sites]
    match = (hs == MISSING) | (hs == matched[sites])
    emission = np.where(match, np.log(1 - (num_alleles[sites] - 1) * mu), np.log(mu))
    return float(np.sum(transition) + np.sum(emission))


def path_haplotype(ts, left, right, parent, alleles=ALLELES):
    """
    Return the haplotype obtained by copying the specified path through the
    specified tree sequence, with states encoded as indexes into alleles, or
    as tskit numbers them if alleles is None.
    """
    nodes, index = np.unique(parent, return_inverse=True)
    G = ts.genotype_matrix(samples=nodes, isolated_as_missing=False, alleles=alleles)
    segment = np.searchsorted(left, ts.sites_position, side="right") - 1
    assert np.all(ts.sites_position < right[segment])
    return G[np.arange(ts.num_sites), index[segment]].astype(np.int8)


class Matcher:
    """
    tsls with the specified model. If mismatch_threshold is specified, nodes
    are pruned below the exact threshold for that many mismatches
    (tsls.path_threshold), which finds an optimal path if one has at most k
    mismatches and no switches, as sc2ts's first matching passes do.

    model is the model of the tsls.Viterbi, or None for its default. num_nodes
    is the number of nodes that a recombination chooses among in the model:
    a number, or an array with one for each site. spans is the NodeSpans of
    the tree sequence matched against in the "conserving" model, and None
    in the others.

    By default, states are encoded as indexes into ALLELES. If alleles is
    None, they are numbered at each site as tskit does, which for tsinfer's
    data is ancestral 0 and derived 1.
    """

    def __init__(
        self,
        ts,
        *,
        mu,
        rho,
        mismatch_threshold=None,
        weight_by_n=False,
        alleles=ALLELES,
        model=None,
    ):
        self.num_sites = ts.num_sites
        self.mu = mu
        self.rho = rho
        self.model = model
        tables = ts.dump_tables()
        tables.edges.keep_rows(tables.edges.parent != 0)
        self.reference = tsls.Index(tables.tree_sequence(), alleles=alleles)
        if model is None or model == "all_nodes":
            self.num_nodes = ts.num_nodes
        else:
            self.num_nodes = self.reference.num_tree_nodes
        # To score the forced switches of a path (model_path_log_likelihood)
        self.spans = None
        if model == "conserving":
            self.spans = NodeSpans(self.reference.ts)
        # rho can be a per-site array, as from a recombination map
        recombination = np.array(
            np.broadcast_to(np.asarray(rho, dtype=float), (ts.num_sites,))
        )
        if not weight_by_n:
            recombination = tsls.recombination_probability(recombination, self.num_nodes)
        self.recombination = recombination
        self.mismatch = np.full(ts.num_sites, mu)
        self.prune_threshold = None
        if mismatch_threshold is not None:
            self.prune_threshold = tsls.path_threshold(
                mismatch_threshold, self.mismatch, site_num_alleles(ts, alleles)
            )

    def make_viterbi(self):
        if self.model is None:
            return tsls.Viterbi(self.reference)
        return tsls.Viterbi(self.reference, model=self.model)

    def viterbi(self, viterbi, h, start=0, end=None, sparse_min_sites=None):
        """
        Run the specified tsls.Viterbi with the parameters of the model,
        and return the tsls.Path.
        """
        return viterbi.run(
            h,
            self.recombination,
            self.mismatch,
            start,
            end,
            prune_threshold=self.prune_threshold,
            sparse_min_sites=sparse_min_sites,
        )

    def match(self, h, start=0, end=None):
        """
        Match the specified haplotype over the sites from start to end
        (exclusive). The path covers only these sites.
        """
        # A new Viterbi for each match, as tsinfer and sc2ts make them
        viterbi = self.make_viterbi()
        match = self.viterbi(viterbi, h.astype(np.int8), start, end)
        stats = {
            "total_memory": viterbi.total_memory,
            "mean_traceback_size": match.stats.mean_traceback_size,
            "mean_num_values": match.stats.mean_num_values,
            "num_sparse_sites": match.stats.num_sparse_sites,
        }
        return (
            match.left[::-1].copy(),
            match.right[::-1].copy(),
            match.parent[::-1].copy(),
            match.matched_haplotype,
            stats,
        )
