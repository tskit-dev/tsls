"""
Tests for the tsls HMM engine on small hand-built examples, compared with
the matrix-based reference implementation in reference.py.
"""

import concurrent.futures
import dataclasses
import itertools

import msprime
import numpy as np
import pytest
import tskit

import _tsls
import reference
import tsls
from tsls.matching import _hmm_tables

ACGT = ["A", "C", "G", "T"]


def finalise(tables):
    tables.sort()
    tables.build_index()
    tables.compute_mutation_parents()
    return tables.tree_sequence()


def add_mutations(tables, mutations):
    """
    Add sites and mutations from a list of (position, ancestral_state,
    [(node, derived_state), ...]) tuples, with mutations on the same node
    listed oldest first.
    """
    for position, ancestral_state, site_mutations in mutations:
        site = tables.sites.add_row(position=position, ancestral_state=ancestral_state)
        for node, derived_state in site_mutations:
            tables.mutations.add_row(site=site, node=node, derived_state=derived_state)


def single_tree_ts():
    # 2.00┊    6    ┊
    #     ┊  ┏━┻━┓  ┊
    # 1.00┊  4   5  ┊
    #     ┊ ┏┻┓ ┏┻┓ ┊
    # 0.00┊ 0 1 2 3 ┊
    #     0         8
    tables = tskit.Tree.generate_balanced(4, span=8).tree_sequence.dump_tables()
    add_mutations(
        tables,
        [
            # Recurrent mutations and a non-zero ancestral state
            (1, "G", [(0, "T"), (3, "T")]),
            # A back mutation
            (3, "A", [(4, "C"), (1, "A")]),
            # Three different derived states
            (5, "T", [(0, "A"), (2, "C"), (3, "G")]),
            # Stacked mutations on the same node, and one on the root
            (7, "C", [(6, "G"), (2, "A"), (2, "T")]),
        ],
    )
    return finalise(tables)


def two_tree_ts():
    # Node 4 is only in the left tree and node 7 only in the right tree.
    #
    # 3.00┊     6   ┊    6    ┊
    #     ┊   ┏━┻┓  ┊   ┏┻━┓  ┊
    # 2.00┊   5  ┃  ┊   5  ┃  ┊
    #     ┊  ┏┻┓ ┃  ┊ ┏━┻┓ ┃  ┊
    # 1.50┊  ┃ ┃ ┃  ┊ ┃  7 ┃  ┊
    #     ┊  ┃ ┃ ┃  ┊ ┃ ┏┻┓┃  ┊
    # 1.00┊  4 ┃ ┃  ┊ ┃ ┃ ┃┃  ┊
    #     ┊ ┏┻┓┃ ┃  ┊ ┃ ┃ ┃┃  ┊
    # 0.00┊ 0 1 2 3 ┊ 0 1 2 3 ┊
    #     0        10        20
    tables = tskit.TableCollection(sequence_length=20)
    for t in [0, 0, 0, 0, 1, 2, 3, 1.5]:
        tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE if t == 0 else 0, time=t)
    for left, right, parent, child in [
        (0, 10, 4, 0),
        (0, 10, 4, 1),
        (0, 10, 5, 4),
        (0, 10, 5, 2),
        (0, 20, 6, 5),
        (0, 20, 6, 3),
        (10, 20, 7, 1),
        (10, 20, 7, 2),
        (10, 20, 5, 0),
        (10, 20, 5, 7),
    ]:
        tables.edges.add_row(left, right, parent, child)
    add_mutations(
        tables,
        [
            (2, "A", [(4, "C")]),
            (5, "A", [(0, "G"), (2, "T")]),
            (8, "A", [(5, "C"), (1, "A")]),
            (12, "T", [(7, "G")]),
            (15, "C", [(0, "T"), (3, "T")]),
            (18, "G", [(6, "C")]),
        ],
    )
    return finalise(tables)


def forest_ts():
    # Two roots on [0, 5), joined by node 6 on [5, 10). Node 4 is a unary
    # root on [0, 5), node 5 is isolated, and node 6 is only in the right
    # tree.
    #
    # 3.00┊         ┊    6    ┊
    #     ┊         ┊  ┏━┻━┓  ┊
    # 2.00┊       4 ┊  ┃   4  ┊
    #     ┊       ┃ ┊  ┃   ┃  ┊
    # 1.00┊   3   ┃ ┊  3   ┃  ┊
    #     ┊  ┏┻┓  ┃ ┊ ┏┻┓  ┃  ┊
    # 0.00┊  0 1  2 ┊ 0 1  2  ┊
    #     0         5        10
    tables = tskit.TableCollection(sequence_length=10)
    for t in [0, 0, 0, 1, 2, 4, 3]:
        tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE if t == 0 else 0, time=t)
    for left, right, parent, child in [
        (0, 10, 3, 0),
        (0, 10, 3, 1),
        (0, 10, 4, 2),
        (5, 10, 6, 3),
        (5, 10, 6, 4),
    ]:
        tables.edges.add_row(left, right, parent, child)
    add_mutations(
        tables,
        [
            (1, "A", [(3, "C"), (2, "G")]),
            (3, "C", [(4, "A")]),
            (4, "T", []),
            (6, "G", [(0, "A"), (4, "T")]),
            (8, "A", [(6, "T"), (1, "A")]),
        ],
    )
    return finalise(tables)


def isolated_root_ts():
    # The sc2ts convention: node 0 is an isolated vestigial root above the
    # root node 1 (in tsinfer, node 0 is joined to node 1 by an edge, which
    # is removed before matching). Nodes 1, 2 and 4 are internal samples.
    #
    # 3.00┊    1    ┊    1    ┊
    #     ┊  ┏━┻━┓  ┊  ┏━╋━┓  ┊
    # 2.00┊  2   ┃  ┊  2 ┃ ┃  ┊
    #     ┊ ┏┻┓  ┃  ┊  ┃ ┃ ┃  ┊
    # 1.00┊ 3 4  ┃  ┊  3 4 ┃  ┊
    #     ┊   ┃  ┃  ┊    ┃ ┃  ┊
    # 0.00┊   5  6  ┊    5 6  ┊
    #     0         6        12
    tables = tskit.TableCollection(sequence_length=12)
    flags = tskit.NODE_IS_SAMPLE
    for f, t in [(0, 4), (flags, 3), (flags, 2), (flags, 1), (flags, 1)]:
        tables.nodes.add_row(flags=f, time=t)
    tables.nodes.add_row(flags=flags, time=0)
    tables.nodes.add_row(flags=flags, time=0)
    for left, right, parent, child in [
        (0, 12, 1, 2),
        (0, 12, 1, 6),
        (0, 12, 2, 3),
        (0, 6, 2, 4),
        (6, 12, 1, 4),
        (0, 12, 4, 5),
    ]:
        tables.edges.add_row(left, right, parent, child)
    add_mutations(
        tables,
        [
            (1, "A", [(2, "C")]),
            (3, "G", [(4, "T"), (6, "T")]),
            (5, "C", [(3, "A")]),
            (7, "T", [(5, "G")]),
            (9, "A", [(4, "-")]),
            (11, "C", [(1, "G"), (6, "C")]),
        ],
    )
    return finalise(tables)


def gap_ts():
    # Node 3 is in the left and right trees but not in the middle tree, which
    # has no sites, so copying node 3 across the middle tree requires a
    # recombination. Node 4 is only in the middle tree, and so is never a
    # state at a site.
    #
    # 2.00┊    5    ┊    5    ┊    5    ┊
    #     ┊  ┏━┻┓   ┊  ┏━┻┓   ┊  ┏━┻┓   ┊
    # 1.50┊  ┃  ┃   ┊  4  ┃   ┊  ┃  ┃   ┊
    #     ┊  ┃  ┃   ┊ ┏┻┓ ┃   ┊  ┃  ┃   ┊
    # 1.00┊  3  ┃   ┊ ┃ ┃ ┃   ┊  3  ┃   ┊
    #     ┊ ┏┻┓ ┃   ┊ ┃ ┃ ┃   ┊ ┏┻┓ ┃   ┊
    # 0.00┊ 0 1 2   ┊ 0 1 2   ┊ 0 1 2   ┊
    #     0         4         8        12
    tables = tskit.TableCollection(sequence_length=12)
    for t in [0, 0, 0, 1, 1.5, 2]:
        tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE if t == 0 else 0, time=t)
    for left, right, parent, child in [
        (0, 4, 3, 0),
        (0, 4, 3, 1),
        (8, 12, 3, 0),
        (8, 12, 3, 1),
        (4, 8, 4, 0),
        (4, 8, 4, 1),
        (0, 4, 5, 3),
        (8, 12, 5, 3),
        (4, 8, 5, 4),
        (0, 12, 5, 2),
    ]:
        tables.edges.add_row(left, right, parent, child)
    add_mutations(
        tables,
        [
            (1, "A", [(3, "C")]),
            (3, "G", [(0, "T"), (2, "A")]),
            (9, "T", [(3, "G"), (1, "A")]),
            (11, "C", [(5, "A"), (0, "G")]),
        ],
    )
    return finalise(tables)


EXAMPLES = {
    "single_tree": single_tree_ts,
    "two_trees": two_tree_ts,
    "forest": forest_ts,
    "isolated_root": isolated_root_ts,
    "gap": gap_ts,
}
ALLELES = ACGT + ["-"]
PARAMS = [(1e-2, 1e-2), (0.2, 0.05), (1e-4, 1e-3)]
# How the recombination parameter is given: as the probability r, or as the
# switch odds q (the recombination of an engine that does not divide by n,
# as sc2ts uses)
RATES = ["probability", "odds"]
# An sparse_min_sites that no tree reaches, so that Viterbi processes every
# site in full
FULL = 2**31 - 1


def model_rho(ts, rho, rate):
    """
    Return the recombination probability for the specified parameter.
    """
    if rate == "probability":
        return rho
    return tsls.recombination_probability(rho, ts.num_nodes)


def queries(ts, A, present):
    """
    Return a list of query haplotypes: the haplotypes of all nodes that are
    in every tree, plus some random haplotypes, with and without missing
    data.
    """
    rng = np.random.default_rng(42)
    H = [A[:, u] for u in range(ts.num_nodes) if np.all(present[:, u])]
    num_alleles = len(ALLELES)
    for _ in range(3):
        H.append(rng.integers(0, num_alleles, size=ts.num_sites).astype(np.int8))
    for h in list(H[:3]):
        h = h.copy()
        h[rng.integers(0, ts.num_sites)] = -1
        H.append(h)
    h = H[0].copy()
    h[0] = -1
    h[-1] = -1
    H.append(h)
    return [np.asarray(h, dtype=np.int8) for h in H]


# The classes that take extended_checks, which AlleleProbabilities does not
ALGORITHMS = [tsls.Viterbi, tsls.Forward, tsls.Backward, tsls.PathSampler]


def make_matcher(ts):
    return tsls.Viterbi(tsls.Index(ts, alleles=ALLELES), extended_checks=True)


def make_forward(ts):
    return tsls.Forward(tsls.Index(ts, alleles=ALLELES), extended_checks=True)


def make_allele_probabilities(ts):
    return tsls.AlleleProbabilities(tsls.Index(ts, alleles=ALLELES))


def check_allele_probabilities(index, h, rho, mu, A, F, B, c, *, rtol=1e-12):
    """
    Check the results of an AlleleProbabilities for
    the haplotype against the forward and backward values F and B and the
    normalisation factors c of the reference: the probability of an allele at
    a site is the sum of F * B over the nodes that have it.
    """
    Q, norm = tsls.AlleleProbabilities(index).run(h, rho, mu)
    num_alleles = int(np.max(index.num_alleles))
    assert Q.dtype == np.float64
    assert Q.shape == (len(A), num_alleles)
    assert norm.dtype == np.float64
    np.testing.assert_allclose(norm, c, rtol=rtol)
    expected = np.zeros_like(Q)
    for allele in range(num_alleles):
        expected[:, allele] = np.sum(np.where(A == allele, F * B, 0), axis=1)
    np.testing.assert_allclose(Q, expected, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(np.sum(Q, axis=1), 1)
    return Q


def assert_matches_equal(match1, match2):
    """
    Check that two Paths have the same path and matched haplotype.
    """
    for attr in [
        "left",
        "right",
        "parent",
        "left_min",
        "left_max",
        "matched_haplotype",
    ]:
        np.testing.assert_array_equal(getattr(match1, attr), getattr(match2, attr))


def path_by_site(ts, left, right, parent, start=0, end=None):
    """
    Return the node copied at each site in [start, end), from a path in any
    order.
    """
    if end is None:
        end = ts.num_sites
    index = np.argsort(left)
    left, right, parent = left[index], right[index], parent[index]
    position = ts.sites_position
    assert left[0] == (0 if start == 0 else position[start])
    assert right[-1] == (ts.sequence_length if end == ts.num_sites else position[end])
    np.testing.assert_array_equal(left[1:], right[:-1])
    segment = np.searchsorted(left, position[start:end], side="right") - 1
    return parent[segment]


def check_breakpoint_ranges(ts, match, args, start=0, *, forced=False):
    """
    Check the left_min and left_max of the Path against the
    reference and return the number of breakpoints that can move, where
    args are the arguments of the reference from A to n for the sites
    matched, the first of which is start, and forced is the reference's
    argument of that name.
    """
    position = ts.sites_position
    order = np.argsort(match.left)
    left = match.left[order]
    left_min = match.left_min[order]
    left_max = match.left_max[order]
    end = start + len(args[0])
    path = path_by_site(ts, match.left, match.right, match.parent, start, end)
    # The first site of each segment within the sites matched
    bounds = list(np.searchsorted(position, left) - start) + [end - start]
    bounds[0] = 0
    assert left_min[0] == left[0]
    assert left_max[0] == left[0]
    num_moving = 0
    for j in range(1, len(left)):
        lo, hi = reference.breakpoint_range(
            *args, path, bounds[j - 1], bounds[j], bounds[j + 1], forced=forced
        )
        assert left_min[j] == position[start + lo]
        assert left_max[j] == position[start + hi]
        num_moving += lo != hi
    return num_moving


@pytest.fixture(scope="module", params=list(EXAMPLES))
def example(request):
    ts = EXAMPLES[request.param]()
    A, present, continuous = reference.node_states(ts, ALLELES)
    return ts, A, present, continuous


class TestExamples:
    def test_node_states(self, example):
        ts, A, present, continuous = example
        G = ts.genotype_matrix(isolated_as_missing=False, alleles=tuple(ALLELES))
        np.testing.assert_array_equal(A[:, ts.samples()], G)
        assert np.any(np.bincount(ts.mutations_site) > 1)


class TestNumTreeNodes:
    """
    Index.num_tree_nodes is the number of nodes in the tree at each site:
    the nodes with a parent or at least one child there.
    """

    def test_examples(self, example):
        ts, _, present, _ = example
        np.testing.assert_array_equal(
            tsls.Index(ts).num_tree_nodes, np.sum(present, axis=1)
        )

    def test_isolated_node(self):
        # Node 0 is in no tree
        ts = isolated_root_ts()
        assert list(tsls.Index(ts).num_tree_nodes) == [6] * ts.num_sites

    def test_tree_without_sites(self):
        # Node 4 is only in the middle tree, which has no sites
        ts = gap_ts()
        assert list(tsls.Index(ts).num_tree_nodes) == [5] * ts.num_sites

    def test_empty_tree(self):
        # No node is in the middle tree, and node 3 is only in the last
        tables = tskit.TableCollection(sequence_length=12)
        for time in [0, 0, 1, 2]:
            tables.nodes.add_row(
                flags=tskit.NODE_IS_SAMPLE if time == 0 else 0, time=time
            )
        for left, right, parent, child in [
            (0, 4, 2, 0),
            (0, 4, 2, 1),
            (8, 12, 2, 0),
            (8, 12, 2, 1),
            (8, 12, 3, 2),
        ]:
            tables.edges.add_row(left, right, parent, child)
        # Sites on the breakpoints, and on either side of them
        for position in [0, 3, 4, 7, 8, 11]:
            tables.sites.add_row(position=position, ancestral_state="A")
        ts = finalise(tables)
        assert ts.num_trees == 3
        assert list(tsls.Index(ts).num_tree_nodes) == [3, 3, 0, 0, 4, 4]

    @pytest.mark.parametrize("seed", [1, 2, 3])
    def test_nodes_entering_and_leaving(self, seed):
        ts = wright_fisher_ts(seed, num_trees_hint=60)
        _, present, _ = reference.node_states(ts, ALLELES)
        num_tree_nodes = tsls.Index(ts).num_tree_nodes
        assert len(set(num_tree_nodes)) > 2
        assert np.all(num_tree_nodes < ts.num_nodes)
        np.testing.assert_array_equal(num_tree_nodes, np.sum(present, axis=1))

    def test_no_sites(self):
        num_tree_nodes = tsls.Index(no_sites_ts()).num_tree_nodes
        assert num_tree_nodes.dtype == np.int64
        assert len(num_tree_nodes) == 0

    def test_new_array(self):
        # Each access gives a new array, so changing one changes nothing
        index = tsls.Index(single_tree_ts())
        num_tree_nodes = index.num_tree_nodes
        expected = num_tree_nodes.copy()
        num_tree_nodes[:] = 0
        np.testing.assert_array_equal(index.num_tree_nodes, expected)


@pytest.mark.parametrize("rate", RATES)
@pytest.mark.parametrize(("rho", "mu"), PARAMS)
class TestAgainstReference:
    @pytest.mark.parametrize("seed", [None, 42])
    def test_viterbi(self, example, rate, rho, mu, seed):
        ts, A, present, continuous = example
        rho = model_rho(ts, rho, rate)
        viterbi = make_matcher(ts)
        n = ts.num_nodes
        m = ts.num_sites
        rho_a = np.full(m, rho)
        mu_a = np.full(m, mu)
        for h in queries(ts, A, present):
            match = viterbi.run(h, rho, mu, seed=seed)
            path = path_by_site(ts, match.left, match.right, match.parent)
            np.testing.assert_array_equal(match.matched_haplotype, A[np.arange(m), path])
            assert np.all(present[np.arange(m), path])
            value = reference.path_log_likelihood(
                A, present, continuous, h, rho_a, mu_a, len(ALLELES), n, path
            )
            optimum = reference.viterbi_log_likelihood(
                A, present, continuous, h, rho_a, mu_a, len(ALLELES), n
            )
            assert value == pytest.approx(optimum, rel=1e-9)
            check_breakpoint_ranges(
                ts, match, (A, present, continuous, h, rho_a, mu_a, len(ALLELES), n)
            )

    def test_forward_backward(self, example, rate, rho, mu):
        ts, A, present, continuous = example
        rho = model_rho(ts, rho, rate)
        index = tsls.Index(ts, alleles=ALLELES)
        forward = tsls.Forward(index, extended_checks=True)
        backward = tsls.Backward(index, extended_checks=True)
        n = ts.num_nodes
        m = ts.num_sites
        rho_a = np.full(m, rho)
        mu_a = np.full(m, mu)
        for h in queries(ts, A, present):
            fm = forward.run(h, rho, mu)
            F, c = reference.forward(
                A, present, continuous, h, rho_a, mu_a, len(ALLELES), n
            )
            np.testing.assert_allclose(fm.normalisation_factor, c, rtol=1e-12)
            np.testing.assert_allclose(fm.decode(), F, rtol=1e-12, atol=1e-300)
            assert fm.log_likelihood == pytest.approx(np.sum(np.log(c)))

            bm = backward.run(h, rho, mu, fm.normalisation_factor)
            B = reference.backward(
                A, present, continuous, h, rho_a, mu_a, len(ALLELES), n, c
            )
            np.testing.assert_allclose(bm.decode(), B, rtol=1e-12, atol=1e-300)
            np.testing.assert_allclose(np.sum(F * B, axis=1), 1)
            check_allele_probabilities(index, h, rho, mu, A, F, B, c)


class TestViterbiPaths:
    def test_gap_requires_recombination(self):
        # Copying node 3 across the middle tree, where it is not in the tree,
        # needs two switches, so a node in every tree is preferred.
        ts = gap_ts()
        A, _, _ = reference.node_states(ts, ALLELES)
        viterbi = make_matcher(ts)
        h = A[:, 3]
        left_parents = set()
        for seed in [None, *range(20)]:
            match = viterbi.run(h, 1e-4, 1e-2, seed=seed)
            assert 3 not in match.parent
            # Nodes 1 and 3 tie on the left. Both require a switch at the
            # first site after the gap, including when node 3 is drawn twice.
            match = viterbi.run(h, 0.3, 1e-3, seed=seed)
            right, left = match.parent
            assert right == 3
            if seed is None:
                assert left == 3
            else:
                left_parents.add(left)
            assert list(match.left) == [9, 0]
            np.testing.assert_array_equal(match.matched_haplotype, h)
        assert left_parents == {1, 3}

    @pytest.mark.parametrize("sparse_min_sites", [None, 1, 2, 3, FULL])
    @pytest.mark.parametrize(("rho", "mu"), [(0.05, 0.02), (0.5, 0.01)])
    def test_best_node_leaves_and_returns(self, sparse_min_sites, rho, mu):
        # Node 3 has the haplotype, and is the best node at the second
        # site. It is not in the middle tree, which has no sites, so it is
        # reached by a switch at the third site and is not the best there,
        # whether or not the site is processed sparsely: the two sites of
        # the last tree can be when sparse_min_sites is at most 2.
        ts = gap_ts()
        A, present, continuous = reference.node_states(ts, ALLELES)
        m = ts.num_sites
        viterbi = make_matcher(ts)
        h = A[:, 3]
        args = (A, present, continuous, h, np.full(m, rho), np.full(m, mu))
        args = (*args, len(ALLELES), ts.num_nodes)
        optimum = reference.viterbi_log_likelihood(*args)
        match = viterbi.run(h, rho, mu, sparse_min_sites=sparse_min_sites)
        path = path_by_site(ts, match.left, match.right, match.parent)
        value = reference.path_log_likelihood(*args, path)
        assert value == pytest.approx(optimum, rel=1e-9)
        if rho < 0.1:
            # A switch costs more than the mismatch of node 1
            assert list(path) == [1, 1, 1, 1]
        else:
            assert list(path[2:]) == [3, 3]
            assert list(match.left) == [9, 0]
        check_breakpoint_ranges(ts, match, args)

    @pytest.mark.parametrize("name", list(EXAMPLES))
    def test_exact_copy(self, name):
        # Each node that is in every tree and has a unique haplotype is
        # copied exactly with no recombination.
        ts = EXAMPLES[name]()
        A, _, continuous = reference.node_states(ts, ALLELES)
        viterbi = make_matcher(ts)
        always = np.all(continuous, axis=0)
        for u in range(ts.num_nodes):
            h = A[:, u]
            if not always[u]:
                continue
            num_same = np.sum(np.all(A == h[:, None], axis=0) & always)
            if num_same > 1:
                continue
            match = viterbi.run(h, 1e-4, 1e-3)
            assert list(match.parent) == [u]
            assert list(match.left) == [0]
            assert list(match.right) == [ts.sequence_length]
            np.testing.assert_array_equal(match.matched_haplotype, h)

    def test_threads(self):
        # Each worker reuses its own Viterbi and all workers share one Index.
        leaves = [[1, 0, 0], [0, 1, 0], [0, 0, 0]]
        index = tsls.Index(leaves_ts(leaves), alleles=["0", "1"])
        # The root and leaf 3 have the same haplotype. No node has 1 at site 2.
        cases = [
            (leaves[0], (1,)),
            (leaves[1], (2,)),
            (leaves[2], (0, 3)),
            ([0, 0, 1], ()),
        ]

        def run(offset):
            viterbi = tsls.Viterbi(index)
            for j in range(200):
                haplotype, parents = cases[(j + offset) % len(cases)]
                if parents:
                    match = viterbi.run(haplotype, recombination=0.01, mismatch=0)
                    np.testing.assert_array_equal(match.matched_haplotype, haplotype)
                    assert len(match.parent) == 1
                    assert match.parent[0] in parents
                else:
                    with pytest.raises(tsls.MatchImpossible):
                        viterbi.run(haplotype, recombination=0.01, mismatch=0)

        with concurrent.futures.ThreadPoolExecutor(4) as executor:
            list(executor.map(run, range(8)))

    def test_two_tree_recombinant(self):
        # Copy node 4 (only in the left tree) then node 7 (only in the right)
        ts = two_tree_ts()
        A, _, _ = reference.node_states(ts, ALLELES)
        h = np.concatenate([A[:3, 4], A[3:, 7]])
        viterbi = make_matcher(ts)
        match = viterbi.run(h, 1e-2, 1e-3)
        np.testing.assert_array_equal(match.matched_haplotype, h)
        # The path is returned right-to-left
        assert list(match.parent) == [7, 4]
        assert list(match.right) == [20, 12]
        assert list(match.left) == [12, 0]

    def test_isolated_node_never_copied(self):
        ts = isolated_root_ts()
        A, present, _ = reference.node_states(ts, ALLELES)
        assert not np.any(present[:, 0])
        viterbi = make_matcher(ts)
        for h in queries(ts, A, present):
            match = viterbi.run(h, 0.2, 0.05)
            assert 0 not in match.parent

    def test_start_end(self):
        ts = two_tree_ts()
        A, _, _ = reference.node_states(ts, ALLELES)
        h = A[:, 0].copy()
        h[0] = -1
        h[-1] = -1
        viterbi = make_matcher(ts)
        match = viterbi.run(h, 1e-4, 1e-3, 1, ts.num_sites - 1)
        assert list(match.parent) == [0]
        assert list(match.left) == [ts.sites_position[1]]
        assert list(match.right) == [ts.sites_position[-1]]
        np.testing.assert_array_equal(match.matched_haplotype[1:-1], h[1:-1])

    @pytest.mark.parametrize("name", list(EXAMPLES))
    def test_windows(self, name):
        # The first tree of a window is found by seeking from whichever end
        # of the sequence is closer, so check windows starting and ending
        # throughout the sequence against the reference optimum for the window.
        ts = EXAMPLES[name]()
        A, present, continuous = reference.node_states(ts, ALLELES)
        rho, mu = 0.05, 0.02
        viterbi = make_matcher(ts)
        n = ts.num_nodes
        m = ts.num_sites
        for h in queries(ts, A, present)[:4]:
            for start in range(m):
                for end in range(start + 1, m + 1):
                    match = viterbi.run(h, rho, mu, start, end)
                    path = path_by_site(
                        ts, match.left, match.right, match.parent, start, end
                    )
                    sites = np.arange(start, end)
                    np.testing.assert_array_equal(
                        match.matched_haplotype[start:end], A[sites, path]
                    )
                    window = (A[start:end], present[start:end])
                    cont = continuous[start:end].copy()
                    cont[0] = present[start]
                    rho_a = np.full(end - start, rho)
                    mu_a = np.full(end - start, mu)
                    args = (*window, cont, h[start:end], rho_a, mu_a, len(ALLELES), n)
                    value = reference.path_log_likelihood(*args, path)
                    optimum = reference.viterbi_log_likelihood(*args)
                    assert value == pytest.approx(optimum, rel=1e-9)
                    check_breakpoint_ranges(ts, match, args, start)


def leaves_ts(haplotypes, edges=None, num_internal=0):
    """
    Return a tree sequence with a site at each of the positions 0, 1, ...,
    in which node 0 is the root, nodes 1, 2, ... are leaves with the
    specified haplotypes of 0s and 1s (0 is ancestral), and the next
    num_internal nodes are between them in time, each younger than the one
    before, and have no mutations. The edges are (left, right, parent,
    child) tuples; by default each leaf is a child of the root everywhere.
    """
    m = len(haplotypes[0])
    tables = tskit.TableCollection(sequence_length=m)
    tables.nodes.add_row(time=2)
    for _ in haplotypes:
        tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE, time=0)
    for j in range(num_internal):
        tables.nodes.add_row(time=1 / (j + 1))
    if edges is None:
        edges = [(0, m, 0, j + 1) for j in range(len(haplotypes))]
    for edge in edges:
        tables.edges.add_row(*edge)
    for j in range(m):
        tables.sites.add_row(position=j, ancestral_state="0")
        for k, haplotype in enumerate(haplotypes):
            if haplotype[j] == 1:
                tables.mutations.add_row(site=j, node=k + 1, derived_state="1")
    return finalise(tables)


class TestBreakpointRanges:
    """
    The range of positions that each breakpoint of the Viterbi path can
    have, left_min and left_max, compared with moving the breakpoint a site
    at a time in the reference.
    """

    # Node 1 is copied on the left and node 2 on the right. They differ at
    # sites 2 and 9, where the query has the allele of node 1 and of node 2,
    # so the breakpoint can be at any of the sites 3 to 9. At sites 0 and 6
    # the query has an allele that neither has. The costs of nodes 1 and 2
    # at site 6 are sums of the same terms in a different order, which
    # rounding can make differ: Viterbi then puts the breakpoint at site 6
    # rather than site 9.
    LEFT = [0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 1, 1]
    RIGHT = [0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 1, 1]
    QUERY = [1, 1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 1]
    # The edges of each example, the number of internal nodes, and the
    # first and last sites that the breakpoint can be at
    TWO_PARENTS = {
        "one_tree": (None, 0, (3, 9)),
        # Node 4 moves at 5.5 and 7.5, so the trees change around site 6
        "trees_change": (
            [
                (0, 12, 0, 1),
                (0, 12, 0, 2),
                (0, 12, 0, 3),
                (0, 5.5, 3, 4),
                (5.5, 7.5, 0, 4),
                (7.5, 12, 3, 4),
            ],
            2,
            (3, 9),
        ),
        # Node 1 is not in the tree from 7.5, so is last copied at site 7
        "left_node_leaves": ([(0, 7.5, 0, 1), (0, 12, 0, 2)], 0, (3, 8)),
        # Node 1 is not in the tree between sites 5 and 6, so copying it
        # at both needs a switch
        "left_node_gap": (
            [(0, 5.2, 0, 1), (5.6, 12, 0, 1), (0, 12, 0, 2)],
            0,
            (3, 6),
        ),
        # Node 2 is not in the tree before 3.5, so is first copied at site 4
        "right_node_enters": ([(0, 12, 0, 1), (3.5, 12, 0, 2)], 0, (4, 9)),
        # Node 2 is not in the tree between sites 4 and 5
        "right_node_gap": (
            [(0, 12, 0, 1), (0, 4.2, 0, 2), (4.6, 12, 0, 2)],
            0,
            (5, 9),
        ),
    }

    def two_parents(self, name):
        edges, num_internal, expected = self.TWO_PARENTS[name]
        ts = leaves_ts([self.LEFT, self.RIGHT], edges, num_internal)
        return ts, np.array(self.QUERY, dtype=np.int8), expected

    def rates(self, num):
        rng = np.random.default_rng(1)
        return zip(rng.uniform(0.05, 0.3, size=num), rng.uniform(1e-4, 1e-2, size=num))

    @pytest.mark.parametrize("name", list(TWO_PARENTS))
    @pytest.mark.parametrize("sparse_min_sites", [1, FULL])
    def test_two_parents(self, name, sparse_min_sites):
        ts, h, expected = self.two_parents(name)
        A, present, continuous = reference.node_states(ts)
        m = ts.num_sites
        viterbi = tsls.Viterbi(tsls.Index(ts), extended_checks=True)
        for rho, mu in self.rates(200):
            match = viterbi.run(h, rho, mu, sparse_min_sites=sparse_min_sites)
            assert list(match.parent) == [2, 1]
            assert match.left_min[0] <= match.left[0] <= match.left_max[0]
            assert (match.left_min[0], match.left_max[0]) == expected
            args = (A, present, continuous, h, np.full(m, rho), np.full(m, mu), 2)
            check_breakpoint_ranges(ts, match, (*args, ts.num_nodes))

    @pytest.mark.parametrize("name", ["one_tree", "trees_change", "left_node_leaves"])
    def test_breakpoint_not_last(self, name):
        # Rounding puts the breakpoint before the last position it can
        # have for some rates, and at the last for others
        ts, h, expected = self.two_parents(name)
        viterbi = tsls.Viterbi(tsls.Index(ts), extended_checks=True)
        left = {viterbi.run(h, rho, mu).left[0] for rho, mu in self.rates(1000)}
        assert left == {6, expected[1]}

    def test_left_node_gap_breakpoint(self):
        # The breakpoint is where the node on the left leaves the tree,
        # though the nodes either side have the same alleles there
        ts, h, _ = self.two_parents("left_node_gap")
        viterbi = tsls.Viterbi(tsls.Index(ts), extended_checks=True)
        match = viterbi.run(h, 0.2, 1e-3)
        assert list(match.left) == [6, 0]
        assert list(match.left_min) == [3, 0]
        assert list(match.left_max) == [6, 0]

    @pytest.mark.parametrize(
        ("allele", "expected"),
        [
            # The query has the allele of the node on the left, of the node
            # on the right, and no allele at site 3, where the nodes differ
            (1, (4, 6)),
            (0, (2, 3)),
            (-1, (2, 6)),
        ],
    )
    def test_missing_data(self, allele, expected):
        ts = leaves_ts([[1, 1, 1, 1, 1, 1, 0, 1], [1, 0, 1, 0, 1, 1, 1, 1]])
        A, present, continuous = reference.node_states(ts)
        m = ts.num_sites
        h = np.array([1, 1, 1, allele, 1, 1, 1, 1], dtype=np.int8)
        viterbi = tsls.Viterbi(tsls.Index(ts), extended_checks=True)
        match = viterbi.run(h, 0.2, 1e-3)
        assert list(match.parent) == [2, 1]
        assert (match.left_min[0], match.left_max[0]) == expected
        args = (A, present, continuous, h, np.full(m, 0.2), np.full(m, 1e-3), 2)
        check_breakpoint_ranges(ts, match, (*args, ts.num_nodes))

    def test_both_mismatch(self):
        # At site 3 the nodes either side of the breakpoint have different
        # alleles, and the query has a third: both mismatch, so the
        # breakpoint can be either side of the site
        tables = tskit.Tree.generate_star(2, span=8).tree_sequence.dump_tables()
        left = "CCCCCCAC"
        right = "CACGCCCC"
        add_mutations(
            tables,
            [
                (j, "A", [(u, x) for u, x in [(0, left[j]), (1, right[j])] if x != "A"])
                for j in range(8)
            ],
        )
        ts = finalise(tables)
        A, present, continuous = reference.node_states(ts, ACGT)
        m = ts.num_sites
        h = np.array([ACGT.index(x) for x in "CCCTCCCC"], dtype=np.int8)
        viterbi = tsls.Viterbi(tsls.Index(ts, alleles=ACGT), extended_checks=True)
        match = viterbi.run(h, 0.2, 1e-3)
        assert list(match.parent) == [1, 0]
        assert (match.left_min[0], match.left_max[0]) == (2, 6)
        args = (A, present, continuous, h, np.full(m, 0.2), np.full(m, 1e-3), 4)
        check_breakpoint_ranges(ts, match, (*args, ts.num_nodes))

    def test_rates_change(self):
        # Moving the breakpoint to a site with a different recombination
        # rate changes the likelihood
        ts, h, _ = self.two_parents("one_tree")
        A, present, continuous = reference.node_states(ts)
        m = ts.num_sites
        mu = np.full(m, 1e-3)
        viterbi = tsls.Viterbi(tsls.Index(ts), extended_checks=True)
        for change, expected in [(5, (5, 9)), (8, (8, 9)), (4, (4, 9))]:
            rho = np.where(np.arange(m) < change, 0.1, 0.2)
            match = viterbi.run(h, rho, mu)
            assert list(match.parent) == [2, 1]
            assert (match.left_min[0], match.left_max[0]) == expected
            args = (A, present, continuous, h, rho, mu, 2, ts.num_nodes)
            check_breakpoint_ranges(ts, match, args)

    def test_one_segment(self):
        ts, _, _ = self.two_parents("one_tree")
        viterbi = tsls.Viterbi(tsls.Index(ts), extended_checks=True)
        match = viterbi.run(np.array(self.LEFT, dtype=np.int8), 0.1, 1e-3, 2, 11)
        assert list(match.parent) == [1]
        assert list(match.left) == [2]
        assert list(match.left_min) == [2]
        assert list(match.left_max) == [2]

    def test_window(self):
        ts, h, _ = self.two_parents("one_tree")
        viterbi = tsls.Viterbi(tsls.Index(ts), extended_checks=True)
        match = viterbi.run(h, 0.2, 1e-3, 1, 11)
        assert list(match.parent) == [2, 1]
        assert list(match.left_min) == [3, 1]
        assert list(match.left_max) == [9, 1]

    def test_matrix(self):
        ts, h, expected = self.two_parents("one_tree")
        viterbi = tsls.Viterbi(tsls.Index(ts), extended_checks=True)
        for rho, mu in self.rates(20):
            match = viterbi.run_matrix(h, rho, mu).path
            assert (match.left_min[0], match.left_max[0]) == expected

    @pytest.mark.parametrize("seed", range(6))
    @pytest.mark.parametrize("num_trees_hint", [2, 10])
    def test_pruned(self, seed, num_trees_hint):
        # A pruned path need not be the most likely, and its breakpoints
        # have ranges all the same
        ts = wright_fisher_ts(seed, num_trees_hint=num_trees_hint)
        A, present, continuous = reference.node_states(ts, ALLELES)
        m = ts.num_sites
        rho = model_rho(ts, np.full(m, 0.02), "odds")
        mu = np.full(m, 0.01)
        viterbi = make_matcher(ts)
        for h in noisy_queries(ts, A, present, seed):
            match = viterbi.run(h, rho, mu, prune_threshold=0.5)
            args = (A, present, continuous, h, rho, mu, len(ALLELES), ts.num_nodes)
            check_breakpoint_ranges(ts, match, args)

    def test_breakpoints_move(self):
        # Most breakpoints of the random examples can move
        num_breakpoints = 0
        num_moving = 0
        for seed in range(6):
            ts = wright_fisher_ts(seed, num_trees_hint=2)
            A, present, continuous = reference.node_states(ts, ALLELES)
            m = ts.num_sites
            rho = model_rho(ts, np.full(m, 0.02), "odds")
            mu = np.full(m, 0.01)
            viterbi = make_matcher(ts)
            for h in noisy_queries(ts, A, present, seed):
                match = viterbi.run(h, rho, mu)
                args = (A, present, continuous, h, rho, mu, len(ALLELES))
                num_moving += check_breakpoint_ranges(ts, match, (*args, ts.num_nodes))
                num_breakpoints += len(match.left) - 1
        assert num_breakpoints > 10
        assert num_moving > num_breakpoints / 2


class TestInterface:
    def test_unknown_allele(self):
        ts = single_tree_ts()
        with pytest.raises(ValueError, match="not in its site.s list"):
            tsls.Index(ts, alleles=["A", "C"])

    def test_duplicate_alleles(self):
        ts = single_tree_ts()
        with pytest.raises(ValueError, match="unique"):
            tsls.Index(ts, alleles=["A", "A"])

    def test_default_binary_alleles(self):
        tables = tskit.Tree.generate_balanced(2, span=4).tree_sequence.dump_tables()
        add_mutations(tables, [(1, "0", [(0, "1")])])
        ts = finalise(tables)
        viterbi = tsls.Viterbi(tsls.Index(ts))
        match = viterbi.run(np.array([1], dtype=np.int8), 1e-3, 1e-3)
        assert list(match.parent) == [0]

    @pytest.mark.parametrize("name", list(EXAMPLES))
    def test_per_site_alleles(self, name):
        # By default the alleles are numbered at each site as tskit does, so
        # the matched haplotypes are tskit's genotypes.
        ts = EXAMPLES[name]()
        m = ts.num_sites
        viterbi = tsls.Viterbi(tsls.Index(ts), extended_checks=True)
        G = ts.genotype_matrix(isolated_as_missing=False)
        for j in range(ts.num_samples):
            h = G[:, j].astype(np.int8)
            match = viterbi.run(h, np.full(m, 1e-4), np.full(m, 1e-3))
            np.testing.assert_array_equal(match.matched_haplotype, h)

    def test_site_without_mutations(self):
        # As in tsinfer's ancestor matching, a haplotype can carry an allele
        # at a site that has no mutations in the tree sequence.
        tables = tskit.Tree.generate_balanced(2, span=4).tree_sequence.dump_tables()
        add_mutations(tables, [(1, "0", [(0, "1")]), (2, "0", [])])
        ts = finalise(tables)
        viterbi = tsls.Viterbi(tsls.Index(ts))
        match = viterbi.run(np.array([1, 1], dtype=np.int8), 1e-3, 1e-3)
        assert list(match.parent) == [0]
        assert list(match.matched_haplotype) == [1, 0]
        with pytest.raises(ValueError, match="Haplotype allele"):
            viterbi.run(np.array([1, 2], dtype=np.int8), 1e-3, 1e-3)

    def test_shared_index(self):
        ts = two_tree_ts()
        index = tsls.Index(ts, alleles=ALLELES)
        m = ts.num_sites
        viterbi1 = tsls.Viterbi(index)
        viterbi2 = tsls.Viterbi(index)
        viterbi3 = tsls.Viterbi(tsls.Index(ts, alleles=ALLELES))
        assert viterbi1.index is index
        assert viterbi2.index is index
        h = np.zeros(m, dtype=np.int8)
        match = viterbi1.run(h, 0.01, 0.01)
        assert_matches_equal(match, viterbi2.run(h, 0.01, 0.01))
        assert_matches_equal(match, viterbi3.run(h, 0.01, 0.01))

    @pytest.mark.parametrize("cls", ALGORITHMS)
    def test_index_required(self, cls):
        ts = two_tree_ts()
        low_level = _tsls.Index(ts.dump_tables().asdict())
        for index in [ts, ts.tables, low_level, None, "index"]:
            with pytest.raises(TypeError, match="must be a tsls.Index"):
                cls(index)
            with pytest.raises(TypeError, match="must be a tsls.Index"):
                cls(index, extended_checks=True)
        with pytest.raises(TypeError):
            cls()

    @pytest.mark.parametrize("cls", [*ALGORITHMS, tsls.AlleleProbabilities])
    @pytest.mark.parametrize(
        "name",
        [
            "alleles",
            # The rates and the tuning are arguments of each run
            "recombination",
            "mismatch",
            "prune_threshold",
            "sparse_min_sites",
            # Removed options
            "sparse",
            "count_distinct",
        ],
    )
    def test_unknown_argument(self, cls, name):
        index = tsls.Index(two_tree_ts())
        with pytest.raises(TypeError, match=name):
            cls(index, **{name: 1})

    @pytest.mark.parametrize("cls", [*ALGORITHMS, tsls.AlleleProbabilities])
    def test_options_are_keyword_only(self, cls):
        index = tsls.Index(two_tree_ts())
        with pytest.raises(TypeError):
            cls(index, True)

    @pytest.mark.parametrize("cls", ALGORITHMS)
    def test_attributes(self, cls):
        ts = two_tree_ts()
        index = tsls.Index(ts)
        for algorithm in [cls(index), cls(index, extended_checks=True)]:
            assert type(algorithm) is cls
            assert algorithm.index is index
            assert algorithm.index.ts is ts
            assert not hasattr(algorithm, "ts")
            # The memory counted is the traceback, which only Viterbi has
            if cls is tsls.Viterbi:
                assert algorithm.total_memory >= 0
            else:
                assert not hasattr(algorithm, "total_memory")

    @pytest.mark.parametrize("state", [5, -2])
    def test_bad_haplotype_allele(self, state):
        ts = single_tree_ts()
        index = tsls.Index(ts, alleles=ALLELES)
        viterbi = tsls.Viterbi(index, extended_checks=True)
        forward = tsls.Forward(index, extended_checks=True)
        h = np.zeros(ts.num_sites, dtype=np.int8)
        h[1] = state
        with pytest.raises(ValueError, match="Haplotype allele"):
            viterbi.run(h, 1e-2, 1e-2)
        with pytest.raises(ValueError, match="Haplotype allele"):
            forward.run(h, 1e-2, 1e-2)

    @pytest.mark.parametrize(("start", "end"), [(0, 0), (-1, 2), (2, 1), (0, 5)])
    def test_bad_site_range(self, start, end):
        ts = single_tree_ts()
        viterbi = make_matcher(ts)
        h = np.zeros(ts.num_sites, dtype=np.int8)
        with pytest.raises(ValueError, match="site range"):
            viterbi.run(h, 1e-2, 1e-2, start, end)

    def test_bad_lengths(self):
        ts = single_tree_ts()
        m = ts.num_sites
        index = tsls.Index(ts, alleles=ALLELES)
        viterbi = tsls.Viterbi(index, extended_checks=True)
        forward = tsls.Forward(index, extended_checks=True)
        backward = tsls.Backward(index, extended_checks=True)
        h = np.zeros(m, dtype=np.int8)
        norm = np.ones(m)
        for rho, mu, name in [
            (np.zeros(1), np.zeros(m), "recombination"),
            (np.zeros(m), np.zeros(1), "mismatch"),
            (np.zeros((m, 1)), np.zeros(m), None),
        ]:
            with pytest.raises(ValueError, match=name):
                viterbi.run(h, rho, mu)
            with pytest.raises(ValueError, match=name):
                viterbi.run_matrix(h, rho, mu)
            with pytest.raises(ValueError, match=name):
                forward.run(h, rho, mu)
            with pytest.raises(ValueError, match=name):
                backward.run(h, rho, mu, norm)
        short = np.zeros(1, dtype=np.int8)
        with pytest.raises(ValueError, match="haplotype"):
            viterbi.run(short, 1e-2, 1e-2)
        with pytest.raises(ValueError, match="haplotype"):
            forward.run(short, 1e-2, 1e-2)
        with pytest.raises(ValueError, match="haplotype"):
            backward.run(short, 1e-2, 1e-2, norm)
        with pytest.raises(ValueError, match="normalisation_factor"):
            backward.run(h, 1e-2, 1e-2, np.ones(1))

    def test_bad_normalisation_factor(self):
        ts = single_tree_ts()
        backward = tsls.Backward(tsls.Index(ts, alleles=ALLELES), extended_checks=True)
        h = np.zeros(ts.num_sites, dtype=np.int8)
        with pytest.raises(ValueError, match="normalisation"):
            backward.run(h, 1e-2, 1e-2, np.zeros(ts.num_sites))

    def test_match_impossible(self):
        ts = single_tree_ts()
        index = tsls.Index(ts, alleles=ALLELES)
        viterbi = tsls.Viterbi(index, extended_checks=True)
        forward = tsls.Forward(index, extended_checks=True)
        h = np.full(ts.num_sites, 4, dtype=np.int8)
        with pytest.raises(tsls.MatchImpossible):
            viterbi.run(h, 0, 0)
        with pytest.raises(tsls.MatchImpossible):
            forward.run(h, 0, 0)

    def test_non_integer_coordinates(self):
        # Node 0 on [0, 1.5), and node 1 on [1.5, 3.25)
        tables = tskit.Tree.generate_balanced(2, span=3.25).tree_sequence.dump_tables()
        add_mutations(tables, [(0.5, "0", [(0, "1")]), (2.75, "0", [(1, "1")])])
        ts = finalise(tables)
        viterbi = tsls.Viterbi(tsls.Index(ts))
        match = viterbi.run(np.array([1, 1], dtype=np.int8), 0.4, 1e-3)
        assert match.left.dtype == np.float64
        assert list(match.parent) == [1, 0]
        assert list(match.left) == [2.75, 0]
        assert list(match.right) == [3.25, 2.75]

    def test_memory_stats(self):
        ts = two_tree_ts()
        viterbi = make_matcher(ts)
        assert viterbi.total_memory > 0
        h = np.zeros(ts.num_sites, dtype=np.int8)
        match = viterbi.run(h, 1e-2, 1e-2)
        assert match.stats.mean_traceback_size > 0

    def test_repeated_runs(self):
        # Running each algorithm repeatedly on the same object gives the
        # same results.
        ts = two_tree_ts()
        A, present, _ = reference.node_states(ts, ALLELES)
        index = tsls.Index(ts, alleles=ALLELES)
        viterbi = tsls.Viterbi(index, extended_checks=True)
        forward = tsls.Forward(index, extended_checks=True)
        backward = tsls.Backward(index, extended_checks=True)
        h = queries(ts, A, present)[-1]
        results = []
        for _ in range(2):
            match = viterbi.run(h, 0.2, 0.05)
            fm = forward.run(h, 0.2, 0.05)
            bm = backward.run(h, 0.2, 0.05, fm.normalisation_factor)
            results.append((match, fm.decode(), bm.decode()))
        assert_matches_equal(results[0][0], results[1][0])
        for x, y in zip(results[0][1:], results[1][1:]):
            np.testing.assert_array_equal(x, y)

    def test_compressed_matrix(self):
        ts = single_tree_ts()
        forward = make_forward(ts)
        fm = forward.run(np.zeros(ts.num_sites, dtype=np.int8), 1e-2, 1e-2)
        assert fm.num_sites == ts.num_sites
        nodes, values = fm.get_site(0)
        assert len(nodes) == len(values) > 0
        D = fm.decode([0, 6])
        assert D.shape == (ts.num_sites, 2)


class TestPruning:
    @pytest.mark.parametrize("name", list(EXAMPLES))
    def test_weak_pruning_is_exact(self, name):
        ts = EXAMPLES[name]()
        A, present, _ = reference.node_states(ts, ALLELES)
        viterbi = make_matcher(ts)
        for h in queries(ts, A, present):
            match1 = viterbi.run(h, 0.05, 0.02)
            match2 = viterbi.run(h, 0.05, 0.02, prune_threshold=1e-300)
            assert_matches_equal(match1, match2)

    def test_strong_pruning_reduces_traceback(self):
        ts = two_tree_ts()
        A, present, _ = reference.node_states(ts, ALLELES)
        h = queries(ts, A, present)[-2]
        viterbi = make_matcher(ts)
        match1 = viterbi.run(h, 0.05, 0.02)
        match2 = viterbi.run(h, 0.05, 0.02, prune_threshold=0.5)
        assert match2.stats.mean_traceback_size < match1.stats.mean_traceback_size

    @pytest.mark.parametrize("threshold", [2, -1, np.nan])
    def test_bad_prune_threshold(self, threshold):
        ts = single_tree_ts()
        viterbi = make_matcher(ts)
        h = np.zeros(ts.num_sites, dtype=np.int8)
        with pytest.raises(ValueError, match="pruning"):
            viterbi.run(h, 0.01, 0.01, prune_threshold=threshold)
        with pytest.raises(ValueError, match="pruning"):
            viterbi.run_matrix(h, 0.01, 0.01, prune_threshold=threshold)
        # The Viterbi can still be used
        viterbi.run(h, 0.01, 0.01)

    def test_only_viterbi_prunes(self):
        ts = single_tree_ts()
        index = tsls.Index(ts, alleles=ALLELES)
        forward = tsls.Forward(index, extended_checks=True)
        backward = tsls.Backward(index, extended_checks=True)
        h = np.zeros(ts.num_sites, dtype=np.int8)
        with pytest.raises(TypeError, match="prune_threshold"):
            forward.run(h, 0.01, 0.01, prune_threshold=0.1)
        with pytest.raises(TypeError, match="prune_threshold"):
            backward.run(h, 0.01, 0.01, np.ones(ts.num_sites), prune_threshold=0.1)

    @pytest.mark.parametrize(
        "name", ["likelihood_threshold", "relative_prune_threshold"]
    )
    def test_no_other_thresholds(self, name):
        ts = single_tree_ts()
        index = tsls.Index(ts, alleles=ALLELES)
        viterbi = tsls.Viterbi(index, extended_checks=True)
        forward = tsls.Forward(index, extended_checks=True)
        backward = tsls.Backward(index, extended_checks=True)
        h = np.zeros(ts.num_sites, dtype=np.int8)
        norm = np.ones(ts.num_sites)
        with pytest.raises(TypeError, match=name):
            viterbi.run(h, 0.01, 0.01, **{name: 0.1})
        with pytest.raises(TypeError, match=name):
            viterbi.run_matrix(h, 0.01, 0.01, **{name: 0.1})
        with pytest.raises(TypeError, match=name):
            forward.run(h, 0.01, 0.01, **{name: 0.1})
        with pytest.raises(TypeError, match=name):
            backward.run(h, 0.01, 0.01, norm, **{name: 0.1})


class TestViterbiMatrix:
    @pytest.mark.parametrize("name", list(EXAMPLES))
    @pytest.mark.parametrize("rate", RATES)
    def test_against_reference(self, name, rate):
        ts = EXAMPLES[name]()
        A, present, continuous = reference.node_states(ts, ALLELES)
        rho, mu = model_rho(ts, 0.05, rate), 0.02
        viterbi = make_matcher(ts)
        n = ts.num_nodes
        m = ts.num_sites
        rho_a = np.full(m, rho)
        mu_a = np.full(m, mu)
        for h in queries(ts, A, present):
            match, matrix = viterbi.run_matrix(h, rho, mu)
            vm = matrix
            V, c = reference.viterbi_matrix(
                A, present, continuous, h, rho_a, mu_a, len(ALLELES), n
            )
            np.testing.assert_allclose(vm.normalisation_factor, c, rtol=1e-12)
            np.testing.assert_allclose(vm.decode(), V, rtol=1e-12, atol=1e-300)
            # The same path as run processing every site in full, as
            # run_matrix does
            assert_matches_equal(
                match, viterbi.run(h, rho_a, mu_a, sparse_min_sites=FULL)
            )

    def test_traceback_lists(self):
        ts = two_tree_ts()
        A, present, _ = reference.node_states(ts, ALLELES)
        viterbi = make_matcher(ts)
        for h in queries(ts, A, present):
            match, matrix = viterbi.run_matrix(h, 0.05, 0.02)
            vm = matrix
            sizes = np.diff(vm.offsets)
            assert np.mean(sizes) == pytest.approx(match.stats.mean_traceback_size)
            assert len(vm.flags) == len(vm.nodes)
            assert set(np.unique(vm.flags)) <= {0, 1}

    def test_start_end(self):
        ts = two_tree_ts()
        A, _, _ = reference.node_states(ts, ALLELES)
        viterbi = make_matcher(ts)
        vm = viterbi.run_matrix(A[:, 0], 0.05, 0.02, 1, ts.num_sites - 1).matrix
        sizes = np.diff(vm.offsets)
        assert sizes[0] == 0
        assert sizes[-1] == 0
        assert np.all(sizes[1:-1] > 0)

    def test_forward_has_no_flags(self):
        ts = single_tree_ts()
        forward = make_forward(ts)
        fm = forward.run(np.zeros(ts.num_sites, dtype=np.int8), 0.05, 0.02)
        assert fm.flags is None


def wright_fisher_ts(seed, *, num_trees_hint, population_size=15, generations=25):
    """
    Return a random tree sequence from a haploid Wright-Fisher simulation
    with 60 sites, whose samples are the last generation and some internal
    nodes. Small populations give deep trees with polytomies and unary
    nodes, as in sc2ts ARGs. Each child recombines with probability
    num_trees_hint / (population_size * generations), and some sites have
    several mutations (on the same or different nodes).
    """
    rng = np.random.default_rng(seed)
    L = 100
    tables = tskit.TableCollection(L)
    current = [tables.nodes.add_row(time=generations) for _ in range(population_size)]
    recombination = num_trees_hint / (population_size * generations)
    for g in range(generations - 1, -1, -1):
        parents = current
        current = []
        for _ in range(population_size):
            child = tables.nodes.add_row(time=g)
            p1, p2 = rng.choice(parents, size=2)
            if rng.random() < recombination:
                x = int(rng.integers(1, L))
                tables.edges.add_row(0, x, p1, child)
                tables.edges.add_row(x, L, p2, child)
            else:
                tables.edges.add_row(0, L, p1, child)
            current.append(child)
    internal = rng.choice(
        np.arange(population_size, tables.nodes.num_rows - population_size),
        size=5,
        replace=False,
    )
    tables.sort()
    tables.simplify(np.concatenate([current, internal]).astype(np.int32))
    ts = tables.tree_sequence()
    tables = ts.dump_tables()
    positions = np.sort(rng.choice(np.arange(1, 10 * L), size=60, replace=False)) / 10
    for x in positions:
        tree = ts.at(x)
        in_tree = [
            u for u in tree.nodes() if tree.parent(u) != -1 or tree.num_children(u)
        ]
        ancestral = ACGT[rng.integers(4)]
        site = tables.sites.add_row(position=x, ancestral_state=ancestral)
        num_mutations = rng.choice([1, 1, 1, 2, 3])
        nodes = rng.choice(in_tree, size=num_mutations)
        # Older mutations first, as tskit requires
        for u in sorted(nodes, key=lambda u: -ts.nodes_time[u]):
            tables.mutations.add_row(
                site=site, node=u, derived_state=ACGT[rng.integers(4)]
            )
    return finalise(tables)


def noisy_queries(ts, A, present, seed):
    """
    Return copies and two-parent recombinants of nodes in every tree, with
    some sites changed and some missing.
    """
    rng = np.random.default_rng(seed)
    always = np.where(np.all(present, axis=0))[0]
    m = ts.num_sites
    H = []
    for _ in range(6):
        u, v = rng.choice(always, size=2)
        x = int(rng.integers(m))
        h = np.concatenate([A[:x, u], A[x:, v]])
        k = int(rng.integers(4))
        sites = rng.choice(m, size=k, replace=False)
        h[sites] = rng.integers(len(ALLELES), size=k)
        h[rng.choice(m, size=int(rng.integers(3)), replace=False)] = -1
        H.append(h.astype(np.int8))
    return H


class TestSparse:
    """
    Viterbi processes most sites sparsely when trees span many sites; check
    that this finds paths with the same likelihood as processing every site
    in full.
    """

    @pytest.mark.parametrize("seed", range(6))
    @pytest.mark.parametrize("num_trees_hint", [0, 2, 10])
    @pytest.mark.parametrize("rate", RATES)
    def test_against_full(self, seed, num_trees_hint, rate):
        ts = wright_fisher_ts(seed, num_trees_hint=num_trees_hint)
        A, present, continuous = reference.node_states(ts, ALLELES)
        m = ts.num_sites
        rho = model_rho(ts, np.full(m, 0.02), rate)
        mu = np.full(m, 0.01)
        n = ts.num_nodes
        viterbi = make_matcher(ts)
        num_sparse_sites = 0
        for h in noisy_queries(ts, A, present, seed):
            values = []
            matches = []
            for sparse_min_sites in [None, FULL]:
                match = viterbi.run(h, rho, mu, sparse_min_sites=sparse_min_sites)
                path = path_by_site(ts, match.left, match.right, match.parent)
                np.testing.assert_array_equal(
                    match.matched_haplotype, A[np.arange(m), path]
                )
                args = (A, present, continuous, h, rho, mu, len(ALLELES), n)
                values.append(reference.path_log_likelihood(*args, path))
                check_breakpoint_ranges(ts, match, args)
                matches.append(match)
            num_sparse_sites += matches[0].stats.num_sparse_sites
            assert matches[1].stats.num_sparse_sites == 0
            assert values[0] == pytest.approx(values[1], rel=1e-9)
            optimum = reference.viterbi_log_likelihood(
                A, present, continuous, h, rho, mu, len(ALLELES), n
            )
            assert values[0] == pytest.approx(optimum, rel=1e-9)
        if num_trees_hint == 0:
            assert num_sparse_sites > 0

    @pytest.mark.parametrize("seed", range(3))
    def test_windows(self, seed):
        ts = wright_fisher_ts(seed, num_trees_hint=2)
        A, present, continuous = reference.node_states(ts, ALLELES)
        m = ts.num_sites
        rho = model_rho(ts, np.full(m, 0.02), "odds")
        mu = np.full(m, 0.01)
        viterbi = make_matcher(ts)
        for h in noisy_queries(ts, A, present, seed)[:2]:
            for start, end in [(0, 30), (10, 50), (25, 60), (59, 60)]:
                values = []
                for sparse_min_sites in [None, FULL]:
                    match = viterbi.run(
                        h, rho, mu, start, end, sparse_min_sites=sparse_min_sites
                    )
                    path = path_by_site(
                        ts, match.left, match.right, match.parent, start, end
                    )
                    window = (A[start:end], present[start:end])
                    cont = continuous[start:end].copy()
                    cont[0] = present[start]
                    args = (*window, cont, h[start:end], rho[start:end], mu[start:end])
                    args = (*args, len(ALLELES), ts.num_nodes)
                    values.append(reference.path_log_likelihood(*args, path))
                    check_breakpoint_ranges(ts, match, args, start)
                assert values[0] == pytest.approx(values[1], rel=1e-9)

    def test_many_mutations(self):
        # More mutations at a site than sparse sites used to handle
        ts = wright_fisher_ts(3, num_trees_hint=0)
        tables = ts.dump_tables()
        rng = np.random.default_rng(3)
        site = ts.num_sites // 2
        # Several mutations on some nodes, as recurrent mutations
        nodes = rng.choice(ts.num_nodes - 1, size=80)
        for u in nodes:
            tables.mutations.add_row(
                site=site, node=int(u), derived_state=ALLELES[int(rng.integers(4))]
            )
        tables.sort()
        tables.build_index()
        tables.compute_mutation_parents()
        ts = tables.tree_sequence()
        A, present, continuous = reference.node_states(ts, ALLELES)
        m = ts.num_sites
        rho = np.full(m, 0.02)
        mu = np.full(m, 0.01)
        viterbi = tsls.Viterbi(tsls.Index(ts, alleles=ALLELES), extended_checks=True)
        num_sparse_sites = 0
        for h in noisy_queries(ts, A, present, 3):
            match = viterbi.run(h, rho, mu)
            path = path_by_site(ts, match.left, match.right, match.parent)
            np.testing.assert_array_equal(match.matched_haplotype, A[np.arange(m), path])
            args = (A, present, continuous, h, rho, mu, len(ALLELES), ts.num_nodes)
            value = reference.path_log_likelihood(*args, path)
            assert value == pytest.approx(
                reference.viterbi_log_likelihood(*args), rel=1e-9
            )
            num_sparse_sites += match.stats.num_sparse_sites
        assert num_sparse_sites > 0

    def test_sites_without_mutations(self):
        # Trees whose remaining sites have no mutations are numbered too
        ts = wright_fisher_ts(2, num_trees_hint=3)
        tables = ts.dump_tables()
        m = ts.num_sites
        tables.mutations.keep_rows(tables.mutations.site < m // 2)
        tables.compute_mutation_parents()
        ts = tables.tree_sequence()
        A, present, continuous = reference.node_states(ts, ALLELES)
        rho = np.full(m, 0.02)
        mu = np.full(m, 0.01)
        for h in noisy_queries(ts, A, present, 2):
            for start, end in [(0, m), (m // 2, m), (m // 2 + 3, m - 2)]:
                # A new Viterbi, so the first tree numbered is one of these
                viterbi = make_matcher(ts)
                match = viterbi.run(h, rho, mu, start, end, sparse_min_sites=1)
                path = path_by_site(
                    ts, match.left, match.right, match.parent, start, end
                )
                np.testing.assert_array_equal(
                    match.matched_haplotype[start:end], A[np.arange(start, end), path]
                )

    def test_rates_change(self):
        # Rates that change between sites don't stop sites being sparse
        ts = wright_fisher_ts(1, num_trees_hint=0)
        A, present, continuous = reference.node_states(ts, ALLELES)
        m = ts.num_sites
        rho = np.repeat([0.01, 0.05, 0.02], [20, 20, m - 40])
        mu = np.repeat([0.01, 0.02], [30, m - 30])
        viterbi = make_matcher(ts)
        for h in noisy_queries(ts, A, present, 1):
            values = []
            for sparse_min_sites in [None, FULL]:
                match = viterbi.run(h, rho, mu, sparse_min_sites=sparse_min_sites)
                path = path_by_site(ts, match.left, match.right, match.parent)
                args = (A, present, continuous, h, rho, mu, len(ALLELES), ts.num_nodes)
                values.append(reference.path_log_likelihood(*args, path))
                check_breakpoint_ranges(ts, match, args)
            assert values[0] == pytest.approx(values[1], rel=1e-9)
            optimum = reference.viterbi_log_likelihood(*args)
            assert values[0] == pytest.approx(optimum, rel=1e-9)

    def test_matrix_is_full(self):
        # run_matrix stores every value, so it processes every site
        ts = wright_fisher_ts(0, num_trees_hint=0)
        m = ts.num_sites
        h = np.zeros(m, dtype=np.int8)
        viterbi = tsls.Viterbi(tsls.Index(ts, alleles=ALLELES))
        match = viterbi.run_matrix(h, 0.02, 0.01).path
        assert match.stats.num_sparse_sites == 0

    def test_pruning_is_sparse(self):
        ts = wright_fisher_ts(0, num_trees_hint=0)
        m = ts.num_sites
        h = np.zeros(m, dtype=np.int8)
        viterbi = tsls.Viterbi(tsls.Index(ts, alleles=ALLELES))
        match = viterbi.run(h, 0.02, 0.01, prune_threshold=1e-3)
        assert match.stats.num_sparse_sites > 0

    def test_sparse_min_sites(self):
        # A tree is numbered if it has at least sparse_min_sites sites, and
        # its sites can then be sparse
        ts = wright_fisher_ts(0, num_trees_hint=10)
        num_tree_sites = sorted(len(list(tree.sites())) for tree in ts.trees())
        assert num_tree_sites == [3, 7, 11, 39]
        h = np.zeros(ts.num_sites, dtype=np.int8)
        viterbi = tsls.Viterbi(tsls.Index(ts, alleles=ALLELES))
        counts = [
            viterbi.run(h, 0.02, 0.01, sparse_min_sites=x).stats.num_sparse_sites
            for x in [1, 16, 39, 40, FULL]
        ]
        assert counts[0] > counts[1] > 0
        assert counts[1] == counts[2]
        assert counts[3] == counts[4] == 0
        # The default is 16, whatever the run before used
        assert viterbi.run(h, 0.02, 0.01).stats.num_sparse_sites == counts[1]

    @pytest.mark.parametrize("sparse_min_sites", [0, -1])
    def test_bad_sparse_min_sites(self, sparse_min_sites):
        ts = single_tree_ts()
        viterbi = make_matcher(ts)
        h = np.zeros(ts.num_sites, dtype=np.int8)
        with pytest.raises(ValueError, match="Bad parameter value"):
            viterbi.run(h, 0.01, 0.01, sparse_min_sites=sparse_min_sites)
        # The Viterbi can still be used
        viterbi.run(h, 0.01, 0.01)

    def test_sparse_min_sites_is_viterbi_only(self):
        # The other algorithms process every site in full
        ts = single_tree_ts()
        index = tsls.Index(ts, alleles=ALLELES)
        viterbi = tsls.Viterbi(index, extended_checks=True)
        forward = tsls.Forward(index, extended_checks=True)
        backward = tsls.Backward(index, extended_checks=True)
        h = np.zeros(ts.num_sites, dtype=np.int8)
        norm = np.ones(ts.num_sites)
        with pytest.raises(TypeError, match="sparse_min_sites"):
            viterbi.run_matrix(h, 0.01, 0.01, sparse_min_sites=1)
        with pytest.raises(TypeError, match="sparse_min_sites"):
            forward.run(h, 0.01, 0.01, sparse_min_sites=1)
        with pytest.raises(TypeError, match="sparse_min_sites"):
            backward.run(h, 0.01, 0.01, norm, sparse_min_sites=1)

    @pytest.mark.parametrize("seed", range(4))
    @pytest.mark.parametrize("num_trees_hint", [0, 3])
    def test_every_tree_indexed(self, seed, num_trees_hint):
        # Index every tree with a site left after its first, so that the
        # indexed sites meet tree transitions often
        ts = wright_fisher_ts(seed, num_trees_hint=num_trees_hint)
        A, present, continuous = reference.node_states(ts, ALLELES)
        m = ts.num_sites
        rho = np.full(m, 0.05)
        mu = np.full(m, 0.01)
        viterbi = make_matcher(ts)
        num_sparse_sites = 0
        for h in noisy_queries(ts, A, present, seed):
            match = viterbi.run(h, rho, mu, sparse_min_sites=1)
            path = path_by_site(ts, match.left, match.right, match.parent)
            np.testing.assert_array_equal(match.matched_haplotype, A[np.arange(m), path])
            args = (A, present, continuous, h, rho, mu, len(ALLELES), ts.num_nodes)
            value = reference.path_log_likelihood(*args, path)
            assert value == pytest.approx(
                reference.viterbi_log_likelihood(*args), rel=1e-9
            )
            num_sparse_sites += match.stats.num_sparse_sites
        assert num_sparse_sites > 0


class TestPerSiteRates:
    """
    Viterbi with rates that vary at every site, as with a genetic map, so
    that the cost of switching changes from site to site.
    """

    def rates(self, ts, seed):
        rng = np.random.default_rng(seed)
        m = ts.num_sites
        rho = 10 ** rng.uniform(-6, -0.3, size=m)
        mu = 10 ** rng.uniform(-4, -1, size=m)
        return rho, mu

    @pytest.mark.parametrize("seed", range(6))
    @pytest.mark.parametrize("num_trees_hint", [0, 2, 10])
    @pytest.mark.parametrize("sparse_min_sites", [None, FULL])
    def test_optimal(self, seed, num_trees_hint, sparse_min_sites):
        ts = wright_fisher_ts(seed, num_trees_hint=num_trees_hint)
        A, present, continuous = reference.node_states(ts, ALLELES)
        m = ts.num_sites
        rho, mu = self.rates(ts, seed)
        viterbi = make_matcher(ts)
        num_sparse_sites = 0
        for h in noisy_queries(ts, A, present, seed):
            match = viterbi.run(h, rho, mu, sparse_min_sites=sparse_min_sites)
            path = path_by_site(ts, match.left, match.right, match.parent)
            np.testing.assert_array_equal(match.matched_haplotype, A[np.arange(m), path])
            args = (A, present, continuous, h, rho, mu, len(ALLELES), ts.num_nodes)
            value = reference.path_log_likelihood(*args, path)
            optimum = reference.viterbi_log_likelihood(*args)
            assert value == pytest.approx(optimum, rel=1e-9)
            check_breakpoint_ranges(ts, match, args)
            num_sparse_sites += match.stats.num_sparse_sites
        # Sparse sites don't depend on the rates being the same at every site
        if sparse_min_sites is None and num_trees_hint == 0:
            assert num_sparse_sites > 0

    @pytest.mark.parametrize("name", list(EXAMPLES))
    @pytest.mark.parametrize("seed", range(3))
    def test_matrix(self, name, seed):
        ts = EXAMPLES[name]()
        A, present, continuous = reference.node_states(ts, ALLELES)
        rho, mu = self.rates(ts, seed)
        viterbi = tsls.Viterbi(tsls.Index(ts, alleles=ALLELES), extended_checks=True)
        for h in queries(ts, A, present):
            vm = viterbi.run_matrix(h, rho, mu).matrix
            V, c = reference.viterbi_matrix(
                A, present, continuous, h, rho, mu, len(ALLELES), ts.num_nodes
            )
            np.testing.assert_allclose(vm.normalisation_factor, c, rtol=1e-12)
            np.testing.assert_allclose(vm.decode(), V, rtol=1e-12, atol=1e-300)

    @pytest.mark.parametrize("rho", [0.5, 0.9])
    def test_reentry(self, rho):
        # Nodes leave and re-enter the tree; with frequent recombination
        # they can be the best nodes soon after.
        ts = gap_ts()
        A, present, continuous = reference.node_states(ts, ALLELES)
        m = ts.num_sites
        rho_a = np.full(m, rho)
        mu_a = np.full(m, 0.05)
        viterbi = tsls.Viterbi(tsls.Index(ts, alleles=ALLELES), extended_checks=True)
        for h in queries(ts, A, present):
            match = viterbi.run(h, rho_a, mu_a)
            path = path_by_site(ts, match.left, match.right, match.parent)
            np.testing.assert_array_equal(match.matched_haplotype, A[np.arange(m), path])
            args = (A, present, continuous, h, rho_a, mu_a, len(ALLELES), ts.num_nodes)
            value = reference.path_log_likelihood(*args, path)
            assert value == pytest.approx(
                reference.viterbi_log_likelihood(*args), rel=1e-9
            )
            check_breakpoint_ranges(ts, match, args)


class TestNodeStatistics:
    def test_viterbi_sparse_updates_fewer(self):
        ts = wright_fisher_ts(1, num_trees_hint=0)
        A, present, _ = reference.node_states(ts, ALLELES)
        viterbi = tsls.Viterbi(tsls.Index(ts, alleles=ALLELES))
        for h in noisy_queries(ts, A, present, 1):
            sparse = viterbi.run(h, 0.02, 0.01)
            full = viterbi.run(h, 0.02, 0.01, sparse_min_sites=FULL)
            assert full.stats.num_sparse_sites == 0
            if sparse.stats.num_sparse_sites > 0:
                assert sparse.stats.mean_num_updated < full.stats.mean_num_updated
            assert full.stats.mean_num_updated >= full.stats.mean_num_values

    def test_window_counts_sites(self):
        ts = wright_fisher_ts(2, num_trees_hint=2)
        m = ts.num_sites
        viterbi = tsls.Viterbi(tsls.Index(ts, alleles=ALLELES))
        h = np.zeros(m, dtype=np.int8)
        match = viterbi.run(h, 0.02, 0.01, 10, 20)
        assert match.stats.max_num_values >= match.stats.mean_num_values > 0


# The following tests are adapted from tskit's haplotype matching tests
# (python/tests/test_haplotype_matching.py and c/tests/test_haplotype_matching.c),
# from before the LsHmm engine was removed from tskit.


def check_against_reference(ts, h, rho, mu, *, rtol=1e-12):
    """
    Check the Viterbi path and the forward and backward matrices for the
    specified haplotype against the reference implementation, with constant
    rates rho and mu, and return the path by site.
    """
    A, present, continuous = reference.node_states(ts, ALLELES)
    m = ts.num_sites
    n = ts.num_nodes
    rho_a = np.full(m, rho)
    mu_a = np.full(m, mu)
    index = tsls.Index(ts, alleles=ALLELES)
    viterbi = tsls.Viterbi(index, extended_checks=True)
    forward = tsls.Forward(index, extended_checks=True)
    backward = tsls.Backward(index, extended_checks=True)
    match = viterbi.run(h, rho, mu)
    path = path_by_site(ts, match.left, match.right, match.parent)
    np.testing.assert_array_equal(match.matched_haplotype, A[np.arange(m), path])
    value = reference.path_log_likelihood(
        A, present, continuous, h, rho_a, mu_a, len(ALLELES), n, path
    )
    optimum = reference.viterbi_log_likelihood(
        A, present, continuous, h, rho_a, mu_a, len(ALLELES), n
    )
    assert value == pytest.approx(optimum, rel=1e-9)

    fm = forward.run(h, rho, mu)
    F, c = reference.forward(A, present, continuous, h, rho_a, mu_a, len(ALLELES), n)
    np.testing.assert_allclose(fm.normalisation_factor, c, rtol=rtol)
    np.testing.assert_allclose(fm.decode(), F, rtol=rtol, atol=1e-300)
    bm = backward.run(h, rho, mu, fm.normalisation_factor)
    B = reference.backward(A, present, continuous, h, rho_a, mu_a, len(ALLELES), n, c)
    np.testing.assert_allclose(bm.decode(), B, rtol=rtol, atol=1e-300)
    np.testing.assert_allclose(np.sum(F * B, axis=1), 1)
    check_allele_probabilities(index, h, rho, mu, A, F, B, c, rtol=rtol)
    return path


def unique_mutations_ts():
    # tskit's balanced tree example, with one mutation on each sample: the
    # mutation on sample j is at site j.
    #
    # 2.00┊    6    ┊
    #     ┊  ┏━┻━┓  ┊
    # 1.00┊  4   5  ┊
    #     ┊ ┏┻┓ ┏┻┓ ┊
    # 0.00┊ 0 1 2 3 ┊
    #     0         8
    tables = tskit.Tree.generate_balanced(4, span=8).tree_sequence.dump_tables()
    add_mutations(tables, [(2 * j + 1, "A", [(j, "C")]) for j in range(4)])
    return finalise(tables)


class TestUniqueMutationPaths:
    """
    Exact Viterbi paths on a balanced tree with a unique mutation on each
    sample, from tskit's TestSingleBalancedTreeExample. Recombination is
    much more likely than a mismatch, so the best path switches to avoid
    every mismatch.
    """

    rho = 0.1
    mu = 1e-4

    def path(self, h):
        ts = unique_mutations_ts()
        h = np.array(h, dtype=np.int8)
        return list(check_against_reference(ts, h, self.rho, self.mu))

    @pytest.mark.parametrize("j", range(4))
    def test_single_sample(self, j):
        h = [0, 0, 0, 0]
        h[j] = 1
        assert self.path(h) == [j] * 4

    @pytest.mark.parametrize("j", [1, 2])
    def test_single_sample_missing_flanks(self, j):
        h = [-1, 0, 0, -1]
        h[j] = 1
        assert self.path(h) == [j] * 4

    def test_switch_at_every_site(self):
        assert self.path([1, 1, 1, 1]) == [0, 1, 2, 3]

    def test_missing_flanks(self):
        # Sites 0 and 3 are copied from the samples of sites 1 and 2, since
        # copying anything else there needs another switch.
        assert self.path([-1, 1, 1, -1]) == [1, 1, 2, 2]

    def test_missing_middle(self):
        # One switch from sample 0 to sample 3, which can be at any of the
        # sites 1 to 3: we only require one switch.
        path = self.path([1, -1, -1, 1])
        assert path[0] == 0
        assert path[-1] == 3
        assert np.sum(np.diff(path) != 0) == 1


def mirror(ts):
    """
    Return ts with the coordinates reversed: a site at position x moves to
    L - 1 - x (so integer positions stay in [0, L)), and an edge [l, r)
    moves to [L - r, L - l). Sites stay at integer positions only if the
    original positions are integers.
    """
    L = ts.sequence_length
    tables = ts.dump_tables()
    edges = tables.edges
    left = edges.left.copy()
    edges.left = L - edges.right
    edges.right = L - left
    sites = tables.sites
    sites.position = L - 1 - sites.position
    tables.sort()
    tables.build_index()
    tables.compute_mutation_parents()
    return tables.tree_sequence()


class TestMirroring:
    """
    The HMM is reversible: matching the reversed haplotype against the
    mirrored tree sequence gives the same Viterbi optimum and posteriors
    (reversed). From tskit's TestMirroringHap.

    The likelihoods are the same apart from the initial probability, which
    depends on the first site: the HMM starts from the uniform distribution
    over all n nodes, and recombines at the first site too, so each node in
    the tree there starts with probability (1 - r + r P / n) / n, where P
    is the number of nodes in the tree at the first site.
    """

    def examples(self):
        for name in ["single_tree", "two_trees", "forest", "isolated_root"]:
            ts = EXAMPLES[name]()
            if np.all(ts.sites_position == np.floor(ts.sites_position)):
                yield ts

    @pytest.mark.parametrize(("rho", "mu"), PARAMS)
    def test_forward_backward(self, rho, mu):
        for ts in self.examples():
            mts = mirror(ts)
            A, present, _ = reference.node_states(ts, ALLELES)
            m = ts.num_sites
            n = ts.num_nodes
            for h in queries(ts, A, present):
                posteriors = []
                log_likelihoods = []
                for x, hx, P in [
                    (ts, h, np.sum(present[0])),
                    (mts, h[::-1].copy(), np.sum(present[-1])),
                ]:
                    index = tsls.Index(x, alleles=ALLELES)
                    forward = tsls.Forward(index, extended_checks=True)
                    backward = tsls.Backward(index, extended_checks=True)
                    fm = forward.run(hx, rho, mu)
                    bm = backward.run(hx, rho, mu, fm.normalisation_factor)
                    initial = np.log(1 - rho + rho * P / n)
                    log_likelihoods.append(fm.log_likelihood - initial)
                    posteriors.append(fm.decode() * bm.decode())
                assert log_likelihoods[0] == pytest.approx(log_likelihoods[1], rel=1e-12)
                np.testing.assert_allclose(
                    posteriors[0], posteriors[1][::-1], rtol=1e-9, atol=1e-15
                )
                assert m == mts.num_sites

    @pytest.mark.parametrize(("rho", "mu"), PARAMS)
    def test_viterbi(self, rho, mu):
        for ts in self.examples():
            mts = mirror(ts)
            A, present, continuous = reference.node_states(ts, ALLELES)
            mA, mpresent, mcontinuous = reference.node_states(mts, ALLELES)
            m = ts.num_sites
            n = ts.num_nodes
            rho_a = np.full(m, rho)
            mu_a = np.full(m, mu)
            for h in queries(ts, A, present):
                values = []
                for x, hx, states in [
                    (ts, h, (A, present, continuous)),
                    (mts, h[::-1].copy(), (mA, mpresent, mcontinuous)),
                ]:
                    viterbi = make_matcher(x)
                    match = viterbi.run(hx, rho, mu)
                    path = path_by_site(x, match.left, match.right, match.parent)
                    # The path starts with the initial probability
                    initial = np.log(reference.start_weight(states[1], rho_a, n))
                    values.append(
                        reference.path_log_likelihood(
                            *states, hx, rho_a, mu_a, len(ALLELES), n, path
                        )
                        - initial
                    )
                assert values[0] == pytest.approx(values[1], rel=1e-9)


@pytest.mark.parametrize(("rho", "mu"), PARAMS)
def test_all_missing(example, rho, mu):
    # From tskit's LSBase queries, which include a haplotype with every
    # site missing.
    ts, _, _, _ = example
    h = np.full(ts.num_sites, -1, dtype=np.int8)
    check_against_reference(ts, h, rho, mu)


class TestExtremeRates:
    """
    Recombination and mismatch probabilities near their limits, from the
    extreme values in tskit's tests.
    """

    # With 5 alleles, the mismatch probability must be less than 1 / 5 for
    # a match to be more likely than a mismatch.
    @pytest.mark.parametrize("rho", [0.999, 1e-6])
    @pytest.mark.parametrize("mu", [1e-6, 0.19])
    def test_against_reference(self, example, rho, mu):
        ts, A, present, _ = example
        for h in queries(ts, A, present):
            check_against_reference(ts, h, rho, mu, rtol=1e-10)


def comb_ts(n, num_sites, seed):
    """
    Return a comb (caterpillar) tree of n samples with random mutations,
    which gives many distinct values at each site (as tskit's
    test_caterpillar_tree_many_values).
    """
    rng = np.random.default_rng(seed)
    ts = tskit.Tree.generate_comb(n, span=num_sites).tree_sequence
    tables = ts.dump_tables()
    nodes = np.arange(ts.num_nodes - 1)
    mutations = []
    for j in range(num_sites):
        site_nodes = rng.choice(nodes, size=rng.integers(1, 4), replace=False)
        site_nodes = site_nodes[np.argsort(-ts.nodes_time[site_nodes])]
        states = rng.choice(ALLELES[1:], size=len(site_nodes))
        mutations.append((j, "A", list(zip(site_nodes, states))))
    add_mutations(tables, mutations)
    return finalise(tables)


@pytest.mark.parametrize("n", [8, 16, 32, 64])
def test_comb_many_values(n):
    ts = comb_ts(n, 12, seed=n)
    A, present, _ = reference.node_states(ts, ALLELES)
    rng = np.random.default_rng(1)
    for u in rng.choice(ts.samples(), size=3, replace=False):
        h = A[:, u].copy()
        h[rng.integers(0, ts.num_sites)] = 2
        check_against_reference(ts, h, 0.05, 0.01, rtol=1e-10)
    fm = make_forward(ts).run(A[:, 0], 0.05, 0.01)
    # The forward values aren't all compressed into a few nodes
    assert np.max(np.diff(fm.offsets)) > 4


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("num_samples", [10, 50])
def test_msprime_against_reference(seed, num_samples):
    # As tskit's TestSimulationExamples, with sequences as long as needed
    # for a few trees and sites.
    ts = msprime.sim_ancestry(
        num_samples,
        ploidy=1,
        sequence_length=100,
        recombination_rate=0.01,
        population_size=1,
        random_seed=seed,
    )
    ts = msprime.sim_mutations(ts, rate=0.1, random_seed=seed)
    assert ts.num_trees > 1
    assert ts.num_sites > 5
    A, present, _ = reference.node_states(ts, ALLELES)
    rng = np.random.default_rng(seed)
    held_out = rng.integers(0, ts.num_nodes, size=2)
    H = [A[:, u] for u in held_out]
    H.append(rng.integers(0, 4, size=ts.num_sites).astype(np.int8))
    for h in H:
        check_against_reference(ts, np.asarray(h, dtype=np.int8), 0.01, 0.01, rtol=1e-10)


def random_site_alleles(ts, seed):
    """
    Return a list of alleles for each site of ts: its states in a random
    order, and some of the other alleles in ALLELES that aren't in the tree
    sequence there, so the number of alleles differs between sites.
    """
    rng = np.random.default_rng(seed)
    lists = []
    for site in ts.sites():
        states = {site.ancestral_state} | {m.derived_state for m in site.mutations}
        others = [a for a in ALLELES if a not in states]
        extra = rng.choice(others, size=rng.integers(0, len(others) + 1), replace=False)
        site_alleles = list(states) + list(extra)
        rng.shuffle(site_alleles)
        lists.append([str(a) for a in site_alleles])
    return lists


def padded(lists):
    """
    Return the per-site allele lists as a 2D array padded with "", as tsinfer
    stores them and tsls.Index takes them.
    """
    width = max(len(row) for row in lists) + 1
    table = np.full((len(lists), width), "", dtype=object)
    for j, row in enumerate(lists):
        table[j, : len(row)] = row
    return table


class TestPerSiteAlleles:
    @pytest.mark.parametrize("seed", [1, 2])
    @pytest.mark.parametrize(("rho", "mu"), PARAMS)
    def test_against_reference(self, example, seed, rho, mu):
        ts, _, _, _ = example
        lists = random_site_alleles(ts, seed)
        num_alleles = np.array([len(row) for row in lists])
        A, present, continuous = reference.node_states(ts, lists)
        index = tsls.Index(ts, alleles=padded(lists))
        np.testing.assert_array_equal(index.num_alleles, num_alleles)
        m = ts.num_sites
        n = ts.num_nodes
        rho_a = np.full(m, rho)
        mu_a = np.full(m, mu)
        rng = np.random.default_rng(seed)
        H = [A[:, u] for u in range(n) if np.all(present[:, u])][:3]
        # Random haplotypes, including alleles that no node has at a site
        for _ in range(3):
            H.append((rng.random(m) * num_alleles).astype(np.int8))
        for h in H:
            h = np.asarray(h, dtype=np.int8)
            viterbi = tsls.Viterbi(index, extended_checks=True)
            forward = tsls.Forward(index, extended_checks=True)
            backward = tsls.Backward(index, extended_checks=True)
            match = viterbi.run(h, rho_a, mu_a)
            path = path_by_site(ts, match.left, match.right, match.parent)
            np.testing.assert_array_equal(match.matched_haplotype, A[np.arange(m), path])
            args = (A, present, continuous, h, rho_a, mu_a, num_alleles, n)
            value = reference.path_log_likelihood(*args, path)
            assert value == pytest.approx(
                reference.viterbi_log_likelihood(*args), rel=1e-9
            )
            fm = forward.run(h, rho_a, mu_a)
            F, c = reference.forward(*args)
            np.testing.assert_allclose(fm.decode(), F, rtol=1e-12, atol=1e-300)
            bm = backward.run(h, rho_a, mu_a, fm.normalisation_factor)
            B = reference.backward(*args, c)
            np.testing.assert_allclose(bm.decode(), B, rtol=1e-12, atol=1e-300)

    def test_padded_array(self, example):
        # An array of fixed-width strings and nested lists give the same as
        # an array of Python strings.
        ts, _, _, _ = example
        lists = random_site_alleles(ts, 3)
        table = padded(lists)
        m = ts.num_sites
        h = np.zeros(m, dtype=np.int8)
        results = []
        for alleles in [table, table.astype(str), table.tolist()]:
            index = tsls.Index(ts, alleles=alleles)
            np.testing.assert_array_equal(index.num_alleles, [len(r) for r in lists])
            np.testing.assert_array_equal(index.alleles, table)
            fm = tsls.Forward(index).run(h, 0.01, 0.01)
            results.append(fm.log_likelihood)
        assert results[0] == results[1] == results[2]

    def test_global_and_default_num_alleles(self):
        ts = single_tree_ts()
        assert list(tsls.Index(ts, alleles=ALLELES).num_alleles) == [5] * 4
        # Numbered from the tree sequence: the number of distinct states
        assert list(tsls.Index(ts).num_alleles) == [2, 2, 4, 4]

    def test_unseen_allele_is_mismatch(self):
        # A haplotype allele that is in a site's list but not in the tree
        # sequence there mismatches every node, as tsinfer needs for the
        # focal sites of an ancestor.
        tables = tskit.Tree.generate_balanced(2, span=4).tree_sequence.dump_tables()
        add_mutations(tables, [(1, "A", [(0, "C")]), (2, "A", [])])
        ts = finalise(tables)
        index = tsls.Index(ts, alleles=padded([["A", "C", "G"], ["A", "T"]]))
        viterbi = tsls.Viterbi(index)
        match = viterbi.run(np.array([2, 1], dtype=np.int8), 1e-3, 1e-3)
        assert list(match.matched_haplotype) == [0, 0]
        with pytest.raises(ValueError, match="Haplotype allele"):
            viterbi.run(np.array([3, 1], dtype=np.int8), 1e-3, 1e-3)

    def test_num_alleles_sets_mismatch_odds(self):
        # The forward likelihood of a haplotype that mismatches everything
        # at a site depends on the number of alleles there.
        tables = tskit.Tree.generate_balanced(2, span=4).tree_sequence.dump_tables()
        add_mutations(tables, [(1, "A", [(0, "C")])])
        ts = finalise(tables)
        mu = 0.01
        h = np.array([2], dtype=np.int8)
        lls = []
        for alleles in [[["A", "C", "G"]], [["A", "C", "G", "T", "-"]]]:
            forward = tsls.Forward(tsls.Index(ts, alleles=alleles))
            lls.append(forward.run(h, 0.1, mu).log_likelihood)
        # Every node (all of which are in the tree) mismatches, so the
        # likelihood is that of a mismatch.
        assert lls[0] == pytest.approx(np.log(mu))
        assert lls[1] == pytest.approx(lls[0])
        # A match costs more with more alleles
        h = np.array([0], dtype=np.int8)
        lls = []
        for alleles in [[["A", "C", "G"]], [["A", "C", "G", "T", "-"]]]:
            forward = tsls.Forward(tsls.Index(ts, alleles=alleles))
            lls.append(forward.run(h, 0.1, mu).log_likelihood)
        assert lls[0] > lls[1]

    @pytest.mark.parametrize(
        ("alleles", "match"),
        [
            # Padding before an allele
            ([["A", "", "C"], ["A"], ["A"], ["A"]], "padding"),
            # Wrong number of sites
            ([["G", "T"]], "one row for each"),
            # Duplicates within a site
            ([["G", "T", "G"], ["A", "C"], ["T", "A", "C"], ["C", "G"]], "unique"),
            # A state missing from a site's list
            ([["G"], ["A", "C"], ["T", "A", "C", "G"], ["C", "G", "A", "T"]], "not in"),
        ],
    )
    def test_errors(self, alleles, match):
        ts = single_tree_ts()
        with pytest.raises(ValueError, match=match):
            tsls.Index(ts, alleles=padded(alleles))

    def test_too_many_alleles(self):
        ts = single_tree_ts()
        alleles = [[f"x{k}" for k in range(127)] + ["G", "T"]] * ts.num_sites
        with pytest.raises(ValueError, match="Too many"):
            tsls.Index(ts, alleles=alleles)


def variant_alleles(ts):
    """
    Return the list of the alleles of each site as tskit numbers them.
    """
    return [list(v.alleles) for v in ts.variants(isolated_as_missing=False)]


class TestAllelesTable:
    """
    The alleles of an Index are a table with a row for each site, whichever
    way they were specified.
    """

    @pytest.mark.parametrize("convert", [list, tuple, np.array])
    def test_one_list(self, example, convert):
        ts, _, _, _ = example
        index = tsls.Index(ts, alleles=convert(ALLELES))
        assert index.alleles.shape == (ts.num_sites, len(ALLELES))
        assert index.alleles.dtype == object
        for row in index.alleles:
            assert list(row) == ALLELES
        assert list(index.num_alleles) == [len(ALLELES)] * ts.num_sites

    def test_table(self, example):
        ts, _, _, _ = example
        table = padded(random_site_alleles(ts, 4))
        index = tsls.Index(ts, alleles=table)
        assert index.alleles.dtype == object
        np.testing.assert_array_equal(index.alleles, table)
        assert index.alleles is index.alleles

    def test_table_is_copied(self):
        ts = single_tree_ts()
        table = padded(random_site_alleles(ts, 5))
        expected = table.copy()
        index = tsls.Index(ts, alleles=table)
        table[:] = "X"
        np.testing.assert_array_equal(index.alleles, expected)

    @pytest.mark.parametrize("alleles", [None, ALLELES, "table"])
    def test_read_only(self, alleles):
        ts = single_tree_ts()
        if alleles == "table":
            alleles = padded(random_site_alleles(ts, 6))
        index = tsls.Index(ts, alleles=alleles)
        with pytest.raises(ValueError, match="read-only"):
            index.alleles[0, 0] = "X"

    @pytest.mark.parametrize("name", list(EXAMPLES))
    def test_default(self, name):
        # By default the alleles are those of tskit's variants
        ts = EXAMPLES[name]()
        index = tsls.Index(ts)
        lists = variant_alleles(ts)
        assert index.alleles.dtype == object
        assert index.alleles.shape == (ts.num_sites, max(len(row) for row in lists))
        for row, alleles, num_alleles in zip(index.alleles, lists, index.num_alleles):
            assert num_alleles == max(len(alleles), 2)
            assert list(row[: len(alleles)]) == alleles
            assert np.all(row[len(alleles) :] == "")
        assert index.alleles is index.alleles

    def test_default_site_without_mutations(self):
        # The site has two allele indices, and one allele
        tables = tskit.Tree.generate_balanced(2, span=4).tree_sequence.dump_tables()
        add_mutations(tables, [(1, "A", [(0, "C"), (1, "G")]), (2, "T", [])])
        index = tsls.Index(finalise(tables))
        assert index.alleles.tolist() == [["A", "C", "G"], ["T", "", ""]]
        assert list(index.num_alleles) == [3, 2]

    def test_default_no_mutations(self):
        tables = tskit.Tree.generate_balanced(2, span=4).tree_sequence.dump_tables()
        add_mutations(tables, [(1, "A", []), (2, "T", [])])
        index = tsls.Index(finalise(tables))
        assert index.alleles.tolist() == [["A", ""], ["T", ""]]
        assert list(index.num_alleles) == [2, 2]

    @pytest.mark.parametrize("alleles", [None, ALLELES])
    def test_no_sites(self, alleles):
        index = tsls.Index(no_sites_ts(), alleles=alleles)
        assert index.alleles.shape == (0, 2 if alleles is None else len(ALLELES))
        assert len(index.num_alleles) == 0

    @pytest.mark.parametrize("alleles", [None, ALLELES])
    def test_decode_genotypes(self, example, alleles):
        # The table gives the states of tskit's genotypes, numbered in the
        # same way as the Index.
        ts, _, _, _ = example
        index = tsls.Index(ts, alleles=alleles)
        if alleles is not None:
            alleles = tuple(alleles)
        G = ts.genotype_matrix(alleles=alleles, isolated_as_missing=False)
        states = np.array(
            [
                [v.alleles[g] for g in v.genotypes]
                for v in ts.variants(isolated_as_missing=False)
            ]
        )
        sites = np.arange(ts.num_sites)
        for k in range(ts.num_samples):
            decoded = index.alleles[sites, G[:, k]]
            assert list(decoded) == list(states[:, k])

    @pytest.mark.parametrize(
        "alleles",
        [
            # A string is not a list of alleles
            "ACGT",
            # Lists of different lengths
            [["A", "C"], ["A"], ["A", "C"], ["A", "C"]],
            # Not strings
            [0, 1],
            [b"A", b"C"],
            # More than two dimensions
            [[["A", "C"]] * 2] * 4,
            np.empty((4, 0, 2), dtype=object),
        ],
    )
    def test_bad_alleles(self, alleles):
        ts = single_tree_ts()
        assert ts.num_sites == 4
        with pytest.raises(ValueError, match="alleles must be strings"):
            tsls.Index(ts, alleles=alleles)

    def test_table_not_strings(self):
        ts = single_tree_ts()
        with pytest.raises(TypeError):
            tsls.Index(ts, alleles=[[0, 1]] * ts.num_sites)

    def test_num_alleles_does_not_change(self):
        index = tsls.Index(single_tree_ts())
        before = index.num_alleles
        _ = index.alleles
        np.testing.assert_array_equal(index.num_alleles, before)


def all_tables_ts():
    """
    Return a tree sequence with rows in every table, metadata, known
    mutation times, and nodes with individuals and populations.
    """
    demography = msprime.Demography.island_model([10, 10], migration_rate=0.1)
    ts = msprime.sim_ancestry(
        {0: 3, 1: 3},
        demography=demography,
        sequence_length=50,
        recombination_rate=0.02,
        record_migrations=True,
        random_seed=4,
    )
    ts = msprime.sim_mutations(ts, rate=0.05, random_seed=4)
    tables = ts.dump_tables()
    tables.metadata_schema = tskit.MetadataSchema.permissive_json()
    tables.metadata = {"a": 1}
    for table in [tables.nodes, tables.edges, tables.sites, tables.mutations]:
        table.packset_metadata([b"abc"] * table.num_rows)
    ts = tables.tree_sequence()
    for table in ts.tables.table_name_map.values():
        assert table.num_rows > 0
    assert ts.num_trees > 1
    assert np.all(ts.nodes_individual[ts.samples()] != tskit.NULL)
    assert not np.any(tskit.is_unknown_time(ts.mutations_time))
    return ts


def no_sites_ts():
    return tskit.Tree.generate_balanced(4, span=8).tree_sequence


HMM_TABLES_EXAMPLES = dict(EXAMPLES, all_tables=all_tables_ts, no_sites=no_sites_ts)


class TestHmmTables:
    """
    Tests for _hmm_tables, which returns the tables of a tree sequence that
    an Index is built from, in tskit's dictionary encoding.
    """

    # The columns that are views of the tree sequence's columns
    COLUMNS = {
        "nodes": ["flags", "time"],
        "edges": ["left", "right", "parent", "child"],
        "sites": ["position", "ancestral_state", "ancestral_state_offset"],
        "mutations": [
            "site",
            "node",
            "parent",
            "derived_state",
            "derived_state_offset",
        ],
    }
    # The columns of the tables that are left empty, and their types
    EMPTY_COLUMNS = {
        "individuals": {"flags": np.uint32},
        "migrations": {
            "left": np.float64,
            "right": np.float64,
            "node": np.int32,
            "source": np.int32,
            "dest": np.int32,
            "time": np.float64,
        },
        "populations": {"metadata": np.int8, "metadata_offset": np.uint64},
        "provenances": {
            "timestamp": np.int8,
            "timestamp_offset": np.uint64,
            "record": np.int8,
            "record_offset": np.uint64,
        },
    }

    @pytest.mark.parametrize("name", list(HMM_TABLES_EXAMPLES))
    def test_keys(self, name):
        tables = _hmm_tables(HMM_TABLES_EXAMPLES[name]())
        assert set(tables) == {
            "sequence_length",
            "indexes",
            *self.COLUMNS,
            *self.EMPTY_COLUMNS,
        }

    @pytest.mark.parametrize("name", list(HMM_TABLES_EXAMPLES))
    def test_sequence_length(self, name):
        ts = HMM_TABLES_EXAMPLES[name]()
        assert _hmm_tables(ts)["sequence_length"] == ts.sequence_length

    @pytest.mark.parametrize("name", list(HMM_TABLES_EXAMPLES))
    def test_columns(self, name):
        ts = HMM_TABLES_EXAMPLES[name]()
        tables = _hmm_tables(ts)
        for table_name, columns in self.COLUMNS.items():
            table = getattr(ts.tables, table_name)
            assert list(tables[table_name]) == columns
            for column in columns:
                array = tables[table_name][column]
                expected = getattr(table, column)
                assert array.dtype == expected.dtype
                np.testing.assert_array_equal(array, expected)

    @pytest.mark.parametrize("name", list(HMM_TABLES_EXAMPLES))
    def test_indexes(self, name):
        ts = HMM_TABLES_EXAMPLES[name]()
        indexes = _hmm_tables(ts)["indexes"]
        assert list(indexes) == ["edge_insertion_order", "edge_removal_order"]
        np.testing.assert_array_equal(
            indexes["edge_insertion_order"], ts.indexes_edge_insertion_order
        )
        np.testing.assert_array_equal(
            indexes["edge_removal_order"], ts.indexes_edge_removal_order
        )

    def test_columns_are_views(self):
        # Nothing is copied: the columns are the memory of the tree sequence
        ts = all_tables_ts()
        tables = _hmm_tables(ts)
        for table_name, columns in self.COLUMNS.items():
            table = getattr(ts.tables, table_name)
            for column in columns:
                array = tables[table_name][column]
                assert len(array) > 0
                assert not array.flags.owndata
                assert not array.flags.writeable
                assert np.shares_memory(array, getattr(table, column))
        indexes = tables["indexes"]
        assert np.shares_memory(
            indexes["edge_insertion_order"], ts.indexes_edge_insertion_order
        )
        assert np.shares_memory(
            indexes["edge_removal_order"], ts.indexes_edge_removal_order
        )

    @pytest.mark.parametrize("name", list(HMM_TABLES_EXAMPLES))
    def test_empty_tables(self, name):
        tables = _hmm_tables(HMM_TABLES_EXAMPLES[name]())
        for table_name, columns in self.EMPTY_COLUMNS.items():
            assert list(tables[table_name]) == list(columns)
            for column, dtype in columns.items():
                array = tables[table_name][column]
                assert array.dtype == dtype
                if column.endswith("_offset"):
                    assert list(array) == [0]
                else:
                    assert len(array) == 0

    def test_no_metadata(self):
        ts = all_tables_ts()
        assert len(ts.tables.metadata_bytes) > 0
        tables = _hmm_tables(ts)
        assert "metadata" not in tables
        assert "metadata_schema" not in tables
        for table_name in self.COLUMNS:
            assert len(getattr(ts.tables, table_name).metadata) > 0
            assert "metadata" not in tables[table_name]
            assert "metadata_offset" not in tables[table_name]
            assert "metadata_schema" not in tables[table_name]

    @pytest.mark.parametrize("name", list(HMM_TABLES_EXAMPLES))
    def test_tskit_round_trip(self, name):
        # tskit reads the dictionary as a tree sequence with the same trees,
        # sites and mutations, and nothing else.
        ts = HMM_TABLES_EXAMPLES[name]()
        tables = tskit.TableCollection.fromdict(_hmm_tables(ts))
        assert tables.has_index()
        other = tables.tree_sequence()
        assert other.sequence_length == ts.sequence_length
        np.testing.assert_array_equal(other.nodes_flags, ts.nodes_flags)
        np.testing.assert_array_equal(other.nodes_time, ts.nodes_time)
        assert np.all(other.nodes_individual == tskit.NULL)
        assert np.all(other.nodes_population == tskit.NULL)
        assert other.tables.edges.equals(ts.tables.edges, ignore_metadata=True)
        assert other.tables.sites.equals(ts.tables.sites, ignore_metadata=True)
        for column in self.COLUMNS["mutations"]:
            np.testing.assert_array_equal(
                getattr(other.tables.mutations, column),
                getattr(ts.tables.mutations, column),
            )
        assert np.all(tskit.is_unknown_time(other.mutations_time))
        for table_name in ["nodes", "edges", "sites", "mutations"]:
            assert len(getattr(other.tables, table_name).metadata) == 0
        for table_name in self.EMPTY_COLUMNS:
            assert getattr(other.tables, table_name).num_rows == 0
        assert len(other.tables.metadata_bytes) == 0


class TestIndexTables:
    """
    An Index is built from the nodes, edges, sites and mutations of the
    tree sequence, without their metadata, and nothing else.
    """

    def plain_ts(self, ts):
        # The same trees and mutations, and nothing else
        tables = tskit.TableCollection(ts.sequence_length)
        tables.nodes.set_columns(flags=ts.nodes_flags, time=ts.nodes_time)
        tables.edges.set_columns(
            left=ts.edges_left,
            right=ts.edges_right,
            parent=ts.edges_parent,
            child=ts.edges_child,
        )
        sites = ts.tables.sites
        tables.sites.set_columns(
            position=sites.position,
            ancestral_state=sites.ancestral_state,
            ancestral_state_offset=sites.ancestral_state_offset,
        )
        mutations = ts.tables.mutations
        tables.mutations.set_columns(
            site=mutations.site,
            node=mutations.node,
            parent=mutations.parent,
            derived_state=mutations.derived_state,
            derived_state_offset=mutations.derived_state_offset,
        )
        tables.build_index()
        return tables.tree_sequence()

    def test_other_tables_and_metadata(self):
        ts = all_tables_ts()
        index1 = tsls.Index(ts)
        index2 = tsls.Index(self.plain_ts(ts))
        np.testing.assert_array_equal(index1.num_alleles, index2.num_alleles)
        viterbi1 = tsls.Viterbi(index1, extended_checks=True)
        viterbi2 = tsls.Viterbi(index2, extended_checks=True)
        forward1 = tsls.Forward(index1, extended_checks=True)
        forward2 = tsls.Forward(index2, extended_checks=True)
        G = ts.genotype_matrix()
        for j in range(ts.num_samples):
            h = G[:, j].astype(np.int8)
            assert_matches_equal(
                viterbi1.run(h, 0.01, 0.01), viterbi2.run(h, 0.01, 0.01)
            )
            fm1 = forward1.run(h, 0.01, 0.01)
            fm2 = forward2.run(h, 0.01, 0.01)
            np.testing.assert_array_equal(fm1.decode(), fm2.decode())


def mostly_missing(H, seed, fractions=(0.5, 0.9, 1)):
    """
    Return the haplotypes with each of the specified fractions of their
    sites missing, at random.
    """
    rng = np.random.default_rng(seed)
    result = []
    for h in H:
        for fraction in fractions:
            h = np.array(h, dtype=np.int8)
            h[rng.random(len(h)) < fraction] = tsls.MISSING_DATA
            result.append(h)
    return result


def check_allele_probabilities_against_reference(ts, h, rho, mu, alleles=ALLELES):
    """
    Check the allele probabilities of the haplotype against the reference
    implementation, with a rate for every site or one for all of them, and
    one list of alleles for every site or a list for each.
    """
    per_site = not isinstance(alleles[0], str)
    index = tsls.Index(ts, alleles=padded(alleles) if per_site else alleles)
    A, present, continuous = reference.node_states(ts, alleles)
    m = ts.num_sites
    rho_a = np.broadcast_to(rho, m)
    mu_a = np.broadcast_to(mu, m)
    args = (A, present, continuous, h, rho_a, mu_a, index.num_alleles, ts.num_nodes)
    F, c = reference.forward(*args)
    B = reference.backward(*args, c)
    return check_allele_probabilities(index, h, rho, mu, A, F, B, c, rtol=1e-9)


class TestAlleleProbabilities:
    """
    AlleleProbabilities.run for haplotypes that are mostly missing, as
    when imputing: the sites with no allele are not passes over the nodes.
    The tests against the reference implementation above check it for
    haplotypes with alleles at most of their sites.
    """

    def test_index(self):
        ts = two_tree_ts()
        index = tsls.Index(ts)
        allele_probabilities = tsls.AlleleProbabilities(index)
        assert allele_probabilities.index is index
        for bad_index in [ts, None, _tsls.Index(_hmm_tables(ts))]:
            with pytest.raises(TypeError, match="index must be a tsls.Index"):
                tsls.AlleleProbabilities(bad_index)
        with pytest.raises(TypeError):
            tsls.AlleleProbabilities(index, extended_checks=True)

    @pytest.mark.parametrize(("rho", "mu"), PARAMS)
    def test_examples(self, example, rho, mu):
        ts, A, present, _ = example
        for h in mostly_missing(queries(ts, A, present)[:4], 1):
            check_allele_probabilities_against_reference(ts, h, rho, mu)

    @pytest.mark.parametrize("seed", [1, 2, 3])
    @pytest.mark.parametrize("num_trees_hint", [0, 6, 30])
    def test_wright_fisher(self, seed, num_trees_hint):
        ts = wright_fisher_ts(seed, num_trees_hint=num_trees_hint)
        A, present, _ = reference.node_states(ts, ALLELES)
        rng = np.random.default_rng(seed)
        m = ts.num_sites
        rates = [
            (0.02, 0.01),
            (10 ** rng.uniform(-4, -0.5, size=m), 10 ** rng.uniform(-3, -1, size=m)),
            # The scale of the values moves fast between the sites with
            # alleles, or not at all
            (0.9, 0.19),
            (1e-8, 1e-8),
            (1, 0.01),
            (0, 0.01),
        ]
        for h in mostly_missing(noisy_queries(ts, A, present, seed)[:2], seed):
            for rho, mu in rates:
                check_allele_probabilities_against_reference(ts, h, rho, mu)

    @pytest.mark.parametrize("seed", [1, 2])
    def test_per_site_alleles(self, example, seed):
        # The alleles are numbered as the Index numbers them, and a site
        # has no probability of an allele that is not in its list
        ts, _, _, _ = example
        lists = random_site_alleles(ts, seed)
        num_alleles = np.array([len(row) for row in lists])
        rng = np.random.default_rng(seed)
        for fraction in [0, 0.7]:
            h = (rng.random(ts.num_sites) * num_alleles).astype(np.int8)
            h[rng.random(ts.num_sites) < fraction] = tsls.MISSING_DATA
            Q = check_allele_probabilities_against_reference(
                ts, h, 0.02, 0.01, alleles=lists
            )
            assert Q.shape[1] == np.max(num_alleles)
            for j, row in enumerate(lists):
                assert np.all(Q[j, len(row) :] == 0)

    def test_no_data(self):
        # With no alleles, and every node in the tree at every site, the
        # nodes are equally likely
        ts = single_tree_ts()
        A, present, _ = reference.node_states(ts, ALLELES)
        assert np.all(present)
        allele_probabilities = make_allele_probabilities(ts)
        h = np.full(ts.num_sites, tsls.MISSING_DATA, dtype=np.int8)
        Q, norm = allele_probabilities.run(h, 0.1, 0.01)
        for allele in range(len(ALLELES)):
            np.testing.assert_allclose(
                Q[:, allele], np.mean(A == allele, axis=1), atol=1e-12
            )
        np.testing.assert_allclose(norm, 1 - (len(ALLELES) - 1) * 0.01)

    def test_observed_allele(self):
        # With little mismatch, a site is copied from a node with the
        # allele of the haplotype
        ts = two_tree_ts()
        A, present, _ = reference.node_states(ts, ALLELES)
        allele_probabilities = make_allele_probabilities(ts)
        for h in queries(ts, A, present)[:3]:
            Q, _ = allele_probabilities.run(h, 0.01, 1e-6)
            assert np.all(Q[np.arange(ts.num_sites), h] > 0.999)

    def test_log_likelihood(self, example):
        ts, A, present, _ = example
        allele_probabilities = make_allele_probabilities(ts)
        forward = tsls.Forward(allele_probabilities.index)
        for h in mostly_missing(queries(ts, A, present)[:2], 2, [0, 0.8]):
            _, norm = allele_probabilities.run(h, 0.02, 0.01)
            log_likelihood = forward.run(h, 0.02, 0.01).log_likelihood
            assert np.sum(np.log(norm)) == pytest.approx(log_likelihood)

    def test_repeated_runs(self):
        # A run leaves nothing for the runs after it but its working
        # memory: an object gives the same results as a new one for each
        ts = wright_fisher_ts(5, num_trees_hint=12)
        A, present, _ = reference.node_states(ts, ALLELES)
        allele_probabilities = make_allele_probabilities(ts)
        H = mostly_missing(noisy_queries(ts, A, present, 5)[:3], 5)
        parameters = rate_parameters(ts.num_sites)
        for j, h in enumerate(H + H[::-1]):
            rho, mu, _ = parameters[j % len(parameters)]
            result = allele_probabilities.run(h, rho, mu)
            expected = tsls.AlleleProbabilities(allele_probabilities.index).run(
                h, rho, mu
            )
            for x, y in zip(result, expected):
                np.testing.assert_array_equal(x, y)

    def test_scalar_rates(self):
        ts = two_tree_ts()
        A, present, _ = reference.node_states(ts, ALLELES)
        allele_probabilities = make_allele_probabilities(ts)
        rho_a = np.full(ts.num_sites, 0.02)
        mu_a = np.full(ts.num_sites, 0.01)
        for rho, mu in [(0.02, 0.01), (rho_a, 0.01), (0.02, mu_a)]:
            for h in queries(ts, A, present):
                for x, y in zip(
                    allele_probabilities.run(h, rho_a, mu_a),
                    allele_probabilities.run(h, rho, mu),
                ):
                    np.testing.assert_array_equal(x, y)

    def test_threads(self):
        # Objects in different threads share an Index
        ts = wright_fisher_ts(6, num_trees_hint=12)
        A, present, _ = reference.node_states(ts, ALLELES)
        index = tsls.Index(ts, alleles=ALLELES)
        H = mostly_missing(noisy_queries(ts, A, present, 6), 6)
        allele_probabilities = tsls.AlleleProbabilities(index)
        expected = [allele_probabilities.run(h, 0.02, 0.01) for h in H]

        def run(k):
            allele_probabilities = tsls.AlleleProbabilities(index)
            results = []
            for j in range(4 * len(H)):
                h = H[(j + k) % len(H)]
                results.append(allele_probabilities.run(h, 0.02, 0.01))
            return results

        with concurrent.futures.ThreadPoolExecutor(4) as executor:
            all_results = list(executor.map(run, range(8)))
        for k, results in enumerate(all_results):
            for j, result in enumerate(results):
                for x, y in zip(result, expected[(j + k) % len(H)]):
                    np.testing.assert_array_equal(x, y)

    def test_match_impossible(self):
        # No node has "-" at the first site, and there is no mismatch
        ts = two_tree_ts()
        allele_probabilities = make_allele_probabilities(ts)
        h = np.full(ts.num_sites, tsls.MISSING_DATA, dtype=np.int8)
        h[0] = ALLELES.index("-")
        with pytest.raises(tsls.MatchImpossible):
            allele_probabilities.run(h, 0.01, 0)
        Q, _ = allele_probabilities.run(h, 0.01, 0.01)
        np.testing.assert_allclose(np.sum(Q, axis=1), 1)

    def test_bad_haplotype(self):
        ts = two_tree_ts()
        allele_probabilities = make_allele_probabilities(ts)
        h = np.zeros(ts.num_sites, dtype=np.int8)
        with pytest.raises(ValueError, match="haplotype"):
            allele_probabilities.run(h[:-1], 0.01, 0.01)
        h[1] = len(ALLELES)
        with pytest.raises(ValueError, match="Haplotype allele"):
            allele_probabilities.run(h, 0.01, 0.01)

    def test_no_sites(self):
        allele_probabilities = tsls.AlleleProbabilities(tsls.Index(no_sites_ts()))
        Q, norm = allele_probabilities.run(np.zeros(0, dtype=np.int8), 0.01, 0.01)
        assert Q.shape == (0, 0)
        assert norm.shape == (0,)


def test_match_outside_window_is_missing():
    ts = two_tree_ts()
    m = ts.num_sites
    viterbi = tsls.Viterbi(tsls.Index(ts, alleles=ALLELES))
    h = np.zeros(m, dtype=np.int8)
    match = viterbi.run(h, 0.01, 0.01, 2, 4)
    assert np.all(match.matched_haplotype[:2] == tsls.MISSING_DATA)
    assert np.all(match.matched_haplotype[4:] == tsls.MISSING_DATA)
    assert np.all(match.matched_haplotype[2:4] >= 0)
    matched = viterbi.run_matrix(h, 0.01, 0.01, 1, 3).path.matched_haplotype
    assert np.all(matched[:1] == tsls.MISSING_DATA)
    assert np.all(matched[3:] == tsls.MISSING_DATA)


def test_viterbi_defaults():
    # By default run matches every site, as run_matrix does.
    ts = two_tree_ts()
    m = ts.num_sites
    viterbi = tsls.Viterbi(tsls.Index(ts, alleles=ALLELES))
    h = np.zeros(m, dtype=np.int8)
    match = viterbi.run(h, 0.01, 0.01)
    assert (match.start, match.end) == (0, m)
    for other in [
        viterbi.run(h, 0.01, 0.01, 0, m),
        viterbi.run(h, 0.01, 0.01, start=0, end=m),
        viterbi.run_matrix(h, 0.01, 0.01).path,
    ]:
        assert_matches_equal(match, other)
        assert (other.start, other.end) == (0, m)
    assert np.all(match.matched_haplotype != tsls.MISSING_DATA)


def test_viterbi_path():
    ts = two_tree_ts()
    m = ts.num_sites
    A, _, _ = reference.node_states(ts, ALLELES)
    viterbi = tsls.Viterbi(tsls.Index(ts, alleles=ALLELES))
    # Copy node 4 (only in the left tree) then node 7 (only in the right)
    h = np.concatenate([A[:3, 4], A[3:, 7]])
    match = viterbi.run(h, 1e-2, 1e-3)
    assert isinstance(match, tsls.Path)
    assert len(match.left) == len(match.right) == len(match.parent) == 2
    assert match.left.dtype == np.float64
    assert match.right.dtype == np.float64
    assert match.parent.dtype == np.int32
    assert len(match.left_min) == len(match.left_max) == 2
    assert match.left_min.dtype == np.float64
    assert match.left_max.dtype == np.float64
    assert match.matched_haplotype.dtype == np.int8
    assert match.matched_haplotype.shape == (m,)
    assert (match.start, match.end) == (0, m)
    assert isinstance(match.stats, tsls.ViterbiStats)

    result = viterbi.run_matrix(h, 1e-2, 1e-3, 1, m - 1)
    assert isinstance(result, tuple)
    assert result._fields == ("path", "matrix")
    match, matrix = result
    assert isinstance(match, tsls.Path)
    assert (match.start, match.end) == (1, m - 1)
    assert isinstance(matrix, tsls.CompressedMatrix)
    assert matrix.num_sites == m
    assert matrix.flags is not None
    assert_matches_equal(match, viterbi.run(h, 1e-2, 1e-3, 1, m - 1))


STATISTICS = [
    "mean_traceback_size",
    "mean_num_values",
    "max_num_values",
    "mean_num_updated",
    "mean_delta_size",
    "num_sparse_sites",
]


def test_viterbi_path_statistics():
    ts = wright_fisher_ts(1, num_trees_hint=0)
    A, present, _ = reference.node_states(ts, ALLELES)
    m = ts.num_sites
    viterbi = tsls.Viterbi(tsls.Index(ts, alleles=ALLELES))
    h1, h2 = noisy_queries(ts, A, present, 1)[:2]

    match1 = viterbi.run(h1, 0.02, 0.01)
    stats1 = dataclasses.asdict(match1.stats)
    assert list(stats1) == STATISTICS
    # The statistics are those of the match, and not of the Viterbi
    for name in STATISTICS:
        assert not hasattr(viterbi, name)
    assert match1.stats.mean_traceback_size > 0
    assert match1.stats.max_num_values >= match1.stats.mean_num_values > 0
    assert match1.stats.mean_num_updated > 0
    assert match1.stats.mean_delta_size > 0
    assert match1.stats.num_sparse_sites > 0

    # A match keeps its statistics when the Viterbi is run again
    match2 = viterbi.run_matrix(h2, 0.3, 0.05, 10, m - 10).path
    stats2 = dataclasses.asdict(match2.stats)
    assert stats2 != stats1
    assert match2.stats.num_sparse_sites == 0
    assert dataclasses.asdict(match1.stats) == stats1
    viterbi.run(h1, 0.02, 0.01)
    assert dataclasses.asdict(match2.stats) == stats2
    # The statistics cannot be changed
    with pytest.raises(dataclasses.FrozenInstanceError):
        match2.stats.num_sparse_sites = 1


def rate_parameters(m):
    """
    Return a list of (recombination, mismatch, options) parameters for m
    sites, with scalar and per-site rates, and each of the options of
    Viterbi.run given and then left out.
    """
    rng = np.random.default_rng(7)
    return [
        (0.02, 0.01, {}),
        (10 ** rng.uniform(-4, -0.5, size=m), 0.05, {}),
        (0.2, 10 ** rng.uniform(-3, -1, size=m), {"sparse_min_sites": 1}),
        (0.02, 0.01, {}),
        (0.05, 0.02, {"prune_threshold": 0.2}),
        (0.05, 0.02, {}),
        (0.05, 0.02, {"sparse_min_sites": FULL}),
        (0.05, 0.02, {"prune_threshold": 1e-2, "sparse_min_sites": 1}),
        (0.5, 0.2, {}),
    ]


@pytest.mark.parametrize("name", list(EXAMPLES))
def test_parameters_change(name):
    # The results of a run depend only on its parameters, and not on those of
    # the runs before it: one object for each algorithm gives the same
    # results as new objects for every run.
    ts = EXAMPLES[name]()
    index = tsls.Index(ts, alleles=ALLELES)
    A, present, _ = reference.node_states(ts, ALLELES)
    m = ts.num_sites
    classes = [tsls.Viterbi, tsls.Forward, tsls.Backward]
    reused = [cls(index, extended_checks=True) for cls in classes]
    H = queries(ts, A, present)
    for j, (rho, mu, options) in enumerate(rate_parameters(m)):
        h = H[j % len(H)]
        matrix_options = {
            key: value for key, value in options.items() if key == "prune_threshold"
        }
        results = []
        new = [cls(index, extended_checks=True) for cls in classes]
        for viterbi, forward, backward in [reused, new]:
            match = viterbi.run(h, rho, mu, **options)
            vm = viterbi.run_matrix(h, rho, mu, **matrix_options)
            fm = forward.run(h, rho, mu)
            bm = backward.run(h, rho, mu, fm.normalisation_factor)
            results.append((match, vm, fm, bm))
        (match1, vm1, fm1, bm1), (match2, vm2, fm2, bm2) = results
        assert_matches_equal(match1, match2)
        assert_matches_equal(vm1.path, vm2.path)
        assert match1.stats.mean_traceback_size == match2.stats.mean_traceback_size
        assert match1.stats.num_sparse_sites == match2.stats.num_sparse_sites
        for x, y in [(vm1.matrix, vm2.matrix), (fm1, fm2), (bm1, bm2)]:
            for attr in ["normalisation_factor", "offsets", "nodes", "values"]:
                np.testing.assert_array_equal(getattr(x, attr), getattr(y, attr))


@pytest.mark.parametrize("name", list(EXAMPLES))
def test_scalar_rates(name):
    # One recombination or mismatch probability is used for every site.
    ts = EXAMPLES[name]()
    m = ts.num_sites
    A, present, _ = reference.node_states(ts, ALLELES)
    index = tsls.Index(ts, alleles=ALLELES)
    viterbi = tsls.Viterbi(index)
    forward = tsls.Forward(index)
    backward = tsls.Backward(index)
    rho_a = np.full(m, 0.02)
    mu_a = np.full(m, 0.01)
    for rho, mu in [(0.02, 0.01), (rho_a, 0.01), (0.02, mu_a)]:
        for h in queries(ts, A, present):
            assert_matches_equal(viterbi.run(h, rho_a, mu_a), viterbi.run(h, rho, mu))
            assert_matches_equal(
                viterbi.run_matrix(h, rho_a, mu_a).path,
                viterbi.run_matrix(h, rho, mu).path,
            )
            fm1 = forward.run(h, rho_a, mu_a)
            fm2 = forward.run(h, rho, mu)
            assert fm1.log_likelihood == fm2.log_likelihood
            bm1 = backward.run(h, rho_a, mu_a, fm1.normalisation_factor)
            bm2 = backward.run(h, rho, mu, fm2.normalisation_factor)
            np.testing.assert_array_equal(bm1.values, bm2.values)


def test_missing_data_value():
    assert tsls.MISSING_DATA == -1
    ts = two_tree_ts()
    m = ts.num_sites
    index = tsls.Index(ts, alleles=ALLELES)
    viterbi = tsls.Viterbi(index)
    forward = tsls.Forward(index)
    h = np.full(m, tsls.MISSING_DATA, dtype=np.int8)
    # A haplotype of missing data matches everything.
    assert forward.run(h, 0.01, 0.01).log_likelihood <= 0
    viterbi.run(h, 0.01, 0.01)


def test_exception_names():
    # Tracebacks and the documentation show the public names.
    for exception in [tsls.LibraryError, tsls.MatchImpossible]:
        assert exception.__module__ == "tsls"
        assert issubclass(exception, Exception)


def test_removed_arguments():
    ts = two_tree_ts()
    viterbi = tsls.Viterbi(tsls.Index(ts))
    h = np.zeros(ts.num_sites, dtype=np.int8)
    # find_path is now Viterbi.run, which has no array to write the match into.
    assert not hasattr(viterbi, "find_path")
    with pytest.raises(TypeError):
        viterbi.run(
            h, 0.01, 0.01, 0, ts.num_sites, np.zeros(ts.num_sites, dtype=np.int8)
        )
    with pytest.raises(TypeError):
        viterbi.run(h)


@pytest.mark.parametrize("sparse_min_sites", [1, FULL])
@pytest.mark.parametrize("model", reference.MODELS)
def test_seeded_tied_nodes(model, sparse_min_sites):
    # Two components of sizes three and two, and an isolated sample (node 4).
    # Complete recombination makes every present predecessor optimal at site 1.
    ts = leaves_ts([[0, 0]] * 4, [(0, 2, 0, 1), (0, 2, 0, 2), (0, 2, 5, 3)], 1)
    viterbi = tsls.Viterbi(tsls.Index(ts), model=model)
    h = np.zeros(2, dtype=np.int8)
    A, present, continuous = reference.node_states(ts)
    n, forced = reference.model_arguments(present, model)
    V, _ = reference.viterbi_matrix(
        A, present, continuous, h, np.ones(2), np.full(2, 0.125), 2, n, forced=forced
    )
    tied = present & (V == 1)
    expected_pairs = tied[0, :, None] & tied[1, None, :]
    counts = np.zeros((ts.num_nodes, ts.num_nodes), dtype=int)
    for seed in range(2500):
        match = viterbi.run(h, 1, 0.125, seed=seed, sparse_min_sites=sparse_min_sites)
        left, right = match.parent[-1], match.parent[0]
        assert len(match.parent) == 1 + int(left != right)
        counts[left, right] += 1
    np.testing.assert_array_equal(counts[~expected_pairs], 0)
    np.testing.assert_allclose(counts[expected_pairs], 100, rtol=0.4)


@pytest.mark.parametrize("model", reference.MODELS)
def test_seeded_stay_switch_tie(model):
    # Node 2 is the unique endpoint. Staying on 2 and switching from 1
    # have the same computed cost: both odds ratios are exactly 1/2.
    ts = leaves_ts([[1, 0], [0, 1]])
    viterbi = tsls.Viterbi(tsls.Index(ts, alleles=["0", "1", "2"]), model=model)
    stays = 0
    for seed in range(600):
        match = viterbi.run([1, 1], 0.75, [0.25, 0], seed=seed, sparse_min_sites=1)
        parents = list(match.parent)
        assert parents in ([2], [2, 1])
        stays += parents == [2]
    assert stays == pytest.approx(300, abs=45)


def test_seeded_stay_strictly_worse():
    # Node 2 starts site 1 at the switch ceiling and then mismatches. Skipping
    # that mismatch as a dead value would introduce a spurious stay at site 2.
    ts = leaves_ts([[1, 1, 0], [0, 0, 1]])
    viterbi = tsls.Viterbi(tsls.Index(ts, alleles=["0", "1", "2"]))
    for seed in range(10):
        args = ([1, 1, 1], 0.75, [0.25, 0.25, 0])
        for match in (
            viterbi.run(*args, seed=seed, sparse_min_sites=1),
            viterbi.run(*args, seed=seed, sparse_min_sites=FULL),
            viterbi.run_matrix(*args, seed=seed).path,
        ):
            np.testing.assert_array_equal(match.parent, [2, 1])
            np.testing.assert_array_equal(match.left, [2, 0])


@pytest.mark.parametrize("seed", [None, 0, 2**64 - 1])
def test_complete_recombination_equal_costs(seed):
    ts = leaves_ts([[1, 0]] + [[0, 0]] * 7)
    viterbi = tsls.Viterbi(tsls.Index(ts))
    matrix = viterbi.run_matrix([1, 0], 1, 0.01, seed=seed).matrix
    np.testing.assert_array_equal(matrix.decode()[1], np.ones(ts.num_nodes))


@pytest.mark.parametrize(
    ("method", "options"),
    [
        ("run", {"sparse_min_sites": 1}),
        ("run", {"sparse_min_sites": FULL}),
        ("run_matrix", {}),
    ],
)
def test_seeded_repeatability(method, options):
    ts = leaves_ts([[0, 0, 0]] * 4)
    viterbi = tsls.Viterbi(tsls.Index(ts))

    def run(*args, **kwargs):
        result = getattr(viterbi, method)(*args, **kwargs)
        return result.path if method == "run_matrix" else result

    args = ([0, 0, 0], 1, 0.125)
    for seed in [np.int64(42), np.uint64(2**64 - 1)]:
        expected = run(*args, seed=int(seed), prune_threshold=1e-3, **options)
        run(*args, seed=0, **options)
        assert_matches_equal(
            run(*args, seed=seed, prune_threshold=1e-3, **options), expected
        )


@pytest.mark.parametrize("model", reference.MODELS)
def test_posterior_draws(model):
    # Both nodes have a distinct allele at every site, so every forward
    # group is a singleton. Replay *every* decision, including the invisible
    # recombinations that draw the current node again.
    ts = leaves_ts([[1] * 7])
    sampler = tsls.PathSampler(tsls.Index(ts), model=model)
    h = np.array([1, 0, -1, 1, 0, 0, 1], dtype=np.int8)
    rho = np.array([0.13, 0, 0.72, 1, 0.002, 0.999, 0.03])
    mu = np.linspace(0.1, 0.3, len(h))
    A, present, cont = reference.node_states(ts)
    n, forced = reference.model_arguments(present, model)
    args = (A, present, cont, h, rho, mu, 2, n)
    F, c = reference.forward(*args, forced=forced)
    B = reference.backward(*args, c, forced=forced)
    prob = [None] + [
        reference.posterior_transition(
            F[j - 1], cont[j], rho[j], reference.site_num_nodes(n, j), forced=forced
        )[2]
        for j in range(1, len(h))
    ]
    counts = np.zeros_like(F)
    for seed in range(2000):
        sample, log_likelihood = sampler.run(h, rho, mu, seed=seed)
        assert isinstance(sample, tsls.Path)
        assert sample.left_min is None
        assert sample.left_max is None
        assert sample.stats is None
        assert not hasattr(sample, "log_likelihood")
        assert log_likelihood == pytest.approx(np.log(c).sum())
        path = path_by_site(ts, sample.left, sample.right, sample.parent)
        expected = np.empty_like(path)
        v = int(reference.draw_uniform(seed, len(h) - 1, 3) >= F[-1, 0])
        for j in reversed(range(len(h))):
            expected[j] = v
            if j and reference.draw_uniform(seed, j, 4) < prob[j][v]:
                v = int(reference.draw_uniform(seed, j, 2) >= F[j - 1, 0])
        np.testing.assert_array_equal(path, expected)
        counts[np.arange(len(h)), path] += 1
    np.testing.assert_allclose(counts / 2000, F * B, atol=0.035)


@pytest.mark.parametrize("model", reference.MODELS)
def test_posterior_windows_and_leavers(example, model):
    ts, A, present, continuous = example
    sampler = tsls.PathSampler(tsls.Index(ts, alleles=ALLELES), model=model)
    h = A[:, 0].copy()
    h[::3] = -1
    m = len(h)
    rho = np.linspace(0.2, 1, m)
    mu = np.full(m, 0.03)
    for start, end in [(0, m), (1, m - 1), (m - 1, m)]:
        window = slice(start, end)
        cont = continuous[window].copy()
        cont[0] = present[start]
        n, forced = reference.model_arguments(present[window], model)
        args = (
            A[window],
            present[window],
            cont,
            h[window],
            rho[window],
            mu[window],
            len(ALLELES),
            n,
        )
        F, c = reference.forward(*args, forced=forced)
        B = reference.backward(*args, c, forced=forced)
        counts = np.zeros_like(F)
        probs = [None] + [
            reference.posterior_transition(
                F[t - 1],
                cont[t],
                rho[start + t],
                reference.site_num_nodes(n, t),
                forced=forced,
            )
            for t in range(1, end - start)
        ]
        for seed in range(350):
            result, log_likelihood = sampler.run(h, rho, mu, start, end, seed=seed)
            assert (result.start, result.end) == (start, end)
            assert log_likelihood == pytest.approx(np.log(c).sum(), abs=1e-12)
            path = path_by_site(ts, result.left, result.right, result.parent, start, end)
            idx = np.arange(start, end)
            assert np.all(present[idx, path])
            np.testing.assert_array_equal(result.matched_haplotype[window], A[idx, path])
            assert np.all(result.matched_haplotype[:start] == -1)
            assert np.all(result.matched_haplotype[end:] == -1)
            counts[np.arange(end - start), path] += 1
            for t in range(1, end - start):
                j = start + t
                _, p_left, recombine = probs[t]
                u, v = path[t - 1 : t + 1]
                if reference.draw_uniform(seed, j, 4) >= recombine[v]:
                    assert u == v
                    assert cont[t, v]
                else:
                    assert bool(not cont[t, u]) == (
                        reference.draw_uniform(seed, j, 5) < p_left
                    )
            if seed == 0:
                repeat = sampler.run(h, rho, mu, start, end, seed=0).path
                np.testing.assert_array_equal(repeat.left, result.left)
                np.testing.assert_array_equal(repeat.parent, result.parent)
        np.testing.assert_allclose(counts / 350, F * B, atol=0.08)


@pytest.mark.parametrize("model", reference.MODELS)
def test_posterior_whole_path_distribution(model):
    # Nodes 2 and 3 have unequal forward weights when both depart between
    # sites 0 and 1. Node 2 returns before site 1, and node 4 enters there.
    ts = leaves_ts(
        [[0, 1, 0], [1, 0, 1], [0, 0, 0], [0, 0, 1]],
        edges=[(0, 3, 0, 1), (0, 0.5, 0, 2), (1, 3, 0, 2), (0, 0.5, 0, 3), (1, 3, 0, 4)],
    )
    sampler = tsls.PathSampler(tsls.Index(ts), model=model)
    h = [1, 0, 1]
    rho = [0.2, 0.4, 0.45]
    mu = [0.3, 0.25, 0.3]
    A, present, continuous = reference.node_states(ts)
    n, forced = reference.model_arguments(present, model)
    weights = np.zeros((ts.num_nodes,) * ts.num_sites)
    for path in itertools.product(*(np.flatnonzero(row) for row in present)):
        weights[path] = np.exp(
            reference.path_log_likelihood(
                A, present, continuous, h, rho, mu, 2, n, path, forced=forced
            )
        )

    draws = 20_000
    counts = np.zeros_like(weights, dtype=int)
    positions = ts.sites_position
    for seed in range(draws):
        sample = sampler.run(h, rho, mu, seed=seed).path
        segment = np.searchsorted(sample.left[::-1], positions, side="right") - 1
        counts[tuple(sample.parent[::-1][segment])] += 1

    supported = weights > 0
    assert counts[~supported].sum() == 0
    expected = draws * weights[supported] / weights.sum()
    assert len(expected) == 64
    assert expected.min() >= 5
    # Pearson's chi-square statistic for the 64 complete paths (63 df).
    # The seeds are fixed. The 99.9999th percentile rounds up to 132.
    chi_square = np.sum((counts[supported] - expected) ** 2 / expected)
    assert chi_square < 132


@pytest.mark.parametrize("model", reference.MODELS)
def test_posterior_group_mass(model):
    # Three of the four nodes form one connected group with the root.
    ts = leaves_ts([[0], [0], [1]])
    sampler = tsls.PathSampler(tsls.Index(ts), model=model)
    parents = [sampler.run([0], 0, 0.25, seed=i).path.parent[0] for i in range(1500)]
    np.testing.assert_allclose(
        np.bincount(parents) / 1500, [0.3, 0.3, 0.3, 0.1], atol=0.025
    )


def test_posterior_zero_recombination():
    ts = leaves_ts([[1] * 6])
    sampler = tsls.PathSampler(tsls.Index(ts))
    for seed in range(100):
        path = sampler.run([1] * 6, 0, 1e-15, seed=seed).path
        assert list(path.parent) == [1]


def test_posterior_impossible_emissions():
    sampler = tsls.PathSampler(tsls.Index(leaves_ts([[1, 1]])))
    # Without a switch or a mismatch, neither node can emit this query.
    with pytest.raises(
        tsls.MatchImpossible, match="No copying path has positive weight"
    ):
        sampler.run([0, 1], 0, 0, seed=42)
    np.testing.assert_array_equal(sampler.run([1, 1], 0, 0, seed=42).path.parent, [1])


@pytest.mark.parametrize("model", reference.MODELS)
def test_posterior_forced_switch_at_zero_rate(model):
    ts = gap_ts()
    sampler = tsls.PathSampler(tsls.Index(ts, alleles=ALLELES), model=model)
    A, _, _ = reference.node_states(ts, ALLELES)
    h = A[:, 3]
    # Node 3 is the only source that can disappear and still emit the
    # full query. It must recombine back onto itself across the gap.
    if model == "conserving":
        for seed in range(10):
            result = sampler.run(h, 0, 0, seed=seed).path
            np.testing.assert_array_equal(result.parent, [3, 3])
            np.testing.assert_array_equal(result.left, [9, 0])
            np.testing.assert_array_equal(result.matched_haplotype, h)
    else:
        with pytest.raises(tsls.MatchImpossible):
            sampler.run(h, 0, 0, seed=0)


def test_posterior_recovers_tiny_prefix():
    # With no recombination, the two constant paths are equally probable.
    # Halfway through the observations their odds are below binary64 range.
    m, mu = 40, 1e-20
    sampler = tsls.PathSampler(tsls.Index(leaves_ts([[1] * m])))
    h = [0] * (m // 2) + [1] * (m // 2)
    counts = np.zeros(2, dtype=int)
    for seed in range(500):
        sample, log_likelihood = sampler.run(h, 0, mu, seed=seed)
        assert log_likelihood == pytest.approx(m / 2 * (np.log(mu) + np.log1p(-mu)))
        (node,) = sample.parent
        counts[node] += 1
    np.testing.assert_allclose(counts / 500, [0.5, 0.5], atol=0.06)


def test_posterior_subnormal_recombination():
    # Only one path can emit these observations. Its transition weight
    # rho/2 rounds to zero in probability space.
    sampler = tsls.PathSampler(tsls.Index(leaves_ts([[1, 1]])))
    rho = np.nextafter(0.0, 1.0)
    sample, log_likelihood = sampler.run([0, 1], rho, 0, seed=42)
    np.testing.assert_array_equal(sample.parent, [1, 0])
    assert log_likelihood == pytest.approx(np.log(rho) - 2 * np.log(2))


def assert_compressed_matrices_equal(matrix1, matrix2):
    for attr in ["normalisation_factor", "offsets", "nodes", "values"]:
        np.testing.assert_array_equal(getattr(matrix1, attr), getattr(matrix2, attr))


MODELS = ["all_nodes", "tree_nodes", "conserving"]


class TestFunctions:
    """
    The functions that run an algorithm once on a tree sequence give what
    the method of the class gives for an index of the tree sequence with
    the default alleles.
    """

    def example(self):
        ts = wright_fisher_ts(3, num_trees_hint=8)
        G = ts.genotype_matrix()
        middle = ts.num_sites // 2
        h = np.concatenate([G[:middle, 0], G[middle:, 5]]).astype(np.int8)
        h[1] = tsls.MISSING_DATA
        rho = np.linspace(0.01, 0.1, ts.num_sites)
        mu = np.linspace(0.001, 0.02, ts.num_sites)
        return ts, h, rho, mu

    @pytest.mark.parametrize("model", MODELS)
    def test_viterbi(self, model):
        ts, h, rho, mu = self.example()
        viterbi = tsls.Viterbi(tsls.Index(ts), model=model)
        match = tsls.viterbi(ts, h, rho, mu, model=model)
        assert isinstance(match, tsls.Path)
        assert (match.start, match.end) == (0, ts.num_sites)
        assert_matches_equal(match, viterbi.run(h, rho, mu))
        match = tsls.viterbi(ts, h, 0.05, 0.01, 2, ts.num_sites - 1, model=model)
        assert (match.start, match.end) == (2, ts.num_sites - 1)
        assert_matches_equal(match, viterbi.run(h, 0.05, 0.01, 2, ts.num_sites - 1))

    def test_viterbi_options(self):
        ts, h, rho, mu = self.example()
        viterbi = tsls.Viterbi(tsls.Index(ts))
        for seed in range(5):
            assert_matches_equal(
                tsls.viterbi(ts, h, rho, mu, start=1, end=6, seed=seed),
                viterbi.run(h, rho, mu, 1, 6, seed=seed),
            )
        assert_matches_equal(
            tsls.viterbi(ts, h, rho, mu, prune_threshold=1e-3),
            viterbi.run(h, rho, mu, prune_threshold=1e-3),
        )
        with pytest.raises(ValueError, match="prune threshold"):
            tsls.viterbi(ts, h, rho, mu, prune_threshold=2)

    @pytest.mark.parametrize("model", MODELS)
    def test_viterbi_matrix(self, model):
        ts, h, rho, mu = self.example()
        viterbi = tsls.Viterbi(tsls.Index(ts), model=model)
        for kwargs in [
            {},
            {"start": 1, "end": 5},
            {"seed": 3},
            {"prune_threshold": 0.01},
        ]:
            match, matrix = tsls.viterbi_matrix(ts, h, rho, mu, model=model, **kwargs)
            expected = viterbi.run_matrix(h, rho, mu, **kwargs)
            assert_matches_equal(match, expected.path)
            assert isinstance(match, tsls.Path)
            assert isinstance(matrix, tsls.CompressedMatrix)
            assert_compressed_matrices_equal(matrix, expected.matrix)

    @pytest.mark.parametrize("model", MODELS)
    def test_sample_path(self, model):
        ts, h, rho, mu = self.example()
        sampler = tsls.PathSampler(tsls.Index(ts), model=model)
        for seed in range(5):
            for site_range in [(), (1, 6)]:
                result = tsls.sample_path(
                    ts, h, rho, mu, *site_range, seed=seed, model=model
                )
                assert result._fields == ("path", "log_likelihood")
                path, log_likelihood = result
                expected = sampler.run(h, rho, mu, *site_range, seed=seed)
                assert isinstance(path, tsls.Path)
                for attr in ["left", "right", "parent", "matched_haplotype"]:
                    np.testing.assert_array_equal(
                        getattr(path, attr), getattr(expected.path, attr)
                    )
                assert (path.start, path.end) == (
                    expected.path.start,
                    expected.path.end,
                )
                assert log_likelihood == expected.log_likelihood

    def test_sample_path_needs_seed(self):
        ts, h, rho, mu = self.example()
        with pytest.raises(TypeError, match="seed"):
            tsls.sample_path(ts, h, rho, mu)

    @pytest.mark.parametrize("model", MODELS)
    def test_forward_backward(self, model):
        ts, h, rho, mu = self.example()
        index = tsls.Index(ts)
        forward = tsls.forward(ts, h, rho, mu, model=model)
        assert isinstance(forward, tsls.CompressedMatrix)
        assert_compressed_matrices_equal(
            forward, tsls.Forward(index, model=model).run(h, rho, mu)
        )
        norm = forward.normalisation_factor
        backward = tsls.backward(ts, h, rho, mu, norm, model=model)
        assert isinstance(backward, tsls.CompressedMatrix)
        assert_compressed_matrices_equal(
            backward, tsls.Backward(index, model=model).run(h, rho, mu, norm)
        )

    @pytest.mark.parametrize("model", MODELS)
    def test_allele_probabilities(self, model):
        ts, h, rho, mu = self.example()
        Q, norm = tsls.allele_probabilities(ts, h, rho, mu, model=model)
        expected = tsls.AlleleProbabilities(tsls.Index(ts), model=model).run(h, rho, mu)
        np.testing.assert_array_equal(Q, expected[0])
        np.testing.assert_array_equal(norm, expected[1])
        np.testing.assert_allclose(
            norm, tsls.forward(ts, h, rho, mu, model=model).normalisation_factor
        )

    def test_default_model(self):
        ts, h, rho, mu = self.example()
        assert_matches_equal(
            tsls.viterbi(ts, h, rho, mu),
            tsls.viterbi(ts, h, rho, mu, model="all_nodes"),
        )
        assert_compressed_matrices_equal(
            tsls.forward(ts, h, rho, mu),
            tsls.forward(ts, h, rho, mu, model="all_nodes"),
        )

    @pytest.mark.parametrize(
        ("function", "extra"),
        [
            (tsls.viterbi, {}),
            (tsls.viterbi_matrix, {}),
            (tsls.sample_path, {"seed": 1}),
            (tsls.forward, {}),
            (tsls.backward, {"normalisation_factor": None}),
            (tsls.allele_probabilities, {}),
        ],
    )
    def test_arguments(self, function, extra):
        ts, h, rho, mu = self.example()
        if "normalisation_factor" in extra:
            extra = {"normalisation_factor": np.ones(ts.num_sites)}
        with pytest.raises(ValueError, match="Unknown model"):
            function(ts, h, rho, mu, model="no_such_model", **extra)
        # The model is a keyword, and the tree sequence is not an index
        with pytest.raises(TypeError):
            function(ts, h, rho, mu, **extra, no_such_argument=1)
        positional = [np.ones(ts.num_sites)] if function is tsls.backward else []
        if function in (tsls.viterbi, tsls.viterbi_matrix, tsls.sample_path):
            positional = [0, ts.num_sites]
        with pytest.raises(TypeError, match="positional"):
            function(ts, h, rho, mu, *positional, "all_nodes")
        with pytest.raises((TypeError, AttributeError)):
            function(tsls.Index(ts), h, rho, mu, **extra)
        with pytest.raises(ValueError, match="haplotype"):
            function(ts, h[:-1], rho, mu, **extra)
