"""
Tests for the likelihood models of tsls.Viterbi, tsls.Forward,
tsls.Backward, tsls.AlleleProbabilities and tsls.ViterbiManager
(docs/likelihood_model.md): every algorithm against the reference
implementation in each model.
"""

import itertools

import numpy as np
import pytest
import tskit
from test_matching import (
    ALLELES,
    FULL,
    assert_matches_equal,
    check_breakpoint_ranges,
    finalise,
    gap_ts,
    isolated_root_ts,
    mirror,
    mostly_missing,
    noisy_queries,
    path_by_site,
    queries,
    single_tree_ts,
)
from test_reference import MODEL_EXAMPLES

import reference
import tsls

A_NUM = len(ALLELES)
MODELS = ["all_nodes", "tree_nodes", "conserving"]
RATES = [(0.05, 0.02), (0.3, 0.1), (1e-4, 1e-3)]
# The classes that run an algorithm, which all have a model
ALGORITHMS = [
    tsls.Viterbi,
    tsls.PathSampler,
    tsls.Forward,
    tsls.Backward,
    tsls.AlleleProbabilities,
]


def make_viterbi(index, model="all_nodes"):
    """
    Return a Viterbi that checks its internal state as it runs.
    """
    return tsls.Viterbi(index, model=model, extended_checks=True)


def make_forward(index, model="all_nodes"):
    """
    Return a Forward that checks its internal state as it runs.
    """
    return tsls.Forward(index, model=model, extended_checks=True)


def make_backward(index, model="all_nodes"):
    """
    Return a Backward that checks its internal state as it runs.
    """
    return tsls.Backward(index, model=model, extended_checks=True)


@pytest.fixture(scope="module", params=list(MODEL_EXAMPLES))
def example(request):
    ts = MODEL_EXAMPLES[request.param]()
    return ts, tsls.Index(ts, alleles=ALLELES), reference.node_states(ts, ALLELES)


def example_queries(ts, states):
    A, present, _ = states
    return queries(ts, A, present)[:5] + noisy_queries(ts, A, present, 11)[:3]


def reference_arguments(
    states, model, h, rho, mu, start=0, end=None, *, num_alleles=A_NUM
):
    """
    Return the (args, forced) tuple of the positional arguments of the
    reference's functions, from A to n, and its forced argument, for the
    specified model and the sites [start, end) of a haplotype, with a rate
    for every site or one for all of them. num_alleles is the number of
    alleles of every site.
    """
    A, present, continuous = states
    m = len(A)
    if end is None:
        end = m
    n, forced = reference.model_arguments(present, model)
    if np.ndim(n) > 0:
        n = n[start:end]
    # The first site of a window has no site before it
    continuous = continuous[start:end].copy()
    continuous[0] = present[start]
    args = (
        A[start:end],
        present[start:end],
        continuous,
        h[start:end],
        np.broadcast_to(rho, m)[start:end],
        np.broadcast_to(mu, m)[start:end],
        num_alleles,
        n,
    )
    return args, forced


def check_viterbi(
    ts, viterbi, states, h, rho, mu, start=0, end=None, *, ranges=True, **kwargs
):
    """
    Check the path of the Viterbi, and the ranges of its breakpoints if
    ranges is true, against the reference in the Viterbi's model, and
    return the match.
    """
    A = states[0]
    if end is None:
        end = ts.num_sites
    # The index of the Viterbi has the same number of alleles at every site
    num_alleles = viterbi.index.num_alleles[0]
    args, forced = reference_arguments(
        states, viterbi.model, h, rho, mu, start, end, num_alleles=num_alleles
    )
    optimum = reference.viterbi_log_likelihood(*args, forced=forced)
    for seed in [123, None]:
        match = viterbi.run(h, rho, mu, start, end, seed=seed, **kwargs)
        path = path_by_site(ts, match.left, match.right, match.parent, start, end)
        np.testing.assert_array_equal(
            match.matched_haplotype[start:end], A[np.arange(start, end), path]
        )
        value = reference.path_log_likelihood(*args, path, forced=forced)
        assert value == pytest.approx(optimum, rel=1e-9)
        if ranges:
            check_breakpoint_ranges(ts, match, args, start, forced=forced)
    return match


def check_matrices(forward, backward, states, h, rho, mu, *, rtol=1e-10, viterbi=None):
    """
    Check the matrices of the Forward and the Backward, which have the same
    index and model, the results of an AlleleProbabilities made like them,
    and the matrix of the Viterbi if there is one, against the reference
    in their model, and return the normalisation factors of the forward
    algorithm.
    """
    A = states[0]
    args, forced = reference_arguments(states, forward.model, h, rho, mu)
    if viterbi is not None:
        vm = viterbi.run_matrix(h, rho, mu).matrix
        V, c = reference.viterbi_matrix(*args, forced=forced)
        np.testing.assert_allclose(vm.normalisation_factor, c, rtol=rtol)
        np.testing.assert_allclose(vm.decode(), V, rtol=rtol, atol=1e-300)

    fm = forward.run(h, rho, mu)
    F, c = reference.forward(*args, forced=forced)
    np.testing.assert_allclose(fm.normalisation_factor, c, rtol=rtol)
    np.testing.assert_allclose(fm.decode(), F, rtol=rtol, atol=1e-300)
    if viterbi is not None:
        # The most likely path is one of the paths that forward sums
        assert vm.log_likelihood <= fm.log_likelihood + 1e-9
    bm = backward.run(h, rho, mu, fm.normalisation_factor)
    B = reference.backward(*args, c, forced=forced)
    np.testing.assert_allclose(bm.decode(), B, rtol=rtol, atol=1e-300)
    np.testing.assert_allclose(np.sum(F * B, axis=1), 1)

    allele_probabilities = tsls.AlleleProbabilities(forward.index, model=forward.model)
    Q, norm = allele_probabilities.run(h, rho, mu)
    np.testing.assert_allclose(norm, c, rtol=rtol)
    expected = np.zeros_like(Q)
    for allele in range(A_NUM):
        expected[:, allele] = np.sum(np.where(A == allele, F * B, 0), axis=1)
    np.testing.assert_allclose(Q, expected, rtol=1e-8, atol=1e-12)
    return c


@pytest.mark.parametrize("model", MODELS)
class TestAgainstReference:
    @pytest.mark.parametrize(("rho", "mu"), RATES)
    @pytest.mark.parametrize("sparse_min_sites", [None, 1, FULL])
    def test_viterbi(self, example, model, rho, mu, sparse_min_sites):
        ts, index, states = example
        viterbi = make_viterbi(index, model)
        for h in example_queries(ts, states):
            check_viterbi(
                ts, viterbi, states, h, rho, mu, sparse_min_sites=sparse_min_sites
            )

    @pytest.mark.parametrize(("rho", "mu"), RATES)
    def test_matrices(self, example, model, rho, mu):
        ts, index, states = example
        viterbi = make_viterbi(index, model)
        forward = make_forward(index, model)
        backward = make_backward(index, model)
        for h in example_queries(ts, states):
            check_matrices(forward, backward, states, h, rho, mu, viterbi=viterbi)

    @pytest.mark.parametrize("sparse_min_sites", [None, 1, FULL])
    def test_windows(self, example, model, sparse_min_sites):
        ts, index, states = example
        viterbi = make_viterbi(index, model)
        m = ts.num_sites
        rng = np.random.default_rng(5)
        windows = [(start, end) for start in range(m) for end in range(start + 1, m + 1)]
        if len(windows) > 40:
            windows = [windows[j] for j in rng.choice(len(windows), 40, replace=False)]
        for h in example_queries(ts, states)[-2:]:
            for start, end in windows:
                check_viterbi(
                    ts,
                    viterbi,
                    states,
                    h,
                    0.05,
                    0.02,
                    start,
                    end,
                    sparse_min_sites=sparse_min_sites,
                )

    @pytest.mark.parametrize("seed", [1, 2])
    def test_per_site_rates(self, example, model, seed):
        ts, index, states = example
        viterbi = make_viterbi(index, model)
        forward = make_forward(index, model)
        backward = make_backward(index, model)
        rng = np.random.default_rng(seed)
        m = ts.num_sites
        rho = rng.uniform(0.001, 0.3, size=m)
        mu = rng.uniform(0.001, 0.1, size=m)
        for h in example_queries(ts, states):
            for sparse_min_sites in [None, 1, FULL]:
                check_viterbi(
                    ts, viterbi, states, h, rho, mu, sparse_min_sites=sparse_min_sites
                )
            check_matrices(forward, backward, states, h, rho, mu, viterbi=viterbi)

    @pytest.mark.parametrize("mu", [0.05, 0.1])
    @pytest.mark.parametrize("rho", [1, np.nextafter(1, 0)])
    def test_certain_recombination(self, example, model, mu, rho):
        # A switch costs the same as staying, and a forced switch the same
        # as any other, so many paths are as likely as the best, and a
        # breakpoint can be at any site that leaves the mismatches as they
        # are. The same holds up to rounding for the largest probability
        # below 1.
        ts, index, states = example
        viterbi = make_viterbi(index, model)
        for h in example_queries(ts, states):
            for sparse_min_sites in [None, 1, FULL]:
                check_viterbi(
                    ts, viterbi, states, h, rho, mu, sparse_min_sites=sparse_min_sites
                )

    def test_pruning(self, example, model):
        # The path is exact with a threshold for more mismatches and
        # switches than it has, from the number of nodes of the model
        ts, index, states = example
        viterbi = make_viterbi(index, model)
        m = ts.num_sites
        rho = np.full(m, 0.05)
        mu = np.full(m, 0.02)
        n, _ = reference.model_arguments(states[1], model)
        threshold = tsls.path_threshold(
            min(8, m),
            mu,
            A_NUM,
            num_switches=min(5, m),
            recombination=rho,
            num_nodes=np.maximum(n, 1),
        )
        for h in noisy_queries(ts, states[0], states[1], 3):
            check_viterbi(ts, viterbi, states, h, rho, mu, prune_threshold=threshold)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize(("rho", "mu"), [(0.05, 0.02), (0.9, 0.2), (1e-8, 1e-8)])
def test_mostly_missing(example, model, rho, mu):
    # The nodes are not visited at a site with no allele, at these
    # rates or at rates where the scale of the values moves fast
    ts, index, states = example
    forward = make_forward(index, model)
    backward = make_backward(index, model)
    for h in mostly_missing(example_queries(ts, states)[:3], 7):
        check_matrices(forward, backward, states, h, rho, mu)


def nodes_enter_ts():
    """
    Return a tree sequence in which the tree of each site has a different
    number of nodes, and none has all six: node 5 is in no tree.

    2.00┊   4   ┊   4   ┊   4   ┊   4   ┊
        ┊   ┃   ┊  ┏┻┓  ┊ ┏━╋━┓ ┊ ┏━┻┓  ┊
    1.00┊   ┃   ┊  ┃ ┃  ┊ ┃ ┃ ┃ ┊ ┃  3  ┊
        ┊   ┃   ┊  ┃ ┃  ┊ ┃ ┃ ┃ ┊ ┃ ┏┻┓ ┊
    0.00┊   0   ┊  0 1  ┊ 0 1 2 ┊ 0 1 2 ┊
        0       2       4       6       8
    """
    tables = tskit.TableCollection(sequence_length=8)
    for time in [0, 0, 0, 1, 2, 0]:
        tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE if time == 0 else 0, time=time)
    for left, right, parent, child in [
        (0, 8, 4, 0),
        (2, 6, 4, 1),
        (4, 6, 4, 2),
        (6, 8, 4, 3),
        (6, 8, 3, 1),
        (6, 8, 3, 2),
    ]:
        tables.edges.add_row(left, right, parent, child)
    for position, node in [(1, 0), (3, 1), (5, 2), (7, 3)]:
        site = tables.sites.add_row(position=position, ancestral_state="A")
        tables.mutations.add_row(site=site, node=node, derived_state="C")
    return finalise(tables)


def nodes_leave_ts():
    """
    Return nodes_enter_ts from right to left: a node leaves the tree before
    each site after the first.
    """
    return mirror(nodes_enter_ts())


class TestModelsDiffer:
    def test_num_tree_nodes(self):
        ts = nodes_enter_ts()
        assert ts.num_nodes == 6
        assert list(tsls.Index(ts).num_tree_nodes) == [2, 3, 4, 5]
        assert list(tsls.Index(nodes_leave_ts()).num_tree_nodes) == [5, 4, 3, 2]

    def test_nodes_leave(self):
        # With no recombination and no alleles, the nodes that stay in the
        # tree keep their values. Those of the nodes that leave are lost,
        # except in the conserving model, which shares them among the
        # nodes in the tree.
        ts = nodes_leave_ts()
        index = tsls.Index(ts, alleles=ALLELES)
        h = np.full(ts.num_sites, tsls.MISSING_DATA, dtype=np.int8)
        num_tree_nodes = index.num_tree_nodes
        kept = np.ones(ts.num_sites)
        kept[1:] = num_tree_nodes[1:] / num_tree_nodes[:-1]
        fm = tsls.Forward(index, model="tree_nodes").run(h, 0, 0)
        np.testing.assert_allclose(fm.normalisation_factor, kept)
        fm = tsls.Forward(index, model="all_nodes").run(h, 0, 0)
        np.testing.assert_allclose(fm.normalisation_factor[1:], kept[1:])
        fm = tsls.Forward(index, model="conserving").run(h, 0, 0)
        np.testing.assert_allclose(fm.normalisation_factor, 1)
        F = fm.decode()
        for j in range(ts.num_sites):
            assert np.sum(F[j] > 0) == num_tree_nodes[j]
            np.testing.assert_allclose(F[j][F[j] > 0], 1 / num_tree_nodes[j])

    def test_first_site(self):
        # The start is uniform over the nodes that a recombination chooses
        # among: at the first site all 6 nodes, or the 2 in the tree, of
        # which one has the allele of the haplotype. There is no
        # recombination, so the values are those of the start.
        ts = nodes_enter_ts()
        index = tsls.Index(ts, alleles=ALLELES)
        h = np.zeros(ts.num_sites, dtype=np.int8)
        mu = 1e-9
        c_all = tsls.Forward(index).run(h, 0, mu).normalisation_factor
        forward = tsls.Forward(index, model="tree_nodes")
        c_tree = forward.run(h, 0, mu).normalisation_factor
        assert c_all[0] == pytest.approx(1 / 6)
        assert c_tree[0] == pytest.approx(1 / 2)

    def test_certain_recombination(self):
        # After a certain recombination every node in the tree is as likely
        # as the others. Nothing is lost in tree_nodes; in all_nodes the
        # recombinations onto the nodes that are not in the tree are. With
        # no mismatch, a site with no allele has the same value for all.
        ts = nodes_enter_ts()
        index = tsls.Index(ts, alleles=ALLELES)
        h = np.full(ts.num_sites, tsls.MISSING_DATA, dtype=np.int8)
        num_tree_nodes = index.num_tree_nodes
        fm = tsls.Forward(index, model="tree_nodes").run(h, 1, 0)
        np.testing.assert_allclose(fm.normalisation_factor, 1)
        F = fm.decode()
        for j in range(ts.num_sites):
            assert np.sum(F[j] > 0) == num_tree_nodes[j]
            np.testing.assert_allclose(F[j][F[j] > 0], 1 / num_tree_nodes[j])
        fm = tsls.Forward(index, model="all_nodes").run(h, 1, 0)
        # The start is uniform over the same nodes, so the first site has
        # the factor twice
        expected = num_tree_nodes / 6
        expected[0] *= num_tree_nodes[0] / 6
        np.testing.assert_allclose(fm.normalisation_factor, expected)

    def test_same_when_every_node_is_in_the_tree(self):
        ts = single_tree_ts()
        index = tsls.Index(ts, alleles=ALLELES)
        A, present, _ = reference.node_states(ts, ALLELES)
        assert np.all(present)
        forward1 = tsls.Forward(index, model="all_nodes")
        forward2 = tsls.Forward(index, model="tree_nodes")
        viterbi1 = tsls.Viterbi(index, model="all_nodes")
        viterbi2 = tsls.Viterbi(index, model="tree_nodes")
        for h in queries(ts, A, present):
            np.testing.assert_array_equal(
                forward1.run(h, 0.05, 0.02).normalisation_factor,
                forward2.run(h, 0.05, 0.02).normalisation_factor,
            )
            match1 = viterbi1.run(h, 0.05, 0.02)
            match2 = viterbi2.run(h, 0.05, 0.02)
            for name in ["left", "parent", "left_min", "left_max"]:
                np.testing.assert_array_equal(
                    getattr(match1, name), getattr(match2, name)
                )

    def test_switch_where_fewer_nodes(self):
        # Nodes 1 and 2 have the same alleles at the sites between the
        # first and the last, and the haplotype has the allele of node 1 at
        # the first and of node 2 at the last, so the path switches between
        # them. Every position costs the same when a recombination chooses
        # among all the nodes. Among the nodes in the tree, it costs least
        # where the tree has the fewest, which is where node 3 is not in
        # it.
        tables = tskit.TableCollection(sequence_length=6)
        for time in [1, 0, 0, 0]:
            tables.nodes.add_row(time=time)
        for left, right, parent, child in [
            (0, 6, 0, 1),
            (0, 6, 0, 2),
            (0, 2, 0, 3),
            (4, 6, 0, 3),
        ]:
            tables.edges.add_row(left, right, parent, child)
        for position in range(6):
            tables.sites.add_row(position=position, ancestral_state="A")
        tables.mutations.add_row(site=0, node=1, derived_state="C")
        tables.mutations.add_row(site=5, node=2, derived_state="C")
        ts = finalise(tables)
        index = tsls.Index(ts, alleles=ALLELES)
        assert list(index.num_tree_nodes) == [4, 4, 3, 3, 4, 4]
        h = np.array([1, 0, 0, 0, 0, 1], dtype=np.int8)
        match = tsls.Viterbi(index).run(h, 0.01, 1e-6)
        assert list(match.parent) == [2, 1]
        assert (match.left_min[0], match.left_max[0]) == (1, 5)
        match = tsls.Viterbi(index, model="tree_nodes").run(h, 0.01, 1e-6)
        assert list(match.parent) == [2, 1]
        assert (match.left_min[0], match.left_max[0]) == (2, 3)


class TestConserving:
    """
    The conserving model is a hidden Markov model: no probability is lost.
    """

    @pytest.mark.parametrize("make_ts", [nodes_leave_ts, nodes_enter_ts, gap_ts])
    @pytest.mark.parametrize(("rho", "mu"), [(0.05, 0.02), (0.6, 0.1), (0, 0.01)])
    def test_likelihoods_sum_to_one(self, make_ts, rho, mu):
        ts = make_ts()
        alleles = ["A", "C", "G", "T"]
        index = tsls.Index(ts, alleles=alleles)
        m = ts.num_sites
        totals = {}
        for model in MODELS:
            forward = tsls.Forward(index, model=model)
            allele_probabilities = tsls.AlleleProbabilities(index, model=model)
            total = 0
            for h in itertools.product(range(len(alleles)), repeat=m):
                h = np.array(h, dtype=np.int8)
                fm = forward.run(h, rho, mu)
                total += np.exp(fm.log_likelihood)
                _, norm = allele_probabilities.run(h, rho, mu)
                np.testing.assert_allclose(norm, fm.normalisation_factor)
            totals[model] = total
        assert totals["conserving"] == pytest.approx(1)
        # The others lose the recombinations onto the nodes that are not
        # in the tree, or the nodes that leave it
        assert totals["all_nodes"] < 0.9
        if make_ts is not nodes_enter_ts:
            assert totals["tree_nodes"] < 1 - 1e-3

    @pytest.mark.parametrize("seed", [1, 2])
    def test_all_missing(self, example, seed):
        # With no alleles, the likelihood is that of the sites having
        # none, whatever the trees and the recombination
        ts, index, _ = example
        m = ts.num_sites
        rng = np.random.default_rng(seed)
        rho = rng.uniform(0, 1, size=m)
        mu = rng.uniform(0, 0.2, size=m)
        h = np.full(m, tsls.MISSING_DATA, dtype=np.int8)
        expected = 1 - (A_NUM - 1) * mu
        fm = tsls.Forward(index, model="conserving").run(h, rho, mu)
        np.testing.assert_allclose(fm.normalisation_factor, expected)
        _, norm = tsls.AlleleProbabilities(index, model="conserving").run(h, rho, mu)
        np.testing.assert_allclose(norm, expected)

    def test_same_as_tree_nodes_when_no_node_leaves(self):
        ts = nodes_enter_ts()
        index = tsls.Index(ts, alleles=ALLELES)
        A, present, _ = reference.node_states(ts, ALLELES)
        forward1 = tsls.Forward(index, model="tree_nodes")
        forward2 = tsls.Forward(index, model="conserving")
        backward1 = tsls.Backward(index, model="tree_nodes")
        backward2 = tsls.Backward(index, model="conserving")
        viterbi1 = tsls.Viterbi(index, model="tree_nodes")
        viterbi2 = tsls.Viterbi(index, model="conserving")
        for h in queries(ts, A, present):
            fm1 = forward1.run(h, 0.05, 0.02)
            fm2 = forward2.run(h, 0.05, 0.02)
            np.testing.assert_array_equal(
                fm1.normalisation_factor, fm2.normalisation_factor
            )
            np.testing.assert_array_equal(fm1.decode(), fm2.decode())
            np.testing.assert_array_equal(
                backward1.run(h, 0.05, 0.02, fm1.normalisation_factor).decode(),
                backward2.run(h, 0.05, 0.02, fm2.normalisation_factor).decode(),
            )
            assert_matches_equal(
                viterbi1.run(h, 0.05, 0.02), viterbi2.run(h, 0.05, 0.02)
            )

    @pytest.mark.parametrize("sparse_min_sites", [None, 1, FULL])
    def test_same_as_tree_nodes_when_recombination_is_certain(
        self, example, sparse_min_sites
    ):
        # A forced switch then has the probability of any other, so the
        # best path of each model is a best path of the other
        ts, index, states = example
        viterbi = tsls.Viterbi(index, model="conserving")
        for h in example_queries(ts, states):
            match = viterbi.run(h, 1, 0.05, sparse_min_sites=sparse_min_sites)
            path = path_by_site(ts, match.left, match.right, match.parent)
            optimum = []
            for model in ["tree_nodes", "conserving"]:
                args, forced = reference_arguments(states, model, h, 1, 0.05)
                value = reference.path_log_likelihood(*args, path, forced=forced)
                optimum.append(reference.viterbi_log_likelihood(*args, forced=forced))
                assert value == pytest.approx(optimum[-1], rel=1e-9)
            assert optimum[0] == pytest.approx(optimum[1], rel=1e-12)

    @pytest.mark.parametrize("sparse_min_sites", [None, 1, FULL])
    def test_forced_switch(self, sparse_min_sites):
        # The haplotype has the allele of node 3 at the first site, and
        # those of the root, node 4, at the others. Node 3 leaves the tree
        # before the second site. A switch costs more than a mismatch, so
        # the root is copied throughout, except in the conserving model:
        # the switch out of node 3 is forced, and costs less than either.
        ts = nodes_leave_ts()
        index = tsls.Index(ts, alleles=ALLELES)
        states = reference.node_states(ts, ALLELES)
        h = np.array([1, 0, 0, 0], dtype=np.int8)
        np.testing.assert_array_equal(states[0][0], [0, 1, 1, 1, 0, 0])
        np.testing.assert_array_equal(states[0][1:, 4], [0, 0, 0])
        for model in MODELS:
            viterbi = make_viterbi(index, model)
            match = check_viterbi(
                ts, viterbi, states, h, 1e-3, 0.01, sparse_min_sites=sparse_min_sites
            )
            if model == "conserving":
                assert list(match.parent) == [4, 3]
                assert list(match.left) == [2, 0]
                assert list(match.left_min) == [2, 0]
                assert list(match.left_max) == [2, 0]
                np.testing.assert_array_equal(match.matched_haplotype, h)
            else:
                assert list(match.parent) == [4]
                assert list(match.matched_haplotype) == [0, 0, 0, 0]

    @pytest.mark.parametrize("sparse_min_sites", [None, 1, FULL])
    def test_forced_switch_to_the_same_node(self, sparse_min_sites):
        # Node 3 is not in the middle tree of the gap example, which has no
        # sites, so copying it on both sides is a switch, which is forced.
        # It costs less than the mismatch of the nodes in every tree.
        ts = gap_ts()
        index = tsls.Index(ts, alleles=ALLELES)
        states = reference.node_states(ts, ALLELES)
        h = states[0][:, 3]
        viterbi = make_viterbi(index, "conserving")
        match = check_viterbi(
            ts, viterbi, states, h, 0.05, 0.02, sparse_min_sites=sparse_min_sites
        )
        assert list(match.parent) == [3, 3]
        assert list(match.left) == [9, 0]
        assert list(match.left_min) == [9, 0]
        assert list(match.left_max) == [9, 0]


@pytest.mark.parametrize("rho", [0.05, 0.3, 1e-4, 1])
def test_tree_nodes_is_all_nodes_with_other_rates(example, rho):
    # The two models are the same up to a factor that is the same for every
    # path when the rates are converted with the number of nodes of each,
    # which leaves a certain recombination certain
    ts, index, states = example
    m = ts.num_sites
    num_tree_nodes = np.maximum(index.num_tree_nodes, 1)
    r_tree = np.full(m, rho)
    r_all = tsls.recombination_probability(
        tsls.switch_odds(r_tree, num_tree_nodes), ts.num_nodes
    )
    mu = np.full(m, 0.02)
    forward_tree = make_forward(index, "tree_nodes")
    forward_all = make_forward(index, "all_nodes")
    backward_tree = make_backward(index, "tree_nodes")
    backward_all = make_backward(index, "all_nodes")
    viterbi_tree = make_viterbi(index, "tree_nodes")
    viterbi_all = make_viterbi(index, "all_nodes")
    if rho == 1:
        np.testing.assert_array_equal(r_all, 1)
    else:
        np.testing.assert_allclose(
            1 - r_all + r_all * num_tree_nodes / ts.num_nodes,
            (1 - r_all) / (1 - r_tree),
            rtol=1e-12,
        )
    # The factor of the transition into each site, and of the start
    factor = 1 - r_all + r_all * num_tree_nodes / ts.num_nodes
    factor[0] *= num_tree_nodes[0] / ts.num_nodes
    for h in example_queries(ts, states):
        fm_tree = forward_tree.run(h, r_tree, mu)
        fm_all = forward_all.run(h, r_all, mu)
        np.testing.assert_allclose(
            fm_tree.decode(), fm_all.decode(), rtol=1e-9, atol=1e-300
        )
        np.testing.assert_allclose(
            fm_all.normalisation_factor / fm_tree.normalisation_factor,
            factor,
            rtol=1e-9,
        )
        bm_tree = backward_tree.run(h, r_tree, mu, fm_tree.normalisation_factor)
        bm_all = backward_all.run(h, r_all, mu, fm_all.normalisation_factor)
        np.testing.assert_allclose(
            bm_tree.decode(), bm_all.decode(), rtol=1e-9, atol=1e-300
        )
        np.testing.assert_allclose(
            viterbi_tree.run_matrix(h, r_tree, mu).matrix.decode(),
            viterbi_all.run_matrix(h, r_all, mu).matrix.decode(),
            rtol=1e-9,
            atol=1e-300,
        )
        # The path of one is a best path of the other
        match = viterbi_all.run(h, r_all, mu)
        path = path_by_site(ts, match.left, match.right, match.parent)
        args, forced = reference_arguments(states, "tree_nodes", h, r_tree, mu)
        value = reference.path_log_likelihood(*args, path, forced=forced)
        optimum = reference.viterbi_log_likelihood(*args, forced=forced)
        assert value == pytest.approx(optimum, rel=1e-9)


def empty_tree_ts():
    """
    Return a tree sequence with five sites, the third of which is in a tree
    with no nodes.
    """
    tables = tskit.TableCollection(sequence_length=12)
    for time in [0, 0, 1]:
        tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE if time == 0 else 0, time=time)
    for left, right in [(0, 4), (8, 12)]:
        tables.edges.add_row(left, right, 2, 0)
        tables.edges.add_row(left, right, 2, 1)
    for position in [1, 2, 6, 9, 10]:
        tables.sites.add_row(position=position, ancestral_state="A")
    tables.mutations.add_row(site=0, node=0, derived_state="C")
    tables.mutations.add_row(site=4, node=1, derived_state="C")
    return finalise(tables)


@pytest.mark.parametrize("model", MODELS)
class TestEmptyTree:
    """
    A site in a tree with no nodes has no states, in any model.
    """

    def test_match_impossible(self, model):
        ts = empty_tree_ts()
        index = tsls.Index(ts, alleles=ALLELES)
        assert list(index.num_tree_nodes) == [3, 3, 0, 3, 3]
        h = np.zeros(ts.num_sites, dtype=np.int8)
        with pytest.raises(tsls.MatchImpossible):
            make_viterbi(index, model).run(h, 0.1, 0.01)
        with pytest.raises(tsls.MatchImpossible):
            make_forward(index, model).run(h, 0.1, 0.01)
        with pytest.raises(tsls.MatchImpossible):
            tsls.AlleleProbabilities(index, model=model).run(h, 0.1, 0.01)

    def test_windows_on_either_side(self, model):
        ts = empty_tree_ts()
        index = tsls.Index(ts, alleles=ALLELES)
        states = reference.node_states(ts, ALLELES)
        viterbi = make_viterbi(index, model)
        h = np.array([1, 0, 0, 0, 1], dtype=np.int8)
        for start, end in [(0, 2), (0, 1), (3, 5), (4, 5)]:
            match = check_viterbi(ts, viterbi, states, h, 0.1, 0.01, start, end)
            assert len(match.parent) == 1


# The alleles of the examples below, which have rates that are exact for
# two alleles
AC = ["A", "C"]


def root_ts(length, edges, mutations):
    """
    Return a tree sequence with a site at each of the positions 0 to
    length - 1, in which node 0 is the parent of every edge: edges is a
    list of (left, right, child) tuples, and mutations maps a site to the
    nodes with a mutation there.
    """
    tables = tskit.TableCollection(length)
    tables.nodes.add_row(time=1)
    for _ in range(max(child for _, _, child in edges)):
        tables.nodes.add_row(time=0, flags=tskit.NODE_IS_SAMPLE)
    for left, right, child in edges:
        tables.edges.add_row(left, right, 0, child)
    for site in range(length):
        tables.sites.add_row(site, "A")
        for node in mutations.get(site, ()):
            tables.mutations.add_row(site, node, "C")
    return finalise(tables)


def star_ts(leaves, mutations):
    """
    Return the root_ts in which the tree of each site is a star with the
    specified leaves, a tuple for each site.
    """
    edges = [
        (site, site + 1, child)
        for site, children in enumerate(leaves)
        for child in children
    ]
    return root_ts(len(leaves), edges, mutations)


@pytest.mark.parametrize(("rho", "sources"), [(0, [1, 2]), (1, [1, 2, 3])])
def test_seeded_forced_predecessors(rho, sources):
    # Nodes 1, 2 and 3 match on the left. Only 4 matches on the right.
    # 1 and 2 must switch when they leave. At rho=1 the ordinary switch
    # from 3 has the same weight and joins the draw.
    ts = star_ts([(1, 2, 3), (3, 4)], {0: [1, 2, 3], 1: [4]})
    viterbi = tsls.Viterbi(tsls.Index(ts, alleles=AC), model="conserving")
    counts = np.zeros(ts.num_nodes, dtype=int)
    for seed in range(600):
        match = viterbi.run([1, 1], rho, 0, seed=seed)
        end, source = match.parent
        assert end == 4
        assert source in sources
        counts[source] += 1
    np.testing.assert_allclose(counts[sources], 600 / len(sources), rtol=0.2)


@pytest.mark.parametrize("model", MODELS)
class TestCertainRecombination:
    """
    When a recombination is certain, staying and switching have the same
    probability: the cost of a switch is zero, and not a little less or
    more by rounding, which the costs of the nodes must never be.
    """

    @pytest.mark.parametrize("sparse_min_sites", [None, 1, FULL])
    @pytest.mark.parametrize("rho", [1, np.nextafter(1, 0)])
    def test_before_a_change_of_tree(self, model, sparse_min_sites, rho):
        # The tree of the first sixteen sites has three nodes, a number
        # that the probability of staying is not exact for. A node enters
        # the tree before the last site, where the costs are checked.
        edges = [(0, 16, 1), (16, 17, 1), (0, 17, 2), (16, 17, 3)]
        ts = root_ts(17, edges, {1: [1]})
        index = tsls.Index(ts, alleles=AC)
        assert list(index.num_tree_nodes) == [3] * 16 + [4]
        states = reference.node_states(ts, AC)
        viterbi = make_viterbi(index, model)
        h = np.zeros(17, dtype=np.int8)
        r = np.zeros(17)
        r[1] = rho
        match = check_viterbi(
            ts, viterbi, states, h, r, 0.5, sparse_min_sites=sparse_min_sites
        )
        np.testing.assert_array_equal(match.matched_haplotype, h)

    @pytest.mark.parametrize("num_leaves", [1, 2, 4, 5, 6, 9, 48])
    def test_numbers_of_nodes(self, model, num_leaves):
        # Every node is as likely as any other after each site, whatever
        # the number of nodes, so the path is that of the alleles
        leaves = tuple(range(1, num_leaves + 1))
        ts = star_ts([leaves] * 6, {j: [1 + j % num_leaves] for j in range(6)})
        index = tsls.Index(ts, alleles=AC)
        states = reference.node_states(ts, AC)
        viterbi = make_viterbi(index, model)
        h = np.ones(6, dtype=np.int8)
        for sparse_min_sites in [None, 1, FULL]:
            match = check_viterbi(
                ts, viterbi, states, h, 1, 0.01, sparse_min_sites=sparse_min_sites
            )
            np.testing.assert_array_equal(match.matched_haplotype, h)


@pytest.mark.parametrize("model", MODELS)
class TestSmallRecombination:
    """
    A switch with a probability that is very small, but not zero, is
    possible: the odds of staying rather than switching are too large for
    a double, and their log is not.
    """

    def two_trees(self):
        # A star of 32 nodes over each of two sites, with no node in both
        tables = tskit.TableCollection(2)
        for tree in range(2):
            root = tables.nodes.add_row(time=1)
            for _ in range(31):
                child = tables.nodes.add_row(time=0)
                tables.edges.add_row(tree, tree + 1, root, child)
            tables.sites.add_row(tree, "A")
        return finalise(tables)

    @pytest.mark.parametrize("rho", [1e-307, 1e-310, 1e-300, 1e-200])
    def test_switch_between_trees(self, model, rho):
        ts = self.two_trees()
        index = tsls.Index(ts, alleles=AC)
        assert list(index.num_tree_nodes) == [32, 32]
        viterbi = make_viterbi(index, model)
        forward = make_forward(index, model)
        h = np.zeros(2, dtype=np.int8)
        r = np.array([0, rho])
        n = 64 if model == "all_nodes" else 32
        # A node of the first tree, and then one of the second: a forced
        # switch in conserving, and a recombination onto one of n nodes
        # in the others
        switch = 1 / n if model == "conserving" else rho / n
        expected = np.log(1 / n) + np.log(switch)
        for sparse_min_sites in [None, 1, FULL]:
            match = viterbi.run(h, r, 0, sparse_min_sites=sparse_min_sites)
            assert list(match.left) == [1, 0]
            assert match.parent[0] >= 32
            assert match.parent[1] < 32
        match, matrix = viterbi.run_matrix(h, r, 0)
        assert list(match.left) == [1, 0]
        assert matrix.log_likelihood == pytest.approx(expected, rel=1e-12)
        fm = forward.run(h, r, 0)
        # Every path is as likely as that one: 32 nodes at each site
        assert fm.log_likelihood == pytest.approx(expected + 2 * np.log(32), rel=1e-12)

    @pytest.mark.parametrize("rho", [1e-306, 1e-300, 1e-200])
    def test_switch_within_a_tree(self, model, rho):
        # Node 1 has the allele of the haplotype at the first site and
        # node 2 at the second, and a mismatch is impossible. The switch
        # is more likely than the smallest normal double times the best
        # value, below which the values of the nodes are floored (see the
        # likelihood model), and a mismatch is as good as a switch.
        ts = star_ts([(1, 2), (1, 2)], {0: [1], 1: [2]})
        index = tsls.Index(ts, alleles=AC)
        states = reference.node_states(ts, AC)
        viterbi = make_viterbi(index, model)
        h = np.ones(2, dtype=np.int8)
        r = np.array([0, rho])
        for sparse_min_sites in [None, 1, FULL]:
            match = check_viterbi(
                ts, viterbi, states, h, r, 0, sparse_min_sites=sparse_min_sites
            )
            assert list(match.parent) == [2, 1]
        match, matrix = viterbi.run_matrix(h, r, 0)
        assert matrix.log_likelihood == pytest.approx(
            np.log(1 / 3) + np.log(rho / 3), rel=1e-12
        )


class TestTiedBreakpoints:
    """
    Two positions of a breakpoint that are equally likely, with rates that
    differ between the sites: the costs are sums of different terms, which
    are equal only up to rounding.
    """

    # Node 1 has the alleles of the haplotype at the first two sites, and
    # the root at the last. With 4 nodes in the tree at the second site and
    # 2 at the last, switching at the second site has the weight
    # (0.5 / 4) / (0.5 + 0.5 / 4) = 1 / 5 beside staying, with a mismatch
    # of weight 0.25 / 0.75 = 1 / 3, and switching at the last
    # (0.125 / 2) / (0.875 + 0.125 / 2) = 1 / 15.
    RHO = [0, 0.5, 0.125]
    MU = [0.001, 0.25, 0.001]

    def example(self):
        ts = star_ts([(1,), (1, 2, 3), (1,)], {0: [1], 1: [1], 2: [1]})
        return ts, np.array([1, 1, 0], dtype=np.int8)

    @pytest.mark.parametrize("model", ["tree_nodes", "conserving"])
    @pytest.mark.parametrize("sparse_min_sites", [None, 1, FULL])
    def test_either_site(self, model, sparse_min_sites):
        ts, h = self.example()
        index = tsls.Index(ts, alleles=AC)
        assert list(index.num_tree_nodes) == [2, 4, 2]
        states = reference.node_states(ts, AC)
        viterbi = make_viterbi(index, model)
        match = check_viterbi(
            ts, viterbi, states, h, self.RHO, self.MU, sparse_min_sites=sparse_min_sites
        )
        assert list(match.parent) == [0, 1]
        assert match.left[0] in (1, 2)
        assert (match.left_min[0], match.left_max[0]) == (1, 2)

    def test_all_nodes(self):
        # A recombination chooses among 4 nodes at every site, so the tie
        # is at another rate, which is not exact
        ts, h = self.example()
        index = tsls.Index(ts, alleles=AC)
        states = reference.node_states(ts, AC)
        viterbi = make_viterbi(index)
        rho = [0, 0.5, 2 / 9]
        assert tsls.switch_odds(2 / 9, 4) == pytest.approx(1 / 15)
        match = check_viterbi(ts, viterbi, states, h, rho, self.MU)
        assert list(match.parent) == [0, 1]
        assert (match.left_min[0], match.left_max[0]) == (1, 2)

    @pytest.mark.parametrize("model", ["tree_nodes", "conserving"])
    @pytest.mark.parametrize("factor", [1 - 1e-6, 1 + 1e-6])
    def test_nearly_tied(self, model, factor):
        # One position is more likely by a part in a million, which is not
        # rounding: the breakpoint is there, and cannot move
        ts, h = self.example()
        index = tsls.Index(ts, alleles=AC)
        states = reference.node_states(ts, AC)
        viterbi = make_viterbi(index, model)
        rho = [0, 0.5, 0.125 * factor]
        match = check_viterbi(ts, viterbi, states, h, rho, self.MU)
        assert list(match.parent) == [0, 1]
        expected = 2 if factor > 1 else 1
        assert match.left[0] == expected
        assert (match.left_min[0], match.left_max[0]) == (expected, expected)


class TestViterbiBoundaries:
    @pytest.mark.parametrize("model", MODELS)
    @pytest.mark.parametrize(
        ("make_ts", "start", "end", "u", "v"),
        [
            (nodes_enter_ts, 1, 3, 0, 3),
            (nodes_leave_ts, 1, 3, 3, 0),
            # Node 3 disappears and returns between sites 1 and 2.
            (gap_ts, 2, 4, 3, None),
            (gap_ts, 0, 2, None, 3),
        ],
    )
    def test_against_reference(self, model, make_ts, start, end, u, v):
        # In the dense reference, give each fixed neighbour a unique allele
        # and require an exact match there. Its emission then has weight one.
        ts = make_ts()
        states = reference.node_states(ts, ALLELES)
        A = states[0]
        viterbi = make_viterbi(tsls.Index(ts, alleles=ALLELES), model)
        h = example_queries(ts, states)[0].copy()
        rho = np.array([0.01, 0.2, 0.03, 0.1])
        mu = np.full(ts.num_sites, 0.01)
        query = h.copy()
        for site, parent in [(start - 1, u), (end, v)]:
            if parent is not None:
                A[site] = 0
                A[site, parent] = 1
                query[site] = 1
                mu[site] = 0
        args, forced = reference_arguments(
            states, model, query, rho, mu, start - (u is not None), end + (v is not None)
        )
        # The reference also includes the prior on the fixed left node.
        prior = 0
        if u is not None:
            prior = np.log(reference.start_weight(args[1], args[4], args[-1]))
        best = reference.viterbi_log_likelihood(*args, forced=forced)
        opts = dict(left_parent=u, right_parent=v)
        path, matrix = viterbi.run_matrix(h, rho, mu, start, end, **opts)
        assert matrix.log_likelihood == pytest.approx(best - prior)
        seeded = viterbi.run(h, rho, mu, start, end, **opts, seed=17, sparse_min_sites=1)
        for match in [path, seeded]:
            nodes = path_by_site(ts, match.left, match.right, match.parent, start, end)
            full = [*nodes]
            if u is not None:
                full.insert(0, u)
            if v is not None:
                full.append(v)
            score = reference.path_log_likelihood(*args, full, forced=forced)
            assert score == pytest.approx(best)
            np.testing.assert_array_equal(
                match.matched_haplotype[start:end], A[np.arange(start, end), nodes]
            )

    def test_boundary_switch(self):
        ts = root_ts(4, [(0, 4, 1)], {})
        h = [0] * 4
        opts = dict(start=1, end=3, left_parent=0, right_parent=1)
        for rate in [0.0, -0.0]:
            with pytest.raises(tsls.MatchImpossible):
                tsls.viterbi(ts, h, [0, 0, 0, rate], 0, **opts)
        for site, parent in [(1, 1), (3, 0)]:
            rho = np.zeros(4)
            rho[site] = 0.1
            path, matrix = tsls.viterbi_matrix(ts, h, rho, 0, **opts)
            assert list(path.parent) == [parent]
            assert matrix.log_likelihood == pytest.approx(np.log(0.1 / 2))
        assert list(path.matched_haplotype) == [-1, 0, 0, -1]

    def test_pruning(self):
        ts = root_ts(4, [(0, 4, 1)], {})
        viterbi = make_viterbi(tsls.Index(ts))
        args = ([0] * 4, [0, 0, 0.1, 0], 0, 1, 3)
        opts = dict(left_parent=0, right_parent=1)
        # The only switch has relative weight 0.05 / 0.95.
        with pytest.raises(tsls.MatchImpossible):
            viterbi.run(*args, **opts, sparse_min_sites=1, prune_threshold=0.1)
        path = viterbi.run(*args, **opts, sparse_min_sites=1, prune_threshold=0.01)
        assert list(path.parent) == [1, 0]
        with pytest.raises(tsls.MatchImpossible):
            viterbi.run_matrix(*args, **opts, prune_threshold=0.1)
        path, _ = viterbi.run_matrix(*args, **opts, prune_threshold=0.01)
        assert list(path.parent) == [1, 0]

    def test_terminal_underflow(self):
        # The right parent must be copied through all 17 mismatches.
        ts = root_ts(18, [(0, 18, 1)], {j: [1] for j in range(17)})
        path, matrix = tsls.viterbi_matrix(ts, [0] * 18, 0, 1e-20, 0, 17, right_parent=1)
        assert list(path.parent) == [1]
        assert matrix.normalisation_factor[16] == 0
        with pytest.warns(
            RuntimeWarning, match="normalisation factor underflowed"
        ) as caught:
            assert matrix.log_likelihood == -np.inf
        assert len(caught) == 1

    def test_internal_parent(self):
        # The children of the left parent cannot inherit its starting weight.
        ts = root_ts(3, [(0, 3, 1), (0, 3, 2)], {1: [1, 2]})
        viterbi = make_viterbi(tsls.Index(ts))
        h = [0, 1, 0]
        with pytest.raises(tsls.MatchImpossible):
            viterbi.run(h, 0, 0, 1, 2, left_parent=0)
        # Constraints do not carry over to the next run.
        assert viterbi.run(h, 0, 0, 1, 2).parent[0] in [1, 2]

    def test_one_site(self):
        # Neither neighbour can emit the observation. Switch at both ends.
        ts = root_ts(3, [(0, 3, 1), (0, 3, 2)], {1: [2]})
        _, matrix = tsls.viterbi_matrix(
            ts, [0, 1, 0], 0.1, 0, 1, 2, left_parent=0, right_parent=1
        )
        assert matrix.log_likelihood == pytest.approx(2 * np.log(0.1 / 3))

    def test_seeded_ties(self):
        ts = root_ts(3, [(0, 3, 1)], {})
        viterbi = make_viterbi(tsls.Index(ts))
        parents = set()
        for seed in range(30):
            path = viterbi.run(
                [0] * 3, 0.1, 0, 1, 2, left_parent=0, right_parent=1, seed=seed
            )
            parents.add(path.parent[0])
        assert parents == {0, 1}


class TestViterbiLikelihood:
    """
    The likelihood of the Viterbi path includes the weight that the path
    starts with, so it is the probability of the path and the haplotype.
    """

    @pytest.mark.parametrize("rho", [0, 0.5, 1])
    def test_one_site(self, rho):
        # Nodes 0 and 1 are in the tree, node 2 is in none, and node 1 has
        # the allele of the haplotype, which is copied with no mismatch
        tables = root_ts(1, [(0, 1, 1)], {0: [1]}).dump_tables()
        tables.nodes.add_row(time=0)
        index = tsls.Index(tables.tree_sequence(), alleles=AC)
        h = np.ones(1, dtype=np.int8)
        for model in ["tree_nodes", "conserving"]:
            viterbi = tsls.Viterbi(index, model=model)
            forward = tsls.Forward(index, model=model)
            match, matrix = viterbi.run_matrix(h, rho, 0)
            assert list(match.parent) == [1]
            # The start is uniform over the two nodes in the tree
            assert np.exp(matrix.log_likelihood) == pytest.approx(1 / 2)
            fm = forward.run(h, rho, 0)
            assert np.exp(fm.log_likelihood) == pytest.approx(1 / 2)
        # In all_nodes it is uniform over the three nodes, and a
        # recombination onto the third is lost
        expected = (1 - rho + rho * 2 / 3) / 3
        match, matrix = tsls.Viterbi(index).run_matrix(h, rho, 0)
        assert np.exp(matrix.log_likelihood) == pytest.approx(expected)
        fm = tsls.Forward(index).run(h, rho, 0)
        assert np.exp(fm.log_likelihood) == pytest.approx(expected)

    @pytest.mark.parametrize("model", MODELS)
    def test_windows(self, example, model):
        # A window starts at its first site, with the number of nodes and
        # the recombination probability of that site
        ts, index, states = example
        m = ts.num_sites
        viterbi = make_viterbi(index, model)
        rng = np.random.default_rng(5)
        rho = rng.uniform(0, 0.5, size=m)
        mu = rng.uniform(0.01, 0.1, size=m)
        for h in example_queries(ts, states)[:3]:
            for start, end in [(0, m), (1, m), (m // 2, m - 1), (m - 1, m)]:
                args, forced = reference_arguments(states, model, h, rho, mu, start, end)
                if not np.any(args[1][0]):
                    continue
                match, matrix = viterbi.run_matrix(h, rho, mu, start, end)
                _, c = reference.viterbi_matrix(*args, forced=forced)
                np.testing.assert_allclose(
                    matrix.normalisation_factor[start:end], c, rtol=1e-10
                )
                # Nothing is stored outside the window
                np.testing.assert_array_equal(matrix.normalisation_factor[:start], 0)
                np.testing.assert_array_equal(matrix.normalisation_factor[end:], 0)
                path = path_by_site(
                    ts, match.left, match.right, match.parent, start, end
                )
                value = reference.path_log_likelihood(*args, path, forced=forced)
                assert value == pytest.approx(np.sum(np.log(c)), rel=1e-9)
                # The likelihood of the matrix is that of the window
                assert matrix.log_likelihood == pytest.approx(value, rel=1e-9)

    @pytest.mark.parametrize("model", MODELS)
    def test_window_of_one_site(self, model):
        # Nodes 0 and 1 are in the tree, and node 1 has the allele of the
        # haplotype at the second site, which is copied with no mismatch.
        # The path over that site alone starts there, on one of two nodes.
        ts = root_ts(2, [(0, 2, 1)], {1: [1]})
        index = tsls.Index(ts, alleles=AC)
        viterbi = tsls.Viterbi(index, model=model)
        h = np.array([0, 1], dtype=np.int8)
        match, matrix = viterbi.run_matrix(h, 0, 0, start=1, end=2)
        assert list(match.parent) == [1]
        np.testing.assert_array_equal(matrix.normalisation_factor, [0, 0.5])
        assert matrix.log_likelihood == pytest.approx(np.log(1 / 2))
        nodes, values = matrix.get_site(0)
        assert len(nodes) == 0
        assert len(values) == 0


def changing_forest_ts(rng, num_sites, num_leaves):
    """
    Return a tree sequence with two roots, in which each leaf is below one
    of them or not in the tree, at random, and changes at random between
    the sites, with mutations on random nodes.
    """
    tables = tskit.TableCollection(num_sites)
    for _ in range(2):
        tables.nodes.add_row(time=1)
    for _ in range(num_leaves):
        tables.nodes.add_row(time=0, flags=tskit.NODE_IS_SAMPLE)
    parent = {child: rng.integers(-1, 2) for child in range(2, 2 + num_leaves)}
    for site in range(num_sites):
        tables.sites.add_row(site, "A")
        for child in parent:
            if site > 0 and rng.random() < 0.3:
                parent[child] = rng.integers(-1, 2)
        if all(p == -1 for p in parent.values()):
            parent[2] = 0
        for child, p in parent.items():
            if p != -1:
                tables.edges.add_row(site, site + 1, p, child)
        for node in range(2 + num_leaves):
            if rng.random() < 0.25:
                tables.mutations.add_row(site, node, "C")
    tables.sort()
    tables.edges.squash()
    return finalise(tables)


def check_allele_probabilities(ts, model, h, rho, mu):
    """
    Check the allele probabilities and the normalisation factors of an
    AlleleProbabilities against the reference, and return them. The values of the
    reference are sums of terms that are not negative, so they are exact
    whatever the rates.
    """
    m = ts.num_sites
    states = reference.node_states(ts, AC)
    args, forced = reference_arguments(states, model, h, rho, mu, num_alleles=2)
    F, c = reference.forward(*args, forced=forced)
    B = reference.backward(*args, c, forced=forced)
    np.testing.assert_allclose(np.sum(F * B, axis=1), 1)
    allele_probabilities = tsls.AlleleProbabilities(
        tsls.Index(ts, alleles=AC), model=model
    )
    Q, norm = allele_probabilities.run(
        h, np.broadcast_to(rho, m).copy(), np.broadcast_to(mu, m).copy()
    )
    np.testing.assert_allclose(norm, c, rtol=1e-8)
    expected = np.zeros_like(Q)
    for allele in range(2):
        expected[:, allele] = np.sum(np.where(states[0] == allele, F * B, 0), axis=1)
    np.testing.assert_allclose(Q, expected, rtol=1e-7, atol=1e-10)
    return Q, norm


class TestAlleleProbabilitiesPrecision:
    """
    Check tiny surviving probabilities when donors carrying nearly
    all the mass leave the tree.
    """

    def test_nodes_with_the_probability_leave(self):
        # Every node has allele 0 at the first two sites, so the haplotype
        # copies one that has. Nodes 1 and 2 enter the tree before the
        # third site and leave after it, with backward values that are
        # 10^20 times those of the others, which have all the probability.
        ts = star_ts([(2, 3), (4,), (1, 2, 4), (2,)], {2: [4], 3: [2]})
        h = np.array([0, -1, 0, 1], dtype=np.int8)
        Q, _ = check_allele_probabilities(ts, "conserving", h, 0, 1e-20)
        np.testing.assert_allclose(Q[:2], [[1, 0], [1, 0]], rtol=1e-12)

    @pytest.mark.parametrize("model", MODELS)
    @pytest.mark.parametrize("mu", [1e-20, 1e-12, 1e-6])
    def test_nodes_that_mismatch_are_left(self, model, mu):
        # Nodes 1 and 2 have the allele of the haplotype at the first
        # site and leave the tree after it, and nodes 0, 3 and 4 do not.
        # With no recombination, the forward values at the second site are
        # those of nodes 0, 3 and 4, which are mu of those of the others.
        tables = root_ts(3, [(0, 1, 1), (0, 1, 2), (0, 3, 3), (0, 3, 4)], {0: [0]})
        tables = tables.dump_tables()
        tables.mutations.add_row(0, 1, "A")
        tables.mutations.add_row(0, 2, "A")
        ts = finalise(tables)
        np.testing.assert_array_equal(
            reference.node_states(ts, AC)[0][0], [1, 0, 0, 1, 1]
        )
        h = np.array([0, -1, 1], dtype=np.int8)
        _, norm = check_allele_probabilities(ts, model, h, 0, mu)
        if model == "conserving":
            # Nothing is lost when the nodes leave
            assert norm[1] == pytest.approx(1 - mu, rel=1e-12)
        else:
            expected = 3 * mu * (1 - mu) / (2 + mu)
            assert norm[1] == pytest.approx(expected, rel=1e-9)

    @pytest.mark.parametrize("model", MODELS)
    @pytest.mark.parametrize("rho", [1e-30, 1e-18, 1e-12])
    def test_small_rate_after_a_large_one(self, model, rho):
        # Node 2 enters the tree before the second site, and its forward
        # value is what recombination gives it there and at the third
        # site: as little as a part in 10^30 of the values of nodes 0 and
        # 1, which leave the tree before the last site. Node 3 is the root
        # there, and enters with no value.
        tables = tskit.TableCollection(4)
        for time in [1, 0, 0, 1]:
            tables.nodes.add_row(time=time)
        for left, right, parent, child in [(0, 3, 0, 1), (1, 3, 0, 2), (3, 4, 3, 2)]:
            tables.edges.add_row(left, right, parent, child)
        for site in range(4):
            tables.sites.add_row(site, "A")
        ts = finalise(tables)
        index = tsls.Index(ts, alleles=AC)
        assert list(index.num_tree_nodes) == [2, 3, 3, 2]
        h = np.full(4, tsls.MISSING_DATA, dtype=np.int8)
        r = np.array([0.3, rho, rho, 0])
        _, norm = check_allele_probabilities(ts, model, h, r, 0.01)
        if model != "conserving":
            assert norm[3] < 3 * rho

    @pytest.mark.parametrize("model", MODELS)
    @pytest.mark.parametrize("seed", range(8))
    def test_random_trees_and_rates(self, model, seed):
        # Nodes enter and leave at random, with rates that are zero, tiny,
        # ordinary or certain, and that differ between the sites or not
        rng = np.random.default_rng(seed)
        num_checked = 0
        for _ in range(60):
            m = rng.integers(3, 12)
            ts = changing_forest_ts(rng, m, rng.integers(2, 7))
            h = rng.integers(0, 2, size=m).astype(np.int8)
            h[rng.random(m) < rng.choice([0.2, 0.6, 0.9])] = tsls.MISSING_DATA
            rho = rng.choice([0, 0, 1e-30, 1e-12, 1e-3, 0.3, 1], size=m)
            mu = rng.choice([1e-20, 1e-20, 1e-9, 1e-3, 0.2], size=m)
            if rng.random() < 0.3:
                rho[:] = rho[0]
            if rng.random() < 0.3:
                mu[:] = mu[0]
            states = reference.node_states(ts, AC)
            args, forced = reference_arguments(states, model, h, rho, mu, num_alleles=2)
            with np.errstate(all="ignore"):
                _, c = reference.forward(*args, forced=forced)
            if np.all(c > 1e-250):
                check_allele_probabilities(ts, model, h, rho, mu)
                num_checked += 1
        assert num_checked > 20


class TestParameter:
    @pytest.mark.parametrize("cls", ALGORITHMS)
    def test_default(self, cls):
        index = tsls.Index(isolated_root_ts())
        assert cls(index).model == "all_nodes"

    def test_manager_default(self):
        index = tsls.Index(isolated_root_ts())
        with tsls.ViterbiManager(index) as manager:
            assert manager.model == "all_nodes"

    @pytest.mark.parametrize("model", MODELS)
    @pytest.mark.parametrize("cls", ALGORITHMS)
    def test_attribute(self, cls, model):
        index = tsls.Index(isolated_root_ts())
        assert cls(index, model=model).model == model

    @pytest.mark.parametrize("model", MODELS)
    def test_manager_attribute(self, model):
        index = tsls.Index(isolated_root_ts())
        with tsls.ViterbiManager(index, model=model) as manager:
            assert manager.model == model

    @pytest.mark.parametrize("cls", [*ALGORITHMS, tsls.ViterbiManager])
    def test_keyword_only(self, cls):
        index = tsls.Index(isolated_root_ts())
        with pytest.raises(TypeError):
            cls(index, "tree_nodes")

    @pytest.mark.parametrize(
        "model", ["", "tree", "ALL_NODES", None, 0, 1, ["all_nodes"]]
    )
    @pytest.mark.parametrize("cls", [*ALGORITHMS, tsls.ViterbiManager])
    def test_unknown_model(self, cls, model):
        index = tsls.Index(isolated_root_ts())
        with pytest.raises(ValueError, match="Unknown model.*all_nodes"):
            cls(index, model=model)

    @pytest.mark.parametrize("model", MODELS)
    @pytest.mark.parametrize("num_threads", [0, 2])
    def test_manager(self, model, num_threads):
        # The Viterbis of a manager have its model
        ts = MODEL_EXAMPLES["wright_fisher_1"]()
        index = tsls.Index(ts, alleles=ALLELES)
        states = reference.node_states(ts, ALLELES)
        H = example_queries(ts, states)
        viterbi = tsls.Viterbi(index, model=model)
        expected = [viterbi.run(h, 0.05, 0.02) for h in H]

        def run_match(viterbi, item):
            k, h = item
            return k, viterbi.model, viterbi.run(h, 0.05, 0.02)

        with tsls.ViterbiManager(index, model=model, num_threads=num_threads) as manager:
            results = list(manager.run(run_match, enumerate(H)))
        # The results are in the order that the matches finish
        assert sorted(k for k, _, _ in results) == list(range(len(H)))
        for k, viterbi_model, match in results:
            other = expected[k]
            assert viterbi_model == model
            for name in ["left", "parent", "left_min", "left_max"]:
                np.testing.assert_array_equal(getattr(match, name), getattr(other, name))
