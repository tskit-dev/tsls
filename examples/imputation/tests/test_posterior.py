"""
Tests for the allele probabilities, against the dense matrices of
tsls.CompressedMatrix.decode.
"""

import msprime
import numpy as np
import pytest
import tskit
import tsls

import posterior


def simulate(seed, *, num_samples=8, model=None, mutation_rate=2e-4):
    ts = msprime.sim_ancestry(
        num_samples,
        population_size=1e3,
        sequence_length=1e4,
        recombination_rate=2e-7,
        random_seed=seed,
    )
    return msprime.sim_mutations(ts, rate=mutation_rate, model=model, random_seed=seed)


def mosaic(ts, seed, *, alleles=None, missing=0.0, noise=0.0):
    """
    Return a haplotype that copies two samples of the tree sequence, with
    the specified fractions of sites missing and changed to another allele.
    """
    rng = np.random.default_rng(seed)
    G = ts.genotype_matrix(alleles=alleles)
    a, b = rng.choice(ts.num_samples, size=2, replace=False)
    site = rng.integers(0, ts.num_sites + 1)
    h = np.concatenate([G[:site, a], G[site:, b]]).astype(np.int8)
    index = tsls.Index(ts, alleles=alleles)
    changed = rng.random(ts.num_sites) < noise
    h[changed] = (h[changed] + 1) % index.num_alleles[changed]
    h[rng.random(ts.num_sites) < missing] = tsls.MISSING_DATA
    return h


def dense_allele_probabilities(index, forward, backward):
    """
    Return the allele probabilities from the dense matrices: at each site,
    the sum of the copying probabilities of the nodes with each allele.
    """
    ts = index.ts
    D = forward.decode() * backward.decode()
    alleles = index.alleles
    P = np.zeros(alleles.shape)
    variants = ts.variants(samples=np.arange(ts.num_nodes), isolated_as_missing=False)
    for variant in variants:
        j = variant.site.id
        for a, allele in enumerate(variant.alleles):
            k = list(alleles[j]).index(allele)
            P[j, k] += np.sum(D[j, variant.genotypes == a])
    return P


def check(ts, h, *, recombination=1e-2, mismatch=1e-2, alleles=None):
    index = tsls.Index(ts, alleles=alleles)
    forward = tsls.Forward(index).run(h, recombination, mismatch)
    backward = tsls.Backward(index).run(
        h, recombination, mismatch, forward.normalisation_factor
    )
    P, total = posterior.allele_probabilities(
        posterior.tree_arrays(index), forward, backward
    )
    np.testing.assert_allclose(total, 1, rtol=1e-9)
    np.testing.assert_allclose(np.sum(P, axis=1), 1, rtol=1e-9)
    expected = dense_allele_probabilities(index, forward, backward)
    np.testing.assert_allclose(P, expected, rtol=1e-9, atol=1e-12)
    return P


class TestAlleleProbabilities:
    @pytest.mark.parametrize("seed", range(1, 6))
    def test_infinite_alleles_like(self, seed):
        ts = simulate(seed, mutation_rate=2e-5)
        assert ts.num_sites > 5
        check(ts, mosaic(ts, seed))

    @pytest.mark.parametrize("seed", range(1, 6))
    def test_binary_recurrent_and_back_mutations(self, seed):
        ts = simulate(seed, model=msprime.BinaryMutationModel(), mutation_rate=1e-3)
        num_mutations = np.bincount(ts.mutations_site, minlength=ts.num_sites)
        assert np.max(num_mutations) > 2
        assert np.any(ts.mutations_parent != tskit.NULL)
        check(ts, mosaic(ts, seed, noise=0.05))

    @pytest.mark.parametrize("seed", range(1, 6))
    def test_several_alleles(self, seed):
        ts = simulate(seed, mutation_rate=1e-3)
        index = tsls.Index(ts)
        assert np.max(index.num_alleles) > 2
        check(ts, mosaic(ts, seed, noise=0.05), mismatch=1e-3)

    def test_two_mutations_on_a_node(self):
        ts = simulate(3, mutation_rate=3e-3)
        site = ts.mutations_site
        node = ts.mutations_node
        assert np.any((site[1:] == site[:-1]) & (node[1:] == node[:-1]))
        check(ts, mosaic(ts, 3), mismatch=1e-3)

    @pytest.mark.parametrize("missing", [0.2, 0.9, 1.0])
    def test_missing_data(self, missing):
        ts = simulate(4, model=msprime.BinaryMutationModel())
        h = mosaic(ts, 4, missing=missing)
        assert np.sum(h == tsls.MISSING_DATA) > 0
        check(ts, h)

    @pytest.mark.parametrize("seed", range(1, 4))
    def test_specified_alleles(self, seed):
        ts = simulate(seed, mutation_rate=1e-3)
        alleles = ("A", "C", "G", "T")
        h = mosaic(ts, seed, alleles=alleles, noise=0.05)
        P = check(ts, h, mismatch=1e-3, alleles=alleles)
        assert P.shape == (ts.num_sites, 4)

    @pytest.mark.parametrize("seed", range(1, 4))
    def test_many_roots(self, seed):
        ts = simulate(seed, model=msprime.BinaryMutationModel())
        ts = ts.decapitate(np.quantile(ts.nodes_time, 0.8))
        assert max(tree.num_roots for tree in ts.trees()) > 1
        check(ts, mosaic(ts, seed, noise=0.02))

    def test_nodes_not_in_the_trees(self):
        ts = simulate(5, model=msprime.BinaryMutationModel())
        tables = ts.dump_tables()
        # Detach two samples, which leaves them in no tree
        tables.edges.keep_rows(~np.isin(tables.edges.child, [0, 1]))
        tables.mutations.keep_rows(~np.isin(tables.mutations.node, [0, 1]))
        tables.build_index()
        tables.compute_mutation_parents()
        detached = tables.tree_sequence()
        h = mosaic(ts, 5)
        check(detached, h)

    def test_mutation_above_a_node_not_in_the_tree(self):
        ts = simulate(6, model=msprime.BinaryMutationModel())
        tables = ts.dump_tables()
        node = ts.mutations_node[0]
        tables.edges.keep_rows(
            (tables.edges.child != node) & (tables.edges.parent != node)
        )
        tables.build_index()
        tables.compute_mutation_parents()
        detached = tables.tree_sequence()
        assert node in detached.mutations_node
        check(detached, mosaic(ts, 6))

    @pytest.mark.parametrize(
        ["recombination", "mismatch"], [(1e-6, 1e-6), (0.5, 0.1), (1e-3, 0.4)]
    )
    def test_rates(self, recombination, mismatch):
        ts = simulate(7, model=msprime.BinaryMutationModel())
        check(
            ts, mosaic(ts, 7, noise=0.05), recombination=recombination, mismatch=mismatch
        )

    def test_typed_site_has_the_observed_allele(self):
        ts = simulate(8, mutation_rate=2e-5)
        h = mosaic(ts, 8)
        P = check(ts, h, mismatch=1e-9)
        observed = P[np.arange(ts.num_sites), h]
        np.testing.assert_allclose(observed, 1, atol=1e-6)


class TestWindows:
    def test_site_windows(self):
        windows = posterior.site_windows(25, 10, 3)
        assert windows == [(0, 10, 0, 13), (10, 20, 7, 23), (20, 25, 17, 25)]

    def test_one_window(self):
        assert posterior.site_windows(5, 10, 3) == [(0, 5, 0, 5)]

    @pytest.mark.parametrize(["start", "end"], [(0, 10), (5, 20), (30, None)])
    def test_cut_sites(self, start, end):
        ts = simulate(1)
        if end is None:
            end = ts.num_sites
        cut = posterior.cut_sites(ts, start, end)
        assert cut.num_nodes == ts.num_nodes
        np.testing.assert_array_equal(cut.sites_position, ts.sites_position[start:end])
        np.testing.assert_array_equal(
            cut.genotype_matrix(), ts.genotype_matrix()[start:end]
        )


class TestEmittedProbabilities:
    def test_two_alleles(self):
        Q = np.array([[1.0, 0.0], [0.25, 0.75]])
        P = posterior.emitted_probabilities(Q, 0.1, np.array([2, 2]))
        np.testing.assert_allclose(P, [[0.9, 0.1], [0.3, 0.7]])

    def test_padding_has_no_probability(self):
        Q = np.array([[1.0, 0.0, 0.0], [0.0, 0.5, 0.5]])
        P = posterior.emitted_probabilities(Q, 0.1, np.array([2, 3]))
        np.testing.assert_allclose(P, [[0.9, 0.1, 0], [0.1, 0.45, 0.45]])
        np.testing.assert_allclose(np.sum(P, axis=1), 1)


class TestImpute:
    def haplotypes(self, ts, missing, **kwargs):
        return np.array(
            [mosaic(ts, seed, missing=missing, **kwargs) for seed in range(4)]
        )

    def whole(self, ts, H, recombination, mismatch):
        """
        Return the probabilities that each site was copied from each
        allele, and the forward log likelihoods, from runs on all the
        sites at once.
        """
        index = tsls.Index(ts)
        forward = tsls.Forward(index)
        backward = tsls.Backward(index)
        arrays = posterior.tree_arrays(index)
        Q = []
        log_likelihood = []
        for h in H:
            fm = forward.run(h, recombination, mismatch)
            bm = backward.run(h, recombination, mismatch, fm.normalisation_factor)
            Q.append(posterior.allele_probabilities(arrays, fm, bm)[0])
            log_likelihood.append(fm.log_likelihood)
        return np.array(Q), np.array(log_likelihood)

    @pytest.mark.parametrize("num_threads", [0, 2])
    def test_one_window_is_the_whole_run(self, num_threads):
        ts = simulate(2, model=msprime.BinaryMutationModel())
        H = self.haplotypes(ts, 0.8)
        r = np.full(ts.num_sites, 1e-2)
        mu = 1e-3
        P, log_likelihood, _, stats = posterior.impute(
            ts, H, r, mu, window_size=ts.num_sites, num_threads=num_threads
        )
        Q, forward_ll = self.whole(ts, H, r, mu)
        assert P.shape == (4, ts.num_sites, 2)
        assert P.dtype == np.float32
        np.testing.assert_allclose(P, (1 - mu) * Q + mu * (1 - Q), atol=1e-6)
        nothing = np.full((1, ts.num_sites), tsls.MISSING_DATA, dtype=np.int8)
        _, survival_ll = self.whole(ts, nothing, r, mu)
        num_observed = np.sum(H != tsls.MISSING_DATA, axis=1)
        np.testing.assert_allclose(
            log_likelihood, forward_ll - survival_ll + num_observed * np.log(1 - mu)
        )
        assert stats["sites"] == 4 * ts.num_sites
        assert stats["forward_values"] >= stats["sites"]
        assert stats["backward_values"] >= stats["sites"]

    @pytest.mark.parametrize("num_sites", [1, 4, 9])
    def test_likelihoods_of_all_haplotypes_sum_to_one(self, num_sites):
        ts = simulate(5, model=msprime.BinaryMutationModel(), mutation_rate=2e-5)
        ts = ts.delete_sites(np.arange(num_sites, ts.num_sites))
        # Nodes come and go along the sequence, so paths do not all survive
        assert ts.num_trees > 1
        H = np.array(
            [[(j >> k) & 1 for k in range(num_sites)] for j in range(2**num_sites)]
        )
        r = np.full(num_sites, 0.3)
        _, log_likelihood, _, _ = posterior.impute(ts, H, r, 0.05)
        np.testing.assert_allclose(np.sum(np.exp(log_likelihood)), 1)

    def test_all_missing_has_likelihood_one(self):
        ts = simulate(5, model=msprime.BinaryMutationModel())
        H = np.full((1, ts.num_sites), tsls.MISSING_DATA)
        r = np.full(ts.num_sites, 0.01)
        _, log_likelihood, log_leave_one_out, _ = posterior.impute(ts, H, r, 0.01)
        np.testing.assert_allclose(log_likelihood, 0, atol=1e-9)
        assert log_leave_one_out[0] == 0

    def test_leave_one_out(self):
        ts = simulate(6, model=msprime.BinaryMutationModel(), mutation_rate=2e-5)
        H = self.haplotypes(ts, 0.5, noise=0.05)
        r = np.full(ts.num_sites, 0.05)
        mu = 0.01
        _, _, log_leave_one_out, _ = posterior.impute(ts, H, r, mu)
        # Leave each observed allele out in turn, and impute it
        for h, expected in zip(H, log_leave_one_out):
            sites = np.flatnonzero(h != tsls.MISSING_DATA)
            left_out = np.tile(h, (len(sites), 1))
            left_out[np.arange(len(sites)), sites] = tsls.MISSING_DATA
            P, _, _, _ = posterior.impute(ts, left_out, r, mu)
            probability = P[np.arange(len(sites)), sites, h[sites]]
            np.testing.assert_allclose(np.sum(np.log(probability)), expected, rtol=1e-4)

    def test_windows_without_margins_differ(self):
        ts = simulate(3, model=msprime.BinaryMutationModel(), num_samples=20)
        H = self.haplotypes(ts, 0.8)
        r = np.full(ts.num_sites, 0.1)
        P, _, _, _ = posterior.impute(ts, H, r, 1e-3, window_size=100, margin=0)
        expected, _, _, _ = posterior.impute(ts, H, r, 1e-3, window_size=ts.num_sites)
        assert np.max(np.abs(P - expected)) > 0.1

    def test_windows_with_margins_are_close(self):
        # How large a margin is needed depends on the recombination
        # probability: here the copying path forgets within 400 sites.
        ts = simulate(3, model=msprime.BinaryMutationModel(), num_samples=20)
        assert ts.num_sites > 1000
        H = self.haplotypes(ts, 0.8)
        r = np.full(ts.num_sites, 0.1)
        P, log_likelihood, log_leave_one_out, stats = posterior.impute(
            ts, H, r, 1e-3, window_size=100, margin=400
        )
        expected = posterior.impute(ts, H, r, 1e-3, window_size=ts.num_sites)
        np.testing.assert_allclose(P, expected[0], atol=1e-4)
        np.testing.assert_allclose(log_likelihood, expected[1], rtol=1e-6)
        np.testing.assert_allclose(log_leave_one_out, expected[2], rtol=1e-6)
        # Every window has a margin, so more sites are run than there are
        assert stats["sites"] > 4 * ts.num_sites

    def test_specified_alleles(self):
        ts = simulate(4, mutation_rate=5e-4)
        alleles = ("A", "C", "G", "T")
        H = np.array([mosaic(ts, seed, alleles=alleles) for seed in range(2)])
        r = np.full(ts.num_sites, 1e-2)
        P, _, _, _ = posterior.impute(ts, H, r, 1e-9, alleles=alleles, window_size=50)
        assert P.shape == (2, ts.num_sites, 4)
        np.testing.assert_array_equal(np.argmax(P, axis=2), H)

    def test_more_alleles_in_a_later_window(self):
        ts = simulate(4, mutation_rate=3e-5)
        num_alleles = tsls.Index(ts).num_alleles
        assert np.max(num_alleles) > 2
        first = int(np.argmax(num_alleles > 2))
        assert first > 0
        H = np.array([mosaic(ts, 1)])
        r = np.full(ts.num_sites, 1e-2)
        P, _, _, _ = posterior.impute(ts, H, r, 1e-9, window_size=first, margin=0)
        assert P.shape == (1, ts.num_sites, np.max(num_alleles))
        np.testing.assert_allclose(np.sum(P, axis=2), 1, rtol=1e-6)
        np.testing.assert_array_equal(np.argmax(P, axis=2), H)
